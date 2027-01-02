//! Frame-exact offscreen rendering with optional EDL resolve and RGBA8 pixel readback.
//!
//! Kept in a dedicated module so `renderer.rs` stays within the 800-line non-test ratchet.

use crate::renderer::PointCloudRenderer;
use crate::types::RenderParams;

/// Holds a reusable `Rgba8UnormSrgb` EDL blit pipeline so offline flythrough exports
/// work regardless of the interactive window's swapchain format (e.g. `Bgra8Unorm`).
pub struct FlythroughFrameExporter {
    blit_pipeline: wgpu::RenderPipeline,
}

impl FlythroughFrameExporter {
    pub fn new(device: &wgpu::Device, renderer: &PointCloudRenderer) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pcc_export_blit_shader"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("shader.wgsl"),
                    "\n",
                    include_str!("scalar_common.wgsl")
                )
                .into(),
            ),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pcc_export_blit_layout"),
            bind_group_layouts: &[&renderer.blit_bind_group_layout],
            push_constant_ranges: &[],
        });
        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pcc_export_blit_pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_blit"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_blit"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: renderer.targets.color_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        Self { blit_pipeline }
    }

    /// Render a single frame offscreen at `params.viewport_size`, bake EDL shading when
    /// `params.edl_strength > 0.001`, and return tightly packed sRGB RGBA8 pixels.
    pub fn render_frame_rgba(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        renderer: &mut PointCloudRenderer,
        params: &RenderParams,
    ) -> Option<(u32, u32, Vec<u8>)> {
        let w = params.viewport_size[0].max(1);
        let h = params.viewport_size[1].max(1);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pcc_export_frame_encoder"),
        });
        renderer.render_offscreen(device, queue, &mut encoder, params);

        let format = renderer.targets.color_format;
        let is_bgra = matches!(
            format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );

        let edl_tex = if params.edl_strength > 0.001 {
            let bg = renderer.targets.blit_bind_group.as_ref()?;
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("pcc_export_edl_target"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = tex.create_view(&Default::default());
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("pcc_export_edl_blit"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(&self.blit_pipeline);
                pass.set_bind_group(0, bg, &[]);
                pass.draw(0..3, 0..1);
            }
            Some(tex)
        } else {
            None
        };

        let copy_src = edl_tex.as_ref().or(renderer.targets.color_tex.as_ref())?;
        let bytes_per_row = (w * 4).div_ceil(256) * 256;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pcc_export_readback"),
            size: (bytes_per_row as u64).checked_mul(h as u64)?,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: copy_src,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            drop(tx.send(res));
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().ok()?.ok()?;

        let mapped = slice.get_mapped_range();
        let row_bytes = (w * 4) as usize;
        let mut rgba = Vec::with_capacity(row_bytes * h as usize);
        for row in 0..h {
            let start = (row * bytes_per_row) as usize;
            rgba.extend_from_slice(&mapped[start..start + row_bytes]);
        }
        drop(mapped);
        staging.unmap();

        if is_bgra {
            for px in rgba.as_chunks_mut::<4>().0 {
                px.swap(0, 2);
            }
        }
        Some((w, h, rgba))
    }
}

impl PointCloudRenderer {
    /// Convenience wrapper to render one offscreen RGBA8 frame with optional EDL shading.
    pub fn render_frame_rgba(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        params: &RenderParams,
    ) -> Option<(u32, u32, Vec<u8>)> {
        let exporter = FlythroughFrameExporter::new(device, self);
        exporter.render_frame_rgba(device, queue, self, params)
    }
}
