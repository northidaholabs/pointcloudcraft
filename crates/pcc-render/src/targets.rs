//! Offscreen color/points/depth textures, blit bind group, and RGBA8 readback helper.

use wgpu;

pub(crate) struct OffscreenTargets {
    pub(crate) size: [u32; 2],
    pub(crate) color_format: wgpu::TextureFormat,
    pub(crate) points_tex: Option<wgpu::Texture>,
    pub(crate) points_view: Option<wgpu::TextureView>,
    pub(crate) color_tex: Option<wgpu::Texture>,
    pub(crate) color_view: Option<wgpu::TextureView>,
    pub(crate) depth_view: Option<wgpu::TextureView>,
    pub(crate) blit_bind_group: Option<wgpu::BindGroup>,
}

impl OffscreenTargets {
    pub(crate) fn new(color_format: wgpu::TextureFormat) -> Self {
        Self {
            size: [0, 0],
            color_format,
            points_tex: None,
            points_view: None,
            color_tex: None,
            color_view: None,
            depth_view: None,
            blit_bind_group: None,
        }
    }

    /// Ensure textures match `size`. Returns `true` if textures were (re)allocated.
    pub(crate) fn ensure(
        &mut self,
        device: &wgpu::Device,
        size: [u32; 2],
        blit_bgl: &wgpu::BindGroupLayout,
        blit_sampler: &wgpu::Sampler,
        blit_uniform_buffer: &wgpu::Buffer,
    ) -> bool {
        let w = size[0].max(1);
        let h = size[1].max(1);
        if self.size == [w, h] && self.color_view.is_some() {
            return false;
        }
        self.size = [w, h];

        let extent = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let points_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pcc_offscreen_points"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let points_view = points_tex.create_view(&Default::default());

        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pcc_offscreen_color"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&Default::default());

        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pcc_offscreen_depth"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&Default::default());

        let blit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pcc_blit_bg"),
            layout: blit_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(blit_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: blit_uniform_buffer.as_entire_binding(),
                },
            ],
        });

        self.points_tex = Some(points_tex);
        self.points_view = Some(points_view);
        self.color_tex = Some(color_tex);
        self.color_view = Some(color_view);
        self.depth_view = Some(depth_view);
        self.blit_bind_group = Some(blit_bg);
        true
    }

    pub(crate) fn copy_points_to_color(&self, encoder: &mut wgpu::CommandEncoder) {
        let (Some(points_tex), Some(color_tex)) = (&self.points_tex, &self.color_tex) else {
            return;
        };
        let [w, h] = self.size;
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: points_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Read back the rendered offscreen RGBA8 pixels.
    pub(crate) fn readback_rgba(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<(u32, u32, Vec<u8>)> {
        let tex = self.color_tex.as_ref()?;
        let [w, h] = self.size;
        if w == 0 || h == 0 {
            return None;
        }
        let bytes_per_row = (w * 4).div_ceil(256) * 256;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pcc_readback_staging"),
            size: (bytes_per_row * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pcc_readback_encoder"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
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
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().ok()?.ok()?;

        let mapped = slice.get_mapped_range();
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for row in 0..h {
            let start = (row * bytes_per_row) as usize;
            rgba.extend_from_slice(&mapped[start..start + (w * 4) as usize]);
        }
        drop(mapped);
        staging.unmap();
        Some((w, h, rgba))
    }
}
