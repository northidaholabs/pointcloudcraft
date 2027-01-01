//! 16-byte quantized spatial chunk renderer (`CloudPointGpu16` for chunks with span `<= 64 m`).

use crate::scalar_aux::{build_q16_chunk_bg, build_q16_cs_bg};
use crate::types::{ChunkAuxSource, ChunkMetaGpu};
use bytemuck::{Pod, Zeroable};
use pcc_core::{quantize_chunk_points, CloudPointGpu};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct ChunkQ16UniformGpu {
    pub(crate) origin: [f32; 4],
    pub(crate) scale: [f32; 4],
}

pub(crate) struct QuantizedChunkVbo {
    pub(crate) buffer: wgpu::Buffer,
    pub(crate) meta_buffer: wgpu::Buffer,
    pub(crate) uniform_buffer: wgpu::Buffer,
    pub(crate) aux_buffer: Option<wgpu::Buffer>,
    pub(crate) aux_byte_len: u64,
    pub(crate) uniform_bind_group: wgpu::BindGroup,
    pub(crate) storage_bg: wgpu::BindGroup,
    pub(crate) storage_u64_bg: Option<wgpu::BindGroup>,
    pub(crate) aux_source: ChunkAuxSource,
    pub(crate) count: u32,
    pub(crate) byte_len: u64,
    pub(crate) aabb_min: [f32; 3],
    pub(crate) aabb_max: [f32; 3],
    pub(crate) class_bits: u32,
    pub(crate) has_non_sor: bool,
    pub(crate) spacing_est: f32,
    pub(crate) is_shuffled: bool,
}

pub(crate) struct QuantizedPipelines {
    pub(crate) pipeline: wgpu::RenderPipeline,
    pub(crate) pipeline_fast: wgpu::RenderPipeline,
    pub(crate) chunk_bgl: wgpu::BindGroupLayout,
}

impl QuantizedPipelines {
    pub(crate) fn new(
        device: &wgpu::Device,
        uniform_bgl: &wgpu::BindGroupLayout,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pcc_point_q16_shader"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("shader_q16.wgsl"),
                    "\n",
                    include_str!("scalar_common.wgsl")
                )
                .into(),
            ),
        });
        let chunk_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pcc_q16_chunk_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pcc_q16_layout"),
            bind_group_layouts: &[uniform_bgl, &chunk_bgl],
            push_constant_ranges: &[],
        });
        let instance_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<pcc_core::CloudPointGpu16>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Uint16x4,
                },
                wgpu::VertexAttribute {
                    offset: 8,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Unorm8x4,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Uint32,
                },
            ],
        };
        let make = |label: &str, fs_entry: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_points_q16"),
                    buffers: std::slice::from_ref(&instance_layout),
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs_entry),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::Less,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview: None,
                cache: None,
            })
        };
        Self {
            pipeline: make("pcc_q16_pipeline", "fs_points"),
            pipeline_fast: make("pcc_q16_pipeline_fast", "fs_points_fast"),
            chunk_bgl,
        }
    }

    /// Try uploading `slice` as a 16-byte quantized VBO (returns `None` if span `> 64 m`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_build_chunk(
        &self,
        device: &wgpu::Device,
        label: &str,
        slice: &[CloudPointGpu],
        spacing_est: f32,
        is_shuffled: bool,
        aux_source: ChunkAuxSource,
        dummy_aux_buffer: &wgpu::Buffer,
        cs32_q16_bgl: &wgpu::BindGroupLayout,
        cs64_q16_bgl: Option<&wgpu::BindGroupLayout>,
    ) -> Option<QuantizedChunkVbo> {
        let mut aabb_min = [f32::INFINITY; 3];
        let mut aabb_max = [f32::NEG_INFINITY; 3];
        let mut class_bits = 0u32;
        let mut has_non_sor = false;
        for p in slice {
            aabb_min[0] = aabb_min[0].min(p.pos[0]);
            aabb_min[1] = aabb_min[1].min(p.pos[1]);
            aabb_min[2] = aabb_min[2].min(p.pos[2]);
            aabb_max[0] = aabb_max[0].max(p.pos[0]);
            aabb_max[1] = aabb_max[1].max(p.pos[1]);
            aabb_max[2] = aabb_max[2].max(p.pos[2]);
            class_bits |= 1u32 << (p.classification().min(31) as u32);
            if !p.is_sor_outlier() {
                has_non_sor = true;
            }
        }
        let (qpts, origin, scale) = quantize_chunk_points(slice, aabb_min, aabb_max)?;
        let bytes = bytemuck::cast_slice(&qpts);
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytes,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE,
        });
        let init_meta = ChunkMetaGpu {
            point_count: qpts.len() as u32,
            fb_width: 0,
            fb_height: 0,
            point_size: 1.0,
        };
        let meta_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label}_meta")),
            contents: bytemuck::bytes_of(&init_meta),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let u = ChunkQ16UniformGpu {
            origin: [origin[0], origin[1], origin[2], 0.0],
            scale: [scale[0], scale[1], scale[2], 0.0],
        };
        let ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label}_u")),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = build_q16_chunk_bg(
            device,
            &self.chunk_bgl,
            &format!("{label}_bg"),
            &ubuf,
            dummy_aux_buffer,
        );
        let storage_bg = build_q16_cs_bg(
            device,
            cs32_q16_bgl,
            &format!("{label}_cs32_bg"),
            &buffer,
            &meta_buffer,
            &ubuf,
            dummy_aux_buffer,
        );
        let storage_u64_bg = cs64_q16_bgl.map(|bgl| {
            build_q16_cs_bg(
                device,
                bgl,
                &format!("{label}_cs64_bg"),
                &buffer,
                &meta_buffer,
                &ubuf,
                dummy_aux_buffer,
            )
        });
        Some(QuantizedChunkVbo {
            buffer,
            meta_buffer,
            uniform_buffer: ubuf,
            aux_buffer: None,
            aux_byte_len: 0,
            uniform_bind_group: bg,
            storage_bg,
            storage_u64_bg,
            aux_source,
            count: qpts.len() as u32,
            byte_len: bytes.len() as u64,
            aabb_min,
            aabb_max,
            class_bits,
            has_non_sor,
            spacing_est,
            is_shuffled,
        })
    }
}

pub(crate) fn q16_chunk_is_visible(
    chunk: &QuantizedChunkVbo,
    frustum: &crate::frustum::ViewFrustum,
    params: &crate::types::RenderParams,
) -> bool {
    if chunk.count == 0 {
        return false;
    }
    if (chunk.class_bits & params.class_mask) == 0 {
        return false;
    }
    if params.hide_sor_outliers && !chunk.has_non_sor {
        return false;
    }
    if params.slice.enabled
        && !crate::frustum::aabb_intersects_aabb(
            chunk.aabb_min,
            chunk.aabb_max,
            params.slice.min,
            params.slice.max,
        )
    {
        return false;
    }
    frustum.intersects_aabb(chunk.aabb_min, chunk.aabb_max)
}

/// Draw pre-culled visible 16-byte quantized spatial chunks into an active render pass.
pub(crate) fn draw_quantized_chunks<'a>(
    pass: &mut wgpu::RenderPass<'a>,
    quantized: &'a QuantizedPipelines,
    visible_chunks: &[(&'a QuantizedChunkVbo, u32)],
    uniform_bind_group: &'a wgpu::BindGroup,
    draw_point_size: f32,
) {
    if visible_chunks.is_empty() {
        return;
    }
    let pipe = if draw_point_size <= crate::types::EARLY_Z_FAST_POINT_SIZE_PX {
        &quantized.pipeline_fast
    } else {
        &quantized.pipeline
    };
    pass.set_pipeline(pipe);
    pass.set_bind_group(0, uniform_bind_group, &[]);
    for &(chunk, draw_count) in visible_chunks {
        if draw_count == 0 {
            continue;
        }
        pass.set_bind_group(1, &chunk.uniform_bind_group, &[]);
        pass.set_vertex_buffer(0, chunk.buffer.slice(..));
        pass.draw(0..3, 0..draw_count);
    }
}
