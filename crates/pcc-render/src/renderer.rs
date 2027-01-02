use crate::compute::{ComputeRasterizer, ComputeRenderCtx};
use crate::compute_u64::{ComputeRasterizerU64, ComputeU64RenderCtx};
use crate::frustum::ViewFrustum;
use crate::lines::LineVertexGpu;
use crate::lod::compute_sse_draw_count;
use crate::metrics::RenderMetrics;
use crate::quantized::{
    draw_quantized_chunks, q16_chunk_is_visible, QuantizedChunkVbo, QuantizedPipelines,
};
use crate::scalar_aux::{create_aux_bgl, create_dummy_aux_buffer};
use crate::targets::OffscreenTargets;
use crate::types::{
    chunk_is_visible, pack_render_flags, safe_intensity_bounds, safe_scalar_bounds,
    scalar_colormap_id, BlitUniformsGpu, PointVboChunk, RenderCacheKey, RenderParams, UniformsGpu,
    EARLY_Z_FAST_POINT_SIZE_PX, INTERACTIVE_LOD_BUDGET,
};
use pcc_core::CloudPointGpu;
use std::collections::BTreeMap;
use wgpu::util::DeviceExt;

const BG_CLEAR_COLOR: wgpu::Color = wgpu::Color {
    r: 0.003035,
    g: 0.003677,
    b: 0.005182,
    a: 1.0,
};

pub struct PointCloudRenderer {
    pub(crate) point_pipeline: wgpu::RenderPipeline,
    pub(crate) point_pipeline_fast: wgpu::RenderPipeline,
    pub(crate) line_pipeline: wgpu::RenderPipeline,
    pub(crate) blit_pipeline: wgpu::RenderPipeline,
    pub(crate) compute: ComputeRasterizer,
    pub(crate) compute_u64: Option<ComputeRasterizerU64>,
    pub(crate) quantized: QuantizedPipelines,
    pub(crate) used_u64_last_frame: bool,
    pub(crate) uniform_buffer: wgpu::Buffer,
    pub(crate) uniform_bind_group: wgpu::BindGroup,
    pub(crate) aux_bgl: wgpu::BindGroupLayout,
    pub(crate) dummy_aux_buffer: wgpu::Buffer,
    pub(crate) aux_upload_count: u64,
    pub(crate) aux_bytes_uploaded: u64,
    pub(crate) aux_generation: u64,
    pub(crate) linear_point_cursor: usize,
    pub(crate) blit_uniform_buffer: wgpu::Buffer,
    pub(crate) blit_bind_group_layout: wgpu::BindGroupLayout,
    pub(crate) blit_sampler: wgpu::Sampler,
    pub(crate) vertex_buffers: Vec<PointVboChunk>,
    pub(crate) quantized_chunks: Vec<QuantizedChunkVbo>,
    pub(crate) copc_chunks: BTreeMap<u64, PointVboChunk>,
    pub(crate) lod_vertex_buffer: Option<PointVboChunk>,
    pub(crate) lod_budget: usize,
    pub(crate) line_buffer: Option<wgpu::Buffer>,
    pub(crate) line_vertex_count: u32,
    pub(crate) points_revision: u64,
    pub(crate) lines_revision: u64,
    pub(crate) last_render_key: Option<RenderCacheKey>,
    pub(crate) frame_reuse: bool,
    pub(crate) last_composited_lines_rev: Option<u64>,
    pub(crate) last_composited_points_key: Option<RenderCacheKey>,
    pub(crate) point_pass_count: u64,
    pub(crate) line_pass_count: u64,
    pub(crate) compute_pass_count: u64,
    pub(crate) culled_chunks_last_frame: usize,
    pub(crate) drawn_chunks_last_frame: usize,
    pub(crate) drawn_points_last_frame: u64,
    pub(crate) targets: OffscreenTargets,
}

impl PointCloudRenderer {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pcc_point_shader"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("shader.wgsl"),
                    "\n",
                    include_str!("scalar_common.wgsl")
                )
                .into(),
            ),
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pcc_uniforms"),
            size: std::mem::size_of::<UniformsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pcc_uniform_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pcc_uniform_bg"),
            layout: &uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let aux_bgl = create_aux_bgl(device);
        let dummy_aux_buffer = create_dummy_aux_buffer(device);

        let point_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pcc_point_layout"),
            bind_group_layouts: &[&uniform_bgl, &aux_bgl],
            push_constant_ranges: &[],
        });
        let line_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pcc_line_layout"),
            bind_group_layouts: &[&uniform_bgl],
            push_constant_ranges: &[],
        });

        let instance_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<CloudPointGpu>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Unorm8x4,
                },
                wgpu::VertexAttribute {
                    offset: 16,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Uint32,
                },
            ],
        };

        let color_format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let make_point_pipeline = |label: &str, fs_entry: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&point_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_points"),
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

        let point_pipeline = make_point_pipeline("pcc_point_pipeline", "fs_points");
        let point_pipeline_fast = make_point_pipeline("pcc_point_pipeline_fast", "fs_points_fast");

        let line_vbo_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<LineVertexGpu>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        };

        let line_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pcc_line_pipeline"),
            layout: Some(&line_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_lines"),
                buffers: &[line_vbo_layout],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_lines"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let blit_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pcc_blit_uniforms"),
            size: std::mem::size_of::<BlitUniformsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let blit_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("pcc_blit_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let blit_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pcc_blit_layout"),
            bind_group_layouts: &[&blit_bind_group_layout],
            push_constant_ranges: &[],
        });

        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pcc_blit_pipeline"),
            layout: Some(&blit_layout),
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
                    format: target_format,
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

        let blit_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("pcc_blit_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let compute = ComputeRasterizer::new(device, &uniform_buffer, color_format);
        let compute_u64 = ComputeRasterizerU64::is_supported(device)
            .then(|| ComputeRasterizerU64::new(device, color_format));
        let quantized = QuantizedPipelines::new(device, &uniform_bgl, color_format);

        Self {
            point_pipeline,
            point_pipeline_fast,
            line_pipeline,
            blit_pipeline,
            compute,
            compute_u64,
            quantized,
            used_u64_last_frame: false,
            uniform_buffer,
            uniform_bind_group,
            aux_bgl,
            dummy_aux_buffer,
            aux_upload_count: 0,
            aux_bytes_uploaded: 0,
            aux_generation: 0,
            linear_point_cursor: 0,
            blit_uniform_buffer,
            blit_bind_group_layout,
            blit_sampler,
            vertex_buffers: Vec::new(),
            quantized_chunks: Vec::new(),
            copc_chunks: BTreeMap::new(),
            lod_vertex_buffer: None,
            lod_budget: INTERACTIVE_LOD_BUDGET,
            line_buffer: None,
            line_vertex_count: 0,
            points_revision: 0,
            lines_revision: 0,
            last_render_key: None,
            frame_reuse: true,
            last_composited_lines_rev: None,
            last_composited_points_key: None,
            point_pass_count: 0,
            line_pass_count: 0,
            compute_pass_count: 0,
            culled_chunks_last_frame: 0,
            drawn_chunks_last_frame: 0,
            drawn_points_last_frame: 0,
            targets: OffscreenTargets::new(color_format),
        }
    }

    /// Total number of offscreen point-cloud GPU passes executed.
    pub fn render_pass_count(&self) -> u64 {
        self.point_pass_count
    }

    /// Total number of 3D vector line overlay passes executed.
    pub fn line_pass_count(&self) -> u64 {
        self.line_pass_count
    }

    /// Total number of compute-shader software raster passes executed.
    pub fn compute_pass_count(&self) -> u64 {
        self.compute_pass_count
    }

    /// Number of VBO chunks skipped by CPU culling (frustum/slice/class/SOR) last frame.
    pub fn culled_chunks_last_frame(&self) -> usize {
        self.culled_chunks_last_frame
    }

    /// True once any lazy compute rasterizer framebuffer has been allocated in VRAM.
    pub fn compute_buffers_allocated(&self) -> bool {
        self.compute.buffers_allocated()
            || self
                .compute_u64
                .as_ref()
                .is_some_and(ComputeRasterizerU64::buffers_allocated)
    }

    /// True if the renderer has the single-pass 64-bit atomic compute pipeline available.
    pub fn has_u64_compute(&self) -> bool {
        self.compute_u64.is_some()
    }

    /// True if the most recent compute raster pass used the 64-bit single-pass pipeline.
    pub fn used_u64_compute_last_frame(&self) -> bool {
        self.used_u64_last_frame
    }

    /// Snapshot of renderer pass counters and tracked VRAM bytes.
    pub fn metrics(&self) -> RenderMetrics {
        let mut vram_bytes: u64 = self.vertex_buffers.iter().map(|c| c.byte_len).sum();
        vram_bytes += self
            .quantized_chunks
            .iter()
            .map(|c| c.byte_len)
            .sum::<u64>();
        vram_bytes += self.copc_chunks.values().map(|c| c.byte_len).sum::<u64>();
        if let Some(lod) = &self.lod_vertex_buffer {
            vram_bytes += lod.byte_len;
        }
        vram_bytes += self.aux_vram_bytes();
        vram_bytes += self.compute.framebuffer_bytes();
        if let Some(cs64) = &self.compute_u64 {
            vram_bytes += cs64.framebuffer_bytes();
        }
        RenderMetrics {
            point_pass_count: self.point_pass_count,
            line_pass_count: self.line_pass_count,
            compute_pass_count: self.compute_pass_count,
            culled_chunks_last_frame: self.culled_chunks_last_frame,
            drawn_chunks_last_frame: self.drawn_chunks_last_frame,
            drawn_points_last_frame: self.drawn_points_last_frame,
            vram_bytes,
            ..Default::default()
        }
    }

    /// Override the interactive LOD point budget (takes effect on the next `rebuild_lod_vbo`).
    pub fn set_lod_budget(&mut self, budget: usize) {
        self.lod_budget = budget.max(1);
    }

    /// Clear all uploaded point VBOs (used at the start of a progressive streaming load).
    pub fn clear_points(&mut self) {
        if self.has_scalar_aux() {
            self.aux_generation = self.aux_generation.wrapping_add(1);
        }
        self.vertex_buffers.clear();
        self.quantized_chunks.clear();
        self.copc_chunks.clear();
        self.lod_vertex_buffer = None;
        self.linear_point_cursor = 0;
        self.points_revision = self.points_revision.wrapping_add(1);
        self.last_render_key = None;
    }

    /// Upload 3D overlay line segments WITHOUT invalidating the cached point-cloud render!
    pub fn upload_lines(&mut self, device: &wgpu::Device, lines: &[LineVertexGpu]) {
        if lines.is_empty() && self.line_vertex_count == 0 {
            return;
        }
        self.lines_revision = self.lines_revision.wrapping_add(1);
        if lines.is_empty() {
            self.line_buffer = None;
            self.line_vertex_count = 0;
            return;
        }
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pcc_line_vbo"),
            contents: bytemuck::cast_slice(lines),
            usage: wgpu::BufferUsages::VERTEX,
        });
        self.line_buffer = Some(buf);
        self.line_vertex_count = lines.len() as u32;
    }

    /// Encode the depth-buffered point-cloud pass (cached on `points_revision`) and
    /// lightweight line overlay composite pass (cached independently on `lines_revision`).
    pub fn render_offscreen(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        params: &RenderParams,
    ) {
        if self.targets.ensure(
            device,
            params.viewport_size,
            &self.blit_bind_group_layout,
            &self.blit_sampler,
            &self.blit_uniform_buffer,
        ) {
            self.last_render_key = None;
            self.last_composited_points_key = None;
            self.last_composited_lines_rev = None;
        }

        let blit_u = BlitUniformsGpu {
            edl_strength: params.edl_strength.max(0.0),
            tex_width: self.targets.size[0] as f32,
            tex_height: self.targets.size[1] as f32,
            ortho_edl_scale: params.ortho_edl_scale.max(0.0),
        };
        queue.write_buffer(&self.blit_uniform_buffer, 0, bytemuck::bytes_of(&blit_u));

        let cache_key = RenderCacheKey::new(params, self.points_revision);
        let points_dirty = !self.frame_reuse || self.last_render_key.as_ref() != Some(&cache_key);
        let lines_dirty = points_dirty
            || self.last_composited_lines_rev != Some(self.lines_revision)
            || self.last_composited_points_key.as_ref() != Some(&cache_key);

        if !points_dirty && !lines_dirty {
            return;
        }

        let use_lod = params.interactive_lod && self.lod_vertex_buffer.is_some();
        const LOD_POINT_SIZE_SCALE: f32 = 1.35;
        const LOD_POINT_SIZE_MAX_PX: f32 = 24.0;
        let draw_point_size = if use_lod {
            (params.point_size * LOD_POINT_SIZE_SCALE).min(LOD_POINT_SIZE_MAX_PX)
        } else {
            params.point_size
        };

        let (intensity_min, intensity_max) =
            safe_intensity_bounds(params.intensity_min, params.intensity_max);
        let (scalar_min, scalar_max) = safe_scalar_bounds(params.scalar_min, params.scalar_max);
        let uniforms = UniformsGpu {
            view_proj: params.view_proj.to_cols_array_2d(),
            viewport_size: [
                params.viewport_size[0].max(1) as f32,
                params.viewport_size[1].max(1) as f32,
            ],
            point_size: draw_point_size,
            color_mode: params.color_mode as u32,
            z_min: params.z_min,
            z_max: params.z_max,
            slice_enabled: if params.slice.enabled { 1 } else { 0 },
            highlight_class: params.highlight_class.map(u32::from).unwrap_or(u32::MAX),
            slice_min: [
                params.slice.min[0],
                params.slice.min[1],
                params.slice.min[2],
                0.0,
            ],
            slice_max: [
                params.slice.max[0],
                params.slice.max[1],
                params.slice.max[2],
                0.0,
            ],
            class_mask: params.class_mask,
            intensity_min,
            intensity_max,
            render_flags: pack_render_flags(params.intensity_colormap, params.hide_sor_outliers),
            scalar_min,
            scalar_max,
            scalar_colormap: scalar_colormap_id(params.scalar_colormap),
            scalar_flags: 0,
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let (Some(points_view), Some(color_view), Some(depth_view)) = (
            &self.targets.points_view,
            &self.targets.color_view,
            &self.targets.depth_view,
        ) else {
            return;
        };

        if points_dirty {
            self.last_render_key = Some(cache_key.clone());
            self.point_pass_count += 1;
            self.culled_chunks_last_frame = 0;
            self.drawn_chunks_last_frame = 0;
            self.drawn_points_last_frame = 0;

            let frustum = ViewFrustum::from_view_proj(params.view_proj);
            let mut visible_chunks: Vec<(&PointVboChunk, u32)> = Vec::new();
            let mut visible_q16_chunks: Vec<(&QuantizedChunkVbo, u32)> = Vec::new();
            let pick_draw_count = |chunk: &PointVboChunk| -> u32 {
                if params.sse_lod_enabled && chunk.is_shuffled {
                    compute_sse_draw_count(
                        chunk.aabb_min,
                        chunk.aabb_max,
                        chunk.count,
                        chunk.spacing_est,
                        chunk.is_shuffled,
                        params.view_proj,
                        self.targets.size,
                        params.sse_pixel_threshold,
                        params.interactive_lod,
                    )
                } else {
                    chunk.count
                }
            };
            if use_lod {
                if let Some(lod) = &self.lod_vertex_buffer {
                    if chunk_is_visible(lod, &frustum, params) {
                        visible_chunks.push((lod, lod.count));
                    } else {
                        self.culled_chunks_last_frame += 1;
                    }
                }
            } else {
                for chunk in self.vertex_buffers.iter().chain(self.copc_chunks.values()) {
                    if chunk_is_visible(chunk, &frustum, params) {
                        let dc = pick_draw_count(chunk);
                        visible_chunks.push((chunk, dc));
                    } else {
                        self.culled_chunks_last_frame += 1;
                    }
                }
                for qchunk in &self.quantized_chunks {
                    if q16_chunk_is_visible(qchunk, &frustum, params) {
                        let dc = if params.sse_lod_enabled && qchunk.is_shuffled {
                            compute_sse_draw_count(
                                qchunk.aabb_min,
                                qchunk.aabb_max,
                                qchunk.count,
                                qchunk.spacing_est,
                                qchunk.is_shuffled,
                                params.view_proj,
                                self.targets.size,
                                params.sse_pixel_threshold,
                                params.interactive_lod,
                            )
                        } else {
                            qchunk.count
                        };
                        visible_q16_chunks.push((qchunk, dc));
                    } else {
                        self.culled_chunks_last_frame += 1;
                    }
                }
            }
            self.drawn_chunks_last_frame = visible_chunks.len() + visible_q16_chunks.len();
            self.drawn_points_last_frame =
                visible_chunks.iter().map(|&(_, n)| n as u64).sum::<u64>()
                    + visible_q16_chunks
                        .iter()
                        .map(|&(_, n)| n as u64)
                        .sum::<u64>();

            // Compute raster supports both 20-byte chunks and 16-byte quantized spatial chunks.
            let run_compute = params.use_compute_raster
                && (!self.vertex_buffers.is_empty()
                    || !self.quantized_chunks.is_empty()
                    || !self.copc_chunks.is_empty()
                    || self.lod_vertex_buffer.is_some());

            self.used_u64_last_frame = false;
            if run_compute {
                self.compute_pass_count += 1;
                if let Some(cs64) = &mut self.compute_u64 {
                    self.used_u64_last_frame = true;
                    cs64.render(
                        device,
                        queue,
                        encoder,
                        ComputeU64RenderCtx {
                            uniform_buffer: &self.uniform_buffer,
                            fb_size: self.targets.size,
                            draw_point_size,
                            visible_chunks: &visible_chunks,
                            visible_q16_chunks: &visible_q16_chunks,
                            points_view,
                            depth_view,
                        },
                    );
                } else {
                    self.compute.render(
                        device,
                        queue,
                        encoder,
                        ComputeRenderCtx {
                            uniform_buffer: &self.uniform_buffer,
                            fb_size: self.targets.size,
                            draw_point_size,
                            visible_chunks: &visible_chunks,
                            visible_q16_chunks: &visible_q16_chunks,
                            points_view,
                            depth_view,
                        },
                    );
                }
            } else {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("pcc_points_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: points_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(BG_CLEAR_COLOR),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                if !visible_chunks.is_empty() {
                    let pipe = if draw_point_size <= EARLY_Z_FAST_POINT_SIZE_PX {
                        &self.point_pipeline_fast
                    } else {
                        &self.point_pipeline
                    };
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &self.uniform_bind_group, &[]);
                    for &(chunk, draw_count) in &visible_chunks {
                        if draw_count == 0 {
                            continue;
                        }
                        pass.set_bind_group(1, &chunk.aux_bg, &[]);
                        pass.set_vertex_buffer(0, chunk.buffer.slice(..));
                        pass.draw(0..3, 0..draw_count);
                    }
                }
                draw_quantized_chunks(
                    &mut pass,
                    &self.quantized,
                    &visible_q16_chunks,
                    &self.uniform_bind_group,
                    draw_point_size,
                );
            }
        }

        // Composite cached points texture + depth-tested 3D vector lines into final color target.
        self.targets.copy_points_to_color(encoder);
        if let Some(lbo) = &self.line_buffer {
            if self.line_vertex_count > 0 {
                self.line_pass_count += 1;
                let mut lpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("pcc_lines_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: color_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                lpass.set_pipeline(&self.line_pipeline);
                lpass.set_bind_group(0, &self.uniform_bind_group, &[]);
                lpass.set_vertex_buffer(0, lbo.slice(..));
                lpass.draw(0..self.line_vertex_count, 0..1);
            }
        }
        self.last_composited_lines_rev = Some(self.lines_revision);
        self.last_composited_points_key = Some(cache_key);
    }

    /// Composite the offscreen point-cloud texture into the active egui render pass.
    pub fn blit(&self, render_pass: &mut wgpu::RenderPass<'_>) {
        if let Some(bg) = &self.targets.blit_bind_group {
            render_pass.set_pipeline(&self.blit_pipeline);
            render_pass.set_bind_group(0, bg, &[]);
            render_pass.draw(0..3, 0..1);
        }
    }

    /// Read back the rendered offscreen RGBA8 pixels.
    pub fn readback_offscreen_rgba(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<(u32, u32, Vec<u8>)> {
        self.targets.readback_rgba(device, queue)
    }
}
