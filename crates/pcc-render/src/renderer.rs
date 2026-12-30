use crate::compute::{ComputeRasterizer, ComputeRenderCtx};
use crate::frustum::{plan_vbo_chunks, ViewFrustum};
use crate::lines::LineVertexGpu;
use crate::metrics::RenderMetrics;
use crate::targets::OffscreenTargets;
use crate::types::{
    build_lod_points, chunk_is_visible, pack_render_flags, safe_intensity_bounds, BlitUniformsGpu,
    PointVboChunk, RenderCacheKey, RenderParams, UniformsGpu, EARLY_Z_FAST_POINT_SIZE_PX,
    INTERACTIVE_LOD_BUDGET,
};
use pcc_core::CloudPointGpu;
use wgpu::util::DeviceExt;

const BG_CLEAR_COLOR: wgpu::Color = wgpu::Color {
    r: 0.003035,
    g: 0.003677,
    b: 0.005182,
    a: 1.0,
};

pub struct PointCloudRenderer {
    point_pipeline: wgpu::RenderPipeline,
    point_pipeline_fast: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    blit_pipeline: wgpu::RenderPipeline,
    compute: ComputeRasterizer,
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
    blit_uniform_buffer: wgpu::Buffer,
    blit_bind_group_layout: wgpu::BindGroupLayout,
    blit_sampler: wgpu::Sampler,
    vertex_buffers: Vec<PointVboChunk>,
    lod_vertex_buffer: Option<PointVboChunk>,
    lod_budget: usize,
    line_buffer: Option<wgpu::Buffer>,
    line_vertex_count: u32,
    points_revision: u64,
    lines_revision: u64,
    last_render_key: Option<RenderCacheKey>,
    last_composited_lines_rev: Option<u64>,
    last_composited_points_key: Option<RenderCacheKey>,
    point_pass_count: u64,
    line_pass_count: u64,
    compute_pass_count: u64,
    culled_chunks_last_frame: usize,
    drawn_chunks_last_frame: usize,
    drawn_points_last_frame: u64,
    targets: OffscreenTargets,
}

impl PointCloudRenderer {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pcc_point_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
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

        let point_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pcc_point_layout"),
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
            layout: Some(&point_layout),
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

        Self {
            point_pipeline,
            point_pipeline_fast,
            line_pipeline,
            blit_pipeline,
            compute,
            uniform_buffer,
            uniform_bind_group,
            blit_uniform_buffer,
            blit_bind_group_layout,
            blit_sampler,
            vertex_buffers: Vec::new(),
            lod_vertex_buffer: None,
            lod_budget: INTERACTIVE_LOD_BUDGET,
            line_buffer: None,
            line_vertex_count: 0,
            points_revision: 0,
            lines_revision: 0,
            last_render_key: None,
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

    /// True once the lazy compute rasterizer framebuffers have been allocated in VRAM.
    pub fn compute_buffers_allocated(&self) -> bool {
        self.compute.buffers_allocated()
    }

    /// Snapshot of renderer pass counters and tracked VRAM bytes.
    pub fn metrics(&self) -> RenderMetrics {
        let mut vram_bytes: u64 = self.vertex_buffers.iter().map(|c| c.byte_len).sum();
        if let Some(lod) = &self.lod_vertex_buffer {
            vram_bytes += lod.byte_len;
        }
        vram_bytes += self.compute.framebuffer_bytes();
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
        self.vertex_buffers.clear();
        self.lod_vertex_buffer = None;
        self.points_revision = self.points_revision.wrapping_add(1);
        self.last_render_key = None;
    }

    fn build_chunk(
        &self,
        device: &wgpu::Device,
        label: &str,
        slice: &[CloudPointGpu],
    ) -> PointVboChunk {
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
        let bytes = bytemuck::cast_slice(slice);
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytes,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE,
        });
        let storage_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}_bg")),
            layout: &self.compute.chunk_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });
        PointVboChunk {
            buffer,
            storage_bg,
            count: slice.len() as u32,
            byte_len: bytes.len() as u64,
            aabb_min,
            aabb_max,
            class_bits,
            has_non_sor,
        }
    }

    /// Incrementally append one decoded point chunk directly to VRAM.
    pub fn append_point_chunk(&mut self, device: &wgpu::Device, points: &[CloudPointGpu]) {
        if points.is_empty() {
            return;
        }
        let max_bytes = device
            .limits()
            .max_buffer_size
            .min(device.limits().max_storage_buffer_binding_size as u64);
        let Ok(chunks) = plan_vbo_chunks(points.len(), max_bytes) else {
            return;
        };
        for range in chunks {
            let idx = self.vertex_buffers.len();
            let chunk = self.build_chunk(device, &format!("pcc_point_vbo_{idx}"), &points[range]);
            self.vertex_buffers.push(chunk);
        }
        self.points_revision = self.points_revision.wrapping_add(1);
        self.last_render_key = None;
    }

    /// Build or refresh the interactive Fast-Orbit LOD VBO from the complete point slice.
    pub fn rebuild_lod_vbo(&mut self, device: &wgpu::Device, points: &[CloudPointGpu]) {
        self.lod_vertex_buffer = None;
        let max_bytes = device
            .limits()
            .max_buffer_size
            .min(device.limits().max_storage_buffer_binding_size as u64);
        let stride = std::mem::size_of::<CloudPointGpu>() as u64;
        let max_lod_pts = ((max_bytes / stride) as usize).min(self.lod_budget);
        if let Some(lod_pts) = build_lod_points(points, max_lod_pts) {
            let chunk = self.build_chunk(device, "pcc_point_lod_vbo", &lod_pts);
            self.lod_vertex_buffer = Some(chunk);
        }
    }

    /// Direct-to-VRAM chunked upload of packed `CloudPointGpu` vertices.
    pub fn upload_points(&mut self, device: &wgpu::Device, points: &[CloudPointGpu]) {
        self.clear_points();
        if points.is_empty() {
            return;
        }
        self.append_point_chunk(device, points);
        self.rebuild_lod_vbo(device, points);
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
        let points_dirty = self.last_render_key.as_ref() != Some(&cache_key);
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
            let mut visible_chunks: Vec<&PointVboChunk> = Vec::new();
            if use_lod {
                if let Some(lod) = &self.lod_vertex_buffer {
                    if chunk_is_visible(lod, &frustum, params) {
                        visible_chunks.push(lod);
                    } else {
                        self.culled_chunks_last_frame += 1;
                    }
                }
            } else {
                for chunk in &self.vertex_buffers {
                    if chunk_is_visible(chunk, &frustum, params) {
                        visible_chunks.push(chunk);
                    } else {
                        self.culled_chunks_last_frame += 1;
                    }
                }
            }
            self.drawn_chunks_last_frame = visible_chunks.len();
            self.drawn_points_last_frame = visible_chunks.iter().map(|c| c.count as u64).sum();

            let run_compute = params.use_compute_raster
                && (!self.vertex_buffers.is_empty() || self.lod_vertex_buffer.is_some());

            if run_compute {
                self.compute_pass_count += 1;
                self.compute.render(
                    device,
                    queue,
                    encoder,
                    ComputeRenderCtx {
                        uniform_buffer: &self.uniform_buffer,
                        fb_size: self.targets.size,
                        draw_point_size,
                        visible_chunks: &visible_chunks,
                        points_view,
                        depth_view,
                    },
                );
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
                    for chunk in &visible_chunks {
                        pass.set_vertex_buffer(0, chunk.buffer.slice(..));
                        pass.draw(0..3, 0..chunk.count);
                    }
                }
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
