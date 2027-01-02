//! Pure-WGSL compute-shader software rasterizer (32-bit 2-pass atomicMin + separable dilation).

use crate::quantized::QuantizedChunkVbo;
use crate::types::{ChunkMetaGpu, PointVboChunk};
use wgpu;

pub(crate) struct ComputeRenderCtx<'a> {
    pub(crate) uniform_buffer: &'a wgpu::Buffer,
    pub(crate) fb_size: [u32; 2],
    pub(crate) draw_point_size: f32,
    pub(crate) visible_chunks: &'a [(&'a PointVboChunk, u32)],
    pub(crate) visible_q16_chunks: &'a [(&'a QuantizedChunkVbo, u32)],
    pub(crate) points_view: &'a wgpu::TextureView,
    pub(crate) depth_view: &'a wgpu::TextureView,
}

/// Compute rasterizer state with lazy framebuffer allocation so VRAM is only spent when used.
pub(crate) struct ComputeRasterizer {
    cs_clear_pipeline: wgpu::ComputePipeline,
    cs_depth_pipeline: wgpu::ComputePipeline,
    cs_color_pipeline: wgpu::ComputePipeline,
    cs_depth_q16_pipeline: wgpu::ComputePipeline,
    cs_color_q16_pipeline: wgpu::ComputePipeline,
    cs_dilate_h_pipeline: wgpu::ComputePipeline,
    resolve_pipeline: wgpu::RenderPipeline,
    resolve_v_pipeline: wgpu::RenderPipeline,
    global_bgl: wgpu::BindGroupLayout,
    pub(crate) chunk_bgl: wgpu::BindGroupLayout,
    pub(crate) q16_chunk_bgl: wgpu::BindGroupLayout,
    dilate_bgl: wgpu::BindGroupLayout,
    resolve_bgl: wgpu::BindGroupLayout,
    chunk_meta_buffer: wgpu::Buffer,
    fb_size: [u32; 2],
    fb_depth: Option<wgpu::Buffer>,
    fb_color: Option<wgpu::Buffer>,
    fb_depth_tmp: Option<wgpu::Buffer>,
    fb_color_tmp: Option<wgpu::Buffer>,
    global_bg: Option<wgpu::BindGroup>,
    dilate_bg: Option<wgpu::BindGroup>,
    resolve_bg: Option<wgpu::BindGroup>,
    resolve_v_bg: Option<wgpu::BindGroup>,
}

impl ComputeRasterizer {
    pub(crate) fn new(
        device: &wgpu::Device,
        uniform_buffer: &wgpu::Buffer,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        let _ = uniform_buffer;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pcc_compute_raster_shader"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("compute_raster.wgsl"),
                    "\n",
                    include_str!("scalar_common.wgsl")
                )
                .into(),
            ),
        });
        let chunk_meta_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pcc_chunk_meta"),
            size: std::mem::size_of::<ChunkMetaGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let global_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pcc_cs_global_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let chunk_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pcc_cs_chunk_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let q16_chunk_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pcc_cs_q16_chunk_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let dilate_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pcc_cs_dilate_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pcc_resolve_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let cs_clear_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pcc_cs_clear_layout"),
            bind_group_layouts: &[&global_bgl],
            push_constant_ranges: &[],
        });
        let cs_raster_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pcc_cs_raster_layout"),
            bind_group_layouts: &[&global_bgl, &chunk_bgl],
            push_constant_ranges: &[],
        });
        let cs_raster_q16_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pcc_cs_raster_q16_layout"),
            bind_group_layouts: &[&global_bgl, &q16_chunk_bgl],
            push_constant_ranges: &[],
        });
        let cs_dilate_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pcc_cs_dilate_layout"),
            bind_group_layouts: &[&dilate_bgl],
            push_constant_ranges: &[],
        });
        let resolve_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pcc_resolve_layout"),
            bind_group_layouts: &[&resolve_bgl],
            push_constant_ranges: &[],
        });

        let cs_clear_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pcc_cs_clear"),
            layout: Some(&cs_clear_layout),
            module: &shader,
            entry_point: Some("cs_clear"),
            compilation_options: Default::default(),
            cache: None,
        });
        let cs_depth_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pcc_cs_depth"),
            layout: Some(&cs_raster_layout),
            module: &shader,
            entry_point: Some("cs_depth"),
            compilation_options: Default::default(),
            cache: None,
        });
        let cs_color_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pcc_cs_color"),
            layout: Some(&cs_raster_layout),
            module: &shader,
            entry_point: Some("cs_color"),
            compilation_options: Default::default(),
            cache: None,
        });
        let cs_depth_q16_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("pcc_cs_depth_q16"),
                layout: Some(&cs_raster_q16_layout),
                module: &shader,
                entry_point: Some("cs_depth_q16"),
                compilation_options: Default::default(),
                cache: None,
            });
        let cs_color_q16_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("pcc_cs_color_q16"),
                layout: Some(&cs_raster_q16_layout),
                module: &shader,
                entry_point: Some("cs_color_q16"),
                compilation_options: Default::default(),
                cache: None,
            });
        let cs_dilate_h_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("pcc_cs_dilate_h"),
                layout: Some(&cs_dilate_layout),
                module: &shader,
                entry_point: Some("cs_dilate_h"),
                compilation_options: Default::default(),
                cache: None,
            });

        let make_resolve = |label: &str, entry: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&resolve_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_resolve"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::Always,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview: None,
                cache: None,
            })
        };

        let resolve_pipeline = make_resolve("pcc_resolve_pipeline", "fs_resolve");
        let resolve_v_pipeline = make_resolve("pcc_resolve_v_pipeline", "fs_resolve_v");

        Self {
            cs_clear_pipeline,
            cs_depth_pipeline,
            cs_color_pipeline,
            cs_depth_q16_pipeline,
            cs_color_q16_pipeline,
            cs_dilate_h_pipeline,
            resolve_pipeline,
            resolve_v_pipeline,
            global_bgl,
            chunk_bgl,
            q16_chunk_bgl,
            dilate_bgl,
            resolve_bgl,
            chunk_meta_buffer,
            fb_size: [0, 0],
            fb_depth: None,
            fb_color: None,
            fb_depth_tmp: None,
            fb_color_tmp: None,
            global_bg: None,
            dilate_bg: None,
            resolve_bg: None,
            resolve_v_bg: None,
        }
    }

    pub(crate) fn buffers_allocated(&self) -> bool {
        self.fb_depth.is_some() && self.fb_color.is_some()
    }

    pub(crate) fn framebuffer_bytes(&self) -> u64 {
        if !self.buffers_allocated() {
            return 0;
        }
        let pixels = (self.fb_size[0] as u64) * (self.fb_size[1] as u64);
        let base = pixels * 8; // depth + color u32
        let tmp = if self.fb_depth_tmp.is_some() {
            pixels * 8
        } else {
            0
        };
        base + tmp
    }

    pub(crate) fn ensure_framebuffers(
        &mut self,
        device: &wgpu::Device,
        uniform_buffer: &wgpu::Buffer,
        size: [u32; 2],
        need_separable: bool,
    ) {
        let w = size[0].max(1);
        let h = size[1].max(1);
        let size_changed = self.fb_size != [w, h] || self.fb_depth.is_none();
        if size_changed {
            self.fb_size = [w, h];
            let fb_bytes = ((w as u64) * (h as u64) * 4).max(4);
            let fb_depth = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pcc_cs_fb_depth"),
                size: fb_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let fb_color = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pcc_cs_fb_color"),
                size: fb_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let global_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("pcc_cs_global_bg"),
                layout: &self.global_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.chunk_meta_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: fb_depth.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: fb_color.as_entire_binding(),
                    },
                ],
            });
            let resolve_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("pcc_resolve_bg"),
                layout: &self.resolve_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.chunk_meta_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: fb_depth.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: fb_color.as_entire_binding(),
                    },
                ],
            });
            self.fb_depth = Some(fb_depth);
            self.fb_color = Some(fb_color);
            self.global_bg = Some(global_bg);
            self.resolve_bg = Some(resolve_bg);
            self.fb_depth_tmp = None;
            self.fb_color_tmp = None;
            self.dilate_bg = None;
            self.resolve_v_bg = None;
        }

        if need_separable && self.fb_depth_tmp.is_none() {
            if let (Some(fb_depth), Some(fb_color)) = (&self.fb_depth, &self.fb_color) {
                let fb_bytes = ((w as u64) * (h as u64) * 4).max(4);
                let fb_depth_tmp = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("pcc_cs_fb_depth_tmp"),
                    size: fb_bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let fb_color_tmp = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("pcc_cs_fb_color_tmp"),
                    size: fb_bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let dilate_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("pcc_cs_dilate_bg"),
                    layout: &self.dilate_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.chunk_meta_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: fb_depth.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: fb_color.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: fb_depth_tmp.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: fb_color_tmp.as_entire_binding(),
                        },
                    ],
                });
                let resolve_v_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("pcc_resolve_v_bg"),
                    layout: &self.resolve_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.chunk_meta_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: fb_depth_tmp.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: fb_color_tmp.as_entire_binding(),
                        },
                    ],
                });
                self.fb_depth_tmp = Some(fb_depth_tmp);
                self.fb_color_tmp = Some(fb_color_tmp);
                self.dilate_bg = Some(dilate_bg);
                self.resolve_v_bg = Some(resolve_v_bg);
            }
        }
    }

    pub(crate) fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ctx: ComputeRenderCtx<'_>,
    ) {
        let ComputeRenderCtx {
            uniform_buffer,
            fb_size,
            draw_point_size,
            visible_chunks,
            visible_q16_chunks,
            points_view,
            depth_view,
        } = ctx;
        let radius = ((draw_point_size - 1.0) * 0.5).round().clamp(0.0, 7.0) as i32;
        let use_separable = radius >= 3;
        self.ensure_framebuffers(device, uniform_buffer, fb_size, use_separable);

        let [fb_w, fb_h] = fb_size;
        if let Some(global_bg) = &self.global_bg {
            let fb_meta = ChunkMetaGpu {
                point_count: 0,
                fb_width: fb_w,
                fb_height: fb_h,
                point_size: draw_point_size,
            };
            queue.write_buffer(&self.chunk_meta_buffer, 0, bytemuck::bytes_of(&fb_meta));

            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pcc_cs_clear_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.cs_clear_pipeline);
            cpass.set_bind_group(0, global_bg, &[]);
            cpass.dispatch_workgroups((fb_w * fb_h).div_ceil(256), 1, 1);
            drop(cpass);

            let mut dpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pcc_cs_depth_pass"),
                timestamp_writes: None,
            });
            dpass.set_bind_group(0, global_bg, &[]);
            if !visible_chunks.is_empty() {
                dpass.set_pipeline(&self.cs_depth_pipeline);
                for &(chunk, draw_count) in visible_chunks {
                    if draw_count == 0 {
                        continue;
                    }
                    let cm = ChunkMetaGpu {
                        point_count: draw_count,
                        fb_width: fb_w,
                        fb_height: fb_h,
                        point_size: draw_point_size,
                    };
                    queue.write_buffer(&chunk.meta_buffer, 0, bytemuck::bytes_of(&cm));
                    dpass.set_bind_group(1, &chunk.storage_bg, &[]);
                    dpass.dispatch_workgroups(draw_count.div_ceil(256), 1, 1);
                }
            }
            if !visible_q16_chunks.is_empty() {
                dpass.set_pipeline(&self.cs_depth_q16_pipeline);
                for &(qchunk, draw_count) in visible_q16_chunks {
                    if draw_count == 0 {
                        continue;
                    }
                    let cm = ChunkMetaGpu {
                        point_count: draw_count,
                        fb_width: fb_w,
                        fb_height: fb_h,
                        point_size: draw_point_size,
                    };
                    queue.write_buffer(
                        &qchunk.meta_buffer,
                        qchunk.meta_offset,
                        bytemuck::bytes_of(&cm),
                    );
                    dpass.set_bind_group(1, &qchunk.storage_bg, &[]);
                    dpass.dispatch_workgroups(draw_count.div_ceil(256), 1, 1);
                }
            }
            drop(dpass);

            let mut colpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pcc_cs_color_pass"),
                timestamp_writes: None,
            });
            colpass.set_bind_group(0, global_bg, &[]);
            if !visible_chunks.is_empty() {
                colpass.set_pipeline(&self.cs_color_pipeline);
                for &(chunk, draw_count) in visible_chunks {
                    if draw_count == 0 {
                        continue;
                    }
                    colpass.set_bind_group(1, &chunk.storage_bg, &[]);
                    colpass.dispatch_workgroups(draw_count.div_ceil(256), 1, 1);
                }
            }
            if !visible_q16_chunks.is_empty() {
                colpass.set_pipeline(&self.cs_color_q16_pipeline);
                for &(qchunk, draw_count) in visible_q16_chunks {
                    if draw_count == 0 {
                        continue;
                    }
                    colpass.set_bind_group(1, &qchunk.storage_bg, &[]);
                    colpass.dispatch_workgroups(draw_count.div_ceil(256), 1, 1);
                }
            }
            drop(colpass);

            if use_separable {
                if let Some(dil_bg) = &self.dilate_bg {
                    let mut hpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("pcc_cs_dilate_h_pass"),
                        timestamp_writes: None,
                    });
                    hpass.set_pipeline(&self.cs_dilate_h_pipeline);
                    hpass.set_bind_group(0, dil_bg, &[]);
                    hpass.dispatch_workgroups(fb_w.div_ceil(16), fb_h.div_ceil(16), 1);
                }
            }
        }

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("pcc_compute_resolve_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: points_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.003035,
                        g: 0.003677,
                        b: 0.005182,
                        a: 1.0,
                    }),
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
        if use_separable {
            if let Some(res_bg) = &self.resolve_v_bg {
                pass.set_pipeline(&self.resolve_v_pipeline);
                pass.set_bind_group(0, res_bg, &[]);
                pass.draw(0..3, 0..1);
            }
        } else if let Some(res_bg) = &self.resolve_bg {
            pass.set_pipeline(&self.resolve_pipeline);
            pass.set_bind_group(0, res_bg, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}
