//! Single-pass 64-bit `atomicMin` compute rasterizer (Vulkan / DX12 / Metal MSL 2.4+).
//! Automatically instantiated only when `SHADER_INT64 | SHADER_INT64_ATOMIC_MIN_MAX` are enabled.

use crate::quantized::QuantizedChunkVbo;
use crate::types::{ChunkMetaGpu, PointVboChunk};
use wgpu;

pub(crate) struct ComputeU64RenderCtx<'a> {
    pub(crate) uniform_buffer: &'a wgpu::Buffer,
    pub(crate) fb_size: [u32; 2],
    pub(crate) draw_point_size: f32,
    pub(crate) visible_chunks: &'a [(&'a PointVboChunk, u32)],
    pub(crate) visible_q16_chunks: &'a [(&'a QuantizedChunkVbo, u32)],
    pub(crate) points_view: &'a wgpu::TextureView,
    pub(crate) depth_view: &'a wgpu::TextureView,
}

pub(crate) struct ComputeRasterizerU64 {
    cs_clear: wgpu::ComputePipeline,
    cs_raster: wgpu::ComputePipeline,
    cs_raster_q16: wgpu::ComputePipeline,
    cs_dilate_h: wgpu::ComputePipeline,
    resolve: wgpu::RenderPipeline,
    resolve_v: wgpu::RenderPipeline,
    clear_bgl: wgpu::BindGroupLayout,
    global_bgl: wgpu::BindGroupLayout,
    pub(crate) chunk_bgl: wgpu::BindGroupLayout,
    pub(crate) q16_chunk_bgl: wgpu::BindGroupLayout,
    dilate_bgl: wgpu::BindGroupLayout,
    resolve_bgl: wgpu::BindGroupLayout,
    fb_meta_buffer: wgpu::Buffer,
    fb_size: [u32; 2],
    fb_packed: Option<wgpu::Buffer>,
    fb_tmp: Option<wgpu::Buffer>,
    clear_bg: Option<wgpu::BindGroup>,
    global_bg: Option<wgpu::BindGroup>,
    dilate_bg: Option<wgpu::BindGroup>,
    resolve_bg: Option<wgpu::BindGroup>,
    resolve_v_bg: Option<wgpu::BindGroup>,
}

impl ComputeRasterizerU64 {
    pub(crate) fn is_supported(device: &wgpu::Device) -> bool {
        let f = device.features();
        f.contains(wgpu::Features::SHADER_INT64)
            && f.contains(wgpu::Features::SHADER_INT64_ATOMIC_MIN_MAX)
    }

    pub(crate) fn new(device: &wgpu::Device, color_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pcc_compute_raster_u64_shader"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("compute_raster_u64.wgsl"),
                    "\n",
                    include_str!("scalar_common.wgsl")
                )
                .into(),
            ),
        });
        let fb_meta_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pcc_cs_u64_fb_meta"),
            size: std::mem::size_of::<ChunkMetaGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let u_entry = |binding: u32, vis: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: vis,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let s_entry =
            |binding: u32, vis: wgpu::ShaderStages, read_only: bool| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: vis,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            };

        let clear_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pcc_cs_u64_clear_bgl"),
            entries: &[
                u_entry(0, wgpu::ShaderStages::COMPUTE),
                s_entry(1, wgpu::ShaderStages::COMPUTE, false),
            ],
        });
        let global_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pcc_cs_u64_global_bgl"),
            entries: &[
                u_entry(0, wgpu::ShaderStages::COMPUTE),
                u_entry(1, wgpu::ShaderStages::COMPUTE),
                s_entry(2, wgpu::ShaderStages::COMPUTE, false),
            ],
        });
        let chunk_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pcc_cs_u64_chunk_bgl"),
            entries: &[
                s_entry(0, wgpu::ShaderStages::COMPUTE, true),
                u_entry(1, wgpu::ShaderStages::COMPUTE),
                s_entry(3, wgpu::ShaderStages::COMPUTE, true),
            ],
        });
        let q16_chunk_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pcc_cs_u64_q16_chunk_bgl"),
            entries: &[
                s_entry(0, wgpu::ShaderStages::COMPUTE, true),
                u_entry(1, wgpu::ShaderStages::COMPUTE),
                u_entry(2, wgpu::ShaderStages::COMPUTE),
                s_entry(3, wgpu::ShaderStages::COMPUTE, true),
            ],
        });
        let dilate_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pcc_cs_u64_dilate_bgl"),
            entries: &[
                u_entry(0, wgpu::ShaderStages::COMPUTE),
                s_entry(1, wgpu::ShaderStages::COMPUTE, true),
                s_entry(2, wgpu::ShaderStages::COMPUTE, false),
            ],
        });
        let resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pcc_cs_u64_resolve_bgl"),
            entries: &[
                u_entry(0, wgpu::ShaderStages::FRAGMENT),
                s_entry(1, wgpu::ShaderStages::FRAGMENT, true),
            ],
        });

        let make_cs = |label: &str, entry: &str, bgls: &[&wgpu::BindGroupLayout]| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(&format!("{label}_layout")),
                bind_group_layouts: bgls,
                push_constant_ranges: &[],
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let cs_clear = make_cs("pcc_cs_u64_clear", "cs_clear_u64", &[&clear_bgl]);
        let cs_raster = make_cs(
            "pcc_cs_u64_raster",
            "cs_raster_u64",
            &[&global_bgl, &chunk_bgl],
        );
        let cs_raster_q16 = make_cs(
            "pcc_cs_u64_raster_q16",
            "cs_raster_u64_q16",
            &[&global_bgl, &q16_chunk_bgl],
        );
        let cs_dilate_h = make_cs("pcc_cs_u64_dilate_h", "cs_dilate_h_u64", &[&dilate_bgl]);

        let resolve_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pcc_cs_u64_resolve_layout"),
            bind_group_layouts: &[&resolve_bgl],
            push_constant_ranges: &[],
        });
        let make_res = |label: &str, entry: &str| {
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
        let resolve = make_res("pcc_cs_u64_resolve", "fs_resolve_u64");
        let resolve_v = make_res("pcc_cs_u64_resolve_v", "fs_resolve_v_u64");

        Self {
            cs_clear,
            cs_raster,
            cs_raster_q16,
            cs_dilate_h,
            resolve,
            resolve_v,
            clear_bgl,
            global_bgl,
            chunk_bgl,
            q16_chunk_bgl,
            dilate_bgl,
            resolve_bgl,
            fb_meta_buffer,
            fb_size: [0, 0],
            fb_packed: None,
            fb_tmp: None,
            clear_bg: None,
            global_bg: None,
            dilate_bg: None,
            resolve_bg: None,
            resolve_v_bg: None,
        }
    }

    pub(crate) fn buffers_allocated(&self) -> bool {
        self.fb_packed.is_some()
    }

    pub(crate) fn framebuffer_bytes(&self) -> u64 {
        if !self.buffers_allocated() {
            return 0;
        }
        let pixels = (self.fb_size[0] as u64) * (self.fb_size[1] as u64);
        pixels * 8 * if self.fb_tmp.is_some() { 2 } else { 1 }
    }

    fn ensure_framebuffers(
        &mut self,
        device: &wgpu::Device,
        uniform_buffer: &wgpu::Buffer,
        size: [u32; 2],
        need_separable: bool,
    ) {
        let w = size[0].max(1);
        let h = size[1].max(1);
        if self.fb_size != [w, h] || self.fb_packed.is_none() {
            self.fb_size = [w, h];
            let bytes = ((w as u64) * (h as u64) * 8).max(8);
            let fb_packed = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pcc_cs_u64_fb_packed"),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let clear_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("pcc_cs_u64_clear_bg"),
                layout: &self.clear_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.fb_meta_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: fb_packed.as_entire_binding(),
                    },
                ],
            });
            let global_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("pcc_cs_u64_global_bg"),
                layout: &self.global_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.fb_meta_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: fb_packed.as_entire_binding(),
                    },
                ],
            });
            let resolve_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("pcc_cs_u64_resolve_bg"),
                layout: &self.resolve_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.fb_meta_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: fb_packed.as_entire_binding(),
                    },
                ],
            });
            self.fb_packed = Some(fb_packed);
            self.clear_bg = Some(clear_bg);
            self.global_bg = Some(global_bg);
            self.resolve_bg = Some(resolve_bg);
            self.fb_tmp = None;
            self.dilate_bg = None;
            self.resolve_v_bg = None;
        }
        if need_separable && self.fb_tmp.is_none() {
            if let Some(fb_packed) = &self.fb_packed {
                let bytes = ((w as u64) * (h as u64) * 8).max(8);
                let fb_tmp = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("pcc_cs_u64_fb_tmp"),
                    size: bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let dilate_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("pcc_cs_u64_dilate_bg"),
                    layout: &self.dilate_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.fb_meta_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: fb_packed.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: fb_tmp.as_entire_binding(),
                        },
                    ],
                });
                let resolve_v_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("pcc_cs_u64_resolve_v_bg"),
                    layout: &self.resolve_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.fb_meta_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: fb_tmp.as_entire_binding(),
                        },
                    ],
                });
                self.fb_tmp = Some(fb_tmp);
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
        ctx: ComputeU64RenderCtx<'_>,
    ) {
        let ComputeU64RenderCtx {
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
        let fb_meta = ChunkMetaGpu {
            point_count: 0,
            fb_width: fb_w,
            fb_height: fb_h,
            point_size: draw_point_size,
        };
        queue.write_buffer(&self.fb_meta_buffer, 0, bytemuck::bytes_of(&fb_meta));

        if let (Some(clear_bg), Some(global_bg)) = (&self.clear_bg, &self.global_bg) {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pcc_cs_u64_clear_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.cs_clear);
            cpass.set_bind_group(0, clear_bg, &[]);
            cpass.dispatch_workgroups((fb_w * fb_h).div_ceil(256), 1, 1);
            drop(cpass);

            let mut rpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pcc_cs_u64_raster_pass"),
                timestamp_writes: None,
            });
            rpass.set_bind_group(0, global_bg, &[]);
            if !visible_chunks.is_empty() {
                rpass.set_pipeline(&self.cs_raster);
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
                    if let Some(bg) = &chunk.storage_u64_bg {
                        rpass.set_bind_group(1, bg, &[]);
                        rpass.dispatch_workgroups(draw_count.div_ceil(256), 1, 1);
                    }
                }
            }
            if !visible_q16_chunks.is_empty() {
                rpass.set_pipeline(&self.cs_raster_q16);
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
                    if let Some(bg) = &qchunk.storage_u64_bg {
                        rpass.set_bind_group(1, bg, &[]);
                        rpass.dispatch_workgroups(draw_count.div_ceil(256), 1, 1);
                    }
                }
            }
            drop(rpass);

            if use_separable {
                if let Some(dil_bg) = &self.dilate_bg {
                    let mut hpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("pcc_cs_u64_dilate_h_pass"),
                        timestamp_writes: None,
                    });
                    hpass.set_pipeline(&self.cs_dilate_h);
                    hpass.set_bind_group(0, dil_bg, &[]);
                    hpass.dispatch_workgroups(fb_w.div_ceil(16), fb_h.div_ceil(16), 1);
                }
            }
        }

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("pcc_cs_u64_resolve_pass"),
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
            if let Some(bg) = &self.resolve_v_bg {
                pass.set_pipeline(&self.resolve_v);
                pass.set_bind_group(0, bg, &[]);
                pass.draw(0..3, 0..1);
            }
        } else if let Some(bg) = &self.resolve_bg {
            pass.set_pipeline(&self.resolve);
            pass.set_bind_group(0, bg, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}
