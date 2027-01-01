//! Lazy per-chunk `aux_u32` GPU storage buffers for non-mutating scalar-field rendering.
//!
//! Default RGB/Intensity/Elevation/ASPRS modes bind one shared 4-byte dummy buffer containing
//! `SCALAR_NODATA_U32` (`0x7FC0_0001u32`) so default rendering incurs 0 B/pt VRAM overhead.

use crate::renderer::PointCloudRenderer;
use crate::types::ChunkAuxSource;
use pcc_core::{SpatialIndex, SCALAR_NODATA_U32};
use wgpu::util::DeviceExt;

pub(crate) fn create_aux_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pcc_aux_bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    })
}

pub(crate) fn create_dummy_aux_buffer(device: &wgpu::Device) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("pcc_dummy_aux_u32"),
        contents: bytemuck::bytes_of(&SCALAR_NODATA_U32),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

pub(crate) fn build_point_aux_bg(
    device: &wgpu::Device,
    aux_bgl: &wgpu::BindGroupLayout,
    label: &str,
    aux_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout: aux_bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: aux_buf.as_entire_binding(),
        }],
    })
}

pub(crate) fn build_cs_chunk_bg(
    device: &wgpu::Device,
    chunk_bgl: &wgpu::BindGroupLayout,
    label: &str,
    vbo: &wgpu::Buffer,
    meta: &wgpu::Buffer,
    aux_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout: chunk_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: vbo.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: meta.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: aux_buf.as_entire_binding(),
            },
        ],
    })
}

pub(crate) fn build_q16_chunk_bg(
    device: &wgpu::Device,
    q16_bgl: &wgpu::BindGroupLayout,
    label: &str,
    ubuf: &wgpu::Buffer,
    aux_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout: q16_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: ubuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: aux_buf.as_entire_binding(),
            },
        ],
    })
}

pub(crate) fn build_q16_cs_bg(
    device: &wgpu::Device,
    cs_q16_bgl: &wgpu::BindGroupLayout,
    label: &str,
    vbo: &wgpu::Buffer,
    meta: &wgpu::Buffer,
    ubuf: &wgpu::Buffer,
    aux_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout: cs_q16_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: vbo.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: meta.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: ubuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: aux_buf.as_entire_binding(),
            },
        ],
    })
}

pub(crate) fn gather_chunk_aux(
    source: ChunkAuxSource,
    count: u32,
    aux_u32: &[u32],
    spatial_index: Option<&SpatialIndex>,
) -> Option<Vec<u32>> {
    let n = count as usize;
    if n == 0 || aux_u32.is_empty() {
        return None;
    }
    match source {
        ChunkAuxSource::None => None,
        ChunkAuxSource::Linear { start, len } => {
            if len != n {
                return None;
            }
            let end = start.saturating_add(n);
            if end <= aux_u32.len() {
                Some(aux_u32[start..end].to_vec())
            } else if start < aux_u32.len() {
                let mut out = vec![SCALAR_NODATA_U32; n];
                let copy_len = aux_u32.len() - start;
                out[..copy_len].copy_from_slice(&aux_u32[start..]);
                Some(out)
            } else {
                None
            }
        }
        ChunkAuxSource::SpatialChunk(ci) => {
            let idx = spatial_index?;
            let meta = idx.chunks.get(ci)?;
            let slice = idx.point_indices.get(meta.index_range.clone())?;
            if slice.len() != n {
                return None;
            }
            let out: Vec<u32> = slice
                .iter()
                .map(|&pt_i| {
                    aux_u32
                        .get(pt_i as usize)
                        .copied()
                        .unwrap_or(SCALAR_NODATA_U32)
                })
                .collect();
            Some(out)
        }
        ChunkAuxSource::LodStride { total_len, cap } => {
            if cap != n || total_len == 0 || aux_u32.len() < total_len {
                return None;
            }
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let src_i = ((i as u128 * total_len as u128) / n as u128) as usize;
                out.push(aux_u32[src_i]);
            }
            Some(out)
        }
    }
}

fn create_aux_buffer(device: &wgpu::Device, label: &str, values: &[u32]) -> (wgpu::Buffer, u64) {
    let bytes = bytemuck::cast_slice(values);
    let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytes,
        usage: wgpu::BufferUsages::STORAGE,
    });
    (buf, bytes.len() as u64)
}

impl PointCloudRenderer {
    /// Lazily attach offset-shifted `aux_u32` scalar buffers (`4 B/pt`) matching each chunk.
    /// Chunks without a mapping (e.g. unmaterialized COPC octree nodes) stay bound to the
    /// shared 4-byte `SCALAR_NODATA_U32` dummy buffer.
    pub fn set_scalar_aux(
        &mut self,
        device: &wgpu::Device,
        aux_u32: &[u32],
        spatial_index: Option<&SpatialIndex>,
    ) {
        let mut uploaded_any = false;
        let aux_bgl = &self.aux_bgl;
        let cs32_chunk_bgl = &self.compute.chunk_bgl;
        let cs32_q16_bgl = &self.compute.q16_chunk_bgl;
        let cs64_chunk_bgl = self.compute_u64.as_ref().map(|c| &c.chunk_bgl);
        let cs64_q16_bgl = self.compute_u64.as_ref().map(|c| &c.q16_chunk_bgl);
        let q16_bgl = &self.quantized.chunk_bgl;
        let dummy = &self.dummy_aux_buffer;

        for (i, chunk) in self.vertex_buffers.iter_mut().enumerate() {
            let label = format!("pcc_vbo_aux_{i}");
            let (new_buf, new_len, bind_ref) =
                match gather_chunk_aux(chunk.aux_source, chunk.count, aux_u32, spatial_index) {
                    Some(vals) => {
                        let (buf, len) = create_aux_buffer(device, &label, &vals);
                        uploaded_any = true;
                        (Some(buf), len, true)
                    }
                    None => (None, 0, false),
                };
            chunk.aux_buffer = new_buf;
            chunk.aux_byte_len = new_len;
            let active = if bind_ref {
                chunk.aux_buffer.as_ref().unwrap_or(dummy)
            } else {
                dummy
            };
            chunk.aux_bg = build_point_aux_bg(device, aux_bgl, &format!("{label}_bg"), active);
            chunk.storage_bg = build_cs_chunk_bg(
                device,
                cs32_chunk_bgl,
                &format!("{label}_cs32_bg"),
                &chunk.buffer,
                &chunk.meta_buffer,
                active,
            );
            chunk.storage_u64_bg = cs64_chunk_bgl.map(|bgl| {
                build_cs_chunk_bg(
                    device,
                    bgl,
                    &format!("{label}_cs64_bg"),
                    &chunk.buffer,
                    &chunk.meta_buffer,
                    active,
                )
            });
        }

        for (i, qchunk) in self.quantized_chunks.iter_mut().enumerate() {
            let label = format!("pcc_q16_aux_{i}");
            let (new_buf, new_len, bind_ref) =
                match gather_chunk_aux(qchunk.aux_source, qchunk.count, aux_u32, spatial_index) {
                    Some(vals) => {
                        let (buf, len) = create_aux_buffer(device, &label, &vals);
                        uploaded_any = true;
                        (Some(buf), len, true)
                    }
                    None => (None, 0, false),
                };
            qchunk.aux_buffer = new_buf;
            qchunk.aux_byte_len = new_len;
            let active = if bind_ref {
                qchunk.aux_buffer.as_ref().unwrap_or(dummy)
            } else {
                dummy
            };
            qchunk.uniform_bind_group = build_q16_chunk_bg(
                device,
                q16_bgl,
                &format!("{label}_bg"),
                &qchunk.uniform_buffer,
                active,
            );
            qchunk.storage_bg = build_q16_cs_bg(
                device,
                cs32_q16_bgl,
                &format!("{label}_cs32_bg"),
                &qchunk.buffer,
                &qchunk.meta_buffer,
                &qchunk.uniform_buffer,
                active,
            );
            qchunk.storage_u64_bg = cs64_q16_bgl.map(|bgl| {
                build_q16_cs_bg(
                    device,
                    bgl,
                    &format!("{label}_cs64_bg"),
                    &qchunk.buffer,
                    &qchunk.meta_buffer,
                    &qchunk.uniform_buffer,
                    active,
                )
            });
        }

        if let Some(lod) = self.lod_vertex_buffer.as_mut() {
            let (new_buf, new_len, bind_ref) =
                match gather_chunk_aux(lod.aux_source, lod.count, aux_u32, spatial_index) {
                    Some(vals) => {
                        let (buf, len) = create_aux_buffer(device, "pcc_lod_aux", &vals);
                        uploaded_any = true;
                        (Some(buf), len, true)
                    }
                    None => (None, 0, false),
                };
            lod.aux_buffer = new_buf;
            lod.aux_byte_len = new_len;
            let active = if bind_ref {
                lod.aux_buffer.as_ref().unwrap_or(dummy)
            } else {
                dummy
            };
            lod.aux_bg = build_point_aux_bg(device, aux_bgl, "pcc_lod_aux_bg", active);
            lod.storage_bg = build_cs_chunk_bg(
                device,
                cs32_chunk_bgl,
                "pcc_lod_aux_cs32_bg",
                &lod.buffer,
                &lod.meta_buffer,
                active,
            );
            lod.storage_u64_bg = cs64_chunk_bgl.map(|bgl| {
                build_cs_chunk_bg(
                    device,
                    bgl,
                    "pcc_lod_aux_cs64_bg",
                    &lod.buffer,
                    &lod.meta_buffer,
                    active,
                )
            });
        }

        if uploaded_any {
            self.aux_upload_count = self.aux_upload_count.wrapping_add(1);
        }
        self.points_revision = self.points_revision.wrapping_add(1);
        self.last_render_key = None;
    }

    /// Release all per-chunk `aux_u32` buffers and rebind every chunk to the shared 4-byte dummy.
    pub fn clear_scalar_aux(&mut self, device: &wgpu::Device) {
        let aux_bgl = &self.aux_bgl;
        let cs32_chunk_bgl = &self.compute.chunk_bgl;
        let cs32_q16_bgl = &self.compute.q16_chunk_bgl;
        let cs64_chunk_bgl = self.compute_u64.as_ref().map(|c| &c.chunk_bgl);
        let cs64_q16_bgl = self.compute_u64.as_ref().map(|c| &c.q16_chunk_bgl);
        let q16_bgl = &self.quantized.chunk_bgl;
        let dummy = &self.dummy_aux_buffer;

        for (i, chunk) in self.vertex_buffers.iter_mut().enumerate() {
            if chunk.aux_buffer.is_some() {
                chunk.aux_buffer = None;
                chunk.aux_byte_len = 0;
                chunk.aux_bg =
                    build_point_aux_bg(device, aux_bgl, &format!("pcc_vbo_{i}_dummy_bg"), dummy);
                chunk.storage_bg = build_cs_chunk_bg(
                    device,
                    cs32_chunk_bgl,
                    &format!("pcc_vbo_{i}_cs32_dummy_bg"),
                    &chunk.buffer,
                    &chunk.meta_buffer,
                    dummy,
                );
                chunk.storage_u64_bg = cs64_chunk_bgl.map(|bgl| {
                    build_cs_chunk_bg(
                        device,
                        bgl,
                        &format!("pcc_vbo_{i}_cs64_dummy_bg"),
                        &chunk.buffer,
                        &chunk.meta_buffer,
                        dummy,
                    )
                });
            }
        }
        for (i, qchunk) in self.quantized_chunks.iter_mut().enumerate() {
            if qchunk.aux_buffer.is_some() {
                qchunk.aux_buffer = None;
                qchunk.aux_byte_len = 0;
                qchunk.uniform_bind_group = build_q16_chunk_bg(
                    device,
                    q16_bgl,
                    &format!("pcc_q16_{i}_dummy_bg"),
                    &qchunk.uniform_buffer,
                    dummy,
                );
                qchunk.storage_bg = build_q16_cs_bg(
                    device,
                    cs32_q16_bgl,
                    &format!("pcc_q16_{i}_cs32_dummy_bg"),
                    &qchunk.buffer,
                    &qchunk.meta_buffer,
                    &qchunk.uniform_buffer,
                    dummy,
                );
                qchunk.storage_u64_bg = cs64_q16_bgl.map(|bgl| {
                    build_q16_cs_bg(
                        device,
                        bgl,
                        &format!("pcc_q16_{i}_cs64_dummy_bg"),
                        &qchunk.buffer,
                        &qchunk.meta_buffer,
                        &qchunk.uniform_buffer,
                        dummy,
                    )
                });
            }
        }
        if let Some(lod) = self.lod_vertex_buffer.as_mut() {
            if lod.aux_buffer.is_some() {
                lod.aux_buffer = None;
                lod.aux_byte_len = 0;
                lod.aux_bg = build_point_aux_bg(device, aux_bgl, "pcc_lod_dummy_bg", dummy);
                lod.storage_bg = build_cs_chunk_bg(
                    device,
                    cs32_chunk_bgl,
                    "pcc_lod_cs32_dummy_bg",
                    &lod.buffer,
                    &lod.meta_buffer,
                    dummy,
                );
                lod.storage_u64_bg = cs64_chunk_bgl.map(|bgl| {
                    build_cs_chunk_bg(
                        device,
                        bgl,
                        "pcc_lod_cs64_dummy_bg",
                        &lod.buffer,
                        &lod.meta_buffer,
                        dummy,
                    )
                });
            }
        }
        self.points_revision = self.points_revision.wrapping_add(1);
        self.last_render_key = None;
    }

    /// Total VRAM bytes currently allocated for lazy per-chunk `aux_u32` buffers.
    pub fn aux_vram_bytes(&self) -> u64 {
        let mut total: u64 = self.vertex_buffers.iter().map(|c| c.aux_byte_len).sum();
        total += self
            .quantized_chunks
            .iter()
            .map(|c| c.aux_byte_len)
            .sum::<u64>();
        total += self
            .copc_chunks
            .values()
            .map(|c| c.aux_byte_len)
            .sum::<u64>();
        if let Some(lod) = &self.lod_vertex_buffer {
            total += lod.aux_byte_len;
        }
        total
    }

    /// Number of `set_scalar_aux` calls that actually uploaded one or more GPU buffers.
    pub fn aux_upload_count(&self) -> u64 {
        self.aux_upload_count
    }
}
