//! Lazy per-chunk `aux_u32` GPU storage buffers for non-mutating scalar-field rendering.
//!
//! Default RGB/Intensity/Elevation/ASPRS modes bind one shared 4-byte dummy buffer containing
//! `SCALAR_NODATA_U32` (`0x7FC0_0001u32`) so default rendering incurs 0 B/pt VRAM overhead.

use crate::quantized::{ChunkQ16UniformGpu, QuantizedChunkVbo};
use crate::renderer::PointCloudRenderer;
use crate::types::{ChunkAuxSource, ChunkMetaGpu, PointVboChunk};
use pcc_core::{PccError, Result, SpatialIndex, SCALAR_NODATA_U32};
use std::num::NonZeroU64;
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
    uniform_offset: u64,
    aux_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    let u_size = NonZeroU64::new(std::mem::size_of::<ChunkQ16UniformGpu>() as u64);
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout: q16_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: ubuf,
                    offset: uniform_offset,
                    size: u_size,
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: aux_buf.as_entire_binding(),
            },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_q16_cs_bg(
    device: &wgpu::Device,
    cs_q16_bgl: &wgpu::BindGroupLayout,
    label: &str,
    vbo: &wgpu::Buffer,
    byte_offset: u64,
    byte_len: u64,
    meta: &wgpu::Buffer,
    meta_offset: u64,
    ubuf: &wgpu::Buffer,
    uniform_offset: u64,
    aux_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    let u_size = NonZeroU64::new(std::mem::size_of::<ChunkQ16UniformGpu>() as u64);
    let m_size = NonZeroU64::new(std::mem::size_of::<ChunkMetaGpu>() as u64);
    let v_size = NonZeroU64::new(byte_len);
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout: cs_q16_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: vbo,
                    offset: byte_offset,
                    size: v_size,
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: meta,
                    offset: meta_offset,
                    size: m_size,
                }),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: ubuf,
                    offset: uniform_offset,
                    size: u_size,
                }),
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
            let end = start.checked_add(n)?;
            if end <= aux_u32.len() {
                Some(aux_u32[start..end].to_vec())
            } else {
                None
            }
        }
        ChunkAuxSource::SpatialChunk(ci) => {
            // Matches `pcc_core::materialize_chunk_points`, which iterates
            // `&index.point_indices[meta.index_range]` verbatim.
            let idx = spatial_index?;
            let meta = idx.chunks.get(ci)?;
            let slice = idx.point_indices.get(meta.index_range.clone())?;
            if slice.len() != n {
                return None;
            }
            let mut out = Vec::with_capacity(n);
            for &pt_i in slice {
                out.push(*aux_u32.get(pt_i as usize)?);
            }
            Some(out)
        }
        ChunkAuxSource::LodStride { total_len, cap } => {
            // Matches `build_lod_points` stride formula exactly.
            if cap != n || total_len == 0 || aux_u32.len() != total_len {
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

fn create_aux_buffer(
    device: &wgpu::Device,
    label: &str,
    values: &mut [u32],
) -> (wgpu::Buffer, u64) {
    // Sanitize all IEEE-754 NaN/Inf bit patterns in place to portable SCALAR_NODATA_U32.
    for raw in values.iter_mut() {
        if (*raw & 0x7F80_0000u32) == 0x7F80_0000u32 {
            *raw = SCALAR_NODATA_U32;
        }
    }
    let bytes = bytemuck::cast_slice(values);
    let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytes,
        usage: wgpu::BufferUsages::STORAGE,
    });
    (buf, bytes.len() as u64)
}

pub(crate) fn validate_linear_coverage(sources: &[ChunkAuxSource], aux_len: usize) -> Result<()> {
    let mut ranges: Vec<(usize, usize)> = sources
        .iter()
        .filter_map(|&src| match src {
            ChunkAuxSource::Linear { start, len } => Some((start, len)),
            _ => None,
        })
        .collect();
    if ranges.is_empty() {
        return Ok(());
    }
    ranges.sort_by_key(|&(start, _)| start);
    let mut cursor = 0usize;
    for (start, len) in ranges {
        if start != cursor {
            return Err(PccError::InvalidData(format!(
                "set_scalar_aux linear chunk range gap/overlap: expected start {cursor}, got {start}"
            )));
        }
        cursor = cursor
            .checked_add(len)
            .ok_or_else(|| PccError::InvalidData("set_scalar_aux linear range overflow".into()))?;
    }
    if cursor != aux_len {
        return Err(PccError::InvalidData(format!(
            "set_scalar_aux length {aux_len} != contiguous linear point count {cursor}"
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn rebind_point_chunk_aux(
    device: &wgpu::Device,
    chunk: &mut PointVboChunk,
    label: &str,
    new_aux: Option<(wgpu::Buffer, u64)>,
    aux_bgl: &wgpu::BindGroupLayout,
    cs32_chunk_bgl: &wgpu::BindGroupLayout,
    cs64_chunk_bgl: Option<&wgpu::BindGroupLayout>,
    dummy: &wgpu::Buffer,
) {
    let (buf, len) = match new_aux {
        Some((b, l)) => (Some(b), l),
        None => (None, 0),
    };
    chunk.aux_buffer = buf;
    chunk.aux_byte_len = len;
    let active = chunk.aux_buffer.as_ref().unwrap_or(dummy);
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

#[allow(clippy::too_many_arguments)]
fn rebind_q16_chunk_aux(
    device: &wgpu::Device,
    chunk: &mut QuantizedChunkVbo,
    label: &str,
    new_aux: Option<(wgpu::Buffer, u64)>,
    q16_bgl: &wgpu::BindGroupLayout,
    cs32_q16_bgl: &wgpu::BindGroupLayout,
    cs64_q16_bgl: Option<&wgpu::BindGroupLayout>,
    dummy: &wgpu::Buffer,
) {
    let (buf, len) = match new_aux {
        Some((b, l)) => (Some(b), l),
        None => (None, 0),
    };
    chunk.aux_buffer = buf;
    chunk.aux_byte_len = len;
    let active = chunk.aux_buffer.as_ref().unwrap_or(dummy);
    chunk.uniform_bind_group = build_q16_chunk_bg(
        device,
        q16_bgl,
        &format!("{label}_bg"),
        &chunk.uniform_buffer,
        chunk.uniform_offset,
        active,
    );
    chunk.storage_bg = build_q16_cs_bg(
        device,
        cs32_q16_bgl,
        &format!("{label}_cs32_bg"),
        &chunk.buffer,
        chunk.byte_offset,
        chunk.byte_len,
        &chunk.meta_buffer,
        chunk.meta_offset,
        &chunk.uniform_buffer,
        chunk.uniform_offset,
        active,
    );
    chunk.storage_u64_bg = cs64_q16_bgl.map(|bgl| {
        build_q16_cs_bg(
            device,
            bgl,
            &format!("{label}_cs64_bg"),
            &chunk.buffer,
            chunk.byte_offset,
            chunk.byte_len,
            &chunk.meta_buffer,
            chunk.meta_offset,
            &chunk.uniform_buffer,
            chunk.uniform_offset,
            active,
        )
    });
}

impl PointCloudRenderer {
    fn validate_scalar_aux_inputs(
        &self,
        aux_u32: &[u32],
        spatial_index: Option<&SpatialIndex>,
    ) -> Result<()> {
        let mut has_spatial = false;
        let mut linear_sources = Vec::new();
        for src in self
            .vertex_buffers
            .iter()
            .map(|c| c.aux_source)
            .chain(self.quantized_chunks.iter().map(|c| c.aux_source))
        {
            match src {
                ChunkAuxSource::SpatialChunk(_) => has_spatial = true,
                ChunkAuxSource::Linear { .. } => linear_sources.push(src),
                ChunkAuxSource::None | ChunkAuxSource::LodStride { .. } => {}
            }
        }
        let has_linear = !linear_sources.is_empty();
        if has_spatial {
            let idx = spatial_index.ok_or_else(|| {
                PccError::InvalidData(
                    "set_scalar_aux requires SpatialIndex for spatial chunks".into(),
                )
            })?;
            if aux_u32.len() != idx.point_indices.len() {
                return Err(PccError::InvalidData(format!(
                    "set_scalar_aux length {} != spatial index point count {}",
                    aux_u32.len(),
                    idx.point_indices.len()
                )));
            }
            for (ci, (src, count)) in self
                .vertex_buffers
                .iter()
                .map(|c| (c.aux_source, c.count))
                .chain(
                    self.quantized_chunks
                        .iter()
                        .map(|c| (c.aux_source, c.count)),
                )
                .enumerate()
            {
                if let ChunkAuxSource::SpatialChunk(chunk_i) = src {
                    let meta = idx.chunks.get(chunk_i).ok_or_else(|| {
                        PccError::InvalidData(format!(
                            "set_scalar_aux spatial chunk {chunk_i} missing from index (slot {ci})"
                        ))
                    })?;
                    let slice =
                        idx.point_indices
                            .get(meta.index_range.clone())
                            .ok_or_else(|| {
                                PccError::InvalidData(format!(
                                "set_scalar_aux spatial chunk {chunk_i} index_range out of bounds"
                            ))
                            })?;
                    if slice.len() != count as usize {
                        return Err(PccError::InvalidData(format!(
                            "set_scalar_aux spatial chunk {chunk_i} len {} != chunk count {count}",
                            slice.len()
                        )));
                    }
                    if slice.iter().any(|&pt_i| (pt_i as usize) >= aux_u32.len()) {
                        return Err(PccError::InvalidData(format!(
                            "set_scalar_aux spatial chunk {chunk_i} references out-of-bounds point index"
                        )));
                    }
                }
            }
        }
        if has_linear {
            validate_linear_coverage(&linear_sources, aux_u32.len())?;
            for (i, c) in self.vertex_buffers.iter().enumerate() {
                if let ChunkAuxSource::Linear { len, .. } = c.aux_source {
                    if len != c.count as usize {
                        return Err(PccError::InvalidData(format!(
                            "set_scalar_aux linear vbo chunk {i} len {len} != chunk count {}",
                            c.count
                        )));
                    }
                }
            }
        }
        if let Some(lod) = &self.lod_vertex_buffer {
            if let ChunkAuxSource::LodStride { total_len, cap } = lod.aux_source {
                if aux_u32.len() != total_len || cap != lod.count as usize {
                    return Err(PccError::InvalidData(format!(
                        "set_scalar_aux length {} != LOD source point count {total_len}",
                        aux_u32.len()
                    )));
                }
            }
        }
        if !has_spatial && !has_linear && self.lod_vertex_buffer.is_none() && !aux_u32.is_empty() {
            return Err(PccError::InvalidData(
                "set_scalar_aux called with no non-COPC uploaded chunks".into(),
            ));
        }
        Ok(())
    }

    /// Lazily attach offset-shifted `aux_u32` scalar buffers (`4 B/pt`) matching each chunk.
    /// Fails closed before mutating any GPU binding if lengths mismatch or a required
    /// `SpatialIndex` is missing.
    pub fn set_scalar_aux(
        &mut self,
        device: &wgpu::Device,
        aux_u32: &[u32],
        spatial_index: Option<&SpatialIndex>,
    ) -> Result<()> {
        self.validate_scalar_aux_inputs(aux_u32, spatial_index)?;

        let mut uploaded_bytes = 0u64;
        let aux_bgl = &self.aux_bgl;
        let cs32_chunk_bgl = &self.compute.chunk_bgl;
        let cs32_q16_bgl = &self.compute.q16_chunk_bgl;
        let cs64_chunk_bgl = self.compute_u64.as_ref().map(|c| &c.chunk_bgl);
        let cs64_q16_bgl = self.compute_u64.as_ref().map(|c| &c.q16_chunk_bgl);
        let q16_bgl = &self.quantized.chunk_bgl;
        let dummy = &self.dummy_aux_buffer;

        // Stream one chunk at a time (gather -> sanitize in place -> upload -> drop)
        // so peak temporary CPU memory stays bounded to a single chunk.
        for (i, chunk) in self.vertex_buffers.iter_mut().enumerate() {
            let mut vals = gather_chunk_aux(chunk.aux_source, chunk.count, aux_u32, spatial_index)
                .ok_or_else(|| {
                    PccError::InvalidData(format!("set_scalar_aux gather failed for vbo chunk {i}"))
                })?;
            let label = format!("pcc_vbo_aux_{i}");
            let (buf, len) = create_aux_buffer(device, &label, &mut vals);
            uploaded_bytes += len;
            rebind_point_chunk_aux(
                device,
                chunk,
                &label,
                Some((buf, len)),
                aux_bgl,
                cs32_chunk_bgl,
                cs64_chunk_bgl,
                dummy,
            );
        }
        for (i, qchunk) in self.quantized_chunks.iter_mut().enumerate() {
            let mut vals =
                gather_chunk_aux(qchunk.aux_source, qchunk.count, aux_u32, spatial_index)
                    .ok_or_else(|| {
                        PccError::InvalidData(format!(
                            "set_scalar_aux gather failed for q16 chunk {i}"
                        ))
                    })?;
            let label = format!("pcc_q16_aux_{i}");
            let (buf, len) = create_aux_buffer(device, &label, &mut vals);
            uploaded_bytes += len;
            rebind_q16_chunk_aux(
                device,
                qchunk,
                &label,
                Some((buf, len)),
                q16_bgl,
                cs32_q16_bgl,
                cs64_q16_bgl,
                dummy,
            );
        }
        if let Some(lod) = self.lod_vertex_buffer.as_mut() {
            let mut vals = gather_chunk_aux(lod.aux_source, lod.count, aux_u32, spatial_index)
                .ok_or_else(|| {
                    PccError::InvalidData("set_scalar_aux gather failed for LOD chunk".into())
                })?;
            let (buf, len) = create_aux_buffer(device, "pcc_lod_aux", &mut vals);
            uploaded_bytes += len;
            rebind_point_chunk_aux(
                device,
                lod,
                "pcc_lod_aux",
                Some((buf, len)),
                aux_bgl,
                cs32_chunk_bgl,
                cs64_chunk_bgl,
                dummy,
            );
        }

        if uploaded_bytes > 0 {
            self.aux_upload_count = self.aux_upload_count.wrapping_add(1);
            self.aux_bytes_uploaded = self.aux_bytes_uploaded.wrapping_add(uploaded_bytes);
        }
        self.aux_generation = self.aux_generation.wrapping_add(1);
        self.points_revision = self.points_revision.wrapping_add(1);
        self.last_render_key = None;
        Ok(())
    }

    /// Release all per-chunk `aux_u32` buffers and rebind every chunk to the shared 4-byte dummy.
    pub fn clear_scalar_aux(&mut self, device: &wgpu::Device) {
        let mut cleared_any = false;
        let aux_bgl = &self.aux_bgl;
        let cs32_chunk_bgl = &self.compute.chunk_bgl;
        let cs32_q16_bgl = &self.compute.q16_chunk_bgl;
        let cs64_chunk_bgl = self.compute_u64.as_ref().map(|c| &c.chunk_bgl);
        let cs64_q16_bgl = self.compute_u64.as_ref().map(|c| &c.q16_chunk_bgl);
        let q16_bgl = &self.quantized.chunk_bgl;
        let dummy = &self.dummy_aux_buffer;

        for (i, chunk) in self.vertex_buffers.iter_mut().enumerate() {
            if chunk.aux_buffer.is_some() {
                cleared_any = true;
                rebind_point_chunk_aux(
                    device,
                    chunk,
                    &format!("pcc_vbo_{i}_dummy"),
                    None,
                    aux_bgl,
                    cs32_chunk_bgl,
                    cs64_chunk_bgl,
                    dummy,
                );
            }
        }
        for (i, qchunk) in self.quantized_chunks.iter_mut().enumerate() {
            if qchunk.aux_buffer.is_some() {
                cleared_any = true;
                rebind_q16_chunk_aux(
                    device,
                    qchunk,
                    &format!("pcc_q16_{i}_dummy"),
                    None,
                    q16_bgl,
                    cs32_q16_bgl,
                    cs64_q16_bgl,
                    dummy,
                );
            }
        }
        if let Some(lod) = self.lod_vertex_buffer.as_mut() {
            if lod.aux_buffer.is_some() {
                cleared_any = true;
                rebind_point_chunk_aux(
                    device,
                    lod,
                    "pcc_lod_dummy",
                    None,
                    aux_bgl,
                    cs32_chunk_bgl,
                    cs64_chunk_bgl,
                    dummy,
                );
            }
        }
        if cleared_any {
            self.aux_generation = self.aux_generation.wrapping_add(1);
            self.points_revision = self.points_revision.wrapping_add(1);
            self.last_render_key = None;
        }
    }

    /// True if any chunk currently owns a lazily allocated `aux_u32` GPU buffer.
    pub fn has_scalar_aux(&self) -> bool {
        self.aux_vram_bytes() > 0
    }

    /// Total VRAM bytes currently allocated for lazy per-chunk `aux_u32` buffers.
    pub fn aux_vram_bytes(&self) -> u64 {
        let mut total: u64 = self.vertex_buffers.iter().map(|c| c.aux_byte_len).sum();
        total += self
            .quantized_chunks
            .iter()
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

    /// Cumulative bytes uploaded into lazy `aux_u32` GPU buffers over the renderer's lifetime.
    pub fn aux_bytes_uploaded(&self) -> u64 {
        self.aux_bytes_uploaded
    }

    /// Monotonic counter bumped whenever `aux_u32` state is set or cleared (including implicitly
    /// by `clear_points`, `append_point_chunk`, or `rebuild_lod_vbo`).
    pub fn aux_generation(&self) -> u64 {
        self.aux_generation
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::build_lod_points;
    use pcc_core::{build_spatial_index, materialize_chunk_points, CloudPointGpu};

    #[test]
    fn gather_lod_stride_matches_build_lod_points_non_divisible() {
        let total_len = 1601usize;
        let cap = 400usize;
        let pts: Vec<CloudPointGpu> = (0..total_len)
            .map(|i| CloudPointGpu::new([i as f32, 0.0, 0.0], 0.5, [255, 255, 255, 255], 2))
            .collect();
        let aux: Vec<u32> = (0..total_len).map(|i| i as u32).collect();
        let lod = build_lod_points(&pts, cap).expect("lod built");
        assert_eq!(lod.len(), cap);
        let gathered = gather_chunk_aux(
            ChunkAuxSource::LodStride { total_len, cap },
            cap as u32,
            &aux,
            None,
        )
        .expect("gathered lod aux");
        assert_eq!(gathered.len(), lod.len());
        for (i, (pt, &aux_i)) in lod.iter().zip(gathered.iter()).enumerate() {
            assert_eq!(
                aux_i, pt.pos[0] as u32,
                "LOD index {i} mismatch between build_lod_points and gather_chunk_aux"
            );
        }
    }

    #[test]
    fn gather_spatial_chunk_matches_materialize_chunk_points() {
        let pts: Vec<CloudPointGpu> = (0..1500)
            .map(|i| {
                let x = ((i * 73) % 100) as f32;
                let y = ((i * 37) % 100) as f32;
                CloudPointGpu::new([i as f32, x, y], 0.5, [255, 255, 255, 255], 2)
            })
            .collect();
        let aux: Vec<u32> = (0..pts.len()).map(|i| i as u32).collect();
        let index = build_spatial_index(&pts, 256);
        assert!(index.chunks.len() > 1);
        for ci in 0..index.chunks.len() {
            let mat = materialize_chunk_points(&pts, &index, ci);
            let gathered = gather_chunk_aux(
                ChunkAuxSource::SpatialChunk(ci),
                mat.len() as u32,
                &aux,
                Some(&index),
            )
            .expect("gathered spatial aux");
            assert_eq!(gathered.len(), mat.len());
            for (pt, &aux_i) in mat.iter().zip(gathered.iter()) {
                assert_eq!(aux_i, pt.pos[0] as u32);
            }
        }
    }

    #[test]
    fn gather_linear_rejects_short_and_oob() {
        let aux = vec![10u32, 20, 30, 40];
        assert_eq!(
            gather_chunk_aux(ChunkAuxSource::Linear { start: 1, len: 2 }, 2, &aux, None),
            Some(vec![20, 30])
        );
        assert_eq!(
            gather_chunk_aux(ChunkAuxSource::Linear { start: 2, len: 4 }, 4, &aux, None),
            None
        );
        assert_eq!(
            gather_chunk_aux(ChunkAuxSource::Linear { start: 4, len: 2 }, 2, &aux, None),
            None
        );
        assert_eq!(gather_chunk_aux(ChunkAuxSource::None, 2, &aux, None), None);
    }

    #[test]
    fn set_scalar_aux_rejects_linear_gap() {
        let contiguous = [
            ChunkAuxSource::Linear { start: 0, len: 3 },
            ChunkAuxSource::Linear { start: 3, len: 2 },
        ];
        assert!(validate_linear_coverage(&contiguous, 5).is_ok());
        assert!(validate_linear_coverage(&contiguous, 4).is_err());

        let with_gap = [
            ChunkAuxSource::Linear { start: 0, len: 2 },
            ChunkAuxSource::Linear { start: 3, len: 2 },
        ];
        assert!(validate_linear_coverage(&with_gap, 5).is_err());

        let with_overlap = [
            ChunkAuxSource::Linear { start: 0, len: 3 },
            ChunkAuxSource::Linear { start: 2, len: 3 },
        ];
        assert!(validate_linear_coverage(&with_overlap, 5).is_err());

        let nonzero_start = [ChunkAuxSource::Linear { start: 1, len: 4 }];
        assert!(validate_linear_coverage(&nonzero_start, 5).is_err());
    }
}
