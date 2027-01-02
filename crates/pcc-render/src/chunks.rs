//! GPU point-cloud VBO chunk construction, progressive append, spatial chunk upload, and LOD rebuild.

use crate::frustum::plan_vbo_chunks;
use crate::quantized::{ChunkQ16UniformGpu, QuantizedSlabChunkSpec};
use crate::renderer::PointCloudRenderer;
use crate::scalar_aux::{build_cs_chunk_bg, build_point_aux_bg};
use crate::types::{build_lod_points, ChunkAuxSource, ChunkMetaGpu, PointVboChunk};
use pcc_core::{materialize_chunk_points, quantize_chunk_points_12, CloudPointGpu, SpatialIndex};
use std::sync::Arc;
use wgpu::util::DeviceExt;

const QUANTIZED_SLAB_MAX_BYTES: u64 = 64 * 1024 * 1024;

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn lcm_u64(a: u64, b: u64) -> u64 {
    if a == 0 || b == 0 {
        return a.max(b).max(1);
    }
    (a / gcd_u64(a, b)).saturating_mul(b)
}

fn align_up_u64(val: u64, align: u64) -> u64 {
    let a = align.max(1);
    val.div_ceil(a) * a
}

struct PendingSlabChunk {
    ci: usize,
    slab_idx: usize,
    byte_offset: u64,
    byte_len: u64,
    uniform_offset: u64,
    meta_offset: u64,
    count: u32,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    class_bits: u32,
    has_non_sor: bool,
    spacing_est: f32,
}

fn flush_vertex_slab(
    device: &wgpu::Device,
    queue: Option<&wgpu::Queue>,
    slab_idx: usize,
    slab_bytes: &mut Vec<u8>,
) -> Arc<wgpu::Buffer> {
    let label = format!("pcc_spatial_q12_slab_{slab_idx}");
    let buf = if let Some(q) = queue {
        let b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&label),
            size: slab_bytes.len() as u64,
            usage: wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        q.write_buffer(&b, 0, slab_bytes);
        q.submit(std::iter::empty());
        device.poll(wgpu::Maintain::Wait);
        b
    } else {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&label),
            contents: slab_bytes,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE,
        })
    };
    slab_bytes.clear();
    Arc::new(buf)
}

impl PointCloudRenderer {
    pub(crate) fn build_chunk(
        &self,
        device: &wgpu::Device,
        label: &str,
        slice: &[CloudPointGpu],
        spacing_est: f32,
        is_shuffled: bool,
        aux_source: ChunkAuxSource,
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
        let init_meta = ChunkMetaGpu {
            point_count: slice.len() as u32,
            fb_width: 0,
            fb_height: 0,
            point_size: 1.0,
        };
        let meta_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label}_meta")),
            contents: bytemuck::bytes_of(&init_meta),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let aux_bg = build_point_aux_bg(
            device,
            &self.aux_bgl,
            &format!("{label}_aux_bg"),
            &self.dummy_aux_buffer,
        );
        let storage_bg = build_cs_chunk_bg(
            device,
            &self.compute.chunk_bgl,
            &format!("{label}_bg"),
            &buffer,
            &meta_buffer,
            &self.dummy_aux_buffer,
        );
        let storage_u64_bg = self.compute_u64.as_ref().map(|cs64| {
            build_cs_chunk_bg(
                device,
                &cs64.chunk_bgl,
                &format!("{label}_u64_bg"),
                &buffer,
                &meta_buffer,
                &self.dummy_aux_buffer,
            )
        });
        PointVboChunk {
            buffer,
            meta_buffer,
            aux_buffer: None,
            aux_byte_len: 0,
            aux_bg,
            storage_bg,
            storage_u64_bg,
            aux_source,
            count: slice.len() as u32,
            byte_len: bytes.len() as u64,
            aabb_min,
            aabb_max,
            class_bits,
            has_non_sor,
            spacing_est,
            is_shuffled,
        }
    }

    /// Incrementally append one decoded point chunk directly to VRAM.
    /// Clears any previously attached `aux_u32` buffers so chunk aux state stays consistent.
    pub fn append_point_chunk(&mut self, device: &wgpu::Device, points: &[CloudPointGpu]) {
        if points.is_empty() {
            return;
        }
        if self.aux_vram_bytes() > 0 {
            self.clear_scalar_aux(device);
        }
        let max_bytes = device
            .limits()
            .max_buffer_size
            .min(device.limits().max_storage_buffer_binding_size as u64);
        let Ok(chunks) = plan_vbo_chunks(points.len(), max_bytes) else {
            return;
        };
        let base_start = self.linear_point_cursor;
        for range in chunks {
            let idx = self.vertex_buffers.len();
            let aux_source = ChunkAuxSource::Linear {
                start: base_start + range.start,
                len: range.end - range.start,
            };
            let chunk = self.build_chunk(
                device,
                &format!("pcc_point_vbo_{idx}"),
                &points[range],
                0.05,
                false,
                aux_source,
            );
            self.vertex_buffers.push(chunk);
        }
        self.linear_point_cursor = self.linear_point_cursor.saturating_add(points.len());
        self.points_revision = self.points_revision.wrapping_add(1);
        self.last_render_key = None;
    }

    /// Upload spatially partitioned, progressively shuffled chunks built from [`SpatialIndex`].
    /// Enables tight frustum/slice/class culling and per-chunk Screen-Space Error (SSE) LOD.
    pub fn upload_spatial_chunks(
        &mut self,
        device: &wgpu::Device,
        points: &[CloudPointGpu],
        index: &SpatialIndex,
    ) {
        self.clear_points();
        if points.is_empty() || index.chunks.is_empty() {
            return;
        }
        for (ci, meta) in index.chunks.iter().enumerate() {
            let chunk_pts = materialize_chunk_points(points, index, ci);
            if chunk_pts.is_empty() {
                continue;
            }
            let chunk = self.build_chunk(
                device,
                &format!("pcc_spatial_vbo_{ci}"),
                &chunk_pts,
                meta.spacing_est,
                true,
                ChunkAuxSource::SpatialChunk(ci),
            );
            self.vertex_buffers.push(chunk);
        }
        self.points_revision = self.points_revision.wrapping_add(1);
        self.last_render_key = None;
    }

    /// Build or refresh the interactive Fast-Orbit LOD VBO from the complete point slice.
    /// Clears any previously attached `aux_u32` buffers so LOD aux state stays consistent.
    pub fn rebuild_lod_vbo(&mut self, device: &wgpu::Device, points: &[CloudPointGpu]) {
        if self.aux_vram_bytes() > 0 {
            self.clear_scalar_aux(device);
        }
        self.lod_vertex_buffer = None;
        let max_bytes = device
            .limits()
            .max_buffer_size
            .min(device.limits().max_storage_buffer_binding_size as u64);
        let stride = std::mem::size_of::<CloudPointGpu>() as u64;
        let max_lod_pts = ((max_bytes / stride) as usize).min(self.lod_budget);
        if let Some(lod_pts) = build_lod_points(points, max_lod_pts) {
            let chunk = self.build_chunk(
                device,
                "pcc_point_lod_vbo",
                &lod_pts,
                0.05,
                false,
                ChunkAuxSource::LodStride {
                    total_len: points.len(),
                    cap: lod_pts.len(),
                },
            );
            self.lod_vertex_buffer = Some(chunk);
        }
    }

    /// Upload spatially partitioned chunks using 12-byte quantized VBOs packed into shared
    /// `<= 64 MiB` GPU slabs for every leaf whose max axis span is `<= 64.0 m` (`< 0.5 mm` error),
    /// falling back seamlessly to 20-byte VBOs for wider chunks.
    pub fn upload_spatial_quantized_chunks(
        &mut self,
        device: &wgpu::Device,
        points: &[CloudPointGpu],
        index: &SpatialIndex,
    ) {
        self.upload_spatial_quantized_chunks_impl(device, None, points, index);
    }

    /// Same as [`Self::upload_spatial_quantized_chunks`], flushing each `<= 64 MiB` slab through
    /// `queue` so peak staging and allocator overhead stay bounded on 40M to 80M+ point clouds.
    pub fn upload_spatial_quantized_chunks_with_queue(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        points: &[CloudPointGpu],
        index: &SpatialIndex,
    ) {
        self.upload_spatial_quantized_chunks_impl(device, Some(queue), points, index);
    }

    fn upload_spatial_quantized_chunks_impl(
        &mut self,
        device: &wgpu::Device,
        queue: Option<&wgpu::Queue>,
        points: &[CloudPointGpu],
        index: &SpatialIndex,
    ) {
        let had_existing = !self.vertex_buffers.is_empty()
            || !self.quantized_chunks.is_empty()
            || self.lod_vertex_buffer.is_some();
        self.clear_points();
        if had_existing && queue.is_some() {
            device.poll(wgpu::Maintain::Wait);
        }
        if points.is_empty() || index.chunks.is_empty() {
            return;
        }

        let limits = device.limits();
        let storage_align = (limits.min_storage_buffer_offset_alignment as u64).max(256);
        let uniform_align = (limits.min_uniform_buffer_offset_alignment as u64).max(256);
        let vbo_align = lcm_u64(
            storage_align,
            std::mem::size_of::<pcc_core::CloudPointGpu12>() as u64,
        );
        let max_slab_bytes = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size as u64)
            .min(QUANTIZED_SLAB_MAX_BYTES);

        let mut vertex_slabs: Vec<Arc<wgpu::Buffer>> = Vec::new();
        let mut slab_bytes: Vec<u8> = Vec::new();
        let mut uniform_bytes: Vec<u8> = Vec::new();
        let mut meta_bytes: Vec<u8> = Vec::new();
        let mut pending: Vec<PendingSlabChunk> = Vec::new();

        for (ci, meta) in index.chunks.iter().enumerate() {
            let chunk_pts = materialize_chunk_points(points, index, ci);
            if chunk_pts.is_empty() {
                continue;
            }
            let mut aabb_min = [f32::INFINITY; 3];
            let mut aabb_max = [f32::NEG_INFINITY; 3];
            let mut class_bits = 0u32;
            let mut has_non_sor = false;
            for p in &chunk_pts {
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
            let Some((qpts, origin, scale)) =
                quantize_chunk_points_12(&chunk_pts, aabb_min, aabb_max)
            else {
                let chunk = self.build_chunk(
                    device,
                    &format!("pcc_spatial_vbo_{ci}"),
                    &chunk_pts,
                    meta.spacing_est,
                    true,
                    ChunkAuxSource::SpatialChunk(ci),
                );
                self.vertex_buffers.push(chunk);
                continue;
            };
            let qbytes = bytemuck::cast_slice(&qpts);
            let qlen = qbytes.len() as u64;
            if qlen > max_slab_bytes {
                let chunk = self.build_chunk(
                    device,
                    &format!("pcc_spatial_vbo_{ci}"),
                    &chunk_pts,
                    meta.spacing_est,
                    true,
                    ChunkAuxSource::SpatialChunk(ci),
                );
                self.vertex_buffers.push(chunk);
                continue;
            }

            let aligned_off = align_up_u64(slab_bytes.len() as u64, vbo_align);
            if !slab_bytes.is_empty() && aligned_off.saturating_add(qlen) > max_slab_bytes {
                let slab_idx = vertex_slabs.len();
                vertex_slabs.push(flush_vertex_slab(device, queue, slab_idx, &mut slab_bytes));
            }
            let byte_offset = align_up_u64(slab_bytes.len() as u64, vbo_align);
            if byte_offset > slab_bytes.len() as u64 {
                slab_bytes.resize(byte_offset as usize, 0);
            }
            slab_bytes.extend_from_slice(qbytes);

            let uniform_offset = align_up_u64(uniform_bytes.len() as u64, uniform_align);
            if uniform_offset > uniform_bytes.len() as u64 {
                uniform_bytes.resize(uniform_offset as usize, 0);
            }
            let u = ChunkQ16UniformGpu {
                origin: [origin[0], origin[1], origin[2], 0.0],
                scale: [scale[0], scale[1], scale[2], 0.0],
            };
            uniform_bytes.extend_from_slice(bytemuck::bytes_of(&u));

            let meta_offset = align_up_u64(meta_bytes.len() as u64, uniform_align);
            if meta_offset > meta_bytes.len() as u64 {
                meta_bytes.resize(meta_offset as usize, 0);
            }
            let init_meta = ChunkMetaGpu {
                point_count: qpts.len() as u32,
                fb_width: 0,
                fb_height: 0,
                point_size: 1.0,
            };
            meta_bytes.extend_from_slice(bytemuck::bytes_of(&init_meta));

            pending.push(PendingSlabChunk {
                ci,
                slab_idx: vertex_slabs.len(),
                byte_offset,
                byte_len: qlen,
                uniform_offset,
                meta_offset,
                count: qpts.len() as u32,
                aabb_min,
                aabb_max,
                class_bits,
                has_non_sor,
                spacing_est: meta.spacing_est,
            });
        }

        if !slab_bytes.is_empty() {
            let slab_idx = vertex_slabs.len();
            vertex_slabs.push(flush_vertex_slab(device, queue, slab_idx, &mut slab_bytes));
        }

        if !pending.is_empty() {
            let uniform_slab = Arc::new(device.create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some("pcc_spatial_q12_uniforms"),
                    contents: &uniform_bytes,
                    usage: wgpu::BufferUsages::UNIFORM,
                },
            ));
            let meta_slab = Arc::new(device.create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some("pcc_spatial_q12_metas"),
                    contents: &meta_bytes,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                },
            ));
            let cs64_q16_bgl = self.compute_u64.as_ref().map(|c| &c.q16_chunk_bgl);
            for item in pending {
                let qchunk = self.quantized.build_slab_chunk(
                    device,
                    &format!("pcc_spatial_q12_{}", item.ci),
                    QuantizedSlabChunkSpec {
                        buffer: Arc::clone(&vertex_slabs[item.slab_idx]),
                        byte_offset: item.byte_offset,
                        byte_len: item.byte_len,
                        meta_buffer: Arc::clone(&meta_slab),
                        meta_offset: item.meta_offset,
                        uniform_buffer: Arc::clone(&uniform_slab),
                        uniform_offset: item.uniform_offset,
                        aux_source: ChunkAuxSource::SpatialChunk(item.ci),
                        count: item.count,
                        aabb_min: item.aabb_min,
                        aabb_max: item.aabb_max,
                        class_bits: item.class_bits,
                        has_non_sor: item.has_non_sor,
                        spacing_est: item.spacing_est,
                        is_shuffled: true,
                    },
                    &self.dummy_aux_buffer,
                    &self.compute.q16_chunk_bgl,
                    cs64_q16_bgl,
                );
                self.quantized_chunks.push(qchunk);
            }
        }
        self.points_revision = self.points_revision.wrapping_add(1);
        self.last_render_key = None;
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
}
