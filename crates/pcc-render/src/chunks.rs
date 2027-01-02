//! GPU point-cloud VBO chunk construction, progressive append, spatial chunk upload, and LOD rebuild.

use crate::frustum::plan_vbo_chunks;
use crate::renderer::PointCloudRenderer;
use crate::scalar_aux::{build_cs_chunk_bg, build_point_aux_bg};
use crate::types::{build_lod_points, ChunkAuxSource, ChunkMetaGpu, PointVboChunk};
use pcc_core::{materialize_chunk_points, CloudPointGpu, SpatialIndex};
use wgpu::util::DeviceExt;

impl PointCloudRenderer {
    /// Enable or disable static-frame point-cloud cache reuse.
    /// Disabling forces a fresh GPU point pass on every `render_offscreen` call.
    pub fn set_frame_reuse(&mut self, enabled: bool) {
        self.frame_reuse = enabled;
        if !enabled {
            self.last_render_key = None;
        }
    }

    /// Return whether static-frame point-cloud cache reuse is enabled.
    pub fn frame_reuse(&self) -> bool {
        self.frame_reuse
    }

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

    /// Upload spatially partitioned chunks using 16-byte quantized VBOs for every leaf whose
    /// max axis span is `<= 64.0 m` (`< 1 mm` error), falling back seamlessly to 20-byte VBOs
    /// for wider chunks.
    pub fn upload_spatial_quantized_chunks(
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
            let cs64_q16_bgl = self.compute_u64.as_ref().map(|c| &c.q16_chunk_bgl);
            if let Some(qchunk) = self.quantized.try_build_chunk(
                device,
                &format!("pcc_spatial_q16_{ci}"),
                &chunk_pts,
                meta.spacing_est,
                true,
                ChunkAuxSource::SpatialChunk(ci),
                &self.dummy_aux_buffer,
                &self.compute.q16_chunk_bgl,
                cs64_q16_bgl,
            ) {
                self.quantized_chunks.push(qchunk);
            } else {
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
