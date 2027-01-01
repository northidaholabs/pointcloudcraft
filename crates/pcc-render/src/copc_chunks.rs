//! Keyed COPC octree chunk residency (`upsert_copc_chunk` / `evict_copc_chunk` / `clear_copc_chunks`).

use crate::renderer::PointCloudRenderer;
use pcc_core::CloudPointGpu;

impl PointCloudRenderer {
    /// Number of currently resident keyed COPC octree chunks in VRAM.
    pub fn copc_chunk_count(&self) -> usize {
        self.copc_chunks.len()
    }

    /// Upload or replace a keyed COPC octree node chunk directly in VRAM.
    /// Automatically invalidates the point-cloud render cache and updates `vram_bytes`.
    pub fn upsert_copc_chunk(
        &mut self,
        device: &wgpu::Device,
        key: u64,
        points: &[CloudPointGpu],
        spacing_est: f32,
    ) {
        if points.is_empty() {
            self.evict_copc_chunk(key);
            return;
        }
        let chunk = self.build_chunk(
            device,
            &format!("pcc_copc_node_{key}"),
            points,
            spacing_est,
            false,
            crate::types::ChunkAuxSource::None,
        );
        self.copc_chunks.insert(key, chunk);
        self.points_revision = self.points_revision.wrapping_add(1);
        self.last_render_key = None;
    }

    /// Evict a keyed COPC octree node chunk from VRAM. Returns `true` if present and removed.
    pub fn evict_copc_chunk(&mut self, key: u64) -> bool {
        if self.copc_chunks.remove(&key).is_some() {
            self.points_revision = self.points_revision.wrapping_add(1);
            self.last_render_key = None;
            true
        } else {
            false
        }
    }

    /// Drop all resident keyed COPC octree chunks from VRAM.
    pub fn clear_copc_chunks(&mut self) {
        if !self.copc_chunks.is_empty() {
            self.copc_chunks.clear();
            self.points_revision = self.points_revision.wrapping_add(1);
            self.last_render_key = None;
        }
    }
}
