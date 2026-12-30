use glam::{Mat4, Vec3, Vec4};
use pcc_core::CloudPointGpu;
use std::ops::Range;

/// 6-plane view frustum extracted from a column-major WebGPU (`z in [0, 1]`) view-projection matrix.
#[derive(Debug, Clone, Copy)]
pub struct ViewFrustum {
    planes: [Vec4; 6],
}

impl ViewFrustum {
    /// Gribb-Hartmann frustum plane extraction for `wgpu` (`0 <= z <= w`).
    pub fn from_view_proj(vp: Mat4) -> Self {
        let r0 = vp.row(0);
        let r1 = vp.row(1);
        let r2 = vp.row(2);
        let r3 = vp.row(3);
        let raw = [
            r3 + r0, // Left
            r3 - r0, // Right
            r3 + r1, // Bottom
            r3 - r1, // Top
            r2,      // Near (wgpu z >= 0)
            r3 - r2, // Far  (wgpu z <= w)
        ];
        let mut planes = [Vec4::ZERO; 6];
        for (i, p) in raw.into_iter().enumerate() {
            let n_len = Vec3::new(p.x, p.y, p.z).length();
            planes[i] = if n_len > 1e-6 { p / n_len } else { p };
        }
        Self { planes }
    }

    /// Returns `true` if the axis-aligned bounding box `[min, max]` intersects or lies inside the frustum.
    pub fn intersects_aabb(&self, min: [f32; 3], max: [f32; 3]) -> bool {
        for p in &self.planes {
            let px = if p.x >= 0.0 { max[0] } else { min[0] };
            let py = if p.y >= 0.0 { max[1] } else { min[1] };
            let pz = if p.z >= 0.0 { max[2] } else { min[2] };
            if p.x * px + p.y * py + p.z * pz + p.w < 0.0 {
                return false;
            }
        }
        true
    }
}

/// Returns `true` if two closed axis-aligned bounding boxes overlap on all three axes.
#[inline]
pub fn aabb_intersects_aabb(
    a_min: [f32; 3],
    a_max: [f32; 3],
    b_min: [f32; 3],
    b_max: [f32; 3],
) -> bool {
    a_min[0] <= b_max[0]
        && a_max[0] >= b_min[0]
        && a_min[1] <= b_max[1]
        && a_max[1] >= b_min[1]
        && a_min[2] <= b_max[2]
        && a_max[2] >= b_min[2]
}

#[derive(Debug, Clone, Copy)]
pub struct SliceBox {
    pub enabled: bool,
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Default for SliceBox {
    fn default() -> Self {
        Self {
            enabled: false,
            min: [-50.0, -50.0, -10.0],
            max: [50.0, 50.0, 50.0],
        }
    }
}

/// Partition a point cloud into spatial-friendly VBO slices that strictly respect `max_buffer_bytes`
/// (avoiding wgpu's 256 MiB default `max_buffer_size` validation panic on >12M-pt clouds).
/// Caps chunks at 10 MiB (~524k pts) so per-chunk AABB frustum culling skips off-screen blocks cleanly.
pub fn plan_vbo_chunks(
    total_points: usize,
    max_buffer_bytes: u64,
) -> Result<Vec<Range<usize>>, String> {
    let stride = std::mem::size_of::<CloudPointGpu>() as u64;
    let max_pts_per_chunk = (max_buffer_bytes / stride) as usize;
    if max_pts_per_chunk == 0 {
        return Err(format!(
            "GPU max_buffer_size ({} B) is smaller than one vertex ({} B)",
            max_buffer_bytes, stride
        ));
    }
    let cap_pts = ((10 * 1024 * 1024) / stride) as usize;
    let chunk_pts = max_pts_per_chunk.min(cap_pts).max(1);

    let mut chunks = Vec::new();
    let mut start = 0;
    while start < total_points {
        let end = (start + chunk_pts).min(total_points);
        chunks.push(start..end);
        start = end;
    }
    Ok(chunks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vbo_chunking_handles_25m_points_under_256mib_limit() {
        let limit = 256 * 1024 * 1024u64;
        let total = 25_000_000usize;
        let chunks = plan_vbo_chunks(total, limit).unwrap();
        assert!(chunks.len() >= 3);
        let covered: usize = chunks.iter().map(|r| r.len()).sum();
        assert_eq!(covered, total);
        let stride = std::mem::size_of::<CloudPointGpu>() as u64;
        for r in &chunks {
            assert!((r.len() as u64) * stride <= limit);
        }
    }

    #[test]
    fn vbo_chunking_errors_gracefully_below_single_vertex() {
        assert!(plan_vbo_chunks(100, 8).is_err());
    }

    #[test]
    fn aabb_overlap_and_frustum_culling() {
        assert!(aabb_intersects_aabb(
            [0.0, 0.0, 0.0],
            [10.0, 10.0, 10.0],
            [5.0, 5.0, 5.0],
            [15.0, 15.0, 15.0]
        ));
        assert!(!aabb_intersects_aabb(
            [0.0, 0.0, 0.0],
            [10.0, 10.0, 10.0],
            [10.1, 0.0, 0.0],
            [20.0, 10.0, 10.0]
        ));

        let mut cam = crate::OrbitCamera::default();
        cam.focus_on([0.0, 0.0, 0.0], 40.0);
        let frustum = ViewFrustum::from_view_proj(cam.view_proj(16.0 / 9.0));
        assert!(frustum.intersects_aabb([-5.0, -5.0, -5.0], [5.0, 5.0, 5.0]));
        assert!(!frustum.intersects_aabb([500.0, 500.0, 500.0], [510.0, 510.0, 510.0]));
    }
}
