//! Lightweight wireframe reference-mesh overlay rendered in camera-relative `f32` space.
//!
//! Keeps `CloudPointGpu` (20 B) and `CloudPointGpu16` (16 B) vertex layouts strictly unchanged.

use crate::lines::LineVertexGpu;
use glam::DVec3;
use pcc_core::ReferenceMesh;
use std::collections::HashSet;

/// Build deduplicated wireframe edges for `mesh` shifted into `cloud_origin_world` local space.
pub fn build_reference_mesh_wireframe(
    mesh: &ReferenceMesh,
    cloud_origin_world: DVec3,
    color: [f32; 4],
    max_edges: usize,
) -> Vec<LineVertexGpu> {
    if mesh.triangles.is_empty() || max_edges == 0 {
        return Vec::new();
    }
    let shift = mesh.origin_world - cloud_origin_world;
    let mut seen: HashSet<(u32, u32)> = HashSet::with_capacity(mesh.triangles.len() * 2);
    let mut out = Vec::with_capacity(mesh.triangles.len().min(max_edges) * 2);

    for &t in &mesh.triangles {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let key = if a < b { (a, b) } else { (b, a) };
            if !seen.insert(key) {
                continue;
            }
            let va = mesh.vertices[a as usize];
            let vb = mesh.vertices[b as usize];
            out.push(LineVertexGpu {
                pos: [
                    (va[0] + shift.x) as f32,
                    (va[1] + shift.y) as f32,
                    (va[2] + shift.z) as f32,
                ],
                color,
            });
            out.push(LineVertexGpu {
                pos: [
                    (vb[0] + shift.x) as f32,
                    (vb[1] + shift.y) as f32,
                    (vb[2] + shift.z) as f32,
                ],
                color,
            });
            if seen.len() >= max_edges {
                return out;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use pcc_core::MeshElementMeta;

    #[test]
    fn wireframe_deduplicates_shared_edges_and_shifts_origin() {
        let mesh = ReferenceMesh {
            name: "quad".into(),
            source_format: "test".into(),
            origin_world: DVec3::new(500_000.0, 4_000_000.0, 100.0),
            vertices: vec![
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.0, 2.0, 0.0],
                [0.0, 2.0, 0.0],
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
            element_idx: vec![0, 0],
            elements: vec![MeshElementMeta {
                guid: None,
                name: "Quad".into(),
                ifc_type: None,
            }],
            warnings: Vec::new(),
        };
        let cloud_origin = DVec3::new(499_990.0, 4_000_000.0, 100.0);
        let lines = build_reference_mesh_wireframe(&mesh, cloud_origin, [0.2, 0.9, 1.0, 0.7], 1000);
        // 2 triangles sharing diagonal -> 5 unique edges -> 10 vertices.
        assert_eq!(lines.len(), 10);
        assert!((lines[0].pos[0] - 10.0).abs() < 1e-4);
    }
}
