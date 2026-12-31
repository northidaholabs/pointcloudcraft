//! Pure-Rust double-precision 3D reference mesh and AABB BVH with exact signed
//! point-to-triangle closest-point queries (angle-weighted pseudo-normals).

use crate::{PccError, Result};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Metadata for a logical element (e.g., IFC element, glTF node, or OBJ group) within a mesh.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshElementMeta {
    pub guid: Option<String>,
    pub name: String,
    pub ifc_type: Option<String>,
}

/// Structured non-fatal warning produced during reference mesh ingestion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshImportWarning {
    pub code: String,
    pub message: String,
    pub count: usize,
    pub sample_guids: Vec<String>,
}

/// Double-precision triangle mesh shifted near `origin_world` to avoid f32 State Plane jitter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReferenceMesh {
    pub name: String,
    pub source_format: String,
    pub origin_world: DVec3,
    pub vertices: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
    /// Per-triangle index into `elements` (length == `triangles.len()`).
    pub element_idx: Vec<u32>,
    pub elements: Vec<MeshElementMeta>,
    pub warnings: Vec<MeshImportWarning>,
}

impl ReferenceMesh {
    /// Ensure a valid element exists for empty meshes and return total triangle count.
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    /// Compute the local axis-aligned bounding box of all vertices.
    pub fn local_bounds(&self) -> Option<([f64; 3], [f64; 3])> {
        let first = *self.vertices.first()?;
        let mut lo = first;
        let mut hi = first;
        for v in &self.vertices[1..] {
            for k in 0..3 {
                lo[k] = lo[k].min(v[k]);
                hi[k] = hi[k].max(v[k]);
            }
        }
        Some((lo, hi))
    }

    /// Validate structural invariants (indices in range, matching array lengths, finite vertices).
    pub fn validate(&self) -> Result<()> {
        if self.triangles.len() != self.element_idx.len() {
            return Err(PccError::InvalidData(
                "ReferenceMesh element_idx length must match triangles length".into(),
            ));
        }
        let nv = self.vertices.len();
        let ne = self.elements.len();
        for (i, v) in self.vertices.iter().enumerate() {
            if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
                return Err(PccError::InvalidData(format!(
                    "ReferenceMesh vertex {} is non-finite",
                    i
                )));
            }
        }
        for (ti, t) in self.triangles.iter().enumerate() {
            if (t[0] as usize) >= nv || (t[1] as usize) >= nv || (t[2] as usize) >= nv {
                return Err(PccError::InvalidData(format!(
                    "ReferenceMesh triangle {} references out-of-range vertex",
                    ti
                )));
            }
            if (self.element_idx[ti] as usize) >= ne {
                return Err(PccError::InvalidData(format!(
                    "ReferenceMesh triangle {} references out-of-range element",
                    ti
                )));
            }
        }
        Ok(())
    }
}

/// Closest triangle hit returned by [`MeshBvh::closest_point`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClosestTriangleHit {
    pub signed_distance: f64,
    pub abs_distance: f64,
    pub closest_point: [f64; 3],
    pub tri_idx: usize,
    pub element_idx: u32,
}

#[derive(Debug, Clone, Copy)]
struct Aabb {
    min: DVec3,
    max: DVec3,
}

impl Aabb {
    fn from_tri(a: DVec3, b: DVec3, c: DVec3) -> Self {
        Self {
            min: a.min(b).min(c),
            max: a.max(b).max(c),
        }
    }

    fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    fn dist_sq_to_point(self, p: DVec3) -> f64 {
        let clamped = p.clamp(self.min, self.max);
        (p - clamped).length_squared()
    }
}

#[derive(Debug, Clone, Copy)]
struct BvhNode {
    bounds: Aabb,
    /// Leaf when `count > 0` (indices `start..start+count` in `tri_order`).
    /// Internal when `count == 0` (`start` is right child index; left child is `node_idx + 1`).
    start: usize,
    count: usize,
}

/// Pure-Rust `f64` AABB BVH with angle-weighted pseudo-normals (Bærentzen & Aanæs)
/// for exact, orientation-consistent signed point-to-triangle distances.
#[derive(Debug, Clone)]
pub struct MeshBvh {
    nodes: Vec<BvhNode>,
    tri_order: Vec<usize>,
    tri_normals: Vec<DVec3>,
    vertex_pseudo: Vec<DVec3>,
    edge_pseudo: HashMap<(u32, u32), DVec3>,
}

const LEAF_TRIS: usize = 8;

impl MeshBvh {
    /// Build a BVH and angle-weighted pseudo-normals over `mesh`.
    pub fn build(mesh: &ReferenceMesh) -> Result<Self> {
        mesh.validate()?;
        let nt = mesh.triangles.len();
        let nv = mesh.vertices.len();
        let mut tri_normals = vec![DVec3::Z; nt];
        let mut vertex_pseudo = vec![DVec3::ZERO; nv];
        let mut edge_pseudo: HashMap<(u32, u32), DVec3> = HashMap::with_capacity(nt * 2);
        let mut tri_boxes = Vec::with_capacity(nt);
        let mut tri_centroids = Vec::with_capacity(nt);
        let mut tri_order = Vec::with_capacity(nt);

        for (ti, &t) in mesh.triangles.iter().enumerate() {
            let a = DVec3::from_array(mesh.vertices[t[0] as usize]);
            let b = DVec3::from_array(mesh.vertices[t[1] as usize]);
            let c = DVec3::from_array(mesh.vertices[t[2] as usize]);
            tri_boxes.push(Aabb::from_tri(a, b, c));
            tri_centroids.push((a + b + c) / 3.0);
            tri_order.push(ti);

            let ab = b - a;
            let ac = c - a;
            let cross = ab.cross(ac);
            let len = cross.length();
            if len <= 1e-18 {
                continue;
            }
            let n = cross / len;
            tri_normals[ti] = n;

            // Angle-weighted vertex pseudo-normals.
            let ang_a = angle_between(b - a, c - a);
            let ang_b = angle_between(c - b, a - b);
            let ang_c = angle_between(a - c, b - c);
            vertex_pseudo[t[0] as usize] += n * ang_a;
            vertex_pseudo[t[1] as usize] += n * ang_b;
            vertex_pseudo[t[2] as usize] += n * ang_c;

            // Summed face normals on undirected edges (weight = 1 per incident face).
            for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let key = if u < v { (u, v) } else { (v, u) };
                *edge_pseudo.entry(key).or_insert(DVec3::ZERO) += n;
            }
        }

        for vn in &mut vertex_pseudo {
            let l = vn.length();
            if l > 1e-18 {
                *vn /= l;
            }
        }
        for en in edge_pseudo.values_mut() {
            let l = en.length();
            if l > 1e-18 {
                *en /= l;
            }
        }

        let mut nodes = Vec::with_capacity((nt * 2 / LEAF_TRIS).max(1));
        if nt > 0 {
            Self::build_node(
                &mut nodes,
                &mut tri_order,
                &tri_boxes,
                &tri_centroids,
                0,
                nt,
            );
        }

        Ok(Self {
            nodes,
            tri_order,
            tri_normals,
            vertex_pseudo,
            edge_pseudo,
        })
    }

    fn build_node(
        nodes: &mut Vec<BvhNode>,
        tri_order: &mut [usize],
        tri_boxes: &[Aabb],
        tri_centroids: &[DVec3],
        start: usize,
        end: usize,
    ) -> usize {
        let mut bounds = tri_boxes[tri_order[start]];
        let mut c_min = tri_centroids[tri_order[start]];
        let mut c_max = c_min;
        for &ti in &tri_order[start + 1..end] {
            bounds = bounds.union(tri_boxes[ti]);
            let c = tri_centroids[ti];
            c_min = c_min.min(c);
            c_max = c_max.max(c);
        }

        let count = end - start;
        let idx = nodes.len();
        if count <= LEAF_TRIS {
            nodes.push(BvhNode {
                bounds,
                start,
                count,
            });
            return idx;
        }

        let extent = c_max - c_min;
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };
        if extent[axis] <= 1e-15 {
            nodes.push(BvhNode {
                bounds,
                start,
                count,
            });
            return idx;
        }

        let mid = start + count / 2;
        tri_order[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
            tri_centroids[a][axis].total_cmp(&tri_centroids[b][axis])
        });

        nodes.push(BvhNode {
            bounds,
            start: 0,
            count: 0,
        });
        Self::build_node(nodes, tri_order, tri_boxes, tri_centroids, start, mid);
        let right = Self::build_node(nodes, tri_order, tri_boxes, tri_centroids, mid, end);
        nodes[idx].start = right;
        idx
    }

    /// Find the closest triangle within `max_dist` of `p_local` and compute its signed distance.
    pub fn closest_point(
        &self,
        mesh: &ReferenceMesh,
        p_local: [f64; 3],
        max_dist: f64,
    ) -> Option<ClosestTriangleHit> {
        if self.nodes.is_empty() || !max_dist.is_finite() || max_dist < 0.0 {
            return None;
        }
        let p = DVec3::from_array(p_local);
        let mut best_dist_sq = max_dist * max_dist;
        let mut best_tri = usize::MAX;
        let mut best_cp = DVec3::ZERO;
        let mut best_region = FeatureRegion::Face;

        let mut stack = [(0usize, self.nodes[0].bounds.dist_sq_to_point(p))];
        let mut buf: Vec<(usize, f64)> = Vec::with_capacity(64);
        buf.push(stack[0]);
        let _ = &mut stack;

        while let Some((node_idx, node_d2)) = buf.pop() {
            if node_d2 > best_dist_sq {
                continue;
            }
            let node = self.nodes[node_idx];
            if node.count > 0 {
                for &ti in &self.tri_order[node.start..node.start + node.count] {
                    let t = mesh.triangles[ti];
                    let a = DVec3::from_array(mesh.vertices[t[0] as usize]);
                    let b = DVec3::from_array(mesh.vertices[t[1] as usize]);
                    let c = DVec3::from_array(mesh.vertices[t[2] as usize]);
                    let (cp, region) = closest_point_on_triangle(p, a, b, c);
                    let d2 = (p - cp).length_squared();
                    if d2 < best_dist_sq || (d2 == best_dist_sq && ti < best_tri) {
                        best_dist_sq = d2;
                        best_tri = ti;
                        best_cp = cp;
                        best_region = region;
                    }
                }
            } else {
                let left = node_idx + 1;
                let right = node.start;
                let dl = self.nodes[left].bounds.dist_sq_to_point(p);
                let dr = self.nodes[right].bounds.dist_sq_to_point(p);
                if dl < dr {
                    if dr <= best_dist_sq {
                        buf.push((right, dr));
                    }
                    if dl <= best_dist_sq {
                        buf.push((left, dl));
                    }
                } else {
                    if dl <= best_dist_sq {
                        buf.push((left, dl));
                    }
                    if dr <= best_dist_sq {
                        buf.push((right, dr));
                    }
                }
            }
        }

        if best_tri == usize::MAX {
            return None;
        }
        let abs_dist = best_dist_sq.sqrt();
        let t = mesh.triangles[best_tri];
        let pseudo = match best_region {
            FeatureRegion::Face => self.tri_normals[best_tri],
            FeatureRegion::Vertex(vi) => {
                let n = self.vertex_pseudo[t[vi] as usize];
                if n.length_squared() > 1e-18 {
                    n
                } else {
                    self.tri_normals[best_tri]
                }
            }
            FeatureRegion::Edge(a, b) => {
                let u = t[a];
                let v = t[b];
                let key = if u < v { (u, v) } else { (v, u) };
                self.edge_pseudo
                    .get(&key)
                    .copied()
                    .filter(|n| n.length_squared() > 1e-18)
                    .unwrap_or(self.tri_normals[best_tri])
            }
        };
        let sign = if (p - best_cp).dot(pseudo) >= 0.0 {
            1.0
        } else {
            -1.0
        };
        Some(ClosestTriangleHit {
            signed_distance: sign * abs_dist,
            abs_distance: abs_dist,
            closest_point: best_cp.to_array(),
            tri_idx: best_tri,
            element_idx: mesh.element_idx[best_tri],
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FeatureRegion {
    Face,
    Vertex(usize),
    Edge(usize, usize),
}

fn angle_between(u: DVec3, v: DVec3) -> f64 {
    let lu = u.length();
    let lv = v.length();
    if lu <= 1e-18 || lv <= 1e-18 {
        return 0.0;
    }
    let cos_a = (u.dot(v) / (lu * lv)).clamp(-1.0, 1.0);
    cos_a.acos()
}

/// Exact closest point on triangle `(a, b, c)` from Ericson's *Real-Time Collision Detection*,
/// returning the closest point and Voronoi feature region for angle-weighted pseudo-normal sign.
fn closest_point_on_triangle(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> (DVec3, FeatureRegion) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, FeatureRegion::Vertex(0));
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, FeatureRegion::Vertex(1));
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (a + ab * v, FeatureRegion::Edge(0, 1));
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, FeatureRegion::Vertex(2));
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (a + ac * w, FeatureRegion::Edge(0, 2));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (b + (c - b) * w, FeatureRegion::Edge(1, 2));
    }

    let sum = va + vb + vc;
    if sum.abs() <= 1e-30 {
        return (a, FeatureRegion::Vertex(0));
    }
    let denom = 1.0 / sum;
    let v = vb * denom;
    let w = vc * denom;
    (a + ab * v + ac * w, FeatureRegion::Face)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_box_mesh() -> ReferenceMesh {
        // Outward-wound cube spanning [0, 2]^3.
        let vertices = vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 2.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 2.0],
            [2.0, 0.0, 2.0],
            [2.0, 2.0, 2.0],
            [0.0, 2.0, 2.0],
        ];
        let triangles = vec![
            [0, 2, 1],
            [0, 3, 2], // -Z
            [4, 5, 6],
            [4, 6, 7], // +Z
            [0, 1, 5],
            [0, 5, 4], // -Y
            [2, 3, 7],
            [2, 7, 6], // +Y
            [1, 2, 6],
            [1, 6, 5], // +X
            [3, 0, 4],
            [3, 4, 7], // -X
        ];
        ReferenceMesh {
            name: "box".into(),
            source_format: "test".into(),
            origin_world: DVec3::ZERO,
            vertices,
            element_idx: vec![0; triangles.len()],
            triangles,
            elements: vec![MeshElementMeta {
                guid: Some("0123456789ABCDEFabcdef".into()),
                name: "Box".into(),
                ifc_type: Some("IfcBuildingElementProxy".into()),
            }],
            warnings: Vec::new(),
        }
    }

    #[test]
    fn analytical_signed_distance_plane_box_and_cylinder() {
        // 1. Tilted plane with normal (0, 0.6, 0.8) through origin.
        let n = DVec3::new(0.0, 0.6, 0.8);
        let u = DVec3::X;
        let v = n.cross(u).normalize();
        let p0 = (-5.0 * u - 5.0 * v).to_array();
        let p1 = (5.0 * u - 5.0 * v).to_array();
        let p2 = (5.0 * u + 5.0 * v).to_array();
        let p3 = (-5.0 * u + 5.0 * v).to_array();
        let plane = ReferenceMesh {
            name: "plane".into(),
            source_format: "test".into(),
            origin_world: DVec3::ZERO,
            vertices: vec![p0, p1, p2, p3],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
            element_idx: vec![0, 0],
            elements: vec![MeshElementMeta {
                guid: None,
                name: "Plane".into(),
                ifc_type: None,
            }],
            warnings: Vec::new(),
        };
        let bvh = MeshBvh::build(&plane).expect("plane bvh");
        for offset in [-0.37_f64, 0.0, 0.42] {
            let pt = (n * offset + u * 0.25 - v * 0.1).to_array();
            let hit = bvh.closest_point(&plane, pt, 5.0).expect("hit");
            assert!(
                (hit.signed_distance - offset).abs() < 1e-12,
                "expected {}, got {}",
                offset,
                hit.signed_distance
            );
        }

        // 2. Unit box: outside (+0.5), inside (-0.25), corner (+sqrt(3)*0.1).
        let box_mesh = unit_box_mesh();
        let bbvh = MeshBvh::build(&box_mesh).expect("box bvh");
        let h_out = bbvh
            .closest_point(&box_mesh, [1.0, 1.0, 2.5], 5.0)
            .expect("out");
        assert!((h_out.signed_distance - 0.5).abs() < 1e-12);
        let h_in = bbvh
            .closest_point(&box_mesh, [1.0, 1.0, 1.75], 5.0)
            .expect("in");
        assert!((h_in.signed_distance + 0.25).abs() < 1e-12);
        let h_corner = bbvh
            .closest_point(&box_mesh, [2.1, 2.1, 2.1], 5.0)
            .expect("corner");
        let expected_corner = (3.0_f64 * 0.01).sqrt();
        assert!((h_corner.signed_distance - expected_corner).abs() < 1e-12);

        // 3. Cylinder (radius 1.0, high facet count for < 1e-4 analytical match).
        let segs = 1024usize;
        let r = 1.0_f64;
        let mut verts = Vec::with_capacity(segs * 2);
        let mut tris = Vec::with_capacity(segs * 2);
        for i in 0..segs {
            let th = (i as f64 / segs as f64) * std::f64::consts::TAU;
            verts.push([r * th.cos(), r * th.sin(), -2.0]);
            verts.push([r * th.cos(), r * th.sin(), 2.0]);
        }
        for i in 0..segs {
            let ni = (i + 1) % segs;
            let a = (i * 2) as u32;
            let b = (i * 2 + 1) as u32;
            let c = (ni * 2) as u32;
            let d = (ni * 2 + 1) as u32;
            tris.push([a, c, d]);
            tris.push([a, d, b]);
        }
        let cyl = ReferenceMesh {
            name: "cyl".into(),
            source_format: "test".into(),
            origin_world: DVec3::ZERO,
            vertices: verts,
            element_idx: vec![0; tris.len()],
            triangles: tris,
            elements: vec![MeshElementMeta {
                guid: None,
                name: "Cyl".into(),
                ifc_type: None,
            }],
            warnings: Vec::new(),
        };
        let cbvh = MeshBvh::build(&cyl).expect("cyl bvh");
        let c_out = cbvh
            .closest_point(&cyl, [1.25, 0.0, 0.0], 5.0)
            .expect("cyl out");
        assert!(
            (c_out.signed_distance - 0.25).abs() < 1e-5,
            "c_out={} expected 0.25",
            c_out.signed_distance
        );
        let c_in = cbvh
            .closest_point(&cyl, [0.75, 0.0, 0.0], 5.0)
            .expect("cyl in");
        assert!(
            (c_in.signed_distance + 0.25).abs() < 1e-5,
            "c_in={} expected -0.25",
            c_in.signed_distance
        );
    }
}
