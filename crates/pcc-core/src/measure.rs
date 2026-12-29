use crate::{CloudPointGpu, DxfPoint3d, DxfPolyline3d};
use glam::{DVec3, Vec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Exact f64 survey coordinates and attributes of a picked 3D point.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PointMeasurement {
    pub world_xyz: [f64; 3],
    pub local_xyz: [f32; 3],
    pub classification: u8,
    pub intensity: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snap_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snap_layer: Option<String>,
}

impl PointMeasurement {
    pub fn from_gpu_point(pt: CloudPointGpu, origin_world: DVec3) -> Self {
        Self {
            world_xyz: [
                origin_world.x + pt.pos[0] as f64,
                origin_world.y + pt.pos[1] as f64,
                origin_world.z + pt.pos[2] as f64,
            ],
            local_xyz: pt.pos,
            classification: pt.classification(),
            intensity: pt.intensity(),
            snap_kind: Some("cloud".to_string()),
            snap_layer: None,
        }
    }

    pub fn from_dxf_snap(
        world_xyz: [f64; 3],
        origin_world: DVec3,
        snap_kind: &str,
        layer: &str,
    ) -> Self {
        Self {
            world_xyz,
            local_xyz: [
                (world_xyz[0] - origin_world.x) as f32,
                (world_xyz[1] - origin_world.y) as f32,
                (world_xyz[2] - origin_world.z) as f32,
            ],
            classification: 0,
            intensity: 0.0,
            snap_kind: Some(snap_kind.to_string()),
            snap_layer: Some(layer.to_string()),
        }
    }
}

/// Hit result from ray-picking visible DXF points, vertices, or polyline segments.
#[derive(Debug, Clone)]
pub struct DxfRayHit {
    pub measurement: PointMeasurement,
    pub ray_t: f32,
    pub tan_sq: f32,
}

/// Deterministic f64 3D survey distance breakdown between two world-space points.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistanceMeasurement {
    pub p1: [f64; 3],
    pub p2: [f64; 3],
    pub slope_dist: f64,
    pub horiz_dist: f64,
    pub delta_z: f64,
    /// Grade in percent (`delta_z / horiz_dist * 100.0`), or `None` for purely vertical pairs.
    pub grade_pct: Option<f64>,
}

pub fn measure_distance(p1: [f64; 3], p2: [f64; 3]) -> DistanceMeasurement {
    let dx = p2[0] - p1[0];
    let dy = p2[1] - p1[1];
    let dz = p2[2] - p1[2];
    let horiz_dist = (dx * dx + dy * dy).sqrt();
    let slope_dist = (dx * dx + dy * dy + dz * dz).sqrt();
    let grade_pct = if horiz_dist > 1e-9 {
        Some((dz / horiz_dist) * 100.0)
    } else {
        None
    };
    DistanceMeasurement {
        p1,
        p2,
        slope_dist,
        horiz_dist,
        delta_z: dz,
        grade_pct,
    }
}

/// Exact f64 2D planimetric polygon area (shoelace formula) in square survey units.
pub fn polygon_area_2d(pts: &[[f64; 3]]) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum.abs()
}

/// Pick the closest front-most visible point inside a narrow angular cone around `(ray_origin, ray_dir)`.
/// Respects both the 32-bit ASPRS `class_mask` and optional active `slice_bounds` `(min, max)`
/// so hidden or GPU-clipped points are never picked.
pub fn pick_nearest_point_to_ray(
    points: &[CloudPointGpu],
    ray_origin: [f32; 3],
    ray_dir: [f32; 3],
    max_tan_angle: f32,
    class_mask: u32,
    slice_bounds: Option<([f32; 3], [f32; 3])>,
) -> Option<(usize, CloudPointGpu)> {
    pick_nearest_point_to_ray_ex(
        points,
        ray_origin,
        ray_dir,
        max_tan_angle,
        class_mask,
        slice_bounds,
        None,
        false,
    )
}

/// Extended ray picker supporting orthographic world-space cylinder picking (`ortho_radius: Some(r)`)
/// and skipping GPU-hidden SOR outliers (`hide_sor_outliers: true`).
#[allow(clippy::too_many_arguments)]
pub fn pick_nearest_point_to_ray_ex(
    points: &[CloudPointGpu],
    ray_origin: [f32; 3],
    ray_dir: [f32; 3],
    max_tan_angle: f32,
    class_mask: u32,
    slice_bounds: Option<([f32; 3], [f32; 3])>,
    ortho_radius: Option<f32>,
    hide_sor_outliers: bool,
) -> Option<(usize, CloudPointGpu)> {
    let o = Vec3::from_array(ray_origin);
    let d = Vec3::from_array(ray_dir).normalize_or_zero();
    if d.length_squared() < 0.5 || points.is_empty() {
        return None;
    }
    let max_tan2 = max_tan_angle.max(1e-4) * max_tan_angle.max(1e-4);
    let max_ortho_r2 = ortho_radius.map(|r| {
        let clamped = r.max(1e-4);
        clamped * clamped
    });

    let best = points
        .par_chunks(65_536)
        .enumerate()
        .filter_map(|(chunk_idx, chunk)| {
            let base = chunk_idx * 65_536;
            let mut local_best: Option<(usize, f32, f32)> = None;
            for (i, pt) in chunk.iter().enumerate() {
                let cls_bit = 1u32 << (pt.classification().min(31));
                if (class_mask & cls_bit) == 0 {
                    continue;
                }
                if hide_sor_outliers && pt.is_sor_outlier() {
                    continue;
                }
                if let Some((smin, smax)) = slice_bounds {
                    if pt.pos[0] < smin[0]
                        || pt.pos[0] > smax[0]
                        || pt.pos[1] < smin[1]
                        || pt.pos[1] > smax[1]
                        || pt.pos[2] < smin[2]
                        || pt.pos[2] > smax[2]
                    {
                        continue;
                    }
                }
                let v = Vec3::from_array(pt.pos) - o;
                let t = v.dot(d);
                if t <= 0.05 {
                    continue;
                }
                let perp_sq = (v - d * t).length_squared();
                let (metric_sq, hit) = match max_ortho_r2 {
                    Some(r2) => (perp_sq, perp_sq <= r2),
                    None => {
                        let tan2 = perp_sq / (t * t);
                        (tan2, tan2 <= max_tan2)
                    }
                };
                if hit {
                    let better = match local_best {
                        None => true,
                        Some((best_idx, best_t, best_metric)) => {
                            (t, metric_sq, base + i) < (best_t, best_metric, best_idx)
                        }
                    };
                    if better {
                        local_best = Some((base + i, t, metric_sq));
                    }
                }
            }
            local_best
        })
        .reduce_with(|a, b| {
            if (a.1, a.2, a.0) < (b.1, b.2, b.0) {
                a
            } else {
                b
            }
        });

    best.map(|(idx, _, _)| (idx, points[idx]))
}

fn in_slice_bounds(local: Vec3, slice_bounds: Option<([f32; 3], [f32; 3])>) -> bool {
    match slice_bounds {
        None => true,
        Some((smin, smax)) => {
            local.x >= smin[0]
                && local.x <= smax[0]
                && local.y >= smin[1]
                && local.y <= smax[1]
                && local.z >= smin[2]
                && local.z <= smax[2]
        }
    }
}

/// Closest parameter `s in [0, 1]` on finite segment `[a, b]` to ray `(o, d)` (`d` normalized),
/// returning `(s, ray_t, tan_sq)` when the closest point lies in front of the camera (`ray_t > 0.05`).
fn closest_ray_to_segment(o: Vec3, d: Vec3, a: Vec3, b: Vec3) -> Option<(f32, f32, f32)> {
    let u = b - a;
    let w0 = a - o;
    let uu = u.dot(u);
    if uu < 1e-12 {
        let t = w0.dot(d);
        if t <= 0.05 {
            return None;
        }
        let perp_sq = (w0 - d * t).length_squared();
        return Some((0.0, t, perp_sq / (t * t)));
    }
    let du = d.dot(u);
    let dw = d.dot(w0);
    let uw = u.dot(w0);
    let denom = uu - du * du;
    let mut s = if denom.abs() > 1e-7 {
        ((du * dw - uw) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut p = a + u * s;
    let mut v = p - o;
    let mut t = v.dot(d);
    if denom.abs() <= 1e-7 {
        // Nearly parallel ray and segment: choose whichever endpoint projects closer in front.
        let t0 = (a - o).dot(d);
        let t1 = (b - o).dot(d);
        s = if t0 > 0.05 && (t1 <= 0.05 || t0 <= t1) {
            0.0
        } else if t1 > 0.05 {
            1.0
        } else {
            return None;
        };
        p = a + u * s;
        v = p - o;
        t = v.dot(d);
    }
    if t <= 0.05 {
        // Fallback: check endpoints in case the unconstrained closest point landed behind camera.
        let mut best_ep: Option<(f32, f32, f32)> = None;
        for (ep_s, ep_p) in [(0.0f32, a), (1.0f32, b)] {
            let ev = ep_p - o;
            let et = ev.dot(d);
            if et > 0.05 {
                let tan_sq = (ev - d * et).length_squared() / (et * et);
                if best_ep.is_none_or(|(_, bt, bts)| (bts, bt) > (tan_sq, et)) {
                    best_ep = Some((ep_s, et, tan_sq));
                }
            }
        }
        return best_ep;
    }
    let perp_sq = (v - d * t).length_squared();
    Some((s, t, perp_sq / (t * t)))
}

/// Pick the nearest visible DXF point, polyline vertex, or polyline segment inside the ray cone.
/// Gives exact vertices and `DxfPoint3d` markers priority over segments within `max_tan_angle * 0.65`
/// for crisp CAD magnetic vertex snapping.
pub fn pick_nearest_dxf_to_ray(
    polylines: &[DxfPolyline3d],
    points: &[DxfPoint3d],
    origin_world: DVec3,
    ray_origin: [f32; 3],
    ray_dir: [f32; 3],
    max_tan_angle: f32,
    slice_bounds: Option<([f32; 3], [f32; 3])>,
) -> Option<DxfRayHit> {
    pick_nearest_dxf_to_ray_ex(
        polylines,
        points,
        origin_world,
        ray_origin,
        ray_dir,
        max_tan_angle,
        slice_bounds,
        None,
    )
}

/// Extended DXF ray picker supporting orthographic world-space cylinder snapping (`ortho_radius: Some(r)`).
#[allow(clippy::too_many_arguments)]
pub fn pick_nearest_dxf_to_ray_ex(
    polylines: &[DxfPolyline3d],
    points: &[DxfPoint3d],
    origin_world: DVec3,
    ray_origin: [f32; 3],
    ray_dir: [f32; 3],
    max_tan_angle: f32,
    slice_bounds: Option<([f32; 3], [f32; 3])>,
    ortho_radius: Option<f32>,
) -> Option<DxfRayHit> {
    let o = Vec3::from_array(ray_origin);
    let d = Vec3::from_array(ray_dir).normalize_or_zero();
    if d.length_squared() < 0.5 || (polylines.is_empty() && points.is_empty()) {
        return None;
    }
    let max_limit = ortho_radius.unwrap_or(max_tan_angle).max(1e-4);
    let max_limit2 = max_limit * max_limit;
    let vertex_limit2 = (max_limit * 0.65) * (max_limit * 0.65);
    let use_ortho = ortho_radius.is_some();

    let to_local = |w: [f64; 3]| -> Vec3 {
        Vec3::new(
            (w[0] - origin_world.x) as f32,
            (w[1] - origin_world.y) as f32,
            (w[2] - origin_world.z) as f32,
        )
    };

    let mut best_vertex: Option<(f32, f32, [f64; 3], &str, &str)> = None;
    let mut best_seg: Option<(f32, f32, [f64; 3], &str)> = None;

    for pt in points {
        let local = to_local(pt.pos);
        if !in_slice_bounds(local, slice_bounds) {
            continue;
        }
        let v = local - o;
        let t = v.dot(d);
        if t <= 0.05 {
            continue;
        }
        let perp_sq = (v - d * t).length_squared();
        let metric_sq = if use_ortho {
            perp_sq
        } else {
            perp_sq / (t * t)
        };
        if metric_sq <= max_limit2
            && best_vertex.is_none_or(|(bts, bt, _, _, _)| (metric_sq, t) < (bts, bt))
        {
            best_vertex = Some((metric_sq, t, pt.pos, "dxf_point", pt.layer.as_str()));
        }
    }

    for pl in polylines {
        let n = pl.vertices.len();
        if n == 0 {
            continue;
        }
        for &w in &pl.vertices {
            let local = to_local(w);
            if !in_slice_bounds(local, slice_bounds) {
                continue;
            }
            let v = local - o;
            let t = v.dot(d);
            if t <= 0.05 {
                continue;
            }
            let perp_sq = (v - d * t).length_squared();
            let metric_sq = if use_ortho {
                perp_sq
            } else {
                perp_sq / (t * t)
            };
            if metric_sq <= max_limit2
                && best_vertex.is_none_or(|(bts, bt, _, _, _)| (metric_sq, t) < (bts, bt))
            {
                best_vertex = Some((metric_sq, t, w, "dxf_vertex", pl.layer.as_str()));
            }
        }
        let seg_count = if pl.closed && n >= 2 {
            n
        } else {
            n.saturating_sub(1)
        };
        for i in 0..seg_count {
            let wa = pl.vertices[i];
            let wb = pl.vertices[(i + 1) % n];
            let la = to_local(wa);
            let lb = to_local(wb);
            if let Some((s, t, tan_sq)) = closest_ray_to_segment(o, d, la, lb) {
                let metric_sq = if use_ortho { tan_sq * (t * t) } else { tan_sq };
                if metric_sq <= max_limit2 {
                    let s64 = s as f64;
                    let w_hit = [
                        wa[0] + s64 * (wb[0] - wa[0]),
                        wa[1] + s64 * (wb[1] - wa[1]),
                        wa[2] + s64 * (wb[2] - wa[2]),
                    ];
                    if !in_slice_bounds(to_local(w_hit), slice_bounds) {
                        continue;
                    }
                    if best_seg.is_none_or(|(bts, bt, _, _)| (metric_sq, t) < (bts, bt)) {
                        best_seg = Some((metric_sq, t, w_hit, pl.layer.as_str()));
                    }
                }
            }
        }
    }

    if let Some((v_ts, v_t, v_w, kind, layer)) = best_vertex {
        if v_ts <= vertex_limit2 || best_seg.is_none() {
            return Some(DxfRayHit {
                measurement: PointMeasurement::from_dxf_snap(v_w, origin_world, kind, layer),
                ray_t: v_t,
                tan_sq: v_ts,
            });
        }
    }
    if let Some((s_ts, s_t, s_w, layer)) = best_seg {
        if let Some((v_ts, v_t, v_w, kind, v_layer)) = best_vertex {
            if (v_ts, v_t) <= (s_ts, s_t) {
                return Some(DxfRayHit {
                    measurement: PointMeasurement::from_dxf_snap(v_w, origin_world, kind, v_layer),
                    ray_t: v_t,
                    tan_sq: v_ts,
                });
            }
        }
        return Some(DxfRayHit {
            measurement: PointMeasurement::from_dxf_snap(s_w, origin_world, "dxf_segment", layer),
            ray_t: s_t,
            tan_sq: s_ts,
        });
    }
    None
}

/// Resolve whether a Measure (`M`) click should snap to a DXF hit or a cloud point.
/// Scales the depth bias modestly with ray distance (`max(0.25, 0.015 * ct)`) so planimetric
/// DXF linework slightly below ground still snaps reliably without pulling through distant walls.
pub fn choose_measure_hit(
    dxf_hit: Option<DxfRayHit>,
    cloud_hit: Option<(f32, CloudPointGpu)>,
    origin_world: DVec3,
) -> Option<PointMeasurement> {
    match (dxf_hit, cloud_hit) {
        (Some(dh), Some((ct, _))) if dh.ray_t <= ct + 0.25f32.max(0.015 * ct) => {
            Some(dh.measurement)
        }
        (Some(dh), None) => Some(dh.measurement),
        (_, Some((_, pt))) => Some(PointMeasurement::from_gpu_point(pt, origin_world)),
        (None, None) => None,
    }
}

/// Find the exact nearest point on any visible DXF point or polyline segment to `world_pt`
/// in full f64 survey coordinates (optionally filtered case-insensitively by `layer_filter`).
/// Uses 2D plan (XY) projection and interpolates Z at that station so horizontal offset is exact
/// even on sloped 3D breaklines. Use [`nearest_dxf_point_to_world_with_mode`] with `use_3d = true`
/// when true 3D Euclidean nearest-point projection is requested.
pub fn nearest_dxf_point_to_world(
    world_pt: [f64; 3],
    polylines: &[DxfPolyline3d],
    points: &[DxfPoint3d],
    origin_world: DVec3,
    layer_filter: Option<&str>,
) -> Option<(PointMeasurement, DistanceMeasurement)> {
    nearest_dxf_point_to_world_with_mode(
        world_pt,
        polylines,
        points,
        origin_world,
        layer_filter,
        false,
    )
}

/// Same as [`nearest_dxf_point_to_world`], switching between XY plan projection (`use_3d = false`,
/// default surveyor offset) and full 3D Euclidean segment projection (`use_3d = true`).
pub fn nearest_dxf_point_to_world_with_mode(
    world_pt: [f64; 3],
    polylines: &[DxfPolyline3d],
    points: &[DxfPoint3d],
    origin_world: DVec3,
    layer_filter: Option<&str>,
    use_3d: bool,
) -> Option<(PointMeasurement, DistanceMeasurement)> {
    let filter_norm = layer_filter
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase());
    let layer_ok = |layer: &str| -> bool {
        match &filter_norm {
            None => true,
            Some(f) => layer.to_ascii_lowercase() == *f,
        }
    };

    let p = DVec3::from_array(world_pt);
    let score_of = |w: [f64; 3]| -> (f64, f64) {
        let diff = DVec3::from_array(w) - p;
        if use_3d {
            (diff.length_squared(), 0.0)
        } else {
            let xy2 = diff.x * diff.x + diff.y * diff.y;
            (xy2, diff.z * diff.z)
        }
    };
    struct BestDxfHit<'a> {
        score: (f64, f64),
        world: [f64; 3],
        kind: &'a str,
        layer: &'a str,
    }
    let mut best: Option<BestDxfHit<'_>> = None;

    for pt in points {
        if !layer_ok(&pt.layer) {
            continue;
        }
        let sc = score_of(pt.pos);
        if best.as_ref().is_none_or(|b| sc < b.score) {
            best = Some(BestDxfHit {
                score: sc,
                world: pt.pos,
                kind: "dxf_point",
                layer: pt.layer.as_str(),
            });
        }
    }

    for pl in polylines {
        if !layer_ok(&pl.layer) {
            continue;
        }
        let n = pl.vertices.len();
        if n == 0 {
            continue;
        }
        if n == 1 {
            let w = pl.vertices[0];
            let sc = score_of(w);
            if best.as_ref().is_none_or(|b| sc < b.score) {
                best = Some(BestDxfHit {
                    score: sc,
                    world: w,
                    kind: "dxf_vertex",
                    layer: pl.layer.as_str(),
                });
            }
            continue;
        }
        let seg_count = if pl.closed { n } else { n - 1 };
        for i in 0..seg_count {
            let a = DVec3::from_array(pl.vertices[i]);
            let b = DVec3::from_array(pl.vertices[(i + 1) % n]);
            let ab = b - a;
            let s = if use_3d {
                let len2 = ab.length_squared();
                if len2 > 1e-18 {
                    ((p - a).dot(ab) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            } else {
                let ab_xy2 = ab.x * ab.x + ab.y * ab.y;
                if ab_xy2 > 1e-18 {
                    let pa_x = p.x - a.x;
                    let pa_y = p.y - a.y;
                    ((pa_x * ab.x + pa_y * ab.y) / ab_xy2).clamp(0.0, 1.0)
                } else if ab.z.abs() > 1e-9 {
                    // Purely vertical linework (e.g. pole axis): project along Z.
                    ((p.z - a.z) / ab.z).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            };
            let proj = a + ab * s;
            let proj_arr = proj.to_array();
            let sc = score_of(proj_arr);
            let kind = if s <= 1e-6 || s >= 1.0 - 1e-6 {
                "dxf_vertex"
            } else {
                "dxf_segment"
            };
            if best.as_ref().is_none_or(|b| sc < b.score) {
                best = Some(BestDxfHit {
                    score: sc,
                    world: proj_arr,
                    kind,
                    layer: pl.layer.as_str(),
                });
            }
        }
    }

    best.map(|b| {
        let m = PointMeasurement::from_dxf_snap(b.world, origin_world, b.kind, b.layer);
        let d = measure_distance(world_pt, b.world);
        (m, d)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measure_distance_and_area_compute_exact_f64_survey_math() {
        let d = measure_distance([100.0, 200.0, 50.0], [103.0, 204.0, 51.0]);
        assert!((d.horiz_dist - 5.0).abs() < 1e-9);
        assert!((d.delta_z - 1.0).abs() < 1e-9);
        assert!((d.slope_dist - 26.0f64.sqrt()).abs() < 1e-9);
        assert!((d.grade_pct.unwrap() - 20.0).abs() < 1e-9);

        // Purely vertical pole measurement must return grade_pct = None (never Inf/NaN).
        let pole = measure_distance([10.0, 20.0, 0.0], [10.0, 20.0, 7.2]);
        assert_eq!(pole.horiz_dist, 0.0);
        assert!((pole.delta_z - 7.2).abs() < 1e-9);
        assert!(pole.grade_pct.is_none());

        // 10m x 5m rectangle area = 50 sq m.
        let area = polygon_area_2d(&[
            [0.0, 0.0, 1.0],
            [10.0, 0.0, 1.0],
            [10.0, 5.0, 2.0],
            [0.0, 5.0, 2.0],
        ]);
        assert!((area - 50.0).abs() < 1e-9);
    }

    #[test]
    fn ray_picker_selects_front_point_and_respects_class_mask_and_slice_box() {
        let pts = vec![
            CloudPointGpu::new([0.0, 5.0, 0.0], 0.5, [255, 0, 0, 255], 5), // Veg (front)
            CloudPointGpu::new([0.0, 10.0, 0.0], 0.5, [0, 255, 0, 255], 2), // Ground (behind)
            CloudPointGpu::new([50.0, 5.0, 0.0], 0.5, [0, 0, 255, 255], 2), // Off-ray
        ];
        // All classes visible -> picks front Veg point (idx 0).
        let (idx, _) =
            pick_nearest_point_to_ray(&pts, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.02, u32::MAX, None)
                .unwrap();
        assert_eq!(idx, 0);

        // Hide Class 5 (Veg) -> picks Ground point behind it (idx 1).
        let mask_no_veg = !(1u32 << 5);
        let (idx2, _) = pick_nearest_point_to_ray(
            &pts,
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            0.02,
            mask_no_veg,
            None,
        )
        .unwrap();
        assert_eq!(idx2, 1);

        // Active slice box excluding y=5.0 -> skips GPU-clipped front point and picks idx 1.
        let slice = Some(([-5.0, 8.0, -5.0], [5.0, 15.0, 5.0]));
        let (idx3, _) = pick_nearest_point_to_ray(
            &pts,
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            0.02,
            u32::MAX,
            slice,
        )
        .unwrap();
        assert_eq!(idx3, 1);
    }

    #[test]
    fn picker_does_not_drift_behind_front_surface() {
        // Points at t=100, 104, 109, 114 with shrinking off-axis offsets inside the cone:
        // a strictly transitive comparator must always pick the front-most surface (t=100, idx 0).
        let pts = vec![
            CloudPointGpu::new([0.8, 100.0, 0.0], 0.5, [255, 0, 0, 255], 2),
            CloudPointGpu::new([0.5, 104.0, 0.0], 0.5, [0, 255, 0, 255], 2),
            CloudPointGpu::new([0.2, 109.0, 0.0], 0.5, [0, 0, 255, 255], 2),
            CloudPointGpu::new([0.0, 114.0, 0.0], 0.5, [255, 255, 0, 255], 2),
        ];
        let (idx, _) =
            pick_nearest_point_to_ray(&pts, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.02, u32::MAX, None)
                .unwrap();
        assert_eq!(idx, 0);
    }

    #[test]
    fn dxf_ray_picker_snaps_vertices_segments_closing_edges_points_and_respects_slice() {
        let origin = DVec3::new(500_000.0, 5_000_000.0, 750.0);
        let polylines = vec![
            DxfPolyline3d {
                layer: "ROAD_MARKING".to_string(),
                vertices: vec![
                    [origin.x - 5.0, origin.y + 10.0, origin.z],
                    [origin.x + 5.0, origin.y + 10.0, origin.z],
                ],
                closed: false,
            },
            DxfPolyline3d {
                layer: "CURB".to_string(),
                vertices: vec![
                    [origin.x - 2.0, origin.y + 20.0, origin.z + 1.0],
                    [origin.x + 2.0, origin.y + 20.0, origin.z + 1.0],
                    [origin.x + 2.0, origin.y + 24.0, origin.z + 1.0],
                ],
                closed: true,
            },
        ];
        let points = vec![DxfPoint3d {
            layer: "POLE".to_string(),
            pos: [origin.x + 8.0, origin.y + 12.0, origin.z + 3.0],
        }];

        // Midpoint of ROAD_MARKING segment.
        let hit_seg = pick_nearest_dxf_to_ray(
            &polylines,
            &points,
            origin,
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            0.01,
            None,
        )
        .unwrap();
        assert_eq!(
            hit_seg.measurement.snap_kind.as_deref(),
            Some("dxf_segment")
        );
        assert_eq!(
            hit_seg.measurement.snap_layer.as_deref(),
            Some("ROAD_MARKING")
        );
        assert!((hit_seg.measurement.world_xyz[0] - origin.x).abs() < 1e-4);
        assert!((hit_seg.measurement.world_xyz[1] - (origin.y + 10.0)).abs() < 1e-4);

        // Aim slightly off the left vertex (inside magnetic vertex cone) -> prefers dxf_vertex.
        let hit_vtx = pick_nearest_dxf_to_ray(
            &polylines,
            &points,
            origin,
            [-4.96, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            0.01,
            None,
        )
        .unwrap();
        assert_eq!(hit_vtx.measurement.snap_kind.as_deref(), Some("dxf_vertex"));
        assert!((hit_vtx.measurement.world_xyz[0] - (origin.x - 5.0)).abs() < 1e-6);

        // Aim at closing segment of CURB triangle (from (+2,+24) back to (-2,+20)) at (0, +22, +1).
        let dir_close = Vec3::new(0.0, 22.0, 1.0).normalize().to_array();
        let hit_close = pick_nearest_dxf_to_ray(
            &polylines,
            &points,
            origin,
            [0.0, 0.0, 0.0],
            dir_close,
            0.01,
            None,
        )
        .unwrap();
        assert_eq!(hit_close.measurement.snap_layer.as_deref(), Some("CURB"));
        assert!((hit_close.measurement.world_xyz[0] - origin.x).abs() < 1e-3);
        assert!((hit_close.measurement.world_xyz[1] - (origin.y + 22.0)).abs() < 1e-3);
        assert!((hit_close.measurement.world_xyz[2] - (origin.z + 1.0)).abs() < 1e-3);

        // Aim at POLE DxfPoint3d.
        let dir_pole = Vec3::new(8.0, 12.0, 3.0).normalize().to_array();
        let hit_pt = pick_nearest_dxf_to_ray(
            &polylines,
            &points,
            origin,
            [0.0, 0.0, 0.0],
            dir_pole,
            0.01,
            None,
        )
        .unwrap();
        assert_eq!(hit_pt.measurement.snap_kind.as_deref(), Some("dxf_point"));
        assert_eq!(hit_pt.measurement.snap_layer.as_deref(), Some("POLE"));

        // Slice box excluding y=10 skips ROAD_MARKING and finds nothing along y-axis z=0.
        let slice = Some(([-10.0, 15.0, -5.0], [10.0, 25.0, 5.0]));
        assert!(pick_nearest_dxf_to_ray(
            &polylines,
            &points,
            origin,
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            0.01,
            slice,
        )
        .is_none());
    }

    #[test]
    fn nearest_dxf_point_to_world_projects_clamps_and_filters_layer() {
        let origin = DVec3::new(400_000.0, 4_500_000.0, 100.0);
        let polylines = vec![
            DxfPolyline3d {
                layer: "ROAD_MARKING".to_string(),
                vertices: vec![
                    [origin.x, origin.y, origin.z],
                    [origin.x + 10.0, origin.y, origin.z],
                ],
                closed: false,
            },
            DxfPolyline3d {
                layer: "CURB".to_string(),
                vertices: vec![
                    [origin.x, origin.y + 0.5, origin.z + 0.15],
                    [origin.x + 10.0, origin.y + 0.5, origin.z + 0.15],
                ],
                closed: false,
            },
        ];
        let points = vec![DxfPoint3d {
            layer: "POLE".to_string(),
            pos: [origin.x + 20.0, origin.y + 1.0, origin.z],
        }];

        // Point 3 cm lateral and 1 cm above the middle of ROAD_MARKING.
        let (m, d) = nearest_dxf_point_to_world(
            [origin.x + 4.0, origin.y + 0.03, origin.z + 0.01],
            &polylines,
            &points,
            origin,
            None,
        )
        .unwrap();
        assert_eq!(m.snap_kind.as_deref(), Some("dxf_segment"));
        assert_eq!(m.snap_layer.as_deref(), Some("ROAD_MARKING"));
        assert!((d.horiz_dist - 0.03).abs() < 1e-9);
        assert!((d.delta_z + 0.01).abs() < 1e-9);

        // Beyond segment end clamps to endpoint (dxf_vertex).
        let (m_end, d_end) = nearest_dxf_point_to_world(
            [origin.x - 2.0, origin.y, origin.z],
            &polylines,
            &points,
            origin,
            Some("road_marking"),
        )
        .unwrap();
        assert_eq!(m_end.snap_kind.as_deref(), Some("dxf_vertex"));
        assert!((d_end.horiz_dist - 2.0).abs() < 1e-9);

        // Layer filter picks CURB instead of closer ROAD_MARKING.
        let (m_curb, d_curb) = nearest_dxf_point_to_world(
            [origin.x + 4.0, origin.y + 0.03, origin.z + 0.01],
            &polylines,
            &points,
            origin,
            Some("CURB"),
        )
        .unwrap();
        assert_eq!(m_curb.snap_layer.as_deref(), Some("CURB"));
        assert!((d_curb.horiz_dist - 0.47).abs() < 1e-9);
        assert!((d_curb.delta_z - 0.14).abs() < 1e-9);
    }

    #[test]
    fn nearest_dxf_sloped_breakline_uses_plan_xy_projection() {
        let origin = DVec3::new(400_000.0, 4_500_000.0, 100.0);
        // 10% grade line from (0, 0, 0) to (10, 0, 1).
        let polylines = vec![DxfPolyline3d {
            layer: "CURB".to_string(),
            vertices: vec![
                [origin.x, origin.y, origin.z],
                [origin.x + 10.0, origin.y, origin.z + 1.0],
            ],
            closed: false,
        }];
        // Cloud point at (4, 0.03, 0.9): true plan offset = 0.03 m, line Z at station 4 = 0.4 m.
        let (m, d) = nearest_dxf_point_to_world(
            [origin.x + 4.0, origin.y + 0.03, origin.z + 0.9],
            &polylines,
            &[],
            origin,
            None,
        )
        .unwrap();
        assert_eq!(m.snap_kind.as_deref(), Some("dxf_segment"));
        assert!((m.world_xyz[0] - (origin.x + 4.0)).abs() < 1e-9);
        assert!((m.world_xyz[1] - origin.y).abs() < 1e-9);
        assert!((m.world_xyz[2] - (origin.z + 0.4)).abs() < 1e-9);
        assert!((d.horiz_dist - 0.03).abs() < 1e-9);
        assert!((d.delta_z - (-0.5)).abs() < 1e-9);

        // Explicit 3D mode slides along the sloped line toward p.z=0.9 (s = 40.9/101).
        let (m3d, d3d) = nearest_dxf_point_to_world_with_mode(
            [origin.x + 4.0, origin.y + 0.03, origin.z + 0.9],
            &polylines,
            &[],
            origin,
            None,
            true,
        )
        .unwrap();
        let s3d = 40.9f64 / 101.0;
        assert!((m3d.world_xyz[0] - (origin.x + 10.0 * s3d)).abs() < 1e-9);
        assert!(d3d.horiz_dist > 0.05);
    }

    #[test]
    fn choose_measure_hit_scales_depth_tolerance_with_distance() {
        let origin = DVec3::ZERO;
        let cloud_pt = CloudPointGpu::new([0.0, 40.0, 0.0], 0.5, [255, 255, 255, 255], 2);
        let dxf_close = DxfRayHit {
            measurement: PointMeasurement::from_dxf_snap(
                [0.0, 40.5, -0.4],
                origin,
                "dxf_vertex",
                "CURB",
            ),
            ray_t: 40.5, // within max(0.25, 0.015 * 40.0 = 0.60)
            tan_sq: 0.0,
        };
        let dxf_wall = DxfRayHit {
            measurement: PointMeasurement::from_dxf_snap(
                [0.0, 42.0, 0.0],
                origin,
                "dxf_vertex",
                "CURB",
            ),
            ray_t: 42.0, // beyond 40.6
            tan_sq: 0.0,
        };
        let picked = choose_measure_hit(Some(dxf_close), Some((40.0, cloud_pt)), origin).unwrap();
        assert_eq!(picked.snap_layer.as_deref(), Some("CURB"));
        let picked_cloud =
            choose_measure_hit(Some(dxf_wall), Some((40.0, cloud_pt)), origin).unwrap();
        assert!(picked_cloud.snap_layer.is_none());
    }

    #[test]
    fn point_measurement_serde_backwards_compatible() {
        let legacy = r#"{"world_xyz":[1.0,2.0,3.0],"local_xyz":[0.0,0.0,0.0],"classification":2,"intensity":0.5}"#;
        let parsed: PointMeasurement = serde_json::from_str(legacy).unwrap();
        assert!(parsed.snap_kind.is_none());
        assert!(parsed.snap_layer.is_none());
        let roundtrip = serde_json::to_string(&parsed).unwrap();
        assert!(!roundtrip.contains("snap_kind"));
        assert!(!roundtrip.contains("snap_layer"));
    }

    #[test]
    fn ortho_cylinder_pick_and_sor_hidden_outlier_exclusion() {
        let mut outlier = CloudPointGpu::new([0.0, 0.0, 5.0], 0.9, [255, 0, 0, 255], 2);
        outlier.set_sor_outlier(true);
        let inlier = CloudPointGpu::new([0.0, 0.0, 0.0], 0.5, [180, 180, 180, 255], 2);
        let off_axis = CloudPointGpu::new([2.0, 0.0, 8.0], 0.5, [180, 180, 180, 255], 2);
        let pts = [outlier, inlier, off_axis];

        // Ortho ray origin 2500m above target: angular cone would grab off_axis (2m away),
        // but ortho cylinder radius 0.5m must reject off_axis cleanly.
        let orig = [0.0, 0.0, 2500.0];
        let dir = [0.0, 0.0, -1.0];
        let (idx_all, _) =
            pick_nearest_point_to_ray_ex(&pts, orig, dir, 0.015, u32::MAX, None, Some(0.5), false)
                .unwrap();
        assert_eq!(idx_all, 0, "visible outlier is closest when not hidden");

        let (idx_sor, _) =
            pick_nearest_point_to_ray_ex(&pts, orig, dir, 0.015, u32::MAX, None, Some(0.5), true)
                .unwrap();
        assert_eq!(idx_sor, 1, "hidden SOR outlier must be skipped");

        // DXF ortho snapping rejects line 2m away even when ray origin is 2500m out.
        let origin = DVec3::ZERO;
        let far_line = vec![DxfPolyline3d {
            layer: "CURB".into(),
            vertices: vec![[2.0, -5.0, 0.0], [2.0, 5.0, 0.0]],
            closed: false,
        }];
        assert!(pick_nearest_dxf_to_ray_ex(
            &far_line,
            &[],
            origin,
            orig,
            dir,
            0.0085,
            None,
            Some(0.5)
        )
        .is_none());
        let near_line = vec![DxfPolyline3d {
            layer: "CURB".into(),
            vertices: vec![[0.2, -5.0, 0.0], [0.2, 5.0, 0.0]],
            closed: false,
        }];
        assert!(pick_nearest_dxf_to_ray_ex(
            &near_line,
            &[],
            origin,
            orig,
            dir,
            0.0085,
            None,
            Some(0.5)
        )
        .is_some());
    }
}
