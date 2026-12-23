use crate::CloudPointGpu;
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
        }
    }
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
    let o = Vec3::from_array(ray_origin);
    let d = Vec3::from_array(ray_dir).normalize_or_zero();
    if d.length_squared() < 0.5 || points.is_empty() {
        return None;
    }
    let max_tan2 = max_tan_angle.max(1e-4) * max_tan_angle.max(1e-4);

    // Parallel reduction across chunks so picking on 10M-80M points stays interactive (<15 ms).
    let best = points
        .par_chunks(65_536)
        .enumerate()
        .filter_map(|(chunk_idx, chunk)| {
            let base = chunk_idx * 65_536;
            let mut local_best: Option<(usize, f32, f32)> = None; // (idx, t, tan2)
            for (i, pt) in chunk.iter().enumerate() {
                let cls_bit = 1u32 << (pt.classification().min(31));
                if (class_mask & cls_bit) == 0 {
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
                let tan2 = perp_sq / (t * t);
                if tan2 <= max_tan2 {
                    let better = match local_best {
                        None => true,
                        Some((best_idx, best_t, best_tan2)) => {
                            // Strict total order: front-most visible surface wins deterministically
                            // regardless of rayon chunk split shape.
                            (t, tan2, base + i) < (best_t, best_tan2, best_idx)
                        }
                    };
                    if better {
                        local_best = Some((base + i, t, tan2));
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
            CloudPointGpu::new([0.0, 5.0, 0.0], 0.5, [255, 0, 0, 255], 5),  // Veg (front)
            CloudPointGpu::new([0.0, 10.0, 0.0], 0.5, [0, 255, 0, 255], 2), // Ground (behind)
            CloudPointGpu::new([50.0, 5.0, 0.0], 0.5, [0, 0, 255, 255], 2), // Off-ray
        ];
        // All classes visible -> picks front Veg point (idx 0).
        let (idx, _) = pick_nearest_point_to_ray(
            &pts,
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            0.02,
            u32::MAX,
            None,
        )
        .unwrap();
        assert_eq!(idx, 0);

        // Hide Class 5 (Veg) -> picks Ground point behind it (idx 1).
        let mask_no_veg = u32::MAX & !(1u32 << 5);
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
        let (idx, _) = pick_nearest_point_to_ray(
            &pts,
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            0.02,
            u32::MAX,
            None,
        )
        .unwrap();
        assert_eq!(idx, 0);
    }
}
