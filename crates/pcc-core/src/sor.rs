use crate::CloudPointGpu;
use rayon::prelude::*;
use std::collections::HashMap;

/// Bit 8 in `CloudPointGpu::packed_ic` flags statistical outliers (unused by
/// classification bits `0..=7` and intensity bits `16..=31`).
pub const SOR_OUTLIER_BIT: u32 = 1 << 8;

/// Default neighborhood size for Statistical Outlier Removal.
pub const DEFAULT_SOR_K: usize = 12;
/// Default standard-deviation multiplier above mean k-NN distance.
pub const DEFAULT_SOR_STD_RATIO: f32 = 2.0;
const MAX_SOR_CELL_SEARCH_RING: i32 = 3;
const MAX_SOR_POINTS_FULL: usize = 120_000;
const MAX_BUCKET_SCAN: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SorStats {
    pub evaluated_points: usize,
    pub outlier_count: usize,
    pub mean_knn_dist: f32,
    pub std_knn_dist: f32,
    pub threshold: f32,
}

impl Default for SorStats {
    fn default() -> Self {
        Self {
            evaluated_points: 0,
            outlier_count: 0,
            mean_knn_dist: 0.0,
            std_knn_dist: 0.0,
            threshold: 0.0,
        }
    }
}

/// Clear the SOR outlier bit on every point in the slice.
pub fn clear_sor_outliers(points: &mut [CloudPointGpu]) {
    for pt in points.iter_mut() {
        pt.set_sor_outlier(false);
    }
}

#[inline]
fn cell_coord(pos: [f32; 3], inv_cell: f32) -> (i32, i32, i32) {
    let clamp_i32 = |v: f32| -> i32 {
        if !v.is_finite() {
            0
        } else {
            v.clamp(-1_000_000_000.0, 1_000_000_000.0) as i32
        }
    };
    (
        clamp_i32((pos[0] * inv_cell).floor()),
        clamp_i32((pos[1] * inv_cell).floor()),
        clamp_i32((pos[2] * inv_cell).floor()),
    )
}

#[inline]
fn is_finite_pos(pos: [f32; 3]) -> bool {
    pos[0].is_finite() && pos[1].is_finite() && pos[2].is_finite()
}

fn robust_span(vals: &mut [f32]) -> f32 {
    if vals.len() < 2 {
        return 0.1;
    }
    let lo_idx = ((vals.len() - 1) * 5) / 100;
    let hi_idx = ((vals.len() - 1) * 95) / 100;
    vals.sort_unstable_by(|a, b| a.total_cmp(b));
    let span = vals[hi_idx] - vals[lo_idx];
    // Never fall back to raw max-min on flat axes (e.g. Z on a planar road) or one far spike blows up the bbox.
    if span.is_finite() && span > 0.1 {
        span
    } else {
        0.1
    }
}

/// Estimate voxel cell size from the robust P5-P95 extent and the actual indexed
/// reference count (`ref_count`), preventing a single far multipath outlier from
/// collapsing dense road points into one O(N^2) hash bucket.
fn estimate_cell_size(points: &[CloudPointGpu], ref_count: usize, k: usize) -> f32 {
    if ref_count < 2 || points.len() < 2 {
        return 1.0;
    }
    let sample_step = (points.len() / 2_048).max(1);
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut zs = Vec::new();
    for pt in points.iter().step_by(sample_step) {
        if is_finite_pos(pt.pos) {
            xs.push(pt.pos[0]);
            ys.push(pt.pos[1]);
            zs.push(pt.pos[2]);
        }
    }
    if xs.len() < 2 {
        return 1.0;
    }
    let dx = robust_span(&mut xs);
    let dy = robust_span(&mut ys);
    let dz = robust_span(&mut zs);
    let area = (dx * dy).max(dx * dz).max(dy * dz);
    let spacing = (area / ref_count as f32).sqrt();
    let target = spacing * (k.max(1) as f32).sqrt() * 0.75;
    target.clamp(0.05, 50.0)
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Golden-ratio-scaled step coprime to `n`, guaranteeing `(s * step) % n`
/// samples strictly without replacement while avoiding row-major column aliasing.
fn coprime_step(n: usize) -> usize {
    if n <= 2 {
        return 1;
    }
    let mut step = (((n as u128) * 0x9E37_79B9) >> 32).max(1) as usize;
    if step >= n {
        step = n - 1;
    }
    while gcd(step, n) != 1 {
        step += 1;
        if step >= n {
            step = 1;
        }
    }
    step
}

fn push_k_smallest(best: &mut Vec<f32>, k: usize, dist_sq: f32) {
    if !dist_sq.is_finite() {
        return;
    }
    if best.len() < k {
        best.push(dist_sq);
        if best.len() == k {
            best.sort_unstable_by(|a, b| a.total_cmp(b));
        }
    } else if let Some(last) = best.last() {
        if dist_sq < *last {
            let pos = best.partition_point(|v| *v <= dist_sq);
            best.insert(pos, dist_sq);
            best.pop();
        }
    }
}

/// Flag statistical outliers in-place using voxel-hashed k-NN mean distance.
pub fn flag_statistical_outliers(
    points: &mut [CloudPointGpu],
    k: usize,
    std_ratio: f32,
) -> SorStats {
    flag_statistical_outliers_with_cap(points, k, std_ratio, MAX_SOR_POINTS_FULL)
}

/// Same as `flag_statistical_outliers` with an explicit reference-grid cap (used for
/// deterministic testing of subsampled reference density).
pub fn flag_statistical_outliers_with_cap(
    points: &mut [CloudPointGpu],
    k: usize,
    std_ratio: f32,
    max_ref_points: usize,
) -> SorStats {
    clear_sor_outliers(points);
    if points.is_empty() || k == 0 || !std_ratio.is_finite() || std_ratio < 0.0 {
        return SorStats::default();
    }

    let cap = max_ref_points.max(k + 1);
    let mut valid_positions = Vec::with_capacity(points.len());
    let mut non_finite_count = 0usize;
    for (i, p) in points.iter_mut().enumerate() {
        if is_finite_pos(p.pos) {
            valid_positions.push((i, p.pos));
        } else {
            p.set_sor_outlier(true);
            non_finite_count += 1;
        }
    }
    if valid_positions.len() <= k {
        return SorStats {
            outlier_count: non_finite_count,
            ..SorStats::default()
        };
    }

    let stride = valid_positions.len().div_ceil(cap).max(1);
    let ref_count = valid_positions.len().div_ceil(stride);
    let cell_size = estimate_cell_size(points, ref_count, k);
    let inv_cell = 1.0 / cell_size;

    let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::with_capacity(ref_count.min(cap));
    let n_valid = valid_positions.len();
    let sample_step = if stride == 1 {
        1
    } else {
        coprime_step(n_valid)
    };
    for s in 0..ref_count {
        let pick = if stride == 1 {
            s
        } else {
            ((s as u128 * sample_step as u128) % n_valid as u128) as usize
        };
        let (orig_idx, pos) = valid_positions[pick];
        grid.entry(cell_coord(pos, inv_cell))
            .or_default()
            .push(orig_idx);
    }

    let snapshot = &*points;
    let eval_results: Vec<(usize, f32)> = valid_positions
        .par_iter()
        .map(|&(idx, pos)| {
            let (cx, cy, cz) = cell_coord(pos, inv_cell);
            let mut best = Vec::with_capacity(k + 1);
            let scan_bucket = |bucket: &[usize], best: &mut Vec<f32>| {
                let b_step = bucket.len().div_ceil(MAX_BUCKET_SCAN).max(1);
                for &other_idx in bucket.iter().step_by(b_step) {
                    if other_idx == idx {
                        continue;
                    }
                    let op = snapshot[other_idx].pos;
                    let dx = op[0] - pos[0];
                    let dy = op[1] - pos[1];
                    let dz = op[2] - pos[2];
                    push_k_smallest(best, k, dx * dx + dy * dy + dz * dz);
                }
            };

            for ring in 0..=MAX_SOR_CELL_SEARCH_RING {
                if ring == 0 {
                    if let Some(bucket) = grid.get(&(cx, cy, cz)) {
                        scan_bucket(bucket, &mut best);
                    }
                } else {
                    for dz_c in -ring..=ring {
                        for dy_c in -ring..=ring {
                            for dx_c in -ring..=ring {
                                if dx_c.abs() != ring && dy_c.abs() != ring && dz_c.abs() != ring {
                                    continue;
                                }
                                if let Some(bucket) = grid.get(&(cx + dx_c, cy + dy_c, cz + dz_c)) {
                                    scan_bucket(bucket, &mut best);
                                }
                            }
                        }
                    }
                }
                if best.len() >= k && ring >= 1 {
                    let bx = (cx as f32) * cell_size;
                    let by = (cy as f32) * cell_size;
                    let bz = (cz as f32) * cell_size;
                    let edge_x = (pos[0] - bx).min(bx + cell_size - pos[0]).max(0.0);
                    let edge_y = (pos[1] - by).min(by + cell_size - pos[1]).max(0.0);
                    let edge_z = (pos[2] - bz).min(bz + cell_size - pos[2]).max(0.0);
                    let min_next_dist = edge_x.min(edge_y).min(edge_z) + (ring as f32) * cell_size;
                    if let Some(&kth_sq) = best.last() {
                        if kth_sq < min_next_dist * min_next_dist {
                            break;
                        }
                    }
                }
            }

            let mean_d = if best.is_empty() {
                (MAX_SOR_CELL_SEARCH_RING as f32 + 2.0) * cell_size
            } else {
                let mut d_sum = 0.0f64;
                for &sq in &best {
                    d_sum += (sq.max(0.0) as f64).sqrt();
                }
                let found_mean = (d_sum / best.len() as f64) as f32;
                if best.len() < k {
                    let miss_frac = (k - best.len()) as f32 / k as f32;
                    found_mean + miss_frac * (MAX_SOR_CELL_SEARCH_RING as f32 + 1.0) * cell_size
                } else {
                    found_mean
                }
            };
            (idx, mean_d)
        })
        .collect();

    let n = eval_results.len();
    let sum: f64 = eval_results.iter().map(|&(_, d)| d as f64).sum();
    let global_mean = (sum / n as f64) as f32;
    let var_sum: f64 = eval_results
        .iter()
        .map(|&(_, d)| {
            let diff = d as f64 - global_mean as f64;
            diff * diff
        })
        .sum();
    let global_std = (var_sum / n as f64).sqrt() as f32;
    let threshold = global_mean + std_ratio * global_std;

    let mut outlier_count = non_finite_count;
    if global_std > 1e-6 {
        for (idx, d) in eval_results {
            if d > threshold {
                points[idx].set_sor_outlier(true);
                outlier_count += 1;
            }
        }
    }

    SorStats {
        evaluated_points: n,
        outlier_count,
        mean_knn_dist: global_mean,
        std_knn_dist: global_std,
        threshold,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sor_outlier_bit_preserves_intensity_and_classification() {
        let mut pt =
            CloudPointGpu::from_raw_intensity([1.0, 2.0, 3.0], 43210, [10, 20, 30, 255], 11);
        assert_eq!(std::mem::size_of::<CloudPointGpu>(), 20);
        assert!(!pt.is_sor_outlier());
        pt.set_sor_outlier(true);
        assert!(pt.is_sor_outlier());
        assert_eq!(pt.raw_intensity(), 43210);
        assert_eq!(pt.classification(), 11);
        pt.set_classification(2);
        assert!(pt.is_sor_outlier());
        assert_eq!(pt.raw_intensity(), 43210);
        assert_eq!(pt.classification(), 2);
        pt.set_intensity(0.5);
        assert!(pt.is_sor_outlier());
        assert_eq!(pt.classification(), 2);
        pt.set_sor_outlier(false);
        assert!(!pt.is_sor_outlier());
        assert_eq!(pt.classification(), 2);
    }

    #[test]
    fn sor_matches_brute_force_knn_exactly_across_cells() {
        let mut pts = Vec::new();
        for ix in -5i32..=5 {
            for iy in -5i32..=5 {
                let x = ix as f32 * 3.0;
                let y = iy as f32 * 3.0;
                let z = ((ix * 3 + iy * 7).rem_euclid(5) as f32 - 2.0) * 0.15;
                pts.push(CloudPointGpu::new([x, y, z], 0.4, [150; 4], 2));
            }
        }
        let s1 = pts.len();
        pts.push(CloudPointGpu::new(
            [1.5, 1.5, 10.0],
            0.9,
            [255, 0, 0, 255],
            0,
        ));
        let s2 = pts.len();
        // Keep s2 inside ring 3 so voxel k-NN matches exact brute-force Euclidean distances.
        pts.push(CloudPointGpu::new(
            [-15.0, 15.0, 10.0],
            0.9,
            [255, 0, 0, 255],
            0,
        ));

        let k = 4usize;
        let std_ratio = 2.0f32;
        let stats = flag_statistical_outliers(&mut pts, k, std_ratio);

        let mut brute_means = Vec::with_capacity(pts.len());
        for i in 0..pts.len() {
            let mut dists: Vec<f32> = (0..pts.len())
                .filter(|&j| j != i)
                .map(|j| {
                    let dx = pts[j].pos[0] - pts[i].pos[0];
                    let dy = pts[j].pos[1] - pts[i].pos[1];
                    let dz = pts[j].pos[2] - pts[i].pos[2];
                    (dx * dx + dy * dy + dz * dz).sqrt()
                })
                .collect();
            dists.sort_unstable_by(|a, b| a.total_cmp(b));
            brute_means.push(dists[..k].iter().sum::<f32>() / k as f32);
        }
        let brute_mean =
            (brute_means.iter().map(|&d| d as f64).sum::<f64>() / brute_means.len() as f64) as f32;
        let brute_std = (brute_means
            .iter()
            .map(|&d| {
                let diff = d as f64 - brute_mean as f64;
                diff * diff
            })
            .sum::<f64>()
            / brute_means.len() as f64)
            .sqrt() as f32;
        let brute_thresh = brute_mean + std_ratio * brute_std;

        assert_eq!(stats.evaluated_points, pts.len());
        assert!(
            (stats.mean_knn_dist - brute_mean).abs() < 1e-3,
            "got {} vs brute {}",
            stats.mean_knn_dist,
            brute_mean
        );
        assert!(
            (stats.std_knn_dist - brute_std).abs() < 1e-3,
            "got {} vs brute {}",
            stats.std_knn_dist,
            brute_std
        );
        assert!((stats.threshold - brute_thresh).abs() < 1e-3);
        let expected_outliers: Vec<bool> = brute_means.iter().map(|&d| d > brute_thresh).collect();
        let actual_outliers: Vec<bool> = pts.iter().map(|p| p.is_sor_outlier()).collect();
        assert_eq!(actual_outliers, expected_outliers);
        assert!(pts[s1].is_sor_outlier() && pts[s2].is_sor_outlier());
        assert_eq!(stats.outlier_count, 2);

        clear_sor_outliers(&mut pts);
        assert!(pts.iter().all(|p| !p.is_sor_outlier()));
    }

    #[test]
    fn sor_strided_reference_and_extreme_outlier_remain_stable() {
        let mut pts = Vec::new();
        for ix in 0..20 {
            for iy in 0..20 {
                pts.push(CloudPointGpu::new(
                    [ix as f32 * 0.5, iy as f32 * 0.5, 0.0],
                    0.5,
                    [150; 4],
                    2,
                ));
            }
        }
        let extreme_idx = pts.len();
        pts.push(CloudPointGpu::new(
            [500.0, 500.0, 50.0],
            0.9,
            [255, 0, 0, 255],
            0,
        ));

        // Force stride > 1 via cap=100 while keeping cell size scaled to actual ref count.
        let stats = flag_statistical_outliers_with_cap(&mut pts, 4, 2.0, 100);
        assert_eq!(stats.evaluated_points, pts.len());
        assert!(pts[extreme_idx].is_sor_outlier());
        assert!(
            stats.outlier_count <= 20,
            "strided cell size must not false-flag dense inliers (got {})",
            stats.outlier_count
        );
        // Robust P5-P95 cell size must ignore the single 500m outlier.
        let cell = estimate_cell_size(&pts, 100, 4);
        assert!(
            cell < 3.0,
            "cell size exploded due to extreme outlier: {}",
            cell
        );

        // Verify coprime_step samples strictly without replacement across sizes.
        for n_valid in [400usize, 401, 1024, 12_345] {
            let step = coprime_step(n_valid);
            assert_eq!(
                gcd(step, n_valid),
                1,
                "step {step} not coprime to {n_valid}"
            );
            let mut seen = std::collections::HashSet::with_capacity(n_valid);
            for s in 0..n_valid {
                let pick = ((s as u128 * step as u128) % n_valid as u128) as usize;
                assert!(seen.insert(pick), "duplicate sample {pick} for n={n_valid}");
            }
            assert_eq!(seen.len(), n_valid);
        }
    }

    #[test]
    fn sor_handles_empty_small_uniform_non_finite_and_invalid_params() {
        let mut empty: Vec<CloudPointGpu> = Vec::new();
        assert_eq!(
            flag_statistical_outliers(&mut empty, 8, 2.0).outlier_count,
            0
        );

        let mut tiny = vec![
            CloudPointGpu::new([0.0, 0.0, 0.0], 0.5, [100; 4], 2),
            CloudPointGpu::new([1.0, 0.0, 0.0], 0.5, [100; 4], 2),
        ];
        assert_eq!(
            flag_statistical_outliers(&mut tiny, 8, 2.0).outlier_count,
            0
        );

        let mut uniform = Vec::new();
        let ring_n = 16;
        for i in 0..ring_n {
            let ang = (i as f32) * std::f32::consts::TAU / (ring_n as f32);
            uniform.push(CloudPointGpu::new(
                [ang.cos() * 2.0, ang.sin() * 2.0, 0.0],
                0.5,
                [100; 4],
                2,
            ));
        }
        assert_eq!(
            flag_statistical_outliers(&mut uniform, 4, 2.0).outlier_count,
            0
        );

        let mut with_nan = uniform;
        let nan_idx = with_nan.len();
        with_nan.push(CloudPointGpu::new([f32::NAN, 0.0, 0.0], 0.5, [100; 4], 2));
        let st = flag_statistical_outliers(&mut with_nan, 4, 2.0);
        assert_eq!(st.evaluated_points, ring_n);
        assert_eq!(st.outlier_count, 1);
        assert!(with_nan[nan_idx].is_sor_outlier());

        let mut one = vec![CloudPointGpu::new([0.0, 0.0, 0.0], 0.5, [100; 4], 2)];
        one[0].set_sor_outlier(true);
        assert_eq!(flag_statistical_outliers(&mut one, 0, 2.0).outlier_count, 0);
        assert!(!one[0].is_sor_outlier());
        one[0].set_sor_outlier(true);
        assert_eq!(
            flag_statistical_outliers(&mut one, 4, f32::NAN).outlier_count,
            0
        );
        assert!(!one[0].is_sor_outlier());
        one[0].set_sor_outlier(true);
        assert_eq!(
            flag_statistical_outliers(&mut one, 4, -1.0).outlier_count,
            0
        );
        assert!(!one[0].is_sor_outlier());
    }

    #[test]
    fn sor_cell_coord_and_push_k_smallest_exact_behavior() {
        assert_eq!(cell_coord([-1.1, 2.9, 0.0], 1.0), (-2, 2, 0));
        assert_eq!(cell_coord([f32::NAN, 0.0, 0.0], 1.0), (0, 0, 0));
        assert_eq!(
            cell_coord([1e30, -1e30, 0.0], 1.0),
            (1_000_000_000, -1_000_000_000, 0)
        );
        let mut best = Vec::new();
        for d in [9.0, 3.0, 7.0, 1.0, 5.0, 2.0, f32::NAN] {
            push_k_smallest(&mut best, 3, d);
        }
        assert_eq!(best, vec![1.0, 2.0, 3.0]);
    }
}
