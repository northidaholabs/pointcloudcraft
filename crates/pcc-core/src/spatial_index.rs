//! Spatial chunk index with deterministic intra-chunk golden-ratio permutation
//! and front-to-back AABB-accelerated ray picking.
//!
//! Preserves `PointCloud::points` ordering strictly intact — all reordering lives
//! inside `SpatialIndex::point_indices` and materialized GPU chunk buffers.

use crate::CloudPointGpu;
use glam::Vec3;
use std::ops::Range;

/// Default maximum points per leaf spatial chunk.
pub const DEFAULT_SPATIAL_CHUNK_PTS: usize = 131_072;
const MAX_SPLIT_DEPTH: usize = 10;

/// Metadata for a single spatially localized, progressively shuffled chunk.
#[derive(Debug, Clone)]
pub struct SpatialChunkMeta {
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub class_bits: u32,
    pub has_non_sor: bool,
    pub point_count: usize,
    /// Estimated mean world-space point spacing inside this chunk's bounding box.
    pub spacing_est: f32,
    /// Slice into `SpatialIndex::point_indices`.
    pub index_range: Range<usize>,
}

/// Non-mutating spatial acceleration structure over a slice of [`CloudPointGpu`].
#[derive(Debug, Clone)]
pub struct SpatialIndex {
    pub chunks: Vec<SpatialChunkMeta>,
    pub point_indices: Vec<u32>,
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Compute a deterministic step coprime to `n` close to `n / phi` so iterating
/// `(i * step) % n` produces a spatially uniform prefix for any `0..k`.
fn golden_coprime_step(n: usize) -> usize {
    if n <= 2 {
        return 1;
    }
    let mut step = ((n as f64) * 0.618_033_988_749_895).round() as usize;
    step = step.clamp(1, n - 1);
    while gcd(step, n) != 1 {
        step += 1;
        if step >= n {
            step = 1;
            break;
        }
    }
    step
}

fn build_leaf(points: &[CloudPointGpu], indices: &mut [u32], offset: usize) -> SpatialChunkMeta {
    let n = indices.len();
    // Deterministic low-discrepancy permutation inside the leaf (never touches `points`).
    if n > 2 {
        let step = golden_coprime_step(n);
        let mut perm = Vec::with_capacity(n);
        let mut cur = 0usize;
        for _ in 0..n {
            perm.push(indices[cur]);
            cur += step;
            if cur >= n {
                cur -= n;
            }
        }
        indices.copy_from_slice(&perm);
    }

    let mut aabb_min = [f32::INFINITY; 3];
    let mut aabb_max = [f32::NEG_INFINITY; 3];
    let mut class_bits = 0u32;
    let mut has_non_sor = false;
    for &idx in indices.iter() {
        let p = points[idx as usize];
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
    let dx = (aabb_max[0] - aabb_min[0]).max(0.0);
    let dy = (aabb_max[1] - aabb_min[1]).max(0.0);
    let dz = (aabb_max[2] - aabb_min[2]).max(0.0);
    let surf = (dx * dy + dy * dz + dz * dx).max(1e-4);
    let spacing_est = (surf / (n.max(1) as f32)).sqrt().clamp(1e-4, 100.0);
    SpatialChunkMeta {
        aabb_min,
        aabb_max,
        class_bits,
        has_non_sor,
        point_count: n,
        spacing_est,
        index_range: offset..(offset + n),
    }
}

fn partition_recursive(
    points: &[CloudPointGpu],
    indices: &mut [u32],
    offset: usize,
    target_chunk_pts: usize,
    depth: usize,
) -> Vec<SpatialChunkMeta> {
    let n = indices.len();
    if n == 0 {
        return Vec::new();
    }
    if n <= target_chunk_pts || depth >= MAX_SPLIT_DEPTH {
        return vec![build_leaf(points, indices, offset)];
    }

    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    // Sample stride keeps internal-node split bounds fast even on 30M+ pts.
    let stride = (n / 8_192).max(1);
    for &idx in indices.iter().step_by(stride) {
        let p = points[idx as usize].pos;
        min_p[0] = min_p[0].min(p[0]);
        min_p[1] = min_p[1].min(p[1]);
        min_p[2] = min_p[2].min(p[2]);
        max_p[0] = max_p[0].max(p[0]);
        max_p[1] = max_p[1].max(p[1]);
        max_p[2] = max_p[2].max(p[2]);
    }
    let sx = max_p[0] - min_p[0];
    let sy = max_p[1] - min_p[1];
    let sz = max_p[2] - min_p[2];
    let axis = if sx >= sy && sx >= sz {
        0
    } else if sy >= sz {
        1
    } else {
        2
    };
    let mid_val = (min_p[axis] + max_p[axis]) * 0.5;
    if !mid_val.is_finite() || (max_p[axis] - min_p[axis]) < 1e-4 {
        return vec![build_leaf(points, indices, offset)];
    }

    // In-place Hoare-style partition along `axis` around `mid_val`.
    let mut lo = 0usize;
    let mut hi = n;
    while lo < hi {
        if points[indices[lo] as usize].pos[axis] <= mid_val {
            lo += 1;
        } else {
            hi -= 1;
            indices.swap(lo, hi);
        }
    }
    let split = lo;
    // If midpoint split is heavily degenerate (all on one side), fall back to median-count split.
    let split = if split == 0 || split == n {
        let mid_idx = n / 2;
        indices.select_nth_unstable_by(mid_idx, |&a, &b| {
            points[a as usize].pos[axis]
                .partial_cmp(&points[b as usize].pos[axis])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        mid_idx
    } else {
        split
    };

    let (left, right) = indices.split_at_mut(split);
    let (mut left_chunks, mut right_chunks) = if depth < 4 && n >= target_chunk_pts * 2 {
        rayon::join(
            || partition_recursive(points, left, offset, target_chunk_pts, depth + 1),
            || partition_recursive(points, right, offset + split, target_chunk_pts, depth + 1),
        )
    } else {
        (
            partition_recursive(points, left, offset, target_chunk_pts, depth + 1),
            partition_recursive(points, right, offset + split, target_chunk_pts, depth + 1),
        )
    };
    left_chunks.append(&mut right_chunks);
    left_chunks
}

/// Build a parallel spatial chunk index over `points` without reordering `points`.
/// Returns an empty index for 0 points or if `points.len() > u32::MAX`.
pub fn build_spatial_index(points: &[CloudPointGpu], target_chunk_pts: usize) -> SpatialIndex {
    if points.is_empty() || points.len() > u32::MAX as usize {
        return SpatialIndex {
            chunks: Vec::new(),
            point_indices: Vec::new(),
        };
    }
    let mut point_indices: Vec<u32> = (0..points.len() as u32).collect();
    let cap = target_chunk_pts.max(64);
    let chunks = partition_recursive(points, &mut point_indices, 0, cap, 0);
    SpatialIndex {
        chunks,
        point_indices,
    }
}

/// Materialize one spatial chunk's points in progressively shuffled order for GPU upload.
pub fn materialize_chunk_points(
    points: &[CloudPointGpu],
    index: &SpatialIndex,
    chunk_idx: usize,
) -> Vec<CloudPointGpu> {
    let Some(meta) = index.chunks.get(chunk_idx) else {
        return Vec::new();
    };
    let slice = &index.point_indices[meta.index_range.clone()];
    let mut out = Vec::with_capacity(slice.len());
    for &idx in slice {
        out.push(points[idx as usize]);
    }
    out
}

/// Slab test returning minimum valid ray `t >= 0` hitting `[aabb_min, aabb_max]`, or `None`.
#[inline]
fn ray_aabb_t_min(
    origin: Vec3,
    inv_dir: Vec3,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
) -> Option<f32> {
    let t1 = (aabb_min[0] - origin.x) * inv_dir.x;
    let t2 = (aabb_max[0] - origin.x) * inv_dir.x;
    let t3 = (aabb_min[1] - origin.y) * inv_dir.y;
    let t4 = (aabb_max[1] - origin.y) * inv_dir.y;
    let t5 = (aabb_min[2] - origin.z) * inv_dir.z;
    let t6 = (aabb_max[2] - origin.z) * inv_dir.z;
    let tmin = t1.min(t2).max(t3.min(t4)).max(t5.min(t6));
    let tmax = t1.max(t2).min(t3.max(t4)).min(t5.max(t6));
    if tmax >= 0.0 && tmax >= tmin {
        Some(tmin.max(0.0))
    } else {
        None
    }
}

#[inline]
fn aabb_overlaps(a_min: [f32; 3], a_max: [f32; 3], b_min: [f32; 3], b_max: [f32; 3]) -> bool {
    a_min[0] <= b_max[0]
        && a_max[0] >= b_min[0]
        && a_min[1] <= b_max[1]
        && a_max[1] >= b_min[1]
        && a_min[2] <= b_max[2]
        && a_max[2] >= b_min[2]
}

/// Chunk-accelerated ray picker matching `pick_nearest_point_to_ray_ex` semantics exactly
/// (perspective cone or orthographic cylinder + class/slice/SOR filters).
#[allow(clippy::too_many_arguments)]
pub fn pick_nearest_point_indexed(
    points: &[CloudPointGpu],
    index: &SpatialIndex,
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
    if d.length_squared() < 0.5 || points.is_empty() || index.chunks.is_empty() {
        return None;
    }
    let tan_lim = max_tan_angle.max(1e-4);
    let max_tan2 = tan_lim * tan_lim;
    let max_ortho_r = ortho_radius.map(|r| r.max(1e-4));
    let max_ortho_r2 = max_ortho_r.map(|r| r * r);
    let inv_dir = Vec3::new(
        if d.x.abs() > 1e-8 { 1.0 / d.x } else { 1e30 },
        if d.y.abs() > 1e-8 { 1.0 / d.y } else { 1e30 },
        if d.z.abs() > 1e-8 { 1.0 / d.z } else { 1e30 },
    );

    // Filter and sort candidate chunks front-to-back by inflated AABB hit distance.
    let mut candidates: Vec<(f32, usize)> = Vec::new();
    for (ci, chunk) in index.chunks.iter().enumerate() {
        if (chunk.class_bits & class_mask) == 0 {
            continue;
        }
        if hide_sor_outliers && !chunk.has_non_sor {
            continue;
        }
        if let Some((smin, smax)) = slice_bounds {
            if !aabb_overlaps(chunk.aabb_min, chunk.aabb_max, smin, smax) {
                continue;
            }
        }
        // Inflate AABB by max pick radius across its depth extent so cone/cylinder edges never miss.
        let pad = if let Some(r) = max_ortho_r {
            r + 0.01
        } else {
            let center = Vec3::new(
                (chunk.aabb_min[0] + chunk.aabb_max[0]) * 0.5,
                (chunk.aabb_min[1] + chunk.aabb_max[1]) * 0.5,
                (chunk.aabb_min[2] + chunk.aabb_max[2]) * 0.5,
            );
            let ext = Vec3::new(
                chunk.aabb_max[0] - chunk.aabb_min[0],
                chunk.aabb_max[1] - chunk.aabb_min[1],
                chunk.aabb_max[2] - chunk.aabb_min[2],
            );
            let max_dist = ((center - o).dot(d) + ext.length() * 0.5).max(0.5);
            max_dist * tan_lim + 0.01
        };
        let pmin = [
            chunk.aabb_min[0] - pad,
            chunk.aabb_min[1] - pad,
            chunk.aabb_min[2] - pad,
        ];
        let pmax = [
            chunk.aabb_max[0] + pad,
            chunk.aabb_max[1] + pad,
            chunk.aabb_max[2] + pad,
        ];
        if let Some(t_min) = ray_aabb_t_min(o, inv_dir, pmin, pmax) {
            candidates.push((t_min, ci));
        }
    }

    candidates.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut best: Option<(f32, f32, usize, CloudPointGpu)> = None;
    for (chunk_t_min, ci) in candidates {
        // Early-exit once remaining chunks start strictly behind our best point's `t`.
        if let Some((best_t, _, _, _)) = best {
            if chunk_t_min > best_t {
                break;
            }
        }
        let chunk = &index.chunks[ci];
        for &pidx in &index.point_indices[chunk.index_range.clone()] {
            let pt = points[pidx as usize];
            let cls = pt.classification().min(31);
            if (class_mask & (1u32 << (cls as u32))) == 0 {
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
            let perp2 = (v - d * t).length_squared();
            let metric2 = if let Some(r2_lim) = max_ortho_r2 {
                if perp2 > r2_lim {
                    continue;
                }
                perp2
            } else {
                let tan2 = perp2 / (t * t);
                if tan2 > max_tan2 {
                    continue;
                }
                tan2
            };
            let better = match best {
                None => true,
                Some((best_t, best_m, best_idx, _)) => {
                    (t, metric2, pidx as usize) < (best_t, best_m, best_idx)
                }
            };
            if better {
                best = Some((t, metric2, pidx as usize, pt));
            }
        }
    }

    best.map(|(_, _, idx, pt)| (idx, pt))
}

/// Optional 16-byte quantized vertex representation (used in Tier C for <= 64 m chunks).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CloudPointGpu16 {
    pub pos_q: [u16; 3],
    pub pad: u16,
    pub rgba: [u8; 4],
    pub packed_ic: u32,
}

const _: () = assert!(std::mem::size_of::<CloudPointGpu16>() == 16);

/// Maximum axis extent (in meters / survey units) allowed for 16-bit chunk quantization.
/// At 64.0 m span, worst-case error is `64.0 / 65535 / 2 = 0.000488 m (< 0.5 mm)`.
pub const MAX_QUANTIZED_CHUNK_SPAN: f32 = 64.0;

/// Quantize a spatial chunk's positions into 16-byte [`CloudPointGpu16`] vertices relative to
/// `[aabb_min, aabb_max]`. Returns `Some((verts, origin, scale))` when every axis span is
/// `<= MAX_QUANTIZED_CHUNK_SPAN` (guaranteeing `< 1 mm` worst-case error), or `None` for wider chunks.
pub fn quantize_chunk_points(
    points: &[CloudPointGpu],
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
) -> Option<(Vec<CloudPointGpu16>, [f32; 3], [f32; 3])> {
    let span = [
        (aabb_max[0] - aabb_min[0]).max(0.0),
        (aabb_max[1] - aabb_min[1]).max(0.0),
        (aabb_max[2] - aabb_min[2]).max(0.0),
    ];
    if span
        .iter()
        .any(|&s| !s.is_finite() || s > MAX_QUANTIZED_CHUNK_SPAN)
    {
        return None;
    }
    let scale = [span[0] / 65535.0, span[1] / 65535.0, span[2] / 65535.0];
    let inv = [
        if span[0] > 1e-6 {
            65535.0 / span[0]
        } else {
            0.0
        },
        if span[1] > 1e-6 {
            65535.0 / span[1]
        } else {
            0.0
        },
        if span[2] > 1e-6 {
            65535.0 / span[2]
        } else {
            0.0
        },
    ];
    let mut out = Vec::with_capacity(points.len());
    for p in points {
        let qx = ((p.pos[0] - aabb_min[0]) * inv[0])
            .round()
            .clamp(0.0, 65535.0) as u16;
        let qy = ((p.pos[1] - aabb_min[1]) * inv[1])
            .round()
            .clamp(0.0, 65535.0) as u16;
        let qz = ((p.pos[2] - aabb_min[2]) * inv[2])
            .round()
            .clamp(0.0, 65535.0) as u16;
        out.push(CloudPointGpu16 {
            pos_q: [qx, qy, qz],
            pad: 0,
            rgba: p.rgba,
            packed_ic: p.packed_ic,
        });
    }
    Some((out, aabb_min, scale))
}

/// Compact 12-byte quantized vertex representation (`3 x u32`) for spatial chunks with
/// span `<= MAX_QUANTIZED_CHUNK_SPAN` (`64.0 m`, `< 0.5 mm` position error).
///
/// Layout:
/// - `words[0]`: `(qx as u32) | ((qy as u32) << 16)`
/// - `words[1]`: `(qz as u32) | ((raw_intensity_u16 as u32) << 16)`
/// - `words[2]`: `r | (g << 8) | (b << 16) | (((cls.min(127)) | (sor << 7)) << 24)`
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CloudPointGpu12 {
    pub words: [u32; 3],
}

const _: () = assert!(std::mem::size_of::<CloudPointGpu12>() == 12);

/// Quantize a spatial chunk's positions into 12-byte [`CloudPointGpu12`] vertices relative to
/// `[aabb_min, aabb_max]`, preserving full 24-bit RGB, 16-bit intensity, ASPRS classes `0..127`,
/// and the SOR outlier flag. Returns `None` if any axis span exceeds `MAX_QUANTIZED_CHUNK_SPAN`.
pub fn quantize_chunk_points_12(
    points: &[CloudPointGpu],
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
) -> Option<(Vec<CloudPointGpu12>, [f32; 3], [f32; 3])> {
    let span = [
        (aabb_max[0] - aabb_min[0]).max(0.0),
        (aabb_max[1] - aabb_min[1]).max(0.0),
        (aabb_max[2] - aabb_min[2]).max(0.0),
    ];
    if span
        .iter()
        .any(|&s| !s.is_finite() || s > MAX_QUANTIZED_CHUNK_SPAN)
    {
        return None;
    }
    let scale = [span[0] / 65535.0, span[1] / 65535.0, span[2] / 65535.0];
    let inv = [
        if span[0] > 1e-6 {
            65535.0 / span[0]
        } else {
            0.0
        },
        if span[1] > 1e-6 {
            65535.0 / span[1]
        } else {
            0.0
        },
        if span[2] > 1e-6 {
            65535.0 / span[2]
        } else {
            0.0
        },
    ];
    let mut out = Vec::with_capacity(points.len());
    for p in points {
        let qx = ((p.pos[0] - aabb_min[0]) * inv[0])
            .round()
            .clamp(0.0, 65535.0) as u32;
        let qy = ((p.pos[1] - aabb_min[1]) * inv[1])
            .round()
            .clamp(0.0, 65535.0) as u32;
        let qz = ((p.pos[2] - aabb_min[2]) * inv[2])
            .round()
            .clamp(0.0, 65535.0) as u32;
        let intensity = (p.raw_intensity() as u32) << 16;
        let cls = (p.classification().min(127)) as u32;
        let sor_bit = if p.is_sor_outlier() { 0x80u32 } else { 0u32 };
        let w2 = (p.rgba[0] as u32)
            | ((p.rgba[1] as u32) << 8)
            | ((p.rgba[2] as u32) << 16)
            | ((cls | sor_bit) << 24);
        out.push(CloudPointGpu12 {
            words: [qx | (qy << 16), qz | intensity, w2],
        });
    }
    Some((out, aabb_min, scale))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pick_nearest_point_to_ray_ex;

    #[test]
    fn spatial_index_preserves_all_indices_and_matches_brute_force_picker() {
        let mut pts = Vec::with_capacity(4000);
        for i in 0..4000usize {
            let x = (i % 40) as f32 * 1.2 - 24.0;
            let y = ((i / 40) % 25) as f32 * 1.2 - 15.0;
            let z = (i / 1000) as f32 * 2.5 + (x * 0.2).sin();
            let cls = if i % 3 == 0 { 2 } else { 6 };
            let mut p = CloudPointGpu::new([x, y, z], 0.5, [180, 180, 180, 255], cls);
            if i % 11 == 0 {
                p.set_sor_outlier(true);
            }
            pts.push(p);
        }

        let index = build_spatial_index(&pts, 256);
        assert!(index.chunks.len() >= 8);
        let mut seen: Vec<u32> = index.point_indices.clone();
        seen.sort_unstable();
        assert_eq!(seen, (0..4000u32).collect::<Vec<_>>());

        // Materialize chunk 0 matches expected length and finite bounds.
        let mat0 = materialize_chunk_points(&pts, &index, 0);
        assert_eq!(mat0.len(), index.chunks[0].point_count);

        // Compare indexed picker vs brute-force across perspective & ortho + filters.
        let rays = [
            ([0.0, -40.0, 20.0], [0.0, 0.8944, -0.4472], None),
            ([-10.0, -30.0, 15.0], [0.3, 0.8, -0.5], None),
            ([2.4, 3.6, 40.0], [0.0, 0.0, -1.0], Some(1.5)),
        ];
        for (orig, dir, ortho_r) in rays {
            for class_mask in [u32::MAX, 1u32 << 2, 1u32 << 6] {
                for hide_sor in [false, true] {
                    let slice = Some(([-20.0, -10.0, -1.0], [20.0, 10.0, 8.0]));
                    let brute = pick_nearest_point_to_ray_ex(
                        &pts, orig, dir, 0.05, class_mask, slice, ortho_r, hide_sor,
                    );
                    let fast = pick_nearest_point_indexed(
                        &pts, &index, orig, dir, 0.05, class_mask, slice, ortho_r, hide_sor,
                    );
                    assert_eq!(
                        brute.map(|(i, _)| i),
                        fast.map(|(i, _)| i),
                        "mismatch ray={orig:?} ortho={ortho_r:?} mask={class_mask:#x} sor={hide_sor}"
                    );
                }
            }
        }
    }

    #[test]
    fn quantize_chunk_points_achieves_sub_millimeter_error_and_rejects_wide_chunks() {
        let aabb_min = [100.0, -32.0, 5.0];
        let aabb_max = [164.0, 32.0, 69.0]; // Exact 64 m cube
        let mut pts = Vec::new();
        for i in 0..500usize {
            let t = i as f32 / 499.0;
            pts.push(CloudPointGpu::new(
                [
                    aabb_min[0] + t * 64.0,
                    aabb_min[1] + ((t * 17.0).sin() * 0.5 + 0.5) * 64.0,
                    aabb_min[2] + ((t * 9.0).cos() * 0.5 + 0.5) * 64.0,
                ],
                t,
                [120, 200, 255, 255],
                2,
            ));
        }
        let (q, origin, scale) = quantize_chunk_points(&pts, aabb_min, aabb_max).unwrap();
        assert_eq!(q.len(), pts.len());
        let mut max_err = 0.0f32;
        for (orig, qp) in pts.iter().zip(&q) {
            for k in 0..3 {
                let rec = origin[k] + (qp.pos_q[k] as f32) * scale[k];
                max_err = max_err.max((rec - orig.pos[k]).abs());
            }
            assert_eq!(qp.rgba, orig.rgba);
            assert_eq!(qp.packed_ic, orig.packed_ic);
        }
        assert!(
            max_err < 0.001,
            "64 m quantized chunk max error must be < 1 mm, got {max_err} m"
        );
        // Wider than 64 m must return None for seamless 20-byte fallback.
        assert!(quantize_chunk_points(&pts, [0.0, 0.0, 0.0], [64.1, 10.0, 10.0]).is_none());
    }

    #[test]
    fn quantize_chunk_points_12_preserves_attributes_and_sub_mm_accuracy() {
        assert_eq!(std::mem::size_of::<CloudPointGpu12>(), 12);
        let aabb_min = [100.0, -32.0, 5.0];
        let aabb_max = [164.0, 32.0, 69.0];
        let mut pts = Vec::new();
        for i in 0..500usize {
            let t = i as f32 / 499.0;
            let raw_i = ((i * 131) % 65536) as u16;
            let cls = (i % 128) as u8;
            let mut p = CloudPointGpu::from_raw_intensity(
                [
                    aabb_min[0] + t * 64.0,
                    aabb_min[1] + ((t * 17.0).sin() * 0.5 + 0.5) * 64.0,
                    aabb_min[2] + ((t * 9.0).cos() * 0.5 + 0.5) * 64.0,
                ],
                raw_i,
                [
                    (i % 256) as u8,
                    ((i * 3) % 256) as u8,
                    ((i * 7) % 256) as u8,
                    255,
                ],
                cls,
            );
            if i % 5 == 0 {
                p.set_sor_outlier(true);
            }
            pts.push(p);
        }
        let (q, origin, scale) = quantize_chunk_points_12(&pts, aabb_min, aabb_max).unwrap();
        assert_eq!(q.len(), pts.len());
        let mut max_err = 0.0f32;
        for (orig, qp) in pts.iter().zip(&q) {
            let [w0, w1, w2] = qp.words;
            let qx = (w0 & 0xFFFF) as f32;
            let qy = (w0 >> 16) as f32;
            let qz = (w1 & 0xFFFF) as f32;
            max_err = max_err
                .max((origin[0] + qx * scale[0] - orig.pos[0]).abs())
                .max((origin[1] + qy * scale[1] - orig.pos[1]).abs())
                .max((origin[2] + qz * scale[2] - orig.pos[2]).abs());
            assert_eq!((w1 >> 16) as u16, orig.raw_intensity());
            assert_eq!((w2 & 0xFF) as u8, orig.rgba[0]);
            assert_eq!(((w2 >> 8) & 0xFF) as u8, orig.rgba[1]);
            assert_eq!(((w2 >> 16) & 0xFF) as u8, orig.rgba[2]);
            assert_eq!(((w2 >> 24) & 0x7F) as u8, orig.classification());
            assert_eq!((w2 & 0x8000_0000) != 0, orig.is_sor_outlier());
        }
        assert!(
            max_err < 0.001,
            "64 m 12B quantized chunk max error must be < 1 mm, got {max_err} m"
        );
        assert!(quantize_chunk_points_12(&pts, [0.0, 0.0, 0.0], [64.1, 10.0, 10.0]).is_none());
    }
}
