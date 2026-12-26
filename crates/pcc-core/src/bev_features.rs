//! BEV feature channel builder (15 base + 4 RGB + 4 phys + optional 1 intensity_mask = 23/24 ch)
//! and overlapping 256x256 tile partitioner matching `corridor/bev.py`.

use crate::bev::{
    BevScene, BevTile, TileEntry, BANDS, BASE_CHANNELS, CELL, INTENSITY_MASK_CHANNELS, MARGIN,
    PHYS_CHANNELS, RGB_CHANNELS, STRIDE, TILE,
};
use crate::sensor_profile::detect_continuous_intensity_scene;
use std::collections::HashMap;

/// Robust per-cloud intensity scale (percentile of positive masked returns), matching `corridor/bev.py`.
pub fn scale_intensity(values: &[f64], mask: &[bool], pct: f64, fallback: f64) -> f64 {
    let mut sample: Vec<f64> = values
        .iter()
        .zip(mask.iter())
        .filter_map(|(&v, &m)| (m && v > 0.0 && v.is_finite()).then_some(v))
        .collect();
    if sample.len() < 32 {
        return fallback;
    }
    sample.sort_unstable_by(|a, b| a.total_cmp(b));
    let pos = (pct / 100.0) * (sample.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    let scale = sample[lo] * (1.0 - frac) + sample[hi] * frac;
    if scale > 0.0 {
        scale
    } else {
        fallback
    }
}

/// Build the per-column BEV feature matrix (`n_cols x n_ch`, row-major `f32`), matching `corridor/bev.py`.
///
/// Layout: 15 base channels + optional 4 RGB channels + optional 4 physical channels (23 ch for v6.2).
pub fn build_channels(
    scene: &BevScene,
    include_rgb: bool,
    include_phys: bool,
) -> (Vec<f32>, usize) {
    build_channels_with_intensity_mask(scene, include_rgb, include_phys, false)
}

/// Build the per-column BEV feature matrix (`n_cols x n_ch`, row-major `f32`), matching `corridor/bev.py`.
///
/// Layout: 15 base + optional 4 RGB + optional 4 phys + optional 1 `has_continuous_intensity` mask
/// (23 ch for v6.2 MLS; 24 ch for v7-any-sensor Airborne).
/// When `include_intensity_mask` is true and the scene lacks continuous multi-level intensity,
/// all intensity-derived channels (ch 1, band top intensities 7/9/11/13, and phys sign intensity)
/// are zeroed and the trailing mask channel is set to `0.0` (matching `corridor/bev.py`).
pub fn build_channels_with_intensity_mask(
    scene: &BevScene,
    include_rgb: bool,
    include_phys: bool,
    include_intensity_mask: bool,
) -> (Vec<f32>, usize) {
    let cols = &scene.columns;
    let count = cols.ix.len();
    let n_ch = BASE_CHANNELS
        + if include_rgb { RGB_CHANNELS } else { 0 }
        + if include_phys { PHYS_CHANNELS } else { 0 }
        + if include_intensity_mask {
            INTENSITY_MASK_CHANNELS
        } else {
            0
        };
    let mut out = vec![0.0f32; count * n_ch];
    if count == 0 {
        return (out, n_ch);
    }

    let g_scale = scale_intensity(&cols.intensity, &cols.ground, 50.0, 15.0) * 3.3;
    let above_mask: Vec<bool> = scene.above.iter().map(|&a| a >= BANDS[0].0).collect();
    let s_scale = scale_intensity(&scene.voxel_top, &above_mask, 99.5, 255.0);
    let has_continuous_intensity = if include_intensity_mask {
        detect_continuous_intensity_scene(scene)
    } else {
        true
    };

    for c in 0..count {
        let base = c * n_ch;
        let is_g = cols.ground[c];
        out[base] = if is_g { 1.0 } else { 0.0 };
        out[base + 1] = if is_g {
            (cols.intensity[c] / g_scale).clamp(0.0, 2.0) as f32
        } else {
            0.0
        };
        out[base + 2] = (cols.xyz[c][2] - cols.level[c]).clamp(-0.5, 1.5) as f32;
        out[base + 3] = (cols.rough[c] * 20.0).clamp(0.0, 2.0) as f32;
        out[base + 4] = ((cols.n[c] + 1.0).ln() / 4.0) as f32;
        out[base + 5] = if is_g { 0.0 } else { 1.0 };

        let mut band_cnt = [0u32; 4];
        let mut band_max_top = [0.0f64; 4];
        let mut max_above = f64::NEG_INFINITY;

        let mut curb_cnt = 0u32;
        let mut curb_max_z = 0.0f64;
        let mut above_zmin = f64::INFINITY;
        let mut sign_cnt = 0u32;
        let mut sign_sum = 0.0f64;

        for v in cols.first[c]..cols.last[c] {
            let a = scene.above[v];
            let top = scene.voxel_top[v];
            if a > max_above {
                max_above = a;
            }
            for (bi, &(lo, hi)) in BANDS.iter().enumerate() {
                if a >= lo && a < hi {
                    band_cnt[bi] += 1;
                    if top > band_max_top[bi] {
                        band_max_top[bi] = top;
                    }
                }
            }
            if include_phys {
                if (0.05..0.50).contains(&a) {
                    curb_cnt += 1;
                }
                if a < 0.50 {
                    curb_max_z = curb_max_z.max(a.max(0.0));
                }
                if a >= 0.50 && a < above_zmin {
                    above_zmin = a;
                }
                if (1.5..4.5).contains(&a) {
                    sign_cnt += 1;
                    sign_sum += top;
                }
            }
        }

        for (bi, &(lo, hi)) in BANDS.iter().enumerate() {
            out[base + 6 + 2 * bi] = (band_cnt[bi] as f64 / ((hi - lo) / CELL)) as f32;
            out[base + 6 + 2 * bi + 1] = (band_max_top[bi] / s_scale).clamp(0.0, 1.0) as f32;
        }
        out[base + BASE_CHANNELS - 1] = (max_above.clamp(0.0, 10.0) / 10.0) as f32;

        let mut offset = BASE_CHANNELS;
        if include_rgb {
            if let Some(rgb_vec) = &cols.rgb {
                let valid = cols.rgb_valid.as_ref().map(|v| v[c]).unwrap_or_else(|| {
                    rgb_vec[c][0] > 0.0 || rgb_vec[c][1] > 0.0 || rgb_vec[c][2] > 0.0
                });
                if valid {
                    out[base + offset] = rgb_vec[c][0].clamp(0.0, 1.0);
                    out[base + offset + 1] = rgb_vec[c][1].clamp(0.0, 1.0);
                    out[base + offset + 2] = rgb_vec[c][2].clamp(0.0, 1.0);
                    out[base + offset + 3] = 1.0;
                }
            }
            offset += RGB_CHANNELS;
        }
        let phys_offset = offset;
        if include_phys {
            out[base + offset] = (curb_cnt as f64 / ((0.50 - 0.05) / CELL)).clamp(0.0, 2.0) as f32;
            out[base + offset + 1] = (curb_max_z / 0.50).clamp(0.0, 1.0) as f32;
            out[base + offset + 2] = if above_zmin.is_finite() {
                (above_zmin / 5.0).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };
            out[base + offset + 3] = if sign_cnt > 0 {
                ((sign_sum / sign_cnt as f64) / s_scale).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };
            offset += PHYS_CHANNELS;
        }
        if include_intensity_mask {
            if has_continuous_intensity {
                out[base + offset] = 1.0;
            } else {
                out[base + 1] = 0.0;
                for bi in 0..BANDS.len() {
                    out[base + 6 + 2 * bi + 1] = 0.0;
                }
                if include_phys {
                    out[base + phys_offset + 3] = 0.0;
                }
                out[base + offset] = 0.0;
            }
        }
    }

    (out, n_ch)
}

/// Partition columns into overlapping 256x256 BEV tiles (stride 192, margin 32) matching `corridor/bev.py`.
pub fn build_tiles(scene: &BevScene) -> Vec<BevTile> {
    let cols = &scene.columns;
    let nc = cols.ix.len();
    if nc == 0 {
        return Vec::new();
    }

    let ox = scene.origin[0];
    let oy = scene.origin[1];
    let stride = STRIDE as i64;
    let margin = MARGIN as i64;
    let tile_i = TILE as i64;

    let mut home_xy: Vec<(i64, i64)> = Vec::with_capacity(nc);
    let mut unique_tiles: Vec<(i64, i64)> = Vec::new();
    for c in 0..nc {
        let ax = cols.ix[c] + ox;
        let ay = cols.iy[c] + oy;
        let hx = (ax - margin).div_euclid(stride);
        let hy = (ay - margin).div_euclid(stride);
        home_xy.push((hx, hy));
        unique_tiles.push((hx, hy));
    }
    unique_tiles.sort_unstable();
    unique_tiles.dedup();

    let mut tile_map: HashMap<(i64, i64), usize> = HashMap::with_capacity(unique_tiles.len());
    let mut tiles: Vec<BevTile> = Vec::with_capacity(unique_tiles.len());
    for (idx, &(tx, ty)) in unique_tiles.iter().enumerate() {
        tile_map.insert((tx, ty), idx);
        tiles.push(BevTile {
            tx,
            ty,
            entries: Vec::new(),
        });
    }

    for (c, &(hx, hy)) in home_xy.iter().enumerate() {
        let ax = cols.ix[c] + ox;
        let ay = cols.iy[c] + oy;
        for sx in -1..=1 {
            for sy in -1..=1 {
                let tx = hx + sx;
                let ty = hy + sy;
                let lx = ax - tx * stride;
                let ly = ay - ty * stride;
                if (0..tile_i).contains(&lx) && (0..tile_i).contains(&ly) {
                    if let Some(&tid) = tile_map.get(&(tx, ty)) {
                        tiles[tid].entries.push(TileEntry {
                            lx: lx as u16,
                            ly: ly as u16,
                            col_idx: c as u32,
                            is_home: sx == 0 && sy == 0,
                        });
                    }
                }
            }
        }
    }

    tiles
}
