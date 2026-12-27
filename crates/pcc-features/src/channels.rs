//! BEV feature channel builder (15 base + 4 RGB + 4 phys + optional 1 intensity_mask = 23/24 ch)
//! matching `corridor/bev.py`.

use crate::scene::{detect_continuous_intensity_scene, BevScene};
use crate::spec::{
    ABOVE_INTENSITY_FALLBACK, ABOVE_INTENSITY_PCT, ABOVE_ZMIN_DIV, BANDS, BASE_CHANNELS, CELL,
    CURB_OCC_MAX, CURB_Z_MAX, CURB_Z_MIN, DZ_LEVEL_MAX, DZ_LEVEL_MIN, GROUND_INTENSITY_FALLBACK,
    GROUND_INTENSITY_MAX, GROUND_INTENSITY_MULT, GROUND_INTENSITY_PCT, INTENSITY_MASK_CHANNELS,
    INTENSITY_SCALE_MIN_SAMPLE, LOG_COUNT_DIV, MAX_ABOVE_CLAMP, PHYS_CHANNELS, RGB_CHANNELS,
    ROUGHNESS_MAX, ROUGHNESS_MULT, SIGN_Z_MAX, SIGN_Z_MIN,
};

/// Robust per-cloud intensity scale (percentile of positive masked returns), matching `corridor/bev.py`.
pub fn scale_intensity(values: &[f64], mask: &[bool], pct: f64, fallback: f64) -> f64 {
    let mut sample: Vec<f64> = values
        .iter()
        .zip(mask.iter())
        .filter_map(|(&v, &m)| (m && v > 0.0 && v.is_finite()).then_some(v))
        .collect();
    if sample.len() < INTENSITY_SCALE_MIN_SAMPLE {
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

    let g_scale = scale_intensity(
        &cols.intensity,
        &cols.ground,
        GROUND_INTENSITY_PCT,
        GROUND_INTENSITY_FALLBACK,
    ) * GROUND_INTENSITY_MULT;
    let above_mask: Vec<bool> = scene.above.iter().map(|&a| a >= BANDS[0].0).collect();
    let s_scale = scale_intensity(
        &scene.voxel_top,
        &above_mask,
        ABOVE_INTENSITY_PCT,
        ABOVE_INTENSITY_FALLBACK,
    );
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
            (cols.intensity[c] / g_scale).clamp(0.0, GROUND_INTENSITY_MAX) as f32
        } else {
            0.0
        };
        out[base + 2] = (cols.xyz[c][2] - cols.level[c]).clamp(DZ_LEVEL_MIN, DZ_LEVEL_MAX) as f32;
        out[base + 3] = (cols.rough[c] * ROUGHNESS_MULT).clamp(0.0, ROUGHNESS_MAX) as f32;
        out[base + 4] = ((cols.n[c] + 1.0).ln() / LOG_COUNT_DIV) as f32;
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
                if (CURB_Z_MIN..CURB_Z_MAX).contains(&a) {
                    curb_cnt += 1;
                }
                if a < CURB_Z_MAX {
                    curb_max_z = curb_max_z.max(a.max(0.0));
                }
                if a >= CURB_Z_MAX && a < above_zmin {
                    above_zmin = a;
                }
                if (SIGN_Z_MIN..SIGN_Z_MAX).contains(&a) {
                    sign_cnt += 1;
                    sign_sum += top;
                }
            }
        }

        for (bi, &(lo, hi)) in BANDS.iter().enumerate() {
            out[base + 6 + 2 * bi] = (band_cnt[bi] as f64 / ((hi - lo) / CELL)) as f32;
            out[base + 6 + 2 * bi + 1] = (band_max_top[bi] / s_scale).clamp(0.0, 1.0) as f32;
        }
        out[base + BASE_CHANNELS - 1] =
            (max_above.clamp(0.0, MAX_ABOVE_CLAMP) / MAX_ABOVE_CLAMP) as f32;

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
            out[base + offset] = (curb_cnt as f64 / ((CURB_Z_MAX - CURB_Z_MIN) / CELL))
                .clamp(0.0, CURB_OCC_MAX) as f32;
            out[base + offset + 1] = (curb_max_z / CURB_Z_MAX).clamp(0.0, 1.0) as f32;
            out[base + offset + 2] = if above_zmin.is_finite() {
                (above_zmin / ABOVE_ZMIN_DIV).clamp(0.0, 1.0) as f32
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
