//! Pure-Rust Stage-2 Urban Topo Asset Classifier (`TopoPatchNet` 1.28 MB ONNX).
//!
//! Extracts 8-channel 32x32 @ 0.15 m (4.8 m x 4.8 m) local BEV patches around curb /
//! pavement-edge candidates, runs batched ONNX Runtime inference (`ort`), applies
//! per-class 2D greedy NMS, and emits `ADA_CURB_RAMP` and `STORM_INLET` CAD detections
//! matching `corridor/topo_head.py`.

use crate::bev::{BevScene, CELL};
use crate::sensor_profile::platform_models_root_dir;
use crate::{PccError, Result};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

pub const TOPO_PATCH_SIZE: usize = 32;
pub const TOPO_PATCH_CHANNELS: usize = 8;
pub const TOPO_PATCH_CELL_M: f64 = 0.15;
pub const TOPO_PATCH_HALF_M: f64 = 0.5 * (TOPO_PATCH_SIZE as f64) * TOPO_PATCH_CELL_M; // 2.4 m

pub const DEFAULT_TOPO_HEAD_FILENAME: &str = "topo_head.onnx";
pub const DEFAULT_TOPO_MODEL_SUBDIR: &str = "corridor-topo";
pub const ENV_TOPO_HEAD_ONNX: &str = "PCC_TOPO_HEAD_ONNX";

pub const TOPO_MIN_CONF: f32 = 0.65;
pub const TOPO_QA_MIN_CONF: f32 = 0.50;
pub const TOPO_STRIDE_M: f64 = 2.0;
pub const TOPO_NMS_RADIUS_M: f64 = 2.5;

pub const TOPO_CLASSES: [&str; 6] = [
    "BACKGROUND",
    "STORM_INLET",
    "ADA_CURB_RAMP",
    "CROSSWALK",
    "UTILITY_POLE",
    "STREET_SIGN",
];

/// A single Stage-2 urban topo asset detection in world meters.
#[derive(Debug, Clone, PartialEq)]
pub struct TopoAssetDetection {
    pub layer: &'static str,
    pub cad_block: &'static str,
    pub pos_m: [f64; 3],
    pub confidence: f32,
}

/// Discover `topo_head.onnx` from `PCC_TOPO_HEAD_ONNX`, a sibling inside `model_dir`,
/// or `<platform_models_root_dir>/corridor-topo/topo_head.onnx`.
pub fn discover_topo_head_onnx(model_dir: Option<&Path>) -> Option<PathBuf> {
    if let Ok(raw) = std::env::var(ENV_TOPO_HEAD_ONNX) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    if let Some(dir) = model_dir {
        let sibling = dir.join(DEFAULT_TOPO_HEAD_FILENAME);
        if sibling.is_file() {
            return Some(sibling);
        }
    }
    if let Some(root) = platform_models_root_dir() {
        let shared = root
            .join(DEFAULT_TOPO_MODEL_SUBDIR)
            .join(DEFAULT_TOPO_HEAD_FILENAME);
        if shared.is_file() {
            return Some(shared);
        }
    }
    None
}

/// Sample candidate `(x, y, z)` points in meters every `stride_m` along polylines.
pub fn sample_polyline_candidates(polylines: &[Vec<[f64; 3]>], stride_m: f64) -> Vec<[f64; 3]> {
    let step = stride_m.max(0.5);
    let mut pts: Vec<[f64; 3]> = Vec::new();
    let mut seen: HashSet<(i64, i64)> = HashSet::new();
    for poly in polylines {
        if poly.is_empty() {
            continue;
        }
        let mut acc = step;
        for (i, &cur) in poly.iter().enumerate() {
            if i == 0 {
                let b = (
                    (cur[0] / step).floor() as i64,
                    (cur[1] / step).floor() as i64,
                );
                if seen.insert(b) {
                    pts.push(cur);
                }
                continue;
            }
            let prev = poly[i - 1];
            let dx = cur[0] - prev[0];
            let dy = cur[1] - prev[1];
            let dz = cur[2] - prev[2];
            let seg_len = dx.hypot(dy);
            if seg_len < 1e-6 {
                continue;
            }
            let mut pos = step - acc;
            while pos <= seg_len {
                let t = pos / seg_len;
                let cx = prev[0] + t * dx;
                let cy = prev[1] + t * dy;
                let cz = prev[2] + t * dz;
                let b = ((cx / step).floor() as i64, (cy / step).floor() as i64);
                if seen.insert(b) {
                    pts.push([cx, cy, cz]);
                }
                pos += step;
            }
            acc = (acc + seg_len) % step;
        }
    }
    pts
}

struct PatchVoxel {
    x: f32,
    y: f32,
    z: f32,
    inten: f32,
    is_ground: bool,
}

fn gaussian_blur_separable(src: &[f32], s: usize, sigma: f32) -> Vec<f32> {
    let radius = (3.0 * sigma).ceil() as isize;
    let mut kernel = Vec::with_capacity((2 * radius + 1) as usize);
    let mut ksum = 0.0f32;
    for k in -radius..=radius {
        let v = (-0.5 * (k as f32 / sigma).powi(2)).exp();
        kernel.push(v);
        ksum += v;
    }
    for v in &mut kernel {
        *v /= ksum;
    }

    let mut tmp = vec![0.0f32; s * s];
    for y in 0..s {
        for x in 0..s {
            let mut acc = 0.0f32;
            for (ki, k) in (-radius..=radius).enumerate() {
                let xx = (x as isize + k).clamp(0, (s - 1) as isize) as usize;
                acc += src[y * s + xx] * kernel[ki];
            }
            tmp[y * s + x] = acc;
        }
    }
    let mut dst = vec![0.0f32; s * s];
    for y in 0..s {
        for x in 0..s {
            let mut acc = 0.0f32;
            for (ki, k) in (-radius..=radius).enumerate() {
                let yy = (y as isize + k).clamp(0, (s - 1) as isize) as usize;
                acc += tmp[yy * s + x] * kernel[ki];
            }
            dst[y * s + x] = acc;
        }
    }
    dst
}

/// Build an 8x32x32 float32 BEV patch around `(cx, cy)` matching `corridor/topo_head.py::extract_topo_patch`.
fn extract_topo_patch(pts: &[&PatchVoxel], cx: f64, cy: f64, z0: f32) -> Vec<f32> {
    let s = TOPO_PATCH_SIZE;
    let n_cells = s * s;
    let mut out = vec![0.0f32; TOPO_PATCH_CHANNELS * n_cells];
    if pts.is_empty() {
        return out;
    }

    let mut counts = vec![0u32; n_cells];
    let mut g_counts = vec![0u32; n_cells];
    let mut g_sums = vec![0.0f32; n_cells];
    let mut h_max = vec![0.0f32; n_cells];
    let mut h_sum = vec![0.0f64; n_cells];
    let mut h_sq = vec![0.0f64; n_cells];
    let mut i_sum = vec![0.0f32; n_cells];
    let mut i_lists: Vec<Vec<f32>> = vec![Vec::new(); n_cells];
    let mut above_cnt = vec![0u32; n_cells];

    let x0 = cx - TOPO_PATCH_HALF_M;
    let y0 = cy - TOPO_PATCH_HALF_M;
    for p in pts {
        let ix = ((p.x as f64 - x0) / TOPO_PATCH_CELL_M).floor() as isize;
        let iy = ((p.y as f64 - y0) / TOPO_PATCH_CELL_M).floor() as isize;
        if ix < 0 || ix >= s as isize || iy < 0 || iy >= s as isize {
            continue;
        }
        let cid = (iy as usize) * s + (ix as usize);
        counts[cid] += 1;
        let z_rel = p.z - z0;
        if p.is_ground || z_rel.abs() <= 0.6 {
            g_counts[cid] += 1;
            g_sums[cid] += z_rel;
        }
        let h = z_rel.max(0.0);
        if h > h_max[cid] {
            h_max[cid] = h;
        }
        h_sum[cid] += h as f64;
        h_sq[cid] += (h as f64) * (h as f64);
        let inten = p.inten.clamp(0.0, 1.0);
        i_sum[cid] += inten;
        i_lists[cid].push(inten);
        if z_rel > 0.5 {
            above_cnt[cid] += 1;
        }
    }

    let log_33 = (33.0f32).ln();
    let log_21 = (21.0f32).ln();
    let log_11 = (11.0f32).ln();

    let mut gz_zero = vec![0.0f32; n_cells];
    let mut valid_f = vec![0.0f32; n_cells];
    let mut any_g = false;
    for cid in 0..n_cells {
        if g_counts[cid] > 0 {
            let mean_g = g_sums[cid] / g_counts[cid] as f32;
            gz_zero[cid] = mean_g;
            valid_f[cid] = 1.0;
            any_g = true;
            out[n_cells + cid] = (mean_g / 1.5).clamp(-1.0, 1.0);
        }
    }

    if any_g {
        let num = gaussian_blur_separable(&gz_zero, s, 1.5);
        let den = gaussian_blur_separable(&valid_f, s, 1.5);
        let mut gz_filled = vec![0.0f32; n_cells];
        for cid in 0..n_cells {
            gz_filled[cid] = if g_counts[cid] > 0 {
                gz_zero[cid]
            } else if den[cid] > 1e-6 {
                num[cid] / den[cid].max(1e-6)
            } else {
                0.0
            };
        }
        let cell_f = TOPO_PATCH_CELL_M as f32;
        for y in 0..s {
            for x in 0..s {
                let dx = if x > 0 && x + 1 < s {
                    (gz_filled[y * s + x + 1] - gz_filled[y * s + x - 1]) / (2.0 * cell_f)
                } else if x == 0 {
                    (gz_filled[y * s + 1] - gz_filled[y * s]) / cell_f
                } else {
                    (gz_filled[y * s + s - 1] - gz_filled[y * s + s - 2]) / cell_f
                };
                let dy = if y > 0 && y + 1 < s {
                    (gz_filled[(y + 1) * s + x] - gz_filled[(y - 1) * s + x]) / (2.0 * cell_f)
                } else if y == 0 {
                    (gz_filled[s + x] - gz_filled[x]) / cell_f
                } else {
                    (gz_filled[(s - 1) * s + x] - gz_filled[(s - 2) * s + x]) / cell_f
                };
                let slope = dx.hypot(dy);
                out[4 * n_cells + y * s + x] = slope.atan() / (0.5 * std::f32::consts::PI);
            }
        }
    }

    for cid in 0..n_cells {
        let c = counts[cid];
        if c == 0 {
            continue;
        }
        let cf = c as f32;
        out[cid] = (1.0 + cf).ln() / log_33;
        out[2 * n_cells + cid] = (1.0 + h_max[cid].clamp(0.0, 20.0)).ln() / log_21;
        if c >= 2 {
            let mean_h = h_sum[cid] / (c as f64);
            let var_h = (h_sq[cid] / (c as f64) - mean_h * mean_h).max(0.0);
            let std_h = var_h.sqrt() as f32;
            out[3 * n_cells + cid] = (1.0 + std_h.clamp(0.0, 10.0)).ln() / log_11;
        }
        out[5 * n_cells + cid] = (i_sum[cid] / cf).clamp(0.0, 1.0);
        let vals = &mut i_lists[cid];
        vals.sort_by(|a, b| a.total_cmp(b));
        let idx90 = ((0.90 * (vals.len() - 1) as f32).floor() as usize).min(vals.len() - 1);
        out[6 * n_cells + cid] = vals[idx90].clamp(0.0, 1.0);
        out[7 * n_cells + cid] = (above_cnt[cid] as f32 / cf).clamp(0.0, 1.0);
    }

    for v in &mut out {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
    out
}

/// Per-class 2D greedy NMS across detections (sorted by descending confidence).
pub fn nms_topo_detections(
    detections: &[TopoAssetDetection],
    radius_m: f64,
) -> Vec<TopoAssetDetection> {
    if detections.is_empty() {
        return Vec::new();
    }
    let r2 = radius_m * radius_m;
    let mut by_layer: HashMap<&'static str, Vec<TopoAssetDetection>> = HashMap::new();
    for d in detections {
        by_layer.entry(d.layer).or_default().push(d.clone());
    }
    let mut layers: Vec<&'static str> = by_layer.keys().copied().collect();
    layers.sort_unstable();

    let mut kept = Vec::new();
    for layer in layers {
        let mut cands = by_layer.remove(layer).unwrap_or_default();
        cands.sort_by(|a, b| {
            b.confidence
                .total_cmp(&a.confidence)
                .then_with(|| a.pos_m[0].total_cmp(&b.pos_m[0]))
                .then_with(|| a.pos_m[1].total_cmp(&b.pos_m[1]))
        });
        let mut layer_kept: Vec<TopoAssetDetection> = Vec::new();
        for rec in cands {
            let too_close = layer_kept.iter().any(|k| {
                let dx = rec.pos_m[0] - k.pos_m[0];
                let dy = rec.pos_m[1] - k.pos_m[1];
                dx * dx + dy * dy <= r2
            });
            if !too_close {
                layer_kept.push(rec);
            }
        }
        layer_kept.sort_by(|a, b| {
            a.pos_m[0]
                .total_cmp(&b.pos_m[0])
                .then_with(|| a.pos_m[1].total_cmp(&b.pos_m[1]))
        });
        kept.extend(layer_kept);
    }
    kept
}

/// Source for Stage-2 `TopoPatchNet` ONNX weights (file path or decrypted in-memory bytes).
#[derive(Debug, Clone, Copy)]
pub enum TopoModelSource<'a> {
    Path(&'a Path),
    Bytes(&'a [u8]),
}

/// Run Stage-2 `TopoPatchNet` ONNX inference on `scene` along `guide_polylines_m` (meters).
#[cfg(feature = "native-ai")]
pub fn detect_scene_topo_assets(
    scene: &BevScene,
    onnx_path: &Path,
    guide_polylines_m: &[Vec<[f64; 3]>],
    min_conf: f32,
    stride_m: f64,
) -> Result<Vec<TopoAssetDetection>> {
    detect_scene_topo_assets_from_source(
        scene,
        TopoModelSource::Path(onnx_path),
        guide_polylines_m,
        min_conf,
        stride_m,
    )
}

/// Run Stage-2 `TopoPatchNet` ONNX inference from either a file path or in-memory `.nilm` bytes.
#[cfg(feature = "native-ai")]
pub fn detect_scene_topo_assets_from_source(
    scene: &BevScene,
    source: TopoModelSource<'_>,
    guide_polylines_m: &[Vec<[f64; 3]>],
    min_conf: f32,
    stride_m: f64,
) -> Result<Vec<TopoAssetDetection>> {
    use ort::session::Session;
    use ort::value::Tensor;

    if scene.voxel_ix.is_empty() {
        return Ok(Vec::new());
    }
    if let TopoModelSource::Path(onnx_path) = source {
        if !onnx_path.is_file() {
            return Err(PccError::InvalidData(format!(
                "missing topo head ONNX model: {}",
                onnx_path.display()
            )));
        }
    }

    let mut cands = sample_polyline_candidates(guide_polylines_m, stride_m);
    if cands.is_empty() {
        let step = stride_m.max(0.5);
        let mut seen: HashSet<(i64, i64)> = HashSet::new();
        for (i, &is_g) in scene.columns.ground.iter().enumerate() {
            if !is_g || scene.columns.n[i] < 1.0 {
                continue;
            }
            let p = scene.columns.xyz[i];
            let b = ((p[0] / step).floor() as i64, (p[1] / step).floor() as i64);
            if seen.insert(b) {
                cands.push(p);
            }
        }
    }
    if cands.is_empty() {
        return Ok(Vec::new());
    }

    // Build 2 m spatial hash over scene voxel centroids in local meters.
    let ox = scene.origin[0] as f64 * CELL;
    let oy = scene.origin[1] as f64 * CELL;
    let oz = scene.origin[2] as f64 * CELL;
    let nv = scene.voxel_ix.len();

    let mut raw_inten = Vec::with_capacity(nv);
    for i in 0..nv {
        let n = scene.voxel_n[i].max(1.0);
        raw_inten.push((scene.voxel_si[i] / n) as f32);
    }
    let mut sorted_i = raw_inten.clone();
    sorted_i.sort_by(|a, b| a.total_cmp(b));
    let p99 = sorted_i[((0.99 * (nv - 1) as f32) as usize).min(nv - 1)];
    let max_i = *sorted_i.last().unwrap_or(&1.0);
    let i_scale = if p99 > 1.0 { p99 } else { max_i.max(1.0) };

    let mut voxels = Vec::with_capacity(nv);
    let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    let grid_cell = 2.0f64;
    for (i, &ri) in raw_inten.iter().enumerate() {
        let n = scene.voxel_n[i].max(1.0);
        let lx = scene.voxel_sx[i] / n;
        let ly = scene.voxel_sy[i] / n;
        let wz = scene.voxel_sz[i] / n + oz;
        let gx = (lx / grid_cell).floor() as i64;
        let gy = (ly / grid_cell).floor() as i64;
        grid.entry((gx, gy)).or_default().push(i);
        voxels.push(PatchVoxel {
            x: lx as f32,
            y: ly as f32,
            z: wz as f32,
            inten: (ri / i_scale).clamp(0.0, 1.0),
            is_ground: scene.above[i] <= 0.35,
        });
    }

    let mut patches: Vec<f32> = Vec::new();
    let mut valid_cands: Vec<[f64; 3]> = Vec::new();
    let mut local_pts: Vec<&PatchVoxel> = Vec::new();
    for &[wx, wy, wz] in &cands {
        let lx = wx - ox;
        let ly = wy - oy;
        let gx0 = ((lx - TOPO_PATCH_HALF_M) / grid_cell).floor() as i64;
        let gx1 = ((lx + TOPO_PATCH_HALF_M) / grid_cell).floor() as i64;
        let gy0 = ((ly - TOPO_PATCH_HALF_M) / grid_cell).floor() as i64;
        let gy1 = ((ly + TOPO_PATCH_HALF_M) / grid_cell).floor() as i64;
        local_pts.clear();
        for gy in gy0..=gy1 {
            for gx in gx0..=gx1 {
                if let Some(bucket) = grid.get(&(gx, gy)) {
                    for &vi in bucket {
                        let v = &voxels[vi];
                        if (v.x as f64 - lx).abs() <= TOPO_PATCH_HALF_M
                            && (v.y as f64 - ly).abs() <= TOPO_PATCH_HALF_M
                        {
                            local_pts.push(v);
                        }
                    }
                }
            }
        }
        if local_pts.len() < 4 {
            continue;
        }
        patches.extend_from_slice(&extract_topo_patch(&local_pts, lx, ly, wz as f32));
        valid_cands.push([wx, wy, wz]);
    }
    if valid_cands.is_empty() {
        return Ok(Vec::new());
    }

    let env = crate::native_extract::ort_env_shared()?;
    let mut builder = Session::builder(env)
        .map_err(|e| PccError::EngineUnavailable(format!("ORT session builder error: {e}")))?;
    let mut sess = match source {
        TopoModelSource::Path(onnx_path) => builder.commit_from_file(onnx_path).map_err(|e| {
            PccError::EngineUnavailable(format!(
                "Failed to load topo head ONNX {}: {e}",
                onnx_path.display()
            ))
        })?,
        TopoModelSource::Bytes(bytes) => builder.commit_from_memory(bytes).map_err(|e| {
            PccError::EngineUnavailable(format!("Failed to load in-memory topo head ONNX: {e}"))
        })?,
    };

    let patch_len = TOPO_PATCH_CHANNELS * TOPO_PATCH_SIZE * TOPO_PATCH_SIZE;
    let batch_size = 32usize;
    let mut raw_dets = Vec::new();
    for start in (0..valid_cands.len()).step_by(batch_size) {
        let end = (start + batch_size).min(valid_cands.len());
        let bs = end - start;
        let mut tta_batch = Vec::with_capacity(bs * 8 * patch_len);
        for j in 0..bs {
            let base = &patches[(start + j) * patch_len..(start + j + 1) * patch_len];
            for op in 0..8usize {
                tta_batch.extend_from_slice(&apply_d4_patch(base, op));
            }
        }
        let tensor = Tensor::from_array((
            [
                bs * 8,
                TOPO_PATCH_CHANNELS,
                TOPO_PATCH_SIZE,
                TOPO_PATCH_SIZE,
            ],
            tta_batch,
        ))
        .map_err(|e| PccError::EngineUnavailable(format!("ORT topo tensor error: {e}")))?;
        let outputs = sess
            .run(ort::inputs!["patch" => tensor])
            .map_err(|e| PccError::EngineUnavailable(format!("ORT topo inference error: {e}")))?;
        let (_shape, logits_8x) = outputs["logits"]
            .try_extract_tensor::<f32>()
            .map_err(|e| PccError::EngineUnavailable(format!("ORT topo output error: {e}")))?;
        let n_cls = TOPO_CLASSES.len();
        let avg_logits = average_d4_logits(logits_8x, bs, n_cls);
        for j in 0..bs {
            let row = &avg_logits[j * n_cls..(j + 1) * n_cls];
            let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut exps = [0.0f32; 6];
            let mut sum_e = 0.0f32;
            for c in 0..n_cls {
                exps[c] = (row[c] - max_l).exp();
                sum_e += exps[c];
            }
            let mut best_c = 0usize;
            let mut best_p = -1.0f32;
            for (c, &ev) in exps.iter().enumerate().take(n_cls) {
                let p = ev / sum_e.max(1e-12);
                if p > best_p {
                    best_p = p;
                    best_c = c;
                }
            }
            if best_p < min_conf {
                continue;
            }
            let layer = match best_c {
                1 => "STORM_INLET",
                2 => "ADA_CURB_RAMP",
                _ => continue,
            };
            raw_dets.push(TopoAssetDetection {
                layer,
                cad_block: layer,
                pos_m: valid_cands[start + j],
                confidence: best_p,
            });
        }
    }
    Ok(nms_topo_detections(&raw_dets, TOPO_NMS_RADIUS_M))
}

/// Apply dihedral group D4 transform `op` (`0..8`) to a CHW `TOPO_PATCH_SIZE` patch.
///
/// Matches `corridor/topo_head.py::apply_d4_transform`: CCW 90-degree rotation
/// `rot_k = op % 4`, followed by horizontal flip along `x` when `op >= 4`.
pub fn apply_d4_patch(patch: &[f32], op: usize) -> Vec<f32> {
    let s = TOPO_PATCH_SIZE;
    let plane = s * s;
    assert_eq!(patch.len(), TOPO_PATCH_CHANNELS * plane);
    let rot_k = op % 4;
    let do_flip = (op % 8) >= 4;
    if rot_k == 0 && !do_flip {
        return patch.to_vec();
    }
    let mut out = vec![0.0f32; patch.len()];
    for c in 0..TOPO_PATCH_CHANNELS {
        let src = &patch[c * plane..(c + 1) * plane];
        let dst = &mut out[c * plane..(c + 1) * plane];
        for y in 0..s {
            for x in 0..s {
                let rx = if do_flip { s - 1 - x } else { x };
                let (sy, sx) = match rot_k {
                    0 => (y, rx),
                    1 => (rx, s - 1 - y),
                    2 => (s - 1 - y, s - 1 - rx),
                    _ => (s - 1 - rx, y),
                };
                dst[y * s + x] = src[sy * s + sx];
            }
        }
    }
    out
}

/// Average raw logits across 8 D4 orientations packed as `[cand0_op0..op7, cand1_op0..op7, ...]`.
pub fn average_d4_logits(logits_8x: &[f32], n_cands: usize, n_cls: usize) -> Vec<f32> {
    assert_eq!(logits_8x.len(), n_cands * 8 * n_cls);
    let mut out = vec![0.0f32; n_cands * n_cls];
    for j in 0..n_cands {
        for op in 0..8usize {
            let base = (j * 8 + op) * n_cls;
            for c in 0..n_cls {
                out[j * n_cls + c] += logits_8x[base + c];
            }
        }
        for c in 0..n_cls {
            out[j * n_cls + c] *= 0.125;
        }
    }
    out
}

#[cfg(not(feature = "native-ai"))]
pub fn detect_scene_topo_assets(
    _scene: &BevScene,
    _onnx_path: &Path,
    _guide_polylines_m: &[Vec<[f64; 3]>],
    _min_conf: f32,
    _stride_m: f64,
) -> Result<Vec<TopoAssetDetection>> {
    Ok(Vec::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nms_deduplicates_per_class_keeping_highest_confidence() {
        let raw = vec![
            TopoAssetDetection {
                layer: "STORM_INLET",
                cad_block: "STORM_INLET",
                pos_m: [10.0, 10.0, 1.0],
                confidence: 0.72,
            },
            TopoAssetDetection {
                layer: "STORM_INLET",
                cad_block: "STORM_INLET",
                pos_m: [11.0, 10.5, 1.0],
                confidence: 0.91,
            },
            TopoAssetDetection {
                layer: "ADA_CURB_RAMP",
                cad_block: "ADA_CURB_RAMP",
                pos_m: [10.2, 10.1, 1.0],
                confidence: 0.85,
            },
            TopoAssetDetection {
                layer: "STORM_INLET",
                cad_block: "STORM_INLET",
                pos_m: [20.0, 10.0, 1.0],
                confidence: 0.80,
            },
        ];
        let kept = nms_topo_detections(&raw, 2.5);
        let inlets: Vec<_> = kept.iter().filter(|d| d.layer == "STORM_INLET").collect();
        let ramps: Vec<_> = kept.iter().filter(|d| d.layer == "ADA_CURB_RAMP").collect();
        assert_eq!(inlets.len(), 2);
        assert!((inlets[0].pos_m[0] - 11.0).abs() < 1e-6);
        assert!((inlets[1].pos_m[0] - 20.0).abs() < 1e-6);
        assert_eq!(ramps.len(), 1);
    }

    #[test]
    fn extract_topo_patch_is_finite_and_bounded() {
        let v = [
            PatchVoxel {
                x: 0.0,
                y: 0.0,
                z: 10.0,
                inten: 0.5,
                is_ground: true,
            },
            PatchVoxel {
                x: 0.2,
                y: -0.1,
                z: 10.15,
                inten: 0.8,
                is_ground: true,
            },
            PatchVoxel {
                x: 0.0,
                y: 0.0,
                z: 12.0,
                inten: 0.3,
                is_ground: false,
            },
        ];
        let refs: Vec<&PatchVoxel> = v.iter().collect();
        let patch = extract_topo_patch(&refs, 0.0, 0.0, 10.0);
        assert_eq!(
            patch.len(),
            TOPO_PATCH_CHANNELS * TOPO_PATCH_SIZE * TOPO_PATCH_SIZE
        );
        assert!(patch.iter().all(|x| x.is_finite()));
        assert!(patch.iter().any(|&x| x > 0.0));
    }

    #[test]
    fn d4_patch_transforms_match_group_identities_and_rot90_ccw() {
        let s = TOPO_PATCH_SIZE;
        let plane = s * s;
        let mut patch = vec![0.0f32; TOPO_PATCH_CHANNELS * plane];
        for c in 0..TOPO_PATCH_CHANNELS {
            for y in 0..s {
                for x in 0..s {
                    patch[c * plane + y * s + x] = (c * 10_000 + y * 100 + x) as f32;
                }
            }
        }
        let p0 = apply_d4_patch(&patch, 0);
        let p1 = apply_d4_patch(&patch, 1);
        let p2 = apply_d4_patch(&patch, 2);
        let p3 = apply_d4_patch(&patch, 3);
        let p4 = apply_d4_patch(&patch, 4);
        assert_eq!(p0, patch);
        // Channel independence + exact CCW 90-degree corner positions.
        for c in 0..TOPO_PATCH_CHANNELS {
            let off = c * plane;
            assert_eq!(p1[off], patch[off + s - 1]); // (0, S-1) -> (0, 0)
            assert_eq!(p1[off + s - 1], patch[off + (s - 1) * s + s - 1]); // (S-1, S-1) -> (0, S-1)
            assert_eq!(p2[off], patch[off + (s - 1) * s + s - 1]);
            assert_eq!(p3[off], patch[off + (s - 1) * s]); // (S-1, 0) -> (0, 0)
            assert_eq!(p4[off], patch[off + s - 1]); // horizontal flip swaps (0, 0) <-> (0, S-1)
        }
        // Group identities: rot90^4 == id, flip^2 == id, and 8 distinct views.
        let r4 = apply_d4_patch(&apply_d4_patch(&apply_d4_patch(&p1, 1), 1), 1);
        assert_eq!(r4, patch);
        for op in 4..8 {
            let v = apply_d4_patch(&patch, op);
            let f2 = apply_d4_patch(&v, 4);
            let rot = apply_d4_patch(&patch, op % 4);
            assert_eq!(f2, rot);
        }
    }

    #[test]
    fn average_d4_logits_averages_eight_orientations() {
        let mut logits_8x = Vec::with_capacity(2 * 8 * 6);
        for op in 0..8 {
            let v = op as f32;
            logits_8x.extend_from_slice(&[v, 1.0, 2.0, 0.0, -1.0, 4.0]);
        }
        for op in 0..8 {
            let v = (op * 2) as f32;
            logits_8x.extend_from_slice(&[0.0, v, 0.0, 8.0, 0.0, 0.0]);
        }
        let avg = average_d4_logits(&logits_8x, 2, 6);
        assert_eq!(avg.len(), 12);
        assert!((avg[0] - 3.5).abs() < 1e-6);
        assert!((avg[1] - 1.0).abs() < 1e-6);
        assert!((avg[5] - 4.0).abs() < 1e-6);
        assert!((avg[6] - 0.0).abs() < 1e-6);
        assert!((avg[7] - 7.0).abs() < 1e-6);
        assert!((avg[9] - 8.0).abs() < 1e-6);
    }

    #[test]
    fn dxf_writes_topo_blocks_and_inserts_for_ramp_and_inlet() {
        let mut doc = crate::DxfDocument::default();
        doc.add_point("ADA_CURB_RAMP", [10.0, 20.0, 1.5]).unwrap();
        doc.add_point("STORM_INLET", [15.0, 22.0, 1.2]).unwrap();
        let tmp = std::env::temp_dir().join("pcc_test_topo_blocks.dxf");
        doc.write_dxf(&tmp).unwrap();
        let text = std::fs::read_to_string(&tmp).unwrap();
        assert!(text.contains("\nBLOCKS\n"));
        assert!(text.contains("\nBLOCK\n8\n0\n2\nADA_CURB_RAMP\n"));
        assert!(text.contains("\nBLOCK\n8\n0\n2\nSTORM_INLET\n"));
        assert!(text.contains("\nINSERT\n8\nADA_CURB_RAMP\n2\nADA_CURB_RAMP\n"));
        assert!(text.contains("\nINSERT\n8\nSTORM_INLET\n2\nSTORM_INLET\n"));
        let parsed = crate::DxfDocument::from_dxf_path(&tmp).unwrap();
        assert_eq!(parsed.points.len(), 2);
        let _ = std::fs::remove_file(tmp);
    }
}
