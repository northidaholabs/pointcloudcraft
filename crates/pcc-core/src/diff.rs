//! Pure-Rust Epoch / Surface Change Detection (Cloud-to-Cloud ΔZ / Δ3D and Cloud-to-Surface ΔZ).
//!
//! Computes exact `f64` signed deviations, 21-bin histogram, P50/P95/RMSE accuracy metrics,
//! diverging RGBA colormap helpers, and optional clustered QA flags for out-of-tolerance zones.

use crate::landxml_read::SurfaceGridSampler;
use crate::{BareEarthSurface, PccError, PointCloud, QaFlag, QaStatus, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub const DIFF_HISTOGRAM_BINS: usize = 21;

/// Comparison mode for epoch or design-vs-as-built change detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiffMode {
    CloudToCloudDz,
    CloudToCloud3d,
    CloudToSurfaceDz,
}

impl DiffMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CloudToCloudDz => "c2c_dz",
            Self::CloudToCloud3d => "c2c_3d",
            Self::CloudToSurfaceDz => "c2s_dz",
        }
    }
}

/// Parameters controlling deviation analysis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffParams {
    pub mode: DiffMode,
    pub cell_size: f64,
    pub max_distance: f64,
    pub tolerance: f64,
    pub class_mask: u32,
    pub generate_qa_flags: bool,
    pub max_qa_flags: usize,
}

impl Default for DiffParams {
    fn default() -> Self {
        Self {
            mode: DiffMode::CloudToCloudDz,
            cell_size: 0.5,
            max_distance: 5.0,
            tolerance: 0.05,
            class_mask: u32::MAX,
            generate_qa_flags: true,
            max_qa_flags: 50,
        }
    }
}

/// Signed histogram (`bin_edges.len() == counts.len() + 1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffHistogram {
    pub bin_edges: Vec<f64>,
    pub counts: Vec<usize>,
}

/// Aggregate statistical summary of signed deviations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffSummary {
    pub mode: String,
    pub evaluated_count: usize,
    pub matched_count: usize,
    pub unmatched_count: usize,
    pub mean: f64,
    pub std_dev: f64,
    pub rmse: f64,
    pub min: f64,
    pub max: f64,
    pub p50: f64,
    pub p95_abs: f64,
    pub tolerance: f64,
    pub within_tolerance_count: usize,
    pub within_tolerance_pct: f64,
    pub above_tolerance_count: usize,
    pub below_tolerance_count: usize,
    pub histogram: DiffHistogram,
}

/// Full deviation analysis result including 1:1 per-point signed deltas (`NaN` if unmatched).
#[derive(Debug, Clone)]
pub struct DiffResult {
    pub summary: DiffSummary,
    pub per_point_delta: Vec<f32>,
    pub qa_flags: Vec<QaFlag>,
}

/// Map a signed deviation onto a crisp diverging RGBA ramp centered on `±tolerance`:
/// deep blue (`-3*tol`) -> cyan (`-tol`) -> emerald (`±tol`) -> amber (`+tol`) -> crimson (`+3*tol`).
pub fn diverging_delta_rgba(delta: f32, tolerance: f32) -> [u8; 4] {
    if !delta.is_finite() {
        return [80, 84, 92, 255];
    }
    let tol = tolerance.max(1e-4);
    let t = (delta / (tol * 3.0)).clamp(-1.0, 1.0);
    if delta.abs() <= tol {
        // Soft emerald/neutral band for in-tolerance returns
        let u = (delta.abs() / tol).clamp(0.0, 1.0);
        return lerp_rgba([70, 210, 150, 255], [220, 235, 225, 255], u * 0.55);
    }
    if t < 0.0 {
        let u = ((-t) - (1.0 / 3.0)).clamp(0.0, 2.0 / 3.0) / (2.0 / 3.0);
        lerp_rgba([40, 185, 240, 255], [20, 65, 220, 255], u)
    } else {
        let u = (t - (1.0 / 3.0)).clamp(0.0, 2.0 / 3.0) / (2.0 / 3.0);
        lerp_rgba([245, 185, 50, 255], [235, 48, 60, 255], u)
    }
}

#[inline]
fn lerp_rgba(a: [u8; 4], b: [u8; 4], t: f32) -> [u8; 4] {
    let u = t.clamp(0.0, 1.0);
    [
        (a[0] as f32 + (b[0] as f32 - a[0] as f32) * u).round() as u8,
        (a[1] as f32 + (b[1] as f32 - a[1] as f32) * u).round() as u8,
        (a[2] as f32 + (b[2] as f32 - a[2] as f32) * u).round() as u8,
        255,
    ]
}

fn validate_diff_params(params: &DiffParams) -> Result<()> {
    if !params.tolerance.is_finite() || params.tolerance <= 0.0 {
        return Err(PccError::InvalidData(
            "tolerance must be finite and > 0".into(),
        ));
    }
    if !params.cell_size.is_finite() || params.cell_size <= 0.0 {
        return Err(PccError::InvalidData(
            "cell_size must be finite and > 0".into(),
        ));
    }
    if !params.max_distance.is_finite() || params.max_distance <= 0.0 {
        return Err(PccError::InvalidData(
            "max_distance must be finite and > 0".into(),
        ));
    }
    Ok(())
}

fn finalize_diff_result(
    cloud: &PointCloud,
    mode: DiffMode,
    params: &DiffParams,
    per_point_delta: Vec<f32>,
    evaluated_count: usize,
) -> Result<DiffResult> {
    let mut vals: Vec<f64> = per_point_delta
        .iter()
        .copied()
        .filter(|d| d.is_finite())
        .map(f64::from)
        .collect();
    if vals.is_empty() {
        return Err(PccError::InvalidData(
            "No points matched the reference within max_distance".into(),
        ));
    }

    let matched = vals.len();
    let unmatched = evaluated_count.saturating_sub(matched);
    let mut sum = 0.0_f64;
    let mut sq = 0.0_f64;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut within = 0usize;
    let mut above = 0usize;
    let mut below = 0usize;
    let tol = params.tolerance;

    for &v in &vals {
        sum += v;
        sq += v * v;
        min_v = min_v.min(v);
        max_v = max_v.max(v);
        if v.abs() <= tol {
            within += 1;
        } else if v > 0.0 {
            above += 1;
        } else {
            below += 1;
        }
    }
    let mean = sum / matched as f64;
    let rmse = (sq / matched as f64).sqrt();
    let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / matched as f64;
    let std_dev = var.sqrt();

    vals.sort_by(|a, b| a.total_cmp(b));
    let p50 = vals[matched / 2];
    let mut abs_vals: Vec<f64> = vals.iter().map(|v| v.abs()).collect();
    abs_vals.sort_by(|a, b| a.total_cmp(b));
    let p95_abs = abs_vals[((matched as f64 * 0.95) as usize).min(matched - 1)];

    // 21-bin signed histogram centered on 0 spanning ±max(3*tol, p95_abs)
    let half_span = (tol * 3.0).max(p95_abs).max(0.01);
    let bins = DIFF_HISTOGRAM_BINS;
    let bin_w = (2.0 * half_span) / bins as f64;
    let mut edges = Vec::with_capacity(bins + 1);
    for i in 0..=bins {
        edges.push(-half_span + i as f64 * bin_w);
    }
    let mut counts = vec![0usize; bins];
    for &v in &vals {
        let idx =
            (((v + half_span) / bin_w).floor() as isize).clamp(0, (bins - 1) as isize) as usize;
        counts[idx] += 1;
    }

    // Cluster worst out-of-tolerance cells into actionable QA flags.
    let mut qa_flags = Vec::new();
    if params.generate_qa_flags && params.max_qa_flags > 0 {
        let cluster_cell = (params.cell_size * 4.0).max(1.0);
        let mut worst: HashMap<(i64, i64), (f64, [f32; 3])> = HashMap::new();
        for (pt, &d) in cloud.points.iter().zip(per_point_delta.iter()) {
            if !d.is_finite() || (d.abs() as f64) <= tol {
                continue;
            }
            let key = (
                (pt.pos[0] as f64 / cluster_cell).floor() as i64,
                (pt.pos[1] as f64 / cluster_cell).floor() as i64,
            );
            let ad = (d as f64).abs();
            match worst.get(&key) {
                Some((prev, _)) if *prev >= ad => {}
                _ => {
                    worst.insert(key, (d as f64, pt.pos));
                }
            }
        }
        let mut items: Vec<(f64, [f32; 3])> = worst.into_values().collect();
        items.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
        for (i, (signed_d, pos_local)) in items.into_iter().take(params.max_qa_flags).enumerate() {
            qa_flags.push(QaFlag {
                id: format!("DIFF-{:03}", i + 1),
                layer: if signed_d > 0.0 {
                    "DIFF_ABOVE_TOL".into()
                } else {
                    "DIFF_BELOW_TOL".into()
                },
                reason: format!("Deviation {:+.4} exceeds ±{:.3} tol", signed_d, tol),
                confidence: ((signed_d.abs() / (tol * 4.0)).clamp(0.1, 1.0)) as f32,
                pos_local,
                polyline_local: Vec::new(),
                status: QaStatus::Pending,
            });
        }
    }

    Ok(DiffResult {
        summary: DiffSummary {
            mode: mode.as_str().into(),
            evaluated_count,
            matched_count: matched,
            unmatched_count: unmatched,
            mean,
            std_dev,
            rmse,
            min: min_v,
            max: max_v,
            p50,
            p95_abs,
            tolerance: tol,
            within_tolerance_count: within,
            within_tolerance_pct: (within as f64 / matched as f64) * 100.0,
            above_tolerance_count: above,
            below_tolerance_count: below,
            histogram: DiffHistogram {
                bin_edges: edges,
                counts,
            },
        },
        per_point_delta,
        qa_flags,
    })
}

/// Compare `cloud` (as-built / Epoch 2) against `reference` (Epoch 1) using `ΔZ` or `Δ3D`.
pub fn compute_cloud_diff(
    cloud: &PointCloud,
    reference: &PointCloud,
    params: &DiffParams,
) -> Result<DiffResult> {
    validate_diff_params(params)?;
    if cloud.points.is_empty() || reference.points.is_empty() {
        return Err(PccError::InvalidData(
            "Cannot compute diff on an empty source or reference cloud".into(),
        ));
    }
    let cs = params.cell_size;
    let max_d = params.max_distance;
    let max_d2 = max_d * max_d;
    let ox = cloud.origin_world.x;
    let oy = cloud.origin_world.y;
    let oz = cloud.origin_world.z;
    let rox = reference.origin_world.x;
    let roy = reference.origin_world.y;
    let roz = reference.origin_world.z;
    let filter_cls = params.class_mask != u32::MAX;

    let mut deltas = vec![f32::NAN; cloud.points.len()];
    let mut evaluated = 0usize;

    match params.mode {
        DiffMode::CloudToCloud3d => {
            let cell = max_d.max(cs);
            let mut grid: HashMap<(i64, i64, i64), Vec<[f64; 3]>> = HashMap::new();
            for pt in reference.points.iter() {
                let wx = rox + pt.pos[0] as f64;
                let wy = roy + pt.pos[1] as f64;
                let wz = roz + pt.pos[2] as f64;
                let key = (
                    (wx / cell).floor() as i64,
                    (wy / cell).floor() as i64,
                    (wz / cell).floor() as i64,
                );
                grid.entry(key).or_default().push([wx, wy, wz]);
            }
            for (i, pt) in cloud.points.iter().enumerate() {
                if filter_cls
                    && (params.class_mask & (1u32 << (pt.classification().min(31) as u32))) == 0
                {
                    continue;
                }
                evaluated += 1;
                let wx = ox + pt.pos[0] as f64;
                let wy = oy + pt.pos[1] as f64;
                let wz = oz + pt.pos[2] as f64;
                let gx = (wx / cell).floor() as i64;
                let gy = (wy / cell).floor() as i64;
                let gz = (wz / cell).floor() as i64;
                let mut best_d2 = max_d2;
                let mut best_dz = 0.0_f64;
                let mut found = false;
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            if let Some(bucket) = grid.get(&(gx + dx, gy + dy, gz + dz)) {
                                for q in bucket {
                                    let ex = wx - q[0];
                                    let ey = wy - q[1];
                                    let ez = wz - q[2];
                                    let d2 = ex * ex + ey * ey + ez * ez;
                                    if d2 <= best_d2 {
                                        best_d2 = d2;
                                        best_dz = ez;
                                        found = true;
                                    }
                                }
                            }
                        }
                    }
                }
                if found {
                    let sign = if best_dz >= 0.0 { 1.0 } else { -1.0 };
                    deltas[i] = (sign * best_d2.sqrt()) as f32;
                }
            }
        }
        DiffMode::CloudToCloudDz | DiffMode::CloudToSurfaceDz => {
            let mut ref_grid: HashMap<(i64, i64), (f64, usize)> = HashMap::new();
            for pt in reference.points.iter() {
                let wx = rox + pt.pos[0] as f64;
                let wy = roy + pt.pos[1] as f64;
                let wz = roz + pt.pos[2] as f64;
                let key = ((wx / cs).floor() as i64, (wy / cs).floor() as i64);
                let e = ref_grid.entry(key).or_insert((0.0, 0));
                e.0 += wz;
                e.1 += 1;
            }
            let r_search = ((max_d / cs).ceil() as i64).clamp(0, 2);
            for (i, pt) in cloud.points.iter().enumerate() {
                if filter_cls
                    && (params.class_mask & (1u32 << (pt.classification().min(31) as u32))) == 0
                {
                    continue;
                }
                evaluated += 1;
                let wx = ox + pt.pos[0] as f64;
                let wy = oy + pt.pos[1] as f64;
                let wz = oz + pt.pos[2] as f64;
                let gx = (wx / cs).floor() as i64;
                let gy = (wy / cs).floor() as i64;
                let ref_z = if let Some(&(s, c)) = ref_grid.get(&(gx, gy)) {
                    Some(s / c as f64)
                } else {
                    let mut sum = 0.0;
                    let mut cnt = 0usize;
                    for dx in -r_search..=r_search {
                        for dy in -r_search..=r_search {
                            if let Some(&(s, c)) = ref_grid.get(&(gx + dx, gy + dy)) {
                                sum += s;
                                cnt += c;
                            }
                        }
                    }
                    if cnt > 0 {
                        Some(sum / cnt as f64)
                    } else {
                        None
                    }
                };
                if let Some(rz) = ref_z {
                    let dz = wz - rz;
                    if dz.abs() <= max_d {
                        deltas[i] = dz as f32;
                    }
                }
            }
        }
    }

    finalize_diff_result(cloud, params.mode, params, deltas, evaluated)
}

/// Compare `cloud` (as-built) against a `BareEarthSurface` / LandXML TIN design (`ΔZ`).
pub fn compute_cloud_to_surface_diff(
    cloud: &PointCloud,
    surface: &BareEarthSurface,
    params: &DiffParams,
) -> Result<DiffResult> {
    validate_diff_params(params)?;
    if cloud.points.is_empty() || surface.faces.is_empty() {
        return Err(PccError::InvalidData(
            "Cannot compute diff with an empty cloud or surface".into(),
        ));
    }
    let sampler = SurfaceGridSampler::new(surface);
    let ox = cloud.origin_world.x;
    let oy = cloud.origin_world.y;
    let oz = cloud.origin_world.z;
    let filter_cls = params.class_mask != u32::MAX;
    let max_d = params.max_distance;

    let mut deltas = vec![f32::NAN; cloud.points.len()];
    let mut evaluated = 0usize;
    for (i, pt) in cloud.points.iter().enumerate() {
        if filter_cls && (params.class_mask & (1u32 << (pt.classification().min(31) as u32))) == 0 {
            continue;
        }
        evaluated += 1;
        let wx = ox + pt.pos[0] as f64;
        let wy = oy + pt.pos[1] as f64;
        let wz = oz + pt.pos[2] as f64;
        if let Some(sz) = sampler.sample_z(wx, wy) {
            let dz = wz - sz;
            if dz.abs() <= max_d {
                deltas[i] = dz as f32;
            }
        }
    }

    finalize_diff_result(cloud, DiffMode::CloudToSurfaceDz, params, deltas, evaluated)
}

/// Attach a `DiffResult`'s signed `per_point_delta` to `cloud` as the non-mutating
/// `"diff_delta"` `ScalarField` (`F32`) without mutating `PointCloud::points` RGB.
pub fn attach_diff_scalar_field(cloud: &mut PointCloud, res: &DiffResult) -> Result<()> {
    if res.per_point_delta.len() != cloud.points.len() {
        return Err(PccError::InvalidData(format!(
            "diff_delta len {} != cloud point count {}",
            res.per_point_delta.len(),
            cloud.points.len()
        )));
    }
    let sf = crate::ScalarField::new(
        "diff_delta",
        crate::ScalarValues::F32(std::sync::Arc::new(res.per_point_delta.clone())),
        None,
        None,
        None,
        Some(cloud.crs.units.clone()),
    )?;
    cloud.scalar_fields.insert("diff_delta".into(), sf);
    cloud.active_scalar_field = Some("diff_delta".into());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CloudBounds, CloudPointGpu, CrsInfo};
    use glam::DVec3;
    use std::sync::Arc;

    fn flat_cloud(dz: f64, bump: bool) -> PointCloud {
        let origin = DVec3::new(500_000.0, 5_200_000.0, 100.0);
        let mut pts = Vec::new();
        for ix in 0..20 {
            for iy in 0..20 {
                let x = ix as f32 * 0.5;
                let y = iy as f32 * 0.5;
                let extra = if bump && (8..12).contains(&ix) && (8..12).contains(&iy) {
                    0.35
                } else {
                    0.0
                };
                pts.push(CloudPointGpu::new(
                    [x, y, (dz + extra) as f32],
                    0.5,
                    [100, 100, 100, 255],
                    2,
                ));
            }
        }
        PointCloud {
            id: crate::next_cloud_id(),
            source_path: None,
            input_sha256: None,
            name: "epoch".into(),
            is_demo: false,
            origin_world: origin,
            bounds: CloudBounds {
                min_world: [origin.x, origin.y, origin.z + dz],
                max_world: [origin.x + 10.0, origin.y + 10.0, origin.z + dz + 0.5],
                min_local: [0.0, 0.0, dz as f32],
                max_local: [10.0, 10.0, (dz + 0.5) as f32],
            },
            crs: CrsInfo::default(),
            has_rgb: true,
            has_classifications: true,
            points: Arc::new(pts),
            registration: None,
            scalar_fields: Default::default(),
            active_scalar_field: None,
            opaque_extra_bytes: None,
            las_roundtrip: None,
        }
    }

    #[test]
    fn epoch_shift_yields_exact_p50_rmse_and_qa_flag_clustering() {
        let epoch1 = flat_cloud(0.0, false);
        let epoch2 = flat_cloud(0.10, false);
        let res = compute_cloud_diff(
            &epoch2,
            &epoch1,
            &DiffParams {
                mode: DiffMode::CloudToCloudDz,
                tolerance: 0.05,
                ..Default::default()
            },
        )
        .unwrap();
        assert!((res.summary.p50 - 0.10).abs() < 1e-4);
        assert!((res.summary.rmse - 0.10).abs() < 1e-4);
        assert_eq!(res.summary.within_tolerance_count, 0);
        assert_eq!(res.summary.above_tolerance_count, 400);
        assert!(!res.qa_flags.is_empty());

        let bump_c = flat_cloud(0.0, true);
        let bres = compute_cloud_diff(
            &bump_c,
            &epoch1,
            &DiffParams {
                mode: DiffMode::CloudToCloudDz,
                tolerance: 0.05,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(bres.summary.above_tolerance_count, 16);
        assert!(bres.summary.within_tolerance_pct > 95.0);
        assert_eq!(bres.qa_flags.len(), 1);
    }

    #[test]
    fn diverging_colormap_distinguishes_cut_ok_and_fill() {
        let cut = diverging_delta_rgba(-0.15, 0.05);
        let ok = diverging_delta_rgba(0.0, 0.05);
        let fill = diverging_delta_rgba(0.15, 0.05);
        assert!(cut[2] > cut[0], "cut must be blue-dominant: {cut:?}");
        assert!(
            ok[1] > ok[0] && ok[1] > ok[2],
            "in-tol must be green: {ok:?}"
        );
        assert!(fill[0] > fill[2], "fill must be red-dominant: {fill:?}");
    }
}
