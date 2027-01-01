//! Parallel (`rayon`) pure-Rust Cloud-to-Mesh signed/unsigned deviation analysis.
//!
//! Stores per-point `f32` signed/abs deltas and nearest `element_idx` (`u32::MAX` if unmatched)
//! directly on `MeshDiffResult`, ready to map straight into `v1.3` `ScalarField`s once merged.

use crate::diff::{DiffHistogram, DIFF_HISTOGRAM_BINS};
use crate::mesh::{MeshBvh, MeshImportWarning, ReferenceMesh};
use crate::{
    set_valid_bit, PccError, PointCloud, QaFlag, QaStatus, Result, ScalarField, ScalarValues,
};
use glam::DVec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

/// Parameters controlling Cloud-to-Mesh deviation analysis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshDiffParams {
    pub max_distance: f64,
    pub tolerance: f64,
    pub class_mask: u32,
    pub generate_qa_flags: bool,
    pub max_qa_flags: usize,
}

impl Default for MeshDiffParams {
    fn default() -> Self {
        Self {
            max_distance: 5.0,
            tolerance: 0.05,
            class_mask: u32::MAX,
            generate_qa_flags: true,
            max_qa_flags: 50,
        }
    }
}

/// Per-element deviation statistics attributed via `ReferenceMesh::element_idx`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshElementDiffStats {
    pub element_idx: u32,
    pub guid: Option<String>,
    pub name: String,
    pub ifc_type: Option<String>,
    pub point_count: usize,
    pub out_of_tolerance_count: usize,
    pub out_of_tolerance_pct: f64,
    pub mean: f64,
    pub p50: f64,
    pub p95_abs: f64,
    pub rmse: f64,
    pub max_abs: f64,
    pub worst_signed_m: f64,
    pub worst_point_world: [f64; 3],
}

/// Aggregate statistical summary of Cloud-to-Mesh deviations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshDiffSummary {
    pub mesh_name: String,
    pub mesh_format: String,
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
    pub max_distance: f64,
    pub within_tolerance_count: usize,
    pub within_tolerance_pct: f64,
    pub above_tolerance_count: usize,
    pub below_tolerance_count: usize,
    pub histogram: DiffHistogram,
    pub element_stats: Vec<MeshElementDiffStats>,
    pub mesh_warnings: Vec<MeshImportWarning>,
}

/// Full Cloud-to-Mesh deviation result (1:1 with `cloud.points`).
#[derive(Debug, Clone)]
pub struct MeshDiffResult {
    pub summary: MeshDiffSummary,
    /// Per-point signed distance (`NaN` if unmatched or filtered out).
    pub per_point_signed: Vec<f32>,
    /// Per-point unsigned absolute distance (`NaN` if unmatched or filtered out).
    pub per_point_abs: Vec<f32>,
    /// Nearest mesh element index (`u32::MAX` if unmatched).
    pub per_point_element_idx: Vec<u32>,
    pub qa_flags: Vec<QaFlag>,
}

/// Compute exact `f64` signed & unsigned Cloud-to-Mesh deviations using `MeshBvh` and `rayon`.
pub fn compute_cloud_to_mesh_diff(
    cloud: &PointCloud,
    mesh: &ReferenceMesh,
    params: &MeshDiffParams,
) -> Result<MeshDiffResult> {
    if !params.tolerance.is_finite() || params.tolerance <= 0.0 {
        return Err(PccError::InvalidData(
            "tolerance must be finite and > 0".into(),
        ));
    }
    if !params.max_distance.is_finite() || params.max_distance <= 0.0 {
        return Err(PccError::InvalidData(
            "max_distance must be finite and > 0".into(),
        ));
    }
    if mesh.triangles.is_empty() {
        return Err(PccError::InvalidData(
            "Reference mesh contains zero triangles".into(),
        ));
    }
    let bvh = MeshBvh::build(mesh)?;
    let origin_shift = cloud.origin_world - mesh.origin_world;
    let max_d = params.max_distance;
    let mask = params.class_mask;

    let raw_hits: Vec<(f32, f32, u32)> = cloud
        .points
        .par_iter()
        .map(|pt| {
            let class_bit = if pt.classification() < 32 {
                1u32 << pt.classification()
            } else {
                0
            };
            if mask != u32::MAX && (class_bit & mask) == 0 {
                return (f32::NAN, f32::NAN, u32::MAX);
            }
            let p_mesh = [
                pt.pos[0] as f64 + origin_shift.x,
                pt.pos[1] as f64 + origin_shift.y,
                pt.pos[2] as f64 + origin_shift.z,
            ];
            match bvh.closest_point(mesh, p_mesh, max_d) {
                Some(hit) => (
                    hit.signed_distance as f32,
                    hit.abs_distance as f32,
                    hit.element_idx,
                ),
                None => (f32::NAN, f32::NAN, u32::MAX),
            }
        })
        .collect();

    let n = raw_hits.len();
    let mut per_point_signed = Vec::with_capacity(n);
    let mut per_point_abs = Vec::with_capacity(n);
    let mut per_point_element_idx = Vec::with_capacity(n);
    let mut evaluated_count = 0usize;
    let mut vals: Vec<f64> = Vec::with_capacity(n);
    let mut by_elem: HashMap<u32, (Vec<f64>, f64, [f64; 3])> = HashMap::new();

    for (idx, &(sd, ad, eidx)) in raw_hits.iter().enumerate() {
        per_point_signed.push(sd);
        per_point_abs.push(ad);
        per_point_element_idx.push(eidx);
        let pt = &cloud.points[idx];
        let class_bit = if pt.classification() < 32 {
            1u32 << pt.classification()
        } else {
            0
        };
        if mask != u32::MAX && (class_bit & mask) == 0 {
            continue;
        }
        evaluated_count += 1;
        if sd.is_finite() && eidx != u32::MAX {
            let sdf = f64::from(sd);
            vals.push(sdf);
            let world_pt = DVec3::new(
                cloud.origin_world.x + pt.pos[0] as f64,
                cloud.origin_world.y + pt.pos[1] as f64,
                cloud.origin_world.z + pt.pos[2] as f64,
            )
            .to_array();
            let entry = by_elem
                .entry(eidx)
                .or_insert_with(|| (Vec::new(), 0.0, world_pt));
            entry.0.push(sdf);
            if sdf.abs() >= entry.1.abs() {
                entry.1 = sdf;
                entry.2 = world_pt;
            }
        }
    }

    if vals.is_empty() {
        return Err(PccError::InvalidData(
            "No points matched the reference mesh within max_distance".into(),
        ));
    }

    let matched = vals.len();
    let unmatched = evaluated_count.saturating_sub(matched);
    let tol = params.tolerance;
    let (mut sum, mut sq, mut min_v, mut max_v) = (0.0, 0.0, f64::INFINITY, f64::NEG_INFINITY);
    let (mut within, mut above, mut below) = (0usize, 0usize, 0usize);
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

    let half_span = (tol * 3.0).max(p95_abs).max(0.01);
    let bins = DIFF_HISTOGRAM_BINS;
    let bin_w = (2.0 * half_span) / bins as f64;
    let bin_edges: Vec<f64> = (0..=bins).map(|i| -half_span + i as f64 * bin_w).collect();
    let mut counts = vec![0usize; bins];
    for &v in &vals {
        let bi =
            (((v + half_span) / bin_w).floor() as isize).clamp(0, (bins - 1) as isize) as usize;
        counts[bi] += 1;
    }

    let mut element_stats: Vec<MeshElementDiffStats> = by_elem
        .into_iter()
        .map(|(eidx, (mut ev, worst_signed_m, worst_point_world))| {
            let meta = mesh.elements.get(eidx as usize);
            let cnt = ev.len();
            let oot = ev.iter().filter(|v| v.abs() > tol).count();
            let emean = ev.iter().sum::<f64>() / cnt as f64;
            let ermse = (ev.iter().map(|v| v * v).sum::<f64>() / cnt as f64).sqrt();
            ev.sort_by(|a, b| a.total_cmp(b));
            let ep50 = ev[cnt / 2];
            let mut ea: Vec<f64> = ev.iter().map(|v| v.abs()).collect();
            ea.sort_by(|a, b| a.total_cmp(b));
            let ep95 = ea[((cnt as f64 * 0.95) as usize).min(cnt - 1)];
            let max_abs = *ea.last().unwrap_or(&0.0);
            MeshElementDiffStats {
                element_idx: eidx,
                guid: meta.and_then(|m| m.guid.clone()),
                name: meta.map(|m| m.name.clone()).unwrap_or_default(),
                ifc_type: meta.and_then(|m| m.ifc_type.clone()),
                point_count: cnt,
                out_of_tolerance_count: oot,
                out_of_tolerance_pct: (oot as f64 / cnt as f64) * 100.0,
                mean: emean,
                p50: ep50,
                p95_abs: ep95,
                rmse: ermse,
                max_abs,
                worst_signed_m,
                worst_point_world,
            }
        })
        .collect();
    element_stats.sort_by(|a, b| b.max_abs.total_cmp(&a.max_abs));

    let mut qa_flags = Vec::new();
    if params.generate_qa_flags && params.max_qa_flags > 0 {
        for (i, es) in element_stats
            .iter()
            .filter(|e| e.out_of_tolerance_count > 0)
            .take(params.max_qa_flags)
            .enumerate()
        {
            let guid_tag = es.guid.as_deref().unwrap_or("no-guid");
            let pos_local = [
                (es.worst_point_world[0] - cloud.origin_world.x) as f32,
                (es.worst_point_world[1] - cloud.origin_world.y) as f32,
                (es.worst_point_world[2] - cloud.origin_world.z) as f32,
            ];
            qa_flags.push(QaFlag {
                id: format!("MDIFF-{:03}", i + 1),
                layer: "MESH_DIFF_OUT_OF_TOL".into(),
                reason: format!(
                    "{} [{}] worst {:+.3}m (P95 {:.3}m, {:.1}% out-of-tol)",
                    es.name, guid_tag, es.worst_signed_m, es.p95_abs, es.out_of_tolerance_pct
                ),
                confidence: 0.9,
                pos_local,
                polyline_local: Vec::new(),
                status: QaStatus::Pending,
            });
        }
    }

    Ok(MeshDiffResult {
        summary: MeshDiffSummary {
            mesh_name: mesh.name.clone(),
            mesh_format: mesh.source_format.clone(),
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
            max_distance: max_d,
            within_tolerance_count: within,
            within_tolerance_pct: (within as f64 / matched as f64) * 100.0,
            above_tolerance_count: above,
            below_tolerance_count: below,
            histogram: DiffHistogram { bin_edges, counts },
            element_stats,
            mesh_warnings: mesh.warnings.clone(),
        },
        per_point_signed,
        per_point_abs,
        per_point_element_idx,
        qa_flags,
    })
}

/// Attach Cloud-to-Mesh deviation outputs as lossless `ScalarField`s without mutating
/// `PointCloud::points` RGB channels.
///
/// Inserts:
/// - `"mesh_diff_signed"` (`F32`, unit `"m"`, unmatched = `NaN`)
/// - `"mesh_diff_abs"` (`F32`, unit `"m"`, unmatched = `NaN`)
/// - `"mesh_diff_element_idx"` (`U32`, unmatched `u32::MAX` masked via `valid_mask` bitset)
///
/// Sets `cloud.active_scalar_field = Some("mesh_diff_signed")`.
pub fn attach_mesh_diff_scalar_fields(cloud: &mut PointCloud, res: &MeshDiffResult) -> Result<()> {
    let n = cloud.points.len();
    if res.per_point_signed.len() != n {
        return Err(PccError::InvalidData(format!(
            "mesh_diff_signed len {} != cloud point count {n}",
            res.per_point_signed.len()
        )));
    }
    if res.per_point_abs.len() != n {
        return Err(PccError::InvalidData(format!(
            "mesh_diff_abs len {} != cloud point count {n}",
            res.per_point_abs.len()
        )));
    }
    if res.per_point_element_idx.len() != n {
        return Err(PccError::InvalidData(format!(
            "mesh_diff_element_idx len {} != cloud point count {n}",
            res.per_point_element_idx.len()
        )));
    }

    let signed_sf = ScalarField::new(
        "mesh_diff_signed",
        ScalarValues::F32(Arc::new(res.per_point_signed.clone())),
        None,
        None,
        None,
        Some("m".into()),
    )?;
    let abs_sf = ScalarField::new(
        "mesh_diff_abs",
        ScalarValues::F32(Arc::new(res.per_point_abs.clone())),
        None,
        None,
        None,
        Some("m".into()),
    )?;

    let mut elem_vals = Vec::with_capacity(n);
    let mut valid_bits = vec![0u8; n.div_ceil(8)];
    let mut any_unmatched = false;
    for (i, &eidx) in res.per_point_element_idx.iter().enumerate() {
        if eidx == u32::MAX {
            elem_vals.push(0);
            any_unmatched = true;
        } else {
            elem_vals.push(eidx);
            set_valid_bit(&mut valid_bits, i, true);
        }
    }
    let elem_sf = ScalarField::new(
        "mesh_diff_element_idx",
        ScalarValues::U32(Arc::new(elem_vals)),
        any_unmatched.then(|| Arc::new(valid_bits)),
        None,
        None,
        None,
    )?;

    cloud
        .scalar_fields
        .insert("mesh_diff_signed".into(), signed_sf);
    cloud.scalar_fields.insert("mesh_diff_abs".into(), abs_sf);
    cloud
        .scalar_fields
        .insert("mesh_diff_element_idx".into(), elem_sf);
    cloud.active_scalar_field = Some("mesh_diff_signed".into());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::MeshElementMeta;
    use crate::{CloudBounds, CloudPointGpu, CrsInfo};
    use std::sync::Arc;

    #[test]
    fn cloud_to_mesh_diff_attributes_element_guid_and_flags_outliers() {
        let mesh = ReferenceMesh {
            name: "slab".into(),
            source_format: "test".into(),
            origin_world: DVec3::new(1000.0, 2000.0, 50.0),
            vertices: vec![
                [0.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
                [4.0, 4.0, 0.0],
                [0.0, 4.0, 0.0],
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
            element_idx: vec![0, 0],
            elements: vec![MeshElementMeta {
                guid: Some("3AbCdEfGhIjKlMnOpQrStU".into()),
                name: "Slab-A".into(),
                ifc_type: Some("IfcSlab".into()),
            }],
            warnings: Vec::new(),
        };
        let pts = vec![
            CloudPointGpu::new([1.0, 1.0, 0.01], 0.5, [255, 255, 255, 255], 0),
            CloudPointGpu::new([2.0, 2.0, 0.12], 0.5, [255, 255, 255, 255], 0),
            CloudPointGpu::new([3.0, 1.5, -0.02], 0.5, [255, 255, 255, 255], 0),
        ];
        let cloud = PointCloud {
            id: 1,
            source_path: None,
            input_sha256: None,
            name: "scan".into(),
            is_demo: false,
            origin_world: DVec3::new(1000.0, 2000.0, 50.0),
            bounds: CloudBounds {
                min_world: [1000.0, 2000.0, 49.0],
                max_world: [1004.0, 2004.0, 51.0],
                min_local: [0.0, 0.0, -1.0],
                max_local: [4.0, 4.0, 1.0],
            },
            crs: CrsInfo::default(),
            has_rgb: true,
            has_classifications: false,
            points: Arc::from(pts),
            registration: None,
            scalar_fields: Default::default(),
            active_scalar_field: None,
            opaque_extra_bytes: None,
            las_roundtrip: None,
        };
        let res = compute_cloud_to_mesh_diff(
            &cloud,
            &mesh,
            &MeshDiffParams {
                tolerance: 0.05,
                max_distance: 2.0,
                ..Default::default()
            },
        )
        .expect("diff");
        assert_eq!(res.summary.matched_count, 3);
        assert_eq!(res.summary.above_tolerance_count, 1);
        assert_eq!(res.summary.within_tolerance_count, 2);
        assert!((res.per_point_signed[1] - 0.12).abs() < 1e-5);
        assert_eq!(res.per_point_element_idx, vec![0, 0, 0]);
        assert_eq!(res.qa_flags.len(), 1);
        assert!(res.qa_flags[0].reason.contains("3AbCdEfGhIjKlMnOpQrStU"));
        assert_eq!(
            res.summary.element_stats[0].guid.as_deref(),
            Some("3AbCdEfGhIjKlMnOpQrStU")
        );
    }

    #[test]
    fn attach_mesh_diff_scalar_fields_is_lossless_and_non_mutating() {
        let mut cloud = PointCloud {
            id: 2,
            source_path: None,
            input_sha256: None,
            name: "scan".into(),
            is_demo: false,
            origin_world: DVec3::ZERO,
            bounds: CloudBounds {
                min_world: [0.0, 0.0, 0.0],
                max_world: [2.0, 0.0, 1.0],
                min_local: [0.0, 0.0, 0.0],
                max_local: [2.0, 0.0, 1.0],
            },
            crs: CrsInfo::default(),
            has_rgb: true,
            has_classifications: false,
            points: Arc::new(vec![
                CloudPointGpu::new([0.0, 0.0, 0.0], 0.5, [11, 22, 33, 255], 2),
                CloudPointGpu::new([1.0, 0.0, 0.0], 0.5, [44, 55, 66, 255], 2),
                CloudPointGpu::new([2.0, 0.0, 0.0], 0.5, [77, 88, 99, 255], 2),
            ]),
            registration: None,
            scalar_fields: Default::default(),
            active_scalar_field: None,
            opaque_extra_bytes: None,
            las_roundtrip: None,
        };
        let orig_rgba: Vec<[u8; 4]> = cloud.points.iter().map(|p| p.rgba).collect();
        let res = MeshDiffResult {
            summary: MeshDiffSummary {
                mesh_name: "m".into(),
                mesh_format: "obj".into(),
                evaluated_count: 3,
                matched_count: 2,
                unmatched_count: 1,
                mean: 0.0,
                std_dev: 0.0,
                rmse: 0.0,
                min: -0.05,
                max: 0.12,
                p50: 0.0,
                p95_abs: 0.12,
                tolerance: 0.05,
                max_distance: 2.0,
                within_tolerance_count: 1,
                within_tolerance_pct: 50.0,
                above_tolerance_count: 1,
                below_tolerance_count: 0,
                histogram: DiffHistogram {
                    bin_edges: vec![-0.1, 0.1],
                    counts: vec![2],
                },
                element_stats: Vec::new(),
                mesh_warnings: Vec::new(),
            },
            per_point_signed: vec![-0.05, 0.12, f32::NAN],
            per_point_abs: vec![0.05, 0.12, f32::NAN],
            per_point_element_idx: vec![0, 3, u32::MAX],
            qa_flags: Vec::new(),
        };

        attach_mesh_diff_scalar_fields(&mut cloud, &res).expect("attach");
        let after_rgba: Vec<[u8; 4]> = cloud.points.iter().map(|p| p.rgba).collect();
        assert_eq!(after_rgba, orig_rgba);
        assert_eq!(
            cloud.active_scalar_field.as_deref(),
            Some("mesh_diff_signed")
        );

        let sf_s = &cloud.scalar_fields["mesh_diff_signed"];
        assert!(matches!(sf_s.values, ScalarValues::F32(_)));
        assert_eq!(sf_s.unit.as_deref(), Some("m"));
        assert!((sf_s.physical_value(1).unwrap() - 0.12).abs() < 1e-6);
        assert_eq!(sf_s.physical_value(2), None);
        assert_eq!(sf_s.encode_aux_u32()[2], crate::SCALAR_NODATA_U32);

        let sf_a = &cloud.scalar_fields["mesh_diff_abs"];
        assert!(matches!(sf_a.values, ScalarValues::F32(_)));
        assert_eq!(sf_a.unit.as_deref(), Some("m"));
        assert_eq!(sf_a.physical_value(2), None);
        assert_eq!(sf_a.encode_aux_u32()[2], crate::SCALAR_NODATA_U32);

        let sf_e = &cloud.scalar_fields["mesh_diff_element_idx"];
        assert!(matches!(sf_e.values, ScalarValues::U32(_)));
        assert_eq!(sf_e.unit, None);
        assert_eq!(sf_e.physical_value(0), Some(0.0));
        assert_eq!(sf_e.physical_value(1), Some(3.0));
        assert_eq!(sf_e.physical_value(2), None);
        assert_eq!(sf_e.encode_aux_u32()[2], crate::SCALAR_NODATA_U32);
        assert_eq!(sf_e.valid_count, 2);

        let mut bad = res;
        bad.per_point_element_idx.pop();
        assert!(attach_mesh_diff_scalar_fields(&mut cloud, &bad).is_err());
    }
}
