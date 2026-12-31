//! Point-pair Helmert preview, CSV write, 4x4 export, and optional yaw-only lock.
//!
//! Full 3D rigid / 7-parameter solves reuse [`solve_helmert_3d`]. This module adds the
//! GUI pair-picking helpers without duplicating Kabsch/Umeyama.

use crate::align::{
    apply_rigid_transform_to_cloud, mat3_mul_vec, now_utc_iso, parse_correspondences_csv_with_min,
    solve_helmert_3d, AlignmentReport, ControlCorrespondence, ControlPointResidual,
    RegistrationProvenance, RigidTransform3d,
};
use crate::{PccError, PointCloud, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Options for a Helmert / rigid solve used by CSV registration and on-screen pair picking.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HelmertOptions {
    /// When true, solve a 7-parameter similarity (uniform scale). When false, scale stays 1.
    pub allow_scale: bool,
    /// When true, rotation is locked to yaw about +Z (level scans). Translation stays 3D.
    pub lock_z_rotation: bool,
}

/// Live Helmert preview: transform plus per-pair residuals, without mutating a cloud.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HelmertPreview {
    pub transform: RigidTransform3d,
    pub before_rmse: f64,
    pub after_rmse: f64,
    pub residuals: Vec<ControlPointResidual>,
}

/// Solve Helmert / rigid registration, optionally locking rotation to yaw about +Z.
pub fn solve_helmert_3d_with_options(
    correspondences: &[([f64; 3], [f64; 3])],
    options: HelmertOptions,
) -> Result<(RigidTransform3d, f64, f64)> {
    if options.lock_z_rotation {
        solve_helmert_yaw_locked(correspondences, options.allow_scale)
    } else {
        solve_helmert_3d(correspondences, options.allow_scale)
    }
}

/// Preview Helmert residuals for labeled pairs without applying the transform.
pub fn preview_helmert_pairs(
    correspondences: &[ControlCorrespondence],
    options: HelmertOptions,
) -> Result<HelmertPreview> {
    let pairs: Vec<([f64; 3], [f64; 3])> =
        correspondences.iter().map(|(_, s, t)| (*s, *t)).collect();
    let (transform, before_rmse, after_rmse) = solve_helmert_3d_with_options(&pairs, options)?;
    let residuals = correspondences
        .iter()
        .map(|(id, s, t)| {
            let p = transform.transform_point_world(*s);
            let r = [p[0] - t[0], p[1] - t[1], p[2] - t[2]];
            ControlPointResidual {
                id: id.clone(),
                source_world: p,
                target_world: *t,
                residual_xyz: r,
                dist_3d: (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt(),
            }
        })
        .collect();
    Ok(HelmertPreview {
        transform,
        before_rmse,
        after_rmse,
        residuals,
    })
}

/// Apply a Helmert / rigid transform from labeled pairs, honoring scale and yaw-lock options.
pub fn align_cloud_helmert_with_options(
    cloud: &mut PointCloud,
    correspondences: &[ControlCorrespondence],
    options: HelmertOptions,
    reference_file: Option<String>,
    reference_sha256: Option<String>,
) -> Result<AlignmentReport> {
    let preview = preview_helmert_pairs(correspondences, options)?;
    apply_rigid_transform_to_cloud(cloud, &preview.transform)?;
    let method = match (options.lock_z_rotation, options.allow_scale) {
        (true, true) => "helmert_yaw_scale",
        (true, false) => "rigid_yaw_locked",
        (false, true) => "helmert_7param",
        (false, false) => "rigid_3d_6param",
    };
    let prov = RegistrationProvenance {
        method: method.into(),
        transform: preview.transform,
        dz_shift: None,
        before_rmse: preview.before_rmse,
        after_rmse: preview.after_rmse,
        before_rmse_z: None,
        after_rmse_z: None,
        control_count: correspondences.len(),
        reference_file,
        reference_sha256,
        affine_matrix4x4: None,
        prior_registration: None,
        worst_case_f32_error_m: None,
        input_tiles: None,
        applied_at_utc: now_utc_iso(),
    };
    cloud.registration = Some(prov.clone());
    Ok(AlignmentReport {
        provenance: prov,
        iterations: 1,
        converged: true,
        inlier_count: correspondences.len(),
        per_point_residuals: preview.residuals,
    })
}

/// Convert a similarity transform into a row-major 4x4 affine matrix.
///
/// `p_out = M * [p_in, 1]`, matching [`RigidTransform3d::transform_point_world`].
pub fn rigid_transform_to_matrix4x4(transform: &RigidTransform3d) -> [[f64; 4]; 4] {
    let r = &transform.rotation;
    let s = transform.scale;
    let pivot = transform.pivot_world;
    let rp = mat3_mul_vec(*r, pivot);
    let tx = transform.translation[0] + pivot[0] - s * rp[0];
    let ty = transform.translation[1] + pivot[1] - s * rp[1];
    let tz = transform.translation[2] + pivot[2] - s * rp[2];
    [
        [s * r[0][0], s * r[0][1], s * r[0][2], tx],
        [s * r[1][0], s * r[1][1], s * r[1][2], ty],
        [s * r[2][0], s * r[2][1], s * r[2][2], tz],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// Write correspondences in the same CSV layout the CLI `--correspondences` flag reads.
pub fn write_correspondences_csv(path: &Path, rows: &[ControlCorrespondence]) -> Result<()> {
    if rows.is_empty() {
        return Err(PccError::InvalidData(
            "Cannot write an empty correspondences CSV".into(),
        ));
    }
    let mut out = String::from("id,src_x,src_y,src_z,dst_x,dst_y,dst_z\n");
    for (id, src, dst) in rows {
        if id.trim().is_empty() || id.contains(',') {
            return Err(PccError::InvalidData(
                "Correspondence ids must be non-empty and must not contain commas".into(),
            ));
        }
        if !src.iter().all(|v| v.is_finite()) || !dst.iter().all(|v| v.is_finite()) {
            return Err(PccError::InvalidData(
                "Correspondence coordinates must be finite".into(),
            ));
        }
        out.push_str(&format!(
            "{},{:.9},{:.9},{:.9},{:.9},{:.9},{:.9}\n",
            id, src[0], src[1], src[2], dst[0], dst[1], dst[2]
        ));
    }
    std::fs::write(path, out)?;
    Ok(())
}

/// Load a correspondences CSV for GUI pair picking (1 or more rows allowed).
pub fn load_correspondences_csv_pairs(path: &Path) -> Result<Vec<ControlCorrespondence>> {
    parse_correspondences_csv_with_min(path, 1)
}

/// Write a 4x4 row-major transform matrix as plain text.
pub fn write_transform_matrix4x4(path: &Path, matrix: &[[f64; 4]; 4]) -> Result<()> {
    let mut out = String::from("# PointCloudCraft 4x4 transform, row-major\n");
    for row in matrix {
        out.push_str(&format!(
            "{:.12} {:.12} {:.12} {:.12}\n",
            row[0], row[1], row[2], row[3]
        ));
    }
    std::fs::write(path, out)?;
    Ok(())
}

fn solve_helmert_yaw_locked(
    correspondences: &[([f64; 3], [f64; 3])],
    allow_scale: bool,
) -> Result<(RigidTransform3d, f64, f64)> {
    let n = correspondences.len();
    if n < 3 {
        return Err(PccError::InvalidData(
            "3D Helmert registration requires at least 3 non-collinear control correspondences"
                .into(),
        ));
    }
    let mut src_mean = [0.0; 3];
    let mut dst_mean = [0.0; 3];
    for (s, t) in correspondences {
        if !s.iter().all(|v| v.is_finite()) || !t.iter().all(|v| v.is_finite()) {
            return Err(PccError::InvalidData(
                "Correspondence coordinates must be finite".into(),
            ));
        }
        for i in 0..3 {
            src_mean[i] += s[i];
            dst_mean[i] += t[i];
        }
    }
    let nf = n as f64;
    for i in 0..3 {
        src_mean[i] /= nf;
        dst_mean[i] /= nf;
    }

    let mut before_sq = 0.0;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    let mut src_var_xy = 0.0;
    let mut src_var = 0.0;
    let mut centered = Vec::with_capacity(n);
    for (s, t) in correspondences {
        let ds = [s[0] - src_mean[0], s[1] - src_mean[1], s[2] - src_mean[2]];
        let dt = [t[0] - dst_mean[0], t[1] - dst_mean[1], t[2] - dst_mean[2]];
        let ex = t[0] - s[0];
        let ey = t[1] - s[1];
        let ez = t[2] - s[2];
        before_sq += ex * ex + ey * ey + ez * ez;
        sxx += ds[0] * dt[0] + ds[1] * dt[1];
        sxy += ds[0] * dt[1] - ds[1] * dt[0];
        src_var_xy += ds[0] * ds[0] + ds[1] * ds[1];
        src_var += ds[0] * ds[0] + ds[1] * ds[1] + ds[2] * ds[2];
        centered.push((ds, dt));
    }
    if src_var_xy < 1e-12 || src_var < 1e-12 {
        return Err(PccError::InvalidData(
            "Source control points are coincident / degenerate".into(),
        ));
    }

    let yaw = sxy.atan2(sxx);
    let (sy, cy) = yaw.sin_cos();
    let rot = [[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]];

    let scale = if allow_scale {
        let mut num = 0.0;
        for (ds, dt) in &centered {
            let rs = mat3_mul_vec(rot, *ds);
            num += dt[0] * rs[0] + dt[1] * rs[1] + dt[2] * rs[2];
        }
        let s = num / src_var;
        if !s.is_finite() || s <= 0.0 {
            return Err(PccError::InvalidData(
                "Helmert scale factor became non-positive".into(),
            ));
        }
        s
    } else {
        1.0
    };

    let transform = RigidTransform3d {
        rotation: rot,
        translation: [
            dst_mean[0] - src_mean[0],
            dst_mean[1] - src_mean[1],
            dst_mean[2] - src_mean[2],
        ],
        scale,
        pivot_world: src_mean,
    };

    let mut after_sq = 0.0;
    for (s, t) in correspondences {
        let p = transform.transform_point_world(*s);
        let ex = t[0] - p[0];
        let ey = t[1] - p[1];
        let ez = t[2] - p[2];
        after_sq += ex * ex + ey * ey + ez * ez;
    }

    Ok((transform, (before_sq / nf).sqrt(), (after_sq / nf).sqrt()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::parse_correspondences_csv;

    fn yaw_pairs(yaw_deg: f64, scale: f64, t: [f64; 3]) -> Vec<ControlCorrespondence> {
        let yaw = yaw_deg.to_radians();
        let (s, c) = yaw.sin_cos();
        let src = [
            [500_000.0, 5_200_000.0, 600.0],
            [500_050.0, 5_200_000.0, 602.0],
            [500_000.0, 5_200_040.0, 599.0],
            [500_050.0, 5_200_040.0, 604.0],
        ];
        src.iter()
            .enumerate()
            .map(|(i, p)| {
                let lx = p[0] - 500_000.0;
                let ly = p[1] - 5_200_000.0;
                let lz = p[2] - 600.0;
                let tx = 500_000.0 + scale * (c * lx - s * ly) + t[0];
                let ty = 5_200_000.0 + scale * (s * lx + c * ly) + t[1];
                let tz = 600.0 + scale * lz + t[2];
                (format!("P{}", i + 1), *p, [tx, ty, tz])
            })
            .collect()
    }

    #[test]
    fn preview_reuses_helmert_and_reports_live_rms() {
        let rows = yaw_pairs(27.5, 1.0004, [12.3, -4.7, 0.85]);
        let preview = preview_helmert_pairs(
            &rows,
            HelmertOptions {
                allow_scale: true,
                lock_z_rotation: false,
            },
        )
        .unwrap();
        assert!(preview.before_rmse > 10.0);
        assert!(preview.after_rmse < 1e-9);
        assert_eq!(preview.residuals.len(), 4);
        assert!(preview.residuals.iter().all(|r| r.dist_3d < 1e-8));
        assert!((preview.transform.scale - 1.0004).abs() < 1e-9);
    }

    #[test]
    fn yaw_lock_recovers_heading_and_fixed_scale() {
        let rows = yaw_pairs(18.0, 1.0, [3.0, -1.5, 0.4]);
        let preview = preview_helmert_pairs(
            &rows,
            HelmertOptions {
                allow_scale: false,
                lock_z_rotation: true,
            },
        )
        .unwrap();
        assert!(preview.after_rmse < 1e-9, "rmse {}", preview.after_rmse);
        assert!((preview.transform.scale - 1.0).abs() < 1e-12);
        let r = preview.transform.rotation;
        assert!(r[0][2].abs() < 1e-12 && r[1][2].abs() < 1e-12);
        assert!(r[2][0].abs() < 1e-12 && r[2][1].abs() < 1e-12);
        assert!((r[2][2] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn csv_round_trip_matches_cli_correspondences_layout() {
        let rows = yaw_pairs(5.0, 1.0, [1.0, 2.0, 3.0]);
        let dir = std::env::temp_dir().join(format!(
            "pcc_pair_csv_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("pairs.csv");
        write_correspondences_csv(&path, &rows).unwrap();
        let loaded = parse_correspondences_csv(&path).unwrap();
        assert_eq!(loaded.len(), rows.len());
        for (a, b) in loaded.iter().zip(rows.iter()) {
            assert_eq!(a.0, b.0);
            for i in 0..3 {
                assert!((a.1[i] - b.1[i]).abs() < 1e-8);
                assert!((a.2[i] - b.2[i]).abs() < 1e-8);
            }
        }
        let short = load_correspondences_csv_pairs(&path).unwrap();
        assert_eq!(short.len(), 4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn matrix4x4_matches_transform_point_world() {
        let rows = yaw_pairs(12.0, 1.01, [4.0, -2.0, 0.5]);
        let preview = preview_helmert_pairs(
            &rows,
            HelmertOptions {
                allow_scale: true,
                lock_z_rotation: false,
            },
        )
        .unwrap();
        let m = rigid_transform_to_matrix4x4(&preview.transform);
        for (_, src, _) in &rows {
            let expect = preview.transform.transform_point_world(*src);
            let got = [
                m[0][0] * src[0] + m[0][1] * src[1] + m[0][2] * src[2] + m[0][3],
                m[1][0] * src[0] + m[1][1] * src[1] + m[1][2] * src[2] + m[1][3],
                m[2][0] * src[0] + m[2][1] * src[1] + m[2][2] * src[2] + m[2][3],
            ];
            for i in 0..3 {
                assert!((got[i] - expect[i]).abs() < 1e-8);
            }
        }
        let dir = std::env::temp_dir().join(format!("pcc_pair_m4_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("transform_4x4.txt");
        write_transform_matrix4x4(&path, &m).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("# PointCloudCraft 4x4 transform, row-major"));
        assert_eq!(text.lines().filter(|l| !l.starts_with('#')).count(), 4);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
