//! Pure-Rust datum shift, 3D Helmert control registration, and point-to-plane ICP alignment.
//!
//! All registration math computes in full `f64` world space (centered on a pivot to prevent
//! State Plane / UTM cancellation). `PointCloud::points` ordering is never mutated.

pub use crate::align_icp::{align_icp_point_to_plane, IcpParams};
use crate::{
    evaluate_gcps_with_tolerance, format_utc_timestamp, GcpPoint, PccError, PointCloud, Result,
};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// 3D similarity / rigid transform applied around `pivot_world` in full `f64` world coordinates:
/// `p_out = pivot_world + scale * R * (p_in - pivot_world) + translation`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RigidTransform3d {
    pub rotation: [[f64; 3]; 3],
    pub translation: [f64; 3],
    pub scale: f64,
    pub pivot_world: [f64; 3],
}

impl RigidTransform3d {
    pub fn identity() -> Self {
        Self {
            rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            translation: [0.0, 0.0, 0.0],
            scale: 1.0,
            pivot_world: [0.0, 0.0, 0.0],
        }
    }

    pub fn vertical_shift(dz: f64) -> Self {
        Self {
            rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            translation: [0.0, 0.0, dz],
            scale: 1.0,
            pivot_world: [0.0, 0.0, 0.0],
        }
    }

    #[inline]
    pub fn transform_point_world(&self, p: [f64; 3]) -> [f64; 3] {
        let vx = p[0] - self.pivot_world[0];
        let vy = p[1] - self.pivot_world[1];
        let vz = p[2] - self.pivot_world[2];
        let r = &self.rotation;
        let s = self.scale;
        [
            self.pivot_world[0]
                + s * (r[0][0] * vx + r[0][1] * vy + r[0][2] * vz)
                + self.translation[0],
            self.pivot_world[1]
                + s * (r[1][0] * vx + r[1][1] * vy + r[1][2] * vz)
                + self.translation[1],
            self.pivot_world[2]
                + s * (r[2][0] * vx + r[2][1] * vy + r[2][2] * vz)
                + self.translation[2],
        ]
    }
}

/// Transform provenance recorded on `PointCloud` and persisted into every `receipt.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegistrationProvenance {
    pub method: String,
    pub transform: RigidTransform3d,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dz_shift: Option<f64>,
    pub before_rmse: f64,
    pub after_rmse: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before_rmse_z: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after_rmse_z: Option<f64>,
    pub control_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub affine_matrix4x4: Option<[[f64; 4]; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prior_registration: Option<Box<RegistrationProvenance>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_case_f32_error_m: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_tiles: Option<Vec<crate::ReceiptTileInput>>,
    pub applied_at_utc: String,
}

/// Residual error for a single control-point correspondence after registration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlPointResidual {
    pub id: String,
    pub source_world: [f64; 3],
    pub target_world: [f64; 3],
    pub residual_xyz: [f64; 3],
    pub dist_3d: f64,
}

/// Complete report returned by datum shift, Helmert registration, or ICP alignment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlignmentReport {
    pub provenance: RegistrationProvenance,
    pub iterations: usize,
    pub converged: bool,
    pub inlier_count: usize,
    pub per_point_residuals: Vec<ControlPointResidual>,
}

pub(crate) fn now_utc_iso() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format_utc_timestamp(secs)
}

#[inline]
pub(crate) fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

#[inline]
fn mat3_transpose(a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

#[inline]
pub(crate) fn mat3_mul_vec(a: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

#[inline]
fn mat3_det(a: [[f64; 3]; 3]) -> f64 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}

/// Cyclic Jacobi eigendecomposition for a real symmetric 3×3 matrix.
/// Returns `(eigenvalues, eigenvectors_as_columns)` sorted in ascending eigenvalue order.
#[allow(clippy::needless_range_loop)]
pub(crate) fn jacobi_eigen_3x3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..64 {
        let mut max_off = 0.0_f64;
        let mut p = 0usize;
        let mut q = 1usize;
        for &(i, j) in &[(0, 1), (0, 2), (1, 2)] {
            let val = a[i][j].abs();
            if val > max_off {
                max_off = val;
                p = i;
                q = j;
            }
        }
        if max_off < 1e-15 {
            break;
        }
        let diff = a[q][q] - a[p][p];
        let t = if diff.abs() < 1e-30 {
            1.0
        } else {
            let phi = diff / (2.0 * a[p][q]);
            let sign = if phi >= 0.0 { 1.0 } else { -1.0 };
            sign / (phi.abs() + (phi * phi + 1.0).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for k in 0..3 {
            if k != p && k != q {
                let akp = a[k][p];
                let akq = a[k][q];
                a[k][p] = c * akp - s * akq;
                a[p][k] = a[k][p];
                a[k][q] = s * akp + c * akq;
                a[q][k] = a[k][q];
            }
        }
        for row in &mut v {
            let vp = row[p];
            let vq = row[q];
            row[p] = c * vp - s * vq;
            row[q] = s * vp + c * vq;
        }
    }

    let mut evals = [a[0][0], a[1][1], a[2][2]];
    let mut order = [0usize, 1, 2];
    order.sort_by(|&i, &j| evals[i].total_cmp(&evals[j]));
    evals = [evals[order[0]], evals[order[1]], evals[order[2]]];
    let mut vecs = [[0.0; 3]; 3];
    for col in 0..3 {
        let src = order[col];
        for row in 0..3 {
            vecs[row][col] = v[row][src];
        }
    }
    (evals, vecs)
}

/// Solve `A x = b` for a 6×6 system using Gaussian elimination with partial pivoting.
#[allow(clippy::needless_range_loop)]
pub(crate) fn solve_linear_6x6(mut a: [[f64; 6]; 6], mut b: [f64; 6]) -> Option<[f64; 6]> {
    for col in 0..6 {
        let mut pivot_row = col;
        let mut max_val = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > max_val {
                max_val = v;
                pivot_row = r;
            }
        }
        if max_val < 1e-12 || !max_val.is_finite() {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let diag = a[col][col];
        for r in (col + 1)..6 {
            let f = a[r][col] / diag;
            a[r][col] = 0.0;
            for c in (col + 1)..6 {
                let v = a[col][c];
                a[r][c] -= f * v;
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0; 6];
    for r in (0..6).rev() {
        let mut s = b[r];
        for c in (r + 1)..6 {
            s -= a[r][c] * x[c];
        }
        x[r] = s / a[r][r];
        if !x[r].is_finite() {
            return None;
        }
    }
    Some(x)
}

/// Exact Rodrigues rotation matrix for axis-angle vector `omega` (radians).
pub(crate) fn rodrigues(omega: [f64; 3]) -> [[f64; 3]; 3] {
    let theta = (omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2]).sqrt();
    if theta < 1e-12 {
        return [
            [1.0, -omega[2], omega[1]],
            [omega[2], 1.0, -omega[0]],
            [-omega[1], omega[0], 1.0],
        ];
    }
    let (kx, ky, kz) = (omega[0] / theta, omega[1] / theta, omega[2] / theta);
    let s = theta.sin();
    let c = theta.cos();
    let v = 1.0 - c;
    [
        [c + kx * kx * v, kx * ky * v - kz * s, kx * kz * v + ky * s],
        [ky * kx * v + kz * s, c + ky * ky * v, ky * kz * v - kx * s],
        [kz * kx * v - ky * s, kz * ky * v + kx * s, c + kz * kz * v],
    ]
}

/// Apply an exact `f64` vertical datum shift (`origin_world.z += dz_shift`) in O(1) time.
///
/// Sign convention matches `gcp.rs`: `dz = cloud_z - gcp_z`, so passing `dz_shift = -mean_dz`
/// removes vertical bias cleanly without mutating point order or GPU vertex buffers.
pub fn apply_vertical_bias_to_cloud(
    cloud: &mut PointCloud,
    dz_shift: f64,
    gcp_points: Option<&[GcpPoint]>,
    search_radius: f64,
    class_mask: u32,
    tolerance: f64,
) -> Result<AlignmentReport> {
    if !dz_shift.is_finite() {
        return Err(PccError::InvalidData(
            "Vertical shift dz must be a finite number".into(),
        ));
    }
    let (before_rmse_z, control_count) = match gcp_points {
        Some(pts) if !pts.is_empty() => {
            let r = evaluate_gcps_with_tolerance(cloud, pts, search_radius, class_mask, tolerance);
            (Some(r.summary.rmse_z), r.summary.matched)
        }
        _ => (None, 0),
    };

    cloud.origin_world.z += dz_shift;
    cloud.bounds.min_world[2] += dz_shift;
    cloud.bounds.max_world[2] += dz_shift;

    let (after_rmse_z, per_point_residuals) = match gcp_points {
        Some(pts) if !pts.is_empty() => {
            let r = evaluate_gcps_with_tolerance(cloud, pts, search_radius, class_mask, tolerance);
            let res_list = r
                .residuals
                .iter()
                .filter_map(|item| {
                    let cz = item.cloud_z?;
                    let dz = item.dz?;
                    Some(ControlPointResidual {
                        id: item.id.clone(),
                        source_world: [item.easting, item.northing, cz],
                        target_world: [item.easting, item.northing, item.gcp_z],
                        residual_xyz: [0.0, 0.0, dz],
                        dist_3d: dz.abs(),
                    })
                })
                .collect();
            (Some(r.summary.rmse_z), res_list)
        }
        _ => (None, Vec::new()),
    };

    let before = before_rmse_z.unwrap_or(dz_shift.abs());
    let after = after_rmse_z.unwrap_or(0.0);
    let prov = RegistrationProvenance {
        method: "vertical_datum_shift".into(),
        transform: RigidTransform3d::vertical_shift(dz_shift),
        dz_shift: Some(dz_shift),
        before_rmse: before,
        after_rmse: after,
        before_rmse_z,
        after_rmse_z,
        control_count,
        reference_file: None,
        reference_sha256: None,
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
        inlier_count: control_count,
        per_point_residuals,
    })
}

/// Solve 3D rigid (`allow_scale=false`) or 7-parameter Helmert similarity (`allow_scale=true`)
/// registration mapping `source -> target` using pure-Rust `f64` Kabsch/Umeyama SVD.
/// Returns `(transform, before_rmse_3d, after_rmse_3d)`.
pub fn solve_helmert_3d(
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
    let mut h = [[0.0; 3]; 3];
    let mut src_var = 0.0;
    for (s, t) in correspondences {
        let ds = [s[0] - src_mean[0], s[1] - src_mean[1], s[2] - src_mean[2]];
        let dt = [t[0] - dst_mean[0], t[1] - dst_mean[1], t[2] - dst_mean[2]];
        let ex = t[0] - s[0];
        let ey = t[1] - s[1];
        let ez = t[2] - s[2];
        before_sq += ex * ex + ey * ey + ez * ez;
        src_var += ds[0] * ds[0] + ds[1] * ds[1] + ds[2] * ds[2];
        for i in 0..3 {
            for j in 0..3 {
                h[i][j] += ds[i] * dt[j];
            }
        }
    }
    if src_var < 1e-12 {
        return Err(PccError::InvalidData(
            "Source control points are coincident / degenerate".into(),
        ));
    }

    // SVD of H = U * S * V^T via eigendecomposition of symmetric H^T H = V * S^2 * V^T.
    let ht = mat3_transpose(h);
    let hth = mat3_mul(ht, h);
    let (s2, v) = jacobi_eigen_3x3(hth);
    // Singular values sorted descending (jacobi returns ascending).
    let sigmas = [
        s2[2].max(0.0).sqrt(),
        s2[1].max(0.0).sqrt(),
        s2[0].max(0.0).sqrt(),
    ];
    let v_desc = [
        [v[0][2], v[0][1], v[0][0]],
        [v[1][2], v[1][1], v[1][0]],
        [v[2][2], v[2][1], v[2][0]],
    ];
    // Compute U columns for non-zero singular values, completing right-handed frame.
    let mut u_desc = [[0.0; 3]; 3];
    for col in 0..2 {
        let vc = [v_desc[0][col], v_desc[1][col], v_desc[2][col]];
        let hvc = mat3_mul_vec(h, vc);
        let len = (hvc[0] * hvc[0] + hvc[1] * hvc[1] + hvc[2] * hvc[2]).sqrt();
        if len > 1e-12 {
            for row in 0..3 {
                u_desc[row][col] = hvc[row] / len;
            }
        } else {
            return Err(PccError::InvalidData(
                "Control points are collinear or degenerate".into(),
            ));
        }
    }
    // Third column = u0 × u1 to guarantee proper orthonormal basis.
    u_desc[0][2] = u_desc[1][0] * u_desc[2][1] - u_desc[2][0] * u_desc[1][1];
    u_desc[1][2] = u_desc[2][0] * u_desc[0][1] - u_desc[0][0] * u_desc[2][1];
    u_desc[2][2] = u_desc[0][0] * u_desc[1][1] - u_desc[1][0] * u_desc[0][1];

    // Proper rotation R = V * U^T with det(R) = +1 (Umeyama sign correction on last column).
    let mut rot = mat3_mul(v_desc, mat3_transpose(u_desc));
    let mut s_sign = [1.0, 1.0, 1.0];
    if mat3_det(rot) < 0.0 {
        let mut v_fix = v_desc;
        for row in &mut v_fix {
            row[2] = -row[2];
        }
        rot = mat3_mul(v_fix, mat3_transpose(u_desc));
        s_sign[2] = -1.0;
    }

    let scale = if allow_scale {
        let trace_sd = sigmas[0] * s_sign[0] + sigmas[1] * s_sign[1] + sigmas[2] * s_sign[2];
        let s = trace_sd / src_var;
        if !s.is_finite() || s <= 0.0 {
            return Err(PccError::InvalidData(
                "Helmert scale factor became non-positive".into(),
            ));
        }
        s
    } else {
        1.0
    };

    let translation = [
        dst_mean[0] - src_mean[0],
        dst_mean[1] - src_mean[1],
        dst_mean[2] - src_mean[2],
    ];
    let transform = RigidTransform3d {
        rotation: rot,
        translation,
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

/// Apply a rigid or Helmert 3D transform to a `PointCloud` strictly in place (zero reordering).
///
/// Updates `origin_world` to the transformed pivot and transforms every local point in `f64`
/// before packing back into camera-relative `f32`, preserving sub-millimeter precision.
pub fn apply_rigid_transform_to_cloud(
    cloud: &mut PointCloud,
    transform: &RigidTransform3d,
) -> Result<()> {
    if !transform.scale.is_finite() || transform.scale <= 0.0 {
        return Err(PccError::InvalidData(
            "Transform scale must be finite and positive".into(),
        ));
    }
    let old_origin = cloud.origin_world;
    let new_origin = DVec3::from_array(transform.transform_point_world(old_origin.to_array()));

    let mut min_l = [f32::INFINITY; 3];
    let mut max_l = [f32::NEG_INFINITY; 3];
    let pts = Arc::make_mut(&mut cloud.points);
    for pt in pts.iter_mut() {
        let world = [
            old_origin.x + pt.pos[0] as f64,
            old_origin.y + pt.pos[1] as f64,
            old_origin.z + pt.pos[2] as f64,
        ];
        let tw = transform.transform_point_world(world);
        let local = [
            (tw[0] - new_origin.x) as f32,
            (tw[1] - new_origin.y) as f32,
            (tw[2] - new_origin.z) as f32,
        ];
        pt.pos = local;
        for i in 0..3 {
            if local[i].is_finite() {
                min_l[i] = min_l[i].min(local[i]);
                max_l[i] = max_l[i].max(local[i]);
            }
        }
    }
    if min_l[0].is_finite() {
        cloud.origin_world = new_origin;
        cloud.bounds.min_local = min_l;
        cloud.bounds.max_local = max_l;
        cloud.bounds.min_world = [
            new_origin.x + min_l[0] as f64,
            new_origin.y + min_l[1] as f64,
            new_origin.z + min_l[2] as f64,
        ];
        cloud.bounds.max_world = [
            new_origin.x + max_l[0] as f64,
            new_origin.y + max_l[1] as f64,
            new_origin.z + max_l[2] as f64,
        ];
    }
    Ok(())
}

/// Labeled 3D control-point correspondence `(id, source_world, target_world)`.
pub type ControlCorrespondence = (String, [f64; 3], [f64; 3]);

/// Parse control-point correspondences CSV (`id,src_x,src_y,src_z,dst_x,dst_y,dst_z`, optional header).
pub fn parse_correspondences_csv(path: &Path) -> Result<Vec<ControlCorrespondence>> {
    parse_correspondences_csv_with_min(path, 3)
}

/// Parse correspondences CSV, requiring at least `min_rows` valid control rows.
pub fn parse_correspondences_csv_with_min(
    path: &Path,
    min_rows: usize,
) -> Result<Vec<ControlCorrespondence>> {
    let raw = std::fs::read_to_string(path)?;
    parse_correspondences_csv_str(&raw, min_rows)
}

/// Parse correspondences CSV text, requiring at least `min_rows` valid control rows.
pub fn parse_correspondences_csv_str(
    raw: &str,
    min_rows: usize,
) -> Result<Vec<ControlCorrespondence>> {
    let mut out = Vec::new();
    for (line_idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        if cols.len() < 7 {
            if line_idx == 0 {
                continue;
            }
            return Err(PccError::InvalidData(format!(
                "Correspondences CSV line {} expected 7 columns (id,sx,sy,sz,tx,ty,tz)",
                line_idx + 1
            )));
        }
        let parsed: std::result::Result<Vec<f64>, _> =
            cols[1..7].iter().map(|s| s.parse::<f64>()).collect();
        match parsed {
            Ok(nums) if nums.iter().all(|v| v.is_finite()) => {
                out.push((
                    cols[0].to_string(),
                    [nums[0], nums[1], nums[2]],
                    [nums[3], nums[4], nums[5]],
                ));
            }
            _ if line_idx == 0 => continue, // header row
            _ => {
                return Err(PccError::InvalidData(format!(
                    "Invalid numeric values on correspondences CSV line {}",
                    line_idx + 1
                )));
            }
        }
    }
    if out.len() < min_rows {
        return Err(PccError::InvalidData(format!(
            "Correspondences CSV must contain at least {min_rows} valid control rows"
        )));
    }
    Ok(out)
}

/// Solve 3D Helmert / rigid registration from labeled correspondences and apply in place.
pub fn align_cloud_helmert(
    cloud: &mut PointCloud,
    correspondences: &[(String, [f64; 3], [f64; 3])],
    allow_scale: bool,
    reference_file: Option<String>,
    reference_sha256: Option<String>,
) -> Result<AlignmentReport> {
    let pairs: Vec<([f64; 3], [f64; 3])> =
        correspondences.iter().map(|(_, s, t)| (*s, *t)).collect();
    let (transform, before_rmse, after_rmse) = solve_helmert_3d(&pairs, allow_scale)?;
    apply_rigid_transform_to_cloud(cloud, &transform)?;
    let per_point_residuals = correspondences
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
    let prov = RegistrationProvenance {
        method: if allow_scale {
            "helmert_7param".into()
        } else {
            "rigid_3d_6param".into()
        },
        transform,
        dz_shift: None,
        before_rmse,
        after_rmse,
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
        per_point_residuals,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CloudBounds, CloudPointGpu, CrsInfo};

    fn make_plane_cloud(origin: DVec3, dz: f64, tilt_deg: f64) -> PointCloud {
        let mut pts = Vec::new();
        let rad = tilt_deg.to_radians();
        let (s, c) = rad.sin_cos();
        // L-shaped floor + vertical wall so all 6 DoF are strongly constrained.
        for ix in 0..20 {
            for iy in 0..20 {
                let x = ix as f64 * 0.4;
                let y = iy as f64 * 0.4;
                let z = 0.0;
                let rx = c * x - s * y;
                let ry = s * x + c * y;
                pts.push(CloudPointGpu::new(
                    [rx as f32, ry as f32, (z + dz) as f32],
                    0.5,
                    [120, 120, 120, 255],
                    2,
                ));
            }
        }
        // Vertical wall along y = 0
        for ix in 0..20 {
            for iz in 1..10 {
                let x = ix as f64 * 0.4;
                let y = 0.0;
                let z = iz as f64 * 0.3;
                let rx = c * x - s * y;
                let ry = s * x + c * y;
                pts.push(CloudPointGpu::new(
                    [rx as f32, ry as f32, (z + dz) as f32],
                    0.6,
                    [180, 180, 180, 255],
                    6,
                ));
            }
        }
        // Perpendicular wall along x = 0
        for iy in 0..20 {
            for iz in 1..10 {
                let x = 0.0;
                let y = iy as f64 * 0.4;
                let z = iz as f64 * 0.3;
                let rx = c * x - s * y;
                let ry = s * x + c * y;
                pts.push(CloudPointGpu::new(
                    [rx as f32, ry as f32, (z + dz) as f32],
                    0.6,
                    [160, 160, 160, 255],
                    6,
                ));
            }
        }
        PointCloud {
            id: crate::next_cloud_id(),
            source_path: None,
            input_sha256: None,
            name: "plane".into(),
            is_demo: false,
            origin_world: origin,
            bounds: CloudBounds {
                min_world: [origin.x, origin.y, origin.z],
                max_world: [origin.x + 8.0, origin.y + 8.0, origin.z + 3.0],
                min_local: [0.0, 0.0, 0.0],
                max_local: [8.0, 8.0, 3.0],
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
    fn vertical_bias_shift_removes_exact_gcp_offset_without_reordering() {
        let origin = DVec3::new(500_000.0, 5_200_000.0, 100.0);
        let mut cloud = make_plane_cloud(origin, 0.0, 0.0);
        let gcps = vec![
            GcpPoint {
                id: "CP1".into(),
                easting: origin.x + 2.0,
                northing: origin.y + 2.0,
                z: origin.z - 0.15,
                desc: "BM".into(),
            },
            GcpPoint {
                id: "CP2".into(),
                easting: origin.x + 5.0,
                northing: origin.y + 5.0,
                z: origin.z - 0.15,
                desc: "BM".into(),
            },
        ];
        // cloud_z - gcp_z = +0.15 -> shift by -0.15
        let report =
            apply_vertical_bias_to_cloud(&mut cloud, -0.15, Some(&gcps), 0.5, u32::MAX, 0.05)
                .unwrap();
        assert!((report.provenance.before_rmse_z.unwrap() - 0.15).abs() < 1e-4);
        assert!(report.provenance.after_rmse_z.unwrap() < 1e-5);
        assert!((cloud.origin_world.z - 99.85).abs() < 1e-9);
        assert!(cloud.registration.is_some());
    }

    #[test]
    fn helmert_recovers_rotation_translation_and_scale_to_sub_nanometer() {
        let angle = 27.5_f64.to_radians();
        let (s, c) = angle.sin_cos();
        let true_scale = 1.0004;
        let t = [12.3, -4.7, 0.85];
        let src = [
            [500_000.0, 5_200_000.0, 600.0],
            [500_050.0, 5_200_000.0, 602.0],
            [500_000.0, 5_200_040.0, 599.0],
            [500_050.0, 5_200_040.0, 604.0],
        ];
        let pairs: Vec<([f64; 3], [f64; 3])> = src
            .iter()
            .map(|p| {
                let lx = p[0] - 500_000.0;
                let ly = p[1] - 5_200_000.0;
                let lz = p[2] - 600.0;
                let tx = 500_000.0 + true_scale * (c * lx - s * ly) + t[0];
                let ty = 5_200_000.0 + true_scale * (s * lx + c * ly) + t[1];
                let tz = 600.0 + true_scale * lz + t[2];
                (*p, [tx, ty, tz])
            })
            .collect();
        let (tf, before, after) = solve_helmert_3d(&pairs, true).unwrap();
        assert!(before > 10.0);
        assert!(after < 1e-9, "expected after RMSE < 1e-9, got {after}");
        assert!((tf.scale - true_scale).abs() < 1e-9);
    }

    #[test]
    fn icp_point_to_plane_converges_on_misaligned_3d_corner() {
        let origin = DVec3::new(1000.0, 2000.0, 50.0);
        let reference = make_plane_cloud(origin, 0.0, 0.0);
        let mut source = make_plane_cloud(
            DVec3::new(origin.x + 0.18, origin.y - 0.12, origin.z + 0.25),
            0.0,
            3.0,
        );
        let report = align_icp_point_to_plane(
            &mut source,
            &reference,
            &IcpParams {
                voxel_size: 0.25,
                max_correspondence_dist: 1.0,
                max_iterations: 40,
                tolerance: 1e-6,
                max_source_samples: 5_000,
            },
            Some("ref.laz".into()),
        )
        .unwrap();
        assert!(
            report.provenance.after_rmse < 0.02,
            "expected ICP after_rmse < 0.02, got {} (before={})",
            report.provenance.after_rmse,
            report.provenance.before_rmse
        );
        assert!(report.provenance.after_rmse < report.provenance.before_rmse);
        assert_eq!(
            source.registration.as_ref().unwrap().method,
            "icp_point_to_plane"
        );
    }
}
