//! Voxelized Gauss-Newton point-to-plane ICP fine alignment (split from `align.rs`).

use crate::align::{
    apply_rigid_transform_to_cloud, jacobi_eigen_3x3, mat3_mul, mat3_mul_vec, now_utc_iso,
    rodrigues, solve_linear_6x6, AlignmentReport, RegistrationProvenance, RigidTransform3d,
};
use crate::{PccError, PointCloud, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Parameters controlling voxelized point-to-plane ICP fine alignment.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IcpParams {
    #[serde(default = "default_icp_voxel_size")]
    pub voxel_size: f64,
    #[serde(default = "default_icp_max_dist")]
    pub max_correspondence_dist: f64,
    #[serde(default = "default_icp_max_iter")]
    pub max_iterations: usize,
    #[serde(default = "default_icp_tolerance")]
    pub tolerance: f64,
    #[serde(default = "default_icp_max_samples")]
    pub max_source_samples: usize,
}

fn default_icp_voxel_size() -> f64 {
    0.25
}
fn default_icp_max_dist() -> f64 {
    1.0
}
fn default_icp_max_iter() -> usize {
    30
}
fn default_icp_tolerance() -> f64 {
    1e-5
}
fn default_icp_max_samples() -> usize {
    25_000
}

impl Default for IcpParams {
    fn default() -> Self {
        Self {
            voxel_size: default_icp_voxel_size(),
            max_correspondence_dist: default_icp_max_dist(),
            max_iterations: default_icp_max_iter(),
            tolerance: default_icp_tolerance(),
            max_source_samples: default_icp_max_samples(),
        }
    }
}

fn voxel_downsample(
    cloud: &PointCloud,
    pivot: [f64; 3],
    voxel_size: f64,
    max_samples: usize,
) -> Vec<[f64; 3]> {
    let mut map: HashMap<(i64, i64, i64), ([f64; 3], usize)> = HashMap::new();
    let ox = cloud.origin_world.x - pivot[0];
    let oy = cloud.origin_world.y - pivot[1];
    let oz = cloud.origin_world.z - pivot[2];
    let stride = (cloud.points.len() / (max_samples.max(1) * 4)).max(1);
    for pt in cloud.points.iter().step_by(stride) {
        if !pt.pos[0].is_finite() || !pt.pos[1].is_finite() || !pt.pos[2].is_finite() {
            continue;
        }
        let p = [
            ox + pt.pos[0] as f64,
            oy + pt.pos[1] as f64,
            oz + pt.pos[2] as f64,
        ];
        let key = (
            (p[0] / voxel_size).floor() as i64,
            (p[1] / voxel_size).floor() as i64,
            (p[2] / voxel_size).floor() as i64,
        );
        let entry = map.entry(key).or_insert(([0.0; 3], 0));
        entry.0[0] += p[0];
        entry.0[1] += p[1];
        entry.0[2] += p[2];
        entry.1 += 1;
    }
    let mut pts: Vec<[f64; 3]> = map
        .into_values()
        .map(|(sum, c)| {
            let inv = 1.0 / c as f64;
            [sum[0] * inv, sum[1] * inv, sum[2] * inv]
        })
        .collect();
    if pts.len() > max_samples {
        let step = pts.len() as f64 / max_samples as f64;
        pts = (0..max_samples)
            .map(|i| pts[((i as f64 * step) as usize).min(pts.len() - 1)])
            .collect();
    }
    pts
}

type VoxelGrid = HashMap<(i64, i64, i64), Vec<usize>>;

fn estimate_ref_normals(
    ref_pts: &[[f64; 3]],
    voxel_size: f64,
) -> (VoxelGrid, Vec<Option<[f64; 3]>>) {
    let cell = (voxel_size * 2.0).max(0.1);
    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    for (i, p) in ref_pts.iter().enumerate() {
        let key = (
            (p[0] / cell).floor() as i64,
            (p[1] / cell).floor() as i64,
            (p[2] / cell).floor() as i64,
        );
        grid.entry(key).or_default().push(i);
    }

    let mut normals = vec![None; ref_pts.len()];
    let mut neighbors = Vec::with_capacity(64);
    for (i, p) in ref_pts.iter().enumerate() {
        neighbors.clear();
        let gx = (p[0] / cell).floor() as i64;
        let gy = (p[1] / cell).floor() as i64;
        let gz = (p[2] / cell).floor() as i64;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = grid.get(&(gx + dx, gy + dy, gz + dz)) {
                        neighbors.extend_from_slice(bucket);
                    }
                }
            }
        }
        if neighbors.len() < 6 {
            continue;
        }
        let mut mean = [0.0; 3];
        for &ni in &neighbors {
            let np = ref_pts[ni];
            mean[0] += np[0];
            mean[1] += np[1];
            mean[2] += np[2];
        }
        let inv = 1.0 / neighbors.len() as f64;
        mean[0] *= inv;
        mean[1] *= inv;
        mean[2] *= inv;
        let mut cov = [[0.0; 3]; 3];
        for &ni in &neighbors {
            let np = ref_pts[ni];
            let d = [np[0] - mean[0], np[1] - mean[1], np[2] - mean[2]];
            for r in 0..3 {
                for c in 0..3 {
                    cov[r][c] += d[r] * d[c];
                }
            }
        }
        let (evals, evecs) = jacobi_eigen_3x3(cov);
        let trace = evals[0] + evals[1] + evals[2];
        // Reject blended edge/corner neighborhoods where surface planarity is weak.
        if trace <= 1e-12 || (evals[0] / trace) > 0.05 {
            continue;
        }
        let n = [evecs[0][0], evecs[1][0], evecs[2][0]];
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len > 1e-9 {
            normals[i] = Some([n[0] / len, n[1] / len, n[2] / len]);
        }
    }
    (grid, normals)
}

/// Fine-align `cloud` onto `reference` using voxelized Gauss-Newton point-to-plane ICP.
pub fn align_icp_point_to_plane(
    cloud: &mut PointCloud,
    reference: &PointCloud,
    params: &IcpParams,
    reference_file: Option<String>,
) -> Result<AlignmentReport> {
    if !params.voxel_size.is_finite() || params.voxel_size <= 0.0 {
        return Err(PccError::InvalidData(
            "ICP voxel_size must be finite and > 0".into(),
        ));
    }
    if !params.max_correspondence_dist.is_finite() || params.max_correspondence_dist <= 0.0 {
        return Err(PccError::InvalidData(
            "ICP max_correspondence_dist must be finite and > 0".into(),
        ));
    }
    if params.max_iterations == 0 || params.max_iterations > 200 {
        return Err(PccError::InvalidData(
            "ICP max_iterations must be in 1..=200".into(),
        ));
    }
    if cloud.points.is_empty() || reference.points.is_empty() {
        return Err(PccError::InvalidData(
            "Cannot run ICP on an empty source or reference cloud".into(),
        ));
    }

    let pivot = [
        cloud.origin_world.x + (cloud.bounds.min_local[0] + cloud.bounds.max_local[0]) as f64 * 0.5,
        cloud.origin_world.y + (cloud.bounds.min_local[1] + cloud.bounds.max_local[1]) as f64 * 0.5,
        cloud.origin_world.z + (cloud.bounds.min_local[2] + cloud.bounds.max_local[2]) as f64 * 0.5,
    ];
    let src_pts = voxel_downsample(
        cloud,
        pivot,
        params.voxel_size,
        params.max_source_samples.max(64),
    );
    let ref_pts = voxel_downsample(
        reference,
        pivot,
        params.voxel_size,
        (params.max_source_samples * 2).max(128),
    );
    let (grid, normals) = estimate_ref_normals(&ref_pts, params.voxel_size);
    let cell = (params.voxel_size * 2.0).max(0.1);
    let max_d2 = params.max_correspondence_dist * params.max_correspondence_dist;
    let search_cells = (params.max_correspondence_dist / cell)
        .ceil()
        .clamp(1.0, 3.0) as i64;

    let mut rot = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut trans = [0.0, 0.0, 0.0];
    let mut before_rmse = 0.0;
    let mut after_rmse = 0.0;
    let mut inliers = 0usize;
    let mut converged = false;
    let mut iterations = 0usize;

    for iter in 0..params.max_iterations {
        iterations = iter + 1;
        let mut h = [[0.0_f64; 6]; 6];
        let mut g = [0.0_f64; 6];
        let mut sq_sum = 0.0_f64;
        let mut matched = 0usize;

        for &sp in &src_pts {
            let rp = mat3_mul_vec(rot, sp);
            let p = [rp[0] + trans[0], rp[1] + trans[1], rp[2] + trans[2]];
            let gx = (p[0] / cell).floor() as i64;
            let gy = (p[1] / cell).floor() as i64;
            let gz = (p[2] / cell).floor() as i64;

            let mut best_d2 = max_d2;
            let mut best_idx = None;
            for dx in -search_cells..=search_cells {
                for dy in -search_cells..=search_cells {
                    for dz in -search_cells..=search_cells {
                        if let Some(bucket) = grid.get(&(gx + dx, gy + dy, gz + dz)) {
                            for &ri in bucket {
                                let q = ref_pts[ri];
                                let ex = p[0] - q[0];
                                let ey = p[1] - q[1];
                                let ez = p[2] - q[2];
                                let d2 = ex * ex + ey * ey + ez * ez;
                                if d2 < best_d2 {
                                    best_d2 = d2;
                                    best_idx = Some(ri);
                                }
                            }
                        }
                    }
                }
            }
            let Some(ri) = best_idx else { continue };
            let Some(n) = normals[ri] else { continue };
            let q = ref_pts[ri];
            let r = (p[0] - q[0]) * n[0] + (p[1] - q[1]) * n[1] + (p[2] - q[2]) * n[2];
            sq_sum += r * r;
            matched += 1;

            let j = [
                p[1] * n[2] - p[2] * n[1],
                p[2] * n[0] - p[0] * n[2],
                p[0] * n[1] - p[1] * n[0],
                n[0],
                n[1],
                n[2],
            ];
            let huber_delta = (params.voxel_size * 0.5).max(0.05);
            let w = if r.abs() <= huber_delta {
                1.0
            } else {
                huber_delta / r.abs()
            };
            for row in 0..6 {
                g[row] -= w * j[row] * r;
                for col in 0..6 {
                    h[row][col] += w * j[row] * j[col];
                }
            }
        }

        if matched < 6 {
            return Err(PccError::InvalidData(format!(
                "ICP found too few valid point-to-plane correspondences ({matched}); increase max_correspondence_dist"
            )));
        }
        let rmse = (sq_sum / matched as f64).sqrt();
        if iter == 0 {
            before_rmse = rmse;
        }
        after_rmse = rmse;
        inliers = matched;

        for (i, row) in h.iter_mut().enumerate() {
            row[i] += 1e-6;
        }
        let Some(step) = solve_linear_6x6(h, g) else {
            break;
        };
        let omega = [step[0], step[1], step[2]];
        let dt = [step[3], step[4], step[5]];
        let dr = rodrigues(omega);
        rot = mat3_mul(dr, rot);
        let rt = mat3_mul_vec(dr, trans);
        trans = [rt[0] + dt[0], rt[1] + dt[1], rt[2] + dt[2]];

        let rot_norm = (omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2]).sqrt();
        let tr_norm = (dt[0] * dt[0] + dt[1] * dt[1] + dt[2] * dt[2]).sqrt();
        if rot_norm < params.tolerance && tr_norm < params.tolerance {
            converged = true;
            break;
        }
    }

    let transform = RigidTransform3d {
        rotation: rot,
        translation: trans,
        scale: 1.0,
        pivot_world: pivot,
    };
    apply_rigid_transform_to_cloud(cloud, &transform)?;

    let prov = RegistrationProvenance {
        method: "icp_point_to_plane".into(),
        transform,
        dz_shift: None,
        before_rmse,
        after_rmse,
        before_rmse_z: None,
        after_rmse_z: None,
        control_count: inliers,
        reference_file,
        reference_sha256: reference.input_sha256.clone(),
        affine_matrix4x4: None,
        prior_registration: None,
        worst_case_f32_error_m: None,
        input_tiles: None,
        applied_at_utc: now_utc_iso(),
    };
    cloud.registration = Some(prov.clone());

    Ok(AlignmentReport {
        provenance: prov,
        iterations,
        converged,
        inlier_count: inliers,
        per_point_residuals: Vec::new(),
    })
}
