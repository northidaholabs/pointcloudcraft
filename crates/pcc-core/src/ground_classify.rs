//! Pure-Rust Cloth Simulation Filter (CSF) bare-earth ground classifier (Zhang et al. 2016).
//!
//! Classifies raw/unclassified point clouds into ASPRS Class 2 (Ground) vs non-ground
//! strictly in place (mutating only `packed_ic` low-8-bit classification bytes — point
//! ordering in `PointCloud::points` is never altered).

use crate::{FenceDelta, PccError, PointCloud, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::Arc;

pub const ASPRS_GROUND_CLASS: u8 = 2;
pub const MAX_CSF_GRID_NODES: usize = 4_000_000;

/// Parameters controlling the Cloth Simulation Filter (CSF) bare-earth classifier.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CsfParams {
    /// Horizontal cloth grid spacing in cloud linear units (`0.1..=50.0`, default `1.0`).
    #[serde(default = "default_cloth_resolution")]
    pub cloth_resolution: f64,
    /// Cloth stiffness: `1` = steep slopes, `2` = relief/default, `3` = flat terrain.
    #[serde(default = "default_rigidness")]
    pub rigidness: u8,
    /// Vertical distance threshold above cloth surface to classify as Ground (`2`).
    #[serde(default = "default_class_threshold")]
    pub class_threshold: f64,
    /// Maximum physics simulation iterations (`1..=2000`, default `500`).
    #[serde(default = "default_max_iterations")]
    pub max_iterations: usize,
    /// Apply post-simulation slope smoothing pass near steep embankments/ridges.
    #[serde(default = "default_slope_smooth")]
    pub slope_smooth: bool,
    /// ASPRS class assigned to non-ground points (default `1` = Unclassified).
    #[serde(default = "default_non_ground_class")]
    pub non_ground_class: u8,
    /// When `true`, preserve existing non-ground classifications (`old_class > 2`).
    #[serde(default)]
    pub preserve_existing_non_ground: bool,
    /// Bitmask of ASPRS classes eligible for evaluation (default `u32::MAX` = all).
    #[serde(default = "default_class_mask")]
    pub class_mask: u32,
}

fn default_cloth_resolution() -> f64 {
    1.0
}
fn default_rigidness() -> u8 {
    2
}
fn default_class_threshold() -> f64 {
    0.5
}
fn default_max_iterations() -> usize {
    500
}
fn default_slope_smooth() -> bool {
    true
}
fn default_non_ground_class() -> u8 {
    1
}
fn default_class_mask() -> u32 {
    u32::MAX
}

impl Default for CsfParams {
    fn default() -> Self {
        Self {
            cloth_resolution: default_cloth_resolution(),
            rigidness: default_rigidness(),
            class_threshold: default_class_threshold(),
            max_iterations: default_max_iterations(),
            slope_smooth: default_slope_smooth(),
            non_ground_class: default_non_ground_class(),
            preserve_existing_non_ground: false,
            class_mask: default_class_mask(),
        }
    }
}

/// Summary and undo deltas produced by a CSF bare-earth classification pass.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroundClassifyResult {
    pub ground_count: usize,
    pub non_ground_count: usize,
    pub unchanged_count: usize,
    pub total_evaluated: usize,
    pub iterations_run: usize,
    pub cloth_dims: [usize; 2],
    #[serde(skip)]
    pub deltas: Vec<FenceDelta>,
}

/// Validate CSF parameters before reading points or allocating the cloth grid.
pub fn validate_csf_params(params: &CsfParams) -> Result<()> {
    if !params.cloth_resolution.is_finite() || !(0.1..=50.0).contains(&params.cloth_resolution) {
        return Err(PccError::InvalidData(
            "cloth_resolution must be a finite value in [0.1, 50.0]".into(),
        ));
    }
    if !(1..=3).contains(&params.rigidness) {
        return Err(PccError::InvalidData(
            "rigidness must be 1 (steep), 2 (relief), or 3 (flat)".into(),
        ));
    }
    if !params.class_threshold.is_finite()
        || params.class_threshold <= 0.0
        || params.class_threshold > 50.0
    {
        return Err(PccError::InvalidData(
            "class_threshold must be a finite value in (0.0, 50.0]".into(),
        ));
    }
    if !(1..=2000).contains(&params.max_iterations) {
        return Err(PccError::InvalidData(
            "max_iterations must be in [1, 2000]".into(),
        ));
    }
    if params.non_ground_class > 31 {
        return Err(PccError::InvalidData(
            "non_ground_class must be an ASPRS class code in 0..=31".into(),
        ));
    }
    Ok(())
}

#[inline]
fn point_in_slice(pos: [f32; 3], slice_bounds: Option<([f32; 3], [f32; 3])>) -> bool {
    match slice_bounds {
        None => true,
        Some((bmin, bmax)) => {
            pos[0] >= bmin[0]
                && pos[0] <= bmax[0]
                && pos[1] >= bmin[1]
                && pos[1] <= bmax[1]
                && pos[2] >= bmin[2]
                && pos[2] <= bmax[2]
        }
    }
}

/// Fill empty cloth terrain nodes using deterministic multi-source BFS from populated cells.
fn fill_empty_terrain_cells(terrain: &mut [f64], populated: &[bool], nx: usize, ny: usize) {
    let mut visited = populated.to_vec();
    let mut queue = VecDeque::new();
    for y in 0..ny {
        for x in 0..nx {
            let idx = y * nx + x;
            if populated[idx] {
                queue.push_back((x, y));
            }
        }
    }
    let dirs: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    while let Some((x, y)) = queue.pop_front() {
        let src_z = terrain[y * nx + x];
        for (dx, dy) in dirs {
            let nx_i = x as isize + dx;
            let ny_i = y as isize + dy;
            if nx_i < 0 || ny_i < 0 || nx_i >= nx as isize || ny_i >= ny as isize {
                continue;
            }
            let nidx = ny_i as usize * nx + nx_i as usize;
            if !visited[nidx] {
                visited[nidx] = true;
                terrain[nidx] = src_z;
                queue.push_back((nx_i as usize, ny_i as usize));
            }
        }
    }
}

/// Bilinearly interpolate inverted cloth height at continuous grid coordinates `(fx, fy)`.
#[inline]
fn sample_cloth_bilinear(cloth: &[f64], nx: usize, ny: usize, fx: f64, fy: f64) -> f64 {
    let cx = fx.clamp(0.0, (nx - 1) as f64);
    let cy = fy.clamp(0.0, (ny - 1) as f64);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let tx = cx - x0 as f64;
    let ty = cy - y0 as f64;

    let z00 = cloth[y0 * nx + x0];
    let z10 = cloth[y0 * nx + x1];
    let z01 = cloth[y1 * nx + x0];
    let z11 = cloth[y1 * nx + x1];
    let z0 = z00 + (z10 - z00) * tx;
    let z1 = z01 + (z11 - z01) * tx;
    z0 + (z1 - z0) * ty
}

fn simulate_cloth(
    terrain_inv: &[f64],
    nx: usize,
    ny: usize,
    params: &CsfParams,
) -> (Vec<f64>, usize) {
    let count = nx * ny;
    let max_z_inv = terrain_inv
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let init_z = max_z_inv + 2.0;

    let mut cur_z = vec![init_z; count];
    let mut prev_z = vec![init_z; count];
    let mut next_z = vec![init_z; count];
    let mut movable = vec![true; count];

    let damping = 0.01_f64;
    let dt = 0.65_f64;
    let gravity_step = 0.2_f64 * dt * dt * params.cloth_resolution.max(0.5);
    let spring_passes = params.rigidness as usize;
    let move_factor = 0.3_f64;

    let mut iters_run = 0usize;
    for iter in 0..params.max_iterations {
        iters_run = iter + 1;
        let mut max_delta = 0.0_f64;

        // 1. Gravity + Verlet integration + terrain collision clamping.
        for i in 0..count {
            if !movable[i] {
                continue;
            }
            let z_now = cur_z[i];
            let vel = (1.0 - damping) * (z_now - prev_z[i]);
            let mut z_new = z_now + vel - gravity_step;
            let floor = terrain_inv[i];
            if z_new <= floor {
                z_new = floor;
                movable[i] = false;
            }
            prev_z[i] = z_now;
            cur_z[i] = z_new;
            max_delta = max_delta.max((z_new - z_now).abs());
        }

        // 2. Internal rigidness spring passes (Jacobi double-buffered for determinism).
        for _ in 0..spring_passes {
            next_z.copy_from_slice(&cur_z);
            for y in 0..ny {
                for x in 0..nx {
                    let i = y * nx + x;
                    if !movable[i] {
                        continue;
                    }
                    let zi = cur_z[i];
                    let mut delta_sum = 0.0_f64;
                    let mut n_cnt = 0.0_f64;
                    if x > 0 {
                        let nb = i - 1;
                        let w = if movable[nb] { 0.5 } else { 1.0 };
                        delta_sum += (cur_z[nb] - zi) * w * move_factor;
                        n_cnt += 1.0;
                    }
                    if x + 1 < nx {
                        let nb = i + 1;
                        let w = if movable[nb] { 0.5 } else { 1.0 };
                        delta_sum += (cur_z[nb] - zi) * w * move_factor;
                        n_cnt += 1.0;
                    }
                    if y > 0 {
                        let nb = i - nx;
                        let w = if movable[nb] { 0.5 } else { 1.0 };
                        delta_sum += (cur_z[nb] - zi) * w * move_factor;
                        n_cnt += 1.0;
                    }
                    if y + 1 < ny {
                        let nb = i + nx;
                        let w = if movable[nb] { 0.5 } else { 1.0 };
                        delta_sum += (cur_z[nb] - zi) * w * move_factor;
                        n_cnt += 1.0;
                    }
                    if n_cnt > 0.0 {
                        let mut z_adj = zi + (delta_sum / n_cnt.min(2.0));
                        let floor = terrain_inv[i];
                        if z_adj <= floor {
                            z_adj = floor;
                            movable[i] = false;
                        }
                        next_z[i] = z_adj;
                    }
                }
            }
            cur_z.copy_from_slice(&next_z);
        }

        if iter >= 8 && max_delta < 1e-4 {
            break;
        }
    }

    // 3. Optional slope post-processing: gently settle movable nodes bordering terrain ridges.
    if params.slope_smooth {
        let thresh = params.class_threshold;
        for _ in 0..3 {
            next_z.copy_from_slice(&cur_z);
            let mut changed = false;
            for y in 0..ny {
                for x in 0..nx {
                    let i = y * nx + x;
                    if !movable[i] {
                        continue;
                    }
                    let floor = terrain_inv[i];
                    let zi = cur_z[i];
                    if (zi - floor).abs() <= thresh * 0.5 {
                        next_z[i] = floor;
                        movable[i] = false;
                        changed = true;
                        continue;
                    }
                    let neighbors = [
                        (x > 0).then(|| i - 1),
                        (x + 1 < nx).then(|| i + 1),
                        (y > 0).then(|| i - nx),
                        (y + 1 < ny).then(|| i + nx),
                    ];
                    let mut anchor_sum = 0.0;
                    let mut anchor_cnt = 0.0;
                    for nb in neighbors.into_iter().flatten() {
                        if !movable[nb] && (cur_z[nb] - zi).abs() <= thresh {
                            anchor_sum += cur_z[nb];
                            anchor_cnt += 1.0;
                        }
                    }
                    if anchor_cnt > 0.0 {
                        let avg = anchor_sum / anchor_cnt;
                        next_z[i] = zi + (avg - zi) * 0.5;
                        changed = true;
                    }
                }
            }
            cur_z.copy_from_slice(&next_z);
            if !changed {
                break;
            }
        }
    }

    (cur_z, iters_run)
}

fn classify_ground_csf_core(
    cloud: &mut PointCloud,
    params: &CsfParams,
    slice_bounds: Option<([f32; 3], [f32; 3])>,
    record_deltas: bool,
) -> Result<GroundClassifyResult> {
    validate_csf_params(params)?;
    if cloud.points.is_empty() {
        return Err(PccError::InvalidData(
            "Cannot classify ground on an empty point cloud".into(),
        ));
    }
    if record_deltas && cloud.points.len() > u32::MAX as usize {
        return Err(PccError::InvalidData(
            "Point cloud exceeds u32::MAX index capacity for delta recording".into(),
        ));
    }

    let ox = cloud.origin_world.x;
    let oy = cloud.origin_world.y;
    let oz = cloud.origin_world.z;
    let filter_classes = params.class_mask != u32::MAX;

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut eligible_count = 0usize;

    for pt in cloud.points.iter() {
        if !pt.pos[0].is_finite() || !pt.pos[1].is_finite() || !pt.pos[2].is_finite() {
            continue;
        }
        if !point_in_slice(pt.pos, slice_bounds) {
            continue;
        }
        if filter_classes {
            let cls = pt.classification();
            if (params.class_mask & (1u32 << (cls.min(31) as u32))) == 0 {
                continue;
            }
        }
        let wx = ox + pt.pos[0] as f64;
        let wy = oy + pt.pos[1] as f64;
        if wx < min_x {
            min_x = wx;
        }
        if wx > max_x {
            max_x = wx;
        }
        if wy < min_y {
            min_y = wy;
        }
        if wy > max_y {
            max_y = wy;
        }
        eligible_count += 1;
    }

    if eligible_count == 0 {
        return Err(PccError::InvalidData(
            "No points matched the active slice box / class mask for CSF classification".into(),
        ));
    }

    let res = params.cloth_resolution;
    let nx = (((max_x - min_x) / res).ceil() as usize + 1).max(2);
    let ny = (((max_y - min_y) / res).ceil() as usize + 1).max(2);
    let total_nodes = nx
        .checked_mul(ny)
        .ok_or_else(|| PccError::InvalidData("CSF cloth grid dimensions overflow".into()))?;
    if total_nodes > MAX_CSF_GRID_NODES {
        return Err(PccError::InvalidData(format!(
            "CSF cloth grid ({}x{} = {} nodes) exceeds max {}; increase cloth_resolution",
            nx, ny, total_nodes, MAX_CSF_GRID_NODES
        )));
    }

    // Build inverted height map (max z_inv per cell == min original elevation per cell).
    let mut terrain_inv = vec![f64::NEG_INFINITY; total_nodes];
    let mut populated = vec![false; total_nodes];
    for pt in cloud.points.iter() {
        if !pt.pos[0].is_finite() || !pt.pos[1].is_finite() || !pt.pos[2].is_finite() {
            continue;
        }
        if !point_in_slice(pt.pos, slice_bounds) {
            continue;
        }
        if filter_classes {
            let cls = pt.classification();
            if (params.class_mask & (1u32 << (cls.min(31) as u32))) == 0 {
                continue;
            }
        }
        let wx = ox + pt.pos[0] as f64;
        let wy = oy + pt.pos[1] as f64;
        let wz = oz + pt.pos[2] as f64;
        let ix = ((wx - min_x) / res).round().clamp(0.0, (nx - 1) as f64) as usize;
        let iy = ((wy - min_y) / res).round().clamp(0.0, (ny - 1) as f64) as usize;
        let idx = iy * nx + ix;
        let z_inv = -wz;
        if z_inv > terrain_inv[idx] {
            terrain_inv[idx] = z_inv;
            populated[idx] = true;
        }
    }

    fill_empty_terrain_cells(&mut terrain_inv, &populated, nx, ny);
    let (cloth_inv, iterations_run) = simulate_cloth(&terrain_inv, nx, ny, params);

    // Apply classification strictly in place without reordering points.
    let thresh = params.class_threshold;
    let lower_slack = thresh * 2.0;
    let non_ground = params.non_ground_class;
    let preserve = params.preserve_existing_non_ground;
    let pts = Arc::make_mut(&mut cloud.points);

    let (ground_count, non_ground_count, unchanged_count, deltas) = if record_deltas {
        let mut ground = 0usize;
        let mut non_g = 0usize;
        let mut unchanged = 0usize;
        let mut deltas = Vec::new();
        for (idx, pt) in pts.iter_mut().enumerate() {
            if !pt.pos[0].is_finite() || !pt.pos[1].is_finite() || !pt.pos[2].is_finite() {
                continue;
            }
            if !point_in_slice(pt.pos, slice_bounds) {
                continue;
            }
            let old_cls = pt.classification();
            if filter_classes && (params.class_mask & (1u32 << (old_cls.min(31) as u32))) == 0 {
                continue;
            }
            let fx = (ox + pt.pos[0] as f64 - min_x) / res;
            let fy = (oy + pt.pos[1] as f64 - min_y) / res;
            let cloth_z = -sample_cloth_bilinear(&cloth_inv, nx, ny, fx, fy);
            let wz = oz + pt.pos[2] as f64;
            let is_ground = wz <= cloth_z + thresh && wz >= cloth_z - lower_slack;
            let new_cls = if is_ground {
                ground += 1;
                ASPRS_GROUND_CLASS
            } else {
                non_g += 1;
                if preserve && old_cls > ASPRS_GROUND_CLASS {
                    old_cls
                } else {
                    non_ground
                }
            };
            if new_cls != old_cls {
                pt.set_classification(new_cls);
                deltas.push(FenceDelta::new(idx as u32, old_cls));
            } else {
                unchanged += 1;
            }
        }
        (ground, non_g, unchanged, deltas)
    } else {
        let counts = pts
            .par_iter_mut()
            .fold(
                || (0usize, 0usize, 0usize),
                |(mut ground, mut non_g, mut unchanged), pt| {
                    if !pt.pos[0].is_finite() || !pt.pos[1].is_finite() || !pt.pos[2].is_finite() {
                        return (ground, non_g, unchanged);
                    }
                    if !point_in_slice(pt.pos, slice_bounds) {
                        return (ground, non_g, unchanged);
                    }
                    let old_cls = pt.classification();
                    if filter_classes
                        && (params.class_mask & (1u32 << (old_cls.min(31) as u32))) == 0
                    {
                        return (ground, non_g, unchanged);
                    }
                    let fx = (ox + pt.pos[0] as f64 - min_x) / res;
                    let fy = (oy + pt.pos[1] as f64 - min_y) / res;
                    let cloth_z = -sample_cloth_bilinear(&cloth_inv, nx, ny, fx, fy);
                    let wz = oz + pt.pos[2] as f64;
                    let is_ground = wz <= cloth_z + thresh && wz >= cloth_z - lower_slack;
                    let new_cls = if is_ground {
                        ground += 1;
                        ASPRS_GROUND_CLASS
                    } else {
                        non_g += 1;
                        if preserve && old_cls > ASPRS_GROUND_CLASS {
                            old_cls
                        } else {
                            non_ground
                        }
                    };
                    if new_cls != old_cls {
                        pt.set_classification(new_cls);
                    } else {
                        unchanged += 1;
                    }
                    (ground, non_g, unchanged)
                },
            )
            .reduce(|| (0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
        (counts.0, counts.1, counts.2, Vec::new())
    };

    if ground_count > 0 {
        cloud.has_classifications = true;
    }

    Ok(GroundClassifyResult {
        ground_count,
        non_ground_count,
        unchanged_count,
        total_evaluated: ground_count + non_ground_count,
        iterations_run,
        cloth_dims: [nx, ny],
        deltas,
    })
}

/// Classify bare-earth ground (`ASPRS Class 2`) in place and return compact undo deltas.
pub fn classify_ground_csf_in_place(
    cloud: &mut PointCloud,
    params: &CsfParams,
    slice_bounds: Option<([f32; 3], [f32; 3])>,
) -> Result<GroundClassifyResult> {
    classify_ground_csf_core(cloud, params, slice_bounds, true)
}

/// Classify bare-earth ground (`ASPRS Class 2`) in place in parallel without allocating
/// per-point `FenceDelta`s (ideal when the caller already captured a 1 B/pt class snapshot).
pub fn classify_ground_csf_no_deltas(
    cloud: &mut PointCloud,
    params: &CsfParams,
    slice_bounds: Option<([f32; 3], [f32; 3])>,
) -> Result<GroundClassifyResult> {
    classify_ground_csf_core(cloud, params, slice_bounds, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        build_bare_earth_surface, restore_fence_deltas, CloudBounds, CloudPointGpu, CrsInfo,
        SurfaceParams,
    };
    use glam::DVec3;

    fn make_synthetic_terrain_cloud() -> PointCloud {
        let origin = DVec3::new(500_000.0, 5_200_000.0, 600.0);
        let mut pts = Vec::new();
        // Sloped ground plane: z = 0.05 * x + 0.02 * y
        for ix in 0..40 {
            for iy in 0..30 {
                let x = ix as f32 * 0.5;
                let y = iy as f32 * 0.5;
                let z = 0.05 * x + 0.02 * y;
                pts.push(CloudPointGpu::new([x, y, z], 0.5, [120, 110, 95, 255], 1));
            }
        }
        // Building block elevated 6m above ground
        for ix in 10..20 {
            for iy in 8..18 {
                let x = ix as f32 * 0.5;
                let y = iy as f32 * 0.5;
                let z = 0.05 * x + 0.02 * y + 6.0;
                pts.push(CloudPointGpu::new([x, y, z], 0.7, [180, 90, 80, 255], 1));
            }
        }
        // Tree canopy points elevated 3-8m above ground
        for ix in 25..34 {
            for iy in 10..20 {
                let x = ix as f32 * 0.5;
                let y = iy as f32 * 0.5;
                let h = 3.0 + ((ix + iy) % 6) as f32;
                let z = 0.05 * x + 0.02 * y + h;
                pts.push(CloudPointGpu::new([x, y, z], 0.4, [40, 140, 50, 255], 1));
            }
        }
        PointCloud {
            id: crate::next_cloud_id(),
            source_path: None,
            input_sha256: None,
            name: "synthetic_csf".into(),
            is_demo: false,
            origin_world: origin,
            bounds: CloudBounds {
                min_world: [origin.x, origin.y, origin.z],
                max_world: [origin.x + 20.0, origin.y + 15.0, origin.z + 10.0],
                min_local: [0.0, 0.0, 0.0],
                max_local: [20.0, 15.0, 10.0],
            },
            crs: CrsInfo {
                label: "EPSG:26911".into(),
                units: "meters".into(),
                wkt: None,
            },
            has_rgb: true,
            has_classifications: false,
            points: Arc::new(pts),
            registration: None,
            scalar_fields: Default::default(),
            active_scalar_field: None,
            opaque_extra_bytes: None,
            las_roundtrip: None,
        }
    }

    #[test]
    fn csf_separates_sloped_ground_from_building_and_canopy_and_undoes_cleanly() {
        let mut cloud = make_synthetic_terrain_cloud();
        let original_positions: Vec<[f32; 3]> = cloud.points.iter().map(|p| p.pos).collect();
        let original_classes: Vec<u8> = cloud.points.iter().map(|p| p.classification()).collect();

        let params = CsfParams {
            cloth_resolution: 1.0,
            rigidness: 2,
            class_threshold: 0.35,
            max_iterations: 400,
            ..Default::default()
        };
        let res = classify_ground_csf_in_place(&mut cloud, &params, None).unwrap();
        assert!(cloud.has_classifications);
        assert_eq!(res.total_evaluated, cloud.points.len());
        assert!(
            res.ground_count >= 1_150,
            "expected >=1150 ground pts out of 1200, got {}",
            res.ground_count
        );
        assert!(
            res.non_ground_count >= 180,
            "expected >=180 non-ground pts (building+canopy), got {}",
            res.non_ground_count
        );
        // Point ordering is strictly invariant.
        let after_positions: Vec<[f32; 3]> = cloud.points.iter().map(|p| p.pos).collect();
        assert_eq!(original_positions, after_positions);

        // Verify building roof points (indices 1200..1300) were NOT marked ground.
        let roof_ground = cloud.points[1200..1300]
            .iter()
            .filter(|p| p.classification() == ASPRS_GROUND_CLASS)
            .count();
        assert_eq!(roof_ground, 0, "building roof must not be ground");

        // Unlocks TIN DTM built strictly from Class 2 ground points.
        let surf = build_bare_earth_surface(
            &cloud,
            &SurfaceParams {
                ground_classes: vec![ASPRS_GROUND_CLASS],
                cell_size: 1.0,
                contour_interval: 0.25,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert!(surf.faces.len() > 100);

        // Exact undo restores original classifications byte-for-byte.
        let pts = Arc::make_mut(&mut cloud.points);
        restore_fence_deltas(pts, &res.deltas);
        let restored: Vec<u8> = pts.iter().map(|p| p.classification()).collect();
        assert_eq!(original_classes, restored);
    }

    #[test]
    fn csf_rejects_invalid_params_and_empty_cloud() {
        let mut cloud = make_synthetic_terrain_cloud();
        assert!(classify_ground_csf_in_place(
            &mut cloud,
            &CsfParams {
                cloth_resolution: 0.0,
                ..Default::default()
            },
            None
        )
        .is_err());
        assert!(classify_ground_csf_in_place(
            &mut cloud,
            &CsfParams {
                rigidness: 4,
                ..Default::default()
            },
            None
        )
        .is_err());
        assert!(classify_ground_csf_in_place(
            &mut cloud,
            &CsfParams {
                non_ground_class: 32,
                ..Default::default()
            },
            None
        )
        .is_err());
        cloud.points = Arc::new(Vec::new());
        assert!(classify_ground_csf_in_place(&mut cloud, &CsfParams::default(), None).is_err());
    }

    #[test]
    fn real_boreas_unclassified_scan_csf_unlocks_ground_dtm() {
        let path = std::path::Path::new(
            "/home/jim/Projects/northidaholabs/infrastructure/runs/boreas/boreas-2021-04-08-12-44-corridor-200m.laz",
        );
        if !path.is_file() {
            return;
        }
        let mut cloud = PointCloud::from_las_path(path).unwrap();
        let res = classify_ground_csf_no_deltas(
            &mut cloud,
            &CsfParams {
                cloth_resolution: 2.0,
                rigidness: 2,
                class_threshold: 0.45,
                max_iterations: 200,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert!(cloud.has_classifications);
        assert!(
            res.ground_count > 100_000,
            "expected >100k ground pts on Boreas, got {}",
            res.ground_count
        );
        assert!(
            res.non_ground_count > 100_000,
            "expected >100k non-ground pts on Boreas, got {}",
            res.non_ground_count
        );
    }
}
