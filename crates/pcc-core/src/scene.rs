//! Multi-object scene tree, affine-validated 4×4 `f64` transforms, and extent-guarded merge.
//!
//! Operates strictly on existing `PointCloud` fields (`points`, `origin_world`, `bounds`,
//! `crs`, `registration`, `source_path`, `input_sha256`). Later v1.3 PRs extend
//! [`transform_cloud`] and [`merge_clouds`] for scalar fields and normals.

use crate::align::{now_utc_iso, RegistrationProvenance, RigidTransform3d};
use crate::multi_cloud::validate_crs_compatible;
use crate::{
    next_cloud_id, CloudBounds, CloudPointGpu, PccError, PointCloud, ReceiptTileInput, Result,
};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;

/// Maximum number of clouds managed concurrently in a single [`SceneTree`].
pub const MAX_SCENE_CLOUDS: usize = 32;

/// Maximum local half-extent (meters) allowed for in-memory transforms and merges so
/// IEEE-754 `f32` local coordinates keep worst-case quantization error `< 1 mm`
/// (`0.5 * ulp(8192.0) = 0.000488 m`).
pub const MAX_MERGE_HALF_EXTENT_M: f64 = 8_192.0;

/// Tolerance for affine bottom-row `[0, 0, 0, 1]` and singularity checks.
pub const AFFINE_EPS: f64 = 1e-12;

/// Single cloud entry inside a [`SceneTree`], retaining its own `f64` `origin_world`.
#[derive(Debug, Clone)]
pub struct SceneCloud {
    pub id: u64,
    pub visible: bool,
    pub cloud: PointCloud,
}

/// Serializable metadata summary for a [`SceneCloud`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneCloudSummary {
    pub id: u64,
    pub name: String,
    pub point_count: usize,
    pub visible: bool,
    pub active: bool,
    pub origin_world: [f64; 3],
    pub crs_label: String,
    pub crs_units: String,
    pub source_path: Option<String>,
}

/// Core multi-cloud scene manager with visibility, selection, rename, clone, and delete.
#[derive(Debug, Clone)]
pub struct SceneTree {
    clouds: Vec<SceneCloud>,
    active_id: u64,
}

impl SceneTree {
    pub fn new(initial: PointCloud) -> Self {
        let id = initial.id;
        Self {
            clouds: vec![SceneCloud {
                id,
                visible: true,
                cloud: initial,
            }],
            active_id: id,
        }
    }

    pub fn from_parts(clouds: Vec<SceneCloud>, active_id: u64) -> Self {
        Self { clouds, active_id }
    }

    pub fn into_parts(self) -> (Vec<SceneCloud>, u64) {
        (self.clouds, self.active_id)
    }

    pub fn len(&self) -> usize {
        self.clouds.len()
    }

    pub fn is_empty(&self) -> bool {
        self.clouds.is_empty()
    }

    pub fn active_id(&self) -> u64 {
        self.active_id
    }

    pub fn clouds(&self) -> &[SceneCloud] {
        &self.clouds
    }

    pub fn list_summaries(&self) -> Vec<SceneCloudSummary> {
        self.clouds
            .iter()
            .map(|e| SceneCloudSummary {
                id: e.id,
                name: e.cloud.name.clone(),
                point_count: e.cloud.points.len(),
                visible: e.visible,
                active: e.id == self.active_id,
                origin_world: e.cloud.origin_world.to_array(),
                crs_label: e.cloud.crs.label.clone(),
                crs_units: e.cloud.crs.units.clone(),
                source_path: e
                    .cloud
                    .source_path
                    .as_ref()
                    .map(|p| p.display().to_string()),
            })
            .collect()
    }

    pub fn get(&self, id: u64) -> Option<&SceneCloud> {
        self.clouds.iter().find(|e| e.id == id)
    }

    pub fn get_mut(&mut self, id: u64) -> Option<&mut SceneCloud> {
        self.clouds.iter_mut().find(|e| e.id == id)
    }

    pub fn active(&self) -> Option<&SceneCloud> {
        self.clouds
            .iter()
            .find(|e| e.id == self.active_id)
            .or_else(|| self.clouds.first())
    }

    pub fn add(&mut self, cloud: PointCloud, activate: bool) -> Result<u64> {
        if self.clouds.len() >= MAX_SCENE_CLOUDS {
            return Err(PccError::InvalidData(format!(
                "Scene cloud limit reached ({MAX_SCENE_CLOUDS}); delete a cloud before adding another"
            )));
        }
        let id = cloud.id;
        if self.clouds.iter().any(|e| e.id == id) {
            return Err(PccError::InvalidData(format!(
                "Duplicate scene cloud id: {id}"
            )));
        }
        self.clouds.push(SceneCloud {
            id,
            visible: true,
            cloud,
        });
        if activate {
            self.active_id = id;
        }
        Ok(id)
    }

    pub fn select(&mut self, id: u64) -> Result<()> {
        if self.clouds.iter().any(|e| e.id == id) {
            self.active_id = id;
            Ok(())
        } else {
            Err(PccError::InvalidData(format!("Scene cloud {id} not found")))
        }
    }

    pub fn rename(&mut self, id: u64, new_name: impl Into<String>) -> Result<String> {
        let name = validate_cloud_name(&new_name.into())?;
        let Some(ent) = self.get_mut(id) else {
            return Err(PccError::InvalidData(format!("Scene cloud {id} not found")));
        };
        ent.cloud.name = name.clone();
        Ok(name)
    }

    pub fn set_visibility(&mut self, id: u64, visible: bool) -> Result<()> {
        let Some(ent) = self.get_mut(id) else {
            return Err(PccError::InvalidData(format!("Scene cloud {id} not found")));
        };
        ent.visible = visible;
        Ok(())
    }

    /// Clone a scene cloud with zero-copy `Arc` point buffer sharing and a fresh id.
    pub fn clone_cloud(&mut self, id: u64, new_name: Option<String>) -> Result<u64> {
        if self.clouds.len() >= MAX_SCENE_CLOUDS {
            return Err(PccError::InvalidData(format!(
                "Scene cloud limit reached ({MAX_SCENE_CLOUDS}); delete a cloud before cloning"
            )));
        }
        let Some(src) = self.get(id) else {
            return Err(PccError::InvalidData(format!("Scene cloud {id} not found")));
        };
        let mut cloned = src.cloud.clone();
        cloned.id = next_cloud_id();
        cloned.name = match new_name {
            Some(n) => validate_cloud_name(&n)?,
            None => format!("{} (copy)", src.cloud.name),
        };
        let new_id = cloned.id;
        let visible = src.visible;
        self.clouds.push(SceneCloud {
            id: new_id,
            visible,
            cloud: cloned,
        });
        Ok(new_id)
    }

    /// Delete a cloud from the scene; refuses removing the last remaining cloud.
    pub fn delete(&mut self, id: u64) -> Result<SceneCloud> {
        if self.clouds.len() <= 1 {
            return Err(PccError::InvalidData(
                "Cannot delete the last remaining scene cloud".into(),
            ));
        }
        let Some(idx) = self.clouds.iter().position(|e| e.id == id) else {
            return Err(PccError::InvalidData(format!("Scene cloud {id} not found")));
        };
        let removed = self.clouds.remove(idx);
        if self.active_id == id {
            self.active_id = self.clouds[0].id;
        }
        Ok(removed)
    }
}

/// Validate a non-empty, control-character-free cloud display name.
pub fn validate_cloud_name(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(PccError::InvalidData("Cloud name cannot be empty".into()));
    }
    if trimmed.chars().any(|c| c.is_control()) {
        return Err(PccError::InvalidData(
            "Cloud name cannot contain control characters".into(),
        ));
    }
    Ok(trimmed.to_string())
}

/// Options controlling [`transform_cloud`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransformOptions {
    pub allow_coarse_origin: bool,
}

/// Report returned by [`transform_cloud`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransformResult {
    pub matrix: [[f64; 4]; 4],
    pub point_count: usize,
    pub old_origin_world: [f64; 3],
    pub new_origin_world: [f64; 3],
    pub max_half_extent_m: f64,
    pub worst_case_f32_error_m: f64,
    pub warnings: Vec<String>,
}

/// Options controlling in-memory [`merge_clouds`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MergeOptions {
    pub name: String,
    pub allow_coarse_origin: bool,
    pub allow_mixed_crs: bool,
}

impl Default for MergeOptions {
    fn default() -> Self {
        Self {
            name: "merged".into(),
            allow_coarse_origin: false,
            allow_mixed_crs: false,
        }
    }
}

/// Report returned by [`merge_clouds`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MergeResult {
    pub name: String,
    pub point_count: usize,
    pub origin_world: [f64; 3],
    pub max_half_extent_m: f64,
    pub worst_case_f32_error_m: f64,
    pub source_inputs: Vec<ReceiptTileInput>,
    pub warnings: Vec<String>,
}

/// Worst-case IEEE-754 `f32` rounding error (half-ULP) at magnitude `max_abs_m`.
#[inline]
pub fn f32_worst_case_error_m(max_abs_m: f64) -> f64 {
    let mag = max_abs_m.abs();
    if !mag.is_finite() || mag == 0.0 {
        return 0.0;
    }
    let f = mag as f32;
    let next = f32::from_bits(f.to_bits().saturating_add(1));
    ((next as f64) - (f as f64)) * 0.5
}

/// Validate a row-major 4×4 `f64` affine matrix:
/// - all 16 entries finite,
/// - bottom row `[m[3][0], m[3][1], m[3][2], m[3][3]] == [0, 0, 0, 1]` within `1e-12`,
/// - `|det(M₃ₓ₃)| >= 1e-12` (invertible / non-singular).
pub fn validate_affine_matrix4x4(m: &[[f64; 4]; 4]) -> Result<f64> {
    for (r, row) in m.iter().enumerate() {
        for (c, &val) in row.iter().enumerate() {
            if !val.is_finite() {
                return Err(PccError::InvalidData(format!(
                    "Transform matrix entry [{r}][{c}] must be finite"
                )));
            }
        }
    }
    let bot = m[3];
    if bot[0].abs() > AFFINE_EPS
        || bot[1].abs() > AFFINE_EPS
        || bot[2].abs() > AFFINE_EPS
        || (bot[3] - 1.0).abs() > AFFINE_EPS
    {
        return Err(PccError::InvalidData(format!(
            "Non-affine / projective transform rejected: bottom row must be [0, 0, 0, 1] (got [{:.6}, {:.6}, {:.6}, {:.6}])",
            bot[0], bot[1], bot[2], bot[3]
        )));
    }
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if !det.is_finite() || det.abs() < AFFINE_EPS {
        return Err(PccError::InvalidData(format!(
            "Singular transform matrix rejected: |det(M3x3)| = {:.3e} < {:.1e}",
            det.abs(),
            AFFINE_EPS
        )));
    }
    Ok(det)
}

/// Parse a row-major 4×4 matrix from whitespace/comma-separated text (ignoring `#` comment lines).
pub fn parse_matrix4x4_str(raw: &str) -> Result<[[f64; 4]; 4]> {
    let mut vals = Vec::with_capacity(16);
    for line in raw.lines() {
        let stripped = line.split('#').next().unwrap_or("").trim();
        if stripped.is_empty() {
            continue;
        }
        for tok in stripped.split(|c: char| c.is_whitespace() || c == ',') {
            if tok.is_empty() {
                continue;
            }
            let v = tok.parse::<f64>().map_err(|_| {
                PccError::InvalidData(format!(
                    "Invalid numeric entry in 4x4 matrix at index {}",
                    vals.len()
                ))
            })?;
            vals.push(v);
        }
    }
    if vals.len() != 16 {
        return Err(PccError::InvalidData(format!(
            "Expected 16 values for row-major 4x4 matrix, got {}",
            vals.len()
        )));
    }
    let mut m = [[0.0f64; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            m[r][c] = vals[r * 4 + c];
        }
    }
    let _ = validate_affine_matrix4x4(&m)?;
    Ok(m)
}

/// Read and validate a row-major 4×4 matrix file (regular files <= 64 KiB only).
pub fn parse_matrix4x4_file(path: &Path) -> Result<[[f64; 4]; 4]> {
    let meta = std::fs::symlink_metadata(path)?;
    if !meta.file_type().is_file() {
        return Err(PccError::InvalidData(
            "Matrix file must be a regular file (symlinks, devices, and FIFOs rejected)".into(),
        ));
    }
    if meta.len() > 65_536 {
        return Err(PccError::InvalidData(
            "Matrix file exceeds 64 KiB limit".into(),
        ));
    }
    let raw = std::fs::read_to_string(path)?;
    parse_matrix4x4_str(&raw)
}

/// Parse and affine-validate a JSON object containing `"matrix"` (4×4 nested array,
/// 16-element flat array, or whitespace/comma string) or `"matrix_file"` (file path).
pub fn parse_matrix4x4_json(params: &serde_json::Value) -> Result<[[f64; 4]; 4]> {
    if let Some(arr) = params.get("matrix").and_then(|v| v.as_array()) {
        if arr.len() == 4 && arr[0].is_array() {
            let mut m = [[0.0f64; 4]; 4];
            for (r, row_v) in arr.iter().enumerate() {
                let row = row_v.as_array().ok_or_else(|| {
                    PccError::InvalidData("matrix rows must be arrays of 4 numbers".into())
                })?;
                if row.len() != 4 {
                    return Err(PccError::InvalidData(
                        "matrix rows must have exactly 4 entries".into(),
                    ));
                }
                for (c, val) in row.iter().enumerate() {
                    m[r][c] = val.as_f64().ok_or_else(|| {
                        PccError::InvalidData("matrix entries must be numbers".into())
                    })?;
                }
            }
            let _ = validate_affine_matrix4x4(&m)?;
            return Ok(m);
        }
        if arr.len() == 16 {
            let mut m = [[0.0f64; 4]; 4];
            for (i, val) in arr.iter().enumerate() {
                m[i / 4][i % 4] = val.as_f64().ok_or_else(|| {
                    PccError::InvalidData("matrix entries must be numbers".into())
                })?;
            }
            let _ = validate_affine_matrix4x4(&m)?;
            return Ok(m);
        }
        return Err(PccError::InvalidData(
            "matrix must be a 4x4 nested array or 16-element flat array".into(),
        ));
    }
    if let Some(raw) = params.get("matrix").and_then(|v| v.as_str()) {
        return parse_matrix4x4_str(raw);
    }
    if let Some(path) = params.get("matrix_file").and_then(|v| v.as_str()) {
        return parse_matrix4x4_file(Path::new(path));
    }
    Err(PccError::InvalidData(
        "Missing 'matrix' or 'matrix_file' parameter".into(),
    ))
}

#[inline]
fn apply_affine_world(m: &[[f64; 4]; 4], p: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    ]
}

/// Apply an affine-validated 4×4 `f64` matrix to `cloud`, returning a **new** `PointCloud`
/// (leaving the caller's original `Arc<Vec<CloudPointGpu>>` untouched for bit-exact Tier 2 undo).
pub fn transform_cloud(
    cloud: &PointCloud,
    matrix: &[[f64; 4]; 4],
    opts: TransformOptions,
) -> Result<(PointCloud, TransformResult)> {
    let _det = validate_affine_matrix4x4(matrix)?;
    if cloud.points.is_empty() {
        return Err(PccError::InvalidData(
            "Cannot transform an empty point cloud".into(),
        ));
    }
    if !cloud.origin_world.is_finite() {
        return Err(PccError::InvalidData(
            "Cannot transform point cloud with non-finite origin_world".into(),
        ));
    }

    let old_origin = cloud.origin_world;
    let mut min_w = [f64::INFINITY; 3];
    let mut max_w = [f64::NEG_INFINITY; 3];
    for pt in cloud.points.iter() {
        let w = [
            old_origin.x + pt.pos[0] as f64,
            old_origin.y + pt.pos[1] as f64,
            old_origin.z + pt.pos[2] as f64,
        ];
        let tw = apply_affine_world(matrix, w);
        if !tw[0].is_finite() || !tw[1].is_finite() || !tw[2].is_finite() {
            return Err(PccError::InvalidData(
                "Transformed coordinate overflowed to non-finite value".into(),
            ));
        }
        for k in 0..3 {
            min_w[k] = min_w[k].min(tw[k]);
            max_w[k] = max_w[k].max(tw[k]);
        }
    }

    let new_origin = DVec3::new(
        0.5 * (min_w[0] + max_w[0]),
        0.5 * (min_w[1] + max_w[1]),
        0.5 * (min_w[2] + max_w[2]),
    );
    let max_half_extent_m = ((max_w[0] - min_w[0]) * 0.5)
        .max((max_w[1] - min_w[1]) * 0.5)
        .max((max_w[2] - min_w[2]) * 0.5);
    let worst_err = f32_worst_case_error_m(max_half_extent_m);
    let mut warnings = Vec::new();
    if max_half_extent_m > MAX_MERGE_HALF_EXTENT_M {
        if !opts.allow_coarse_origin {
            return Err(PccError::InvalidData(format!(
                "Transformed cloud half-extent ({max_half_extent_m:.2} m) exceeds {MAX_MERGE_HALF_EXTENT_M:.0} m sub-mm f32 limit (worst-case error {worst_err:.4} m). Pass --allow-coarse-origin to proceed."
            )));
        }
        warnings.push(format!(
            "transform_extent_exceeds_1mm_precision: half_extent_m={max_half_extent_m:.2}, worst_case_f32_error_m={worst_err:.6}"
        ));
    }

    let mut new_pts = Vec::with_capacity(cloud.points.len());
    for pt in cloud.points.iter() {
        let w = [
            old_origin.x + pt.pos[0] as f64,
            old_origin.y + pt.pos[1] as f64,
            old_origin.z + pt.pos[2] as f64,
        ];
        let tw = apply_affine_world(matrix, w);
        new_pts.push(CloudPointGpu {
            pos: [
                (tw[0] - new_origin.x) as f32,
                (tw[1] - new_origin.y) as f32,
                (tw[2] - new_origin.z) as f32,
            ],
            rgba: pt.rgba,
            packed_ic: pt.packed_ic,
        });
    }

    let bounds = CloudBounds {
        min_world: min_w,
        max_world: max_w,
        min_local: [
            (min_w[0] - new_origin.x) as f32,
            (min_w[1] - new_origin.y) as f32,
            (min_w[2] - new_origin.z) as f32,
        ],
        max_local: [
            (max_w[0] - new_origin.x) as f32,
            (max_w[1] - new_origin.y) as f32,
            (max_w[2] - new_origin.z) as f32,
        ],
    };

    let mut out = cloud.clone();
    out.origin_world = new_origin;
    out.bounds = bounds;
    out.points = Arc::new(new_pts);
    let r = [
        [matrix[0][0], matrix[0][1], matrix[0][2]],
        [matrix[1][0], matrix[1][1], matrix[1][2]],
        [matrix[2][0], matrix[2][1], matrix[2][2]],
    ];
    let c0_norm = (r[0][0] * r[0][0] + r[1][0] * r[1][0] + r[2][0] * r[2][0]).sqrt();
    let c1_norm = (r[0][1] * r[0][1] + r[1][1] * r[1][1] + r[2][1] * r[2][1]).sqrt();
    let c2_norm = (r[0][2] * r[0][2] + r[1][2] * r[1][2] + r[2][2] * r[2][2]).sqrt();
    let mean_scale = (c0_norm + c1_norm + c2_norm) / 3.0;
    let is_rigid_or_sim = (c0_norm - mean_scale).abs() < 1e-6
        && (c1_norm - mean_scale).abs() < 1e-6
        && (c2_norm - mean_scale).abs() < 1e-6
        && (r[0][0] * r[0][1] + r[1][0] * r[1][1] + r[2][0] * r[2][1]).abs() < 1e-6
        && (r[0][0] * r[0][2] + r[1][0] * r[1][2] + r[2][0] * r[2][2]).abs() < 1e-6
        && (r[0][1] * r[0][2] + r[1][1] * r[1][2] + r[2][1] * r[2][2]).abs() < 1e-6
        && _det > 0.0;
    let (method_label, recorded_transform) = if is_rigid_or_sim && mean_scale > 0.0 {
        let inv = 1.0 / mean_scale;
        let rot = [
            [r[0][0] * inv, r[0][1] * inv, r[0][2] * inv],
            [r[1][0] * inv, r[1][1] * inv, r[1][2] * inv],
            [r[2][0] * inv, r[2][1] * inv, r[2][2] * inv],
        ];
        (
            "affine_4x4",
            RigidTransform3d {
                rotation: rot,
                translation: [matrix[0][3], matrix[1][3], matrix[2][3]],
                scale: mean_scale,
                pivot_world: [0.0, 0.0, 0.0],
            },
        )
    } else {
        ("affine_4x4_general", RigidTransform3d::identity())
    };
    out.registration = Some(RegistrationProvenance {
        method: method_label.into(),
        transform: recorded_transform,
        dz_shift: None,
        before_rmse: 0.0,
        after_rmse: 0.0,
        before_rmse_z: None,
        after_rmse_z: None,
        control_count: 0,
        reference_file: None,
        reference_sha256: None,
        affine_matrix4x4: Some(*matrix),
        prior_registration: cloud.registration.clone().map(Box::new),
        worst_case_f32_error_m: Some(worst_err),
        input_tiles: cloud
            .registration
            .as_ref()
            .and_then(|reg| reg.input_tiles.clone()),
        applied_at_utc: now_utc_iso(),
    });

    let result = TransformResult {
        matrix: *matrix,
        point_count: out.points.len(),
        old_origin_world: old_origin.to_array(),
        new_origin_world: new_origin.to_array(),
        max_half_extent_m,
        worst_case_f32_error_m: worst_err,
        warnings,
    };
    Ok((out, result))
}

/// Merge two or more in-memory clouds into a composite [`PointCloud`] sharing the
/// `f64` union-AABB midpoint as `origin_world`.
pub fn merge_clouds(
    clouds: &[&PointCloud],
    opts: MergeOptions,
) -> Result<(PointCloud, MergeResult)> {
    if clouds.len() < 2 {
        return Err(PccError::InvalidData(
            "merge_clouds requires at least 2 clouds".into(),
        ));
    }
    let name = validate_cloud_name(&opts.name)?;
    let mut warnings = Vec::new();
    let base_crs = &clouds[0].crs;
    let mut union_min = [f64::INFINITY; 3];
    let mut union_max = [f64::NEG_INFINITY; 3];
    let mut total_pts = 0usize;
    let mut has_rgb = false;
    let mut has_cls = false;
    let mut source_inputs = Vec::with_capacity(clouds.len());

    for (idx, c) in clouds.iter().enumerate() {
        if c.points.is_empty() {
            return Err(PccError::InvalidData(format!(
                "Cannot merge empty cloud '{}'",
                c.name
            )));
        }
        if !c.origin_world.is_finite()
            || !c.bounds.min_world.iter().all(|v| v.is_finite())
            || !c.bounds.max_world.iter().all(|v| v.is_finite())
        {
            return Err(PccError::InvalidData(format!(
                "Cannot merge cloud '{}' with non-finite origin or bounds",
                c.name
            )));
        }
        if idx > 0 {
            if let Err(err) = validate_crs_compatible(base_crs, &c.crs) {
                if !opts.allow_mixed_crs {
                    return Err(err);
                }
                warnings.push(format!("mixed_crs_override: {}", c.name));
            }
        }
        let o = c.origin_world;
        for pt in c.points.iter() {
            let wx = o.x + pt.pos[0] as f64;
            let wy = o.y + pt.pos[1] as f64;
            let wz = o.z + pt.pos[2] as f64;
            if !wx.is_finite() || !wy.is_finite() || !wz.is_finite() {
                return Err(PccError::InvalidData(format!(
                    "Cannot merge cloud '{}' with non-finite point coordinates",
                    c.name
                )));
            }
            union_min[0] = union_min[0].min(wx);
            union_min[1] = union_min[1].min(wy);
            union_min[2] = union_min[2].min(wz);
            union_max[0] = union_max[0].max(wx);
            union_max[1] = union_max[1].max(wy);
            union_max[2] = union_max[2].max(wz);
        }
        total_pts = total_pts.saturating_add(c.points.len());
        has_rgb |= c.has_rgb;
        has_cls |= c.has_classifications;
        source_inputs.push(ReceiptTileInput {
            name: c.name.clone(),
            input_sha256: c.input_sha256.clone(),
            point_count: c.points.len(),
        });
    }

    let origin_world = DVec3::new(
        0.5 * (union_min[0] + union_max[0]),
        0.5 * (union_min[1] + union_max[1]),
        0.5 * (union_min[2] + union_max[2]),
    );
    let max_half_extent_m = ((union_max[0] - union_min[0]) * 0.5)
        .max((union_max[1] - union_min[1]) * 0.5)
        .max((union_max[2] - union_min[2]) * 0.5);
    let worst_err = f32_worst_case_error_m(max_half_extent_m);
    if max_half_extent_m > MAX_MERGE_HALF_EXTENT_M {
        if !opts.allow_coarse_origin {
            return Err(PccError::InvalidData(format!(
                "Merged half-extent ({max_half_extent_m:.2} m) exceeds {MAX_MERGE_HALF_EXTENT_M:.0} m sub-mm f32 limit (worst-case error {worst_err:.4} m). Keep separate SceneTree clouds, use streaming `pcc merge`, or pass --allow-coarse-origin."
            )));
        }
        warnings.push(format!(
            "merge_extent_exceeds_1mm_precision: half_extent_m={max_half_extent_m:.2}, worst_case_f32_error_m={worst_err:.6}"
        ));
    }

    let mut merged_pts = Vec::with_capacity(total_pts);
    for c in clouds {
        let o = c.origin_world;
        for pt in c.points.iter() {
            let wx = o.x + pt.pos[0] as f64;
            let wy = o.y + pt.pos[1] as f64;
            let wz = o.z + pt.pos[2] as f64;
            merged_pts.push(CloudPointGpu {
                pos: [
                    (wx - origin_world.x) as f32,
                    (wy - origin_world.y) as f32,
                    (wz - origin_world.z) as f32,
                ],
                rgba: pt.rgba,
                packed_ic: pt.packed_ic,
            });
        }
    }

    let bounds = CloudBounds {
        min_world: union_min,
        max_world: union_max,
        min_local: [
            (union_min[0] - origin_world.x) as f32,
            (union_min[1] - origin_world.y) as f32,
            (union_min[2] - origin_world.z) as f32,
        ],
        max_local: [
            (union_max[0] - origin_world.x) as f32,
            (union_max[1] - origin_world.y) as f32,
            (union_max[2] - origin_world.z) as f32,
        ],
    };

    let out = PointCloud {
        id: next_cloud_id(),
        source_path: None,
        input_sha256: None,
        name: name.clone(),
        is_demo: clouds.iter().all(|c| c.is_demo),
        origin_world,
        bounds,
        crs: base_crs.clone(),
        has_rgb,
        has_classifications: has_cls,
        points: Arc::new(merged_pts),
        registration: Some(RegistrationProvenance {
            method: "merge".into(),
            transform: RigidTransform3d::identity(),
            dz_shift: None,
            before_rmse: 0.0,
            after_rmse: 0.0,
            before_rmse_z: None,
            after_rmse_z: None,
            control_count: 0,
            reference_file: None,
            reference_sha256: None,
            affine_matrix4x4: None,
            prior_registration: None,
            worst_case_f32_error_m: Some(worst_err),
            input_tiles: Some(source_inputs.clone()),
            applied_at_utc: now_utc_iso(),
        }),
    };
    let result = MergeResult {
        name,
        point_count: total_pts,
        origin_world: origin_world.to_array(),
        max_half_extent_m,
        worst_case_f32_error_m: worst_err,
        source_inputs,
        warnings,
    };
    Ok((out, result))
}

pub(crate) fn apply_registration_receipt_defaults(
    receipt: &mut crate::Receipt,
    cloud: &PointCloud,
) {
    let Some(reg) = cloud.registration.as_ref() else {
        return;
    };
    if receipt.worst_case_f32_error_m.is_none() {
        receipt.worst_case_f32_error_m = reg.worst_case_f32_error_m;
    }
    if receipt.input_tiles.is_empty() {
        if let Some(tiles) = reg.input_tiles.as_ref().filter(|t| !t.is_empty()) {
            receipt.input_tiles = tiles.clone();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_cloud(name: &str, origin: [f64; 3], pts: &[[f32; 3]], units: &str) -> PointCloud {
        let mut min_w = [f64::INFINITY; 3];
        let mut max_w = [f64::NEG_INFINITY; 3];
        let mut gpu = Vec::with_capacity(pts.len());
        for p in pts {
            for k in 0..3 {
                let w = origin[k] + p[k] as f64;
                min_w[k] = min_w[k].min(w);
                max_w[k] = max_w[k].max(w);
            }
            gpu.push(CloudPointGpu::from_raw_intensity(
                *p,
                100,
                [200, 100, 50, 255],
                2,
            ));
        }
        PointCloud {
            id: next_cloud_id(),
            source_path: None,
            input_sha256: None,
            name: name.into(),
            is_demo: false,
            origin_world: DVec3::from_array(origin),
            bounds: CloudBounds {
                min_world: min_w,
                max_world: max_w,
                min_local: [
                    (min_w[0] - origin[0]) as f32,
                    (min_w[1] - origin[1]) as f32,
                    (min_w[2] - origin[2]) as f32,
                ],
                max_local: [
                    (max_w[0] - origin[0]) as f32,
                    (max_w[1] - origin[1]) as f32,
                    (max_w[2] - origin[2]) as f32,
                ],
            },
            crs: crate::CrsInfo {
                label: "EPSG:26911".into(),
                units: units.into(),
                wkt: None,
            },
            has_rgb: true,
            has_classifications: true,
            points: Arc::new(gpu),
            registration: None,
        }
    }

    #[test]
    fn affine_validation_rejects_projective_non_finite_and_singular_matrices() {
        let proj = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.001, 1.0],
        ];
        assert!(validate_affine_matrix4x4(&proj).is_err());

        let mut bad_w = proj;
        bad_w[3] = [0.0, 0.0, 0.0, 2.0];
        assert!(validate_affine_matrix4x4(&bad_w).is_err());

        let nan_m = [
            [f64::NAN, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        assert!(validate_affine_matrix4x4(&nan_m).is_err());

        let singular = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        assert!(validate_affine_matrix4x4(&singular).is_err());
    }

    #[test]
    fn transform_10x_scale_on_2km_cloud_fails_closed_then_reorigins_with_opt_in() {
        let c = make_cloud(
            "corridor2k",
            [500_000.0, 5_000_000.0, 600.0],
            &[[-1_000.0, 0.0, 0.0], [1_000.0, 0.0, 0.0]],
            "meters",
        );
        let scale10 = [
            [10.0, 0.0, 0.0, 0.0],
            [0.0, 10.0, 0.0, 0.0],
            [0.0, 0.0, 10.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let err = transform_cloud(&c, &scale10, TransformOptions::default())
            .expect_err("10 km half-extent should fail closed");
        assert!(err.to_string().contains("8192"), "got: {err}");

        let (out, res) = transform_cloud(
            &c,
            &scale10,
            TransformOptions {
                allow_coarse_origin: true,
            },
        )
        .expect("opt-in should succeed");
        assert!((res.max_half_extent_m - 10_000.0).abs() < 1e-6);
        assert_eq!(out.origin_world.x, 5_000_000.0);
        assert!(res
            .warnings
            .iter()
            .any(|w| w.starts_with("transform_extent_exceeds_1mm_precision")));
    }

    #[test]
    fn merge_100km_apart_fails_closed_unless_allow_coarse_origin() {
        let a = make_cloud("west", [0.0, 0.0, 0.0], &[[0.0, 0.0, 0.0]], "meters");
        let b = make_cloud("east", [100_000.0, 0.0, 0.0], &[[0.0, 0.0, 0.0]], "meters");
        let err = merge_clouds(&[&a, &b], MergeOptions::default())
            .expect_err("100 km merge should fail closed");
        assert!(err.to_string().contains("8192"), "got: {err}");

        let (merged, res) = merge_clouds(
            &[&a, &b],
            MergeOptions {
                name: "wide".into(),
                allow_coarse_origin: true,
                allow_mixed_crs: false,
            },
        )
        .expect("opt-in should merge");
        assert_eq!(merged.points.len(), 2);
        assert!((res.max_half_extent_m - 50_000.0).abs() < 1e-6);
        assert!(!res.warnings.is_empty());
    }

    #[test]
    fn scene_tree_supports_crud_and_refuses_deleting_last_cloud() {
        let a = make_cloud("a", [0.0, 0.0, 0.0], &[[0.0, 0.0, 0.0]], "meters");
        let a_id = a.id;
        let mut tree = SceneTree::new(a);
        assert!(tree.delete(a_id).is_err());

        let b_id = tree.clone_cloud(a_id, Some("b".into())).unwrap();
        assert_eq!(tree.len(), 2);
        tree.set_visibility(b_id, false).unwrap();
        assert!(!tree.get(b_id).unwrap().visible);
        tree.rename(b_id, "b_renamed").unwrap();
        assert_eq!(tree.get(b_id).unwrap().cloud.name, "b_renamed");
        tree.select(b_id).unwrap();
        assert_eq!(tree.active_id(), b_id);
        let removed = tree.delete(b_id).unwrap();
        assert_eq!(removed.id, b_id);
        assert_eq!(tree.active_id(), a_id);

        let empty = SceneTree::from_parts(Vec::new(), 0);
        assert!(empty.active().is_none());
    }

    #[test]
    fn align_then_transform_then_export_preserves_both_registrations() {
        let dir = std::env::temp_dir().join(format!("pcc_chain_prov_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut cloud = make_cloud(
            "scan",
            [100.0, 200.0, 10.0],
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            "meters",
        );
        cloud.registration = Some(RegistrationProvenance {
            method: "helmert_3d".into(),
            transform: RigidTransform3d::vertical_shift(0.5),
            dz_shift: Some(0.5),
            before_rmse: 0.25,
            after_rmse: 0.01,
            before_rmse_z: None,
            after_rmse_z: None,
            control_count: 4,
            reference_file: Some("ref.csv".into()),
            reference_sha256: Some("abc".into()),
            affine_matrix4x4: None,
            prior_registration: None,
            worst_case_f32_error_m: None,
            input_tiles: None,
            applied_at_utc: "2026-01-01T00:00:00Z".into(),
        });
        let sheared = [
            [1.0, 0.2, 0.0, 5.0],
            [0.0, 1.0, 0.0, 6.0],
            [0.0, 0.0, 1.0, 7.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let (xformed, _res) =
            transform_cloud(&cloud, &sheared, TransformOptions::default()).unwrap();
        let reg = xformed.registration.as_ref().unwrap();
        assert_eq!(reg.method, "affine_4x4_general");
        assert_eq!(reg.transform, RigidTransform3d::identity());
        assert_eq!(reg.affine_matrix4x4, Some(sheared));
        assert_eq!(
            reg.prior_registration.as_ref().unwrap().method,
            "helmert_3d"
        );

        let out_las = dir.join("chained.las");
        let rec_path = crate::receipt_path_for_export(&out_las);
        crate::export_cloud_las_laz(&xformed, &out_las, u32::MAX, None).unwrap();
        crate::write_export_receipt_with_meta(
            &xformed,
            &out_las,
            &crate::QaQueue::default(),
            &rec_path,
            &crate::ExportReceiptMeta::default(),
        )
        .unwrap();
        let rec: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&rec_path).unwrap()).unwrap();
        assert_eq!(rec["registration"]["method"], "affine_4x4_general");
        assert!(rec["registration"]["affine_matrix4x4"].is_array());
        assert_eq!(
            rec["registration"]["prior_registration"]["method"],
            "helmert_3d"
        );
        assert!(rec["worst_case_f32_error_m"].as_f64().is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn merge_clouds_then_export_preserves_input_tiles_and_error_bound() {
        let dir = std::env::temp_dir().join(format!("pcc_merge_prov_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut a = make_cloud("tile_a", [0.0, 0.0, 0.0], &[[0.0, 0.0, 0.0]], "meters");
        a.input_sha256 = Some("1111".into());
        let mut b = make_cloud("tile_b", [10.0, 0.0, 0.0], &[[0.0, 0.0, 0.0]], "meters");
        b.input_sha256 = Some("2222".into());
        let (merged, _res) = merge_clouds(&[&a, &b], MergeOptions::default()).unwrap();

        let out_las = dir.join("merged.las");
        let rec_path = crate::receipt_path_for_export(&out_las);
        crate::export_cloud_las_laz(&merged, &out_las, u32::MAX, None).unwrap();
        crate::write_export_receipt_with_meta(
            &merged,
            &out_las,
            &crate::QaQueue::default(),
            &rec_path,
            &crate::ExportReceiptMeta::default(),
        )
        .unwrap();
        let rec: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&rec_path).unwrap()).unwrap();
        let tiles = rec["input_tiles"].as_array().unwrap();
        assert_eq!(tiles.len(), 2);
        assert_eq!(tiles[0]["name"], "tile_a");
        assert_eq!(tiles[1]["name"], "tile_b");
        assert!(rec["worst_case_f32_error_m"].as_f64().is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn similarity_2x_transform_stores_orthonormal_rotation_without_double_scaling() {
        let cloud = make_cloud(
            "sim",
            [10.0, 20.0, 30.0],
            &[[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]],
            "meters",
        );
        // 2x uniform scale + 90-degree Z rotation + translation [1, 2, 3].
        let m = [
            [0.0, -2.0, 0.0, 1.0],
            [2.0, 0.0, 0.0, 2.0],
            [0.0, 0.0, 2.0, 3.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let (xformed, _res) = transform_cloud(&cloud, &m, TransformOptions::default()).unwrap();
        let reg = xformed.registration.as_ref().unwrap();
        assert_eq!(reg.method, "affine_4x4");
        assert!((reg.transform.scale - 2.0).abs() < 1e-12);
        let rot = reg.transform.rotation;
        for (c, _) in rot.iter().enumerate() {
            let norm =
                (rot[0][c] * rot[0][c] + rot[1][c] * rot[1][c] + rot[2][c] * rot[2][c]).sqrt();
            assert!((norm - 1.0).abs() < 1e-12, "column {c} norm={norm}");
        }
        let p = [11.0, 22.0, 33.0];
        let got = reg.transform.transform_point_world(p);
        let exp = apply_affine_world(&m, p);
        for k in 0..3 {
            assert!(
                (got[k] - exp[k]).abs() < 1e-9,
                "axis {k}: got={} exp={}",
                got[k],
                exp[k]
            );
        }
    }

    #[test]
    fn parse_matrix_hides_bad_token_and_rejects_special_files() {
        let err = parse_matrix4x4_str("-----BEGIN PRIVATE KEY-----").unwrap_err();
        assert!(!err.to_string().contains("BEGIN"), "leaked token: {err}");
        #[cfg(unix)]
        {
            let dev_err = parse_matrix4x4_file(Path::new("/dev/zero")).unwrap_err();
            assert!(dev_err.to_string().contains("regular file"), "{dev_err}");
        }
    }
}
