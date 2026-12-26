//! Deterministic sensor-profile routing (`mls` vs `airborne`) matching `corridor/profiles.py`.
//!
//! Routes dense mobile/terrestrial LiDAR (continuous multi-level intensity, `>= 50 pts/m^2`,
//! `>= 30%` 10 cm BEV occupancy on the occupied 1 m^2 footprint) to `Mls` (`v6.2-multiclass`),
//! and sparser airborne/3DEP/UAV or discrete/binary/missing-intensity clouds (e.g. Geiger-mode)
//! to `Airborne` (`v7-any-sensor`).

use crate::bev::{meters_per_linear_unit, BevPoint, BevScene};
use crate::PointCloud;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

pub const MANIFEST_FILENAME: &str = "model-manifest.json";
pub const MLS_MIN_DENSITY_PTS_PER_M2: f64 = 50.0;
pub const MLS_MIN_OCC_10CM_PCT: f64 = 30.0;
const MAX_INTENSITY_SAMPLE: usize = 65_536;

/// Requested sensor profile (`auto`, `mls`, or `airborne`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SensorProfile {
    #[default]
    Auto,
    Mls,
    Airborne,
}

impl SensorProfile {
    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "mls" => Some(Self::Mls),
            "airborne" => Some(Self::Airborne),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Mls => "mls",
            Self::Airborne => "airborne",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Mls => "MLS",
            Self::Airborne => "Airborne",
        }
    }
}

/// Concrete resolved model profile (`mls` or `airborne`, never `auto`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ResolvedProfile {
    Mls,
    Airborne,
}

impl ResolvedProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mls => "mls",
            Self::Airborne => "airborne",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Mls => "MLS",
            Self::Airborne => "Airborne",
        }
    }

    pub fn model_subdir(self) -> &'static str {
        match self {
            Self::Mls => "corridor",
            Self::Airborne => "corridor-airborne",
        }
    }
}

/// Quantitative metrics inspected during deterministic sensor-profile routing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SensorProfileMetrics {
    pub point_count: usize,
    pub footprint_m2: f64,
    pub pts_per_m2: f64,
    pub occ_10cm_pct: f64,
    pub has_continuous_intensity: bool,
    pub unique_positive_intensities: usize,
    pub min_mls_density_pts_per_m2: f64,
    pub min_mls_occ_10cm_pct: f64,
}

/// Result of deterministic sensor-profile routing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SensorProfileDecision {
    pub profile: ResolvedProfile,
    pub requested: SensorProfile,
    pub overridden: bool,
    pub reason: String,
    pub metrics: SensorProfileMetrics,
}

fn percentile_sorted(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = (pct / 100.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn count_unique_sorted(sorted: &[f64]) -> usize {
    let mut uniq = 0usize;
    let mut prev: Option<u64> = None;
    for &v in sorted {
        let bits = v.to_bits();
        if prev != Some(bits) {
            uniq += 1;
            prev = Some(bits);
        }
    }
    uniq
}

/// Check whether intensity values are continuous multi-level (MLS) vs missing/binary/discrete.
///
/// Matches `corridor/profiles.py::inspect_intensity_continuity` and
/// `corridor/bev.py::detect_continuous_intensity`:
/// at least 5 positive finite values, `p95 > p5`, and more than 4 unique positive values
/// (evaluated on a deterministic stride-subsampled slice of at most 65,536 values).
pub fn inspect_intensity_continuity(values: &[f64]) -> (bool, usize) {
    let mut pos: Vec<f64> = values
        .iter()
        .copied()
        .filter(|&v| v.is_finite() && v > 0.0)
        .collect();
    if pos.len() < 5 {
        pos.sort_unstable_by(|a, b| a.total_cmp(b));
        return (false, count_unique_sorted(&pos));
    }
    if pos.len() > MAX_INTENSITY_SAMPLE {
        let step = pos.len() / MAX_INTENSITY_SAMPLE;
        pos = pos.into_iter().step_by(step).collect();
    }
    pos.sort_unstable_by(|a, b| a.total_cmp(b));
    let uniq = count_unique_sorted(&pos);
    let p5 = percentile_sorted(&pos, 5.0);
    let p95 = percentile_sorted(&pos, 95.0);
    if p95 <= p5 {
        return (false, uniq);
    }
    (uniq > 4, uniq)
}

/// Return `true` when `scene.voxel_top` has continuous multi-level intensity, matching
/// `corridor/bev.py::detect_continuous_intensity`.
pub fn detect_continuous_intensity_scene(scene: &BevScene) -> bool {
    inspect_intensity_continuity(&scene.voxel_top).0
}

#[allow(clippy::too_many_arguments)]
fn decide_from_metrics(
    requested: SensorProfile,
    point_count: usize,
    footprint_m2: f64,
    pts_per_m2: f64,
    occ_10cm_pct: f64,
    has_continuous_intensity: bool,
    unique_positive_intensities: usize,
    min_mls_density_pts_per_m2: f64,
    min_mls_occ_10cm_pct: f64,
) -> SensorProfileDecision {
    let metrics = SensorProfileMetrics {
        point_count,
        footprint_m2: (footprint_m2 * 100.0).round() / 100.0,
        pts_per_m2: (pts_per_m2 * 100.0).round() / 100.0,
        occ_10cm_pct: (occ_10cm_pct * 10.0).round() / 10.0,
        has_continuous_intensity,
        unique_positive_intensities,
        min_mls_density_pts_per_m2,
        min_mls_occ_10cm_pct,
    };

    match requested {
        SensorProfile::Mls => {
            return SensorProfileDecision {
                profile: ResolvedProfile::Mls,
                requested,
                overridden: true,
                reason: "explicit profile override: mls".into(),
                metrics,
            };
        }
        SensorProfile::Airborne => {
            return SensorProfileDecision {
                profile: ResolvedProfile::Airborne,
                requested,
                overridden: true,
                reason: "explicit profile override: airborne".into(),
                metrics,
            };
        }
        SensorProfile::Auto => {}
    }

    let mut airborne_reasons = Vec::new();
    if !has_continuous_intensity {
        airborne_reasons.push(format!(
            "discrete_or_missing_intensity(unique_pos={unique_positive_intensities})"
        ));
    }
    if pts_per_m2 < min_mls_density_pts_per_m2 {
        airborne_reasons.push(format!(
            "low_point_density({pts_per_m2:.1}<{min_mls_density_pts_per_m2:.0}pts/m2)"
        ));
    }
    if occ_10cm_pct < min_mls_occ_10cm_pct {
        airborne_reasons.push(format!(
            "low_10cm_occupancy({occ_10cm_pct:.1}%<{min_mls_occ_10cm_pct:.0}%)"
        ));
    }

    if !airborne_reasons.is_empty() {
        return SensorProfileDecision {
            profile: ResolvedProfile::Airborne,
            requested: SensorProfile::Auto,
            overridden: false,
            reason: airborne_reasons.join("; "),
            metrics,
        };
    }

    SensorProfileDecision {
        profile: ResolvedProfile::Mls,
        requested: SensorProfile::Auto,
        overridden: false,
        reason: format!(
            "dense_continuous_mls({pts_per_m2:.1}pts/m2,{occ_10cm_pct:.1}%occ,continuous_intensity)"
        ),
        metrics,
    }
}

/// Detect sensor profile from an already-built `BevScene` (matches `corridor/profiles.py::detect_sensor_profile_scene`).
pub fn detect_sensor_profile_scene(
    scene: &BevScene,
    requested: SensorProfile,
) -> SensorProfileDecision {
    let cols = &scene.columns;
    let n_cells = cols.ix.len();
    let n_pts = cols.n.iter().sum::<f64>().round() as usize;
    let mut bins: HashSet<(i64, i64)> = HashSet::with_capacity(n_cells / 16 + 1);
    for c in 0..n_cells {
        bins.insert((cols.ix[c].div_euclid(10), cols.iy[c].div_euclid(10)));
    }
    let footprint_m2 = bins.len() as f64;
    let pts_per_m2 = n_pts as f64 / footprint_m2.max(1.0);
    let occ_10cm_pct = (n_cells as f64 / (footprint_m2 * 100.0).max(1.0)) * 100.0;
    let (has_cont, uniq_pos) = inspect_intensity_continuity(&scene.voxel_top);

    decide_from_metrics(
        requested,
        n_pts,
        footprint_m2,
        pts_per_m2,
        occ_10cm_pct,
        has_cont,
        uniq_pos,
        MLS_MIN_DENSITY_PTS_PER_M2,
        MLS_MIN_OCC_10CM_PCT,
    )
}

/// Deterministically route raw metric `BevPoint`s to `Mls` or `Airborne`
/// (matches `corridor/profiles.py::detect_sensor_profile`).
pub fn detect_sensor_profile(
    points: &[BevPoint],
    requested: SensorProfile,
) -> SensorProfileDecision {
    let n_pts = points.len();
    let intensities: Vec<f64> = points.iter().map(|p| p.intensity).collect();
    let (has_cont, uniq_pos) = inspect_intensity_continuity(&intensities);
    if n_pts == 0 {
        return decide_from_metrics(
            requested,
            0,
            0.0,
            0.0,
            0.0,
            has_cont,
            uniq_pos,
            MLS_MIN_DENSITY_PTS_PER_M2,
            MLS_MIN_OCC_10CM_PCT,
        );
    }

    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    for p in points {
        if p.x.is_finite() && p.y.is_finite() {
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
        }
    }
    let mut cells: HashSet<(i64, i64)> = HashSet::with_capacity(n_pts.min(250_000));
    let mut bins: HashSet<(i64, i64)> = HashSet::with_capacity((n_pts / 50).clamp(16, 65_536));
    for p in points {
        if !p.x.is_finite() || !p.y.is_finite() {
            continue;
        }
        let ix = ((p.x - min_x) / 0.1).floor() as i64;
        let iy = ((p.y - min_y) / 0.1).floor() as i64;
        cells.insert((ix, iy));
        bins.insert((ix.div_euclid(10), iy.div_euclid(10)));
    }
    let footprint_m2 = bins.len() as f64;
    let pts_per_m2 = n_pts as f64 / footprint_m2.max(1.0);
    let occ_10cm_pct = (cells.len() as f64 / (footprint_m2 * 100.0).max(1.0)) * 100.0;

    decide_from_metrics(
        requested,
        n_pts,
        footprint_m2,
        pts_per_m2,
        occ_10cm_pct,
        has_cont,
        uniq_pos,
        MLS_MIN_DENSITY_PTS_PER_M2,
        MLS_MIN_OCC_10CM_PCT,
    )
}

/// Deterministically route a loaded `PointCloud` to `Mls` or `Airborne`.
pub fn detect_sensor_profile_cloud(
    cloud: &PointCloud,
    requested: SensorProfile,
) -> SensorProfileDecision {
    let scale = meters_per_linear_unit(&cloud.crs.units);
    let o = cloud.origin_world;
    let pts: Vec<BevPoint> = cloud
        .points
        .iter()
        .map(|p| BevPoint {
            x: (o.x + p.pos[0] as f64) * scale,
            y: (o.y + p.pos[1] as f64) * scale,
            z: (o.z + p.pos[2] as f64) * scale,
            intensity: p.raw_intensity() as f64,
            rgb: None,
        })
        .collect();
    detect_sensor_profile(&pts, requested)
}

fn has_manifest(dir: &Path) -> bool {
    dir.join(MANIFEST_FILENAME).is_file()
}

/// Root platform user data directory where native corridor ONNX model folders live.
pub fn platform_models_root_dir() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .map(|d| d.join("pointcloudcraft").join("models"))
    }
    #[cfg(target_os = "macos")]
    {
        std::env::var_os("HOME").map(PathBuf::from).map(|h| {
            h.join("Library")
                .join("Application Support")
                .join("pointcloudcraft")
                .join("models")
        })
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
            return Some(PathBuf::from(xdg).join("pointcloudcraft").join("models"));
        }
        std::env::var_os("HOME").map(PathBuf::from).map(|h| {
            h.join(".local")
                .join("share")
                .join("pointcloudcraft")
                .join("models")
        })
    }
}

/// Default platform user data directory for a specific sensor profile's ONNX model bundle.
pub fn platform_model_data_dir_for_profile(profile: ResolvedProfile) -> Option<PathBuf> {
    platform_models_root_dir().map(|d| d.join(profile.model_subdir()))
}

/// Default platform user data directory where native corridor MLS ONNX models are stored.
pub fn platform_model_data_dir() -> Option<PathBuf> {
    platform_model_data_dir_for_profile(ResolvedProfile::Mls)
}

/// Discover a local native ONNX model directory containing `model-manifest.json` (MLS default).
pub fn discover_native_model_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    discover_native_model_dir_exact(explicit, ResolvedProfile::Mls)
}

/// Discover the exact model directory for a specific `ResolvedProfile` without cross-profile fallback.
pub fn discover_native_model_dir_exact(
    explicit: Option<&Path>,
    profile: ResolvedProfile,
) -> Option<PathBuf> {
    if let Some(dir) = explicit {
        if has_manifest(dir) {
            return Some(dir.to_path_buf());
        }
    }
    let env_key = match profile {
        ResolvedProfile::Mls => "PCC_MODEL_DIR",
        ResolvedProfile::Airborne => "PCC_AIRBORNE_MODEL_DIR",
    };
    if let Ok(raw) = std::env::var(env_key) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if has_manifest(&p) {
                return Some(p);
            }
        }
    }
    let subdir = profile.model_subdir();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            let candidate = exe_dir.join("models").join(subdir);
            if has_manifest(&candidate) {
                return Some(candidate);
            }
        }
    }
    if let Some(data_dir) = platform_model_data_dir_for_profile(profile) {
        if has_manifest(&data_dir) {
            return Some(data_dir);
        }
    }
    None
}

/// Discover a native ONNX model directory for `profile`, with graceful fallback to the other
/// installed profile bundle (returning a human-readable fallback note when falling back).
pub fn discover_native_model_dir_for_profile(
    explicit: Option<&Path>,
    profile: ResolvedProfile,
) -> Option<(PathBuf, ResolvedProfile, Option<String>)> {
    if let Some(dir) = explicit {
        if has_manifest(dir) {
            return Some((dir.to_path_buf(), profile, None));
        }
    }
    if let Some(dir) = discover_native_model_dir_exact(None, profile) {
        return Some((dir, profile, None));
    }
    let fallback = match profile {
        ResolvedProfile::Airborne => ResolvedProfile::Mls,
        ResolvedProfile::Mls => ResolvedProfile::Airborne,
    };
    if let Some(dir) = discover_native_model_dir_exact(None, fallback) {
        let note = format!(
            "{} ONNX bundle (models/{}) not installed; falling back to {} bundle (models/{})",
            profile.display_name(),
            profile.model_subdir(),
            fallback.display_name(),
            fallback.model_subdir(),
        );
        return Some((dir, fallback, Some(note)));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bev::build_bev_scene;

    fn dense_mls_points(binary_intensity: bool) -> Vec<BevPoint> {
        let mut pts = Vec::new();
        // 4 m x 4 m patch at 10 cm spacing (100 pts/m^2, 100% 10 cm occupancy)
        for ix in 0..40 {
            for iy in 0..40 {
                let inten = if binary_intensity {
                    if (ix + iy) % 2 == 0 {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    20.0 + ((ix * 7 + iy * 13) % 200) as f64
                };
                pts.push(BevPoint {
                    x: ix as f64 * 0.10 + 0.05,
                    y: iy as f64 * 0.10 + 0.05,
                    z: 10.0,
                    intensity: inten,
                    rgb: None,
                });
            }
        }
        pts
    }

    fn sparse_3dep_points() -> Vec<BevPoint> {
        let mut pts = Vec::new();
        // 10 m x 10 m patch at 0.35 m spacing (~8 pts/m^2, ~8% 10 cm occupancy) with continuous intensity
        for ix in 0..28 {
            for iy in 0..28 {
                pts.push(BevPoint {
                    x: ix as f64 * 0.35 + 0.05,
                    y: iy as f64 * 0.35 + 0.05,
                    z: 10.0,
                    intensity: 50.0 + ((ix * 11 + iy * 5) % 180) as f64,
                    rgb: None,
                });
            }
        }
        pts
    }

    #[test]
    fn routes_dense_continuous_mls_to_mls() {
        let pts = dense_mls_points(false);
        let d = detect_sensor_profile(&pts, SensorProfile::Auto);
        assert_eq!(d.profile, ResolvedProfile::Mls);
        assert!(!d.overridden);
        assert!(d.metrics.has_continuous_intensity);
        assert!(d.metrics.pts_per_m2 >= MLS_MIN_DENSITY_PTS_PER_M2);
        assert!(d.metrics.occ_10cm_pct >= MLS_MIN_OCC_10CM_PCT);

        let scene = build_bev_scene(&pts, false).expect("scene");
        let ds = detect_sensor_profile_scene(&scene, SensorProfile::Auto);
        assert_eq!(ds.profile, ResolvedProfile::Mls);
        assert!(detect_continuous_intensity_scene(&scene));
    }

    #[test]
    fn routes_binary_geiger_dense_cloud_to_airborne() {
        let pts = dense_mls_points(true);
        let d = detect_sensor_profile(&pts, SensorProfile::Auto);
        assert_eq!(d.profile, ResolvedProfile::Airborne);
        assert!(!d.metrics.has_continuous_intensity);
        assert!(d.reason.contains("discrete_or_missing_intensity"));

        let scene = build_bev_scene(&pts, false).expect("scene");
        let ds = detect_sensor_profile_scene(&scene, SensorProfile::Auto);
        assert_eq!(ds.profile, ResolvedProfile::Airborne);
        assert!(!detect_continuous_intensity_scene(&scene));
    }

    #[test]
    fn routes_sparse_3dep_cloud_to_airborne() {
        let pts = sparse_3dep_points();
        let d = detect_sensor_profile(&pts, SensorProfile::Auto);
        assert_eq!(d.profile, ResolvedProfile::Airborne);
        assert!(d.metrics.has_continuous_intensity);
        assert!(d.metrics.pts_per_m2 < MLS_MIN_DENSITY_PTS_PER_M2);
        assert!(d.metrics.occ_10cm_pct < MLS_MIN_OCC_10CM_PCT);
        assert!(d.reason.contains("low_point_density"));
        assert!(d.reason.contains("low_10cm_occupancy"));
    }

    #[test]
    fn explicit_overrides_always_win() {
        let sparse = sparse_3dep_points();
        let force_mls = detect_sensor_profile(&sparse, SensorProfile::Mls);
        assert_eq!(force_mls.profile, ResolvedProfile::Mls);
        assert!(force_mls.overridden);
        assert_eq!(force_mls.requested, SensorProfile::Mls);

        let dense = dense_mls_points(false);
        let force_air = detect_sensor_profile(&dense, SensorProfile::Airborne);
        assert_eq!(force_air.profile, ResolvedProfile::Airborne);
        assert!(force_air.overridden);
        assert_eq!(force_air.requested, SensorProfile::Airborne);
    }
}
