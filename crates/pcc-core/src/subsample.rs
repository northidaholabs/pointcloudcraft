//! Point-cloud subsampling: random (count or percent), spatial minimum spacing, and voxel grid.
//!
//! Selection keeps original returns. Attributes travel with the kept point. Streaming
//! sinks hold only the kept set (plus a voxel or spacing hash), so large LAS/LAZ/COPC
//! files do not need a full in-memory copy of the source.

use crate::cloud::next_cloud_id;
use crate::{CloudBounds, CloudPointGpu, CrsInfo, PccError, PointCloud, Result};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

/// Default deterministic seed for random subsampling.
pub const DEFAULT_SUBSAMPLE_SEED: u64 = 1;

/// Hard cap so a random count request cannot overflow typical survey clouds.
pub const MAX_SUBSAMPLE_COUNT: usize = 500_000_000;

/// One kept return with the attributes PCC preserves through subsampling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubsamplePoint {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub intensity: u16,
    pub classification: u8,
    pub rgba: [u8; 4],
    pub gps_time: Option<f64>,
    pub has_rgb: bool,
}

/// Subsampling method and its required parameter.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum SubsampleMethod {
    RandomCount {
        count: usize,
        #[serde(default = "default_seed")]
        seed: u64,
    },
    RandomPercent {
        percent: f64,
        #[serde(default = "default_seed")]
        seed: u64,
    },
    Spatial {
        min_distance: f64,
    },
    Voxel {
        voxel_size: f64,
    },
}

fn default_seed() -> u64 {
    DEFAULT_SUBSAMPLE_SEED
}

impl SubsampleMethod {
    pub fn parse(
        method: &str,
        count: Option<usize>,
        percent: Option<f64>,
        min_distance: Option<f64>,
        voxel_size: Option<f64>,
        seed: Option<u64>,
    ) -> Result<Self> {
        let seed = seed.unwrap_or(DEFAULT_SUBSAMPLE_SEED);
        match method.trim().to_ascii_lowercase().as_str() {
            "random" | "random_count" | "count" => {
                let count = count.ok_or_else(|| {
                    PccError::InvalidData("random subsampling requires a target count".into())
                })?;
                Ok(Self::RandomCount { count, seed })
            }
            "random_percent" | "percent" => {
                let percent = percent.ok_or_else(|| {
                    PccError::InvalidData("random percent subsampling requires percent".into())
                })?;
                Ok(Self::RandomPercent { percent, seed })
            }
            "spatial" | "min_distance" | "spacing" => {
                let min_distance = min_distance.ok_or_else(|| {
                    PccError::InvalidData(
                        "spatial subsampling requires minimum point spacing".into(),
                    )
                })?;
                Ok(Self::Spatial { min_distance })
            }
            "voxel" | "voxel_grid" | "grid" => {
                let voxel_size = voxel_size.ok_or_else(|| {
                    PccError::InvalidData("voxel subsampling requires voxel_size".into())
                })?;
                Ok(Self::Voxel { voxel_size })
            }
            other => Err(PccError::InvalidData(format!(
                "Unknown subsample method '{other}' (expected random, random_percent, spatial, or voxel)"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::RandomCount { .. } => "random",
            Self::RandomPercent { .. } => "random_percent",
            Self::Spatial { .. } => "spatial",
            Self::Voxel { .. } => "voxel",
        }
    }

    pub fn validate(self) -> Result<Self> {
        match self {
            Self::RandomCount { count, seed } => {
                if count == 0 || count > MAX_SUBSAMPLE_COUNT {
                    return Err(PccError::InvalidData(format!(
                        "random count must be between 1 and {MAX_SUBSAMPLE_COUNT}"
                    )));
                }
                Ok(Self::RandomCount { count, seed })
            }
            Self::RandomPercent { percent, seed } => {
                if !percent.is_finite() || percent <= 0.0 || percent > 100.0 {
                    return Err(PccError::InvalidData(
                        "random percent must be finite and in (0, 100]".into(),
                    ));
                }
                Ok(Self::RandomPercent { percent, seed })
            }
            Self::Spatial { min_distance } => {
                if !min_distance.is_finite() || min_distance <= 0.0 {
                    return Err(PccError::InvalidData(
                        "spatial minimum spacing must be finite and greater than 0".into(),
                    ));
                }
                Ok(Self::Spatial { min_distance })
            }
            Self::Voxel { voxel_size } => {
                if !voxel_size.is_finite() || voxel_size <= 0.0 {
                    return Err(PccError::InvalidData(
                        "voxel size must be finite and greater than 0".into(),
                    ));
                }
                Ok(Self::Voxel { voxel_size })
            }
        }
    }
}

/// Counts reported after a subsample pass.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubsampleStats {
    pub method: String,
    pub input_count: u64,
    pub output_count: u64,
}

/// Incremental selector used by both in-memory and streamed readers.
pub struct SubsampleSink {
    method: SubsampleMethod,
    seen_count: usize,
    input_count: u64,
    remaining_input: u64,
    remaining_keep: u64,
    rng: u64,
    kept: Vec<SubsamplePoint>,
    kept_indices: Vec<usize>,
    voxels: HashMap<(i64, i64, i64), usize>,
    spatial_cells: HashMap<(i64, i64, i64), Vec<usize>>,
}

impl SubsampleSink {
    /// `expected_points` is required for random methods so selection can stream in one pass.
    pub fn new(method: SubsampleMethod, expected_points: u64) -> Result<Self> {
        let method = method.validate()?;
        let remaining_keep = match method {
            SubsampleMethod::RandomCount { count, .. } => (count as u64).min(expected_points),
            SubsampleMethod::RandomPercent { percent, .. } => {
                let raw = ((expected_points as f64) * percent / 100.0).round() as u64;
                raw.clamp(1, expected_points.max(1))
            }
            SubsampleMethod::Spatial { .. } | SubsampleMethod::Voxel { .. } => 0,
        };
        let seed = match method {
            SubsampleMethod::RandomCount { seed, .. }
            | SubsampleMethod::RandomPercent { seed, .. } => seed.max(1),
            _ => 1,
        };
        Ok(Self {
            method,
            seen_count: 0,
            input_count: 0,
            remaining_input: expected_points,
            remaining_keep,
            rng: seed,
            kept: Vec::new(),
            kept_indices: Vec::new(),
            voxels: HashMap::new(),
            spatial_cells: HashMap::new(),
        })
    }

    pub fn consider(&mut self, pt: SubsamplePoint) {
        let idx = self.seen_count;
        self.seen_count = self.seen_count.saturating_add(1);
        self.consider_indexed(idx, pt);
    }

    pub fn consider_indexed(&mut self, src_idx: usize, pt: SubsamplePoint) {
        if !pt.x.is_finite() || !pt.y.is_finite() || !pt.z.is_finite() {
            return;
        }
        self.input_count = self.input_count.saturating_add(1);
        match self.method {
            SubsampleMethod::RandomCount { .. } | SubsampleMethod::RandomPercent { .. } => {
                self.consider_random(src_idx, pt);
            }
            SubsampleMethod::Spatial { min_distance } => {
                self.consider_spatial(src_idx, pt, min_distance);
            }
            SubsampleMethod::Voxel { voxel_size } => {
                self.consider_voxel(src_idx, pt, voxel_size);
            }
        }
    }

    fn consider_random(&mut self, src_idx: usize, pt: SubsamplePoint) {
        if self.remaining_keep == 0 {
            self.remaining_input = self.remaining_input.saturating_sub(1);
            return;
        }
        let remaining_input = self.remaining_input.max(1);
        let take = if self.remaining_keep >= remaining_input {
            true
        } else {
            let draw = next_unit_f64(&mut self.rng);
            draw * (remaining_input as f64) < (self.remaining_keep as f64)
        };
        if take {
            self.kept.push(pt);
            self.kept_indices.push(src_idx);
            self.remaining_keep -= 1;
        }
        self.remaining_input = self.remaining_input.saturating_sub(1);
    }

    fn consider_spatial(&mut self, src_idx: usize, pt: SubsamplePoint, min_distance: f64) {
        let cell = cell_key(pt.x, pt.y, pt.z, min_distance);
        let min_d2 = min_distance * min_distance;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let key = (cell.0 + dx, cell.1 + dy, cell.2 + dz);
                    if let Some(idxs) = self.spatial_cells.get(&key) {
                        for &idx in idxs {
                            let other = self.kept[idx];
                            let ddx = pt.x - other.x;
                            let ddy = pt.y - other.y;
                            let ddz = pt.z - other.z;
                            if ddx * ddx + ddy * ddy + ddz * ddz < min_d2 {
                                return;
                            }
                        }
                    }
                }
            }
        }
        let idx = self.kept.len();
        self.kept.push(pt);
        self.kept_indices.push(src_idx);
        self.spatial_cells.entry(cell).or_default().push(idx);
    }

    fn consider_voxel(&mut self, src_idx: usize, pt: SubsamplePoint, voxel_size: f64) {
        let key = cell_key(pt.x, pt.y, pt.z, voxel_size);
        let dist2 = voxel_center_dist2(pt.x, pt.y, pt.z, key, voxel_size);
        if let Some(&idx) = self.voxels.get(&key) {
            let current = self.kept[idx];
            let current_d2 = voxel_center_dist2(current.x, current.y, current.z, key, voxel_size);
            if dist2 < current_d2 {
                self.kept[idx] = pt;
                self.kept_indices[idx] = src_idx;
            }
            return;
        }
        let idx = self.kept.len();
        self.kept.push(pt);
        self.kept_indices.push(src_idx);
        self.voxels.insert(key, idx);
    }

    pub fn finish_with_indices(self) -> (Vec<SubsamplePoint>, Vec<usize>, SubsampleStats) {
        let stats = SubsampleStats {
            method: self.method.as_str().to_string(),
            input_count: self.input_count,
            output_count: self.kept.len() as u64,
        };
        (self.kept, self.kept_indices, stats)
    }

    pub fn finish(self) -> (Vec<SubsamplePoint>, SubsampleStats) {
        let stats = SubsampleStats {
            method: self.method.as_str().to_string(),
            input_count: self.input_count,
            output_count: self.kept.len() as u64,
        };
        (self.kept, stats)
    }
}

fn next_unit_f64(state: &mut u64) -> f64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x.max(1);
    ((x >> 11) as f64) / ((1u64 << 53) as f64)
}

fn cell_key(x: f64, y: f64, z: f64, size: f64) -> (i64, i64, i64) {
    (
        (x / size).floor() as i64,
        (y / size).floor() as i64,
        (z / size).floor() as i64,
    )
}

fn voxel_center_dist2(x: f64, y: f64, z: f64, key: (i64, i64, i64), size: f64) -> f64 {
    let cx = (key.0 as f64 + 0.5) * size;
    let cy = (key.1 as f64 + 0.5) * size;
    let cz = (key.2 as f64 + 0.5) * size;
    let dx = x - cx;
    let dy = y - cy;
    let dz = z - cz;
    dx * dx + dy * dy + dz * dz
}

/// Subsample an in-memory cloud and return a new cloud. The source is not mutated.
pub fn subsample_point_cloud(
    cloud: &PointCloud,
    method: SubsampleMethod,
) -> Result<(PointCloud, SubsampleStats)> {
    if cloud.points.is_empty() {
        return Err(PccError::InvalidData(
            "Cannot subsample an empty point cloud".into(),
        ));
    }
    let mut sink = SubsampleSink::new(method, cloud.points.len() as u64)?;
    let origin = cloud.origin_world;
    for (i, pt) in cloud.points.iter().enumerate() {
        sink.consider_indexed(
            i,
            SubsamplePoint {
                x: origin.x + pt.pos[0] as f64,
                y: origin.y + pt.pos[1] as f64,
                z: origin.z + pt.pos[2] as f64,
                intensity: pt.raw_intensity(),
                classification: pt.classification(),
                rgba: pt.rgba,
                gps_time: None,
                has_rgb: cloud.has_rgb,
            },
        );
    }
    crate::scalar_las_vlr::validate_cloud_sidecar_lengths(cloud)?;
    let (kept, kept_indices, stats) = sink.finish_with_indices();
    if kept.is_empty() {
        return Err(PccError::InvalidData(
            "Subsampling kept 0 points; relax the count, percent, spacing, or voxel size".into(),
        ));
    }
    let mut out = point_cloud_from_subsample_points(
        format!("{} subsampled", cloud.name),
        cloud.source_path.clone(),
        cloud.crs.clone(),
        cloud.has_rgb,
        &kept,
    )?;
    for (k, sf) in &cloud.scalar_fields {
        out.scalar_fields
            .insert(k.clone(), sf.slice_by_indices(&kept_indices)?);
    }
    out.active_scalar_field = cloud.active_scalar_field.clone();
    out.opaque_extra_bytes = cloud
        .opaque_extra_bytes
        .as_ref()
        .map(|op| op.slice_by_indices(&kept_indices));
    out.las_roundtrip = cloud
        .las_roundtrip
        .as_ref()
        .map(|m| Arc::new(m.slice_by_indices(&kept_indices)));
    Ok((out, stats))
}

/// Build a `PointCloud` from kept world-space returns.
pub fn point_cloud_from_subsample_points(
    name: String,
    source_path: Option<std::path::PathBuf>,
    crs: CrsInfo,
    has_rgb: bool,
    kept: &[SubsamplePoint],
) -> Result<PointCloud> {
    if kept.is_empty() {
        return Err(PccError::InvalidData(
            "Cannot build a cloud from 0 subsampled points".into(),
        ));
    }
    let mut min_w = [f64::INFINITY; 3];
    let mut max_w = [f64::NEG_INFINITY; 3];
    for pt in kept {
        min_w[0] = min_w[0].min(pt.x);
        min_w[1] = min_w[1].min(pt.y);
        min_w[2] = min_w[2].min(pt.z);
        max_w[0] = max_w[0].max(pt.x);
        max_w[1] = max_w[1].max(pt.y);
        max_w[2] = max_w[2].max(pt.z);
    }
    let origin_world = DVec3::new(
        (min_w[0] + max_w[0]) * 0.5,
        (min_w[1] + max_w[1]) * 0.5,
        min_w[2],
    );
    let mut points = Vec::with_capacity(kept.len());
    let mut has_classifications = false;
    for pt in kept {
        let class = pt.classification;
        if class >= 2 {
            has_classifications = true;
        }
        points.push(CloudPointGpu::from_raw_intensity(
            [
                (pt.x - origin_world.x) as f32,
                (pt.y - origin_world.y) as f32,
                (pt.z - origin_world.z) as f32,
            ],
            pt.intensity,
            pt.rgba,
            class,
        ));
    }
    let min_local = [
        (min_w[0] - origin_world.x) as f32,
        (min_w[1] - origin_world.y) as f32,
        (min_w[2] - origin_world.z) as f32,
    ];
    let max_local = [
        (max_w[0] - origin_world.x) as f32,
        (max_w[1] - origin_world.y) as f32,
        (max_w[2] - origin_world.z) as f32,
    ];
    Ok(PointCloud {
        id: next_cloud_id(),
        source_path,
        input_sha256: None,
        name,
        is_demo: false,
        origin_world,
        bounds: CloudBounds {
            min_world: min_w,
            max_world: max_w,
            min_local,
            max_local,
        },
        crs,
        has_rgb,
        has_classifications,
        points: Arc::new(points),
        registration: None,
        scalar_fields: Default::default(),
        active_scalar_field: None,
        opaque_extra_bytes: None,
        las_roundtrip: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_points(n: i32, spacing: f64) -> Vec<SubsamplePoint> {
        let mut pts = Vec::new();
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    pts.push(SubsamplePoint {
                        x: x as f64 * spacing,
                        y: y as f64 * spacing,
                        z: z as f64 * spacing,
                        intensity: (x + y + z) as u16,
                        classification: 2,
                        rgba: [10, 20, 30, 255],
                        gps_time: Some(1.5),
                        has_rgb: true,
                    });
                }
            }
        }
        pts
    }

    fn run(method: SubsampleMethod, pts: &[SubsamplePoint]) -> Vec<SubsamplePoint> {
        let mut sink = SubsampleSink::new(method, pts.len() as u64).unwrap();
        for pt in pts {
            sink.consider(*pt);
        }
        sink.finish().0
    }

    #[test]
    fn random_count_keeps_exact_target_and_is_deterministic() {
        let pts = grid_points(8, 1.0);
        let method = SubsampleMethod::RandomCount { count: 40, seed: 7 };
        let a = run(method, &pts);
        let b = run(method, &pts);
        assert_eq!(a.len(), 40);
        assert_eq!(a, b);
        assert!(a
            .iter()
            .all(|p| p.classification == 2 && p.gps_time == Some(1.5)));
    }

    #[test]
    fn random_percent_rounds_to_expected_count() {
        let pts = grid_points(10, 1.0);
        let kept = run(
            SubsampleMethod::RandomPercent {
                percent: 10.0,
                seed: 3,
            },
            &pts,
        );
        assert_eq!(kept.len(), 100);
    }

    #[test]
    fn spatial_enforces_minimum_spacing() {
        let pts = grid_points(6, 0.4);
        let kept = run(SubsampleMethod::Spatial { min_distance: 1.0 }, &pts);
        assert!(kept.len() < pts.len());
        for i in 0..kept.len() {
            for j in (i + 1)..kept.len() {
                let dx = kept[i].x - kept[j].x;
                let dy = kept[i].y - kept[j].y;
                let dz = kept[i].z - kept[j].z;
                let d = (dx * dx + dy * dy + dz * dz).sqrt();
                assert!(d + 1e-12 >= 1.0, "pair {i},{j} too close: {d}");
            }
        }
    }

    #[test]
    fn voxel_keeps_one_point_per_cell_closest_to_center() {
        let pts = vec![
            SubsamplePoint {
                x: 0.1,
                y: 0.1,
                z: 0.1,
                intensity: 1,
                classification: 1,
                rgba: [1, 1, 1, 255],
                gps_time: Some(1.0),
                has_rgb: true,
            },
            SubsamplePoint {
                x: 0.5,
                y: 0.5,
                z: 0.5,
                intensity: 2,
                classification: 2,
                rgba: [2, 2, 2, 255],
                gps_time: Some(2.0),
                has_rgb: true,
            },
            SubsamplePoint {
                x: 1.6,
                y: 0.5,
                z: 0.5,
                intensity: 3,
                classification: 3,
                rgba: [3, 3, 3, 255],
                gps_time: Some(3.0),
                has_rgb: true,
            },
        ];
        let kept = run(SubsampleMethod::Voxel { voxel_size: 1.0 }, &pts);
        assert_eq!(kept.len(), 2);
        assert!(kept
            .iter()
            .any(|p| p.intensity == 2 && p.gps_time == Some(2.0)));
        assert!(kept.iter().any(|p| p.intensity == 3));
    }

    #[test]
    fn rejects_invalid_method_parameters() {
        assert!(SubsampleMethod::RandomCount { count: 0, seed: 1 }
            .validate()
            .is_err());
        assert!(SubsampleMethod::RandomPercent {
            percent: 0.0,
            seed: 1
        }
        .validate()
        .is_err());
        assert!(SubsampleMethod::Spatial { min_distance: -1.0 }
            .validate()
            .is_err());
        assert!(SubsampleMethod::Voxel { voxel_size: 0.0 }
            .validate()
            .is_err());
    }

    #[test]
    fn subsample_point_cloud_leaves_source_len_unchanged() {
        let cloud = PointCloud::demo_corridor();
        let before = cloud.points.len();
        let (out, stats) = subsample_point_cloud(
            &cloud,
            SubsampleMethod::RandomCount {
                count: 1_000,
                seed: 1,
            },
        )
        .unwrap();
        assert_eq!(cloud.points.len(), before);
        assert_eq!(out.points.len(), 1_000);
        assert_eq!(stats.output_count, 1_000);
        assert_eq!(stats.input_count, before as u64);
    }

    #[test]
    fn consider_skips_nonfinite_without_shifting_kept_indices() {
        let mut sink = SubsampleSink::new(SubsampleMethod::Voxel { voxel_size: 1.0 }, 2).unwrap();
        sink.consider(SubsamplePoint {
            x: f64::NAN,
            y: 0.0,
            z: 0.0,
            intensity: 0,
            classification: 1,
            rgba: [0, 0, 0, 255],
            gps_time: None,
            has_rgb: false,
        });
        sink.consider(SubsamplePoint {
            x: 1.0,
            y: 2.0,
            z: 3.0,
            intensity: 7,
            classification: 1,
            rgba: [1, 2, 3, 255],
            gps_time: None,
            has_rgb: true,
        });
        let (kept, kept_indices, stats) = sink.finish_with_indices();
        assert_eq!(kept.len(), 1);
        assert_eq!(kept_indices, vec![1]);
        assert_eq!(stats.input_count, 1);
    }
}
