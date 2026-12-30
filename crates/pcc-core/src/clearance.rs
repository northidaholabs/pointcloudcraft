//! Overhead vertical clearance (bridges, wires, canopy) & horizontal curb/centerline clearance analysis.

use crate::alignment::{format_station, CorridorAlignment};
use crate::{PccError, PointCloud, QaFlag, QaStatus, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub const CLEARANCE_DISCLAIMER: &str =
    "Clearance analysis is a field-review triage aid for licensed PLS/PE inspection — verify critical structures before permitting.";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClearanceMode {
    Vertical,
    Horizontal,
}

impl ClearanceMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Vertical => "vertical",
            Self::Horizontal => "horizontal",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClearanceParams {
    pub mode: ClearanceMode,
    /// Minimum acceptable clearance in cloud linear units (e.g. `5.0 m` or `16.5 ft` vertical).
    pub threshold: f64,
    /// Minimum height above local ground to treat a point as an overhead obstruction (vertical mode).
    pub min_overhead_height: f64,
    /// Relative elevation band above ground/centerline to inspect for horizontal obstructions.
    pub horizontal_z_band: [f64; 2],
    /// Station / grid bin size in cloud linear units.
    pub step: f64,
    /// Cross-track half-width along alignment.
    pub half_width: f64,
    /// Optional ASPRS class filter for overhead/obstruction returns (empty = all visible).
    pub obstruction_classes: Vec<u8>,
    /// Optional ASPRS class filter for ground/road baseline returns (empty = ground/road if present else low quantile).
    pub ground_classes: Vec<u8>,
    pub class_mask: u32,
}

impl Default for ClearanceParams {
    fn default() -> Self {
        Self {
            mode: ClearanceMode::Vertical,
            threshold: 5.0,
            min_overhead_height: 1.5,
            horizontal_z_band: [0.5, 6.0],
            step: 2.0,
            half_width: 10.0,
            obstruction_classes: Vec::new(),
            ground_classes: Vec::new(),
            class_mask: u32::MAX,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClearanceFinding {
    pub id: String,
    pub station: Option<f64>,
    pub station_fmt: Option<String>,
    pub offset: Option<f64>,
    pub clearance: f64,
    pub threshold: f64,
    pub violation: bool,
    pub from_world: [f64; 3],
    pub to_world: [f64; 3],
    pub obstruction_class: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClearanceReport {
    pub mode: String,
    pub threshold: f64,
    pub units: String,
    pub min_clearance: Option<f64>,
    pub violation_count: usize,
    pub total_bins_checked: usize,
    pub findings: Vec<ClearanceFinding>,
    pub disclaimer: String,
}

fn class_allowed(cls: u8, mask: u32, list: &[u8]) -> bool {
    if (mask & (1u32 << (cls.min(31) as u32))) == 0 {
        return false;
    }
    list.is_empty() || list.contains(&cls)
}

/// Analyze vertical overhead or horizontal obstruction clearances along an optional
/// `CorridorAlignment` (or across XY grid bins when no alignment is loaded).
pub fn analyze_clearance(
    cloud: &PointCloud,
    alignment: Option<&CorridorAlignment>,
    params: &ClearanceParams,
    slice_bounds: Option<([f32; 3], [f32; 3])>,
) -> Result<ClearanceReport> {
    if cloud.points.is_empty() {
        return Err(PccError::InvalidData(
            "Cannot run clearance analysis on an empty cloud".into(),
        ));
    }
    if !params.threshold.is_finite() || params.threshold <= 0.0 {
        return Err(PccError::InvalidData(
            "threshold must be finite and > 0".into(),
        ));
    }
    if !params.step.is_finite() || params.step <= 0.0 {
        return Err(PccError::InvalidData("step must be finite and > 0".into()));
    }

    let ox = cloud.origin_world.x;
    let oy = cloud.origin_world.y;
    let oz = cloud.origin_world.z;
    let step = params.step;
    let mut findings: Vec<ClearanceFinding> = Vec::new();
    let mut bins_checked = 0usize;

    match params.mode {
        ClearanceMode::Vertical => {
            // Bin points into (ix, iy) columns of width `step` (or station/offset bins).
            type ColumnBins = HashMap<(i64, i64), Vec<([f64; 3], u8)>>;
            let mut cols: ColumnBins = HashMap::new();
            for pt in cloud.points.iter() {
                if !pt.pos[0].is_finite() || !pt.pos[1].is_finite() || !pt.pos[2].is_finite() {
                    continue;
                }
                if let Some((bmin, bmax)) = slice_bounds {
                    if pt.pos[0] < bmin[0]
                        || pt.pos[0] > bmax[0]
                        || pt.pos[1] < bmin[1]
                        || pt.pos[1] > bmax[1]
                        || pt.pos[2] < bmin[2]
                        || pt.pos[2] > bmax[2]
                    {
                        continue;
                    }
                }
                let cls = pt.classification();
                if (params.class_mask & (1u32 << (cls.min(31) as u32))) == 0 {
                    continue;
                }
                let wx = ox + pt.pos[0] as f64;
                let wy = oy + pt.pos[1] as f64;
                let wz = oz + pt.pos[2] as f64;
                if let Some(al) = alignment {
                    let Some(proj) = al.project_world_xy(wx, wy) else {
                        continue;
                    };
                    if proj.offset.abs() > params.half_width {
                        continue;
                    }
                    let key = (
                        ((proj.station - al.start_station) / step).floor() as i64,
                        (proj.offset / step).floor() as i64,
                    );
                    cols.entry(key).or_default().push(([wx, wy, wz], cls));
                } else {
                    let key = ((wx / step).floor() as i64, (wy / step).floor() as i64);
                    cols.entry(key).or_default().push(([wx, wy, wz], cls));
                }
            }

            let mut sorted_keys: Vec<_> = cols.keys().copied().collect();
            sorted_keys.sort();
            for key in sorted_keys {
                let pts = &cols[&key];
                if pts.len() < 2 {
                    continue;
                }
                bins_checked += 1;
                // Find baseline ground point (prefer explicit ground_classes or 2/11, else lowest Z).
                let ground_opt = pts
                    .iter()
                    .filter(|(_, c)| {
                        if params.ground_classes.is_empty() {
                            *c == 2 || *c == 11
                        } else {
                            params.ground_classes.contains(c)
                        }
                    })
                    .min_by(|a, b| a.0[2].total_cmp(&b.0[2]))
                    .or_else(|| pts.iter().min_by(|a, b| a.0[2].total_cmp(&b.0[2])));
                let Some((g_xyz, _)) = ground_opt else {
                    continue;
                };
                // Lowest overhead point above `g_z + min_overhead_height`.
                let min_oh = g_xyz[2] + params.min_overhead_height;
                let overhead_opt = pts
                    .iter()
                    .filter(|(p, c)| {
                        p[2] >= min_oh
                            && class_allowed(*c, params.class_mask, &params.obstruction_classes)
                    })
                    .min_by(|a, b| a.0[2].total_cmp(&b.0[2]));
                let Some((o_xyz, o_cls)) = overhead_opt else {
                    continue;
                };
                let clearance = o_xyz[2] - g_xyz[2];
                let proj = alignment.and_then(|al| al.project_world_xy(o_xyz[0], o_xyz[1]));
                let violation = clearance < params.threshold;
                findings.push(ClearanceFinding {
                    id: format!("CLR-{:03}", findings.len() + 1),
                    station: proj.map(|p| p.station),
                    station_fmt: proj.map(|p| format_station(p.station)),
                    offset: proj.map(|p| p.offset),
                    clearance,
                    threshold: params.threshold,
                    violation,
                    from_world: *g_xyz,
                    to_world: *o_xyz,
                    obstruction_class: *o_cls,
                });
            }
        }
        ClearanceMode::Horizontal => {
            let Some(al) = alignment else {
                return Err(PccError::InvalidData(
                    "Horizontal clearance mode requires a loaded corridor/curb alignment".into(),
                ));
            };
            let mut per_bin: HashMap<i64, ClearanceFinding> = HashMap::new();
            for pt in cloud.points.iter() {
                if !pt.pos[0].is_finite() || !pt.pos[1].is_finite() || !pt.pos[2].is_finite() {
                    continue;
                }
                let cls = pt.classification();
                if !class_allowed(cls, params.class_mask, &params.obstruction_classes) {
                    continue;
                }
                let wx = ox + pt.pos[0] as f64;
                let wy = oy + pt.pos[1] as f64;
                let wz = oz + pt.pos[2] as f64;
                let Some(proj) = al.project_world_xy(wx, wy) else {
                    continue;
                };
                let dist = proj.offset.abs();
                if dist > params.half_width || dist < 0.05 {
                    continue;
                }
                let cl_frame = al.sample_at_station(proj.station);
                let rel_z = wz - cl_frame.z;
                if rel_z < params.horizontal_z_band[0] || rel_z > params.horizontal_z_band[1] {
                    continue;
                }
                let b = ((proj.station - al.start_station) / step).floor() as i64;
                let replace = per_bin.get(&b).is_none_or(|prev| dist < prev.clearance);
                if replace {
                    per_bin.insert(
                        b,
                        ClearanceFinding {
                            id: String::new(),
                            station: Some(proj.station),
                            station_fmt: Some(format_station(proj.station)),
                            offset: Some(proj.offset),
                            clearance: dist,
                            threshold: params.threshold,
                            violation: dist < params.threshold,
                            from_world: [proj.closest_world_xy[0], proj.closest_world_xy[1], wz],
                            to_world: [wx, wy, wz],
                            obstruction_class: cls,
                        },
                    );
                }
            }
            bins_checked = per_bin.len();
            let mut items: Vec<_> = per_bin.into_values().collect();
            items.sort_by(|a, b| a.clearance.total_cmp(&b.clearance));
            for (i, mut f) in items.into_iter().enumerate() {
                f.id = format!("HCLR-{:03}", i + 1);
                findings.push(f);
            }
        }
    }

    findings.sort_by(|a, b| a.clearance.total_cmp(&b.clearance));
    let min_clearance = findings.first().map(|f| f.clearance);
    let violation_count = findings.iter().filter(|f| f.violation).count();

    Ok(ClearanceReport {
        mode: params.mode.as_str().into(),
        threshold: params.threshold,
        units: cloud.crs.units.clone(),
        min_clearance,
        violation_count,
        total_bins_checked: bins_checked,
        findings,
        disclaimer: CLEARANCE_DISCLAIMER.into(),
    })
}

/// Convert clearance violations into Glass-Box QA flags for 1-click inspection.
pub fn clearance_to_qa_flags(report: &ClearanceReport, origin_world: glam::DVec3) -> Vec<QaFlag> {
    report
        .findings
        .iter()
        .filter(|f| f.violation)
        .map(|f| QaFlag {
            id: f.id.clone(),
            layer: "CLEARANCE_VIOLATION".into(),
            reason: format!(
                "{} clearance {:.2} < {:.2} {}",
                report.mode, f.clearance, f.threshold, report.units
            ),
            confidence: (1.0 - (f.clearance / f.threshold.max(0.1)).clamp(0.0, 1.0)) as f32,
            pos_local: [
                (f.to_world[0] - origin_world.x) as f32,
                (f.to_world[1] - origin_world.y) as f32,
                (f.to_world[2] - origin_world.z) as f32,
            ],
            polyline_local: vec![
                [
                    (f.from_world[0] - origin_world.x) as f32,
                    (f.from_world[1] - origin_world.y) as f32,
                    (f.from_world[2] - origin_world.z) as f32,
                ],
                [
                    (f.to_world[0] - origin_world.x) as f32,
                    (f.to_world[1] - origin_world.y) as f32,
                    (f.to_world[2] - origin_world.z) as f32,
                ],
            ],
            status: QaStatus::Pending,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CloudBounds, CloudPointGpu, CrsInfo};
    use glam::DVec3;
    use std::sync::Arc;

    #[test]
    fn vertical_and_horizontal_clearance_detect_exact_violations() {
        let origin = DVec3::new(1000.0, 2000.0, 100.0);
        let pts = vec![
            // Road surface
            CloudPointGpu::new([0.0, 2.0, 0.0], 0.5, [100, 100, 100, 255], 11),
            CloudPointGpu::new([0.0, 8.0, 0.0], 0.5, [100, 100, 100, 255], 11),
            // Low bridge soffit at 4.2 m (violation under 5.0 m)
            CloudPointGpu::new([0.0, 2.0, 4.2], 0.5, [150, 150, 150, 255], 6),
            // High wire at 6.5 m (OK)
            CloudPointGpu::new([0.0, 8.0, 6.5], 0.5, [220, 200, 50, 255], 14),
            // Pole at 1.1 m horizontal offset from centerline (violation under 1.5 m)
            CloudPointGpu::new([1.1, 5.0, 2.0], 0.5, [240, 140, 40, 255], 15),
        ];
        let cloud = PointCloud {
            id: crate::next_cloud_id(),
            source_path: None,
            input_sha256: None,
            name: "clr_test".into(),
            is_demo: false,
            origin_world: origin,
            bounds: CloudBounds {
                min_world: [origin.x, origin.y, origin.z],
                max_world: [origin.x + 2.0, origin.y + 10.0, origin.z + 7.0],
                min_local: [0.0, 0.0, 0.0],
                max_local: [2.0, 10.0, 7.0],
            },
            crs: CrsInfo {
                label: "Metric".into(),
                units: "m".into(),
                wkt: None,
            },
            has_rgb: true,
            has_classifications: true,
            points: Arc::new(pts),
            registration: None,
        };
        let al = CorridorAlignment::from_polyline(
            "CL",
            vec![
                [origin.x, origin.y, origin.z],
                [origin.x, origin.y + 10.0, origin.z],
            ],
            0.0,
        )
        .unwrap();

        let vrep = analyze_clearance(
            &cloud,
            Some(&al),
            &ClearanceParams {
                mode: ClearanceMode::Vertical,
                threshold: 5.0,
                step: 2.0,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(vrep.violation_count, 1);
        assert!((vrep.min_clearance.unwrap() - 4.2).abs() < 1e-6);
        assert_eq!(clearance_to_qa_flags(&vrep, origin).len(), 1);

        let hrep = analyze_clearance(
            &cloud,
            Some(&al),
            &ClearanceParams {
                mode: ClearanceMode::Horizontal,
                threshold: 1.5,
                obstruction_classes: vec![15],
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(hrep.violation_count, 1);
        assert!((hrep.min_clearance.unwrap() - 1.1).abs() < 1e-6);
    }
}
