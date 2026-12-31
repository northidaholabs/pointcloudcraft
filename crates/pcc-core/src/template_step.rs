//! Semi-automated cross-section template stepping ("Follow the Curb").
//!
//! Define 2–5 named profile points once (`TOP_CURB`, `FLOW_LINE`, `LIP_GUTTER`, `EOP`),
//! then step along a `CorridorAlignment` snapping each perpendicular cross-section slice
//! to local cloud geometry and pausing on low-confidence breaks (driveways / ramps).

use crate::alignment::CorridorAlignment;
use crate::{DxfPolyline3d, PccError, PointCloud, Result};
use serde::{Deserialize, Serialize};

/// Single point definition inside a cross-section template.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TemplatePointDef {
    pub name: String,
    pub layer: String,
    /// Cross-track offset (RT positive, LT negative) from alignment centerline.
    pub cross_offset: f64,
    /// Nominal elevation relative to the first template anchor point (or centerline Z).
    pub dz_from_anchor: f64,
}

/// Reusable 2–5 point cross-section template with snapping tolerances.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CurbTemplate {
    pub name: String,
    pub points: Vec<TemplatePointDef>,
    pub search_cross_radius: f64,
    pub search_z_radius: f64,
    pub min_confidence: f32,
    pub min_points_per_snap: usize,
    pub slice_depth: f64,
}

impl CurbTemplate {
    /// Standard 4-point urban curb-and-gutter template (RT side of centerline).
    pub fn standard_curb_and_gutter(edge_offset: f64) -> Self {
        Self {
            name: "Standard Curb & Gutter".into(),
            points: vec![
                TemplatePointDef {
                    name: "TOP_CURB".into(),
                    layer: "TOP_CURB".into(),
                    cross_offset: edge_offset + 0.15,
                    dz_from_anchor: 0.15,
                },
                TemplatePointDef {
                    name: "FLOW_LINE".into(),
                    layer: "FLOW_LINE".into(),
                    cross_offset: edge_offset,
                    dz_from_anchor: 0.0,
                },
                TemplatePointDef {
                    name: "LIP_GUTTER".into(),
                    layer: "LIP_GUTTER".into(),
                    cross_offset: edge_offset - 0.35,
                    dz_from_anchor: 0.03,
                },
                TemplatePointDef {
                    name: "EOP".into(),
                    layer: "EDGE_OF_PAVEMENT".into(),
                    cross_offset: edge_offset - 0.50,
                    dz_from_anchor: 0.04,
                },
            ],
            search_cross_radius: 0.45,
            search_z_radius: 0.30,
            min_confidence: 0.55,
            min_points_per_snap: 3,
            slice_depth: 1.0,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if !(2..=5).contains(&self.points.len()) {
            return Err(PccError::InvalidData(
                "Cross-section template requires between 2 and 5 named points".into(),
            ));
        }
        if !self.search_cross_radius.is_finite() || self.search_cross_radius <= 0.0 {
            return Err(PccError::InvalidData(
                "search_cross_radius must be finite and > 0".into(),
            ));
        }
        if !self.slice_depth.is_finite() || self.slice_depth <= 0.0 {
            return Err(PccError::InvalidData(
                "slice_depth must be finite and > 0".into(),
            ));
        }
        Ok(())
    }
}

/// Snapped 3D world position and confidence for one template feature at a station.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnappedTemplatePoint {
    pub name: String,
    pub layer: String,
    pub cross_offset: f64,
    pub world_xyz: [f64; 3],
    pub confidence: f32,
    pub support_count: usize,
}

/// All snapped template points collected at a single alignment station.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemplateStationSample {
    pub station: f64,
    pub snapped_points: Vec<SnappedTemplatePoint>,
    pub min_confidence: f32,
    pub paused_reason: Option<String>,
}

/// Stateful stepping session tracking accumulated 3D breaklines along an alignment.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemplateStepSession {
    pub template: CurbTemplate,
    pub current_station: f64,
    pub samples: Vec<TemplateStationSample>,
    pub paused_reason: Option<String>,
    /// Last accepted template anchor elevation (tracks longitudinal road grade automatically).
    pub last_anchor_z: Option<f64>,
    pub last_cross_offsets: Vec<f64>,
}

impl TemplateStepSession {
    pub fn new(template: CurbTemplate, start_station: f64) -> Result<Self> {
        template.validate()?;
        let last_cross_offsets = template.points.iter().map(|p| p.cross_offset).collect();
        Ok(Self {
            template,
            current_station: start_station,
            samples: Vec::new(),
            paused_reason: None,
            last_anchor_z: None,
            last_cross_offsets,
        })
    }

    /// Snap one cross-section perpendicular to `alignment` at `self.current_station` and advance by `step_dist`.
    pub fn step_once(
        &mut self,
        cloud: &PointCloud,
        alignment: &CorridorAlignment,
        step_dist: f64,
        class_mask: u32,
    ) -> Result<TemplateStationSample> {
        if !step_dist.is_finite() || step_dist <= 0.0 {
            return Err(PccError::InvalidData(
                "step_dist must be finite and > 0".into(),
            ));
        }
        let sta = self
            .current_station
            .clamp(alignment.start_station, alignment.end_station());
        let frame = alignment.sample_at_station(sta);
        let half_depth = self.template.slice_depth * 0.5;
        let ox = cloud.origin_world.x;
        let oy = cloud.origin_world.y;
        let oz = cloud.origin_world.z;
        let filter_cls = class_mask != u32::MAX;

        // Collect (cross, z) returns inside the perpendicular slice slab.
        let mut slice_pts: Vec<(f64, f64)> = Vec::new();
        for pt in cloud.points.iter() {
            if !pt.pos[0].is_finite() || !pt.pos[1].is_finite() || !pt.pos[2].is_finite() {
                continue;
            }
            if filter_cls && (class_mask & (1u32 << (pt.classification().min(31) as u32))) == 0 {
                continue;
            }
            let wx = ox + pt.pos[0] as f64;
            let wy = oy + pt.pos[1] as f64;
            let dx = wx - frame.world_xy[0];
            let dy = wy - frame.world_xy[1];
            let along = dx * frame.forward_unit[0] + dy * frame.forward_unit[1];
            if along.abs() > half_depth {
                continue;
            }
            let cross = dx * frame.right_unit[0] + dy * frame.right_unit[1];
            slice_pts.push((cross, oz + pt.pos[2] as f64));
        }

        // Estimate local anchor elevation from previous step or slice median near template[0].
        let expected_anchor_z = if let Some(prev_z) = self.last_anchor_z {
            prev_z
        } else {
            let ref_cross = self.template.points[0].cross_offset;
            let mut near_z: Vec<f64> = slice_pts
                .iter()
                .filter(|(c, _)| (c - ref_cross).abs() <= self.template.search_cross_radius * 1.5)
                .map(|(_, z)| *z)
                .collect();
            if near_z.is_empty() {
                frame.z
            } else {
                near_z.sort_by(|a, b| a.total_cmp(b));
                near_z[near_z.len() / 2] - self.template.points[0].dz_from_anchor
            }
        };

        let mut snapped = Vec::with_capacity(self.template.points.len());
        let mut min_conf = 1.0_f32;
        let mut paused_reason = None;

        for (i, def) in self.template.points.iter().enumerate() {
            let expected_c = self
                .last_cross_offsets
                .get(i)
                .copied()
                .unwrap_or(def.cross_offset);
            let expected_z = expected_anchor_z + def.dz_from_anchor;
            let mut cands: Vec<(f64, f64)> = slice_pts
                .iter()
                .copied()
                .filter(|(c, z)| {
                    (c - expected_c).abs() <= self.template.search_cross_radius
                        && (z - expected_z).abs() <= self.template.search_z_radius
                })
                .collect();

            let support = cands.len();
            if support < self.template.min_points_per_snap {
                let conf = (support as f32 / self.template.min_points_per_snap.max(1) as f32) * 0.4;
                min_conf = min_conf.min(conf);
                paused_reason = Some(format!(
                    "Low support for {} at STA {:.1} ({support} pts, possible driveway or ramp)",
                    def.name, sta
                ));
                let wx = frame.world_xy[0] + frame.right_unit[0] * expected_c;
                let wy = frame.world_xy[1] + frame.right_unit[1] * expected_c;
                snapped.push(SnappedTemplatePoint {
                    name: def.name.clone(),
                    layer: def.layer.clone(),
                    cross_offset: expected_c,
                    world_xyz: [wx, wy, expected_z],
                    confidence: conf,
                    support_count: support,
                });
                continue;
            }

            // Feature-aware snapping:
            // - FLOW_LINE / GUTTER: local trough (P10 Z)
            // - TOP_CURB / BACK_CURB: upper break-of-slope (P90 Z)
            // - others (LIP_GUTTER, EOP): median Z
            cands.sort_by(|a, b| a.1.total_cmp(&b.1));
            let uname = def.name.to_ascii_uppercase();
            let chosen = if uname.contains("FLOW") || uname.contains("TROUGH") {
                cands[(support / 10).min(support - 1)]
            } else if uname.contains("TOP") || uname.contains("CURB") {
                cands[((support * 9) / 10).min(support - 1)]
            } else {
                cands[support / 2]
            };

            let z_err = (chosen.1 - expected_z).abs() / self.template.search_z_radius.max(0.05);
            let c_err = (chosen.0 - expected_c).abs() / self.template.search_cross_radius.max(0.05);
            let sup_score =
                (support as f32 / (self.template.min_points_per_snap * 2) as f32).min(1.0);
            let geom_score = (1.0 - (z_err * 0.55 + c_err * 0.35)).clamp(0.0, 1.0) as f32;
            let conf = (sup_score * 0.35 + geom_score * 0.65).clamp(0.0, 1.0);
            min_conf = min_conf.min(conf);

            if conf < self.template.min_confidence && paused_reason.is_none() {
                paused_reason = Some(format!(
                    "Low confidence ({:.0}%) on {} at STA {:.1}, possible curb break or ramp",
                    conf * 100.0,
                    def.name,
                    sta
                ));
            }
            let wx = frame.world_xy[0] + frame.right_unit[0] * chosen.0;
            let wy = frame.world_xy[1] + frame.right_unit[1] * chosen.0;
            snapped.push(SnappedTemplatePoint {
                name: def.name.clone(),
                layer: def.layer.clone(),
                cross_offset: chosen.0,
                world_xyz: [wx, wy, chosen.1],
                confidence: conf,
                support_count: support,
            });
        }

        // Update continuity state only on confident stations so breaks don't poison tracking.
        if paused_reason.is_none() {
            if let Some(anchor) = snapped.first() {
                self.last_anchor_z =
                    Some(anchor.world_xyz[2] - self.template.points[0].dz_from_anchor);
            }
            self.last_cross_offsets = snapped.iter().map(|s| s.cross_offset).collect();
        }
        self.paused_reason = paused_reason.clone();

        let sample = TemplateStationSample {
            station: sta,
            snapped_points: snapped,
            min_confidence: min_conf,
            paused_reason,
        };
        self.samples.push(sample.clone());
        self.current_station = (sta + step_dist).min(alignment.end_station());
        Ok(sample)
    }

    /// Auto-step forward along `alignment`, stopping at `max_station` or the first low-confidence break.
    pub fn auto_step(
        &mut self,
        cloud: &PointCloud,
        alignment: &CorridorAlignment,
        step_dist: f64,
        max_station: f64,
        class_mask: u32,
    ) -> Result<usize> {
        let stop_sta = max_station.min(alignment.end_station());
        let mut stepped = 0usize;
        while self.current_station <= stop_sta + 1e-6 && stepped < 1_000 {
            let prev = self.current_station;
            let sample = self.step_once(cloud, alignment, step_dist, class_mask)?;
            stepped += 1;
            if sample.paused_reason.is_some() {
                break;
            }
            if self.current_station <= prev + 1e-6 {
                break;
            }
        }
        Ok(stepped)
    }

    /// Convert accumulated snapped stations into continuous 3D breakline polylines (one per feature).
    pub fn to_dxf_polylines(&self) -> Vec<DxfPolyline3d> {
        let mut out = Vec::new();
        for (idx, def) in self.template.points.iter().enumerate() {
            let verts: Vec<[f64; 3]> = self
                .samples
                .iter()
                .filter_map(|s| s.snapped_points.get(idx).map(|p| p.world_xyz))
                .collect();
            if verts.len() >= 2 {
                out.push(DxfPolyline3d {
                    layer: def.layer.clone(),
                    vertices: verts,
                    closed: false,
                });
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CloudBounds, CloudPointGpu, CrsInfo};
    use glam::DVec3;
    use std::sync::Arc;

    fn make_curb_cloud_with_driveway_gap() -> (PointCloud, CorridorAlignment) {
        let origin = DVec3::new(1000.0, 2000.0, 100.0);
        let mut pts = Vec::new();
        // Straight road along +Y (sta 0..20 m). Curb at x = +4.0 m, driveway cutout at sta 11..14 m!
        for ista in 0..80 {
            let y = ista as f32 * 0.25;
            let is_driveway = (11.0..=14.0).contains(&y);
            // Road surface (-4..3.7)
            for ix in -8..=14 {
                let x = ix as f32 * 0.25;
                pts.push(CloudPointGpu::new([x, y, 0.04], 0.5, [80, 80, 80, 255], 11));
            }
            if !is_driveway {
                // Gutter lip & flowline
                pts.push(CloudPointGpu::new(
                    [3.65, y, 0.03],
                    0.5,
                    [140, 140, 140, 255],
                    2,
                ));
                pts.push(CloudPointGpu::new(
                    [4.00, y, 0.00],
                    0.5,
                    [150, 150, 150, 255],
                    2,
                ));
                // Curb face & top of curb (+0.15 m)
                pts.push(CloudPointGpu::new(
                    [4.15, y, 0.15],
                    0.5,
                    [180, 180, 180, 255],
                    2,
                ));
                pts.push(CloudPointGpu::new(
                    [4.25, y, 0.15],
                    0.5,
                    [180, 180, 180, 255],
                    2,
                ));
            }
        }
        let cloud = PointCloud {
            id: crate::next_cloud_id(),
            source_path: None,
            input_sha256: None,
            name: "curb_corridor".into(),
            is_demo: false,
            origin_world: origin,
            bounds: CloudBounds {
                min_world: [origin.x - 4.0, origin.y, origin.z],
                max_world: [origin.x + 5.0, origin.y + 20.0, origin.z + 1.0],
                min_local: [-4.0, 0.0, 0.0],
                max_local: [5.0, 20.0, 1.0],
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
        };
        let al = CorridorAlignment::from_polyline(
            "CL",
            vec![
                [origin.x, origin.y, origin.z],
                [origin.x, origin.y + 20.0, origin.z],
            ],
            0.0,
        )
        .unwrap();
        (cloud, al)
    }

    #[test]
    fn auto_step_tracks_curb_continuously_and_pauses_at_driveway_break() {
        let (cloud, al) = make_curb_cloud_with_driveway_gap();
        let tmpl = CurbTemplate::standard_curb_and_gutter(4.0);
        let mut session = TemplateStepSession::new(tmpl, 1.0).unwrap();
        let stepped = session.auto_step(&cloud, &al, 2.0, 19.0, u32::MAX).unwrap();
        assert!(
            stepped >= 4,
            "should track curb across several stations, got {stepped}"
        );
        assert!(
            session.paused_reason.is_some(),
            "auto_step must pause at driveway cutout"
        );
        let lines = session.to_dxf_polylines();
        assert_eq!(lines.len(), 4);
        assert!(lines[0].vertices.len() >= 4);
    }
}
