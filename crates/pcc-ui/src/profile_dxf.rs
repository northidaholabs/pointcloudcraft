use crate::profile::{ProfileSample, ProfileWindow};
use eframe::egui;
use glam::DVec3;
use pcc_core::{DxfPoint3d, DxfPolyline3d};
use serde::{Deserialize, Serialize};

use std::collections::HashSet;

pub(crate) const PROFILE_SNAP_RADIUS_PX: f32 = 12.0;
const DXF_SNAP_BIAS_PX: f32 = 3.0;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ProfileDxfSegment {
    pub(crate) layer: String,
    pub(crate) is_suggest: bool,
    pub(crate) a: [f32; 2], // (cross, z)
    pub(crate) b: [f32; 2], // (cross, z)
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ProfileDxfMarker {
    pub(crate) layer: String,
    pub(crate) kind: &'static str, // "pierce" | "vertex" | "point"
    pub(crate) cross: f32,
    pub(crate) z: f32,
    pub(crate) world_xyz: [f64; 3],
}

#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct ProfileDxfOverlay {
    pub(crate) segments: Vec<ProfileDxfSegment>,
    pub(crate) markers: Vec<ProfileDxfMarker>,
}

impl ProfileDxfOverlay {
    pub(crate) fn marker_count(&self) -> usize {
        self.markers.len()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub(crate) struct ProfileMeasurePoint {
    pub(crate) cross: f32,
    pub(crate) z: f32,
    pub(crate) world_z: f64,
    pub(crate) source: String, // "DXF <LAYER> · <kind>" | "Cloud" | "Manual"
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ProfileMeasurement {
    pub(crate) d_cross: f64,
    pub(crate) d_z: f64,
    pub(crate) slope_dist: f64,
    pub(crate) grade_pct: Option<f64>,
    pub(crate) a_source: String,
    pub(crate) b_source: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProfileOverlayCacheKey {
    pub(crate) win_bits: [u32; 8],
    pub(crate) geometry_hash: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct ProfileMeasureState {
    pub(crate) show_dxf: bool,
    pub(crate) points: Vec<ProfileMeasurePoint>,
    pub(crate) cached_overlay: Option<(ProfileOverlayCacheKey, ProfileDxfOverlay)>,
}

impl Default for ProfileMeasureState {
    fn default() -> Self {
        Self {
            show_dxf: true,
            points: Vec::new(),
            cached_overlay: None,
        }
    }
}

impl ProfileMeasureState {
    pub(crate) fn clear_for_new_cloud(&mut self) {
        self.points.clear();
        self.cached_overlay = None;
    }
}

#[inline]
pub(crate) fn fnv_mix(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x100_0000_01b3);
    }
}

fn is_finite_f64_3(p: [f64; 3]) -> bool {
    p[0].is_finite() && p[1].is_finite() && p[2].is_finite()
}

fn is_finite_f32_3(p: [f32; 3]) -> bool {
    p[0].is_finite() && p[1].is_finite() && p[2].is_finite()
}

fn to_local_checked(w: [f64; 3], origin: DVec3) -> Option<[f32; 3]> {
    if !is_finite_f64_3(w) {
        return None;
    }
    let l = [
        (w[0] - origin.x) as f32,
        (w[1] - origin.y) as f32,
        (w[2] - origin.z) as f32,
    ];
    is_finite_f32_3(l).then_some(l)
}

/// Liang-Barsky clip of a 3D local-space segment `[a, b]` against finite slab bounds.
fn clip_segment_to_slab(a: [f32; 3], b: [f32; 3], win: &ProfileWindow) -> Option<(f32, f32)> {
    let mut t0 = 0.0f32;
    let mut t1 = 1.0f32;
    let axes = [
        (a[0], b[0] - a[0], win.x0, win.x1),
        (a[1], b[1] - a[1], win.y0, win.y1),
        (a[2], b[2] - a[2], win.z0, win.z1),
    ];
    for (start, delta, min_b, max_b) in axes {
        if delta.abs() < 1e-8 {
            if start < min_b || start > max_b {
                return None;
            }
            continue;
        }
        let inv = 1.0 / delta;
        if min_b.is_finite() {
            let t_min = (min_b - start) * inv;
            if delta > 0.0 {
                t0 = t0.max(t_min);
            } else {
                t1 = t1.min(t_min);
            }
        }
        if max_b.is_finite() {
            let t_max = (max_b - start) * inv;
            if delta > 0.0 {
                t1 = t1.min(t_max);
            } else {
                t0 = t0.max(t_max);
            }
        }
        if !t0.is_finite() || !t1.is_finite() || t0 > t1 {
            return None;
        }
    }
    Some((t0, t1))
}

pub(crate) fn clip_2d_to_rect(
    p0: egui::Pos2,
    p1: egui::Pos2,
    r: egui::Rect,
) -> Option<(egui::Pos2, egui::Pos2)> {
    let (dx, dy) = (p1.x - p0.x, p1.y - p0.y);
    if !dx.is_finite() || !dy.is_finite() {
        return None;
    }
    let mut t0 = 0.0f32;
    let mut t1 = 1.0f32;
    for (start, delta, lo, hi) in [
        (p0.x, dx, r.left(), r.right()),
        (p0.y, dy, r.top(), r.bottom()),
    ] {
        if delta.abs() < 1e-6 {
            if start < lo || start > hi {
                return None;
            }
            continue;
        }
        let (a, b) = ((lo - start) / delta, (hi - start) / delta);
        t0 = t0.max(a.min(b));
        t1 = t1.min(a.max(b));
        if !t0.is_finite() || !t1.is_finite() || t0 > t1 {
            return None;
        }
    }
    Some((
        egui::pos2(p0.x + t0 * dx, p0.y + t0 * dy),
        egui::pos2(p0.x + t1 * dx, p0.y + t1 * dy),
    ))
}

fn in_window(local: [f32; 3], win: &ProfileWindow) -> bool {
    is_finite_f32_3(local)
        && local[0] >= win.x0
        && local[0] <= win.x1
        && local[1] >= win.y0
        && local[1] <= win.y1
        && local[2] >= win.z0
        && local[2] <= win.z1
}

#[inline]
fn quant_key(
    layer: &str,
    kind: &'static str,
    w: [f64; 3],
) -> (String, &'static str, i64, i64, i64) {
    (
        layer.to_string(),
        kind,
        (w[0] * 1e4).round() as i64,
        (w[1] * 1e4).round() as i64,
        (w[2] * 1e4).round() as i64,
    )
}

/// Clip 3D DXF polylines & points into the active 2D cross-section slab, producing
/// projected `(cross, z)` segments plus exact `f64` piercing markers where longitudinal
/// breaklines (e.g. curbs) cross the profile center plane.
pub(crate) fn extract_profile_dxf_overlay(
    win: &ProfileWindow,
    origin_world: DVec3,
    polylines: &[DxfPolyline3d],
    points: &[DxfPoint3d],
) -> ProfileDxfOverlay {
    let mut overlay = ProfileDxfOverlay::default();
    let mut seen: HashSet<(String, &'static str, i64, i64, i64)> = HashSet::new();
    let to_cross = |l: [f32; 3]| -> f32 {
        if win.use_x_as_cross_track {
            l[0]
        } else {
            l[1]
        }
    };

    for pt in points {
        let Some(local) = to_local_checked(pt.pos, origin_world) else {
            continue;
        };
        if in_window(local, win) && seen.insert(quant_key(&pt.layer, "point", pt.pos)) {
            overlay.markers.push(ProfileDxfMarker {
                layer: pt.layer.clone(),
                kind: "point",
                cross: to_cross(local),
                z: local[2],
                world_xyz: pt.pos,
            });
        }
    }

    let plane_axis = if win.use_x_as_cross_track { 1 } else { 0 };
    let origin_axis = if plane_axis == 1 {
        origin_world.y
    } else {
        origin_world.x
    };
    let plane_world = origin_axis + win.center_x as f64;

    for pl in polylines {
        let n = pl.vertices.len();
        if n == 0 {
            continue;
        }
        let is_suggest = pl.layer.starts_with("SUGGEST_");
        let seg_count = if pl.closed && n >= 2 {
            n
        } else {
            n.saturating_sub(1)
        };
        for i in 0..seg_count {
            let wa = pl.vertices[i];
            let wb = pl.vertices[(i + 1) % n];
            let (Some(la), Some(lb)) = (
                to_local_checked(wa, origin_world),
                to_local_checked(wb, origin_world),
            ) else {
                continue;
            };
            if let Some((t0, t1)) = clip_segment_to_slab(la, lb, win) {
                let pa = [
                    la[0] + t0 * (lb[0] - la[0]),
                    la[1] + t0 * (lb[1] - la[1]),
                    la[2] + t0 * (lb[2] - la[2]),
                ];
                let pb = [
                    la[0] + t1 * (lb[0] - la[0]),
                    la[1] + t1 * (lb[1] - la[1]),
                    la[2] + t1 * (lb[2] - la[2]),
                ];
                overlay.segments.push(ProfileDxfSegment {
                    layer: pl.layer.clone(),
                    is_suggest,
                    a: [to_cross(pa), pa[2]],
                    b: [to_cross(pb), pb[2]],
                });
            }

            // Compute exact f64 piercing point against the profile thickness plane.
            let denom = wb[plane_axis] - wa[plane_axis];
            if denom.abs() > 1e-9 {
                let t = (plane_world - wa[plane_axis]) / denom;
                if (0.0..=1.0).contains(&t) {
                    let w_pierce = [
                        wa[0] + t * (wb[0] - wa[0]),
                        wa[1] + t * (wb[1] - wa[1]),
                        wa[2] + t * (wb[2] - wa[2]),
                    ];
                    if let Some(l_pierce) = to_local_checked(w_pierce, origin_world) {
                        if in_window(l_pierce, win)
                            && seen.insert(quant_key(&pl.layer, "pierce", w_pierce))
                        {
                            overlay.markers.push(ProfileDxfMarker {
                                layer: pl.layer.clone(),
                                kind: "pierce",
                                cross: to_cross(l_pierce),
                                z: l_pierce[2],
                                world_xyz: w_pierce,
                            });
                        }
                    }
                }
            }
        }
        // Emit vertices after piercings so vertices sitting on the pierce plane don't duplicate.
        for &w in &pl.vertices {
            let Some(local) = to_local_checked(w, origin_world) else {
                continue;
            };
            if in_window(local, win)
                && !seen.contains(&quant_key(&pl.layer, "pierce", w))
                && seen.insert(quant_key(&pl.layer, "vertex", w))
            {
                overlay.markers.push(ProfileDxfMarker {
                    layer: pl.layer.clone(),
                    kind: "vertex",
                    cross: to_cross(local),
                    z: local[2],
                    world_xyz: w,
                });
            }
        }
    }

    overlay
}

pub(crate) fn marker_priority(kind: &str) -> u8 {
    match kind {
        "pierce" => 0,
        "point" => 1,
        _ => 2,
    }
}

/// Snap a cursor screen position inside the 2D profile pane to the nearest visible DXF
/// marker or cloud return. DXF gets only a small tie-break bias (`DXF_SNAP_BIAS_PX`) so
/// hovering directly on a nearby cloud gutter/flowline point stays selectable even right
/// next to a curb marker; ties favor `"pierce"` markers.
pub(crate) fn pick_profile_snap_point(
    cursor_px: [f32; 2],
    snap_radius_px: f32,
    clip_rect: Option<[f32; 4]>,
    overlay: &ProfileDxfOverlay,
    sample: &ProfileSample,
    origin_z: f64,
    to_screen: impl Fn(f32, f32) -> [f32; 2],
) -> Option<ProfileMeasurePoint> {
    let r = snap_radius_px.max(1.0);
    let r2 = r * r;
    let in_clip = |sp: [f32; 2]| -> bool {
        clip_rect.is_none_or(|[l, t, ri, b]| sp[0] >= l && sp[0] <= ri && sp[1] >= t && sp[1] <= b)
    };

    let mut best_dxf: Option<(f32, u8, ProfileMeasurePoint)> = None;
    for m in &overlay.markers {
        let sp = to_screen(m.cross, m.z);
        if !in_clip(sp) {
            continue;
        }
        let d2 = (cursor_px[0] - sp[0]).powi(2) + (cursor_px[1] - sp[1]).powi(2);
        let prio = marker_priority(m.kind);
        let better = best_dxf
            .as_ref()
            .is_none_or(|(bd, bp, _)| d2 < *bd - 1e-4 || ((d2 - *bd).abs() <= 1e-4 && prio < *bp));
        if d2 <= r2 && better {
            best_dxf = Some((
                d2,
                prio,
                ProfileMeasurePoint {
                    cross: m.cross,
                    z: m.z,
                    world_z: m.world_xyz[2],
                    source: format!("DXF {} · {}", m.layer, m.kind),
                },
            ));
        }
    }

    let mut best_cloud: Option<(f32, ProfileMeasurePoint)> = None;
    for cp in &sample.points {
        let sp = to_screen(cp.cross, cp.z);
        if !in_clip(sp) {
            continue;
        }
        let d2 = (cursor_px[0] - sp[0]).powi(2) + (cursor_px[1] - sp[1]).powi(2);
        if d2 <= r2 && best_cloud.as_ref().is_none_or(|(bd, _)| d2 < *bd) {
            best_cloud = Some((
                d2,
                ProfileMeasurePoint {
                    cross: cp.cross,
                    z: cp.z,
                    world_z: origin_z + cp.z as f64,
                    source: "Cloud".to_string(),
                },
            ));
        }
    }

    match (best_dxf, best_cloud) {
        (Some((dxf_d2, _, dxf_pt)), Some((cld_d2, cld_pt))) => {
            if dxf_d2.sqrt() <= cld_d2.sqrt() + DXF_SNAP_BIAS_PX {
                Some(dxf_pt)
            } else {
                Some(cld_pt)
            }
        }
        (Some((_, _, dxf_pt)), None) => Some(dxf_pt),
        (None, Some((_, cld_pt))) => Some(cld_pt),
        (None, None) => None,
    }
}

/// Compute signed 2D profile elevation delta, cross-track offset, slope distance, and grade%.
pub(crate) fn compute_profile_measurement(
    a: &ProfileMeasurePoint,
    b: &ProfileMeasurePoint,
) -> ProfileMeasurement {
    let d_cross = (b.cross - a.cross) as f64;
    let d_z = b.world_z - a.world_z;
    let slope_dist = d_cross.hypot(d_z);
    let grade_pct = (d_cross.abs() >= 1e-6).then(|| (d_z / d_cross.abs()) * 100.0);
    ProfileMeasurement {
        d_cross,
        d_z,
        slope_dist,
        grade_pct,
        a_source: a.source.clone(),
        b_source: b.source.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::{active_profile_window, ProfilePoint};
    use pcc_render::SliceBox;

    #[test]
    fn extract_profile_dxf_overlay_clips_endpoints_closes_and_pierces_both_axes() {
        let win = active_profile_window(&SliceBox::default(), 0.0, 2.0, false);
        let origin = DVec3::new(1000.0, 2000.0, 500.0);
        let polys = vec![
            // Longitudinal curb sloped in Y & Z from (-20, 2, 0.0) to (+20, 6, 0.4): at x=0 -> (0, 4.0, 0.2)
            DxfPolyline3d {
                layer: "CURB".into(),
                vertices: vec![[980.0, 2002.0, 500.0], [1020.0, 2006.0, 500.4]],
                closed: false,
            },
            // Out-of-slab line at x=50..60 must be excluded
            DxfPolyline3d {
                layer: "MARKING".into(),
                vertices: vec![[1050.0, 2000.0, 500.0], [1060.0, 2000.0, 500.0]],
                closed: false,
            },
            // Closed triangle whose wrap-around closing segment crosses x=0 at y=3.0, z=0.5
            DxfPolyline3d {
                layer: "SUGGEST_MARKING".into(),
                vertices: vec![
                    [1002.0, 2003.0, 500.5],
                    [1004.0, 2004.0, 500.5],
                    [998.0, 2003.0, 500.5],
                ],
                closed: true,
            },
            // Non-finite vertex safely ignored
            DxfPolyline3d {
                layer: "CURB".into(),
                vertices: vec![[f64::NAN, 2000.0, 500.0], [1000.0, 2001.0, 500.0]],
                closed: false,
            },
        ];
        let pts = vec![
            DxfPoint3d {
                layer: "POLE".into(),
                pos: [1000.5, 2006.0, 503.0],
            },
            DxfPoint3d {
                layer: "POLE".into(),
                pos: [1010.0, 2006.0, 503.0],
            },
        ];

        let ov = extract_profile_dxf_overlay(&win, origin, &polys, &pts);
        // Curb segment clipped to x in [-1, 1] -> y in [3.9, 4.1], z in [0.19, 0.21].
        let curb_seg = ov.segments.iter().find(|s| s.layer == "CURB").unwrap();
        assert!((curb_seg.a[0] - 3.9).abs() < 1e-4 && (curb_seg.a[1] - 0.19).abs() < 1e-4);
        assert!((curb_seg.b[0] - 4.1).abs() < 1e-4 && (curb_seg.b[1] - 0.21).abs() < 1e-4);
        // Closed triangle wrap-around segment must pierce at (1000, 2003, 500.5).
        assert!(ov
            .segments
            .iter()
            .any(|s| s.layer == "SUGGEST_MARKING" && s.is_suggest));
        let tri_pierce = ov
            .markers
            .iter()
            .find(|m| {
                m.kind == "pierce"
                    && m.layer == "SUGGEST_MARKING"
                    && (m.world_xyz[1] - 2003.0).abs() < 1e-6
            })
            .expect("closed polyline wrap-around segment must pierce plane at y=2003.0");
        assert!((tri_pierce.world_xyz[0] - 1000.0).abs() < 1e-6);
        assert!((tri_pierce.world_xyz[2] - 500.5).abs() < 1e-6);

        let curb_pierce = ov
            .markers
            .iter()
            .find(|m| m.kind == "pierce" && m.layer == "CURB")
            .unwrap();
        assert!((curb_pierce.world_xyz[0] - 1000.0).abs() < 1e-6);
        assert!((curb_pierce.world_xyz[1] - 2004.0).abs() < 1e-6);
        assert!((curb_pierce.world_xyz[2] - 500.2).abs() < 1e-6);

        let pole_pts: Vec<_> = ov.markers.iter().filter(|m| m.kind == "point").collect();
        assert_eq!(pole_pts.len(), 1);
        assert!((pole_pts[0].cross - 6.0).abs() < 1e-4);

        // Thin Y-slab uses X as cross-track and Y as piercing plane.
        let y_slice = SliceBox {
            enabled: true,
            min: [-10.0, 4.0, -1.0],
            max: [10.0, 6.0, 2.0],
        };
        let y_win = active_profile_window(&y_slice, 0.0, 2.0, true);
        assert!(y_win.use_x_as_cross_track);
        assert!((y_win.center_x - 5.0).abs() < 1e-5);
        let y_ov = extract_profile_dxf_overlay(&y_win, origin, &polys, &[]);
        let y_pierce = y_ov
            .markers
            .iter()
            .find(|m| m.kind == "pierce" && m.layer == "CURB")
            .unwrap();
        // Curb (local x=-20..20, y=2..6, z=0..0.4) hits y=5.0 at t=0.75 -> x=10, z=0.3.
        assert!((y_pierce.cross - 10.0).abs() < 1e-4);
        assert!((y_pierce.world_xyz[1] - 2005.0).abs() < 1e-6);
        assert!((y_pierce.world_xyz[2] - 500.3).abs() < 1e-6);

        // slice.enabled && !sync_3d clamps effective_center into [x0, x1].
        let clamped_slice = SliceBox {
            enabled: true,
            min: [10.0, -10.0, -1.0],
            max: [20.0, 10.0, 2.0],
        };
        let c_win = active_profile_window(&clamped_slice, 9.0, 4.0, false);
        assert!((c_win.center_x - 10.0).abs() < 1e-5);
        assert!(c_win.center_x >= c_win.x0 && c_win.center_x <= c_win.x1);
    }

    #[test]
    fn dedups_vertex_and_pierce_at_same_world_coord_and_clips_huge_dashed_lines() {
        let win = active_profile_window(&SliceBox::default(), 0.0, 2.0, false);
        let origin = DVec3::ZERO;
        let polys = vec![DxfPolyline3d {
            layer: "CURB".into(),
            vertices: vec![[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            closed: false,
        }];
        let ov = extract_profile_dxf_overlay(&win, origin, &polys, &[]);
        let at_origin: Vec<_> = ov
            .markers
            .iter()
            .filter(|m| m.world_xyz[0].abs() < 1e-6)
            .collect();
        assert_eq!(at_origin.len(), 1);
        assert_eq!(at_origin[0].kind, "pierce");

        // Huge off-screen line clips cleanly to rect.
        let rect = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(100.0, 100.0));
        let clipped = clip_2d_to_rect(egui::pos2(-1e7, 50.0), egui::pos2(1e7, 50.0), rect).unwrap();
        assert!((clipped.0.x - 0.0).abs() < 1e-2 && (clipped.1.x - 100.0).abs() < 1e-2);
        assert!(
            clip_2d_to_rect(egui::pos2(-50.0, -50.0), egui::pos2(-10.0, -10.0), rect).is_none()
        );
    }

    #[test]
    fn profile_snap_competition_bias_clip_cloud_fallback_and_signed_grade() {
        let ov = ProfileDxfOverlay {
            segments: Vec::new(),
            markers: vec![
                ProfileDxfMarker {
                    layer: "CURB".into(),
                    kind: "vertex",
                    cross: 4.0,
                    z: 0.25,
                    world_xyz: [1000.0, 2004.0, 500.25],
                },
                ProfileDxfMarker {
                    layer: "CURB".into(),
                    kind: "pierce",
                    cross: 4.0,
                    z: 0.25,
                    world_xyz: [1000.0, 2004.0, 500.25],
                },
                ProfileDxfMarker {
                    layer: "SIGN".into(),
                    kind: "point",
                    cross: 4.3, // 6 px right of curb
                    z: 0.25,
                    world_xyz: [1000.0, 2004.3, 500.25],
                },
            ],
        };
        let sample = ProfileSample {
            points: vec![
                ProfilePoint {
                    cross: 4.0,
                    z: -0.25, // 10 px below curb
                    rgba: [200, 200, 200, 255],
                },
                ProfilePoint {
                    cross: 8.0,
                    z: 0.10,
                    rgba: [200, 200, 200, 255],
                },
                ProfilePoint {
                    cross: 8.2, // 4 px right of cloud 8.0
                    z: 0.10,
                    rgba: [200, 200, 200, 255],
                },
            ],
            cross_min: 0.0,
            cross_max: 10.0,
        };
        let to_screen = |c: f32, z: f32| [c * 20.0, (5.0 - z) * 20.0];

        // Exact tie on curb favors "pierce" over "vertex" and beats farther SIGN.
        let hit_dxf =
            pick_profile_snap_point([80.0, 95.0], 12.0, None, &ov, &sample, 500.0, to_screen)
                .unwrap();
        assert_eq!(hit_dxf.source, "DXF CURB · pierce");
        assert!((hit_dxf.world_z - 500.25).abs() < 1e-6);

        // Hovering directly on gutter cloud point (10 px below DXF curb) MUST pick Cloud!
        let hit_gutter =
            pick_profile_snap_point([80.0, 105.0], 12.0, None, &ov, &sample, 500.0, to_screen)
                .unwrap();
        assert_eq!(hit_gutter.source, "Cloud");
        assert!((hit_gutter.world_z - 499.75).abs() < 1e-6);

        // Competition among cloud points chooses the closer one (8.2 @ 164px vs 8.0 @ 160px).
        let hit_cld =
            pick_profile_snap_point([163.0, 98.0], 12.0, None, &ov, &sample, 500.0, to_screen)
                .unwrap();
        assert!((hit_cld.cross - 8.2).abs() < 1e-5);
        assert!((hit_cld.world_z - 500.10).abs() < 1e-5);

        // Boundary check kills r+r (=24) vs r*r (=144): dist=14 is outside r=12!
        assert!(pick_profile_snap_point(
            [163.0, 112.0],
            12.0,
            None,
            &ov,
            &sample,
            500.0,
            to_screen
        )
        .is_none());
        // Clip rect excludes visible marker outside frame.
        assert!(pick_profile_snap_point(
            [80.0, 95.0],
            12.0,
            Some([0.0, 0.0, 70.0, 100.0]),
            &ov,
            &sample,
            500.0,
            to_screen
        )
        .is_none());

        let m_vert = compute_profile_measurement(&hit_dxf, &hit_gutter);
        assert!((m_vert.d_z - (-0.5)).abs() < 1e-6);
        assert!((m_vert.d_cross).abs() < 1e-6);
        assert!(m_vert.grade_pct.is_none());

        let pt_neg = ProfileMeasurePoint {
            cross: 2.0,
            z: 0.05,
            world_z: 500.05,
            source: "Cloud".into(),
        };
        let m_slope = compute_profile_measurement(&hit_dxf, &pt_neg);
        assert!((m_slope.d_cross - (-2.0)).abs() < 1e-6);
        assert!((m_slope.d_z - (-0.20)).abs() < 1e-6);
        assert!((m_slope.slope_dist - 2.0_f64.hypot(0.20)).abs() < 1e-6);
        assert!((m_slope.grade_pct.unwrap() - (-10.0)).abs() < 1e-4);
    }
}
