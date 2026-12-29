use crate::profile::{active_profile_window, ProfileSample, ProfileWindow};
use crate::profile_dxf::{
    clip_2d_to_rect, compute_profile_measurement, extract_profile_dxf_overlay, fnv_mix,
    marker_priority, pick_profile_snap_point, ProfileDxfMarker, ProfileDxfOverlay,
    ProfileMeasurePoint, ProfileOverlayCacheKey, PROFILE_SNAP_RADIUS_PX,
};
use crate::theme;
use crate::viewport::clean_units;
use crate::PccApp;
use eframe::egui;
use serde_json::{json, Map, Value};

const RPC_DXF_SNAP_RADIUS: f64 = 0.05;
const MAX_DASH_SEGMENTS: usize = 512;

fn layer_color_2d(layer: &str) -> egui::Color32 {
    if layer.starts_with("SUGGEST_") {
        theme::ACCENT_AMBER
    } else if layer.contains("CURB") {
        egui::Color32::from_rgb(248, 113, 113)
    } else if layer.contains("MARKING") || layer.contains("CENTERLINE") {
        egui::Color32::from_rgb(250, 204, 21)
    } else if layer.contains("POLE") || layer.contains("SIGN") || layer.contains("SIGNAL") {
        egui::Color32::from_rgb(251, 146, 60)
    } else {
        theme::ACCENT_CYAN
    }
}

fn draw_diamond(painter: &egui::Painter, center: egui::Pos2, r: f32, col: egui::Color32) {
    let pts = vec![
        egui::pos2(center.x, center.y - r),
        egui::pos2(center.x + r, center.y),
        egui::pos2(center.x, center.y + r),
        egui::pos2(center.x - r, center.y),
    ];
    painter.add(egui::Shape::convex_polygon(
        pts,
        col,
        egui::Stroke::new(1.0_f32, theme::VOID_CANVAS),
    ));
}

fn draw_dashed_line_2d(
    painter: &egui::Painter,
    p0: egui::Pos2,
    p1: egui::Pos2,
    clip: egui::Rect,
    stroke: egui::Stroke,
) {
    let Some((c0, c1)) = clip_2d_to_rect(p0, p1, clip) else {
        return;
    };
    let diff = c1 - c0;
    let len = diff.length();
    if !len.is_finite() || len < 1.0 {
        return;
    }
    let dir = diff / len;
    let mut s = 0.0f32;
    let mut steps = 0usize;
    while s < len && steps < MAX_DASH_SEGMENTS {
        let e = (s + 6.0).min(len);
        painter.line_segment([c0 + dir * s, c0 + dir * e], stroke);
        s += 10.0;
        steps += 1;
    }
}

fn parse_opt_bool(params: &Value, key: &str) -> std::result::Result<Option<bool>, String> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(format!("Invalid params: '{}' must be a boolean", key)),
    }
}

fn parse_opt_2d_f64(params: &Value, key: &str) -> std::result::Result<Option<[f64; 2]>, String> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(arr)) if arr.len() == 2 => {
            let (Some(c), Some(z)) = (arr[0].as_f64(), arr[1].as_f64()) else {
                return Err(format!("Invalid '{}': expected [cross, z] numbers", key));
            };
            if !c.is_finite()
                || !z.is_finite()
                || !(c as f32).is_finite()
                || !(z as f32).is_finite()
            {
                return Err(format!("Invalid '{}': coordinates must be finite", key));
            }
            Ok(Some([c, z]))
        }
        Some(_) => Err(format!("Invalid '{}': expected [cross, z] array", key)),
    }
}

impl PccApp {
    fn profile_overlay_cache_key(&self, win: &ProfileWindow) -> ProfileOverlayCacheKey {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fnv_mix(&mut h, &self.cloud.origin_world.x.to_bits().to_le_bytes());
        fnv_mix(&mut h, &self.cloud.origin_world.y.to_bits().to_le_bytes());
        fnv_mix(&mut h, &self.cloud.origin_world.z.to_bits().to_le_bytes());
        fnv_mix(&mut h, &[self.qa_status_filter as u8]);
        fnv_mix(
            &mut h,
            &(std::sync::Arc::as_ptr(&self.cloud.points) as usize).to_le_bytes(),
        );
        fnv_mix(&mut h, &self.cloud.points.len().to_le_bytes());
        if let Some(ref ov) = self.overlay_dxf {
            fnv_mix(&mut h, &ov.polylines.len().to_le_bytes());
            fnv_mix(&mut h, &ov.points.len().to_le_bytes());
            for pl in &ov.polylines {
                fnv_mix(&mut h, pl.layer.as_bytes());
                fnv_mix(&mut h, &[pl.closed as u8]);
                fnv_mix(&mut h, &pl.vertices.len().to_le_bytes());
                for v in &pl.vertices {
                    fnv_mix(&mut h, &v[0].to_bits().to_le_bytes());
                    fnv_mix(&mut h, &v[1].to_bits().to_le_bytes());
                    fnv_mix(&mut h, &v[2].to_bits().to_le_bytes());
                }
            }
            for pt in &ov.points {
                fnv_mix(&mut h, pt.layer.as_bytes());
                fnv_mix(&mut h, &pt.pos[0].to_bits().to_le_bytes());
                fnv_mix(&mut h, &pt.pos[1].to_bits().to_le_bytes());
                fnv_mix(&mut h, &pt.pos[2].to_bits().to_le_bytes());
            }
        }
        let mut hidden_sum = 0u64;
        for layer in &self.overlay_hidden_layers {
            let mut lh = 0xcbf2_9ce4_8422_2325u64;
            fnv_mix(&mut lh, layer.as_bytes());
            hidden_sum ^= lh;
        }
        fnv_mix(&mut h, &hidden_sum.to_le_bytes());
        fnv_mix(&mut h, &self.drafted_polylines.len().to_le_bytes());
        for pl in &self.drafted_polylines {
            fnv_mix(&mut h, pl.layer.as_bytes());
            fnv_mix(&mut h, &[pl.closed as u8]);
            for v in &pl.vertices {
                fnv_mix(&mut h, &v[0].to_bits().to_le_bytes());
                fnv_mix(&mut h, &v[1].to_bits().to_le_bytes());
                fnv_mix(&mut h, &v[2].to_bits().to_le_bytes());
            }
        }
        fnv_mix(&mut h, &self.added_points.len().to_le_bytes());
        for pt in &self.added_points {
            fnv_mix(&mut h, pt.layer.as_bytes());
            fnv_mix(&mut h, &pt.pos[0].to_bits().to_le_bytes());
            fnv_mix(&mut h, &pt.pos[1].to_bits().to_le_bytes());
            fnv_mix(&mut h, &pt.pos[2].to_bits().to_le_bytes());
        }
        fnv_mix(&mut h, &self.qa_queue.flags.len().to_le_bytes());
        for f in &self.qa_queue.flags {
            fnv_mix(&mut h, f.id.as_bytes());
            fnv_mix(&mut h, f.layer.as_bytes());
            fnv_mix(&mut h, &[f.status as u8]);
            for v in &f.polyline_local {
                fnv_mix(&mut h, &v[0].to_bits().to_le_bytes());
                fnv_mix(&mut h, &v[1].to_bits().to_le_bytes());
                fnv_mix(&mut h, &v[2].to_bits().to_le_bytes());
            }
        }
        let mut rev_sum = 0u64;
        for (k, v) in &self.feature_reviews {
            let mut rh = 0xcbf2_9ce4_8422_2325u64;
            fnv_mix(&mut rh, k.as_bytes());
            fnv_mix(&mut rh, &[*v as u8]);
            rev_sum ^= rh;
        }
        fnv_mix(&mut h, &rev_sum.to_le_bytes());
        ProfileOverlayCacheKey {
            win_bits: [
                win.x0.to_bits(),
                win.x1.to_bits(),
                win.y0.to_bits(),
                win.y1.to_bits(),
                win.z0.to_bits(),
                win.z1.to_bits(),
                u32::from(win.use_x_as_cross_track),
                win.center_x.to_bits(),
            ],
            geometry_hash: h,
        }
    }

    pub(crate) fn current_profile_dxf_overlay(&mut self) -> ProfileDxfOverlay {
        let win = active_profile_window(
            &self.slice,
            self.profile_center_x,
            self.profile_depth,
            self.profile_sync_3d,
        );
        let key = self.profile_overlay_cache_key(&win);
        if let Some((ref ck, ref ov)) = self.profile_measure.cached_overlay {
            if *ck == key {
                return ov.clone();
            }
        }
        let (polylines, points) = self.visible_dxf_geometry();
        let ov = extract_profile_dxf_overlay(&win, self.cloud.origin_world, &polylines, &points);
        self.profile_measure.cached_overlay = Some((key, ov.clone()));
        ov
    }

    pub(crate) fn extend_state_with_profile_measure(&mut self, state: &mut Map<String, Value>) {
        let ov_count = if self.profile_measure.show_dxf {
            self.current_profile_dxf_overlay().marker_count()
        } else {
            0
        };
        state.insert(
            "profile_dxf_overlay_count".into(),
            Value::from(ov_count as u64),
        );
        state.insert(
            "profile_measure_points".into(),
            serde_json::to_value(&self.profile_measure.points).unwrap_or(Value::Null),
        );
    }

    pub(crate) fn handle_rpc_profile_measure(
        &mut self,
        id: Value,
        params: &Value,
    ) -> Option<Value> {
        let ok = |result: Value| Some(json!({ "jsonrpc": "2.0", "id": id, "result": result }));
        let err = |code: i32, msg: &str| {
            Some(json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": msg } }))
        };

        let clear_req = match parse_opt_bool(params, "clear_profile_measure") {
            Ok(v) => v == Some(true),
            Err(m) => return err(-32602, &m),
        };
        let snap_dxf = match parse_opt_bool(params, "snap_dxf") {
            Ok(v) => v.unwrap_or(true),
            Err(m) => return err(-32602, &m),
        };
        if let Err(m) = parse_opt_bool(params, "profile_slice") {
            return err(-32602, &m);
        }
        let p1_opt = match parse_opt_2d_f64(params, "profile_p1") {
            Ok(v) => v,
            Err(m) => return err(-32602, &m),
        };
        let p2_opt = match parse_opt_2d_f64(params, "profile_p2") {
            Ok(v) => v,
            Err(m) => return err(-32602, &m),
        };
        if clear_req && (p1_opt.is_some() || p2_opt.is_some()) {
            return err(
                -32602,
                "Invalid params: cannot combine 'clear_profile_measure' with profile_p1/profile_p2",
            );
        }
        if p1_opt.is_some() != p2_opt.is_some() {
            return err(
                -32602,
                "Invalid params: provide both 'profile_p1' and 'profile_p2' together",
            );
        }
        if clear_req {
            self.profile_measure.points.clear();
            return ok(json!({ "cleared": true, "profile_measure_points": [] }));
        }

        let overlay = if self.profile_measure.show_dxf {
            self.current_profile_dxf_overlay()
        } else {
            ProfileDxfOverlay::default()
        };
        let o_z = self.cloud.origin_world.z;
        let resolve_pt = |raw: [f64; 2]| -> ProfileMeasurePoint {
            if snap_dxf {
                let r2 = RPC_DXF_SNAP_RADIUS * RPC_DXF_SNAP_RADIUS;
                let mut best: Option<(f64, u8, &ProfileDxfMarker)> = None;
                for m in &overlay.markers {
                    let d2 = (m.cross as f64 - raw[0]).powi(2) + (m.z as f64 - raw[1]).powi(2);
                    let prio = marker_priority(m.kind);
                    let better = best.is_none_or(|(bd, bp, _)| {
                        d2 < bd - 1e-9 || ((d2 - bd).abs() <= 1e-9 && prio < bp)
                    });
                    if d2 <= r2 && better {
                        best = Some((d2, prio, m));
                    }
                }
                if let Some((_, _, m)) = best {
                    return ProfileMeasurePoint {
                        cross: m.cross,
                        z: m.z,
                        world_z: m.world_xyz[2],
                        source: format!("DXF {} · {}", m.layer, m.kind),
                    };
                }
            }
            ProfileMeasurePoint {
                cross: raw[0] as f32,
                z: raw[1] as f32,
                world_z: o_z + raw[1],
                source: "Manual".to_string(),
            }
        };

        let mut measurement_json = Value::Null;
        if let (Some(r1), Some(r2)) = (p1_opt, p2_opt) {
            let a = resolve_pt(r1);
            let b = resolve_pt(r2);
            let m = compute_profile_measurement(&a, &b);
            self.profile_measure.points = vec![a, b];
            measurement_json = json!({
                "d_cross": m.d_cross,
                "d_z": m.d_z,
                "slope_dist": m.slope_dist,
                "grade_pct": m.grade_pct,
                "a_source": m.a_source,
                "b_source": m.b_source,
            });
        }

        let mut ordered: Vec<&ProfileDxfMarker> = overlay.markers.iter().collect();
        ordered.sort_by_key(|m| marker_priority(m.kind));
        let truncated = ordered.len() > 32;
        let sample_markers: Vec<Value> = ordered
            .into_iter()
            .take(32)
            .map(|m| {
                json!({
                    "layer": m.layer,
                    "kind": m.kind,
                    "cross": m.cross,
                    "z": m.z,
                    "world_z": m.world_xyz[2],
                })
            })
            .collect();

        ok(json!({
            "profile_slice": true,
            "show_dxf": self.profile_measure.show_dxf,
            "segment_count": overlay.segments.len(),
            "marker_count": overlay.markers.len(),
            "truncated": truncated,
            "markers": sample_markers,
            "profile_measure_points": self.profile_measure.points,
            "measurement": measurement_json,
        }))
    }

    pub(crate) fn draw_profile_dxf_and_measure(
        &mut self,
        ui: &egui::Ui,
        painter: &egui::Painter,
        canvas_rect: egui::Rect,
        to_screen: impl Fn(f32, f32) -> egui::Pos2,
        sample: &ProfileSample,
    ) {
        let overlay = if self.profile_measure.show_dxf {
            self.current_profile_dxf_overlay()
        } else {
            ProfileDxfOverlay::default()
        };

        if self.profile_measure.show_dxf {
            for seg in &overlay.segments {
                let p0 = to_screen(seg.a[0], seg.a[1]);
                let p1 = to_screen(seg.b[0], seg.b[1]);
                let stroke = egui::Stroke::new(1.8_f32, layer_color_2d(&seg.layer));
                if seg.is_suggest {
                    draw_dashed_line_2d(painter, p0, p1, canvas_rect, stroke);
                } else if let Some((c0, c1)) = clip_2d_to_rect(p0, p1, canvas_rect) {
                    painter.line_segment([c0, c1], stroke);
                }
            }
            for m in &overlay.markers {
                let sp = to_screen(m.cross, m.z);
                if canvas_rect.contains(sp) {
                    let r = if m.kind == "pierce" { 5.0 } else { 3.5 };
                    draw_diamond(painter, sp, r, layer_color_2d(&m.layer));
                }
            }
        }

        let resp = ui.interact(
            canvas_rect,
            egui::Id::new("pcc_profile_measure_canvas"),
            egui::Sense::click(),
        );
        if resp.secondary_clicked() && !self.profile_measure.points.is_empty() {
            self.profile_measure.points.clear();
            self.status_msg = "Cleared 2D profile measurement".into();
        }
        let origin_z = self.cloud.origin_world.z;
        let units = clean_units(&self.cloud.crs.units)
            .map(|u| format!(" {}", u))
            .unwrap_or_default();
        let clip = [
            canvas_rect.left(),
            canvas_rect.top(),
            canvas_rect.right(),
            canvas_rect.bottom(),
        ];

        if let Some(hover) = resp.hover_pos() {
            if canvas_rect.contains(hover) {
                if let Some(snapped) = pick_profile_snap_point(
                    [hover.x, hover.y],
                    PROFILE_SNAP_RADIUS_PX,
                    Some(clip),
                    &overlay,
                    sample,
                    origin_z,
                    |c, z| {
                        let p = to_screen(c, z);
                        [p.x, p.y]
                    },
                ) {
                    let sp = to_screen(snapped.cross, snapped.z);
                    painter.circle_stroke(
                        sp,
                        7.0,
                        egui::Stroke::new(1.8_f32, egui::Color32::from_rgb(255, 224, 46)),
                    );
                    let tip = format!("{} · Z {:.3}{}", snapped.source, snapped.world_z, units);
                    let galley = painter.layout_no_wrap(
                        tip,
                        egui::FontId::proportional(10.5),
                        theme::TEXT_PRIMARY,
                    );
                    let pos = egui::pos2(
                        (sp.x + 10.0).min(canvas_rect.right() - galley.size().x - 8.0),
                        (sp.y - galley.size().y - 8.0).max(canvas_rect.top() + 4.0),
                    );
                    let pill = egui::Rect::from_min_size(
                        pos - egui::vec2(4.0, 2.0),
                        galley.size() + egui::vec2(8.0, 4.0),
                    );
                    painter.rect_filled(pill, 4.0, theme::GLASS_STRONG);
                    painter.galley(pos, galley, theme::TEXT_PRIMARY);

                    if resp.clicked_by(egui::PointerButton::Primary) {
                        if self.profile_measure.points.len() >= 2 {
                            self.profile_measure.points.clear();
                        }
                        self.profile_measure.points.push(snapped);
                    }
                }
            }
        }

        let win = active_profile_window(
            &self.slice,
            self.profile_center_x,
            self.profile_depth,
            self.profile_sync_3d,
        );
        let cross_lbl = if win.use_x_as_cross_track {
            "ΔX"
        } else {
            "ΔY"
        };
        let amber = egui::Color32::from_rgb(255, 224, 46);
        for pt in &self.profile_measure.points {
            let sp = to_screen(pt.cross, pt.z);
            painter.circle_filled(sp, 4.5, amber);
            painter.circle_stroke(sp, 4.5, egui::Stroke::new(1.2_f32, theme::VOID_CANVAS));
        }
        if self.profile_measure.points.len() >= 2 {
            let a = &self.profile_measure.points[0];
            let b = &self.profile_measure.points[1];
            let pa = to_screen(a.cross, a.z);
            let pb = to_screen(b.cross, b.z);
            painter.line_segment([pa, pb], egui::Stroke::new(2.0_f32, amber));
            let m = compute_profile_measurement(a, b);
            let grade_txt = m
                .grade_pct
                .map(|g| format!(" · {:.1}%", g))
                .unwrap_or_default();
            let hud = format!(
                "ΔZ {:+.3}{} · {} {:.3}{} · Slope Dist {:.3}{}{}",
                m.d_z,
                units,
                cross_lbl,
                m.d_cross.abs(),
                units,
                m.slope_dist,
                units,
                grade_txt
            );
            let galley = painter.layout_no_wrap(hud, egui::FontId::proportional(11.0), amber);
            let pos = egui::pos2(canvas_rect.left() + 8.0, canvas_rect.top() + 8.0);
            let pill = egui::Rect::from_min_size(
                pos - egui::vec2(5.0, 3.0),
                galley.size() + egui::vec2(10.0, 6.0),
            );
            painter.rect_filled(pill, 5.0, theme::GLASS_STRONG);
            painter.rect_stroke(
                pill,
                5.0,
                egui::Stroke::new(1.0_f32, amber),
                egui::StrokeKind::Inside,
            );
            painter.galley(pos, galley, amber);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;
    use pcc_core::DxfPolyline3d;

    #[test]
    fn rpc_profile_measure_validation_atomicity_and_snap_radius() {
        let mut app = test_app(false);
        app.profile_center_x = 0.0;
        app.drafted_polylines.push(DxfPolyline3d {
            layer: "CURB".into(),
            vertices: vec![
                [
                    app.cloud.origin_world.x - 10.0,
                    app.cloud.origin_world.y + 4.0,
                    app.cloud.origin_world.z + 0.25,
                ],
                [
                    app.cloud.origin_world.x + 10.0,
                    app.cloud.origin_world.y + 4.0,
                    app.cloud.origin_world.z + 0.25,
                ],
            ],
            closed: false,
        });

        // Default snap_dxf:true snaps curb [4.0, 0.24] to DXF CURB pierce, leaves gutter [4.05, 0.10] Manual.
        let res = app
            .handle_control_rpc(
                json!(1),
                "pcc.measure",
                &json!({
                    "profile_slice": true,
                    "profile_p1": [4.0, 0.24],
                    "profile_p2": [4.05, 0.10],
                }),
            )
            .unwrap();
        assert_eq!(
            res["result"]["measurement"]["a_source"],
            "DXF CURB · pierce"
        );
        assert_eq!(res["result"]["measurement"]["b_source"], "Manual");
        let d_z = res["result"]["measurement"]["d_z"].as_f64().unwrap();
        assert!((d_z - (-0.15)).abs() < 1e-5);

        // show_dxf=false reports overlay count 0 and disables DXF snapping in pcc.measure.
        app.profile_measure.show_dxf = false;
        let st_off = app
            .handle_control_rpc(json!(2), "pcc.state", &json!({}))
            .unwrap();
        assert_eq!(st_off["result"]["profile_dxf_overlay_count"], 0);
        let no_snap_res = app
            .handle_control_rpc(
                json!(20),
                "pcc.measure",
                &json!({
                    "profile_slice": true,
                    "profile_p1": [4.0, 0.24],
                    "profile_p2": [4.05, 0.10],
                }),
            )
            .unwrap();
        assert_eq!(no_snap_res["result"]["measurement"]["a_source"], "Manual");
        app.profile_measure.show_dxf = true;

        // Invalid calls must be atomic (do not mutate measure_mode, dxf_snap, or points).
        app.measure_mode = false;
        app.measure_dxf_snap = true;
        for bad_params in [
            json!({"measure_mode": true, "dxf_snap": false, "profile_p1": [1.0, 2.0]}),
            json!({"measure_mode": true, "profile_p1": [1e39, 0.0], "profile_p2": [2.0, 0.0]}),
            json!({"clear_profile_measure": true, "profile_p1": [0.0, 0.0], "profile_p2": [1.0, 1.0]}),
            json!({"snap_dxf": "false", "profile_slice": true}),
            json!({"profile_slice": "yes"}),
            json!({"clear_profile_measure": "true"}),
        ] {
            let bad = app
                .handle_control_rpc(json!(3), "pcc.measure", &bad_params)
                .unwrap();
            assert_eq!(
                bad["error"]["code"], -32602,
                "expected -32602 for {bad_params}"
            );
            assert!(!app.measure_mode);
            assert!(app.measure_dxf_snap);
            assert_eq!(app.profile_measure.points.len(), 2);
        }

        // clear + clear_profile_measure clears both.
        app.measure_points.push(pcc_core::PointMeasurement {
            world_xyz: [0.0, 0.0, 0.0],
            local_xyz: [0.0, 0.0, 0.0],
            classification: 2,
            intensity: 0.5,
            snap_kind: None,
            snap_layer: None,
        });
        let clr = app
            .handle_control_rpc(
                json!(4),
                "pcc.measure",
                &json!({"clear": true, "clear_profile_measure": true}),
            )
            .unwrap();
        assert_eq!(clr["result"]["cleared"], true);
        assert!(app.measure_points.is_empty());
        assert!(app.profile_measure.points.is_empty());

        // Demo reload clears stale profile measurement points.
        app.profile_measure.points.push(ProfileMeasurePoint {
            cross: 1.0,
            z: 2.0,
            world_z: 3.0,
            source: "Manual".into(),
        });
        app.execute_command("demo");
        assert!(app.profile_measure.points.is_empty());
    }
}
