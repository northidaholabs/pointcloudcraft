use crate::workspace::QaStatusFilter;
use crate::PccApp;
use pcc_core::{
    feature_id_for_point, feature_id_for_polyline, measure_distance,
    nearest_dxf_point_to_world_with_mode, polygon_area_2d, DxfDocument, DxfPoint3d, DxfPolyline3d,
    FeatureReviewStatus, PointMeasurement, QaFlag, QaStatus,
};
use serde_json::{json, Value};
use std::collections::BTreeSet;

fn is_qa_flag_snappable(
    flag: &QaFlag,
    hidden_layers: &BTreeSet<String>,
    show_rejected: bool,
) -> bool {
    if flag.polyline_local.len() < 2 || flag.status == QaStatus::Accepted {
        return false;
    }
    !hidden_layers.contains(&flag.layer) && (flag.status != QaStatus::Rejected || show_rejected)
}

fn parse_pt3_local(v: &Value) -> Option<[f64; 3]> {
    let arr = v.as_array()?;
    if arr.len() != 3 {
        return None;
    }
    let x = arr[0].as_f64()?;
    let y = arr[1].as_f64()?;
    let z = arr[2].as_f64()?;
    (x.is_finite() && y.is_finite() && z.is_finite()).then_some([x, y, z])
}

impl PccApp {
    /// Early-exit check whether any snappable DXF polyline or point is currently visible,
    /// avoiding per-frame cloning inside HUD rendering.
    /// Note: rejected QA flags are excluded unless `qa_status_filter == QaStatusFilter::Rejected`
    /// (faded-red rejected flags remain drawn in `build_scene_lines` for review context only).
    pub(crate) fn has_visible_dxf_geometry(&self) -> bool {
        let show_rejected = self.qa_status_filter == QaStatusFilter::Rejected;
        let keep_id = |id: &str, default_status: FeatureReviewStatus| -> bool {
            let st = self
                .feature_reviews
                .get(id)
                .copied()
                .unwrap_or(default_status);
            st != FeatureReviewStatus::Rejected || show_rejected
        };

        if let Some(ov) = &self.overlay_dxf {
            if ov.polylines.iter().any(|pl| {
                !self.overlay_hidden_layers.contains(&pl.layer)
                    && keep_id(
                        &feature_id_for_polyline(&pl.layer, &pl.vertices),
                        FeatureReviewStatus::Unreviewed,
                    )
            }) || ov.points.iter().any(|pt| {
                !self.overlay_hidden_layers.contains(&pt.layer)
                    && keep_id(
                        &feature_id_for_point(&pt.layer, pt.pos),
                        FeatureReviewStatus::Unreviewed,
                    )
            }) {
                return true;
            }
        }

        if self.drafted_polylines.iter().any(|pl| {
            !self.overlay_hidden_layers.contains(&pl.layer)
                && keep_id(
                    &feature_id_for_polyline(&pl.layer, &pl.vertices),
                    FeatureReviewStatus::Verified,
                )
        }) || self.added_points.iter().any(|pt| {
            !self.overlay_hidden_layers.contains(&pt.layer)
                && keep_id(
                    &feature_id_for_point(&pt.layer, pt.pos),
                    FeatureReviewStatus::Verified,
                )
        }) {
            return true;
        }

        if self.qa_queue.flags.iter().any(|flag| {
            if flag.polyline_local.len() < 2 {
                return false;
            }
            if flag.status == QaStatus::Accepted {
                let target_layer = flag.layer.strip_prefix("SUGGEST_").unwrap_or(&flag.layer);
                !self.overlay_hidden_layers.contains(target_layer)
            } else {
                is_qa_flag_snappable(flag, &self.overlay_hidden_layers, show_rejected)
            }
        }) {
            return true;
        }

        if let Ok(doc) = DxfDocument::demo_baseline(&self.cloud) {
            if doc
                .polylines
                .iter()
                .any(|pl| !self.overlay_hidden_layers.contains(&pl.layer))
                || doc
                    .points
                    .iter()
                    .any(|pt| !self.overlay_hidden_layers.contains(&pt.layer))
            {
                return true;
            }
        }

        false
    }

    /// Collect all currently snappable DXF polylines and points (overlay, drafted, human-added,
    /// accepted/pending QA polylines, and built-in cloud baseline). Rejected QA flags are
    /// excluded unless `qa_status_filter == QaStatusFilter::Rejected` (even though
    /// `build_scene_lines` still draws them in faded red for review context).
    pub(crate) fn visible_dxf_geometry(&self) -> (Vec<DxfPolyline3d>, Vec<DxfPoint3d>) {
        let show_rejected = self.qa_status_filter == QaStatusFilter::Rejected;
        let keep_id = |id: &str, default_status: FeatureReviewStatus| -> bool {
            let st = self
                .feature_reviews
                .get(id)
                .copied()
                .unwrap_or(default_status);
            st != FeatureReviewStatus::Rejected || show_rejected
        };
        let mut polylines = Vec::new();
        let mut points = Vec::new();

        if let Some(ov) = &self.overlay_dxf {
            for pl in &ov.polylines {
                if !self.overlay_hidden_layers.contains(&pl.layer)
                    && keep_id(
                        &feature_id_for_polyline(&pl.layer, &pl.vertices),
                        FeatureReviewStatus::Unreviewed,
                    )
                {
                    polylines.push(pl.clone());
                }
            }
            for pt in &ov.points {
                if !self.overlay_hidden_layers.contains(&pt.layer)
                    && keep_id(
                        &feature_id_for_point(&pt.layer, pt.pos),
                        FeatureReviewStatus::Unreviewed,
                    )
                {
                    points.push(pt.clone());
                }
            }
        }

        for pl in &self.drafted_polylines {
            if !self.overlay_hidden_layers.contains(&pl.layer)
                && keep_id(
                    &feature_id_for_polyline(&pl.layer, &pl.vertices),
                    FeatureReviewStatus::Verified,
                )
            {
                polylines.push(pl.clone());
            }
        }
        for pt in &self.added_points {
            if !self.overlay_hidden_layers.contains(&pt.layer)
                && keep_id(
                    &feature_id_for_point(&pt.layer, pt.pos),
                    FeatureReviewStatus::Verified,
                )
            {
                points.push(pt.clone());
            }
        }

        if let Ok(doc) = DxfDocument::from_cloud_and_qa(&self.cloud, &self.qa_queue) {
            for pl in doc.polylines {
                if !self.overlay_hidden_layers.contains(&pl.layer) {
                    polylines.push(pl);
                }
            }
            for pt in doc.points {
                if !self.overlay_hidden_layers.contains(&pt.layer) {
                    points.push(pt);
                }
            }
        }

        let o = self.cloud.origin_world;
        for flag in &self.qa_queue.flags {
            if !is_qa_flag_snappable(flag, &self.overlay_hidden_layers, show_rejected) {
                continue;
            }
            polylines.push(DxfPolyline3d {
                layer: flag.layer.clone(),
                vertices: flag
                    .polyline_local
                    .iter()
                    .map(|v| [o.x + v[0] as f64, o.y + v[1] as f64, o.z + v[2] as f64])
                    .collect(),
                closed: false,
            });
        }

        (polylines, points)
    }

    pub(crate) fn handle_rpc_measure(&mut self, id: Value, params: &Value) -> Option<Value> {
        let ok = |result: Value| {
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": result
            }))
        };
        let err = |code: i32, msg: &str| {
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": code, "message": msg }
            }))
        };
        let opt_bool = |key: &str| -> std::result::Result<Option<bool>, String> {
            match params.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::Bool(b)) => Ok(Some(*b)),
                Some(_) => Err(format!("Invalid params: '{}' must be a boolean", key)),
            }
        };
        let req_clear = match opt_bool("clear") {
            Ok(v) => v == Some(true),
            Err(m) => return err(-32602, &m),
        };
        let req_clear_profile = match opt_bool("clear_profile_measure") {
            Ok(v) => v == Some(true),
            Err(m) => return err(-32602, &m),
        };
        let req_profile_slice = match opt_bool("profile_slice") {
            Ok(v) => v == Some(true),
            Err(m) => return err(-32602, &m),
        };
        let req_measure_mode = match opt_bool("measure_mode") {
            Ok(v) => v,
            Err(m) => return err(-32602, &m),
        };
        let req_dxf_snap = match opt_bool("dxf_snap") {
            Ok(v) => v,
            Err(m) => return err(-32602, &m),
        };
        if req_clear_profile
            && (params.get("profile_p1").is_some() || params.get("profile_p2").is_some())
        {
            return err(
                -32602,
                "Invalid params: cannot combine 'clear_profile_measure' with profile_p1/profile_p2",
            );
        }
        if req_clear && req_clear_profile {
            self.measure_points.clear();
            self.profile_measure.points.clear();
            self.refresh_lines();
            return ok(json!({ "cleared": true, "profile_measure_points": [] }));
        }
        if req_clear_profile
            || req_profile_slice
            || params.get("profile_p1").is_some()
            || params.get("profile_p2").is_some()
        {
            return self.handle_rpc_profile_measure(id, params);
        }
        if let Some(m_mode) = req_measure_mode {
            self.measure_mode = m_mode;
            if m_mode {
                self.draft_mode = false;
                self.drop_point_mode = false;
                self.fence.active = false;
            }
        }
        if let Some(snap) = req_dxf_snap {
            self.measure_dxf_snap = snap;
        }
        if req_clear {
            self.measure_points.clear();
            self.refresh_lines();
            return ok(json!({ "cleared": true }));
        }
        if let Some(from_val) = params.get("nearest_dxf_from") {
            return self.handle_rpc_measure_nearest_dxf(id, params, from_val);
        }
        if let Some(ui_pts_val) = params.get("set_ui_points") {
            let Some(arr) = ui_pts_val.as_array() else {
                return err(
                    -32602,
                    "Invalid params: 'set_ui_points' must be an array of [x, y, z]",
                );
            };
            let o = self.cloud.origin_world;
            let mut next = Vec::with_capacity(arr.len());
            for item in arr {
                let Some(w) = parse_pt3_local(item) else {
                    return err(
                        -32602,
                        "Invalid params: every point in set_ui_points must be [x, y, z] finite numbers",
                    );
                };
                next.push(PointMeasurement {
                    world_xyz: w,
                    local_xyz: [
                        (w[0] - o.x) as f32,
                        (w[1] - o.y) as f32,
                        (w[2] - o.z) as f32,
                    ],
                    classification: 0,
                    intensity: 0.0,
                    snap_kind: Some("manual".to_string()),
                    snap_layer: None,
                });
            }
            self.measure_points = next;
            self.measure_mode = true;
            self.draft_mode = false;
            self.drop_point_mode = false;
            self.fence.active = false;
            self.refresh_lines();
            return ok(json!({
                "points": self.measure_points,
                "measure_mode": self.measure_mode,
                "dxf_snap": self.measure_dxf_snap,
            }));
        }
        if let (Some(v1), Some(v2)) = (params.get("p1"), params.get("p2")) {
            let (Some(p1), Some(p2)) = (parse_pt3_local(v1), parse_pt3_local(v2)) else {
                return err(
                    -32602,
                    "Invalid params: p1 and p2 must be [x, y, z] finite numbers",
                );
            };
            let d = measure_distance(p1, p2);
            return ok(serde_json::to_value(d).unwrap_or(Value::Null));
        }
        if let Some(pts_val) = params.get("points") {
            let Some(arr) = pts_val.as_array() else {
                return err(
                    -32602,
                    "Invalid params: 'points' must be an array of [x, y, z]",
                );
            };
            let mut pts = Vec::with_capacity(arr.len());
            for item in arr {
                let Some(p) = parse_pt3_local(item) else {
                    return err(
                        -32602,
                        "Invalid params: every point must be [x, y, z] finite numbers",
                    );
                };
                pts.push(p);
            }
            let mut total_slope = 0.0f64;
            let mut total_horiz = 0.0f64;
            for seg in pts.windows(2) {
                let d = measure_distance(seg[0], seg[1]);
                total_slope += d.slope_dist;
                total_horiz += d.horiz_dist;
            }
            let area_2d = polygon_area_2d(&pts);
            return ok(json!({
                "point_count": pts.len(),
                "total_slope_dist": total_slope,
                "total_horiz_dist": total_horiz,
                "polygon_area_2d": area_2d,
            }));
        }
        let world_pts: Vec<[f64; 3]> = self.measure_points.iter().map(|m| m.world_xyz).collect();
        let last_distance = if world_pts.len() >= 2 {
            let n = world_pts.len();
            Some(measure_distance(world_pts[n - 2], world_pts[n - 1]))
        } else {
            None
        };
        let area_2d = polygon_area_2d(&world_pts);
        ok(json!({
            "points": self.measure_points,
            "last_distance": last_distance,
            "polygon_area_2d": area_2d,
            "measure_mode": self.measure_mode,
            "dxf_snap": self.measure_dxf_snap,
        }))
    }

    pub(crate) fn handle_rpc_measure_nearest_dxf(
        &mut self,
        id: Value,
        params: &Value,
        from_val: &Value,
    ) -> Option<Value> {
        let ok = |result: Value| {
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": result
            }))
        };
        let err = |code: i32, msg: &str| {
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": code, "message": msg }
            }))
        };
        let Some(raw_from_world) = parse_pt3_local(from_val) else {
            return err(
                -32602,
                "Invalid params: nearest_dxf_from must be [x, y, z] finite numbers",
            );
        };
        let use_3d = match params.get("offset_mode").and_then(|v| v.as_str()) {
            None | Some("xy") => false,
            Some("3d") => true,
            Some(_) => {
                return err(
                    -32602,
                    "Invalid params: offset_mode must be 'xy' (default) or '3d'",
                );
            }
        };
        let layer_filter = params.get("layer").and_then(|v| v.as_str());
        let show_in_ui = params
            .get("show_in_ui")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let clear_first = params
            .get("clear_first")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let snap_from_cloud = params
            .get("snap_from_cloud")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let focus = params
            .get("focus")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let focus_dist = params
            .get("focus_distance")
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite())
            .map(|v| (v as f32).clamp(1.0, 100.0))
            .unwrap_or(5.0);

        let o = self.cloud.origin_world;
        let from_meas = if snap_from_cloud && !self.cloud.points.is_empty() {
            let q = glam::Vec3::new(
                (raw_from_world[0] - o.x) as f32,
                (raw_from_world[1] - o.y) as f32,
                (raw_from_world[2] - o.z) as f32,
            );
            let slice_bounds = self
                .slice
                .enabled
                .then_some((self.slice.min, self.slice.max));
            let mut best: Option<(f32, pcc_core::CloudPointGpu)> = None;
            for &pt in self.cloud.points.iter() {
                let cls_bit = 1u32 << (pt.classification().min(31));
                if (self.class_mask & cls_bit) == 0 {
                    continue;
                }
                if self.practitioner_fx.hide_sor_outliers && pt.is_sor_outlier() {
                    continue;
                }
                if let Some((mn, mx)) = slice_bounds {
                    if pt.pos[0] < mn[0]
                        || pt.pos[0] > mx[0]
                        || pt.pos[1] < mn[1]
                        || pt.pos[1] > mx[1]
                        || pt.pos[2] < mn[2]
                        || pt.pos[2] > mx[2]
                    {
                        continue;
                    }
                }
                let d2 = (glam::Vec3::from_array(pt.pos) - q).length_squared();
                if best.is_none_or(|(bd2, _)| d2 < bd2) {
                    best = Some((d2, pt));
                }
            }
            match best {
                Some((_, pt)) => PointMeasurement::from_gpu_point(pt, o),
                None => PointMeasurement {
                    world_xyz: raw_from_world,
                    local_xyz: [q.x, q.y, q.z],
                    classification: 0,
                    intensity: 0.0,
                    snap_kind: Some("manual".to_string()),
                    snap_layer: None,
                },
            }
        } else {
            PointMeasurement {
                world_xyz: raw_from_world,
                local_xyz: [
                    (raw_from_world[0] - o.x) as f32,
                    (raw_from_world[1] - o.y) as f32,
                    (raw_from_world[2] - o.z) as f32,
                ],
                classification: 0,
                intensity: 0.0,
                snap_kind: Some("manual".to_string()),
                snap_layer: None,
            }
        };
        let from_world = from_meas.world_xyz;
        let (polylines, points) = self.visible_dxf_geometry();
        let Some((dxf_meas, dist)) = nearest_dxf_point_to_world_with_mode(
            from_world,
            &polylines,
            &points,
            self.cloud.origin_world,
            layer_filter,
            use_3d,
        ) else {
            return err(
                -32000,
                "No visible DXF geometry matched for nearest_dxf_from",
            );
        };
        if show_in_ui {
            if clear_first {
                self.measure_points.clear();
            }
            self.measure_points.push(from_meas.clone());
            self.measure_points.push(dxf_meas.clone());
            self.measure_mode = true;
            self.draft_mode = false;
            self.drop_point_mode = false;
            self.fence.active = false;
            self.refresh_lines();
        }
        if focus {
            let mid = [
                0.5 * (from_meas.local_xyz[0] + dxf_meas.local_xyz[0]),
                0.5 * (from_meas.local_xyz[1] + dxf_meas.local_xyz[1]),
                0.5 * (from_meas.local_xyz[2] + dxf_meas.local_xyz[2]),
            ];
            self.camera.focus_on(mid, focus_dist);
            self.profile_center_x = mid[0];
            self.sync_slice_to_profile();
        }
        ok(json!({
            "from": from_meas,
            "to": dxf_meas,
            "distance": dist,
            "offset_mode": if use_3d { "3d" } else { "xy" },
            "layer": dxf_meas.snap_layer,
            "snap_kind": dxf_meas.snap_kind,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;

    #[test]
    fn has_visible_dxf_geometry_matches_visible_dxf_geometry_filters() {
        let mut app = test_app(false);
        app.qa_queue.flags.clear();
        app.drafted_polylines.clear();
        app.added_points.clear();
        app.overlay_dxf = None;

        // Add one accepted SUGGEST_ flag, one rejected flag, and verify parity across filters.
        app.qa_queue.flags.push(QaFlag {
            id: "QA-ACC".to_string(),
            layer: "SUGGEST_CURB".to_string(),
            reason: "Missing curb".to_string(),
            confidence: 0.9,
            pos_local: [0.0, 0.0, 0.0],
            polyline_local: vec![[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
            status: QaStatus::Accepted,
        });
        app.qa_queue.flags.push(QaFlag {
            id: "QA-REJ".to_string(),
            layer: "NOISE".to_string(),
            reason: "Noise".to_string(),
            confidence: 0.3,
            pos_local: [5.0, 0.0, 0.0],
            polyline_local: vec![[5.0, 0.0, 0.0], [8.0, 0.0, 0.0]],
            status: QaStatus::Rejected,
        });

        // Hide CURB (stripped target of SUGGEST_CURB) and verify rejected NOISE is hidden in All.
        app.overlay_hidden_layers.insert("CURB".to_string());
        app.qa_status_filter = QaStatusFilter::All;
        let (p1, pts1) = app.visible_dxf_geometry();
        let non_empty1 = !p1.is_empty() || !pts1.is_empty();
        assert_eq!(app.has_visible_dxf_geometry(), non_empty1);
        assert!(!p1.iter().any(|pl| pl.layer == "NOISE"));

        // Under Rejected filter, NOISE becomes snappable.
        app.qa_status_filter = QaStatusFilter::Rejected;
        let (p2, pts2) = app.visible_dxf_geometry();
        let non_empty2 = !p2.is_empty() || !pts2.is_empty();
        assert_eq!(app.has_visible_dxf_geometry(), non_empty2);
        assert!(p2.iter().any(|pl| pl.layer == "NOISE"));

        // Rejecting an overlay polyline hides it under All and keeps parity.
        let o = app.cloud.origin_world;
        let verts = vec![[o.x, o.y, o.z], [o.x + 2.0, o.y, o.z]];
        let id = feature_id_for_polyline("TEST_L", &verts);
        let mut doc = DxfDocument::default();
        doc.add_polyline("TEST_L", verts, false).unwrap();
        app.overlay_dxf = Some(doc);
        app.feature_reviews
            .insert(id, FeatureReviewStatus::Rejected);
        app.qa_status_filter = QaStatusFilter::All;
        let (p3, pts3) = app.visible_dxf_geometry();
        assert_eq!(
            app.has_visible_dxf_geometry(),
            !p3.is_empty() || !pts3.is_empty()
        );
        assert!(!p3.iter().any(|pl| pl.layer == "TEST_L"));
    }
}
