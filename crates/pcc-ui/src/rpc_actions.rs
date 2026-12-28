use crate::workspace::{QaStatusFilter, ReviewTab};
use crate::PccApp;
use pcc_core::{
    feature_id_for_point, measure_distance, polygon_area_2d, CameraViewArg, DxfDocument,
    DxfPoint3d, FeatureReviewStatus, PointMeasurement, QaStatus,
};
use pcc_render::ColorMode;
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::time::Instant;

impl PccApp {
    pub(crate) fn handle_rpc_view(&mut self, id: Value, params: &Value) -> Option<Value> {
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
        // Phase 1: Parse and validate ALL parameters before mutating any state (atomic).
        let parsed_lens = match params.get("lens") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => match s.to_ascii_lowercase().as_str() {
                "rgb" => {
                    if !self.cloud.has_rgb {
                        return err(
                            -32602,
                            "Lens 'rgb' is unavailable: scan has no RGB channels",
                        );
                    }
                    Some(ColorMode::Rgb)
                }
                "intensity" => Some(ColorMode::Intensity),
                "elevation" => Some(ColorMode::Elevation),
                "asprs" => {
                    if !self.cloud.has_classifications {
                        return err(
                            -32602,
                            "Lens 'asprs' is unavailable: scan has no ASPRS classifications",
                        );
                    }
                    Some(ColorMode::AsprsClass)
                }
                _ => {
                    return err(
                        -32602,
                        "Invalid lens (expected rgb|intensity|elevation|asprs)",
                    );
                }
            },
            Some(_) => return err(-32602, "Invalid lens: expected string"),
        };
        let parsed_highlight: Option<Option<u8>> = match params.get("highlight_class") {
            None => None,
            Some(Value::Null) => Some(None),
            Some(Value::Number(n)) => match n.as_u64() {
                Some(v) if v <= 255 => Some(Some(v as u8)),
                _ => {
                    return err(
                        -32602,
                        "Invalid highlight_class: expected integer 0..=255, class name, or null",
                    );
                }
            },
            Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                "none" | "off" | "clear" | "" => Some(None),
                "ground" => Some(Some(2)),
                "low_veg" | "low-veg" => Some(Some(3)),
                "med_veg" | "med-veg" => Some(Some(4)),
                "veg" | "vegetation" | "high_veg" | "high-veg" | "trees" => Some(Some(5)),
                "building" | "buildings" => Some(Some(6)),
                "water" => Some(Some(9)),
                "road" | "roads" | "pavement" => Some(Some(11)),
                "wire" | "wires" | "conductor" => Some(Some(14)),
                "pole" | "poles" | "tower" | "towers" => Some(Some(15)),
                other => match other.parse::<u8>() {
                    Ok(v) => Some(Some(v)),
                    Err(_) => {
                        return err(
                            -32602,
                            "Invalid highlight_class (expected 0..=255, poles|ground|road|veg|building|water|wire|clear, or null)",
                        );
                    }
                },
            },
            Some(_) => {
                return err(
                    -32602,
                    "Invalid highlight_class: expected integer 0..=255, string, or null",
                );
            }
        };
        let parsed_cam = match params.get("camera") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => match s.to_ascii_lowercase().as_str() {
                "top" => Some(CameraViewArg::Top),
                "iso" => Some(CameraViewArg::Iso),
                "front" => Some(CameraViewArg::Front),
                "fit" => Some(CameraViewArg::Fit),
                _ => return err(-32602, "Invalid camera (expected top|iso|front|fit)"),
            },
            Some(_) => return err(-32602, "Invalid camera: expected string"),
        };
        let parsed_qa_idx = match params.get("focus_qa") {
            None | Some(Value::Null) => None,
            Some(Value::String(flag_id)) => {
                match self
                    .qa_queue
                    .flags
                    .iter()
                    .position(|f| f.id.eq_ignore_ascii_case(flag_id))
                {
                    Some(idx) => Some(idx),
                    None => return err(-32602, "QA flag id not found"),
                }
            }
            Some(_) => return err(-32602, "Invalid focus_qa: expected string"),
        };
        let parsed_sync = match params.get("sync_3d") {
            None | Some(Value::Null) => None,
            Some(Value::Bool(b)) => Some(*b),
            Some(_) => return err(-32602, "Invalid sync_3d: expected boolean"),
        };
        let parsed_step = match params.get("step_profile") {
            None | Some(Value::Null) => None,
            Some(v) => match v.as_f64() {
                Some(d) if d.is_finite() => Some(d as f32),
                _ => return err(-32602, "Invalid step_profile: expected finite number"),
            },
        };
        let parsed_class_mask: Option<u32> = match params.get("hidden_classes") {
            None => None,
            Some(Value::Null) => Some(u32::MAX),
            Some(Value::Array(arr)) => {
                let mut mask = u32::MAX;
                for item in arr {
                    match item.as_u64() {
                        Some(c) if c <= 31 => {
                            mask &= !(1u32 << (c as u32));
                        }
                        _ => {
                            return err(
                                -32602,
                                "Invalid hidden_classes: expected array of integers 0..=31",
                            );
                        }
                    }
                }
                Some(mask)
            }
            Some(_) => {
                return err(
                    -32602,
                    "Invalid hidden_classes: expected array of integers 0..=31 or null",
                );
            }
        };
        let parsed_show_grid = match params.get("show_grid") {
            None | Some(Value::Null) => None,
            Some(Value::Bool(b)) => Some(*b),
            Some(_) => return err(-32602, "Invalid show_grid: expected boolean"),
        };
        let parsed_hidden_overlay: Option<BTreeSet<String>> =
            match params.get("hidden_overlay_layers") {
                None => None,
                Some(Value::Null) => Some(BTreeSet::new()),
                Some(Value::Array(arr)) => {
                    let mut set = BTreeSet::new();
                    for item in arr {
                        match item.as_str() {
                            Some(s) => {
                                set.insert(s.to_string());
                            }
                            None => {
                                return err(
                                    -32602,
                                    "Invalid hidden_overlay_layers: expected array of strings",
                                );
                            }
                        }
                    }
                    Some(set)
                }
                Some(_) => {
                    return err(
                        -32602,
                        "Invalid hidden_overlay_layers: expected array of strings or null",
                    );
                }
            };
        let parsed_qa_filter = match params.get("qa_status_filter") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                "all" => Some(QaStatusFilter::All),
                "pending" => Some(QaStatusFilter::Pending),
                "accepted" => Some(QaStatusFilter::Accepted),
                "rejected" => Some(QaStatusFilter::Rejected),
                _ => {
                    return err(
                        -32602,
                        "Invalid qa_status_filter (expected all|pending|accepted|rejected)",
                    );
                }
            },
            Some(_) => return err(-32602, "Invalid qa_status_filter: expected string"),
        };
        let parsed_intensity_range: Option<[f32; 2]> = match params.get("intensity_range") {
            None | Some(Value::Null) => None,
            Some(Value::Array(arr)) if arr.len() == 2 => {
                let (Some(lo_f64), Some(hi_f64)) = (arr[0].as_f64(), arr[1].as_f64()) else {
                    return err(
                        -32602,
                        "Invalid intensity_range: expected [min, max] numbers",
                    );
                };
                let lo = lo_f64 as f32;
                let hi = hi_f64 as f32;
                if !lo.is_finite()
                    || !hi.is_finite()
                    || lo < 0.0
                    || hi > 1.0
                    || (hi - lo) < 0.02 - 1e-6
                {
                    return err(
                        -32602,
                        "Invalid intensity_range: require 0.0 <= min <= max - 0.02 and max <= 1.0",
                    );
                }
                Some([lo, hi])
            }
            Some(_) => {
                return err(-32602, "Invalid intensity_range: expected [min, max] array");
            }
        };
        let parsed_edl = match params.get("edl") {
            None | Some(Value::Null) => None,
            Some(Value::Bool(b)) => Some(*b),
            Some(_) => return err(-32602, "Invalid edl: expected boolean"),
        };
        let parsed_point_size = match params.get("point_size") {
            None | Some(Value::Null) => None,
            Some(v) => match v.as_f64() {
                Some(px) if px.is_finite() && (1.0..=8.0).contains(&px) => Some(px as f32),
                _ => {
                    return err(
                        -32602,
                        "Invalid point_size: expected finite number in 1.0..=8.0",
                    );
                }
            },
        };
        let parsed_auto_pt = match params.get("auto_point_size") {
            None | Some(Value::Null) => None,
            Some(Value::Bool(b)) => Some(*b),
            Some(_) => return err(-32602, "Invalid auto_point_size: expected boolean"),
        };
        let parsed_slice_enabled = match params.get("slice_enabled") {
            None | Some(Value::Null) => None,
            Some(Value::Bool(b)) => Some(*b),
            Some(_) => return err(-32602, "Invalid slice_enabled: expected boolean"),
        };
        let parsed_slice_z: Option<[f32; 2]> = match params.get("slice_z") {
            None | Some(Value::Null) => None,
            Some(Value::Array(arr)) if arr.len() == 2 => {
                let (Some(zmin), Some(zmax)) = (arr[0].as_f64(), arr[1].as_f64()) else {
                    return err(-32602, "Invalid slice_z: expected [z_min, z_max] numbers");
                };
                if !zmin.is_finite() || !zmax.is_finite() || zmin >= zmax {
                    return err(-32602, "Invalid slice_z: require finite z_min < z_max");
                }
                Some([zmin as f32, zmax as f32])
            }
            Some(_) => return err(-32602, "Invalid slice_z: expected [z_min, z_max] array"),
        };
        let parsed_road_z_slab = match params.get("road_z_slab") {
            None | Some(Value::Null) => None,
            Some(Value::Bool(b)) => Some(*b),
            Some(_) => return err(-32602, "Invalid road_z_slab: expected boolean"),
        };
        if parsed_sync.is_some()
            && (parsed_slice_enabled.is_some()
                || parsed_slice_z.is_some()
                || parsed_road_z_slab.is_some())
        {
            return err(
                -32602,
                "Conflicting params: 'sync_3d' cannot be combined with 'slice_enabled', 'slice_z', or 'road_z_slab'",
            );
        }
        if parsed_slice_enabled == Some(false)
            && (parsed_slice_z.is_some() || parsed_road_z_slab == Some(true))
        {
            return err(
                -32602,
                "Conflicting params: 'slice_enabled: false' cannot be combined with 'slice_z' or 'road_z_slab: true'",
            );
        }
        if parsed_slice_z.is_some() && parsed_road_z_slab.is_some() {
            return err(
                -32602,
                "Conflicting params: 'slice_z' and 'road_z_slab' are mutually exclusive",
            );
        }
        let clamped_slice_z = if let Some([zmin, zmax]) = parsed_slice_z {
            let bmin = self.cloud.bounds.min_local[2];
            let bmax = self.cloud.bounds.max_local[2];
            let cz0 = zmin.clamp(bmin, bmax);
            let cz1 = zmax.clamp(bmin, bmax);
            if cz0 >= cz1 {
                return err(
                    -32602,
                    "Invalid slice_z: range does not overlap cloud Z bounds",
                );
            }
            Some([cz0, cz1])
        } else {
            None
        };

        // Phase 2: Apply all validated changes atomically.
        let mut lines_dirty = false;
        if let Some(lens) = parsed_lens {
            self.color_mode = lens;
        }
        if let Some(range) = parsed_intensity_range {
            self.intensity_range = range;
        }
        if let Some(edl) = parsed_edl {
            self.edl_enabled = edl;
        }
        if let Some(px) = parsed_point_size {
            self.point_size = px;
        }
        if let Some(auto) = parsed_auto_pt {
            self.auto_point_size = auto;
        }
        if let Some(en) = parsed_slice_enabled {
            self.slice.enabled = en;
            lines_dirty = true;
        }
        if let Some([zmin, zmax]) = clamped_slice_z {
            let min_b = self.cloud.bounds.min_local;
            let max_b = self.cloud.bounds.max_local;
            self.slice.min = [min_b[0], min_b[1], zmin];
            self.slice.max = [max_b[0], max_b[1], zmax];
            self.slice.enabled = true;
            self.profile_sync_3d = false;
            lines_dirty = true;
        }
        if let Some(enable_slab) = parsed_road_z_slab {
            if enable_slab {
                self.apply_road_z_slab();
            } else {
                self.slice.enabled = false;
                self.profile_sync_3d = false;
            }
            lines_dirty = true;
        }
        if let Some(hc) = parsed_highlight {
            self.highlight_class = hc;
        }
        if let Some(mask) = parsed_class_mask {
            self.class_mask = mask;
        }
        if let Some(grid) = parsed_show_grid {
            self.show_grid = grid;
            lines_dirty = true;
        }
        if let Some(hidden_ov) = parsed_hidden_overlay {
            self.overlay_hidden_layers = hidden_ov;
            lines_dirty = true;
        }
        if let Some(qf) = parsed_qa_filter {
            self.qa_status_filter = qf;
            lines_dirty = true;
        }
        if let Some(cam) = parsed_cam {
            match cam {
                CameraViewArg::Top => self.camera.set_top_view(),
                CameraViewArg::Iso => self.camera.set_iso_view(),
                CameraViewArg::Front => self.camera.set_front_view(),
                CameraViewArg::Fit => self
                    .camera
                    .fit_bounds(self.cloud.bounds.min_local, self.cloud.bounds.max_local),
            }
        }
        if let Some(idx) = parsed_qa_idx {
            self.show_qa = true;
            self.qa_queue.active_index = idx;
            self.focus_active_qa();
        }
        if let Some(sync) = parsed_sync {
            self.profile_sync_3d = sync;
            if sync {
                self.show_profile = true;
                self.sync_slice_to_profile();
            } else {
                self.slice.enabled = self.show_slicer;
            }
            lines_dirty = true;
        }
        if let Some(delta) = parsed_step {
            self.step_profile(delta);
        }
        if lines_dirty {
            self.refresh_lines();
        }
        self.agent_toast = Some(("Updated viewport".into(), Instant::now()));
        ok(json!({ "updated": true }))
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
        let parse_pt3 = |v: &Value| -> Option<[f64; 3]> {
            let arr = v.as_array()?;
            if arr.len() != 3 {
                return None;
            }
            let x = arr[0].as_f64()?;
            let y = arr[1].as_f64()?;
            let z = arr[2].as_f64()?;
            if x.is_finite() && y.is_finite() && z.is_finite() {
                Some([x, y, z])
            } else {
                None
            }
        };
        if let Some(m_mode) = params.get("measure_mode").and_then(|v| v.as_bool()) {
            self.measure_mode = m_mode;
            if m_mode {
                self.draft_mode = false;
                self.drop_point_mode = false;
            }
        }
        if let Some(snap) = params.get("dxf_snap").and_then(|v| v.as_bool()) {
            self.measure_dxf_snap = snap;
        }
        if params.get("clear").and_then(|v| v.as_bool()) == Some(true) {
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
                let Some(w) = parse_pt3(item) else {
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
            self.refresh_lines();
            return ok(json!({
                "points": self.measure_points,
                "measure_mode": self.measure_mode,
                "dxf_snap": self.measure_dxf_snap,
            }));
        }
        if let (Some(v1), Some(v2)) = (params.get("p1"), params.get("p2")) {
            let (Some(p1), Some(p2)) = (parse_pt3(v1), parse_pt3(v2)) else {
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
                let Some(p) = parse_pt3(item) else {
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

    pub(crate) fn handle_rpc_draft(&mut self, id: Value, params: &Value) -> Option<Value> {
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
        if params.get("undo").and_then(|v| v.as_bool()) == Some(true) {
            let undone = self.undo();
            return ok(json!({ "undone": undone, "drafted_count": self.drafted_polylines.len() }));
        }
        if params.get("redo").and_then(|v| v.as_bool()) == Some(true) {
            let redone = self.redo();
            return ok(json!({ "redone": redone, "drafted_count": self.drafted_polylines.len() }));
        }
        if params.get("clear").and_then(|v| v.as_bool()) == Some(true) {
            self.push_undo_snapshot();
            self.drafted_polylines.clear();
            self.draft_active.clear();
            self.refresh_lines();
            return ok(json!({ "cleared": true, "drafted_count": 0 }));
        }
        let Some(layer) = params.get("layer").and_then(|v| v.as_str()) else {
            return err(
                -32602,
                "Invalid params: expected string 'layer' or undo/redo/clear",
            );
        };
        let Some(verts_arr) = params.get("vertices").and_then(|v| v.as_array()) else {
            return err(
                -32602,
                "Invalid params: expected array 'vertices' of [x, y, z]",
            );
        };
        if verts_arr.len() < 2 {
            return err(
                -32602,
                "Invalid params: polyline requires at least 2 vertices",
            );
        }
        let mut vertices = Vec::with_capacity(verts_arr.len());
        for v in verts_arr {
            let Some(a) = v.as_array() else {
                return err(-32602, "Invalid vertex: expected [x, y, z]");
            };
            if a.len() != 3 {
                return err(-32602, "Invalid vertex: expected 3 coordinates [x, y, z]");
            }
            let (Some(x), Some(y), Some(z)) = (a[0].as_f64(), a[1].as_f64(), a[2].as_f64()) else {
                return err(-32602, "Invalid vertex: coordinates must be numbers");
            };
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return err(-32602, "Invalid vertex: coordinates must be finite");
            }
            vertices.push([x, y, z]);
        }
        let closed = params
            .get("closed")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let mut check = DxfDocument::default();
        if let Err(e) = check.add_polyline(layer, vertices, closed) {
            return err(-32602, &e.to_string());
        }
        self.push_undo_snapshot();
        let vcount = check.polylines[0].vertices.len();
        self.drafted_polylines.extend(check.polylines);
        self.refresh_lines();
        self.agent_toast = Some((
            format!("Drafted {} ({} pts)", layer, vcount),
            Instant::now(),
        ));
        ok(json!({
            "added": true,
            "layer": layer,
            "vertex_count": vcount,
            "drafted_count": self.drafted_polylines.len(),
        }))
    }

    pub(crate) fn handle_rpc_review(&mut self, id: Value, params: &Value) -> Option<Value> {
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
        // Phase 1: Validate all parameters before mutating state.
        let parsed_tab = match params.get("tab") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                "qa" | "qa_flags" => Some(ReviewTab::QaFlags),
                "features" | "all_features" | "all" => Some(ReviewTab::AllFeatures),
                _ => return err(-32602, "Invalid tab (expected 'qa' or 'features')"),
            },
            Some(_) => return err(-32602, "Invalid tab: expected string"),
        };
        let parsed_action = match params.get("action") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                "accept" | "verify" => Some("accept"),
                "reject" => Some("reject"),
                "next" | "skip" => Some("next"),
                "prev" | "back" => Some("prev"),
                _ => {
                    return err(-32602, "Invalid action (expected accept|reject|next|prev)");
                }
            },
            Some(_) => return err(-32602, "Invalid action: expected string"),
        };
        let parsed_add_point = match params.get("add_point") {
            None | Some(Value::Null) => None,
            Some(obj) => {
                let Some(layer) = obj.get("layer").and_then(|v| v.as_str()) else {
                    return err(-32602, "Invalid add_point: expected string 'layer'");
                };
                let Some(arr) = obj.get("pos").and_then(|v| v.as_array()) else {
                    return err(-32602, "Invalid add_point: expected [x, y, z] 'pos'");
                };
                if arr.len() != 3 {
                    return err(-32602, "Invalid add_point: 'pos' must have 3 elements");
                }
                let (Some(x), Some(y), Some(z)) =
                    (arr[0].as_f64(), arr[1].as_f64(), arr[2].as_f64())
                else {
                    return err(-32602, "Invalid add_point: coordinates must be numbers");
                };
                let mut check = DxfDocument::default();
                if let Err(e) = check.add_point(layer, [x, y, z]) {
                    return err(-32602, &e.to_string());
                }
                Some(DxfPoint3d {
                    layer: layer.to_string(),
                    pos: [x, y, z],
                })
            }
        };

        let parsed_focus_id = match params.get("focus_id") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => {
                let found = self
                    .all_review_features()
                    .into_iter()
                    .find(|it| it.id == *s);
                match found {
                    Some(item) => Some(item),
                    None => return err(-32602, "focus_id not found in review features"),
                }
            }
            Some(_) => return err(-32602, "Invalid focus_id: expected string"),
        };
        let want_list = params
            .get("list")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        // Phase 2: Apply validated changes.
        if let Some(tab) = parsed_tab {
            self.review_tab = tab;
            self.show_qa = true;
        }
        if let Some(item) = parsed_focus_id {
            self.review_tab = ReviewTab::AllFeatures;
            self.show_qa = true;
            self.focus_review_feature(&item);
        }
        if let Some(pt) = parsed_add_point {
            let id = feature_id_for_point(&pt.layer, pt.pos);
            self.push_undo_snapshot();
            self.added_points.push(pt);
            self.feature_reviews
                .insert(id.clone(), FeatureReviewStatus::Verified);
            self.active_feature_id = Some(id);
            self.refresh_lines();
        }
        if let Some(act) = parsed_action {
            match act {
                "accept" => match self.review_tab {
                    ReviewTab::AllFeatures => {
                        self.punch_active_feature(FeatureReviewStatus::Verified);
                    }
                    ReviewTab::QaFlags => {
                        if self.set_active_qa_status_with_undo(QaStatus::Accepted) {
                            self.refresh_lines();
                            self.focus_active_qa();
                        }
                    }
                },
                "reject" => match self.review_tab {
                    ReviewTab::AllFeatures => {
                        self.punch_active_feature(FeatureReviewStatus::Rejected);
                    }
                    ReviewTab::QaFlags => {
                        if self.set_active_qa_status_with_undo(QaStatus::Rejected) {
                            self.refresh_lines();
                            self.focus_active_qa();
                        }
                    }
                },
                "next" => {
                    self.step_visible_review(1);
                }
                "prev" => {
                    self.step_visible_review(-1);
                }
                _ => {}
            }
        }
        let tab_str = match self.review_tab {
            ReviewTab::QaFlags => "qa",
            ReviewTab::AllFeatures => "features",
        };
        let mut res = json!({
            "tab": tab_str,
            "active_feature_id": self.active_feature_id,
            "layers": self.layer_punchcard_summary(),
        });
        if want_list {
            let vis: Vec<Value> = self
                .visible_review_features()
                .into_iter()
                .take(200)
                .map(|it| {
                    json!({
                        "id": it.id,
                        "layer": it.layer,
                        "label": it.label,
                        "origin": it.origin,
                        "status": it.status,
                    })
                })
                .collect();
            res["features"] = Value::Array(vis);
        }
        ok(res)
    }
}
