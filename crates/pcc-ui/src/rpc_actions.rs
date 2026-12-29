use crate::workspace::{QaStatusFilter, ReviewTab};
use crate::PccApp;
use pcc_core::{
    feature_id_for_point, CameraViewArg, DxfDocument, DxfPoint3d, FeatureReviewStatus, QaStatus,
};
use pcc_render::{ColorMode, IntensityColormap};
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
            Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                "top" => Some(CameraViewArg::Top),
                "top_ortho" | "top-ortho" | "ortho" => Some(CameraViewArg::Top),
                "iso" => Some(CameraViewArg::Iso),
                "front" => Some(CameraViewArg::Front),
                "fit" => Some(CameraViewArg::Fit),
                _ => {
                    return err(
                        -32602,
                        "Invalid camera (expected top|top_ortho|iso|front|fit)",
                    );
                }
            },
            Some(_) => return err(-32602, "Invalid camera: expected string"),
        };
        let parsed_top_ortho = params
            .get("camera")
            .and_then(|v| v.as_str())
            .is_some_and(|s| {
                matches!(
                    s.trim().to_ascii_lowercase().as_str(),
                    "top_ortho" | "top-ortho" | "ortho"
                )
            });
        let parsed_orthographic = match params.get("orthographic") {
            None | Some(Value::Null) => None,
            Some(Value::Bool(b)) => Some(*b),
            Some(_) => return err(-32602, "Invalid orthographic: expected boolean"),
        };
        let parsed_colormap = match params.get("intensity_colormap") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => match IntensityColormap::from_str_loose(s) {
                Some(c) => Some(c),
                None => {
                    return err(
                        -32602,
                        "Invalid intensity_colormap (expected grayscale|paint|ironbow)",
                    );
                }
            },
            Some(_) => return err(-32602, "Invalid intensity_colormap: expected string"),
        };
        let parsed_ground_road = match params.get("ground_road_preset") {
            None | Some(Value::Null) => None,
            Some(Value::Bool(b)) => Some(*b),
            Some(_) => return err(-32602, "Invalid ground_road_preset: expected boolean"),
        };
        let parsed_hide_noise = match params.get("hide_noise") {
            None | Some(Value::Null) => None,
            Some(Value::Bool(b)) => Some(*b),
            Some(_) => return err(-32602, "Invalid hide_noise: expected boolean"),
        };
        let parsed_sor_filter = match params.get("sor_filter") {
            None | Some(Value::Null) => None,
            Some(Value::Bool(b)) => Some(*b),
            Some(_) => return err(-32602, "Invalid sor_filter: expected boolean"),
        };
        if parsed_top_ortho && parsed_orthographic == Some(false) {
            return err(
                -32602,
                "Conflicting params: camera 'top_ortho' cannot be combined with orthographic:false",
            );
        }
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
        if parsed_ground_road.is_some() && parsed_class_mask.is_some() {
            return err(
                -32602,
                "Conflicting params: 'ground_road_preset' and 'hidden_classes' are mutually exclusive",
            );
        }
        if parsed_hide_noise.is_some() && parsed_class_mask.is_some() {
            return err(
                -32602,
                "Conflicting params: 'hide_noise' and 'hidden_classes' are mutually exclusive",
            );
        }
        if parsed_sor_filter == Some(true)
            && (self.loading.is_some() || self.cloud.points.is_empty())
        {
            return err(
                -32000,
                "Cannot enable SOR filter while point cloud is loading or empty",
            );
        }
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
        if let Some(cmap) = parsed_colormap {
            self.practitioner_fx.intensity_colormap = cmap;
            if cmap == IntensityColormap::Paint {
                if parsed_intensity_range.is_none() {
                    self.intensity_range = [0.20, 0.72];
                }
                if parsed_edl.is_none() {
                    self.edl_enabled = false;
                }
            }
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
        if let Some(gr) = parsed_ground_road {
            self.class_mask = if gr {
                crate::panels::quick_controls::GROUND_ROAD_MASK
            } else {
                u32::MAX
            };
        }
        if let Some(hide_noise) = parsed_hide_noise {
            self.class_mask = crate::panels::quick_controls::set_noise_classes_hidden(
                self.class_mask,
                hide_noise,
            );
        }
        if let Some(sor) = parsed_sor_filter {
            if let Err(msg) = self.set_sor_filter(sor) {
                return err(-32000, msg);
            }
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
                CameraViewArg::Top if parsed_top_ortho => self.camera.set_top_ortho_view(),
                CameraViewArg::Top => self.camera.set_top_view(),
                CameraViewArg::Iso => self.camera.set_iso_view(),
                CameraViewArg::Front => self.camera.set_front_view(),
                CameraViewArg::Fit => self
                    .camera
                    .fit_bounds(self.cloud.bounds.min_local, self.cloud.bounds.max_local),
            }
        }
        if let Some(ortho) = parsed_orthographic {
            self.camera.orthographic = ortho;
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
        let (layer, poly, area_2d) =
            match crate::panels::draft_controls::parse_draft_polyline_rpc(params) {
                Ok(parsed) => parsed,
                Err(msg) => return err(-32602, &msg),
            };
        let closed = poly.closed;
        let vcount = poly.vertices.len();
        self.push_undo_snapshot();
        self.drafted_polylines.push(poly);
        self.refresh_lines();
        let label = if closed { "closed" } else { "open" };
        self.agent_toast = Some((
            format!("Drafted {} ({}, {} pts)", layer, label, vcount),
            Instant::now(),
        ));
        let mut result = json!({
            "added": true,
            "layer": layer,
            "closed": closed,
            "vertex_count": vcount,
            "drafted_count": self.drafted_polylines.len(),
        });
        if let Some(area) = area_2d {
            result["area_2d"] = json!(area);
        }
        ok(result)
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

    pub(crate) fn handle_rpc_save_workspace(&mut self, id: Value, params: &Value) -> Option<Value> {
        let Some(path_str) = params.get("path").and_then(|v| v.as_str()) else {
            return Some(json!({
                "jsonrpc": "2.0", "id": id,
                "error": { "code": -32602, "message": "Invalid params: expected string 'path'" }
            }));
        };
        if path_str.trim().is_empty() {
            return Some(json!({
                "jsonrpc": "2.0", "id": id,
                "error": { "code": -32602, "message": "Invalid params: 'path' cannot be empty" }
            }));
        }
        match self.save_workspace_to_path(std::path::Path::new(path_str)) {
            Ok(()) => {
                self.status_msg = format!("Saved workspace to {}", path_str);
                self.agent_toast = Some(("Saved workspace".into(), Instant::now()));
                Some(json!({
                    "jsonrpc": "2.0", "id": id,
                    "result": { "saved": true, "path": path_str }
                }))
            }
            Err(e) => Some(json!({
                "jsonrpc": "2.0", "id": id,
                "error": { "code": -32000, "message": e }
            })),
        }
    }

    pub(crate) fn handle_rpc_load_workspace(&mut self, id: Value, params: &Value) -> Option<Value> {
        let Some(path_str) = params.get("path").and_then(|v| v.as_str()) else {
            return Some(json!({
                "jsonrpc": "2.0", "id": id,
                "error": { "code": -32602, "message": "Invalid params: expected string 'path'" }
            }));
        };
        if path_str.trim().is_empty() {
            return Some(json!({
                "jsonrpc": "2.0", "id": id,
                "error": { "code": -32602, "message": "Invalid params: 'path' cannot be empty" }
            }));
        }
        match self.load_workspace_from_path(std::path::Path::new(path_str)) {
            Ok(ws) => {
                self.status_msg = format!("Loaded workspace from {}", path_str);
                self.agent_toast = Some(("Loaded workspace".into(), Instant::now()));
                Some(json!({
                    "jsonrpc": "2.0", "id": id,
                    "result": {
                        "loaded": true,
                        "path": path_str,
                        "drafted_polylines": ws.drafted_polylines.len(),
                        "qa_flags": ws.qa_queue.flags.len(),
                    }
                }))
            }
            Err(e) => Some(json!({
                "jsonrpc": "2.0", "id": id,
                "error": { "code": -32000, "message": e }
            })),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::test_app;
    use serde_json::json;

    #[test]
    fn handle_rpc_draft_rejects_short_closed_polygon_and_accepts_valid_polygon() {
        let mut app = test_app(false);
        let o = app.cloud.origin_world;

        // < 3 vertices with closed=true must be rejected by real RPC handler without mutating state.
        let short = app
            .handle_rpc_draft(
                json!(1),
                &json!({
                    "layer": "BUILDING_PAD",
                    "vertices": [[o.x, o.y, o.z], [o.x + 10.0, o.y, o.z]],
                    "closed": true
                }),
            )
            .unwrap();
        assert_eq!(short["error"]["code"], -32602);
        assert!(short["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("3 vertices"));
        assert!(app.drafted_polylines.is_empty());

        // Non-boolean closed flag must be rejected.
        let bad_bool = app
            .handle_rpc_draft(
                json!(2),
                &json!({
                    "layer": "BUILDING_PAD",
                    "vertices": [[o.x, o.y, o.z], [o.x + 10.0, o.y, o.z], [o.x + 10.0, o.y + 5.0, o.z]],
                    "closed": "true"
                }),
            )
            .unwrap();
        assert_eq!(bad_bool["error"]["code"], -32602);
        assert!(app.drafted_polylines.is_empty());

        // Valid >= 3 vertex closed polygon succeeds with closed=true and 2D shoelace area.
        let ok = app
            .handle_rpc_draft(
                json!(3),
                &json!({
                    "layer": "BUILDING_PAD",
                    "vertices": [[o.x, o.y, o.z], [o.x + 10.0, o.y, o.z], [o.x + 10.0, o.y + 5.0, o.z]],
                    "closed": true
                }),
            )
            .unwrap();
        assert_eq!(ok["result"]["added"], true);
        assert_eq!(ok["result"]["closed"], true);
        assert_eq!(ok["result"]["vertex_count"], 3);
        assert!((ok["result"]["area_2d"].as_f64().unwrap() - 25.0).abs() < 1e-9);
        assert_eq!(app.drafted_polylines.len(), 1);
        assert!(app.drafted_polylines[0].closed);
    }

    #[test]
    fn handle_rpc_draft_closed_strips_repeated_closing_vertex_and_rejects_degenerate() {
        let mut app = test_app(false);
        let o = app.cloud.origin_world;

        // [[A], [B], [A]] collapses to 2 vertices and must be rejected.
        let degen = app
            .handle_rpc_draft(
                json!(10),
                &json!({
                    "layer": "BUILDING_PAD",
                    "vertices": [
                        [o.x, o.y, o.z],
                        [o.x + 10.0, o.y, o.z],
                        [o.x + 5e-10, o.y, o.z]
                    ],
                    "closed": true
                }),
            )
            .unwrap();
        assert_eq!(degen["error"]["code"], -32602);
        assert!(degen["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("3 vertices"));
        assert!(app.drafted_polylines.is_empty());

        // [[A], [B], [C], [A]] strips the repeated closing vertex and records 3 vertices.
        let ok = app
            .handle_rpc_draft(
                json!(11),
                &json!({
                    "layer": "BUILDING_PAD",
                    "vertices": [
                        [o.x, o.y, o.z],
                        [o.x + 10.0, o.y, o.z],
                        [o.x + 10.0, o.y + 5.0, o.z],
                        [o.x, o.y, o.z]
                    ],
                    "closed": true
                }),
            )
            .unwrap();
        assert_eq!(ok["result"]["added"], true);
        assert_eq!(ok["result"]["closed"], true);
        assert_eq!(ok["result"]["vertex_count"], 3);
        assert!((ok["result"]["area_2d"].as_f64().unwrap() - 25.0).abs() < 1e-9);
        assert_eq!(app.drafted_polylines.len(), 1);
        assert_eq!(app.drafted_polylines[0].vertices.len(), 3);
        assert!(app.drafted_polylines[0].closed);

        // Closing vertex with different Z still matches in XY and is stripped.
        let ok_z = app
            .handle_rpc_draft(
                json!(12),
                &json!({
                    "layer": "BUILDING_PAD",
                    "vertices": [
                        [0.0, 0.0, 0.0],
                        [10.0, 0.0, 0.0],
                        [10.0, 5.0, 0.0],
                        [0.0, 0.0, 0.3]
                    ],
                    "closed": true
                }),
            )
            .unwrap();
        assert_eq!(ok_z["result"]["added"], true);
        assert_eq!(ok_z["result"]["closed"], true);
        assert_eq!(ok_z["result"]["vertex_count"], 3);
        assert!((ok_z["result"]["area_2d"].as_f64().unwrap() - 25.0).abs() < 1e-9);
    }
}
