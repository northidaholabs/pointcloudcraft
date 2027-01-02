use crate::ai_bridge::ExternalAgentActivity;
use crate::control_server::RPC_SCREENSHOT_TIMEOUT;
use crate::panels::extract::ExtractTab;
use crate::viewport::compute_class_counts;
use crate::workspace::PolylineEditTarget;
use crate::PccApp;
use eframe::egui;
use pcc_core::{
    audit_scan, delete_polyline_vertex, join_polylines, move_polyline_vertex, preflight_narrow_ai,
    reassign_polyline_layer, split_polyline_at_vertex, BatchItemState, DxfDocument, NarrowAiTarget,
    NarrowAiWorkflow, QaQueue,
};
use pcc_render::ColorMode;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

impl PccApp {
    /// Returns `Some(response)` immediately for synchronous commands, or `None` when
    /// an async command (`pcc.screenshot`, `pcc.export_survey`) replies later via `reply_tx`.
    pub(crate) fn handle_control_rpc(
        &mut self,
        id: Value,
        method: &str,
        params: &Value,
    ) -> Option<Value> {
        let ok = |result: Value| crate::rpc_tiles::rpc_ok(&id, result);
        let err = |code: i32, msg: &str| crate::rpc_tiles::rpc_err(&id, code, msg);

        match method {
            "pcc.ping" => ok(json!({
                "status": "ok",
                "version": env!("CARGO_PKG_VERSION"),
                "control_port": self.control_port,
            })),
            "pcc.state" => {
                self.expire_stale_external_activity(Instant::now());
                let (pending, accepted, rejected) = self.qa_queue.counts();
                let lens = match self.color_mode {
                    ColorMode::Rgb => "rgb",
                    ColorMode::Intensity => "intensity",
                    ColorMode::Elevation => "elevation",
                    ColorMode::AsprsClass => "asprs",
                    ColorMode::ScalarField => "scalar",
                };
                let mut state = json!({
                    "cloud_name": self.cloud.name,
                    "is_demo": self.cloud.is_demo,
                    "point_count": self.cloud.points.len(),
                    "crs": self.cloud.crs,
                    "origin_world": self.cloud.origin_world.to_array(),
                    "active_lens": lens,
                    "highlight_class": self.highlight_class,
                    "class_mask": self.class_mask,
                    "class_counts": self.class_counts.to_vec(),
                    "intensity_range": self.intensity_range,
                    "edl_enabled": self.edl_enabled,
                    "point_size": self.point_size,
                    "auto_point_size": self.auto_point_size,
                    "slice_enabled": self.slice.enabled,
                    "show_grid": self.show_grid,
                    "measure_points": self.measure_points,
                    "drafted_polylines_count": self.drafted_polylines.len(),
                    "undo_depth": self.undo_stack.len(),
                    "external_agent_active": self.external_agent_activity.is_some(),
                    "external_agent_stop_requested": self.external_agent_stop_requested,
                    "profile_station_x": self.profile_center_x,
                    "profile_depth": self.profile_depth,
                    "profile_sync_3d": self.profile_sync_3d,
                    "show_extract": self.show_narrow_ai,
                    "show_mcp_connect": self.show_mcp_connect,
                    "show_x9_scanner": self.x9_scanner.show_window,
                    "x9_connected": self.x9_scanner.connected,
                    "show_palette": self.show_palette,
                    "show_guide": self.show_guide,
                    "show_profile": self.show_profile,
                    "active_adapter": self.local_adapt.active_adapter,
                    "available_adapters": self.local_adapt.available_adapters,
                    "last_local_job_id": self.local_adapt.last_local_job_id,
                    "native_model_ready": self.native_ai.has_any_model(),
                    "native_model_version": self.native_ai.model_version,
                    "native_airborne_model_version": self.native_ai.airborne_model_version,
                    "native_sensor_profile": self.native_ai.selected_profile.as_str(),
                    "qa_counts": { "pending": pending, "accepted": accepted, "rejected": rejected },
                    "qa_flags": self.qa_queue.flags,
                });
                if let Some(m) = state.as_object_mut() {
                    m.insert("slice_min".into(), json!(self.slice.min));
                    m.insert("slice_max".into(), json!(self.slice.max));
                    let hc = self.cloud.has_classifications;
                    m.insert("has_classifications".into(), json!(hc));
                    self.extend_state_with_profile_measure(m);
                    self.extend_state_with_practitioner_fx(m);
                    self.extend_state_with_camera(m);
                }
                self.insert_units_state(&mut state);
                ok(state)
            }
            "pcc.audit" => ok(serde_json::to_value(audit_scan(&self.cloud)).unwrap_or(Value::Null)),
            "pcc.open" => {
                if params.get("demo").and_then(|v| v.as_bool()) == Some(true) {
                    self.execute_command("demo");
                    return ok(json!({ "opened": "demo" }));
                }
                let Some(path_str) = params.get("path").and_then(|v| v.as_str()) else {
                    return err(
                        -32602,
                        "Invalid params: expected string 'path' or demo:true",
                    );
                };
                self.load_cloud_path(PathBuf::from(path_str));
                self.agent_toast = Some((format!("Opened {}", path_str), Instant::now()));
                ok(json!({ "loading": path_str }))
            }
            "pcc.append_clouds" => self.handle_rpc_append_clouds(id, params),
            "pcc.view" => self.handle_rpc_view(id, params),
            "pcc.get_camera" => self.handle_rpc_get_camera(id),
            "pcc.set_camera" => self.handle_rpc_set_camera(id, params),
            "pcc.list_viewpoints" => self.handle_rpc_list_viewpoints(id, params),
            "pcc.add_viewpoint" => self.handle_rpc_add_viewpoint(id, params),
            "pcc.update_viewpoint" => self.handle_rpc_update_viewpoint(id, params),
            "pcc.delete_viewpoint" => self.handle_rpc_delete_viewpoint(id, params),
            "pcc.play_camera_path" => self.handle_rpc_play_camera_path(id, params),
            "pcc.stop_camera_path" => self.handle_rpc_stop_camera_path(id),
            "pcc.export_flythrough" => err(
                -32000,
                "pcc.export_flythrough must be dispatched via live control loop",
            ),
            "pcc.extract" | "pcc.run_ai" => {
                let Some(wf_str) = params.get("workflow").and_then(|v| v.as_str()) else {
                    return err(
                        -32602,
                        "Invalid params: expected string 'workflow' (corridor|canopy)",
                    );
                };
                let Some(workflow) = NarrowAiWorkflow::from_str_loose(wf_str) else {
                    return err(-32602, "Invalid workflow (expected corridor|canopy)");
                };
                // Strictly local-only by default: never silently upload NDA files to cloud.
                let target = match params.get("target") {
                    None | Some(Value::Null) => NarrowAiTarget::Local,
                    Some(Value::String(s)) => match NarrowAiTarget::from_str_loose(s) {
                        Some(t) => t,
                        None => return err(-32602, "Invalid target (expected local|cloud|auto)"),
                    },
                    Some(_) => return err(-32602, "Invalid target: expected string"),
                };
                let force = params
                    .get("force")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                if self.cloud.source_path.is_none() {
                    return err(-32000, "No local .las/.laz file is currently loaded");
                }
                let preflight = preflight_narrow_ai(&self.cloud, workflow);
                if let Some(reason) = preflight.blocking_reason {
                    if !force {
                        return err(
                            -32000,
                            &format!(
                                "Pre-flight mismatch: {}. Pass force:true to override.",
                                reason
                            ),
                        );
                    }
                }
                self.trigger_narrow_ai(workflow, Some(target));
                ok(json!({
                    "started": true,
                    "workflow": workflow.job_type(),
                    "display_name": workflow.display_name(),
                    "target": target,
                    "warnings": preflight.warnings,
                }))
            }
            "pcc.batch_submit" => {
                let Some(files_arr) = params.get("files").and_then(|v| v.as_array()) else {
                    return err(-32602, "Invalid params: expected string array 'files'");
                };
                let mut files = Vec::new();
                for f in files_arr {
                    let Some(s) = f.as_str() else {
                        return err(
                            -32602,
                            "Invalid params: every item in 'files' must be a string",
                        );
                    };
                    files.push(PathBuf::from(s));
                }
                let Some(wf_arr) = params.get("workflows").and_then(|v| v.as_array()) else {
                    return err(-32602, "Invalid params: expected string array 'workflows'");
                };
                let mut workflows = Vec::new();
                for w in wf_arr {
                    let Some(s) = w.as_str().and_then(NarrowAiWorkflow::from_str_loose) else {
                        return err(
                            -32602,
                            "Invalid workflow in 'workflows' (expected corridor|canopy)",
                        );
                    };
                    if !workflows.contains(&s) {
                        workflows.push(s);
                    }
                }
                // Strictly local-only by default for batch submissions as well.
                let target = match params.get("target") {
                    None | Some(Value::Null) => Some(NarrowAiTarget::Local),
                    Some(Value::String(s)) => match NarrowAiTarget::from_str_loose(s) {
                        Some(t) => Some(t),
                        None => return err(-32602, "Invalid target (expected local|cloud|auto)"),
                    },
                    Some(_) => return err(-32602, "Invalid target: expected string"),
                };
                match self.start_batch_queue(files, workflows, target) {
                    Ok(total) => {
                        self.show_narrow_ai = true;
                        self.extract_tab = ExtractTab::Batch;
                        self.agent_toast =
                            Some((format!("Started batch ({} jobs)", total), Instant::now()));
                        ok(json!({ "started": true, "total_jobs": total }))
                    }
                    Err(msg) => err(-32000, &msg),
                }
            }
            "pcc.batch_status" => {
                let completed = self
                    .batch_items
                    .iter()
                    .filter(|i| i.state == BatchItemState::Completed)
                    .count();
                let failed = self
                    .batch_items
                    .iter()
                    .filter(|i| i.state == BatchItemState::Failed)
                    .count();
                ok(json!({
                    "running": self.batch_rx.is_some(),
                    "total": self.batch_items.len(),
                    "completed": completed,
                    "failed": failed,
                    "items": self.batch_items,
                }))
            }
            "pcc.load_overlay" => {
                // Phase 1: Validate types & parse all inputs before mutating `self` (atomic).
                let opt_str = |key: &'static str| -> Result<Option<&str>, &'static str> {
                    match params.get(key) {
                        None | Some(Value::Null) => Ok(None),
                        Some(Value::String(s)) => Ok(Some(s.as_str())),
                        Some(_) => Err(key),
                    }
                };
                let (dxf_path, qa_path, asprs_param) = match (
                    opt_str("dxf_path"),
                    opt_str("qa_json_path"),
                    opt_str("asprs_grid_path"),
                ) {
                    (Ok(d), Ok(q), Ok(a)) => (d, q, a),
                    (Err(k), _, _) | (_, Err(k), _) | (_, _, Err(k)) => {
                        return err(-32602, &format!("Invalid '{}': expected string", k));
                    }
                };
                if dxf_path.is_none() && qa_path.is_none() && asprs_param.is_none() {
                    return err(
                        -32602,
                        "Invalid params: provide 'dxf_path', 'qa_json_path', and/or 'asprs_grid_path'",
                    );
                }
                let parsed_dxf = match dxf_path.map(DxfDocument::from_dxf_path).transpose() {
                    Ok(v) => v,
                    Err(e) => return err(-32000, &format!("Failed to load DXF: {}", e)),
                };
                let parsed_qa = match qa_path
                    .map(|p| QaQueue::from_corridor_qa_json(p, self.cloud.origin_world))
                    .transpose()
                {
                    Ok(v) => v,
                    Err(e) => return err(-32000, &format!("Failed to load QA JSON: {}", e)),
                };
                // Skip sibling auto-load when cloud already carries authoritative LAS classifications
                // (explicit `asprs_grid_path` still overrides).
                let asprs_path: Option<PathBuf> = match asprs_param {
                    Some(p) => Some(PathBuf::from(p)),
                    None if !self.cloud.has_classifications => dxf_path.and_then(|dp| {
                        let p = Path::new(dp);
                        let cand = p
                            .parent()?
                            .join(format!("{}-asprs-grid.bin", p.file_stem()?.to_str()?));
                        cand.is_file().then_some(cand)
                    }),
                    None => None,
                };
                let parsed_grid = match asprs_path
                    .as_deref()
                    .map(pcc_core::AsprsGrid::from_path)
                    .transpose()
                {
                    Ok(v) => v,
                    Err(e) => return err(-32000, &format!("Failed to load ASPRS grid: {}", e)),
                };

                // Phase 2: Commit all validated state updates together.
                let (mut poly_count, mut point_count) = (0usize, 0usize);
                let mut cleared_history = false;
                if let Some(doc) = parsed_dxf {
                    poly_count = doc.polylines.len();
                    point_count = doc.points.len();
                    self.overlay_dxf = Some(doc);
                    self.overlay_hidden_layers.clear();
                    self.active_feature_id = None;
                    cleared_history = true;
                }
                let mut qa_count = self.qa_queue.flags.len();
                if let Some(q) = parsed_qa {
                    qa_count = q.flags.len();
                    self.qa_queue = q;
                    self.show_qa = true;
                    cleared_history = true;
                }
                if cleared_history {
                    self.undo_stack.clear();
                    self.redo_stack.clear();
                }
                let asprs_classified = match parsed_grid {
                    Some(grid) => {
                        let n = pcc_core::apply_asprs_grid_to_cloud(
                            &mut self.cloud,
                            &grid,
                            self.overlay_dxf.as_ref(),
                        );
                        self.class_counts = compute_class_counts(&self.cloud.points);
                        self.pending_gpu_upload = Some(Arc::clone(&self.cloud.points));
                        self.pending_gpu_lod_rebuild = Some(Arc::clone(&self.cloud.points));
                        n
                    }
                    None => 0,
                };
                self.refresh_lines();
                let msg = if asprs_classified > 0 {
                    format!(
                        "Loaded CAD overlay ({} lines, {} points, {} QA pins, {} pts classified)",
                        poly_count, point_count, qa_count, asprs_classified
                    )
                } else {
                    format!(
                        "Loaded CAD overlay ({} lines, {} points, {} QA pins)",
                        poly_count, point_count, qa_count
                    )
                };
                self.status_msg = msg.clone();
                self.agent_toast = Some((msg, Instant::now()));
                ok(json!({
                    "loaded": true,
                    "polylines": poly_count,
                    "points": point_count,
                    "qa_flags": qa_count,
                    "asprs_classified": asprs_classified,
                }))
            }
            "pcc.activity" => {
                let active = params
                    .get("active")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let now = Instant::now();
                if active {
                    let label = params
                        .get("label")
                        .and_then(|v| v.as_str())
                        .unwrap_or("AI Agent working…")
                        .to_string();
                    let ttl_secs = params
                        .get("ttl_secs")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(600)
                        .clamp(10, 3600);
                    let ttl = Duration::from_secs(ttl_secs);
                    let cloud_name = self.cloud.name.clone();
                    let started = match &self.external_agent_activity {
                        Some(prev) if prev.label == label && prev.cloud_name == cloud_name => {
                            prev.started
                        }
                        _ => now,
                    };
                    self.external_agent_stop_requested = false;
                    self.external_agent_activity = Some(ExternalAgentActivity {
                        label,
                        cloud_name: cloud_name.clone(),
                        started,
                        last_heartbeat: now,
                        ttl,
                    });
                    ok(json!({
                        "active": true,
                        "cloud_name": cloud_name,
                        "ttl_secs": ttl_secs,
                        "stop_requested": false,
                    }))
                } else {
                    self.external_agent_activity = None;
                    ok(json!({
                        "active": false,
                        "stop_requested": self.external_agent_stop_requested,
                    }))
                }
            }
            "pcc.measure" => self.handle_rpc_measure(id, params),
            "pcc.draft" => self.handle_rpc_draft(id, params),
            "pcc.profile_section" => self.handle_rpc_profile_section(id, params),
            "pcc.set_units" => self.handle_rpc_set_units(id, params),
            "pcc.x9_status" => self.handle_rpc_x9_status(id, params),
            "pcc.x9_sync" => self.handle_rpc_x9_sync(id, params),
            "pcc.save_workspace" => self.handle_rpc_save_workspace(id, params),
            "pcc.load_workspace" => self.handle_rpc_load_workspace(id, params),
            "pcc.export_survey" => self.handle_rpc_export_survey(id, params),
            "pcc.export_ifc" => self.handle_rpc_export_ifc(id, params),
            "pcc.load_mesh" => self.handle_rpc_load_mesh(id, params),
            "pcc.diff_mesh" => self.handle_rpc_diff_mesh(id, params),
            "pcc.export_bcf" => self.handle_rpc_export_bcf(id, params),
            "pcc.ifc_audit" => self.handle_rpc_ifc_audit(id, params),
            "pcc.export_sim" => self.handle_rpc_export_sim(id, params),
            "pcc.load_gcp" => self.handle_rpc_load_gcp(id, params),
            "pcc.review" => self.handle_rpc_review(id, params),
            "pcc.edit" => self.handle_rpc_edit(id, params),
            "pcc.adapt" => self.handle_rpc_adapt(id, params),
            "pcc.extract_native" => self.handle_rpc_extract_native(id, params),
            "pcc.fence_edit" => self.handle_rpc_fence(id, params),
            "pcc.crop_box" => self.handle_rpc_crop_box(id, params),
            "pcc.segment" => self.handle_rpc_segment(id, params),
            "pcc.ui" => self.handle_rpc_ui(id, params, None),
            "pcc.build_surface" => self.handle_rpc_build_surface(id, params),
            other => self.handle_survey_rpc(id, other, params),
        }
    }

    pub(crate) fn handle_rpc_edit(&mut self, id: Value, params: &Value) -> Option<Value> {
        let ok = |result: Value| crate::rpc_tiles::rpc_ok(&id, result);
        let err = |code: i32, msg: &str| crate::rpc_tiles::rpc_err(&id, code, msg);

        let Some(action_raw) = params.get("action").and_then(|v| v.as_str()) else {
            return err(-32602, "Invalid params: expected string 'action'");
        };
        let action = action_raw.trim().to_ascii_lowercase();
        if crate::panels::inline_edit_rpc::is_point_or_qa_action(&action) {
            return self.handle_rpc_point_and_qa_edit(id, &action, params);
        }

        let target = match params.get("target") {
            None | Some(Value::Null) => {
                if self
                    .overlay_dxf
                    .as_ref()
                    .is_some_and(|d| !d.polylines.is_empty())
                {
                    PolylineEditTarget::Overlay
                } else {
                    PolylineEditTarget::Drafted
                }
            }
            Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                "overlay" => PolylineEditTarget::Overlay,
                "drafted" => PolylineEditTarget::Drafted,
                _ => return err(-32602, "Invalid target (expected 'overlay' or 'drafted')"),
            },
            Some(_) => return err(-32602, "Invalid target: expected string"),
        };
        let target_str = match target {
            PolylineEditTarget::Overlay => "overlay",
            PolylineEditTarget::Drafted => "drafted",
        };

        let parse_usize = |key: &str| -> std::result::Result<usize, String> {
            let val = params.get(key).and_then(|v| v.as_u64()).ok_or_else(|| {
                format!("Invalid params: expected non-negative integer '{}'", key)
            })?;
            usize::try_from(val)
                .map_err(|_| format!("Invalid params: '{}' exceeds usize range", key))
        };

        match action.as_str() {
            "move_vertex" => {
                let poly_idx = match parse_usize("poly_idx") {
                    Ok(v) => v,
                    Err(m) => return err(-32602, &m),
                };
                let vertex_idx = match parse_usize("vertex_idx") {
                    Ok(v) => v,
                    Err(m) => return err(-32602, &m),
                };
                let Some(pos_arr) = params.get("pos").and_then(|v| v.as_array()) else {
                    return err(-32602, "Invalid params: expected [x, y, z] array 'pos'");
                };
                if pos_arr.len() != 3 {
                    return err(-32602, "Invalid params: 'pos' must have 3 coordinates");
                }
                let (Some(x), Some(y), Some(z)) = (
                    pos_arr[0].as_f64(),
                    pos_arr[1].as_f64(),
                    pos_arr[2].as_f64(),
                ) else {
                    return err(-32602, "Invalid params: 'pos' coordinates must be numbers");
                };
                let old_id = self.polyline_id_at(target, poly_idx);
                match self.apply_polyline_edit(target, |doc| {
                    move_polyline_vertex(doc, poly_idx, vertex_idx, [x, y, z])
                }) {
                    Ok(()) => {
                        let new_id = self.polyline_id_at(target, poly_idx);
                        if let (Some(old), Some(new)) = (old_id, new_id.clone()) {
                            self.reconcile_polyline_edit_metadata(&[old], &[new]);
                            self.refresh_lines();
                        }
                        self.status_msg =
                            format!("Moved vertex {} on polyline {}", vertex_idx, poly_idx);
                        self.agent_toast = Some(("Edited polyline vertex".into(), Instant::now()));
                        ok(json!({
                            "edited": true,
                            "action": "move_vertex",
                            "target": target_str,
                            "poly_idx": poly_idx,
                            "vertex_idx": vertex_idx,
                            "pos": [x, y, z],
                            "feature_id": new_id,
                            "polyline_count": self.polyline_count_for(target),
                            "undo_depth": self.undo_stack.len(),
                        }))
                    }
                    Err(e) => err(-32602, &e),
                }
            }
            "delete_vertex" => {
                let poly_idx = match parse_usize("poly_idx") {
                    Ok(v) => v,
                    Err(m) => return err(-32602, &m),
                };
                let vertex_idx = match parse_usize("vertex_idx") {
                    Ok(v) => v,
                    Err(m) => return err(-32602, &m),
                };
                let old_id = self.polyline_id_at(target, poly_idx);
                match self.apply_polyline_edit(target, |doc| {
                    delete_polyline_vertex(doc, poly_idx, vertex_idx)
                }) {
                    Ok(removed_polyline) => {
                        let new_id = if removed_polyline {
                            None
                        } else {
                            self.polyline_id_at(target, poly_idx)
                        };
                        if let Some(old) = old_id {
                            let new_slice: Vec<String> = new_id.iter().cloned().collect();
                            self.reconcile_polyline_edit_metadata(&[old], &new_slice);
                            self.refresh_lines();
                        }
                        self.status_msg = if removed_polyline {
                            format!("Removed degenerate polyline {}", poly_idx)
                        } else {
                            format!("Deleted vertex {} on polyline {}", vertex_idx, poly_idx)
                        };
                        self.agent_toast = Some(("Deleted polyline vertex".into(), Instant::now()));
                        ok(json!({
                            "edited": true,
                            "action": "delete_vertex",
                            "target": target_str,
                            "poly_idx": poly_idx,
                            "vertex_idx": vertex_idx,
                            "removed_polyline": removed_polyline,
                            "feature_id": new_id,
                            "polyline_count": self.polyline_count_for(target),
                            "undo_depth": self.undo_stack.len(),
                        }))
                    }
                    Err(e) => err(-32602, &e),
                }
            }
            "split" => {
                let poly_idx = match parse_usize("poly_idx") {
                    Ok(v) => v,
                    Err(m) => return err(-32602, &m),
                };
                let vertex_idx = match parse_usize("vertex_idx") {
                    Ok(v) => v,
                    Err(m) => return err(-32602, &m),
                };
                let old_id = self.polyline_id_at(target, poly_idx);
                match self.apply_polyline_edit(target, |doc| {
                    split_polyline_at_vertex(doc, poly_idx, vertex_idx)
                }) {
                    Ok((first_idx, second_idx)) => {
                        let id_a = self.polyline_id_at(target, first_idx);
                        let id_b = self.polyline_id_at(target, second_idx);
                        if let Some(old) = old_id {
                            let new_ids: Vec<String> =
                                [id_a.clone(), id_b.clone()].into_iter().flatten().collect();
                            self.reconcile_polyline_edit_metadata(&[old], &new_ids);
                            self.refresh_lines();
                        }
                        self.status_msg =
                            format!("Split polyline {} at vertex {}", poly_idx, vertex_idx);
                        self.agent_toast = Some(("Split polyline".into(), Instant::now()));
                        ok(json!({
                            "edited": true,
                            "action": "split",
                            "target": target_str,
                            "first_idx": first_idx,
                            "second_idx": second_idx,
                            "feature_ids": [id_a, id_b],
                            "polyline_count": self.polyline_count_for(target),
                            "undo_depth": self.undo_stack.len(),
                        }))
                    }
                    Err(e) => err(-32602, &e),
                }
            }
            "join" => {
                let poly_a = match parse_usize("poly_a") {
                    Ok(v) => v,
                    Err(m) => return err(-32602, &m),
                };
                let poly_b = match parse_usize("poly_b") {
                    Ok(v) => v,
                    Err(m) => return err(-32602, &m),
                };
                let old_ids: Vec<String> = [
                    self.polyline_id_at(target, poly_a),
                    self.polyline_id_at(target, poly_b),
                ]
                .into_iter()
                .flatten()
                .collect();
                match self.apply_polyline_edit(target, |doc| join_polylines(doc, poly_a, poly_b)) {
                    Ok(merged_idx) => {
                        let new_id = self.polyline_id_at(target, merged_idx);
                        if !old_ids.is_empty() {
                            let new_slice: Vec<String> = new_id.iter().cloned().collect();
                            self.reconcile_polyline_edit_metadata(&old_ids, &new_slice);
                            self.refresh_lines();
                        }
                        self.status_msg = format!("Joined polylines {} + {}", poly_a, poly_b);
                        self.agent_toast = Some(("Joined polylines".into(), Instant::now()));
                        ok(json!({
                            "edited": true,
                            "action": "join",
                            "target": target_str,
                            "merged_idx": merged_idx,
                            "feature_id": new_id,
                            "polyline_count": self.polyline_count_for(target),
                            "undo_depth": self.undo_stack.len(),
                        }))
                    }
                    Err(e) => err(-32602, &e),
                }
            }
            "reassign_layer" => {
                let poly_idx = match parse_usize("poly_idx") {
                    Ok(v) => v,
                    Err(m) => return err(-32602, &m),
                };
                let Some(new_layer) = params
                    .get("layer")
                    .or_else(|| params.get("new_layer"))
                    .and_then(|v| v.as_str())
                else {
                    return err(-32602, "Invalid params: expected string 'layer'");
                };
                let old_id = self.polyline_id_at(target, poly_idx);
                match self.apply_polyline_edit(target, |doc| {
                    reassign_polyline_layer(doc, poly_idx, new_layer)
                }) {
                    Ok(()) => {
                        let new_id = self.polyline_id_at(target, poly_idx);
                        if let (Some(old), Some(new)) = (old_id, new_id.clone()) {
                            self.reconcile_polyline_edit_metadata(&[old], &[new]);
                            self.refresh_lines();
                        }
                        self.status_msg =
                            format!("Reassigned polyline {} to layer {}", poly_idx, new_layer);
                        self.agent_toast =
                            Some((format!("Moved to layer {}", new_layer), Instant::now()));
                        ok(json!({
                            "edited": true,
                            "action": "reassign_layer",
                            "target": target_str,
                            "poly_idx": poly_idx,
                            "layer": new_layer,
                            "feature_id": new_id,
                            "polyline_count": self.polyline_count_for(target),
                            "undo_depth": self.undo_stack.len(),
                        }))
                    }
                    Err(e) => err(-32602, &e),
                }
            }
            other => self.handle_rpc_point_and_qa_edit(id, other, params),
        }
    }

    pub(crate) fn poll_control_requests(&mut self, ctx: &egui::Context) {
        self.expire_stale_rpc_screenshot(RPC_SCREENSHOT_TIMEOUT);
        let mut envelopes = Vec::new();
        if let Some(rx) = &self.control_rx {
            while let Ok(env) = rx.try_recv() {
                envelopes.push(env);
            }
        }
        for env in envelopes {
            if env.method == "pcc.screenshot" {
                if self.rpc_screenshot_reply.is_some() {
                    let _ = env.reply_tx.send(json!({
                        "jsonrpc": "2.0",
                        "id": env.id,
                        "error": { "code": -32000, "message": "Screenshot already in progress" }
                    }));
                    continue;
                }
                match crate::rpc_ui::extract_screenshot_path(&env.params) {
                    Ok(valid_path) => {
                        self.rpc_screenshot_reply =
                            Some((env.id, valid_path, env.enqueued_at, env.reply_tx));
                        ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(
                            egui::UserData::default(),
                        ));
                        ctx.request_repaint();
                    }
                    Err(msg) => {
                        let _ = env.reply_tx.send(json!({
                            "jsonrpc": "2.0",
                            "id": env.id,
                            "error": { "code": -32602, "message": msg }
                        }));
                    }
                }
                continue;
            }
            if env.method == "pcc.export_survey" {
                self.handle_rpc_export_survey_async(env.id, &env.params, env.reply_tx, ctx);
                continue;
            }
            if env.method == "pcc.play_camera_path" {
                self.handle_rpc_play_camera_path_async(env.id, &env.params, env.reply_tx, ctx);
                continue;
            }
            if env.method == "pcc.export_flythrough" {
                self.handle_rpc_export_flythrough_async(
                    env.id,
                    &env.params,
                    env.reply_tx,
                    Some(ctx),
                );
                continue;
            }
            if env.method == "pcc.ui" {
                if let Some(resp) = self.handle_rpc_ui(env.id, &env.params, Some(ctx)) {
                    let _ = env.reply_tx.send(resp);
                }
                continue;
            }
            if let Some(resp) = self.handle_control_rpc(env.id, &env.method, &env.params) {
                let _ = env.reply_tx.send(resp);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai_bridge::format_external_activity_label;
    use crate::loaders::InFlightLoad;
    use crate::test_app;
    use crate::viewport::build_scene_lines;
    use crate::workspace::{QaStatusFilter, WorkspaceState};
    use pcc_core::{CloudPointGpu, LoadStreamEvent};
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::atomic::AtomicBool;
    use std::sync::{mpsc, Arc};

    #[test]
    fn control_rpc_handles_state_audit_and_view_deterministically() {
        let mut app = test_app(false);
        let state = app
            .handle_control_rpc(json!(1), "pcc.state", &json!({}))
            .unwrap();
        assert_eq!(state["result"]["point_count"], 135_000);

        let audit = app
            .handle_control_rpc(json!(2), "pcc.audit", &json!({}))
            .unwrap();
        assert_eq!(audit["result"]["meets_uav_15_spec"], true);

        let view = app
            .handle_control_rpc(
                json!(3),
                "pcc.view",
                &json!({"lens": "asprs", "camera": "top", "focus_qa": "QA-002"}),
            )
            .unwrap();
        assert_eq!(view["result"]["updated"], true);
        assert_eq!(app.color_mode, ColorMode::AsprsClass);
        assert_eq!(app.qa_queue.active_index, 1);

        let bad_qa = app
            .handle_control_rpc(json!(4), "pcc.view", &json!({"focus_qa": "QA-999"}))
            .unwrap();
        assert_eq!(bad_qa["error"]["code"], -32602);

        // Atomic validation: invalid camera must NOT mutate lens.
        app.color_mode = ColorMode::Rgb;
        let bad_combo = app
            .handle_control_rpc(
                json!(5),
                "pcc.view",
                &json!({"lens": "intensity", "camera": "bogus"}),
            )
            .unwrap();
        assert_eq!(bad_combo["error"]["code"], -32602);
        assert_eq!(app.color_mode, ColorMode::Rgb);

        // Class spotlight via friendly name, numeric code, clear, and atomic invalid rejection.
        let spot = app
            .handle_control_rpc(json!(6), "pcc.view", &json!({"highlight_class": "poles"}))
            .unwrap();
        assert_eq!(spot["result"]["updated"], true);
        assert_eq!(app.highlight_class, Some(15));

        let bad_spot = app
            .handle_control_rpc(
                json!(7),
                "pcc.view",
                &json!({"lens": "elevation", "highlight_class": "bogus"}),
            )
            .unwrap();
        assert_eq!(bad_spot["error"]["code"], -32602);
        assert_eq!(app.color_mode, ColorMode::Rgb);
        assert_eq!(app.highlight_class, Some(15));

        let clear = app
            .handle_control_rpc(json!(8), "pcc.view", &json!({"highlight_class": null}))
            .unwrap();
        assert_eq!(clear["result"]["updated"], true);
        assert_eq!(app.highlight_class, None);

        // Unavailable lenses must be rejected atomically without mutating color_mode.
        app.cloud.has_classifications = false;
        app.color_mode = ColorMode::Intensity;
        let bad_asprs = app
            .handle_control_rpc(json!(9), "pcc.view", &json!({"lens": "asprs"}))
            .unwrap();
        assert_eq!(bad_asprs["error"]["code"], -32602);
        assert_eq!(app.color_mode, ColorMode::Intensity);

        app.cloud.has_rgb = false;
        let bad_rgb = app
            .handle_control_rpc(json!(10), "pcc.view", &json!({"lens": "rgb"}))
            .unwrap();
        assert_eq!(bad_rgb["error"]["code"], -32602);
        assert_eq!(app.color_mode, ColorMode::Intensity);
        assert!(app.agent_toast.is_some());

        // External AI activity indicator (`pcc.activity`) binds cloud_name, refreshes heartbeat,
        // and sets observable `external_agent_stop_requested` when Stop is clicked.
        let act_on = app
            .handle_control_rpc(
                json!(9),
                "pcc.activity",
                &json!({"active": true, "label": "Canopy & Tree AI · RTX 4090", "ttl_secs": 30}),
            )
            .unwrap();
        assert_eq!(act_on["result"]["active"], true);
        assert_eq!(act_on["result"]["ttl_secs"], 30);
        assert!(app.external_agent_activity.is_some());
        assert!(!app.external_agent_stop_requested);
        app.cancel_active_ai();
        assert!(app.external_agent_activity.is_none());
        assert!(app.external_agent_stop_requested);

        // Pre-flight guard blocks Roadway Extraction AI on a small 20m plot unless force:true.
        app.cloud.source_path = Some(PathBuf::from("/tmp/small_plot.laz"));
        app.cloud.bounds.min_local = [-10.0, -10.0, 0.0];
        app.cloud.bounds.max_local = [10.0, 10.0, 25.0];
        let blocked = app
            .handle_control_rpc(json!(90), "pcc.run_ai", &json!({"workflow": "corridor"}))
            .unwrap();
        assert_eq!(blocked["error"]["code"], -32000);
        assert!(blocked["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Pre-flight mismatch"));
        // pcc.extract defaults strictly to local-only even when cloud token is present.
        app.narrow_ai_config.token = Some("nilc_test".into());
        app.narrow_ai_config.target = NarrowAiTarget::Cloud;
        let ext_local = app
            .handle_control_rpc(
                json!(91),
                "pcc.extract",
                &json!({"workflow": "corridor", "force": true}),
            )
            .unwrap();
        assert_eq!(ext_local["result"]["started"], true);
        assert_eq!(ext_local["result"]["target"], "local");
        app.cancel_active_ai();
        app.cloud.source_path = None;

        // Batch RPC validation: reject invalid workflows/targets, accept valid batch, reject overlap.
        let bad_wf = app
            .handle_control_rpc(
                json!(10),
                "pcc.batch_submit",
                &json!({"files": ["/tmp/a.laz"], "workflows": ["bogus"]}),
            )
            .unwrap();
        assert_eq!(bad_wf["error"]["code"], -32602);

        let bad_tgt = app
            .handle_control_rpc(
                json!(11),
                "pcc.batch_submit",
                &json!({"files": ["/tmp/a.laz"], "workflows": ["corridor"], "target": "mars"}),
            )
            .unwrap();
        assert_eq!(bad_tgt["error"]["code"], -32602);

        let status0 = app
            .handle_control_rpc(json!(12), "pcc.batch_status", &json!({}))
            .unwrap();
        assert_eq!(status0["result"]["running"], false);
        assert_eq!(status0["result"]["total"], 0);

        // Simulate an already-running batch and verify overlapping submit returns -32000.
        let (_btx, brx) = mpsc::channel();
        app.batch_rx = Some(brx);
        let overlap = app
            .handle_control_rpc(
                json!(13),
                "pcc.batch_submit",
                &json!({"files": ["/tmp/a.laz"], "workflows": ["canopy"]}),
            )
            .unwrap();
        assert_eq!(overlap["error"]["code"], -32000);
        app.batch_rx = None;

        // Per-layer CAD overlay filtering skips hidden layers deterministically.
        let mut ov = DxfDocument::default();
        let o = app.cloud.origin_world;
        ov.add_polyline("CURB", vec![[o.x, o.y, o.z], [o.x + 5.0, o.y, o.z]], false)
            .unwrap();
        ov.add_polyline(
            "MARKING",
            vec![[o.x, o.y + 1.0, o.z], [o.x + 5.0, o.y + 1.0, o.z]],
            false,
        )
        .unwrap();
        let all_lines = build_scene_lines(
            &app.cloud,
            &app.qa_queue,
            &app.slice,
            Some(&ov),
            &BTreeSet::new(),
            true,
            &[],
            &[],
            &BTreeMap::new(),
            QaStatusFilter::All,
            &[],
            false,
            &[],
            None,
            None,
        );
        let mut hidden = BTreeSet::new();
        hidden.insert("CURB".to_string());
        let filtered_lines = build_scene_lines(
            &app.cloud,
            &app.qa_queue,
            &app.slice,
            Some(&ov),
            &hidden,
            true,
            &[],
            &[],
            &BTreeMap::new(),
            QaStatusFilter::All,
            &[],
            false,
            &[],
            None,
            None,
        );
        assert!(filtered_lines.len() < all_lines.len());
    }

    #[test]
    fn p0_rpcs_cover_class_mask_grid_measure_draft_undo_and_workspace_roundtrip() {
        let mut app = test_app(false);

        // 1. Multi-class bitmask & ground grid toggle via pcc.view (with atomic invalid rejection).
        let view_ok = app
            .handle_control_rpc(
                json!(101),
                "pcc.view",
                &json!({"hidden_classes": [5, 6], "show_grid": false}),
            )
            .unwrap();
        assert_eq!(view_ok["result"]["updated"], true);
        assert_eq!(app.class_mask & (1u32 << 5), 0);
        assert_eq!(app.class_mask & (1u32 << 6), 0);
        assert_ne!(app.class_mask & (1u32 << 2), 0);
        assert!(!app.show_grid);

        // Out-of-range class code (>31) must reject atomically without mutating show_grid.
        let view_bad = app
            .handle_control_rpc(
                json!(102),
                "pcc.view",
                &json!({"show_grid": true, "hidden_classes": [99]}),
            )
            .unwrap();
        assert_eq!(view_bad["error"]["code"], -32602);
        assert!(!app.show_grid);

        // 2. Exact f64 measurement via pcc.measure (distance + polygon area).
        let m_dist = app
            .handle_control_rpc(
                json!(103),
                "pcc.measure",
                &json!({"p1": [100.0, 200.0, 10.0], "p2": [103.0, 204.0, 11.0]}),
            )
            .unwrap();
        assert!((m_dist["result"]["horiz_dist"].as_f64().unwrap() - 5.0).abs() < 1e-9);
        assert!((m_dist["result"]["grade_pct"].as_f64().unwrap() - 20.0).abs() < 1e-9);

        let m_poly = app
            .handle_control_rpc(
                json!(104),
                "pcc.measure",
                &json!({"points": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 4.0, 0.0], [0.0, 4.0, 0.0]]}),
            )
            .unwrap();
        assert!((m_poly["result"]["polygon_area_2d"].as_f64().unwrap() - 40.0).abs() < 1e-9);

        // 2b. Cloud-to-DXF offset readout via pcc.measure nearest_dxf_from.
        let o0 = app.cloud.origin_world;
        app.drafted_polylines.push(pcc_core::DxfPolyline3d {
            layer: "ROAD_MARKING".to_string(),
            vertices: vec![[o0.x, o0.y, o0.z], [o0.x + 10.0, o0.y, o0.z]],
            closed: false,
        });
        let m_dxf = app
            .handle_control_rpc(
                json!(1041),
                "pcc.measure",
                &json!({
                    "nearest_dxf_from": [o0.x + 4.0, o0.y + 0.026, o0.z + 0.008],
                    "layer": "ROAD_MARKING",
                    "focus": true,
                    "focus_distance": 4.5
                }),
            )
            .unwrap();
        assert_eq!(m_dxf["result"]["layer"], "ROAD_MARKING");
        assert_eq!(m_dxf["result"]["snap_kind"], "dxf_segment");
        assert!((m_dxf["result"]["distance"]["horiz_dist"].as_f64().unwrap() - 0.026).abs() < 1e-9);
        assert!((m_dxf["result"]["distance"]["delta_z"].as_f64().unwrap() + 0.008).abs() < 1e-9);
        assert!((app.camera.target.x - 4.0).abs() < 1e-3);
        assert!((app.camera.target.y - 0.013).abs() < 1e-3);
        assert!(app.measure_mode);
        assert_eq!(app.measure_points.len(), 2);
        // Error paths & contract checks.
        let m_bad = app
            .handle_control_rpc(
                json!(1043),
                "pcc.measure",
                &json!({"nearest_dxf_from": [1.0, 2.0]}),
            )
            .unwrap();
        assert_eq!(m_bad["error"]["code"], -32602);
        let m_bad_mode = app
            .handle_control_rpc(
                json!(1044),
                "pcc.measure",
                &json!({"nearest_dxf_from": [o0.x, o0.y, o0.z], "offset_mode": "diag"}),
            )
            .unwrap();
        assert_eq!(m_bad_mode["error"]["code"], -32602);
        let m_missing = app
            .handle_control_rpc(
                json!(1045),
                "pcc.measure",
                &json!({"nearest_dxf_from": [o0.x, o0.y, o0.z], "layer": "NO_SUCH_LAYER"}),
            )
            .unwrap();
        assert_eq!(m_missing["error"]["code"], -32000);
        // Default clear_first is false (appends instead of wiping existing points).
        let _ = app.handle_control_rpc(
            json!(1046),
            "pcc.measure",
            &json!({"nearest_dxf_from": [o0.x + 5.0, o0.y + 0.05, o0.z], "layer": "ROAD_MARKING", "show_in_ui": false}),
        );
        assert_eq!(app.measure_points.len(), 2);
        let _ = app.handle_control_rpc(
            json!(1047),
            "pcc.measure",
            &json!({"nearest_dxf_from": [o0.x + 5.0, o0.y + 0.05, o0.z], "layer": "ROAD_MARKING", "snap_from_cloud": true}),
        );
        assert_eq!(app.measure_points.len(), 4);
        // set_ui_points tags manual points and query echoes measure_mode/dxf_snap.
        let m_set = app
            .handle_control_rpc(
                json!(1048),
                "pcc.measure",
                &json!({"set_ui_points": [[o0.x, o0.y, o0.z]], "dxf_snap": false}),
            )
            .unwrap();
        assert_eq!(m_set["result"]["points"][0]["snap_kind"], "manual");
        let m_q = app
            .handle_control_rpc(json!(1049), "pcc.measure", &json!({}))
            .unwrap();
        assert_eq!(m_q["result"]["measure_mode"], true);
        assert_eq!(m_q["result"]["dxf_snap"], false);
        app.measure_dxf_snap = true;
        app.handle_control_rpc(json!(1042), "pcc.measure", &json!({"clear": true}))
            .unwrap();
        assert!(app.measure_points.is_empty());
        app.drafted_polylines.clear();

        // 3. Manual 3D polyline drafting + Undo/Redo via pcc.draft.
        let o = app.cloud.origin_world;
        let d_ok = app
            .handle_control_rpc(
                json!(105),
                "pcc.draft",
                &json!({
                    "layer": "CURB",
                    "vertices": [[o.x, o.y, o.z], [o.x + 12.0, o.y, o.z + 0.2]]
                }),
            )
            .unwrap();
        assert_eq!(d_ok["result"]["added"], true);
        assert_eq!(app.drafted_polylines.len(), 1);

        // Invalid R12 layer name (spaces) must fail with -32602.
        let d_bad = app
            .handle_control_rpc(
                json!(106),
                "pcc.draft",
                &json!({
                    "layer": "BAD LAYER",
                    "vertices": [[o.x, o.y, o.z], [o.x + 1.0, o.y, o.z]]
                }),
            )
            .unwrap();
        assert_eq!(d_bad["error"]["code"], -32602);
        assert_eq!(app.drafted_polylines.len(), 1);

        let u_res = app
            .handle_control_rpc(json!(107), "pcc.draft", &json!({"undo": true}))
            .unwrap();
        assert_eq!(u_res["result"]["undone"], true);
        assert_eq!(app.drafted_polylines.len(), 0);

        let r_res = app
            .handle_control_rpc(json!(108), "pcc.draft", &json!({"redo": true}))
            .unwrap();
        assert_eq!(r_res["result"]["redone"], true);
        assert_eq!(app.drafted_polylines.len(), 1);

        // Closed polygon drafting: < 3 verts rejected, non-bool rejected, >= 3 verts accepted with area_2d.
        let c_short = app
            .handle_control_rpc(
                json!(1081),
                "pcc.draft",
                &json!({
                    "layer": "BUILDING_PAD",
                    "vertices": [[o.x, o.y, o.z], [o.x + 10.0, o.y, o.z]],
                    "closed": true
                }),
            )
            .unwrap();
        assert_eq!(c_short["error"]["code"], -32602);
        assert_eq!(app.drafted_polylines.len(), 1);

        let c_bad_bool = app
            .handle_control_rpc(
                json!(1082),
                "pcc.draft",
                &json!({
                    "layer": "BUILDING_PAD",
                    "vertices": [[o.x, o.y, o.z], [o.x + 10.0, o.y, o.z], [o.x + 10.0, o.y + 4.0, o.z]],
                    "closed": "yes"
                }),
            )
            .unwrap();
        assert_eq!(c_bad_bool["error"]["code"], -32602);

        let c_ok = app
            .handle_control_rpc(
                json!(1083),
                "pcc.draft",
                &json!({
                    "layer": "BUILDING_PAD",
                    "vertices": [[o.x, o.y, o.z], [o.x + 10.0, o.y, o.z], [o.x + 10.0, o.y + 4.0, o.z]],
                    "closed": true
                }),
            )
            .unwrap();
        assert_eq!(c_ok["result"]["added"], true);
        assert_eq!(c_ok["result"]["closed"], true);
        assert!((c_ok["result"]["area_2d"].as_f64().unwrap() - 20.0).abs() < 1e-9);
        assert!(app.drafted_polylines.last().unwrap().closed);
        // Undo closed polygon so subsequent count assertion remains 1.
        app.handle_control_rpc(json!(1084), "pcc.draft", &json!({"undo": true}))
            .unwrap();

        // 4. Workspace save/load round-trip (.pcc.json).
        let ws_path =
            std::env::temp_dir().join(format!("pcc_ws_test_{}.pcc.json", std::process::id()));
        let ws_str = ws_path.to_string_lossy().to_string();
        let save_res = app
            .handle_control_rpc(json!(109), "pcc.save_workspace", &json!({"path": ws_str}))
            .unwrap();
        assert_eq!(save_res["result"]["saved"], true);

        // Reset app state, then restore from .pcc.json and verify full fidelity.
        let mut app2 = test_app(false);
        assert!(app2.show_grid);
        assert_eq!(app2.drafted_polylines.len(), 0);
        let load_res = app2
            .handle_control_rpc(json!(110), "pcc.load_workspace", &json!({"path": ws_str}))
            .unwrap();
        assert_eq!(load_res["result"]["loaded"], true);
        assert!(!app2.show_grid);
        assert_eq!(app2.class_mask, app.class_mask);
        assert_eq!(app2.drafted_polylines.len(), 1);
        assert_eq!(app2.drafted_polylines[0].layer, "CURB");

        // Reject non-.pcc.json workspace path.
        let bad_ext = app
            .handle_control_rpc(
                json!(111),
                "pcc.save_workspace",
                &json!({"path": "/tmp/not_a_workspace.txt"}),
            )
            .unwrap();
        assert_eq!(bad_ext["error"]["code"], -32000);

        // Reject mismatched source_path: both Some(a) vs Some(b) AND Some(a) vs None (demo cloud).
        let mut ws_mismatch =
            serde_json::from_str::<WorkspaceState>(&std::fs::read_to_string(&ws_path).unwrap())
                .unwrap();
        ws_mismatch.source_path = Some(PathBuf::from("/tmp/cloud_b.laz"));
        std::fs::write(&ws_path, serde_json::to_string(&ws_mismatch).unwrap()).unwrap();
        // Loaded into demo cloud (source_path = None) must be rejected.
        app2.cloud.source_path = None;
        let mm_demo = app2
            .handle_control_rpc(json!(112), "pcc.load_workspace", &json!({"path": ws_str}))
            .unwrap();
        assert_eq!(mm_demo["error"]["code"], -32000);
        assert!(mm_demo["error"]["message"]
            .as_str()
            .unwrap()
            .contains("source_path"));

        // Loaded into different file cloud must also be rejected.
        app2.cloud.source_path = Some(PathBuf::from("/tmp/cloud_a.laz"));
        let mm_res = app2
            .handle_control_rpc(json!(113), "pcc.load_workspace", &json!({"path": ws_str}))
            .unwrap();
        assert_eq!(mm_res["error"]["code"], -32000);
        assert!(mm_res["error"]["message"]
            .as_str()
            .unwrap()
            .contains("source_path"));

        // Direct finite check on struct-level NaN and Inf must reject with "finite".
        let mut ws_inf = ws_mismatch;
        ws_inf.source_path = Some(PathBuf::from("/tmp/cloud_a.laz"));
        ws_inf.camera_yaw = f32::INFINITY;
        let err_inf = app2.apply_workspace_state(ws_inf.clone()).unwrap_err();
        assert!(
            err_inf.contains("finite"),
            "expected 'finite' error, got: {}",
            err_inf
        );
        ws_inf.camera_yaw = f32::NAN;
        let err_nan = app2.apply_workspace_state(ws_inf).unwrap_err();
        assert!(
            err_nan.contains("finite"),
            "expected 'finite' error, got: {}",
            err_nan
        );

        // Symlinked .pcc.json must be refused on load as well as save.
        #[cfg(unix)]
        {
            let sym_path =
                std::env::temp_dir().join(format!("pcc_ws_sym_{}.pcc.json", std::process::id()));
            let _ = std::fs::remove_file(&sym_path);
            std::os::unix::fs::symlink(&ws_path, &sym_path).unwrap();
            let sym_res = app2
                .handle_control_rpc(
                    json!(114),
                    "pcc.load_workspace",
                    &json!({"path": sym_path.to_string_lossy()}),
                )
                .unwrap();
            assert_eq!(sym_res["error"]["code"], -32000);
            assert!(sym_res["error"]["message"]
                .as_str()
                .unwrap()
                .contains("symlink"));
            let _ = std::fs::remove_file(&sym_path);
        }

        let _ = std::fs::remove_file(&ws_path);
    }

    #[test]
    fn mcp_guardrails_cover_heartbeat_ttl_cloud_switch_force_and_streaming_class_counts() {
        let mut app = test_app(false);

        // 1. Heartbeat preserves original `started` while updating `last_heartbeat`, and cloud switch tags label.
        let _ = app
            .handle_control_rpc(
                json!(301),
                "pcc.activity",
                &json!({"active": true, "label": "Roadway AI", "ttl_secs": 20}),
            )
            .unwrap();
        let started_1 = app.external_agent_activity.as_ref().unwrap().started;
        let orig_cloud = app.cloud.name.clone();
        assert_eq!(
            format_external_activity_label(
                app.external_agent_activity.as_ref().unwrap(),
                &orig_cloud
            ),
            "Roadway AI"
        );
        assert_eq!(
            format_external_activity_label(
                app.external_agent_activity.as_ref().unwrap(),
                "other_scan.laz"
            ),
            format!("Roadway AI (for {})", orig_cloud)
        );
        std::thread::sleep(Duration::from_millis(10));
        let _ = app
            .handle_control_rpc(
                json!(302),
                "pcc.activity",
                &json!({"active": true, "label": "Roadway AI", "ttl_secs": 20}),
            )
            .unwrap();
        assert_eq!(
            app.external_agent_activity.as_ref().unwrap().started,
            started_1
        );

        // 2. TTL auto-expiration clears orphaned external activity cleanly.
        let future = Instant::now() + Duration::from_secs(25);
        app.expire_stale_external_activity(future);
        assert!(app.external_agent_activity.is_none());

        // 3. `pcc.state` surfaces `external_agent_active` and `external_agent_stop_requested`.
        let _ = app
            .handle_control_rpc(
                json!(303),
                "pcc.activity",
                &json!({"active": true, "label": "SAT v2"}),
            )
            .unwrap();
        let st1 = app
            .handle_control_rpc(json!(304), "pcc.state", &json!({}))
            .unwrap();
        assert_eq!(st1["result"]["external_agent_active"], true);
        assert_eq!(st1["result"]["external_agent_stop_requested"], false);
        app.cancel_active_ai();
        let st2 = app
            .handle_control_rpc(json!(305), "pcc.state", &json!({}))
            .unwrap();
        assert_eq!(st2["result"]["external_agent_active"], false);
        assert_eq!(st2["result"]["external_agent_stop_requested"], true);

        // 4. `force: true` overrides pre-flight domain mismatch on `pcc.run_ai`.
        app.cloud.source_path = Some(PathBuf::from("/tmp/pcc_force_override_test.laz"));
        app.cloud.bounds.min_local = [-5.0, -5.0, 0.0];
        app.cloud.bounds.max_local = [5.0, 5.0, 20.0];
        let blocked = app
            .handle_control_rpc(json!(306), "pcc.run_ai", &json!({"workflow": "corridor"}))
            .unwrap();
        assert_eq!(blocked["error"]["code"], -32000);
        let forced = app
            .handle_control_rpc(
                json!(307),
                "pcc.run_ai",
                &json!({"workflow": "corridor", "force": true, "target": "local"}),
            )
            .unwrap();
        assert_eq!(forced["result"]["started"], true);
        app.narrow_ai_rx = None;
        app.narrow_ai_started = None;

        // 5. Streaming Header + Chunk accumulates `class_counts` accurately.
        let (tx, rx) = mpsc::channel();
        app.loading = Some(InFlightLoad {
            started: Instant::now(),
            cancel: Arc::new(AtomicBool::new(false)),
            rx,
            expected_points: 3,
            streamed_points: Vec::new(),
            received_header: false,
            lens_picked: false,
            copc_node_count: None,
        });
        tx.send(LoadStreamEvent::Header {
            source_path: PathBuf::from("/tmp/stream_cls.laz"),
            name: "stream_cls.laz".into(),
            expected_points: 3,
            origin_world: glam::DVec3::ZERO,
            bounds: app.cloud.bounds.clone(),
            crs: app.cloud.crs.clone(),
            copc_node_count: None,
        })
        .unwrap();
        tx.send(LoadStreamEvent::Chunk {
            points: vec![
                CloudPointGpu::new([0.0, 0.0, 0.0], 0.5, [100, 100, 100, 255], 2),
                CloudPointGpu::new([1.0, 0.0, 0.0], 0.5, [100, 100, 100, 255], 2),
                CloudPointGpu::new([2.0, 0.0, 5.0], 0.5, [0, 200, 0, 255], 5),
            ],
            has_rgb: true,
            has_classifications: true,
        })
        .unwrap();
        app.poll_background_load();
        assert_eq!(app.class_counts[2], 2);
        assert_eq!(app.class_counts[5], 1);
        assert_eq!(app.class_counts[1], 0);
        app.loading = None;
    }

    #[test]
    fn expired_rpc_screenshot_clears_slot() {
        let mut app = test_app(false);
        let (tx, rx) = mpsc::channel();
        app.rpc_screenshot_reply = Some((
            json!(9),
            PathBuf::from("/tmp/pcc_expire_test.png"),
            Instant::now() - Duration::from_secs(12),
            tx,
        ));
        app.expire_stale_rpc_screenshot(Duration::from_secs(10));
        assert!(app.rpc_screenshot_reply.is_none());
        let resp = rx.try_recv().unwrap();
        assert_eq!(resp["error"]["code"], -32000);
    }

    #[test]
    fn edit_rpc_supports_all_five_actions_with_exact_undo_redo() {
        let mut app = test_app(false);
        let o = app.cloud.origin_world;

        // Seed an overlay DXF with one 3-vertex CURB polyline and one 2-vertex MARKING polyline.
        let mut ov = DxfDocument::default();
        let orig_v0 = [o.x + 0.0, o.y + 0.0, o.z + 1.0];
        let orig_v1 = [o.x + 10.0, o.y + 0.0, o.z + 1.5];
        let orig_v2 = [o.x + 20.0, o.y + 0.0, o.z + 2.0];
        ov.add_polyline("CURB", vec![orig_v0, orig_v1, orig_v2], false)
            .unwrap();
        ov.add_polyline(
            "MARKING",
            vec![[o.x, o.y + 5.0, o.z], [o.x + 10.0, o.y + 5.0, o.z]],
            false,
        )
        .unwrap();
        app.overlay_dxf = Some(ov);

        // Mark polyline 0 as active & Rejected so we verify metadata migration across edits + undo/redo.
        let orig_id = app.polyline_id_at(PolylineEditTarget::Overlay, 0).unwrap();
        app.active_feature_id = Some(orig_id.clone());
        app.feature_reviews
            .insert(orig_id.clone(), pcc_core::FeatureReviewStatus::Rejected);

        // 1. move_vertex -> undo -> redo restores exact f64 coordinates, active_feature_id, and review status.
        let moved_v1 = [o.x + 10.25, o.y + 0.75, o.z + 1.625];
        let mv = app
            .handle_control_rpc(
                json!(601),
                "pcc.edit",
                &json!({
                    "action": "move_vertex",
                    "poly_idx": 0,
                    "vertex_idx": 1,
                    "pos": moved_v1
                }),
            )
            .unwrap();
        assert_eq!(mv["result"]["edited"], true);
        assert_eq!(mv["result"]["target"], "overlay");
        assert_eq!(
            app.overlay_dxf.as_ref().unwrap().polylines[0].vertices[1],
            moved_v1
        );

        assert!(app.undo());
        assert_eq!(
            app.overlay_dxf.as_ref().unwrap().polylines[0].vertices[1],
            orig_v1
        );
        assert_eq!(app.active_feature_id.as_deref(), Some(orig_id.as_str()));
        assert!(app.redo());
        assert_eq!(
            app.overlay_dxf.as_ref().unwrap().polylines[0].vertices[1],
            moved_v1
        );

        // 2. split at interior vertex 1 -> two 2-vertex CURB polylines; undo -> redo restores.
        let sp = app
            .handle_control_rpc(
                json!(602),
                "pcc.edit",
                &json!({"action": "split", "poly_idx": 0, "vertex_idx": 1}),
            )
            .unwrap();
        assert_eq!(sp["result"]["first_idx"], 0);
        assert_eq!(sp["result"]["second_idx"], 1);
        assert_eq!(app.overlay_dxf.as_ref().unwrap().polylines.len(), 3);
        let split_id_a = app.polyline_id_at(PolylineEditTarget::Overlay, 0).unwrap();
        assert_eq!(app.active_feature_id.as_deref(), Some(split_id_a.as_str()));
        assert_eq!(
            app.feature_reviews.get(&split_id_a),
            Some(&pcc_core::FeatureReviewStatus::Rejected)
        );
        assert!(app.undo());
        assert_eq!(app.overlay_dxf.as_ref().unwrap().polylines.len(), 2);
        assert!(app.redo());
        assert_eq!(app.overlay_dxf.as_ref().unwrap().polylines.len(), 3);

        // 3. join the two split halves back -> deduplicates seam vertex cleanly.
        let jn = app
            .handle_control_rpc(
                json!(603),
                "pcc.edit",
                &json!({"action": "join", "poly_a": 0, "poly_b": 1}),
            )
            .unwrap();
        assert_eq!(jn["result"]["merged_idx"], 0);
        assert_eq!(app.overlay_dxf.as_ref().unwrap().polylines.len(), 2);
        assert_eq!(
            app.overlay_dxf.as_ref().unwrap().polylines[0].vertices,
            vec![orig_v0, moved_v1, orig_v2]
        );

        // 4. reassign_layer validates R12, updates layer, and preserves Rejected review verdict.
        let bad_lyr = app
            .handle_control_rpc(
                json!(604),
                "pcc.edit",
                &json!({"action": "reassign_layer", "poly_idx": 0, "layer": "BAD LAYER"}),
            )
            .unwrap();
        assert_eq!(bad_lyr["error"]["code"], -32602);

        let rl = app
            .handle_control_rpc(
                json!(605),
                "pcc.edit",
                &json!({"action": "reassign_layer", "poly_idx": 0, "layer": "BREAKLINE"}),
            )
            .unwrap();
        assert_eq!(rl["result"]["layer"], "BREAKLINE");
        assert_eq!(
            app.overlay_dxf.as_ref().unwrap().polylines[0].layer,
            "BREAKLINE"
        );
        let reassigned_id = app.polyline_id_at(PolylineEditTarget::Overlay, 0).unwrap();
        assert_eq!(
            app.active_feature_id.as_deref(),
            Some(reassigned_id.as_str())
        );
        assert_eq!(
            app.feature_reviews.get(&reassigned_id),
            Some(&pcc_core::FeatureReviewStatus::Rejected)
        );

        // 5. delete_vertex removes vertex, and deleting again removes degenerate <2-vertex polyline.
        let dv1 = app
            .handle_control_rpc(
                json!(606),
                "pcc.edit",
                &json!({"action": "delete_vertex", "poly_idx": 0, "vertex_idx": 1}),
            )
            .unwrap();
        assert_eq!(dv1["result"]["removed_polyline"], false);
        assert_eq!(
            app.overlay_dxf.as_ref().unwrap().polylines[0]
                .vertices
                .len(),
            2
        );

        let dv2 = app
            .handle_control_rpc(
                json!(607),
                "pcc.edit",
                &json!({"action": "delete_vertex", "poly_idx": 0, "vertex_idx": 0}),
            )
            .unwrap();
        assert_eq!(dv2["result"]["removed_polyline"], true);
        assert_eq!(app.overlay_dxf.as_ref().unwrap().polylines.len(), 1);
        assert!(app.active_feature_id.is_none());

        // Undo restores the deleted polyline with exact vertices & layer, and redo removes it again.
        assert!(app.undo());
        assert_eq!(app.overlay_dxf.as_ref().unwrap().polylines.len(), 2);
        assert_eq!(
            app.overlay_dxf.as_ref().unwrap().polylines[0].layer,
            "BREAKLINE"
        );
        assert_eq!(
            app.overlay_dxf.as_ref().unwrap().polylines[0].vertices,
            vec![orig_v0, orig_v2]
        );
        assert!(app.redo());
        assert_eq!(app.overlay_dxf.as_ref().unwrap().polylines.len(), 1);

        // Invalid action, u64::MAX split overflow, endpoint split, and cross-layer join return -32602 without pushing undo.
        let undo_before = app.undo_stack.len();
        let bad_act = app
            .handle_control_rpc(json!(608), "pcc.edit", &json!({"action": "warp"}))
            .unwrap();
        assert_eq!(bad_act["error"]["code"], -32602);
        let overflow_split = app
            .handle_control_rpc(
                json!(609),
                "pcc.edit",
                &json!({"action": "split", "poly_idx": 0, "vertex_idx": u64::MAX}),
            )
            .unwrap();
        assert_eq!(overflow_split["error"]["code"], -32602);
        let end_split = app
            .handle_control_rpc(
                json!(610),
                "pcc.edit",
                &json!({"action": "split", "poly_idx": 0, "vertex_idx": 0}),
            )
            .unwrap();
        assert_eq!(end_split["error"]["code"], -32602);
        assert_eq!(app.undo_stack.len(), undo_before);

        // Drafted target edit + undo works independently of overlay_dxf.
        let _ = app
            .handle_control_rpc(
                json!(611),
                "pcc.draft",
                &json!({"layer": "CURB", "vertices": [[o.x, o.y, o.z], [o.x + 5.0, o.y, o.z]]}),
            )
            .unwrap();
        let dr_re = app
            .handle_control_rpc(
                json!(612),
                "pcc.edit",
                &json!({"target": "drafted", "action": "reassign_layer", "poly_idx": 0, "layer": "SHOULDER"}),
            )
            .unwrap();
        assert_eq!(dr_re["result"]["target"], "drafted");
        assert_eq!(app.drafted_polylines[0].layer, "SHOULDER");
        assert!(app.undo());
        assert_eq!(app.drafted_polylines[0].layer, "CURB");

        // Loading a new DXF overlay clears undo/redo so Undo cannot resurrect old overlay polylines.
        let dxf_path =
            std::env::temp_dir().join(format!("pcc_edit_replace_{}.dxf", std::process::id()));
        let mut fresh_doc = DxfDocument::default();
        fresh_doc
            .add_polyline("FENCE", vec![[o.x, o.y, o.z], [o.x + 2.0, o.y, o.z]], false)
            .unwrap();
        fresh_doc.write_dxf(&dxf_path).unwrap();
        let load_res = app
            .handle_control_rpc(
                json!(613),
                "pcc.load_overlay",
                &json!({"dxf_path": dxf_path.to_string_lossy()}),
            )
            .unwrap();
        assert_eq!(load_res["result"]["loaded"], true);
        assert!(!app.undo());
        assert_eq!(
            app.overlay_dxf.as_ref().unwrap().polylines[0].layer,
            "FENCE"
        );
        let _ = std::fs::remove_file(&dxf_path);
    }

    #[test]
    fn rpc_view_practitioner_controls_atomic_and_load_overlay_autoloads_asprs_grid() {
        let mut app = test_app(false);

        // Invalid intensity_range (min >= max, too narrow gap, or f32-rounded equality) must fail atomically.
        let bad = app
            .handle_control_rpc(
                json!(700),
                "pcc.view",
                &json!({"edl": false, "intensity_range": [0.8, 0.2]}),
            )
            .unwrap();
        assert_eq!(bad["error"]["code"], -32602);
        let bad_tiny = app
            .handle_control_rpc(
                json!(7001),
                "pcc.view",
                &json!({"intensity_range": [0.9995, 1.0]}),
            )
            .unwrap();
        assert_eq!(bad_tiny["error"]["code"], -32602);
        let bad_gap = app
            .handle_control_rpc(
                json!(7002),
                "pcc.view",
                &json!({"intensity_range": [0.50, 0.51]}),
            )
            .unwrap();
        assert_eq!(bad_gap["error"]["code"], -32602);
        let bad_conflict = app
            .handle_control_rpc(
                json!(7003),
                "pcc.view",
                &json!({"road_z_slab": true, "sync_3d": false}),
            )
            .unwrap();
        assert_eq!(bad_conflict["error"]["code"], -32602);
        let bad_slice_combo = app
            .handle_control_rpc(
                json!(7004),
                "pcc.view",
                &json!({"slice_enabled": false, "slice_z": [0.0, 1.0]}),
            )
            .unwrap();
        assert_eq!(bad_slice_combo["error"]["code"], -32602);
        assert!(app.edl_enabled);
        assert_eq!(app.intensity_range, [0.0, 1.0]);

        // Valid practitioner settings apply cleanly; slice_z resets stale profile X/Y band and clamps Z.
        app.slice.min[0] = -1.0;
        app.slice.max[0] = 1.0;
        let ok = app
            .handle_control_rpc(
                json!(701),
                "pcc.view",
                &json!({
                    "lens": "intensity",
                    "intensity_range": [0.2, 0.72],
                    "edl": false,
                    "point_size": 3.5,
                    "auto_point_size": false,
                    "slice_z": [-1.0, 2.5],
                }),
            )
            .unwrap();
        assert_eq!(ok["result"]["updated"], true);
        assert_eq!(app.intensity_range, [0.2, 0.72]);
        assert!(!app.edl_enabled);
        assert_eq!(app.point_size, 3.5);
        assert!(!app.auto_point_size);
        assert!(app.slice.enabled);
        assert_eq!(app.slice.min[0], app.cloud.bounds.min_local[0]);
        assert_eq!(app.slice.max[0], app.cloud.bounds.max_local[0]);
        assert!(app.slice.min[2] >= app.cloud.bounds.min_local[2]);
        assert!(app.slice.max[2] <= app.cloud.bounds.max_local[2]);

        // road_z_slab anchors on ground/road elevation even when camera.target.z is up in the canopy.
        app.camera.target.z = app.cloud.bounds.max_local[2];
        let slab = app
            .handle_control_rpc(json!(702), "pcc.view", &json!({"road_z_slab": true}))
            .unwrap();
        assert_eq!(slab["result"]["updated"], true);
        assert!(app.slice.enabled);
        assert!(app.slice.max[2] < app.cloud.bounds.max_local[2] - 1.0);
        // pcc.state surfaces slice bounds and classification flag.
        let st = app
            .handle_control_rpc(json!(7021), "pcc.state", &json!({}))
            .unwrap();
        assert!(st["result"]["slice_min"].is_array());
        assert!(st["result"]["slice_max"].is_array());
        assert!(st["result"]["has_classifications"].is_boolean());
        // road_z_slab: false cleanly disables the slice.
        let slab_off = app
            .handle_control_rpc(json!(7022), "pcc.view", &json!({"road_z_slab": false}))
            .unwrap();
        assert_eq!(slab_off["result"]["updated"], true);
        assert!(!app.slice.enabled);

        // Sibling *-asprs-grid.bin next to dxf_path auto-loads and classifies cloud points.
        let stem = format!("pcc_autoload_{}", std::process::id());
        let dxf_path = std::env::temp_dir().join(format!("{}.dxf", stem));
        let grid_path = std::env::temp_dir().join(format!("{}-asprs-grid.bin", stem));
        let o = app.cloud.origin_world;
        let mut doc = DxfDocument::default();
        doc.add_polyline(
            "MARKING",
            vec![[o.x, o.y, o.z], [o.x + 2.0, o.y, o.z]],
            false,
        )
        .unwrap();
        doc.write_dxf(&dxf_path).unwrap();

        let mut buf = Vec::new();
        buf.extend_from_slice(b"PCCASPR1");
        buf.extend_from_slice(&100.0f32.to_le_bytes()); // huge cell covering demo cloud
        buf.extend_from_slice(&o.x.to_le_bytes());
        buf.extend_from_slice(&o.y.to_le_bytes());
        buf.extend_from_slice(&o.z.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes()); // 1 record
        buf.extend_from_slice(&0i32.to_le_bytes());
        buf.extend_from_slice(&0i32.to_le_bytes());
        buf.extend_from_slice(&0.0f32.to_le_bytes()); // ground_z
        buf.push(11); // Road Surface
        buf.push(5); // High Veg (14 bytes per record)
        std::fs::write(&grid_path, &buf).unwrap();

        app.cloud.has_classifications = false;
        let loaded = app
            .handle_control_rpc(
                json!(703),
                "pcc.load_overlay",
                &json!({"dxf_path": dxf_path.to_string_lossy()}),
            )
            .unwrap();
        assert_eq!(loaded["result"]["loaded"], true);
        assert!(loaded["result"]["asprs_classified"].as_u64().unwrap() > 0);
        assert!(app.cloud.has_classifications);
        assert!(app.class_counts[11] > 0);

        // Atomic load_overlay: valid dxf_path + missing explicit asprs_grid_path must NOT mutate state.
        app.overlay_dxf = None;
        app.undo_stack.push(crate::workspace::UndoSnapshot {
            overlay_polylines: None,
            overlay_points: None,
            overlay_header_comment: None,
            drafted_polylines: Vec::new(),
            added_points: Vec::new(),
            feature_reviews: BTreeMap::new(),
            qa_flags: app.qa_queue.flags.clone(),
            active_feature_id: None,
            fence_undo: None,
            cloud_restore: None,
            cloud_edit_undo: None,
            cloud_geom: None,
            scalar_display_undo: None,
            scalar_field_undo: None,
        });
        let bad_load = app
            .handle_control_rpc(
                json!(704),
                "pcc.load_overlay",
                &json!({
                    "dxf_path": dxf_path.to_string_lossy(),
                    "asprs_grid_path": "/tmp/does-not-exist-pcc-grid.bin"
                }),
            )
            .unwrap();
        assert_eq!(bad_load["error"]["code"], -32000);
        assert!(app.overlay_dxf.is_none());
        assert_eq!(app.undo_stack.len(), 1);

        // Non-string asprs_grid_path returns -32602.
        let bad_type = app
            .handle_control_rpc(
                json!(705),
                "pcc.load_overlay",
                &json!({"asprs_grid_path": 123}),
            )
            .unwrap();
        assert_eq!(bad_type["error"]["code"], -32602);

        // Auto-load is skipped when cloud already has authoritative classifications.
        app.cloud.has_classifications = true;
        let skip_auto = app
            .handle_control_rpc(
                json!(706),
                "pcc.load_overlay",
                &json!({"dxf_path": dxf_path.to_string_lossy()}),
            )
            .unwrap();
        assert_eq!(skip_auto["result"]["loaded"], true);
        assert_eq!(skip_auto["result"]["asprs_classified"], 0);

        let _ = std::fs::remove_file(&dxf_path);
        let _ = std::fs::remove_file(&grid_path);
    }

    #[test]
    fn rpc_view_ortho_colormap_ground_road_noise_and_sor_atomic() {
        let mut app = test_app(false);

        // Atomic validation rejects bad colormap, conflicting ground_road_preset + hidden_classes, and top_ortho + orthographic:false.
        assert_eq!(
            app.handle_control_rpc(
                json!(801),
                "pcc.view",
                &json!({"orthographic": true, "intensity_colormap": "neon"}),
            )
            .unwrap()["error"]["code"],
            -32602
        );
        assert!(!app.camera.orthographic);
        assert_eq!(
            app.handle_control_rpc(
                json!(802),
                "pcc.view",
                &json!({"ground_road_preset": true, "hidden_classes": [5]}),
            )
            .unwrap()["error"]["code"],
            -32602
        );
        assert_eq!(
            app.handle_control_rpc(
                json!(803),
                "pcc.view",
                &json!({"camera": "top_ortho", "orthographic": false}),
            )
            .unwrap()["error"]["code"],
            -32602
        );

        let ok = app
            .handle_control_rpc(
                json!(804),
                "pcc.view",
                &json!({
                    "camera": "top_ortho",
                    "lens": "intensity",
                    "intensity_colormap": "ironbow",
                    "ground_road_preset": true,
                    "hide_noise": true,
                    "sor_filter": true,
                }),
            )
            .unwrap();
        assert_eq!(ok["result"]["updated"], true);
        let st = app
            .handle_control_rpc(json!(805), "pcc.state", &json!({}))
            .unwrap();
        assert_eq!(st["result"]["orthographic"], true);
        assert_eq!(st["result"]["intensity_colormap"], "ironbow");
        assert_eq!(st["result"]["hide_sor_outliers"], true);
        assert_eq!(st["result"]["noise_classes_hidden"], true);
        assert_eq!(st["result"]["class_mask"], (1u32 << 2) | (1u32 << 11));

        // Toggle back off cleanly.
        let off = app
            .handle_control_rpc(
                json!(806),
                "pcc.view",
                &json!({
                    "orthographic": false,
                    "ground_road_preset": false,
                    "hide_noise": false,
                    "sor_filter": false,
                }),
            )
            .unwrap();
        assert_eq!(off["result"]["updated"], true);
        assert!(!app.camera.orthographic);
        assert!(!app.practitioner_fx.hide_sor_outliers);
        assert_eq!(app.class_mask, u32::MAX);

        // RPC pcc.measure snap_from_cloud must skip hidden SOR outliers.
        let o = app.cloud.origin_world;
        let mut outlier = pcc_core::CloudPointGpu::new([0.0, 0.0, 0.0], 0.9, [255, 0, 0, 255], 11);
        outlier.set_sor_outlier(true);
        let inlier = pcc_core::CloudPointGpu::new([0.8, 0.0, 0.0], 0.5, [200, 200, 200, 255], 11);
        app.cloud.points = Arc::new(vec![outlier, inlier]);
        app.practitioner_fx.sor_cloud_key =
            Some(crate::panels::quick_controls::PractitionerFxState::cloud_key(&app.cloud));
        app.practitioner_fx.hide_sor_outliers = true;
        let m_res = app
            .handle_control_rpc(
                json!(807),
                "pcc.measure",
                &json!({
                    "nearest_dxf_from": [o.x, o.y, o.z],
                    "snap_from_cloud": true,
                    "show_in_ui": false,
                }),
            )
            .unwrap();
        let snapped_x = m_res["result"]["from"]["world_xyz"][0].as_f64().unwrap();
        assert!(
            (snapped_x - (o.x + 0.8)).abs() < 1e-3,
            "snap_from_cloud must skip hidden SOR outlier; got x={} vs expected {}",
            snapped_x,
            o.x + 0.8
        );

        // RPC intensity_colormap:"paint" applies UI Paint preset defaults unless explicitly overridden.
        app.intensity_range = [0.0, 1.0];
        app.edl_enabled = true;
        let paint_res = app
            .handle_control_rpc(
                json!(808),
                "pcc.view",
                &json!({"intensity_colormap": "paint"}),
            )
            .unwrap();
        assert_eq!(paint_res["result"]["updated"], true);
        assert_eq!(app.intensity_range, [0.20, 0.72]);
        assert!(!app.edl_enabled);

        let override_res = app
            .handle_control_rpc(
                json!(809),
                "pcc.view",
                &json!({"intensity_colormap": "paint", "intensity_range": [0.1, 0.9], "edl": true}),
            )
            .unwrap();
        assert_eq!(override_res["result"]["updated"], true);
        assert_eq!(app.intensity_range, [0.1, 0.9]);
        assert!(app.edl_enabled);
    }

    #[test]
    fn rpc_profile_section_sets_alignment_baseline_resets_and_validates() {
        let mut app = test_app(false);

        // Query when inactive.
        let q0 = app
            .handle_control_rpc(json!(801), "pcc.profile_section", &json!({}))
            .unwrap();
        assert_eq!(q0["result"]["active"], false);
        assert!(q0["result"]["alignment"].is_null());

        // Set explicit alignment at 135 degrees in local coordinates.
        let set_ok = app
            .handle_control_rpc(
                json!(802),
                "pcc.profile_section",
                &json!({
                    "coord_space": "local",
                    "origin_xy": [2.0, -4.0],
                    "azimuth_deg": 495.0,
                    "station": 6.0,
                    "depth": 3.5,
                    "half_width": 12.0
                }),
            )
            .unwrap();
        assert_eq!(set_ok["result"]["active"], true);
        assert_eq!(set_ok["result"]["coord_space"], "local");
        assert_eq!(set_ok["result"]["alignment"]["azimuth_deg"], 135.0);
        assert_eq!(set_ok["result"]["alignment"]["station"], 6.0);
        assert_eq!(set_ok["result"]["alignment"]["depth"], 3.5);
        assert_eq!(set_ok["result"]["alignment"]["half_width"], 12.0);
        assert!(app.pending_lines_upload.is_some());

        // 2-point baseline sets alignment centered at midpoint and validates coincident / missing p2.
        let two_pt = app
            .handle_control_rpc(
                json!(803),
                "pcc.profile_section",
                &json!({
                    "coord_space": "local",
                    "p1": [0.0, 0.0],
                    "p2": [10.0, 10.0],
                    "depth": 4.0
                }),
            )
            .unwrap();
        assert_eq!(two_pt["result"]["active"], true);
        let az = two_pt["result"]["alignment"]["azimuth_deg"]
            .as_f64()
            .unwrap();
        assert!((az - 45.0).abs() < 1e-3);
        let sta = two_pt["result"]["alignment"]["station"].as_f64().unwrap();
        assert!((sta - (10.0_f64.hypot(10.0) * 0.5)).abs() < 1e-3);

        // Explicit station overrides midpoint default for p1/p2.
        let two_pt_sta = app
            .handle_control_rpc(
                json!(8031),
                "pcc.profile_section",
                &json!({
                    "coord_space": "local",
                    "p1": [0.0, 0.0],
                    "p2": [10.0, 10.0],
                    "station": 2.5,
                    "depth": 4.0
                }),
            )
            .unwrap();
        assert_eq!(two_pt_sta["result"]["alignment"]["station"], 2.5);

        let bad_coinc = app
            .handle_control_rpc(
                json!(804),
                "pcc.profile_section",
                &json!({ "coord_space": "local", "p1": [1.0, 2.0], "p2": [1.0, 2.0] }),
            )
            .unwrap();
        assert_eq!(bad_coinc["error"]["code"], -32602);

        let bad_half = app
            .handle_control_rpc(
                json!(805),
                "pcc.profile_section",
                &json!({ "p1": [0.0, 0.0] }),
            )
            .unwrap();
        assert_eq!(bad_half["error"]["code"], -32602);

        let bad_conflict = app
            .handle_control_rpc(
                json!(806),
                "pcc.profile_section",
                &json!({ "reset": true, "azimuth_deg": 90.0 }),
            )
            .unwrap();
        assert_eq!(bad_conflict["error"]["code"], -32602);

        let bad_space = app
            .handle_control_rpc(
                json!(8061),
                "pcc.profile_section",
                &json!({ "coord_space": "ecef", "origin_xy": [0.0, 0.0] }),
            )
            .unwrap();
        assert_eq!(bad_space["error"]["code"], -32602);

        // Reset restores axis-aligned Station X mode.
        let rst = app
            .handle_control_rpc(json!(807), "pcc.profile_section", &json!({ "reset": true }))
            .unwrap();
        assert_eq!(rst["result"]["active"], false);
        assert_eq!(rst["result"]["reset"], true);
        assert!(app.section.alignment.is_none());
    }

    #[test]
    fn rpc_profile_section_defaults_to_f64_world_coordinates_and_matches_gui_midpoint() {
        let mut app = test_app(false);
        app.cloud.origin_world = glam::DVec3::new(500_000.0, 4_500_000.0, 100.0);
        app.cloud.bounds.min_local = [-20.0, -20.0, 0.0];
        app.cloud.bounds.max_local = [20.0, 20.0, 10.0];
        app.cloud.points = Arc::new(vec![
            CloudPointGpu::new([5.0, 5.0, 2.5], 1.0, [255, 0, 0, 255], 2),
            CloudPointGpu::new([5.0, 6.0, 3.0], 1.0, [0, 255, 0, 255], 2),
        ]);

        // Send State Plane-style f64 world coordinates with default coord_space ("world").
        let resp = app
            .handle_control_rpc(
                json!(901),
                "pcc.profile_section",
                &json!({
                    "origin_xy": [500_005.0, 4_500_005.0],
                    "azimuth_deg": 45.0,
                    "station": 0.0,
                    "depth": 2.0,
                    "half_width": 10.0
                }),
            )
            .unwrap();
        assert_eq!(resp["result"]["active"], true);
        assert_eq!(resp["result"]["coord_space"], "world");
        assert_eq!(
            resp["result"]["origin_xy_world"],
            json!([500_005.0, 4_500_005.0])
        );
        assert_eq!(resp["result"]["origin_xy_local"], json!([5.0, 5.0]));
        assert_eq!(
            resp["result"]["alignment"]["origin_xy"],
            json!([500_005.0, 4_500_005.0])
        );
        assert_eq!(
            resp["result"]["alignment"]["origin_xy_world"],
            json!([500_005.0, 4_500_005.0])
        );
        assert_eq!(
            resp["result"]["alignment"]["origin_xy_local"],
            json!([5.0, 5.0])
        );
        // Active read-only query in world space returns f64 world origin without mutating state.
        let active_q = app
            .handle_control_rpc(
                json!(9011),
                "pcc.profile_section",
                &json!({ "coord_space": "world" }),
            )
            .unwrap();
        assert_eq!(active_q["result"]["active"], true);
        assert_eq!(
            active_q["result"]["origin_xy_world"],
            json!([500_005.0, 4_500_005.0])
        );
        assert_eq!(
            active_q["result"]["alignment"]["origin_xy"],
            json!([500_005.0, 4_500_005.0])
        );
        let align = app.section.alignment.unwrap();
        assert!((align.origin_xy[0] - 5.0).abs() < 1e-4);
        assert!((align.origin_xy[1] - 5.0).abs() < 1e-4);
        let sample = crate::profile::sample_profile_points_with_alignment(
            &app.cloud,
            &app.slice,
            app.profile_center_x,
            app.profile_depth,
            app.profile_sync_3d,
            u32::MAX,
            Some(&align),
            100,
        );
        assert_eq!(sample.points.len(), 2);

        // World 2-point baseline must subtract origin_world in f64 and match GUI 2-point midpoint center_xy().
        let p1_local = [1.25_f32, -3.5_f32];
        let p2_local = [9.25_f32, 4.5_f32];
        let gui_align = app.apply_two_point_pick(p1_local, p2_local).unwrap();
        let gui_center = gui_align.center_xy();

        app.reset_profile_alignment();
        let rpc_two_pt = app
            .handle_control_rpc(
                json!(902),
                "pcc.profile_section",
                &json!({
                    "p1": [500_000.0 + p1_local[0] as f64, 4_500_000.0 + p1_local[1] as f64],
                    "p2": [500_000.0 + p2_local[0] as f64, 4_500_000.0 + p2_local[1] as f64],
                    "depth": app.profile_depth
                }),
            )
            .unwrap();
        assert_eq!(rpc_two_pt["result"]["active"], true);
        assert_eq!(
            rpc_two_pt["result"]["origin_xy_world"],
            json!([
                500_000.0 + p1_local[0] as f64,
                4_500_000.0 + p1_local[1] as f64
            ])
        );
        assert_eq!(
            rpc_two_pt["result"]["alignment"]["origin_xy"],
            json!([
                500_000.0 + p1_local[0] as f64,
                4_500_000.0 + p1_local[1] as f64
            ])
        );
        assert_eq!(
            rpc_two_pt["result"]["origin_xy_local"],
            json!([p1_local[0], p1_local[1]])
        );
        let rpc_center = app.section.alignment.unwrap().center_xy();
        assert!(
            (gui_center[0] - rpc_center[0]).abs() < 1e-4
                && (gui_center[1] - rpc_center[1]).abs() < 1e-4,
            "gui_center={gui_center:?} vs rpc_center={rpc_center:?}"
        );

        // Local-space query returns local origin in alignment.origin_xy while preserving origin_xy_world.
        let local_q = app
            .handle_control_rpc(
                json!(903),
                "pcc.profile_section",
                &json!({ "coord_space": "local" }),
            )
            .unwrap();
        assert_eq!(local_q["result"]["coord_space"], "local");
        assert_eq!(
            local_q["result"]["alignment"]["origin_xy"],
            json!([p1_local[0], p1_local[1]])
        );
        assert_eq!(
            local_q["result"]["origin_xy_world"],
            json!([
                500_000.0 + p1_local[0] as f64,
                4_500_000.0 + p1_local[1] as f64
            ])
        );
    }

    #[test]
    fn rpc_profile_section_read_only_queries_leave_alignment_none() {
        let mut app = test_app(false);
        for (id, params) in [
            (920, json!({ "coord_space": "world" })),
            (921, json!({ "reset": false })),
            (922, Value::Null),
            (923, json!({ "half_width": null })),
        ] {
            let resp = app
                .handle_control_rpc(json!(id), "pcc.profile_section", &params)
                .unwrap();
            assert_eq!(resp["result"]["active"], false, "params={params}");
            assert!(resp["result"]["alignment"].is_null(), "params={params}");
            assert!(app.section.alignment.is_none(), "params={params}");
        }
    }

    #[test]
    fn rpc_profile_section_rejects_p1_p2_combined_with_azimuth_or_origin() {
        let mut app = test_app(false);
        let with_az = app
            .handle_control_rpc(
                json!(910),
                "pcc.profile_section",
                &json!({
                    "coord_space": "local",
                    "p1": [0.0, 0.0],
                    "p2": [10.0, 0.0],
                    "azimuth_deg": 45.0
                }),
            )
            .unwrap();
        assert_eq!(with_az["error"]["code"], -32602);

        let with_origin = app
            .handle_control_rpc(
                json!(911),
                "pcc.profile_section",
                &json!({
                    "coord_space": "local",
                    "p1": [0.0, 0.0],
                    "p2": [10.0, 0.0],
                    "origin_xy": [1.0, 2.0]
                }),
            )
            .unwrap();
        assert_eq!(with_origin["error"]["code"], -32602);

        let with_both = app
            .handle_control_rpc(
                json!(912),
                "pcc.profile_section",
                &json!({
                    "coord_space": "local",
                    "p1": [0.0, 0.0],
                    "p2": [10.0, 0.0],
                    "azimuth_deg": 90.0,
                    "origin_xy": [1.0, 2.0]
                }),
            )
            .unwrap();
        assert_eq!(with_both["error"]["code"], -32602);
    }
}
