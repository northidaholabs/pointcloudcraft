use crate::PccApp;
use pcc_core::{
    move_point, move_qa_flag, move_qa_polyline_vertex, reclassify_point, reclassify_qa_flag,
    DxfDocument, DxfPoint3d, DxfPolyline3d, FeatureReviewStatus,
};
use serde_json::{json, Value};
use std::time::Instant;

pub(crate) fn is_point_or_qa_action(action: &str) -> bool {
    matches!(
        action,
        "move_point"
            | "reclassify_point"
            | "move_qa_flag"
            | "reclassify_qa_flag"
            | "move_qa_vertex"
    )
}

fn parse_pt3_array(v: &Value, key: &str) -> std::result::Result<[f64; 3], String> {
    let arr = v
        .get(key)
        .and_then(|x| x.as_array())
        .ok_or_else(|| format!("Invalid params: expected [x, y, z] array '{}'", key))?;
    if arr.len() != 3 {
        return Err(format!("Invalid params: '{}' must have 3 coordinates", key));
    }
    let (Some(x), Some(y), Some(z)) = (arr[0].as_f64(), arr[1].as_f64(), arr[2].as_f64()) else {
        return Err(format!(
            "Invalid params: '{}' coordinates must be numbers",
            key
        ));
    };
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return Err(format!(
            "Invalid params: '{}' coordinates must be finite",
            key
        ));
    }
    Ok([x, y, z])
}

impl PccApp {
    pub(crate) fn reconcile_point_edit_metadata(
        &mut self,
        old_id: &str,
        new_id: String,
    ) -> FeatureReviewStatus {
        let preserved = self
            .feature_reviews
            .remove(old_id)
            .unwrap_or(FeatureReviewStatus::Unreviewed);
        if preserved != FeatureReviewStatus::Unreviewed {
            self.feature_reviews.insert(new_id.clone(), preserved);
        }
        if self.active_feature_id.as_deref() == Some(old_id) {
            self.active_feature_id = Some(new_id);
        }
        preserved
    }

    pub(crate) fn restore_overlay(
        &mut self,
        overlay_polylines: Option<Vec<DxfPolyline3d>>,
        overlay_points: Option<Vec<DxfPoint3d>>,
        overlay_header_comment: Option<String>,
    ) {
        match (overlay_polylines, overlay_points) {
            (None, None) => self.overlay_dxf = None,
            (pls, pts) => {
                let polylines = pls.unwrap_or_default();
                let points = pts.unwrap_or_default();
                if polylines.is_empty() && points.is_empty() {
                    self.overlay_dxf = None;
                } else {
                    self.overlay_dxf = Some(DxfDocument {
                        polylines,
                        points,
                        header_comment: overlay_header_comment,
                    });
                }
            }
        }
    }

    fn resolve_rpc_qa_idx(&self, params: &Value) -> std::result::Result<usize, String> {
        match params.get("flag_id") {
            Some(Value::String(flag_id)) => {
                return self
                    .qa_queue
                    .flags
                    .iter()
                    .position(|f| f.id.eq_ignore_ascii_case(flag_id))
                    .ok_or_else(|| format!("QA flag '{}' not found", flag_id));
            }
            Some(Value::Null) | None => {}
            Some(_) => return Err("Invalid params: 'flag_id' must be a string".into()),
        }
        if let Some(idx) = params.get("flag_idx").and_then(|v| v.as_u64()) {
            return usize::try_from(idx)
                .map_err(|_| "Invalid params: 'flag_idx' exceeds usize range".to_string());
        }
        Err("Invalid params: expected 'flag_id' (string) or 'flag_idx' (integer)".into())
    }

    fn resolve_rpc_local_pos(&self, params: &Value) -> std::result::Result<[f32; 3], String> {
        if params.get("pos_local").is_some() {
            let p = parse_pt3_array(params, "pos_local")?;
            return Ok([p[0] as f32, p[1] as f32, p[2] as f32]);
        }
        if params.get("pos_world").is_some() {
            let w = parse_pt3_array(params, "pos_world")?;
            let o = self.cloud.origin_world;
            return Ok([
                (w[0] - o.x) as f32,
                (w[1] - o.y) as f32,
                (w[2] - o.z) as f32,
            ]);
        }
        Err("Invalid params: expected [x, y, z] 'pos_local' or 'pos_world'".into())
    }

    /// Delegated `pcc.edit` handler for point-asset and QA-flag inline edits.
    pub(crate) fn handle_rpc_point_and_qa_edit(
        &mut self,
        id: Value,
        action: &str,
        params: &Value,
    ) -> Option<Value> {
        let ok = |result: Value| Some(json!({ "jsonrpc": "2.0", "id": id, "result": result }));
        let err = |code: i32, msg: &str| {
            Some(json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": msg } }))
        };

        let parse_point_target = || -> std::result::Result<(bool, &'static str), String> {
            match params.get("target") {
                None | Some(Value::Null) => {
                    if self
                        .overlay_dxf
                        .as_ref()
                        .is_some_and(|d| !d.points.is_empty())
                    {
                        Ok((true, "overlay"))
                    } else {
                        Ok((false, "added"))
                    }
                }
                Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                    "overlay" => Ok((true, "overlay")),
                    "added" => Ok((false, "added")),
                    _ => Err("Invalid target (expected 'overlay' or 'added')".into()),
                },
                Some(_) => Err("Invalid target: expected string".into()),
            }
        };
        let parse_usize = |key: &str| -> std::result::Result<usize, String> {
            let val = params.get(key).and_then(|v| v.as_u64()).ok_or_else(|| {
                format!("Invalid params: expected non-negative integer '{}'", key)
            })?;
            usize::try_from(val)
                .map_err(|_| format!("Invalid params: '{}' exceeds usize range", key))
        };

        match action {
            "move_point" => {
                let (is_ov, target_str) = match parse_point_target() {
                    Ok(v) => v,
                    Err(m) => return err(-32602, &m),
                };
                let point_idx = match parse_usize("point_idx") {
                    Ok(v) => v,
                    Err(m) => return err(-32602, &m),
                };
                let pos = match parse_pt3_array(params, "pos") {
                    Ok(p) => p,
                    Err(m) => return err(-32602, &m),
                };
                let old_id = self.point_id_at(is_ov, point_idx);
                match self.apply_point_edit(is_ov, |doc| move_point(doc, point_idx, pos)) {
                    Ok(()) => {
                        let new_id = self.point_id_at(is_ov, point_idx);
                        let status = match (old_id, new_id.clone()) {
                            (Some(old), Some(new)) => self.reconcile_point_edit_metadata(&old, new),
                            _ => FeatureReviewStatus::Unreviewed,
                        };
                        self.refresh_lines();
                        self.status_msg = format!("Moved point {} ({})", point_idx, target_str);
                        self.agent_toast = Some(("Moved point asset".into(), Instant::now()));
                        ok(json!({
                            "edited": true,
                            "action": "move_point",
                            "target": target_str,
                            "point_idx": point_idx,
                            "pos": pos,
                            "feature_id": new_id,
                            "status": status,
                            "undo_depth": self.undo_stack.len(),
                        }))
                    }
                    Err(e) => err(-32602, &e),
                }
            }
            "reclassify_point" => {
                let (is_ov, target_str) = match parse_point_target() {
                    Ok(v) => v,
                    Err(m) => return err(-32602, &m),
                };
                let point_idx = match parse_usize("point_idx") {
                    Ok(v) => v,
                    Err(m) => return err(-32602, &m),
                };
                let Some(layer) = params
                    .get("layer")
                    .or_else(|| params.get("new_layer"))
                    .and_then(|v| v.as_str())
                else {
                    return err(-32602, "Invalid params: expected string 'layer'");
                };
                let old_id = self.point_id_at(is_ov, point_idx);
                match self.apply_point_edit(is_ov, |doc| reclassify_point(doc, point_idx, layer)) {
                    Ok(()) => {
                        let new_id = self.point_id_at(is_ov, point_idx);
                        let status = match (old_id, new_id.clone()) {
                            (Some(old), Some(new)) => self.reconcile_point_edit_metadata(&old, new),
                            _ => FeatureReviewStatus::Unreviewed,
                        };
                        self.refresh_lines();
                        self.status_msg =
                            format!("Reclassified point {} to {}", point_idx, layer);
                        self.agent_toast =
                            Some((format!("Reclassified to {}", layer), Instant::now()));
                        ok(json!({
                            "edited": true,
                            "action": "reclassify_point",
                            "target": target_str,
                            "point_idx": point_idx,
                            "layer": layer,
                            "feature_id": new_id,
                            "status": status,
                            "undo_depth": self.undo_stack.len(),
                        }))
                    }
                    Err(e) => err(-32602, &e),
                }
            }
            "move_qa_flag" => {
                let flag_idx = match self.resolve_rpc_qa_idx(params) {
                    Ok(v) => v,
                    Err(m) => return err(-32602, &m),
                };
                let pos_local = match self.resolve_rpc_local_pos(params) {
                    Ok(p) => p,
                    Err(m) => return err(-32602, &m),
                };
                let mut preview = self.qa_queue.clone();
                if let Err(e) = move_qa_flag(&mut preview, flag_idx, pos_local) {
                    return err(-32602, &e.to_string());
                }
                self.push_undo_snapshot();
                self.qa_queue = preview;
                self.refresh_lines();
                let fid = self.qa_queue.flags[flag_idx].id.clone();
                self.status_msg = format!("Moved QA flag {}", fid);
                self.agent_toast = Some((format!("Moved {}", fid), Instant::now()));
                ok(json!({
                    "edited": true,
                    "action": "move_qa_flag",
                    "flag_id": fid,
                    "flag_idx": flag_idx,
                    "pos_local": self.qa_queue.flags[flag_idx].pos_local,
                    "undo_depth": self.undo_stack.len(),
                }))
            }
            "reclassify_qa_flag" => {
                let flag_idx = match self.resolve_rpc_qa_idx(params) {
                    Ok(v) => v,
                    Err(m) => return err(-32602, &m),
                };
                let Some(layer) = params
                    .get("layer")
                    .or_else(|| params.get("new_layer"))
                    .and_then(|v| v.as_str())
                else {
                    return err(-32602, "Invalid params: expected string 'layer'");
                };
                let mut preview = self.qa_queue.clone();
                if let Err(e) = reclassify_qa_flag(&mut preview, flag_idx, layer) {
                    return err(-32602, &e.to_string());
                }
                self.push_undo_snapshot();
                self.qa_queue = preview;
                self.refresh_lines();
                let fid = self.qa_queue.flags[flag_idx].id.clone();
                self.status_msg = format!("Reclassified QA flag {} to {}", fid, layer);
                self.agent_toast = Some((format!("Reclassified {} -> {}", fid, layer), Instant::now()));
                ok(json!({
                    "edited": true,
                    "action": "reclassify_qa_flag",
                    "flag_id": fid,
                    "flag_idx": flag_idx,
                    "layer": self.qa_queue.flags[flag_idx].layer,
                    "reason": self.qa_queue.flags[flag_idx].reason,
                    "undo_depth": self.undo_stack.len(),
                }))
            }
            "move_qa_vertex" => {
                let flag_idx = match self.resolve_rpc_qa_idx(params) {
                    Ok(v) => v,
                    Err(m) => return err(-32602, &m),
                };
                let vertex_idx = match parse_usize("vertex_idx") {
                    Ok(v) => v,
                    Err(m) => return err(-32602, &m),
                };
                let pos_local = match self.resolve_rpc_local_pos(params) {
                    Ok(p) => p,
                    Err(m) => return err(-32602, &m),
                };
                let mut preview = self.qa_queue.clone();
                if let Err(e) =
                    move_qa_polyline_vertex(&mut preview, flag_idx, vertex_idx, pos_local)
                {
                    return err(-32602, &e.to_string());
                }
                self.push_undo_snapshot();
                self.qa_queue = preview;
                self.refresh_lines();
                let fid = self.qa_queue.flags[flag_idx].id.clone();
                self.status_msg = format!("Moved vertex {} on {}", vertex_idx, fid);
                self.agent_toast = Some((format!("Edited {} vertex", fid), Instant::now()));
                ok(json!({
                    "edited": true,
                    "action": "move_qa_vertex",
                    "flag_id": fid,
                    "flag_idx": flag_idx,
                    "vertex_idx": vertex_idx,
                    "vertex_pos_local": pos_local,
                    "pos_local": self.qa_queue.flags[flag_idx].pos_local,
                    "undo_depth": self.undo_stack.len(),
                }))
            }
            _ => err(
                -32602,
                "Invalid action (expected move_vertex|delete_vertex|split|join|reassign_layer|move_point|reclassify_point|move_qa_flag|reclassify_qa_flag|move_qa_vertex)",
            ),
        }
    }
}
