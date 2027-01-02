//! Viewpoint CRUD RPC handlers (`pcc.list_viewpoints`, `pcc.add_viewpoint`,
//! `pcc.update_viewpoint`, `pcc.delete_viewpoint`).

use crate::PccApp;
use glam::DVec3;
use pcc_core::{
    parse_vec3_f64, validate_viewpoint, CameraViewpoint, DEFAULT_VIEWPOINT_DURATION_S,
    MAX_VIEWPOINTS,
};
use serde_json::{json, Value};

fn viewpoint_to_json(vp: &CameraViewpoint, origin: DVec3, include_world: bool) -> Value {
    let mut v = json!({
        "id": vp.id,
        "name": vp.name,
        "eye": vp.eye,
        "target": vp.target,
        "up": vp.up,
        "fov_y_deg": vp.fov_y_deg,
        "orthographic": vp.orthographic,
        "duration_s": vp.duration_s,
    });
    if include_world {
        if let Some(m) = v.as_object_mut() {
            m.insert(
                "world_eye".into(),
                json!([
                    origin.x + vp.eye[0] as f64,
                    origin.y + vp.eye[1] as f64,
                    origin.z + vp.eye[2] as f64
                ]),
            );
            m.insert(
                "world_target".into(),
                json!([
                    origin.x + vp.target[0] as f64,
                    origin.y + vp.target[1] as f64,
                    origin.z + vp.target[2] as f64
                ]),
            );
        }
    }
    v
}

fn resolve_viewpoint_index(
    viewpoints: &[CameraViewpoint],
    params: &Value,
) -> Result<usize, String> {
    if let Some(id_str) = params.get("id").and_then(Value::as_str) {
        viewpoints
            .iter()
            .position(|vp| vp.id == id_str)
            .ok_or_else(|| format!("Unknown viewpoint id '{id_str}'"))
    } else if let Some(idx_u64) = params.get("index").and_then(Value::as_u64) {
        let idx = idx_u64 as usize;
        if idx < viewpoints.len() {
            Ok(idx)
        } else {
            Err(format!("Viewpoint index {idx} out of range"))
        }
    } else {
        Err("Provide viewpoint 'id' or 'index'".into())
    }
}

impl PccApp {
    fn viewpoints_list_json(&self, include_world: bool) -> Vec<Value> {
        let o = self.cloud.origin_world;
        self.camera_path
            .viewpoints
            .iter()
            .map(|vp| viewpoint_to_json(vp, o, include_world))
            .collect()
    }

    pub(crate) fn handle_rpc_list_viewpoints(
        &mut self,
        id: Value,
        params: &Value,
    ) -> Option<Value> {
        let include_world = params
            .get("world_coords")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let list = self.viewpoints_list_json(include_world);
        crate::rpc_tiles::rpc_ok(
            &id,
            json!({
                "viewpoints": list,
                "count": self.camera_path.viewpoints.len(),
                "camera_path_playing": self.camera_path.is_playing(),
                "export_running": self.camera_path.export.is_running(),
                "undo_depth": self.undo_stack.len(),
            }),
        )
    }

    pub(crate) fn handle_rpc_add_viewpoint(&mut self, id: Value, params: &Value) -> Option<Value> {
        let ok = |result: Value| crate::rpc_tiles::rpc_ok(&id, result);
        let err = |code: i32, msg: &str| crate::rpc_tiles::rpc_err(&id, code, msg);
        if self.camera_path.viewpoints.len() >= MAX_VIEWPOINTS {
            return err(-32000, "Maximum saved viewpoint limit reached");
        }
        let world_coords = match params.get("world_coords") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => return err(-32602, "Invalid world_coords: expected boolean"),
        };
        let origin_shift = world_coords.then_some(self.cloud.origin_world);
        let eye = match params.get("eye") {
            None | Some(Value::Null) => self.camera.eye().to_array(),
            Some(v) => match parse_vec3_f64(v, "eye", origin_shift) {
                Ok(e) => e,
                Err(m) => return err(-32602, &m),
            },
        };
        let target = match params.get("target") {
            None | Some(Value::Null) => self.camera.target.to_array(),
            Some(v) => match parse_vec3_f64(v, "target", origin_shift) {
                Ok(t) => t,
                Err(m) => return err(-32602, &m),
            },
        };
        let up = match params.get("up") {
            None | Some(Value::Null) => self.camera.up_override.map(|u| u.to_array()),
            Some(v) => match parse_vec3_f64(v, "up", None) {
                Ok(u) => Some(u),
                Err(m) => return err(-32602, &m),
            },
        };
        let fov_y_deg = match params.get("fov_y_deg").or_else(|| params.get("fov_deg")) {
            None | Some(Value::Null) => self.camera.fov_y_deg(),
            Some(v) => match v.as_f64() {
                Some(d) if d.is_finite() => d as f32,
                _ => return err(-32602, "Invalid fov_y_deg: expected finite number"),
            },
        };
        let orthographic = match params.get("orthographic") {
            None | Some(Value::Null) => self.camera.orthographic,
            Some(Value::Bool(b)) => *b,
            Some(_) => return err(-32602, "Invalid orthographic: expected boolean"),
        };
        let duration_s = match params.get("duration_s") {
            None | Some(Value::Null) => DEFAULT_VIEWPOINT_DURATION_S,
            Some(v) => match v.as_f64() {
                Some(d) if d.is_finite() => d,
                _ => return err(-32602, "Invalid duration_s: expected finite number"),
            },
        };
        let default_name = format!("View {}", self.camera_path.viewpoints.len() + 1);
        let name = match params.get("name") {
            None | Some(Value::Null) => default_name,
            Some(Value::String(s)) => s.trim().to_string(),
            Some(_) => return err(-32602, "Invalid name: expected string"),
        };
        let vp_id = self.camera_path.next_viewpoint_id();
        let vp = CameraViewpoint {
            id: vp_id,
            name,
            eye,
            target,
            up,
            fov_y_deg,
            orthographic,
            duration_s,
        };
        if let Err(m) = validate_viewpoint(&vp) {
            return err(-32602, &m);
        }
        let insert_idx = match params.get("index").and_then(Value::as_u64) {
            Some(i) => (i as usize).min(self.camera_path.viewpoints.len()),
            None => self.camera_path.viewpoints.len(),
        };
        let vp_json = viewpoint_to_json(&vp, self.cloud.origin_world, world_coords);
        self.camera_path.viewpoints.insert(insert_idx, vp);
        ok(json!({
            "viewpoint": vp_json,
            "index": insert_idx,
            "count": self.camera_path.viewpoints.len(),
            "viewpoints": self.viewpoints_list_json(world_coords),
            "undo_depth": self.undo_stack.len(),
        }))
    }

    pub(crate) fn handle_rpc_update_viewpoint(
        &mut self,
        id: Value,
        params: &Value,
    ) -> Option<Value> {
        let ok = |result: Value| crate::rpc_tiles::rpc_ok(&id, result);
        let err = |code: i32, msg: &str| crate::rpc_tiles::rpc_err(&id, code, msg);
        let idx = match resolve_viewpoint_index(&self.camera_path.viewpoints, params) {
            Ok(i) => i,
            Err(m) => return err(-32602, &m),
        };
        let world_coords = params
            .get("world_coords")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let origin_shift = world_coords.then_some(self.cloud.origin_world);
        let mut candidate = self.camera_path.viewpoints[idx].clone();

        if params
            .get("capture_current_camera")
            .and_then(Value::as_bool)
            == Some(true)
        {
            candidate.eye = self.camera.eye().to_array();
            candidate.target = self.camera.target.to_array();
            candidate.up = self.camera.up_override.map(|u| u.to_array());
            candidate.fov_y_deg = self.camera.fov_y_deg();
            candidate.orthographic = self.camera.orthographic;
        }
        if let Some(n) = params.get("name").and_then(Value::as_str) {
            candidate.name = n.trim().to_string();
        }
        if let Some(v) = params.get("eye").filter(|v| !v.is_null()) {
            match parse_vec3_f64(v, "eye", origin_shift) {
                Ok(e) => candidate.eye = e,
                Err(m) => return err(-32602, &m),
            }
        }
        if let Some(v) = params.get("target").filter(|v| !v.is_null()) {
            match parse_vec3_f64(v, "target", origin_shift) {
                Ok(t) => candidate.target = t,
                Err(m) => return err(-32602, &m),
            }
        }
        if let Some(v) = params.get("up").filter(|v| !v.is_null()) {
            match parse_vec3_f64(v, "up", None) {
                Ok(u) => candidate.up = Some(u),
                Err(m) => return err(-32602, &m),
            }
        }
        if let Some(v) = params
            .get("fov_y_deg")
            .or_else(|| params.get("fov_deg"))
            .filter(|v| !v.is_null())
        {
            let Some(d) = v.as_f64().filter(|n| n.is_finite()) else {
                return err(-32602, "Invalid fov_y_deg: expected finite number");
            };
            candidate.fov_y_deg = d as f32;
        }
        if let Some(b) = params.get("orthographic").and_then(Value::as_bool) {
            candidate.orthographic = b;
        }
        if let Some(v) = params.get("duration_s").filter(|v| !v.is_null()) {
            let Some(d) = v.as_f64().filter(|n| n.is_finite()) else {
                return err(-32602, "Invalid duration_s: expected finite number");
            };
            candidate.duration_s = d;
        }
        if let Err(m) = validate_viewpoint(&candidate) {
            return err(-32602, &m);
        }

        let len = self.camera_path.viewpoints.len();
        let new_idx = if let Some(to) = params.get("move_to_index").and_then(Value::as_u64) {
            (to as usize).min(len.saturating_sub(1))
        } else if let Some(delta) = params.get("move_delta").and_then(Value::as_i64) {
            (idx as isize + delta as isize).clamp(0, len.saturating_sub(1) as isize) as usize
        } else {
            idx
        };

        let vp_json = viewpoint_to_json(&candidate, self.cloud.origin_world, world_coords);
        self.camera_path.viewpoints.remove(idx);
        self.camera_path.viewpoints.insert(new_idx, candidate);
        ok(json!({
            "viewpoint": vp_json,
            "index": new_idx,
            "count": self.camera_path.viewpoints.len(),
            "viewpoints": self.viewpoints_list_json(world_coords),
            "undo_depth": self.undo_stack.len(),
        }))
    }

    pub(crate) fn handle_rpc_delete_viewpoint(
        &mut self,
        id: Value,
        params: &Value,
    ) -> Option<Value> {
        let ok = |result: Value| crate::rpc_tiles::rpc_ok(&id, result);
        let err = |code: i32, msg: &str| crate::rpc_tiles::rpc_err(&id, code, msg);
        if params.get("clear_all").and_then(Value::as_bool) == Some(true) {
            let deleted_count = self.camera_path.viewpoints.len();
            self.camera_path.viewpoints.clear();
            return ok(json!({
                "deleted_id": Value::Null,
                "deleted_count": deleted_count,
                "count": 0,
                "viewpoints": [],
                "undo_depth": self.undo_stack.len(),
            }));
        }
        let idx = match resolve_viewpoint_index(&self.camera_path.viewpoints, params) {
            Ok(i) => i,
            Err(m) => return err(-32602, &m),
        };
        let removed = self.camera_path.viewpoints.remove(idx);
        ok(json!({
            "deleted_id": removed.id,
            "deleted_count": 1,
            "count": self.camera_path.viewpoints.len(),
            "viewpoints": self.viewpoints_list_json(false),
            "undo_depth": self.undo_stack.len(),
        }))
    }
}
