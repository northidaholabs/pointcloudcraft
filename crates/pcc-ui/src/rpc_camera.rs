//! Automation RPCs for arbitrary look-at camera positioning (`pcc.set_camera`) and
//! in-session camera station sequence playback (`pcc.play_camera_path`).
//!
//! Neither command resets the workspace, cloud, QA queue, or undo/redo stacks.

use crate::PccApp;
use eframe::egui;
use glam::{DVec3, Vec3};
use pcc_render::OrbitCamera;
use serde_json::{json, Value};
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone)]
pub(crate) struct CameraKeyframe {
    pub(crate) t: f64,
    pub(crate) eye: [f32; 3],
    pub(crate) target: [f32; 3],
    pub(crate) up: Option<[f32; 3]>,
    pub(crate) fov_y_deg: Option<f32>,
    pub(crate) orthographic: Option<bool>,
    pub(crate) label: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct CameraPathState {
    pub(crate) keyframes: Vec<CameraKeyframe>,
    pub(crate) playing: bool,
    pub(crate) completed: bool,
    pub(crate) interpolate: bool,
    pub(crate) loop_playback: bool,
    pub(crate) speed: f64,
    pub(crate) started_at: Option<Instant>,
    pub(crate) elapsed_s: f64,
    pub(crate) current_index: usize,
    pub(crate) applied_count: usize,
}

impl CameraPathState {
    pub(crate) fn is_playing(&self) -> bool {
        self.playing
    }

    pub(crate) fn duration_s(&self) -> f64 {
        self.keyframes.last().map(|k| k.t).unwrap_or(0.0)
    }

    pub(crate) fn stop(&mut self) {
        self.playing = false;
        self.started_at = None;
    }

    pub(crate) fn start(
        &mut self,
        keyframes: Vec<CameraKeyframe>,
        interpolate: bool,
        loop_playback: bool,
        speed: f64,
    ) {
        self.keyframes = keyframes;
        self.playing = true;
        self.completed = false;
        self.interpolate = interpolate;
        self.loop_playback = loop_playback;
        self.speed = speed;
        self.started_at = Some(Instant::now());
        self.elapsed_s = 0.0;
        self.current_index = 0;
        self.applied_count = 0;
    }

    /// Sample the camera keyframe at `elapsed_s`.
    /// Returns `(keyframe_index, keyframe, finished)`.
    pub(crate) fn sample_at(&self, elapsed_s: f64) -> Option<(usize, CameraKeyframe, bool)> {
        if self.keyframes.is_empty() {
            return None;
        }
        let duration = self.duration_s();
        let (t_eff, finished) = if self.keyframes.len() == 1 {
            (0.0, !self.loop_playback && elapsed_s >= duration)
        } else if self.loop_playback && duration > 0.0 {
            (elapsed_s.rem_euclid(duration), false)
        } else if elapsed_s >= duration {
            (duration, true)
        } else {
            (elapsed_s.max(0.0), false)
        };

        let mut idx = 0usize;
        for (i, kf) in self.keyframes.iter().enumerate() {
            if kf.t <= t_eff + 1e-9 {
                idx = i;
            } else {
                break;
            }
        }
        if !self.interpolate || idx + 1 >= self.keyframes.len() {
            return Some((idx, self.keyframes[idx].clone(), finished));
        }

        let k0 = &self.keyframes[idx];
        let k1 = &self.keyframes[idx + 1];
        let span = k1.t - k0.t;
        if span <= 1e-9 {
            return Some((idx, k0.clone(), finished));
        }
        let alpha = ((t_eff - k0.t) / span).clamp(0.0, 1.0) as f32;
        let lerp3 = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
            [
                a[0] + (b[0] - a[0]) * alpha,
                a[1] + (b[1] - a[1]) * alpha,
                a[2] + (b[2] - a[2]) * alpha,
            ]
        };
        let eye = lerp3(k0.eye, k1.eye);
        let target = lerp3(k0.target, k1.target);
        let up = match (k0.up, k1.up) {
            (Some(u0), Some(u1)) => {
                let u = Vec3::from_array(lerp3(u0, u1));
                let forward =
                    (Vec3::from_array(target) - Vec3::from_array(eye)).normalize_or_zero();
                if u.length() > 1e-5 && forward.cross(u.normalize()).length() > 1e-4 {
                    Some(u.normalize().to_array())
                } else {
                    k0.up
                }
            }
            (Some(u0), None) => Some(u0),
            (None, Some(u1)) => Some(u1),
            (None, None) => None,
        };
        let fov_y_deg = match (k0.fov_y_deg, k1.fov_y_deg) {
            (Some(f0), Some(f1)) => Some(f0 + (f1 - f0) * alpha),
            (Some(f0), None) => Some(f0),
            (None, Some(f1)) => Some(f1),
            (None, None) => None,
        };
        let kf = CameraKeyframe {
            t: t_eff,
            eye,
            target,
            up,
            fov_y_deg,
            orthographic: k0.orthographic.or(k1.orthographic),
            label: k0.label.clone(),
        };
        Some((idx, kf, finished))
    }

    fn status_json(&self, undo_depth: usize) -> Value {
        json!({
            "playing": self.playing,
            "completed": self.completed,
            "keyframe_count": self.keyframes.len(),
            "current_index": self.current_index,
            "applied_count": self.applied_count,
            "elapsed_s": self.elapsed_s,
            "duration_s": self.duration_s(),
            "interpolate": self.interpolate,
            "loop": self.loop_playback,
            "speed": self.speed,
            "undo_depth": undo_depth,
        })
    }
}

fn parse_vec3_f64(val: &Value, key: &str, origin_shift: Option<DVec3>) -> Result<[f32; 3], String> {
    let arr = val
        .as_array()
        .filter(|a| a.len() == 3)
        .ok_or_else(|| format!("Invalid '{key}': expected [x, y, z] array"))?;
    let mut out = [0.0f32; 3];
    for (i, item) in arr.iter().enumerate() {
        let raw = item
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("Invalid '{key}': coordinates must be finite numbers"))?;
        let shifted = match origin_shift {
            Some(o) => raw - o[i],
            None => raw,
        };
        let f = shifted as f32;
        if !f.is_finite() {
            return Err(format!("Invalid '{key}': coordinate overflowed f32"));
        }
        out[i] = f;
    }
    Ok(out)
}

fn parse_keyframe_obj(
    val: &Value,
    idx: usize,
    origin_shift: Option<DVec3>,
) -> Result<CameraKeyframe, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| format!("Invalid keyframe {idx}: expected JSON object"))?;
    let t = obj
        .get("t")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .ok_or_else(|| format!("Invalid keyframe {idx}: expected non-negative finite 't'"))?;
    let eye_val = obj
        .get("eye")
        .ok_or_else(|| format!("Invalid keyframe {idx}: missing 'eye'"))?;
    let target_val = obj
        .get("target")
        .ok_or_else(|| format!("Invalid keyframe {idx}: missing 'target'"))?;
    let eye = parse_vec3_f64(eye_val, "eye", origin_shift)?;
    let target = parse_vec3_f64(target_val, "target", origin_shift)?;
    let up = match obj.get("up") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_vec3_f64(v, "up", None)?),
    };
    let fov_y_deg = match obj.get("fov_y_deg").or_else(|| obj.get("fov_deg")) {
        None | Some(Value::Null) => None,
        Some(v) => {
            let deg = v
                .as_f64()
                .filter(|d| d.is_finite() && (1.0..=170.0).contains(d))
                .ok_or_else(|| {
                    format!("Invalid keyframe {idx}: 'fov_y_deg' must be in 1.0..=170.0")
                })?;
            Some(deg as f32)
        }
    };
    let orthographic = match obj.get("orthographic") {
        None | Some(Value::Null) => None,
        Some(Value::Bool(b)) => Some(*b),
        Some(_) => {
            return Err(format!(
                "Invalid keyframe {idx}: 'orthographic' must be boolean"
            ));
        }
    };
    let label = match obj.get("label") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => return Err(format!("Invalid keyframe {idx}: 'label' must be string")),
    };
    Ok(CameraKeyframe {
        t,
        eye,
        target,
        up,
        fov_y_deg,
        orthographic,
        label,
    })
}

fn validate_keyframes(kfs: &[CameraKeyframe], base_cam: &OrbitCamera) -> Result<(), String> {
    if kfs.is_empty() {
        return Err("camera path must contain at least one keyframe".into());
    }
    let mut prev_t = -1.0f64;
    let mut scratch = base_cam.clone();
    for (i, kf) in kfs.iter().enumerate() {
        if !kf.t.is_finite() || kf.t < 0.0 {
            return Err(format!("keyframe {i}: timestamp 't' must be >= 0"));
        }
        if kf.t < prev_t {
            return Err(format!("keyframe {i}: timestamps must be non-decreasing"));
        }
        prev_t = kf.t;
        scratch
            .set_look_at(kf.eye, kf.target, kf.up, kf.fov_y_deg, kf.orthographic)
            .map_err(|e| format!("keyframe {i}: {e}"))?;
    }
    Ok(())
}

/// Parse a camera schedule from either a JSON array of keyframes or whitespace-delimited lines:
/// `<t_sec> <ex> <ey> <ez> <tx> <ty> <tz> <ux> <uy> <uz> <fov_deg> [phase] [station_id]`.
pub(crate) fn parse_schedule_text(
    text: &str,
    origin_shift: Option<DVec3>,
) -> Result<Vec<CameraKeyframe>, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("schedule is empty".into());
    }
    if trimmed.starts_with('[') {
        let arr: Value =
            serde_json::from_str(trimmed).map_err(|e| format!("Invalid schedule JSON: {e}"))?;
        let items = arr
            .as_array()
            .ok_or_else(|| "Schedule JSON must be an array of keyframes".to_string())?;
        let mut out = Vec::with_capacity(items.len());
        for (i, item) in items.iter().enumerate() {
            out.push(parse_keyframe_obj(item, i, origin_shift)?);
        }
        return Ok(out);
    }

    let mut out = Vec::new();
    for (line_no, raw) in trimmed.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 11 {
            return Err(format!(
                "schedule line {}: expected at least 11 columns",
                line_no + 1
            ));
        }
        let parse_num = |col: usize| -> Result<f64, String> {
            cols[col]
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| {
                    format!(
                        "schedule line {}: invalid number in col {}",
                        line_no + 1,
                        col + 1
                    )
                })
        };
        let t = parse_num(0)?;
        let shift = origin_shift.unwrap_or(DVec3::ZERO);
        let eye = [
            (parse_num(1)? - shift.x) as f32,
            (parse_num(2)? - shift.y) as f32,
            (parse_num(3)? - shift.z) as f32,
        ];
        let target = [
            (parse_num(4)? - shift.x) as f32,
            (parse_num(5)? - shift.y) as f32,
            (parse_num(6)? - shift.z) as f32,
        ];
        let up = [
            parse_num(7)? as f32,
            parse_num(8)? as f32,
            parse_num(9)? as f32,
        ];
        let fov = parse_num(10)?;
        if !(1.0..=170.0).contains(&fov) {
            return Err(format!(
                "schedule line {}: fov_deg must be in 1.0..=170.0",
                line_no + 1
            ));
        }
        let label = (cols.len() >= 12).then(|| cols[11..].join(" "));
        out.push(CameraKeyframe {
            t,
            eye,
            target,
            up: Some(up),
            fov_y_deg: Some(fov as f32),
            orthographic: None,
            label,
        });
    }
    if out.is_empty() {
        return Err("schedule contains no keyframe rows".into());
    }
    Ok(out)
}

fn apply_keyframe(cam: &mut OrbitCamera, kf: &CameraKeyframe) {
    if let Err(err) = cam.set_look_at(kf.eye, kf.target, kf.up, kf.fov_y_deg, kf.orthographic) {
        eprintln!("pcc: skipped invalid camera keyframe: {err}");
    }
}

impl PccApp {
    pub(crate) fn camera_state_json(&self) -> Value {
        json!({
            "eye": self.camera.eye().to_array(),
            "target": self.camera.target.to_array(),
            "up": self.camera.up().to_array(),
            "fov_y_deg": self.camera.fov_y_deg(),
            "orthographic": self.camera.orthographic,
            "distance": self.camera.distance,
            "yaw": self.camera.yaw,
            "pitch": self.camera.pitch,
        })
    }

    pub(crate) fn extend_state_with_camera(&self, m: &mut serde_json::Map<String, Value>) {
        m.insert("camera".into(), self.camera_state_json());
        m.insert(
            "camera_path_playing".into(),
            json!(self.camera_path.is_playing()),
        );
    }

    pub(crate) fn handle_rpc_set_camera(&mut self, id: Value, params: &Value) -> Option<Value> {
        let ok = |result: Value| crate::rpc_tiles::rpc_ok(&id, result);
        let err = |code: i32, msg: &str| crate::rpc_tiles::rpc_err(&id, code, msg);

        let world_coords = match params.get("world_coords") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => return err(-32602, "Invalid world_coords: expected boolean"),
        };
        let origin_shift = world_coords.then_some(self.cloud.origin_world);

        let parsed_eye = match params.get("eye") {
            None | Some(Value::Null) => None,
            Some(v) => match parse_vec3_f64(v, "eye", origin_shift) {
                Ok(e) => Some(e),
                Err(m) => return err(-32602, &m),
            },
        };
        let parsed_target = match params.get("target") {
            None | Some(Value::Null) => None,
            Some(v) => match parse_vec3_f64(v, "target", origin_shift) {
                Ok(t) => Some(t),
                Err(m) => return err(-32602, &m),
            },
        };
        let parsed_up = match params.get("up") {
            None | Some(Value::Null) => None,
            Some(v) => match parse_vec3_f64(v, "up", None) {
                Ok(u) => Some(u),
                Err(m) => return err(-32602, &m),
            },
        };
        let parsed_fov = match params.get("fov_y_deg").or_else(|| params.get("fov_deg")) {
            None | Some(Value::Null) => None,
            Some(v) => match v.as_f64() {
                Some(deg) if deg.is_finite() && (1.0..=170.0).contains(&deg) => Some(deg as f32),
                _ => {
                    return err(
                        -32602,
                        "Invalid fov_y_deg: expected finite number in 1.0..=170.0",
                    );
                }
            },
        };
        let parsed_ortho = match params.get("orthographic") {
            None | Some(Value::Null) => None,
            Some(Value::Bool(b)) => Some(*b),
            Some(_) => return err(-32602, "Invalid orthographic: expected boolean"),
        };
        let parse_opt_f32 = |key: &str| -> Result<Option<f32>, String> {
            match params.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(v) => v
                    .as_f64()
                    .filter(|d| d.is_finite())
                    .map(|d| Some(d as f32))
                    .ok_or_else(|| format!("Invalid '{key}': expected finite number")),
            }
        };
        let parsed_distance = match parse_opt_f32("distance") {
            Ok(Some(d)) if d <= 1e-4 => {
                return err(-32602, "Invalid 'distance': must be greater than 1e-4");
            }
            Ok(v) => v,
            Err(m) => return err(-32602, &m),
        };
        let parsed_yaw = match parse_opt_f32("yaw") {
            Ok(v) => v,
            Err(m) => return err(-32602, &m),
        };
        let parsed_pitch = match parse_opt_f32("pitch") {
            Ok(Some(p))
                if !(-std::f32::consts::FRAC_PI_2..=std::f32::consts::FRAC_PI_2).contains(&p) =>
            {
                return err(-32602, "Invalid 'pitch': must be in [-pi/2, pi/2]");
            }
            Ok(v) => v,
            Err(m) => return err(-32602, &m),
        };

        if parsed_eye.is_none()
            && parsed_target.is_none()
            && parsed_up.is_none()
            && parsed_fov.is_none()
            && parsed_ortho.is_none()
            && parsed_distance.is_none()
            && parsed_yaw.is_none()
            && parsed_pitch.is_none()
        {
            return err(
                -32602,
                "Invalid params: provide eye, target, up, fov_y_deg, orthographic, distance, yaw, or pitch",
            );
        }

        let mut candidate = self.camera.clone();
        if let Some(eye) = parsed_eye {
            let target = parsed_target.unwrap_or_else(|| candidate.target.to_array());
            let up = parsed_up.or_else(|| candidate.up_override.map(|u| u.to_array()));
            if let Err(m) = candidate.set_look_at(eye, target, up, parsed_fov, parsed_ortho) {
                return err(-32602, &m);
            }
        } else {
            if let Some(t) = parsed_target {
                candidate.target = Vec3::from_array(t);
            }
            if let Some(d) = parsed_distance {
                candidate.distance = d;
            }
            if let Some(y) = parsed_yaw {
                candidate.yaw = y;
            }
            if let Some(p) = parsed_pitch {
                candidate.pitch = p;
            }
            if parsed_up.is_some() {
                let eye = candidate.eye().to_array();
                let target = candidate.target.to_array();
                if let Err(m) =
                    candidate.set_look_at(eye, target, parsed_up, parsed_fov, parsed_ortho)
                {
                    return err(-32602, &m);
                }
            } else {
                if let Some(deg) = parsed_fov {
                    candidate.fov_y_rad = deg.to_radians();
                }
                if let Some(ortho) = parsed_ortho {
                    candidate.orthographic = ortho;
                }
            }
        }

        self.camera_path.stop();
        self.camera = candidate;
        let mut out = self.camera_state_json();
        if let Some(m) = out.as_object_mut() {
            m.insert("updated".into(), json!(true));
            m.insert("undo_depth".into(), json!(self.undo_stack.len()));
        }
        ok(out)
    }

    pub(crate) fn handle_rpc_play_camera_path(
        &mut self,
        id: Value,
        params: &Value,
    ) -> Option<Value> {
        let ok = |result: Value| crate::rpc_tiles::rpc_ok(&id, result);
        let err = |code: i32, msg: &str| crate::rpc_tiles::rpc_err(&id, code, msg);

        let has_path_input = params.get("keyframes").is_some_and(|v| !v.is_null())
            || params.get("stations").is_some_and(|v| !v.is_null())
            || params.get("schedule_path").is_some_and(|v| !v.is_null());

        let action = match params.get("action") {
            None | Some(Value::Null) => {
                if has_path_input {
                    "play"
                } else {
                    "status"
                }
            }
            Some(Value::String(s)) => s.trim(),
            Some(_) => return err(-32602, "Invalid action: expected string"),
        };

        if action.eq_ignore_ascii_case("status") {
            return ok(self.camera_path.status_json(self.undo_stack.len()));
        }
        if action.eq_ignore_ascii_case("stop") {
            self.camera_path.stop();
            return ok(self.camera_path.status_json(self.undo_stack.len()));
        }
        if !action.eq_ignore_ascii_case("play") {
            return err(-32602, "Invalid action (expected play|stop|status)");
        }

        let interpolate = match params.get("interpolate") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => return err(-32602, "Invalid interpolate: expected boolean"),
        };
        let loop_playback = match params.get("loop") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => return err(-32602, "Invalid loop: expected boolean"),
        };
        let speed = match params.get("speed") {
            None | Some(Value::Null) => 1.0,
            Some(v) => match v.as_f64() {
                Some(s) if s.is_finite() && s > 0.0 => s,
                _ => return err(-32602, "Invalid speed: expected finite number > 0"),
            },
        };
        let world_coords = match params.get("world_coords") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => return err(-32602, "Invalid world_coords: expected boolean"),
        };
        let origin_shift = world_coords.then_some(self.cloud.origin_world);

        let inline_val = params.get("keyframes").or_else(|| params.get("stations"));
        let sched_val = params.get("schedule_path");
        if inline_val.is_some_and(|v| !v.is_null()) && sched_val.is_some_and(|v| !v.is_null()) {
            return err(
                -32602,
                "Conflicting params: provide either keyframes/stations or schedule_path",
            );
        }

        let keyframes = if let Some(arr_val) = inline_val.filter(|v| !v.is_null()) {
            let Some(items) = arr_val.as_array() else {
                return err(-32602, "Invalid keyframes: expected array");
            };
            let mut parsed = Vec::with_capacity(items.len());
            for (i, item) in items.iter().enumerate() {
                match parse_keyframe_obj(item, i, origin_shift) {
                    Ok(kf) => parsed.push(kf),
                    Err(m) => return err(-32602, &m),
                }
            }
            parsed
        } else if let Some(p_val) = sched_val.filter(|v| !v.is_null()) {
            let Some(path_str) = p_val.as_str() else {
                return err(-32602, "Invalid schedule_path: expected string");
            };
            let text = match std::fs::read_to_string(Path::new(path_str)) {
                Ok(t) => t,
                Err(e) => return err(-32000, &format!("Failed to read schedule_path: {e}")),
            };
            match parse_schedule_text(&text, origin_shift) {
                Ok(parsed) => parsed,
                Err(m) => return err(-32602, &m),
            }
        } else {
            return err(
                -32602,
                "Invalid params: action='play' requires keyframes, stations, or schedule_path",
            );
        };

        if let Err(m) = validate_keyframes(&keyframes, &self.camera) {
            return err(-32602, &m);
        }

        self.camera_path
            .start(keyframes, interpolate, loop_playback, speed);
        if let Some((idx, kf, finished)) = self.camera_path.sample_at(0.0) {
            apply_keyframe(&mut self.camera, &kf);
            self.camera_path.current_index = idx;
            self.camera_path.applied_count = 1;
            if finished {
                self.camera_path.playing = false;
                self.camera_path.completed = true;
            }
        }
        ok(self.camera_path.status_json(self.undo_stack.len()))
    }

    pub(crate) fn poll_camera_path(&mut self, ctx: &egui::Context) {
        if !self.camera_path.playing {
            return;
        }
        let elapsed = self
            .camera_path
            .started_at
            .map(|t| t.elapsed().as_secs_f64() * self.camera_path.speed)
            .unwrap_or(0.0);
        self.camera_path.elapsed_s = elapsed;
        if let Some((idx, kf, finished)) = self.camera_path.sample_at(elapsed) {
            apply_keyframe(&mut self.camera, &kf);
            self.camera_path.current_index = idx;
            self.camera_path.applied_count += 1;
            if finished {
                self.camera_path.playing = false;
                self.camera_path.completed = true;
            } else {
                ctx.request_repaint();
            }
        } else {
            self.camera_path.playing = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;

    #[test]
    fn set_camera_preserves_session_undo_and_supports_world_coords() {
        let mut app = test_app(false);
        let cloud_id = app.cloud.id;
        app.cloud.origin_world = DVec3::new(1000.0, 2000.0, 50.0);
        app.push_undo_snapshot();
        app.drafted_polylines.push(pcc_core::DxfPolyline3d {
            layer: "CURB".into(),
            vertices: vec![[1000.0, 2000.0, 50.0], [1005.0, 2000.0, 50.0]],
            closed: false,
        });
        let undo_before = app.undo_stack.len();
        let draft_before = app.drafted_polylines.len();
        let qa_before = app.qa_queue.flags.len();

        let resp = app
            .handle_control_rpc(
                json!(1),
                "pcc.set_camera",
                &json!({
                    "eye": [1015.0, 1970.0, 75.0],
                    "target": [1000.0, 2000.0, 55.0],
                    "up": [0.1, 0.0, 1.0],
                    "fov_y_deg": 42.5,
                    "orthographic": false,
                    "world_coords": true
                }),
            )
            .expect("rpc reply");
        assert_eq!(resp["result"]["updated"], true);
        assert_eq!(resp["result"]["undo_depth"], undo_before);
        assert!((app.camera.eye() - Vec3::new(15.0, -30.0, 25.0)).length() < 1e-3);
        assert!((app.camera.target - Vec3::new(0.0, 0.0, 5.0)).length() < 1e-4);
        assert!((app.camera.fov_y_deg() - 42.5).abs() < 1e-3);
        assert_eq!(app.cloud.id, cloud_id);
        assert_eq!(app.undo_stack.len(), undo_before);
        assert_eq!(app.drafted_polylines.len(), draft_before);
        assert_eq!(app.qa_queue.flags.len(), qa_before);

        // Invalid call must reject atomically without mutating camera.
        let prev_eye = app.camera.eye();
        let bad = app
            .handle_control_rpc(
                json!(2),
                "pcc.set_camera",
                &json!({ "eye": [0.0, 0.0, 0.0], "target": [0.0, 0.0, 0.0] }),
            )
            .expect("bad reply");
        assert_eq!(bad["error"]["code"], -32602);
        assert!((app.camera.eye() - prev_eye).length() < 1e-5);
    }

    #[test]
    fn play_camera_path_supports_inline_and_schedule_file_without_resetting_undo() {
        let mut app = test_app(false);
        app.push_undo_snapshot();
        let undo_before = app.undo_stack.len();

        let resp = app
            .handle_control_rpc(
                json!(10),
                "pcc.play_camera_path",
                &json!({
                    "interpolate": true,
                    "keyframes": [
                        { "t": 0.0, "eye": [10.0, -20.0, 10.0], "target": [0.0, 0.0, 0.0], "fov_y_deg": 50.0 },
                        { "t": 2.0, "eye": [30.0, -20.0, 20.0], "target": [0.0, 0.0, 0.0], "fov_y_deg": 60.0 }
                    ]
                }),
            )
            .expect("play reply");
        assert_eq!(resp["result"]["playing"], true);
        assert_eq!(resp["result"]["keyframe_count"], 2);
        assert_eq!(resp["result"]["undo_depth"], undo_before);
        assert_eq!(app.undo_stack.len(), undo_before);
        assert!((app.camera.eye() - Vec3::new(10.0, -20.0, 10.0)).length() < 1e-3);

        let (_idx, mid, fin) = app.camera_path.sample_at(1.0).expect("mid sample");
        assert!(!fin);
        assert!((Vec3::from_array(mid.eye) - Vec3::new(20.0, -20.0, 15.0)).length() < 1e-3);
        assert!((mid.fov_y_deg.expect("mid fov") - 55.0).abs() < 1e-3);

        let (_idx_end, _end, fin_end) = app.camera_path.sample_at(2.5).expect("end sample");
        assert!(fin_end);

        let stop = app
            .handle_control_rpc(
                json!(11),
                "pcc.play_camera_path",
                &json!({ "action": "stop" }),
            )
            .expect("stop reply");
        assert_eq!(stop["result"]["playing"], false);

        // Whitespace schedule file matching the matched-station benchmark format.
        let path = std::env::temp_dir().join(format!("pcc_cam_sched_{}.txt", std::process::id()));
        let sched = "\
# benchmark schedule
0.0 12.0 -18.0 9.0 0.0 0.0 1.0 0.0 0.0 1.0 48.0 dwell 1
1.5 22.0 -14.0 12.0 1.0 2.0 1.0 0.0 0.0 1.0 52.0 transition 1
";
        std::fs::write(&path, sched).expect("write schedule");
        let file_resp = app
            .handle_control_rpc(
                json!(12),
                "pcc.play_camera_path",
                &json!({ "schedule_path": path.to_string_lossy() }),
            )
            .expect("file play reply");
        drop(std::fs::remove_file(&path));
        assert_eq!(file_resp["result"]["playing"], true);
        assert_eq!(file_resp["result"]["keyframe_count"], 2);
        assert_eq!(file_resp["result"]["undo_depth"], undo_before);
        assert!((app.camera.fov_y_deg() - 48.0).abs() < 1e-3);
        assert!((app.camera.eye() - Vec3::new(12.0, -18.0, 9.0)).length() < 1e-3);
    }
}
