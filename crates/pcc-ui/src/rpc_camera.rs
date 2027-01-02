//! Automation RPCs for camera pose, real-time smooth flythrough playback, and state sync.
//! Viewpoint CRUD lives in `panels/rpc_viewpoints.rs`; offline MP4 export lives in
//! `panels/flythrough_export.rs`.

use crate::PccApp;
use eframe::egui;
use glam::{DVec3, Vec3};
use pcc_core::{
    apply_leg_durations, keyframes_from_viewpoints, parse_camera_schedule_text, parse_vec3_f64,
    sample_camera_path, CameraInterpolation, CameraPathKeyframe, CameraViewpoint,
    DEFAULT_VIEWPOINT_DURATION_S,
};
use pcc_render::OrbitCamera;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::mpsc::Sender;
use std::time::Instant;

pub(crate) struct CameraPathState {
    pub(crate) keyframes: Vec<CameraPathKeyframe>,
    pub(crate) viewpoints: Vec<CameraViewpoint>,
    pub(crate) next_viewpoint_seq: u64,
    pub(crate) show_window: bool,
    pub(crate) playing: bool,
    pub(crate) completed: bool,
    pub(crate) interpolation: CameraInterpolation,
    pub(crate) loop_playback: bool,
    pub(crate) speed: f64,
    pub(crate) started_at: Option<Instant>,
    pub(crate) last_step_at: Option<Instant>,
    pub(crate) elapsed_s: f64,
    pub(crate) max_step_ms: f64,
    pub(crate) current_index: usize,
    pub(crate) applied_count: usize,
    pub(crate) pending_play_reply: Option<(Value, Sender<Value>)>,
    pub(crate) wgpu_render_state: Option<egui_wgpu::RenderState>,
    pub(crate) export: crate::panels::flythrough_export::FlythroughExportState,
}

impl Default for CameraPathState {
    fn default() -> Self {
        Self {
            keyframes: Vec::new(),
            viewpoints: Vec::new(),
            next_viewpoint_seq: 1,
            show_window: false,
            playing: false,
            completed: false,
            interpolation: CameraInterpolation::Smooth,
            loop_playback: false,
            speed: 1.0,
            started_at: None,
            last_step_at: None,
            elapsed_s: 0.0,
            max_step_ms: 0.0,
            current_index: 0,
            applied_count: 0,
            pending_play_reply: None,
            wgpu_render_state: None,
            export: Default::default(),
        }
    }
}

impl CameraPathState {
    pub(crate) fn attach_render_state(&mut self, state: Option<egui_wgpu::RenderState>) {
        self.wgpu_render_state = state;
    }

    pub(crate) fn has_bg_work(&self) -> bool {
        self.playing || self.export.has_bg_work()
    }

    pub(crate) fn is_playing(&self) -> bool {
        self.playing
    }

    pub(crate) fn duration_s(&self) -> f64 {
        self.keyframes.last().map(|k| k.t).unwrap_or(0.0)
    }

    pub(crate) fn next_viewpoint_id(&mut self) -> String {
        let id = format!("vp-{}", self.next_viewpoint_seq);
        self.next_viewpoint_seq += 1;
        id
    }

    pub(crate) fn bump_viewpoint_seq_from_loaded(&mut self) {
        let max_seen = self
            .viewpoints
            .iter()
            .filter_map(|vp| vp.id.strip_prefix("vp-"))
            .filter_map(|s| s.parse::<u64>().ok())
            .max()
            .unwrap_or(0);
        self.next_viewpoint_seq = self.next_viewpoint_seq.max(max_seen + 1);
    }

    pub(crate) fn stop(&mut self) {
        self.playing = false;
        self.started_at = None;
        self.last_step_at = None;
    }

    pub(crate) fn finish_pending_play_reply(&mut self, stopped: bool, undo_depth: usize) {
        if let Some((id, tx)) = self.pending_play_reply.take() {
            let mut status = self.status_json(undo_depth);
            if let Some(m) = status.as_object_mut() {
                m.insert("stopped".into(), json!(stopped));
            }
            drop(tx.send(json!({ "jsonrpc": "2.0", "id": id, "result": status })));
        }
    }

    pub(crate) fn start(
        &mut self,
        keyframes: Vec<CameraPathKeyframe>,
        interpolation: CameraInterpolation,
        loop_playback: bool,
        speed: f64,
    ) {
        self.keyframes = keyframes;
        self.playing = true;
        self.completed = false;
        self.interpolation = interpolation;
        self.loop_playback = loop_playback;
        self.speed = speed;
        let now = Instant::now();
        self.started_at = Some(now);
        self.last_step_at = Some(now);
        self.elapsed_s = 0.0;
        self.max_step_ms = 0.0;
        self.current_index = 0;
        self.applied_count = 0;
    }

    pub(crate) fn sample_at(&self, elapsed_s: f64) -> Option<(usize, CameraPathKeyframe, bool)> {
        sample_camera_path(
            &self.keyframes,
            elapsed_s,
            self.interpolation,
            self.loop_playback,
        )
    }

    pub(crate) fn status_json(&self, undo_depth: usize) -> Value {
        let effective_hz = if self.elapsed_s > 0.0 {
            self.applied_count as f64 / self.elapsed_s
        } else {
            0.0
        };
        json!({
            "playing": self.playing,
            "completed": self.completed,
            "keyframe_count": self.keyframes.len(),
            "viewpoint_count": self.viewpoints.len(),
            "current_index": self.current_index,
            "applied_count": self.applied_count,
            "elapsed_s": self.elapsed_s,
            "duration_s": self.duration_s(),
            "effective_hz": effective_hz,
            "max_step_ms": self.max_step_ms,
            "interpolation": self.interpolation.as_str(),
            "interpolate": self.interpolation != CameraInterpolation::Step,
            "loop": self.loop_playback,
            "speed": self.speed,
            "undo_depth": undo_depth,
        })
    }
}

pub(crate) fn validate_keyframes(
    kfs: &[CameraPathKeyframe],
    base_cam: &OrbitCamera,
) -> Result<(), String> {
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

pub(crate) fn parse_station_array(
    arr_val: &Value,
    durations_val: Option<&Value>,
    origin_shift: Option<DVec3>,
) -> Result<Vec<CameraPathKeyframe>, String> {
    let items = arr_val
        .as_array()
        .ok_or_else(|| "Invalid keyframes/stations: expected array".to_string())?;
    let mut parsed = Vec::with_capacity(items.len());
    let mut per_station_durs = Vec::with_capacity(items.len());
    let mut all_have_t = true;
    let mut all_have_dur = true;
    for (i, item) in items.iter().enumerate() {
        let obj = item
            .as_object()
            .ok_or_else(|| format!("Invalid station {i}: expected JSON object"))?;
        let eye = parse_vec3_f64(
            obj.get("eye")
                .ok_or_else(|| format!("Invalid station {i}: missing 'eye'"))?,
            "eye",
            origin_shift,
        )?;
        let target = parse_vec3_f64(
            obj.get("target")
                .ok_or_else(|| format!("Invalid station {i}: missing 'target'"))?,
            "target",
            origin_shift,
        )?;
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
                        format!("Invalid station {i}: 'fov_y_deg' must be in 1.0..=170.0")
                    })?;
                Some(deg as f32)
            }
        };
        let orthographic = obj.get("orthographic").and_then(Value::as_bool);
        let label = obj
            .get("label")
            .or_else(|| obj.get("name"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let t_opt = match obj.get("t") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_f64()
                    .filter(|n| n.is_finite() && *n >= 0.0)
                    .ok_or_else(|| format!("Invalid station {i}: expected non-negative 't'"))?,
            ),
        };
        let dur_opt = match obj.get("duration_s") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_f64()
                    .filter(|n| n.is_finite() && *n > 0.0)
                    .ok_or_else(|| format!("Invalid station {i}: 'duration_s' must be > 0"))?,
            ),
        };
        if t_opt.is_none() {
            all_have_t = false;
        }
        if let Some(d) = dur_opt {
            per_station_durs.push(d);
        } else {
            all_have_dur = false;
        }
        parsed.push(CameraPathKeyframe {
            t: t_opt.unwrap_or(0.0),
            eye,
            target,
            up,
            fov_y_deg,
            orthographic,
            label,
        });
    }
    if let Some(dv) = durations_val.filter(|v| !v.is_null()) {
        let durs: Vec<f64> = dv
            .as_array()
            .ok_or_else(|| "Invalid durations: expected number array".to_string())?
            .iter()
            .map(|v| {
                v.as_f64()
                    .ok_or_else(|| "Invalid durations: entries must be numbers".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        apply_leg_durations(&mut parsed, &durs)?;
    } else if !all_have_t {
        if all_have_dur && !per_station_durs.is_empty() {
            apply_leg_durations(&mut parsed, &per_station_durs)?;
        } else {
            let defaults = vec![DEFAULT_VIEWPOINT_DURATION_S; parsed.len().saturating_sub(1)];
            apply_leg_durations(&mut parsed, &defaults)?;
        }
    }
    Ok(parsed)
}

fn apply_keyframe(cam: &mut OrbitCamera, kf: &CameraPathKeyframe) {
    if let Err(err) = cam.set_look_at(kf.eye, kf.target, kf.up, kf.fov_y_deg, kf.orthographic) {
        eprintln!("pcc: skipped invalid camera keyframe: {err}");
    }
}

impl PccApp {
    pub(crate) fn capture_current_viewpoint(
        &mut self,
        name: String,
        duration_s: f64,
    ) -> CameraViewpoint {
        let id = self.camera_path.next_viewpoint_id();
        CameraViewpoint {
            id,
            name,
            eye: self.camera.eye().to_array(),
            target: self.camera.target.to_array(),
            up: self.camera.up_override.map(|u| u.to_array()),
            fov_y_deg: self.camera.fov_y_deg(),
            orthographic: self.camera.orthographic,
            duration_s,
        }
    }

    pub(crate) fn stop_camera_path_internal(&mut self) {
        self.camera_path.stop();
        self.camera_path
            .finish_pending_play_reply(true, self.undo_stack.len());
    }

    pub(crate) fn start_saved_viewpoints_flythrough(
        &mut self,
        ctx: &egui::Context,
    ) -> Result<(), String> {
        let kfs = keyframes_from_viewpoints(
            &self.camera_path.viewpoints,
            self.camera_path.loop_playback,
        )?;
        validate_keyframes(&kfs, &self.camera)?;
        let speed = if self.camera_path.speed > 0.0 {
            self.camera_path.speed
        } else {
            1.0
        };
        self.camera_path.start(
            kfs,
            self.camera_path.interpolation,
            self.camera_path.loop_playback,
            speed,
        );
        if let Some((idx, kf, finished)) = self.camera_path.sample_at(0.0) {
            apply_keyframe(&mut self.camera, &kf);
            self.camera_path.current_index = idx;
            self.camera_path.applied_count = 1;
            if finished {
                self.camera_path.playing = false;
                self.camera_path.completed = true;
            }
        }
        ctx.request_repaint();
        Ok(())
    }

    pub(crate) fn camera_state_json(&self) -> Value {
        let eye = self.camera.eye().to_array();
        let target = self.camera.target.to_array();
        let o = self.cloud.origin_world;
        json!({
            "eye": eye,
            "target": target,
            "up": self.camera.up().to_array(),
            "fov_y_deg": self.camera.fov_y_deg(),
            "orthographic": self.camera.orthographic,
            "distance": self.camera.distance,
            "yaw": self.camera.yaw,
            "pitch": self.camera.pitch,
            "world_eye": [o.x + eye[0] as f64, o.y + eye[1] as f64, o.z + eye[2] as f64],
            "world_target": [o.x + target[0] as f64, o.y + target[1] as f64, o.z + target[2] as f64],
            "origin_world": o.to_array(),
        })
    }

    pub(crate) fn extend_state_with_camera(&self, m: &mut serde_json::Map<String, Value>) {
        m.insert("camera".into(), self.camera_state_json());
        m.insert(
            "camera_path_playing".into(),
            json!(self.camera_path.is_playing()),
        );
        m.insert(
            "viewpoint_count".into(),
            json!(self.camera_path.viewpoints.len()),
        );
        m.insert(
            "flythrough_export_running".into(),
            json!(self.camera_path.export.is_running()),
        );
        m.insert(
            "spatial_index_ready".into(),
            json!(self.spatial.index.is_some() && self.spatial.pending_gpu_upload.is_none()),
        );
        m.insert(
            "spatial_index_building".into(),
            json!(self.spatial.build_rx.is_some()),
        );
    }

    pub(crate) fn handle_rpc_get_camera(&mut self, id: Value) -> Option<Value> {
        let mut out = self.camera_state_json();
        if let Some(m) = out.as_object_mut() {
            m.insert(
                "camera_path_playing".into(),
                json!(self.camera_path.is_playing()),
            );
            m.insert(
                "viewpoint_count".into(),
                json!(self.camera_path.viewpoints.len()),
            );
            m.insert("undo_depth".into(), json!(self.undo_stack.len()));
        }
        crate::rpc_tiles::rpc_ok(&id, out)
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
                _ => return err(-32602, "Invalid fov_y_deg: expected 1.0..=170.0"),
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
        self.stop_camera_path_internal();
        self.camera = candidate;
        let mut out = self.camera_state_json();
        if let Some(m) = out.as_object_mut() {
            m.insert("updated".into(), json!(true));
            m.insert("undo_depth".into(), json!(self.undo_stack.len()));
        }
        ok(out)
    }

    pub(crate) fn handle_rpc_stop_camera_path(&mut self, id: Value) -> Option<Value> {
        self.stop_camera_path_internal();
        let mut status = self.camera_path.status_json(self.undo_stack.len());
        if let Some(m) = status.as_object_mut() {
            m.insert("stopped".into(), json!(true));
        }
        crate::rpc_tiles::rpc_ok(&id, status)
    }

    pub(crate) fn handle_rpc_play_camera_path(
        &mut self,
        id: Value,
        params: &Value,
    ) -> Option<Value> {
        self.handle_rpc_play_camera_path_inner(id, params, None, None)
    }

    pub(crate) fn handle_rpc_play_camera_path_async(
        &mut self,
        id: Value,
        params: &Value,
        reply_tx: Sender<Value>,
        ctx: &egui::Context,
    ) {
        if let Some(resp) =
            self.handle_rpc_play_camera_path_inner(id, params, Some(reply_tx.clone()), Some(ctx))
        {
            drop(reply_tx.send(resp));
        }
    }

    fn handle_rpc_play_camera_path_inner(
        &mut self,
        id: Value,
        params: &Value,
        reply_tx: Option<Sender<Value>>,
        ctx: Option<&egui::Context>,
    ) -> Option<Value> {
        let ok = |result: Value| crate::rpc_tiles::rpc_ok(&id, result);
        let err = |code: i32, msg: &str| crate::rpc_tiles::rpc_err(&id, code, msg);

        let has_inline_or_file = params.get("keyframes").is_some_and(|v| !v.is_null())
            || params.get("stations").is_some_and(|v| !v.is_null())
            || params.get("schedule_path").is_some_and(|v| !v.is_null())
            || params.get("viewpoint_ids").is_some_and(|v| !v.is_null())
            || params.get("use_viewpoints").and_then(Value::as_bool) == Some(true);

        let action = match params.get("action") {
            None | Some(Value::Null) => {
                if has_inline_or_file || !self.camera_path.viewpoints.is_empty() {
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
            return self.handle_rpc_stop_camera_path(id);
        }
        if !action.eq_ignore_ascii_case("play") {
            return err(-32602, "Invalid action (expected play|stop|status)");
        }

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
        let interpolation = match params.get("interpolation") {
            Some(Value::String(s)) => match CameraInterpolation::from_str_loose(s) {
                Some(mode) => mode,
                None => {
                    return err(
                        -32602,
                        "Invalid interpolation (expected smooth|linear|step)",
                    )
                }
            },
            Some(Value::Null) | None => match params.get("interpolate") {
                Some(Value::Bool(true)) => CameraInterpolation::Linear,
                Some(Value::Bool(false)) => CameraInterpolation::Step,
                None | Some(Value::Null) => CameraInterpolation::Smooth,
                Some(_) => return err(-32602, "Invalid interpolate: expected boolean"),
            },
            Some(_) => return err(-32602, "Invalid interpolation: expected string"),
        };
        let world_coords = match params.get("world_coords") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => return err(-32602, "Invalid world_coords: expected boolean"),
        };
        let origin_shift = world_coords.then_some(self.cloud.origin_world);
        let wait_default = reply_tx.is_some() && !loop_playback;
        let wait = match params.get("wait") {
            None | Some(Value::Null) => wait_default,
            Some(Value::Bool(b)) => *b,
            Some(_) => return err(-32602, "Invalid wait: expected boolean"),
        };
        if wait && loop_playback {
            return err(-32602, "Cannot use wait:true with loop:true");
        }

        let keyframes = if let Some(arr_val) = params
            .get("keyframes")
            .or_else(|| params.get("stations"))
            .filter(|v| !v.is_null())
        {
            match parse_station_array(arr_val, params.get("durations"), origin_shift) {
                Ok(parsed) => parsed,
                Err(m) => return err(-32602, &m),
            }
        } else if let Some(p_val) = params.get("schedule_path").filter(|v| !v.is_null()) {
            let Some(path_str) = p_val.as_str() else {
                return err(-32602, "Invalid schedule_path: expected string");
            };
            let text = match std::fs::read_to_string(Path::new(path_str)) {
                Ok(t) => t,
                Err(e) => return err(-32000, &format!("Failed to read schedule_path: {e}")),
            };
            match parse_camera_schedule_text(&text, origin_shift) {
                Ok(parsed) => parsed,
                Err(m) => return err(-32602, &m),
            }
        } else if let Some(ids_val) = params.get("viewpoint_ids").filter(|v| !v.is_null()) {
            let Some(ids) = ids_val.as_array() else {
                return err(-32602, "Invalid viewpoint_ids: expected string array");
            };
            let mut chosen = Vec::with_capacity(ids.len());
            for id_v in ids {
                let Some(id_s) = id_v.as_str() else {
                    return err(-32602, "Invalid viewpoint_ids: entries must be strings");
                };
                let Some(vp) = self.camera_path.viewpoints.iter().find(|v| v.id == id_s) else {
                    return err(-32602, &format!("Unknown viewpoint id '{id_s}'"));
                };
                chosen.push(vp.clone());
            }
            match keyframes_from_viewpoints(&chosen, loop_playback) {
                Ok(k) => k,
                Err(m) => return err(-32602, &m),
            }
        } else {
            match keyframes_from_viewpoints(&self.camera_path.viewpoints, loop_playback) {
                Ok(k) => k,
                Err(m) => return err(-32602, &m),
            }
        };
        if let Err(m) = validate_keyframes(&keyframes, &self.camera) {
            return err(-32602, &m);
        }

        self.stop_camera_path_internal();
        self.camera_path
            .start(keyframes, interpolation, loop_playback, speed);
        let mut finished_now = false;
        if let Some((idx, kf, finished)) = self.camera_path.sample_at(0.0) {
            apply_keyframe(&mut self.camera, &kf);
            self.camera_path.current_index = idx;
            self.camera_path.applied_count = 1;
            if finished {
                self.camera_path.playing = false;
                self.camera_path.completed = true;
                finished_now = true;
            }
        }
        if wait && !finished_now {
            if let Some(tx) = reply_tx {
                self.camera_path.pending_play_reply = Some((id, tx));
                if let Some(c) = ctx {
                    c.request_repaint();
                }
                return None;
            }
        }
        if let Some(c) = ctx {
            if !finished_now {
                c.request_repaint();
            }
        }
        ok(self.camera_path.status_json(self.undo_stack.len()))
    }

    pub(crate) fn poll_camera_path(&mut self, ctx: &egui::Context) {
        self.poll_flythrough_export(ctx);
        if !self.camera_path.playing {
            return;
        }
        let now = Instant::now();
        if let Some(prev) = self.camera_path.last_step_at.replace(now) {
            let step_ms = now.saturating_duration_since(prev).as_secs_f64() * 1000.0;
            if step_ms > self.camera_path.max_step_ms {
                self.camera_path.max_step_ms = step_ms;
            }
        }
        let elapsed = self
            .camera_path
            .started_at
            .map(|t| now.saturating_duration_since(t).as_secs_f64() * self.camera_path.speed)
            .unwrap_or(0.0);
        self.camera_path.elapsed_s = elapsed;
        if let Some((idx, kf, finished)) = self.camera_path.sample_at(elapsed) {
            apply_keyframe(&mut self.camera, &kf);
            self.camera_path.current_index = idx;
            self.camera_path.applied_count += 1;
            if finished {
                self.camera_path.playing = false;
                self.camera_path.completed = true;
                self.camera_path
                    .finish_pending_play_reply(false, self.undo_stack.len());
            } else {
                ctx.request_repaint();
            }
        } else {
            self.camera_path.playing = false;
            self.camera_path
                .finish_pending_play_reply(true, self.undo_stack.len());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;

    #[test]
    fn viewpoint_crud_and_camera_getters_preserve_undo() {
        let mut app = test_app(false);
        app.push_undo_snapshot();
        let undo_before = app.undo_stack.len();

        let add1 = app
            .handle_control_rpc(
                json!(1),
                "pcc.add_viewpoint",
                &json!({
                    "name": "Approach",
                    "eye": [10.0, -25.0, 12.0],
                    "target": [0.0, 0.0, 1.0],
                    "fov_y_deg": 48.0,
                    "duration_s": 2.0
                }),
            )
            .expect("add1");
        let id1 = add1["result"]["viewpoint"]["id"]
            .as_str()
            .expect("id1")
            .to_string();
        assert_eq!(add1["result"]["count"], 1);

        let add2 = app
            .handle_control_rpc(
                json!(2),
                "pcc.add_viewpoint",
                &json!({
                    "name": "Bridge",
                    "eye": [25.0, -15.0, 18.0],
                    "target": [5.0, 0.0, 2.0],
                    "duration_s": 3.0
                }),
            )
            .expect("add2");
        let id2 = add2["result"]["viewpoint"]["id"]
            .as_str()
            .expect("id2")
            .to_string();

        let upd = app
            .handle_control_rpc(
                json!(3),
                "pcc.update_viewpoint",
                &json!({ "id": id2, "name": "Bridge Overpass", "move_to_index": 0, "duration_s": 1.5 }),
            )
            .expect("upd");
        assert_eq!(upd["result"]["index"], 0);
        assert_eq!(upd["result"]["viewpoints"][0]["name"], "Bridge Overpass");

        let list = app
            .handle_control_rpc(
                json!(4),
                "pcc.list_viewpoints",
                &json!({ "world_coords": true }),
            )
            .expect("list");
        assert_eq!(list["result"]["count"], 2);
        assert!(list["result"]["viewpoints"][0]["world_eye"].is_array());

        let cam = app
            .handle_control_rpc(json!(5), "pcc.get_camera", &json!({}))
            .expect("get_camera");
        assert!(cam["result"]["eye"].is_array());
        assert_eq!(cam["result"]["viewpoint_count"], 2);

        let del = app
            .handle_control_rpc(json!(6), "pcc.delete_viewpoint", &json!({ "id": id1 }))
            .expect("del");
        assert_eq!(del["result"]["deleted_count"], 1);
        assert_eq!(del["result"]["count"], 1);
        assert_eq!(app.undo_stack.len(), undo_before);
    }

    #[test]
    fn play_camera_path_async_wait_and_stop_reply() {
        let mut app = test_app(false);
        let ctx = egui::Context::default();
        let (tx, rx) = std::sync::mpsc::channel();
        app.handle_rpc_play_camera_path_async(
            json!(20),
            &json!({
                "interpolation": "smooth",
                "stations": [
                    { "eye": [0.0, -20.0, 10.0], "target": [0.0, 0.0, 0.0] },
                    { "eye": [20.0, -20.0, 10.0], "target": [10.0, 0.0, 0.0] }
                ],
                "durations": [0.05]
            }),
            tx,
            &ctx,
        );
        assert!(app.camera_path.is_playing());
        std::thread::sleep(std::time::Duration::from_millis(70));
        app.poll_camera_path(&ctx);
        let reply = rx.try_recv().expect("wait reply delivered");
        assert_eq!(reply["result"]["completed"], true);
        assert_eq!(reply["result"]["playing"], false);

        let (tx2, rx2) = std::sync::mpsc::channel();
        app.handle_rpc_play_camera_path_async(
            json!(21),
            &json!({
                "stations": [
                    { "eye": [0.0, -20.0, 10.0], "target": [0.0, 0.0, 0.0] },
                    { "eye": [10.0, -20.0, 10.0], "target": [0.0, 0.0, 0.0] }
                ],
                "durations": [10.0]
            }),
            tx2,
            &ctx,
        );
        assert!(app.camera_path.is_playing());
        let stopped = app
            .handle_control_rpc(json!(22), "pcc.stop_camera_path", &json!({}))
            .expect("stop");
        assert_eq!(stopped["result"]["stopped"], true);
        let waiter_reply = rx2.try_recv().expect("waiter unblocked");
        assert_eq!(waiter_reply["result"]["stopped"], true);
    }
}
