//! Offline frame-exact H.264 MP4 flythrough export worker and RPC handler.

use crate::viewport::effective_point_size;
use crate::PccApp;
use eframe::egui;
use pcc_core::{
    keyframes_from_viewpoints, parse_camera_schedule_text, sample_camera_path,
    sample_flythrough_frame_times, validate_flythrough_video_params, validate_mp4_export_path,
    CameraInterpolation, CameraPathKeyframe, Mp4FrameWriter, DEFAULT_FLYTHROUGH_CRF,
    DEFAULT_FLYTHROUGH_FPS, DEFAULT_FLYTHROUGH_HEIGHT, DEFAULT_FLYTHROUGH_WIDTH,
};
use pcc_render::{FlythroughFrameExporter, OrbitCamera, PointCloudRenderer, RenderParams};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::Arc;
use std::thread;

#[derive(Debug, Clone)]
pub(crate) struct FlythroughExportOutcome {
    pub(crate) result: Result<Value, String>,
    pub(crate) reply_tx: Option<(Value, Sender<Value>)>,
}

pub(crate) struct FlythroughExportState {
    pub(crate) out_path_text: String,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) fps: u32,
    pub(crate) crf: u32,
    pub(crate) frames_done: Arc<AtomicUsize>,
    pub(crate) frames_total: usize,
    pub(crate) cancel_flag: Option<Arc<AtomicBool>>,
    pub(crate) rx: Option<Receiver<FlythroughExportOutcome>>,
    pub(crate) browse_rx: Option<Receiver<Option<PathBuf>>>,
    pub(crate) status: String,
}

impl Default for FlythroughExportState {
    fn default() -> Self {
        Self {
            out_path_text: "flythrough.mp4".into(),
            width: DEFAULT_FLYTHROUGH_WIDTH,
            height: DEFAULT_FLYTHROUGH_HEIGHT,
            fps: DEFAULT_FLYTHROUGH_FPS,
            crf: DEFAULT_FLYTHROUGH_CRF,
            frames_done: Arc::new(AtomicUsize::new(0)),
            frames_total: 0,
            cancel_flag: None,
            rx: None,
            browse_rx: None,
            status: String::new(),
        }
    }
}

impl FlythroughExportState {
    pub(crate) fn is_running(&self) -> bool {
        self.rx.is_some()
    }

    pub(crate) fn has_bg_work(&self) -> bool {
        self.rx.is_some() || self.browse_rx.is_some()
    }

    pub(crate) fn request_cancel(&mut self) {
        if let Some(flag) = &self.cancel_flag {
            flag.store(true, Ordering::Release);
            self.status = "Cancelling MP4 export...".into();
        }
    }
}

struct ExportJobSpec {
    out_path: PathBuf,
    width: u32,
    height: u32,
    fps: u32,
    crf: u32,
    interpolation: CameraInterpolation,
    loop_playback: bool,
    keyframes: Vec<CameraPathKeyframe>,
    base_cam: OrbitCamera,
    base_params: RenderParams,
    auto_point_size: bool,
    base_point_px: f32,
    cloud_min: [f32; 3],
    cloud_max: [f32; 3],
    point_count: usize,
    edl_enabled: bool,
}

fn spawn_export_worker(
    spec: ExportJobSpec,
    render_state: egui_wgpu::RenderState,
    frames_done: Arc<AtomicUsize>,
    cancel_flag: Arc<AtomicBool>,
    egui_ctx: Option<egui::Context>,
    reply: Option<(Value, Sender<Value>)>,
) -> Receiver<FlythroughExportOutcome> {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let res = run_flythrough_export(&spec, &render_state, &frames_done, &cancel_flag);
        drop(tx.send(FlythroughExportOutcome {
            result: res,
            reply_tx: reply,
        }));
        if let Some(ctx) = egui_ctx {
            ctx.request_repaint();
        }
    });
    rx
}

fn run_flythrough_export(
    spec: &ExportJobSpec,
    render_state: &egui_wgpu::RenderState,
    frames_done: &AtomicUsize,
    cancel_flag: &AtomicBool,
) -> Result<Value, String> {
    let duration_s = spec.keyframes.last().map(|k| k.t).unwrap_or(0.0);
    let times = sample_flythrough_frame_times(duration_s, spec.fps, spec.keyframes.len());
    if times.is_empty() {
        return Err("No frames to export".into());
    }
    let aspect = spec.width as f32 / spec.height as f32;
    let exporter = {
        let egui_renderer = render_state.renderer.read();
        let Some(pcc_renderer) = egui_renderer.callback_resources.get::<PointCloudRenderer>()
        else {
            return Err("Point cloud GPU renderer is unavailable".into());
        };
        FlythroughFrameExporter::new(&render_state.device, pcc_renderer)
    };
    let mut writer =
        Mp4FrameWriter::spawn(&spec.out_path, spec.width, spec.height, spec.fps, spec.crf)?;

    for (idx, &t) in times.iter().enumerate() {
        if cancel_flag.load(Ordering::Acquire) {
            writer.cancel();
            return Err("Flythrough MP4 export cancelled".into());
        }
        let Some((_seg, kf, _done)) =
            sample_camera_path(&spec.keyframes, t, spec.interpolation, spec.loop_playback)
        else {
            writer.cancel();
            return Err("Failed to sample camera path".into());
        };
        let mut cam = spec.base_cam.clone();
        if let Err(err) = cam.set_look_at(kf.eye, kf.target, kf.up, kf.fov_y_deg, kf.orthographic) {
            writer.cancel();
            return Err(format!("Invalid camera keyframe at t={t:.3}s: {err}"));
        }
        let eff_px = effective_point_size(
            spec.base_point_px,
            spec.auto_point_size,
            cam.distance,
            spec.cloud_min,
            spec.cloud_max,
            spec.point_count,
        );
        let mut params = spec.base_params;
        params.view_proj = cam.view_proj(aspect);
        params.viewport_size = [spec.width, spec.height];
        params.point_size = eff_px;
        params.interactive_lod = false;
        params.ortho_edl_scale = cam.ortho_edl_scale();
        params.edl_strength = if spec.edl_enabled { 0.6 } else { 0.0 };

        let frame_rgba = {
            let mut egui_renderer = render_state.renderer.write();
            let Some(pcc_renderer) = egui_renderer
                .callback_resources
                .get_mut::<PointCloudRenderer>()
            else {
                writer.cancel();
                return Err("Point cloud GPU renderer is unavailable".into());
            };
            exporter.render_frame_rgba(
                &render_state.device,
                &render_state.queue,
                pcc_renderer,
                &params,
            )
        };
        let Some((rw, rh, rgba)) = frame_rgba else {
            writer.cancel();
            return Err(format!("GPU frame render failed at frame {idx}"));
        };
        if rw != spec.width || rh != spec.height {
            writer.cancel();
            return Err(format!(
                "Rendered frame size mismatch: expected {}x{}, got {rw}x{rh}",
                spec.width, spec.height
            ));
        }
        if let Err(err) = writer.write_rgba_frame(&rgba) {
            writer.cancel();
            return Err(err);
        }
        frames_done.store(idx + 1, Ordering::Release);
    }

    let (out_path, frames, bytes) = writer.finish()?;
    Ok(json!({
        "exported": true,
        "path": out_path.to_string_lossy(),
        "width": spec.width,
        "height": spec.height,
        "fps": spec.fps,
        "crf": spec.crf,
        "frames": frames,
        "duration_s": duration_s,
        "bytes": bytes,
        "interpolation": spec.interpolation.as_str(),
        "codec": "h264",
    }))
}

impl PccApp {
    fn snapshot_flythrough_render_params(&self, width: u32, height: u32) -> RenderParams {
        let (scalar_min, scalar_max, scalar_colormap) = self.scalar_render_uniforms();
        RenderParams {
            view_proj: self.camera.view_proj(width as f32 / height as f32),
            viewport_size: [width, height],
            point_size: self.point_size,
            color_mode: self.color_mode,
            highlight_class: self.highlight_class,
            class_mask: self.class_mask,
            interactive_lod: false,
            edl_strength: if self.edl_enabled { 0.6 } else { 0.0 },
            use_compute_raster: self.compute_raster,
            z_min: self.cloud.bounds.min_local[2],
            z_max: self.cloud.bounds.max_local[2],
            intensity_min: self.intensity_range[0],
            intensity_max: self.intensity_range[1],
            intensity_colormap: self.practitioner_fx.intensity_colormap,
            scalar_min,
            scalar_max,
            scalar_colormap,
            hide_sor_outliers: self.practitioner_fx.hide_sor_outliers,
            ortho_edl_scale: self.camera.ortho_edl_scale(),
            slice: self.slice,
            sse_lod_enabled: self.spatial.sse_lod_enabled,
            sse_pixel_threshold: 1.2,
        }
    }

    pub(crate) fn poll_flythrough_export(&mut self, ctx: &egui::Context) {
        if let Some(rx) = &self.camera_path.export.browse_rx {
            match rx.try_recv() {
                Ok(Some(path)) => {
                    self.camera_path.export.browse_rx = None;
                    self.camera_path.export.out_path_text = path.to_string_lossy().into_owned();
                }
                Ok(None) | Err(TryRecvError::Disconnected) => {
                    self.camera_path.export.browse_rx = None;
                }
                Err(TryRecvError::Empty) => {}
            }
        }
        let outcome = self.camera_path.export.rx.as_ref().map(|rx| rx.try_recv());
        match outcome {
            Some(Ok(done)) => {
                self.camera_path.export.rx = None;
                self.camera_path.export.cancel_flag = None;
                match done.result {
                    Ok(val) => {
                        let path = val["path"].as_str().unwrap_or("");
                        let frames = val["frames"].as_u64().unwrap_or(0);
                        let msg = format!("Exported flythrough MP4 ({frames} frames) to {path}");
                        self.camera_path.export.status = msg.clone();
                        self.status_msg = msg;
                        if let Some((id, tx)) = done.reply_tx {
                            drop(tx.send(json!({ "jsonrpc": "2.0", "id": id, "result": val })));
                        }
                    }
                    Err(err_msg) => {
                        self.camera_path.export.status = format!("Export failed: {err_msg}");
                        self.status_msg = self.camera_path.export.status.clone();
                        if let Some((id, tx)) = done.reply_tx {
                            drop(tx.send(json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "error": { "code": -32000, "message": err_msg },
                            })));
                        }
                    }
                }
            }
            Some(Err(TryRecvError::Disconnected)) => {
                self.camera_path.export.rx = None;
                self.camera_path.export.cancel_flag = None;
                self.camera_path.export.status = "Export worker terminated unexpectedly".into();
            }
            Some(Err(TryRecvError::Empty)) => {
                ctx.request_repaint_after(std::time::Duration::from_millis(50));
            }
            None => {}
        }
    }

    fn resolve_export_keyframes(
        &self,
        params: &Value,
    ) -> Result<(Vec<CameraPathKeyframe>, bool), String> {
        let loop_playback = match params.get("loop") {
            None | Some(Value::Null) => self.camera_path.loop_playback,
            Some(Value::Bool(b)) => *b,
            Some(_) => return Err("Invalid loop: expected boolean".into()),
        };
        let world_coords = match params.get("world_coords") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => return Err("Invalid world_coords: expected boolean".into()),
        };
        let origin_shift = world_coords.then_some(self.cloud.origin_world);
        if let Some(arr_val) = params
            .get("keyframes")
            .or_else(|| params.get("stations"))
            .filter(|v| !v.is_null())
        {
            let kfs = crate::rpc_camera::parse_station_array(
                arr_val,
                params.get("durations"),
                origin_shift,
            )?;
            Ok((kfs, loop_playback))
        } else if let Some(p_val) = params.get("schedule_path").filter(|v| !v.is_null()) {
            let p = p_val
                .as_str()
                .ok_or_else(|| "Invalid schedule_path: expected string".to_string())?;
            let text = std::fs::read_to_string(p)
                .map_err(|e| format!("Failed to read schedule_path: {e}"))?;
            Ok((
                parse_camera_schedule_text(&text, origin_shift)?,
                loop_playback,
            ))
        } else if let Some(ids_val) = params.get("viewpoint_ids").filter(|v| !v.is_null()) {
            let ids = ids_val
                .as_array()
                .ok_or_else(|| "Invalid viewpoint_ids: expected string array".to_string())?;
            let mut chosen = Vec::with_capacity(ids.len());
            for id_v in ids {
                let id_s = id_v
                    .as_str()
                    .ok_or_else(|| "Invalid viewpoint_ids: entries must be strings".to_string())?;
                let vp = self
                    .camera_path
                    .viewpoints
                    .iter()
                    .find(|v| v.id == id_s)
                    .ok_or_else(|| format!("Unknown viewpoint id '{id_s}'"))?;
                chosen.push(vp.clone());
            }
            Ok((
                keyframes_from_viewpoints(&chosen, loop_playback)?,
                loop_playback,
            ))
        } else {
            Ok((
                keyframes_from_viewpoints(&self.camera_path.viewpoints, loop_playback)?,
                loop_playback,
            ))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_export_job(
        &mut self,
        out_path: PathBuf,
        width: u32,
        height: u32,
        fps: u32,
        crf: u32,
        interpolation: CameraInterpolation,
        loop_playback: bool,
        keyframes: Vec<CameraPathKeyframe>,
        ctx: Option<&egui::Context>,
        reply: Option<(Value, Sender<Value>)>,
    ) -> Result<(), String> {
        let Some(render_state) = self.camera_path.wgpu_render_state.clone() else {
            return Err("GPU render state is unavailable for offline MP4 export".into());
        };
        let duration_s = keyframes.last().map(|k| k.t).unwrap_or(0.0);
        let total = sample_flythrough_frame_times(duration_s, fps, keyframes.len()).len();
        let spec = ExportJobSpec {
            out_path,
            width,
            height,
            fps,
            crf,
            interpolation,
            loop_playback,
            keyframes,
            base_cam: self.camera.clone(),
            base_params: self.snapshot_flythrough_render_params(width, height),
            auto_point_size: self.auto_point_size,
            base_point_px: self.point_size,
            cloud_min: self.cloud.bounds.min_local,
            cloud_max: self.cloud.bounds.max_local,
            point_count: self.cloud.points.len(),
            edl_enabled: self.edl_enabled,
        };
        let done = Arc::new(AtomicUsize::new(0));
        let cancel = Arc::new(AtomicBool::new(false));
        let rx = spawn_export_worker(
            spec,
            render_state,
            Arc::clone(&done),
            Arc::clone(&cancel),
            ctx.cloned(),
            reply,
        );
        self.camera_path.export.frames_done = done;
        self.camera_path.export.frames_total = total;
        self.camera_path.export.cancel_flag = Some(cancel);
        self.camera_path.export.rx = Some(rx);
        self.camera_path.export.status = format!("Exporting 0 / {total} frames...");
        if let Some(c) = ctx {
            c.request_repaint();
        }
        Ok(())
    }

    pub(crate) fn start_flythrough_export_from_ui(
        &mut self,
        ctx: &egui::Context,
    ) -> Result<(), String> {
        if self.camera_path.export.is_running() {
            return Err("Flythrough MP4 export is already running".into());
        }
        let out_path = validate_mp4_export_path(
            PathBuf::from(&self.camera_path.export.out_path_text).as_path(),
        )?;
        let (w, h, fps, crf) = (
            self.camera_path.export.width,
            self.camera_path.export.height,
            self.camera_path.export.fps,
            self.camera_path.export.crf,
        );
        validate_flythrough_video_params(w, h, fps, crf)?;
        let keyframes = keyframes_from_viewpoints(
            &self.camera_path.viewpoints,
            self.camera_path.loop_playback,
        )?;
        self.launch_export_job(
            out_path,
            w,
            h,
            fps,
            crf,
            self.camera_path.interpolation,
            self.camera_path.loop_playback,
            keyframes,
            Some(ctx),
            None,
        )
    }

    pub(crate) fn handle_rpc_export_flythrough_async(
        &mut self,
        id: Value,
        params: &Value,
        reply_tx: Sender<Value>,
        ctx: Option<&egui::Context>,
    ) {
        let send_err = |code: i32, msg: &str| {
            drop(reply_tx.send(json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": code, "message": msg },
            })));
        };
        if self.camera_path.export.is_running() {
            send_err(-32000, "Flythrough MP4 export already in progress");
            return;
        }
        let Some(path_str) = params
            .get("out_path")
            .or_else(|| params.get("path"))
            .and_then(Value::as_str)
        else {
            send_err(
                -32602,
                "Invalid params: expected string 'out_path' (or 'path')",
            );
            return;
        };
        let out_path = match validate_mp4_export_path(PathBuf::from(path_str).as_path()) {
            Ok(p) => p,
            Err(m) => {
                send_err(-32602, &m);
                return;
            }
        };
        let parse_u32 = |key: &str, default: u32| -> Result<u32, String> {
            match params.get(key) {
                None | Some(Value::Null) => Ok(default),
                Some(v) => v
                    .as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or_else(|| format!("Invalid {key}: expected non-negative integer")),
            }
        };
        let width = match parse_u32("width", self.camera_path.export.width) {
            Ok(v) => v,
            Err(m) => return send_err(-32602, &m),
        };
        let height = match parse_u32("height", self.camera_path.export.height) {
            Ok(v) => v,
            Err(m) => return send_err(-32602, &m),
        };
        let fps = match parse_u32("fps", self.camera_path.export.fps) {
            Ok(v) => v,
            Err(m) => return send_err(-32602, &m),
        };
        let crf = match parse_u32("crf", self.camera_path.export.crf) {
            Ok(v) => v,
            Err(m) => return send_err(-32602, &m),
        };
        if let Err(m) = validate_flythrough_video_params(width, height, fps, crf) {
            send_err(-32602, &m);
            return;
        }
        let interpolation = match params.get("interpolation") {
            None | Some(Value::Null) => self.camera_path.interpolation,
            Some(Value::String(s)) => match CameraInterpolation::from_str_loose(s) {
                Some(mode) => mode,
                None => return send_err(-32602, "Invalid interpolation (smooth|linear|step)"),
            },
            Some(_) => return send_err(-32602, "Invalid interpolation: expected string"),
        };
        let (keyframes, loop_playback) = match self.resolve_export_keyframes(params) {
            Ok(v) => v,
            Err(m) => return send_err(-32602, &m),
        };
        if let Err(m) = crate::rpc_camera::validate_keyframes(&keyframes, &self.camera) {
            send_err(-32602, &m);
            return;
        }
        if self.camera_path.wgpu_render_state.is_none() {
            send_err(
                -32000,
                "GPU render state is unavailable for offline MP4 export",
            );
            return;
        }
        if let Err(m) = self.launch_export_job(
            out_path,
            width,
            height,
            fps,
            crf,
            interpolation,
            loop_playback,
            keyframes,
            ctx,
            Some((id, reply_tx)),
        ) {
            eprintln!("pcc: export_flythrough failed to launch: {m}");
        }
    }
}
