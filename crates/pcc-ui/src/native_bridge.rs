use crate::ai_bridge::NarrowAiWorkerEvent;
use crate::theme;
use crate::PccApp;
use eframe::egui;
use pcc_core::{
    discover_native_model_dir_exact, load_and_verify_manifest,
    run_native_extraction_cloud_with_profile, run_native_extraction_path_with_profile,
    ResolvedProfile, SensorProfile,
};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::time::Instant;

#[derive(Default)]
pub(crate) struct NativeAiState {
    pub(crate) explicit_model_dir: Option<PathBuf>,
    pub(crate) model_dir: Option<PathBuf>,
    pub(crate) model_version: Option<String>,
    pub(crate) airborne_model_dir: Option<PathBuf>,
    pub(crate) airborne_model_version: Option<String>,
    pub(crate) license_badge: Option<String>,
    pub(crate) selected_profile: SensorProfile,
    pub(crate) pick_model_dir_rx: Option<Receiver<Option<PathBuf>>>,
}

impl NativeAiState {
    pub(crate) fn detect() -> Self {
        let mut s = Self::default();
        s.refresh(None);
        s
    }

    pub(crate) fn has_any_model(&self) -> bool {
        self.model_version.is_some() || self.airborne_model_version.is_some()
    }

    pub(crate) fn summary_label(&self) -> String {
        match (&self.model_version, &self.airborne_model_version) {
            (Some(mls), Some(air)) => format!("MLS {} · Airborne {}", mls, air),
            (Some(mls), None) => format!("MLS {}", mls),
            (None, Some(air)) => format!("Airborne {}", air),
            (None, None) => "none".into(),
        }
    }

    pub(crate) fn refresh(&mut self, explicit: Option<PathBuf>) {
        if let Some(dir) = explicit {
            self.explicit_model_dir = Some(dir);
        }
        let mls_dir = discover_native_model_dir_exact(
            self.explicit_model_dir.as_deref(),
            ResolvedProfile::Mls,
        );
        let mls_bundle = mls_dir
            .as_deref()
            .and_then(|d| load_and_verify_manifest(d).ok());
        self.model_version = mls_bundle.as_ref().map(|b| b.manifest.version.clone());
        self.model_dir = mls_dir;

        let air_dir = discover_native_model_dir_exact(None, ResolvedProfile::Airborne);
        let air_bundle = air_dir
            .as_deref()
            .and_then(|d| load_and_verify_manifest(d).ok());
        self.airborne_model_version = air_bundle.as_ref().map(|b| b.manifest.version.clone());
        self.airborne_model_dir = air_dir;

        self.license_badge = mls_bundle
            .as_ref()
            .and_then(|b| b.license.as_ref())
            .or_else(|| air_bundle.as_ref().and_then(|b| b.license.as_ref()))
            .map(|lic| lic.attribution().badge_label());
    }
}

fn resolve_native_out_dxf(source_path: Option<&Path>, explicit: Option<&str>) -> PathBuf {
    let stem = source_path
        .and_then(|s| s.file_stem())
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("demo-corridor");
    if let Some(raw) = explicit {
        let p = PathBuf::from(raw);
        if p.is_dir() {
            return p.join(format!("{}-native.dxf", stem));
        }
        return p;
    }
    if let Some(src) = source_path {
        let parent = src
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("pcc_extract"));
        parent.join(format!("{}-native.dxf", stem))
    } else {
        std::env::temp_dir()
            .join("pcc_extract")
            .join("demo-corridor-native.dxf")
    }
}

impl PccApp {
    pub(crate) fn handle_rpc_extract_native(&mut self, id: Value, params: &Value) -> Option<Value> {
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

        let out_dxf_param = match params.get("out_dxf") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if !s.trim().is_empty() => Some(s.as_str()),
            Some(_) => {
                return err(
                    -32602,
                    "Invalid params: 'out_dxf' must be a non-empty string",
                )
            }
        };
        let model_dir_param = match params.get("model_dir") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if !s.trim().is_empty() => Some(PathBuf::from(s)),
            Some(_) => {
                return err(
                    -32602,
                    "Invalid params: 'model_dir' must be a non-empty string",
                )
            }
        };
        let cloud_path_param = match params.get("cloud_path") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if !s.trim().is_empty() => Some(PathBuf::from(s)),
            Some(_) => {
                return err(
                    -32602,
                    "Invalid params: 'cloud_path' must be a non-empty string",
                )
            }
        };
        let profile = match params.get("profile") {
            None | Some(Value::Null) => self.native_ai.selected_profile,
            Some(Value::String(s)) => match SensorProfile::from_str_loose(s) {
                Some(p) => p,
                None => {
                    return err(
                        -32602,
                        "Invalid params: 'profile' must be one of auto|mls|airborne",
                    )
                }
            },
            Some(_) => {
                return err(
                    -32602,
                    "Invalid params: 'profile' must be a string (auto|mls|airborne)",
                )
            }
        };

        if self.narrow_ai_rx.is_some() {
            return err(-32000, "An AI extraction job is already running");
        }
        if let Some(explicit_dir) = &model_dir_param {
            if let Err(e) = load_and_verify_manifest(explicit_dir) {
                return err(-32000, &e.to_string());
            }
        } else if !self.native_ai.has_any_model() {
            return err(-32000, "Select a local ONNX model folder first");
        }
        let model_dir = model_dir_param.or_else(|| self.native_ai.explicit_model_dir.clone());
        let matches_open_cloud = match &cloud_path_param {
            None => true,
            Some(cp) => self.cloud.source_path.as_deref() == Some(cp.as_path()),
        };

        let effective_source = if matches_open_cloud {
            self.cloud.source_path.as_deref()
        } else {
            cloud_path_param.as_deref()
        };
        let out_dxf = resolve_native_out_dxf(effective_source, out_dxf_param);
        let out_dxf_worker = out_dxf.clone();
        let cloud_worker = matches_open_cloud.then(|| self.cloud.clone());
        let cloud_path_worker = cloud_path_param.clone();

        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let (tx, rx) = mpsc::channel();
        self.narrow_ai_rx = Some(rx);
        self.narrow_ai_cancel = Some(cancel);
        self.narrow_ai_started = Some(Instant::now());
        self.narrow_ai_started_sha256 = matches_open_cloud
            .then(|| self.cloud.input_sha256.clone())
            .flatten();
        self.narrow_ai_active_label =
            format!("Native ONNX Extraction ({})", profile.display_name());
        self.narrow_ai_progress_text =
            format!("Native ONNX ({}) · Starting…", profile.display_name());
        self.narrow_ai_last_msg = self.narrow_ai_progress_text.clone();
        self.status_msg = format!(
            "Running Native ONNX Extraction ({})…",
            profile.display_name()
        );
        self.show_narrow_ai = false;

        std::thread::spawn(move || {
            let tx_prog = tx.clone();
            let on_prog = |prog| {
                if let Err(err) = tx_prog.send(NarrowAiWorkerEvent::Progress(prog)) {
                    eprintln!("[pcc-ui] native progress receiver dropped: {err}");
                }
            };
            let res = if let Some(cloud) = cloud_worker {
                run_native_extraction_cloud_with_profile(
                    &cloud,
                    &out_dxf_worker,
                    model_dir.as_deref(),
                    profile,
                    &cancel_worker,
                    on_prog,
                )
                .map(|r| r.artifacts)
            } else if let Some(cp) = cloud_path_worker {
                run_native_extraction_path_with_profile(
                    &cp,
                    &out_dxf_worker,
                    model_dir.as_deref(),
                    profile,
                    &cancel_worker,
                    on_prog,
                )
                .map(|r| r.artifacts)
            } else {
                Err(pcc_core::PccError::InvalidData(
                    "Missing cloud source for native extraction".into(),
                ))
            };
            if let Err(err) = tx.send(NarrowAiWorkerEvent::Finished(Box::new(res))) {
                eprintln!("[pcc-ui] native extraction receiver dropped: {err}");
            }
        });

        ok(json!({
            "ok": true,
            "started": true,
            "async": true,
            "out_dxf": out_dxf,
            "profile": profile.as_str(),
            "loaded_in_viewport_on_complete": matches_open_cloud,
            "disclaimer": "Drafting aid for licensed QA review — not a sealed survey."
        }))
    }

    pub(crate) fn poll_native_ai(&mut self) {
        if let Some(rx) = &self.native_ai.pick_model_dir_rx {
            match rx.try_recv() {
                Ok(Some(dir)) => {
                    self.native_ai.pick_model_dir_rx = None;
                    self.native_ai.refresh(Some(dir.clone()));
                    if let Some(ver) = &self.native_ai.model_version {
                        self.narrow_ai_last_msg =
                            format!("Native ONNX model ready: {} ({})", ver, dir.display());
                    } else {
                        self.narrow_ai_last_msg = format!(
                            "No valid model-manifest.json / ONNX weights found in {}",
                            dir.display()
                        );
                    }
                    self.status_msg = self.narrow_ai_last_msg.clone();
                }
                Ok(None) | Err(mpsc::TryRecvError::Disconnected) => {
                    self.native_ai.pick_model_dir_rx = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
    }

    pub(crate) fn open_native_model_folder_dialog_async(&mut self) {
        if self.native_ai.pick_model_dir_rx.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.native_ai.pick_model_dir_rx = Some(rx);
        std::thread::spawn(move || {
            let picked = rfd::FileDialog::new()
                .set_title("Select Native ONNX Model Folder (model-manifest.json)")
                .pick_folder();
            if let Err(err) = tx.send(picked) {
                eprintln!("[pcc-ui] native model folder picker receiver dropped: {err}");
            }
        });
    }

    pub(crate) fn trigger_native_extraction(&mut self) {
        if self.narrow_ai_rx.is_some() {
            self.status_msg = "An AI extraction job is already running…".into();
            return;
        }
        if !self.native_ai.has_any_model() {
            let msg = "Select a local ONNX model folder first".to_string();
            self.narrow_ai_last_msg = msg.clone();
            self.status_msg = msg;
            return;
        }
        let explicit_dir = self.native_ai.explicit_model_dir.clone();
        let selected_profile = self.native_ai.selected_profile;
        let cloud = self.cloud.clone();
        let out_dxf = if let Some(src) = &cloud.source_path {
            let stem = src
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("corridor");
            let parent = src
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| std::env::temp_dir().join("pcc_extract"));
            parent.join(format!("{}-native.dxf", stem))
        } else {
            std::env::temp_dir()
                .join("pcc_extract")
                .join("demo-corridor-native.dxf")
        };

        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let (tx, rx) = mpsc::channel();
        self.narrow_ai_rx = Some(rx);
        self.narrow_ai_cancel = Some(cancel);
        self.narrow_ai_started = Some(Instant::now());
        self.narrow_ai_started_sha256 = self.cloud.input_sha256.clone();
        self.narrow_ai_active_label = format!(
            "Native ONNX Extraction ({})",
            selected_profile.display_name()
        );
        self.narrow_ai_progress_text = format!(
            "Native ONNX ({}) · Starting…",
            selected_profile.display_name()
        );
        self.narrow_ai_last_msg = self.narrow_ai_progress_text.clone();
        self.status_msg = format!(
            "Running Native ONNX Extraction ({})…",
            selected_profile.display_name()
        );
        self.show_narrow_ai = false;

        std::thread::spawn(move || {
            let tx_prog = tx.clone();
            let res = run_native_extraction_cloud_with_profile(
                &cloud,
                &out_dxf,
                explicit_dir.as_deref(),
                selected_profile,
                &cancel_worker,
                |prog| {
                    if let Err(err) = tx_prog.send(NarrowAiWorkerEvent::Progress(prog)) {
                        eprintln!("[pcc-ui] native progress receiver dropped: {err}");
                    }
                },
            )
            .map(|r| r.artifacts);
            if let Err(err) = tx.send(NarrowAiWorkerEvent::Finished(Box::new(res))) {
                eprintln!("[pcc-ui] native extraction receiver dropped: {err}");
            }
        });
    }

    pub(crate) fn draw_native_extract_card(&mut self, ui: &mut egui::Ui) {
        let busy = self.narrow_ai_rx.is_some();
        if self.native_ai.has_any_model() {
            let summary = self.native_ai.summary_label();
            let out = theme::card_frame(Some(theme::ACCENT_EMERALD))
                .inner_margin(egui::Margin {
                    left: 13,
                    right: 11,
                    top: 10,
                    bottom: 10,
                })
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.label(
                                egui::RichText::new("Embedded Native ONNX Engine")
                                    .strong()
                                    .color(theme::TEXT_PRIMARY),
                            );
                            ui.label(
                                egui::RichText::new(format!(
                                    "{} · Zero Docker · Zero Python · 100% Offline",
                                    summary
                                ))
                                .small()
                                .color(theme::ACCENT_EMERALD),
                            );
                            if let Some(badge) = &self.native_ai.license_badge {
                                ui.label(
                                    egui::RichText::new(badge).small().color(theme::TEXT_MUTED),
                                );
                            }
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add_enabled(
                                    !busy,
                                    theme::accent_button(
                                        "Extract 3D DXF (Native — Zero Docker)",
                                        theme::EMERALD_SOLID,
                                        theme::TEXT_PRIMARY,
                                    ),
                                )
                                .clicked()
                            {
                                self.trigger_native_extraction();
                            }
                            if ui.small_button("Folder…").clicked() {
                                self.open_native_model_folder_dialog_async();
                            }
                        });
                    });
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new("Sensor Profile:")
                                .small()
                                .color(theme::TEXT_MUTED),
                        );
                        for prof in [
                            SensorProfile::Auto,
                            SensorProfile::Mls,
                            SensorProfile::Airborne,
                        ] {
                            if ui
                                .add_enabled(
                                    !busy,
                                    theme::pill_button(
                                        prof.display_name(),
                                        self.native_ai.selected_profile == prof,
                                    ),
                                )
                                .clicked()
                            {
                                self.native_ai.selected_profile = prof;
                            }
                        }
                    });
                });
            theme::paint_card_stripe(ui, out.response.rect, theme::ACCENT_EMERALD);
            ui.add_space(6.0);
        } else {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(
                        "Native ONNX (Zero Docker): no local model bundle detected.",
                    )
                    .small()
                    .color(theme::TEXT_MUTED),
                );
                if ui
                    .add_enabled(
                        self.native_ai.pick_model_dir_rx.is_none(),
                        egui::Button::new("Select Model Folder…").small(),
                    )
                    .clicked()
                {
                    self.open_native_model_folder_dialog_async();
                }
            });
            ui.add_space(6.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;

    #[test]
    fn rpc_state_exposes_native_model_fields_and_extract_native_validates_params() {
        let mut app = test_app(false);
        app.native_ai.model_dir = None;
        app.native_ai.model_version = None;
        app.native_ai.airborne_model_dir = None;
        app.native_ai.airborne_model_version = None;

        let state = app
            .handle_control_rpc(json!(1), "pcc.state", &json!({}))
            .unwrap();
        assert_eq!(state["result"]["native_model_ready"], false);
        assert!(state["result"]["native_model_version"].is_null());
        assert_eq!(state["result"]["native_sensor_profile"], "auto");

        app.native_ai.model_version = Some("corridor-v3-onnx".into());
        let state_ready = app
            .handle_control_rpc(json!(2), "pcc.state", &json!({}))
            .unwrap();
        assert_eq!(state_ready["result"]["native_model_ready"], true);
        assert_eq!(
            state_ready["result"]["native_model_version"],
            "corridor-v3-onnx"
        );

        // Invalid param types return -32602.
        let bad_out = app
            .handle_control_rpc(json!(3), "pcc.extract_native", &json!({"out_dxf": 42}))
            .unwrap();
        assert_eq!(bad_out["error"]["code"], -32602);

        let bad_model = app
            .handle_control_rpc(json!(4), "pcc.extract_native", &json!({"model_dir": ""}))
            .unwrap();
        assert_eq!(bad_model["error"]["code"], -32602);

        let bad_profile = app
            .handle_control_rpc(
                json!(41),
                "pcc.extract_native",
                &json!({"profile": "satellite"}),
            )
            .unwrap();
        assert_eq!(bad_profile["error"]["code"], -32602);

        // Non-existent model_dir fails closed with -32000.
        let missing = app
            .handle_control_rpc(
                json!(5),
                "pcc.extract_native",
                &json!({"model_dir": "/tmp/pcc_nonexistent_model_dir_xyz_99999"}),
            )
            .unwrap();
        assert_eq!(missing["error"]["code"], -32000);

        // Busy guard: rejects cleanly with -32000 when an extraction is already running.
        let (_tx, rx) = mpsc::channel();
        app.narrow_ai_rx = Some(rx);
        let busy = app
            .handle_control_rpc(json!(6), "pcc.extract_native", &json!({}))
            .unwrap();
        assert_eq!(busy["error"]["code"], -32000);
        assert!(busy["error"]["message"]
            .as_str()
            .unwrap_or("")
            .to_lowercase()
            .contains("already running"));
        app.narrow_ai_rx = None;

        // No model available fails closed cleanly before spawning.
        app.native_ai.model_dir = None;
        app.native_ai.model_version = None;
        app.native_ai.airborne_model_dir = None;
        app.native_ai.airborne_model_version = None;
        let no_model = app
            .handle_control_rpc(json!(7), "pcc.extract_native", &json!({}))
            .unwrap();
        assert_eq!(no_model["error"]["code"], -32000);
    }

    #[test]
    fn rpc_extract_native_dispatches_async_without_blocking() {
        let mut app = test_app(false);
        app.native_ai.model_dir = None;
        app.native_ai.model_version = Some("mock-v6.2".into());
        app.native_ai.airborne_model_dir = None;
        app.native_ai.airborne_model_version = None;
        app.native_ai.explicit_model_dir = Some(PathBuf::from("/tmp/pcc_nonexistent_async_test"));

        let resp = app
            .handle_control_rpc(
                json!(10),
                "pcc.extract_native",
                &json!({"out_dxf": "/tmp/pcc_async_test.dxf", "profile": "auto"}),
            )
            .unwrap();
        assert_eq!(resp["result"]["ok"], true);
        assert_eq!(resp["result"]["started"], true);
        assert_eq!(resp["result"]["async"], true);
        assert!(app.narrow_ai_rx.is_some());
        assert!(app.narrow_ai_cancel.is_some());
        // Clean up worker channel cleanly.
        app.narrow_ai_cancel
            .as_ref()
            .unwrap()
            .store(true, std::sync::atomic::Ordering::Relaxed);
        app.narrow_ai_rx = None;
    }
}
