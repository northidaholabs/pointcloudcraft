use crate::ai_bridge::NarrowAiWorkerEvent;
use crate::theme;
use crate::PccApp;
use eframe::egui;
use pcc_core::{discover_native_model_dir, load_and_verify_manifest, run_native_extraction_cloud};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::time::Instant;

#[derive(Default)]
pub(crate) struct NativeAiState {
    pub(crate) model_dir: Option<PathBuf>,
    pub(crate) model_version: Option<String>,
    pub(crate) pick_model_dir_rx: Option<Receiver<Option<PathBuf>>>,
}

impl NativeAiState {
    pub(crate) fn detect() -> Self {
        let mut s = Self::default();
        s.refresh(None);
        s
    }

    pub(crate) fn refresh(&mut self, explicit: Option<PathBuf>) {
        let candidate = explicit.or_else(|| self.model_dir.clone());
        let found = discover_native_model_dir(candidate.as_deref());
        self.model_version = found
            .as_deref()
            .and_then(|d| load_and_verify_manifest(d).ok())
            .map(|b| b.manifest.version);
        self.model_dir = found;
    }
}

impl PccApp {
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
        let Some(model_dir) = self.native_ai.model_dir.clone() else {
            let msg = "Select a local ONNX model folder first".to_string();
            self.narrow_ai_last_msg = msg.clone();
            self.status_msg = msg;
            return;
        };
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
        self.narrow_ai_active_label = "Native ONNX Extraction".into();
        self.narrow_ai_progress_text = "Native ONNX · Starting…".into();
        self.narrow_ai_last_msg = self.narrow_ai_progress_text.clone();
        self.status_msg = "Running Native ONNX Extraction…".into();
        self.show_narrow_ai = false;

        std::thread::spawn(move || {
            let tx_prog = tx.clone();
            let res = run_native_extraction_cloud(
                &cloud,
                &out_dxf,
                Some(&model_dir),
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
        if let Some(ver) = self.native_ai.model_version.clone() {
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
                                    "Model {} · Zero Docker · Zero Python · 100% Offline",
                                    ver
                                ))
                                .small()
                                .color(theme::ACCENT_EMERALD),
                            );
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
