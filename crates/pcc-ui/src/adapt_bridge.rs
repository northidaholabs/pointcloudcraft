use crate::panels::extract::ExtractTab;
use crate::theme;
use crate::PccApp;
use eframe::egui;
use pcc_core::{
    adapt_local, build_adapt_payload_from_qa, detect_local_engine_launcher, fetch_local_adapters,
    sanitize_adapter_name, spawn_local_engine, AdaptOutcome, AdaptRequest, AdapterListResponse,
    NarrowAiTarget, NarrowAiWorkflow,
};
use serde_json::{json, Value};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

/// Format saved Canopy AI deliverables (`trees.gpkg + trees.csv + DXF`) when present.
pub(crate) fn format_canopy_deliverables(
    artifacts: &pcc_core::ExtractionArtifacts,
) -> Option<String> {
    if artifacts.workflow != NarrowAiWorkflow::Canopy {
        return None;
    }
    let mut parts = Vec::new();
    for path in [&artifacts.gpkg_path, &artifacts.csv_path] {
        if let Some(name) = path
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
        {
            parts.push(name.to_string());
        }
    }
    if parts.is_empty() {
        return None;
    }
    if artifacts.dxf_path.is_some() {
        parts.push("DXF".to_string());
    }
    Some(format!("Canopy AI ready · {}", parts.join(" + ")))
}

/// UI state for 1-click Zero-Cloud Local Adaptation (`POST /api/corridor/adapt`)
/// and local engine launcher detection.
#[derive(Default)]
pub(crate) struct LocalAdaptState {
    /// Most recent completed local `job_id` (Roadway or Canopy) for the currently open cloud.
    pub(crate) last_local_job_id: Option<String>,
    /// Workflow of `last_local_job_id` so Re-run Tile uses the matching workflow.
    pub(crate) last_local_workflow: Option<NarrowAiWorkflow>,
    /// Active adapter reported by `GET /api/corridor/health` or promoted via `POST /adapt`.
    pub(crate) active_adapter: Option<String>,
    /// All site adapter files returned by `GET /api/corridor/adapters`.
    pub(crate) available_adapters: Vec<String>,
    /// User-selected adapter override: `None` = Active (auto), `Some("none")` = Base weights only,
    /// `Some(name)` = specific adapter file.
    pub(crate) selected_adapter: Option<String>,
    /// When true, `POST /api/corridor/jobs` sends `options.adapter = "none"` to opt out.
    pub(crate) use_base_weights_only: bool,
    /// Non-blocking worker channel while `GET /api/corridor/adapters` is running.
    pub(crate) adapters_rx: Option<Receiver<pcc_core::Result<AdapterListResponse>>>,
    /// Non-blocking worker channel while `POST /api/corridor/adapt` is running.
    pub(crate) in_flight: Option<Receiver<pcc_core::Result<AdaptOutcome>>>,
    pub(crate) started: Option<Instant>,
    pub(crate) last_outcome: Option<AdaptOutcome>,
    pub(crate) last_error: Option<String>,
    /// Auto-detected local engine binary (`corridor-server`, `nilabs-server`, or `nilabs serve`).
    pub(crate) detected_launcher: Option<(String, Vec<String>)>,
    /// Non-None while waiting for a user-started local engine to pass `/health`.
    pub(crate) starting_engine_since: Option<Instant>,
    pub(crate) last_start_poll: Option<Instant>,
}

impl LocalAdaptState {
    /// Clear per-cloud job/result state when loading a different point cloud while keeping
    /// the local engine's active adapter and user opt-out preference intact.
    pub(crate) fn reset_for_new_cloud(&mut self) {
        self.last_local_job_id = None;
        self.last_local_workflow = None;
        self.last_outcome = None;
        self.last_error = None;
    }

    /// Resolve the `options.adapter` value to send on local extraction/batch jobs.
    pub(crate) fn effective_adapter_option(&self) -> Option<String> {
        if self.use_base_weights_only {
            Some("none".to_string())
        } else {
            self.selected_adapter.clone()
        }
    }
}

impl PccApp {
    /// Returns `(can_adapt, disabled_tooltip)`.
    pub(crate) fn local_adapt_readiness(&self) -> (bool, Option<&'static str>) {
        if self.local_adapt.in_flight.is_some() {
            return (false, Some("Adapting locally — zero cloud upload..."));
        }
        if self.local_adapt.last_local_job_id.is_none() {
            return (
                false,
                Some("Run local Roadway or Canopy AI first to enable local adaptation"),
            );
        }
        let (_pending, accepted, rejected) = self.qa_queue.counts();
        if accepted + rejected == 0 {
            return (false, Some("Review >=1 QA pin (A/R) to adapt locally"));
        }
        (true, None)
    }

    /// Fetch available local site adapters asynchronously from `GET /api/corridor/adapters`.
    pub(crate) fn refresh_local_adapters(&mut self) {
        if self.local_adapt.adapters_rx.is_some() {
            return;
        }
        let cfg = self.narrow_ai_config.clone();
        let (tx, rx) = mpsc::channel();
        self.local_adapt.adapters_rx = Some(rx);
        std::thread::spawn(move || {
            let _ = tx.send(fetch_local_adapters(&cfg));
        });
    }

    /// Detect and spawn the installed local engine in the background, then poll `/health`.
    pub(crate) fn start_local_engine(&mut self) {
        if self.local_adapt.starting_engine_since.is_some() {
            return;
        }
        if self.local_adapt.detected_launcher.is_none() {
            self.local_adapt.detected_launcher = detect_local_engine_launcher();
        }
        let Some((program, args)) = self.local_adapt.detected_launcher.clone() else {
            self.status_msg = "Local engine binary not found in PATH or ~/.local/bin".into();
            return;
        };
        match spawn_local_engine(&program, &args) {
            Ok(()) => {
                let now = Instant::now();
                self.local_adapt.starting_engine_since = Some(now);
                self.local_adapt.last_start_poll = Some(now);
                self.narrow_ai_last_msg = "Starting local engine...".into();
                self.status_msg = "Starting local engine...".into();
                self.refresh_narrow_ai_health();
            }
            Err(e) => {
                let msg = e.to_string();
                self.narrow_ai_last_msg = msg.clone();
                self.status_msg = msg;
            }
        }
    }

    /// Launch non-blocking `POST /api/corridor/adapt` against the local engine.
    pub(crate) fn trigger_local_adapt(&mut self) {
        let (ready, reason) = self.local_adapt_readiness();
        if !ready {
            if let Some(msg) = reason {
                self.status_msg = msg.to_string();
            }
            return;
        }
        let Some(job_id) = self.local_adapt.last_local_job_id.clone() else {
            return;
        };
        let (receipt, qa_flags) =
            build_adapt_payload_from_qa(&self.cloud, &self.qa_queue, "pointcloudcraft");
        let adapter_name = Some(sanitize_adapter_name(&self.cloud.name));
        let req = AdaptRequest {
            job_id: Some(job_id),
            cloud_path: None,
            receipt,
            qa_flags: Some(qa_flags),
            adapter_name,
            activate: true,
        };
        let cfg = self.narrow_ai_config.clone();
        let (tx, rx) = mpsc::channel();
        self.local_adapt.in_flight = Some(rx);
        self.local_adapt.started = Some(Instant::now());
        self.local_adapt.last_error = None;
        self.status_msg = "Adapting locally — zero cloud upload...".into();
        std::thread::spawn(move || {
            let _ = tx.send(adapt_local(&cfg, &req));
        });
    }

    pub(crate) fn apply_adapt_result(&mut self, res: pcc_core::Result<AdaptOutcome>) {
        self.local_adapt.in_flight = None;
        self.local_adapt.started = None;
        match res {
            Ok(AdaptOutcome::Promoted(success)) => {
                let active_label = if !success.adapter_file.is_empty() {
                    success.adapter_file.clone()
                } else {
                    success.adapter_id.clone()
                };
                if !active_label.is_empty() && success.active {
                    self.local_adapt.active_adapter = Some(active_label.clone());
                    self.local_adapt.selected_adapter = None;
                    self.local_adapt.use_base_weights_only = false;
                    if !self.local_adapt.available_adapters.contains(&active_label) {
                        self.local_adapt.available_adapters.push(active_label);
                    }
                }
                let drift_tag = if success.drift_ok() { "OK" } else { "WARN" };
                let msg = format!(
                    "Adapted ({}) · Margin {:+.3} · Drift {}",
                    success.display_name(),
                    success.margin_gain(),
                    drift_tag
                );
                self.local_adapt.last_error = None;
                self.local_adapt.last_outcome = Some(AdaptOutcome::Promoted(success));
                self.status_msg = msg.clone();
                self.agent_toast = Some((msg, Instant::now()));
                self.refresh_local_adapters();
            }
            Ok(AdaptOutcome::GateRefused(refusal)) => {
                // Never clear any previously active adapter on gate refusal.
                let reason = refusal.summary_reason();
                self.local_adapt.last_error = None;
                self.local_adapt.last_outcome = Some(AdaptOutcome::GateRefused(refusal));
                self.status_msg = format!("Local adaptation refused: {}", reason);
            }
            Err(err) => {
                // Never clear any previously active adapter on transient/HTTP error.
                let msg = err.to_string();
                self.local_adapt.last_error = Some(msg.clone());
                self.status_msg = msg;
            }
        }
    }

    pub(crate) fn poll_background_adapt(&mut self) {
        if let Some(rx) = &self.local_adapt.adapters_rx {
            match rx.try_recv() {
                Ok(Ok(list)) => {
                    self.local_adapt.available_adapters = list.adapters;
                    if list.active.is_some() {
                        self.local_adapt.active_adapter = list.active;
                    }
                    self.local_adapt.adapters_rx = None;
                }
                Ok(Err(_)) | Err(mpsc::TryRecvError::Disconnected) => {
                    self.local_adapt.adapters_rx = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
        if let Some(started) = self.local_adapt.starting_engine_since {
            if self.narrow_ai_local_ready {
                self.local_adapt.starting_engine_since = None;
                self.local_adapt.last_start_poll = None;
                let msg = "Local Air-Gapped Engine Ready".to_string();
                self.narrow_ai_last_msg = msg.clone();
                self.status_msg = msg.clone();
                self.agent_toast = Some((msg, Instant::now()));
            } else if started.elapsed() >= Duration::from_secs(30) {
                self.local_adapt.starting_engine_since = None;
                self.local_adapt.last_start_poll = None;
                let msg = "Local engine did not respond within 30s — verify `nilabs` installation"
                    .to_string();
                self.narrow_ai_last_msg = msg.clone();
                self.status_msg = msg;
            } else if self
                .local_adapt
                .last_start_poll
                .is_none_or(|t| t.elapsed() >= Duration::from_secs(1))
                && self.narrow_ai_health_rx.is_none()
            {
                self.local_adapt.last_start_poll = Some(Instant::now());
                self.refresh_narrow_ai_health();
            }
        }
        let state = self.local_adapt.in_flight.as_ref().map(|rx| rx.try_recv());
        match state {
            Some(Ok(res)) => self.apply_adapt_result(res),
            Some(Err(mpsc::TryRecvError::Disconnected)) => {
                self.local_adapt.in_flight = None;
                self.local_adapt.started = None;
                let msg = "Local adaptation worker disconnected".to_string();
                self.local_adapt.last_error = Some(msg.clone());
                self.status_msg = msg;
            }
            _ => {}
        }
    }

    /// Synchronous RPC handler for `pcc.adapt` (`pcc_adapt_local` MCP tool / `pcc ctl adapt`).
    pub(crate) fn handle_rpc_adapt(&mut self, id: Value, params: &Value) -> Option<Value> {
        let ok = |result: Value| Some(json!({ "jsonrpc": "2.0", "id": id, "result": result }));
        let err = |code: i32, msg: &str| {
            Some(json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": msg } }))
        };

        let adapter_name = match params.get("adapter_name") {
            None | Some(Value::Null) => Some(sanitize_adapter_name(&self.cloud.name)),
            Some(Value::String(s)) if !s.trim().is_empty() => Some(sanitize_adapter_name(s)),
            Some(_) => return err(-32602, "Invalid params: 'adapter_name' must be a string"),
        };
        let activate = match params.get("activate") {
            None | Some(Value::Null) => true,
            Some(Value::Bool(b)) => *b,
            Some(_) => return err(-32602, "Invalid params: 'activate' must be a boolean"),
        };
        let Some(job_id) = self.local_adapt.last_local_job_id.clone() else {
            return err(
                -32000,
                "Run local Roadway or Canopy AI first to enable local adaptation",
            );
        };
        let (_pending, accepted, rejected) = self.qa_queue.counts();
        if accepted + rejected == 0 {
            return err(-32000, "Review >=1 QA pin (A/R) to adapt locally");
        }
        let (receipt, qa_flags) =
            build_adapt_payload_from_qa(&self.cloud, &self.qa_queue, "pointcloudcraft");
        let req = AdaptRequest {
            job_id: Some(job_id),
            cloud_path: None,
            receipt,
            qa_flags: Some(qa_flags),
            adapter_name,
            activate,
        };
        let res = adapt_local(&self.narrow_ai_config, &req);
        let payload = match &res {
            Ok(outcome) => serde_json::to_value(outcome).ok(),
            Err(_) => None,
        };
        let err_msg = res.as_ref().err().map(ToString::to_string);
        self.apply_adapt_result(res);
        match (payload, err_msg) {
            (Some(val), _) => ok(val),
            (None, Some(msg)) => err(-32000, &msg),
            (None, None) => err(-32000, "Local adaptation failed"),
        }
    }

    /// Compact active-adapter badge + Site Adapter switcher ComboBox (reused in Review & Extract).
    pub(crate) fn draw_active_adapter_badge(&mut self, ui: &mut egui::Ui) {
        if self.local_adapt.active_adapter.is_none()
            && self.local_adapt.available_adapters.is_empty()
        {
            return;
        }
        let active_opt = self.local_adapt.active_adapter.clone();
        let active_display = active_opt
            .as_deref()
            .map(|s| s.trim_end_matches(".adapt.pt"))
            .unwrap_or("none");
        let selected_label = if self.local_adapt.use_base_weights_only
            || self.local_adapt.selected_adapter.as_deref() == Some("none")
        {
            "Base weights only".to_string()
        } else if let Some(sel) = &self.local_adapt.selected_adapter {
            sel.trim_end_matches(".adapt.pt").to_string()
        } else {
            format!("Active ({})", active_display)
        };

        ui.horizontal_wrapped(|ui| {
            let is_base = self.local_adapt.use_base_weights_only
                || self.local_adapt.selected_adapter.as_deref() == Some("none");
            let (accent, tint) = if is_base {
                (theme::ACCENT_AMBER, theme::AMBER_TINT)
            } else {
                (theme::ACCENT_EMERALD, theme::EMERALD_TINT)
            };
            let badge_text = if is_base {
                format!("Adapter Paused: {}", active_display)
            } else if let Some(sel) = &self.local_adapt.selected_adapter {
                format!("Adapter: {}", sel.trim_end_matches(".adapt.pt"))
            } else {
                format!("Adapter: {}", active_display)
            };
            theme::status_badge(ui, &badge_text, accent, tint);

            let adapters = self.local_adapt.available_adapters.clone();
            egui::ComboBox::from_id_salt(ui.id().with("site_adapter_selector"))
                .selected_text(selected_label)
                .width(150.0)
                .show_ui(ui, |ui| {
                    let is_auto = !self.local_adapt.use_base_weights_only
                        && self.local_adapt.selected_adapter.is_none();
                    if ui
                        .selectable_label(is_auto, format!("Active (auto: {})", active_display))
                        .clicked()
                    {
                        self.local_adapt.selected_adapter = None;
                        self.local_adapt.use_base_weights_only = false;
                    }
                    if ui.selectable_label(is_base, "Base weights only").clicked() {
                        self.local_adapt.selected_adapter = Some("none".to_string());
                        self.local_adapt.use_base_weights_only = true;
                    }
                    for a in &adapters {
                        let label = a.trim_end_matches(".adapt.pt");
                        let is_sel = !self.local_adapt.use_base_weights_only
                            && self.local_adapt.selected_adapter.as_deref() == Some(a.as_str());
                        if ui.selectable_label(is_sel, label).clicked() {
                            self.local_adapt.selected_adapter = Some(a.clone());
                            self.local_adapt.use_base_weights_only = false;
                        }
                    }
                });
        });
    }

    /// 1-click "Adapt Locally" control + status/result card rendered in the Glass-Box QA panel.
    pub(crate) fn draw_local_adapt_section(&mut self, ui: &mut egui::Ui) {
        let show_section = self.local_adapt.last_local_job_id.is_some()
            || self.local_adapt.active_adapter.is_some()
            || self.local_adapt.in_flight.is_some()
            || self.local_adapt.last_outcome.is_some()
            || self.local_adapt.last_error.is_some()
            || self.narrow_ai_local_ready;
        if !show_section {
            return;
        }

        ui.separator();
        self.draw_active_adapter_badge(ui);

        let (can_adapt, disabled_tip) = self.local_adapt_readiness();
        let in_flight = self.local_adapt.in_flight.is_some();

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let btn_label = if in_flight {
                "Adapting locally..."
            } else {
                "Adapt Locally"
            };
            let resp = ui.add_enabled(
                can_adapt,
                theme::accent_button(btn_label, theme::EMERALD_SOLID, theme::TEXT_PRIMARY),
            );
            let resp = if let Some(tip) = disabled_tip {
                resp.on_disabled_hover_text(tip)
            } else {
                resp.on_hover_text(
                    "Fine-tune local model adapter from your A/R QA reviews (zero cloud upload)",
                )
            };
            if resp.clicked() {
                self.trigger_local_adapt();
            }
            if in_flight {
                let secs = self
                    .local_adapt
                    .started
                    .map(|t| t.elapsed().as_secs())
                    .unwrap_or(0);
                ui.label(
                    egui::RichText::new(format!(
                        "Adapting locally — zero cloud upload... ({}s)",
                        secs
                    ))
                    .small()
                    .color(theme::ACCENT_CYAN),
                );
            }
        });

        let mut rerun_tile_clicked = false;
        let mut apply_batch_clicked = false;
        let extract_busy = self.narrow_ai_rx.is_some();

        if let Some(outcome) = &self.local_adapt.last_outcome {
            ui.add_space(4.0);
            match outcome {
                AdaptOutcome::Promoted(s) => {
                    let drift_tag = if s.drift_ok() { "OK" } else { "WARN" };
                    let summary = format!(
                        "Adapted ({}) · Margin {:+.3} · Drift {}",
                        s.display_name(),
                        s.margin_gain(),
                        drift_tag
                    );
                    theme::card_frame(Some(theme::ACCENT_EMERALD))
                        .inner_margin(egui::Margin::symmetric(10, 7))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.label(
                                egui::RichText::new(summary)
                                    .small()
                                    .strong()
                                    .color(theme::ACCENT_EMERALD),
                            );
                            ui.add_space(5.0);
                            ui.horizontal_wrapped(|ui| {
                                if ui
                                    .add_enabled(
                                        !extract_busy,
                                        theme::accent_button(
                                            "Re-run Tile",
                                            theme::EMERALD_SOLID,
                                            theme::TEXT_PRIMARY,
                                        ),
                                    )
                                    .on_hover_text(
                                        "Re-run local extraction on this cloud with the promoted adapter",
                                    )
                                    .clicked()
                                {
                                    rerun_tile_clicked = true;
                                }
                                if ui
                                    .add(theme::pill_button("Apply to Batch ->", true))
                                    .on_hover_text(
                                        "Open local Batch Queue to run Miles 2-20 with this adapter",
                                    )
                                    .clicked()
                                {
                                    apply_batch_clicked = true;
                                }
                            });
                        });
                }
                AdaptOutcome::GateRefused(r) => {
                    theme::card_frame(Some(theme::ACCENT_AMBER))
                        .inner_margin(egui::Margin::symmetric(10, 7))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.label(
                                egui::RichText::new("Adaptation refused by safety gate")
                                    .small()
                                    .strong()
                                    .color(theme::ACCENT_AMBER),
                            );
                            ui.label(
                                egui::RichText::new(r.summary_reason())
                                    .small()
                                    .color(theme::TEXT_SECONDARY),
                            );
                        });
                }
            }
        } else if let Some(err) = &self.local_adapt.last_error {
            ui.add_space(4.0);
            ui.label(egui::RichText::new(err).small().color(theme::ACCENT_ROSE));
        }

        if rerun_tile_clicked {
            let wf = self
                .local_adapt
                .last_local_workflow
                .unwrap_or(NarrowAiWorkflow::Corridor);
            self.trigger_narrow_ai(wf, Some(NarrowAiTarget::Local));
        }
        if apply_batch_clicked {
            self.show_narrow_ai = true;
            self.extract_tab = ExtractTab::Batch;
            self.narrow_ai_config.target = NarrowAiTarget::Local;
            self.refresh_narrow_ai_health();
            self.refresh_local_adapters();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;
    use pcc_core::{AdaptGateRefusal, AdaptMetrics, AdaptSuccess, BgKlDrift, QaStatus};

    #[test]
    fn local_adapt_readiness_requires_local_job_and_reviewed_qa_pin() {
        let mut app = test_app(false);
        let (ok, tip) = app.local_adapt_readiness();
        assert!(!ok);
        assert_eq!(
            tip.unwrap(),
            "Run local Roadway or Canopy AI first to enable local adaptation"
        );

        app.local_adapt.last_local_job_id = Some("abcdef0123456789abcdef01".into());
        let (ok, tip) = app.local_adapt_readiness();
        assert!(!ok);
        assert!(tip.unwrap().contains("Review >=1 QA pin"));

        app.qa_queue.set_active_status(QaStatus::Rejected);
        let (ok, tip) = app.local_adapt_readiness();
        assert!(ok);
        assert!(tip.is_none());
    }

    #[test]
    fn effective_adapter_option_and_rpc_adapt_validation() {
        let mut app = test_app(false);
        assert_eq!(app.local_adapt.effective_adapter_option(), None);

        app.local_adapt.selected_adapter = Some("site-b.adapt.pt".into());
        assert_eq!(
            app.local_adapt.effective_adapter_option().as_deref(),
            Some("site-b.adapt.pt")
        );

        app.local_adapt.use_base_weights_only = true;
        assert_eq!(
            app.local_adapt.effective_adapter_option().as_deref(),
            Some("none")
        );

        // pcc.adapt refuses when no local job has run yet.
        let r_no_job = app
            .handle_control_rpc(json!(1), "pcc.adapt", &json!({}))
            .unwrap();
        assert_eq!(r_no_job["error"]["code"], -32000);
        assert!(r_no_job["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Roadway or Canopy"));

        // pcc.adapt rejects invalid param types with -32602.
        let r_bad = app
            .handle_control_rpc(json!(2), "pcc.adapt", &json!({ "activate": "yes" }))
            .unwrap();
        assert_eq!(r_bad["error"]["code"], -32602);
    }

    #[test]
    fn gate_refusal_preserves_previously_active_adapter() {
        let mut app = test_app(false);
        let promoted = AdaptSuccess {
            ok: true,
            promoted: true,
            adapter_id: "corridor-v1".into(),
            adapter_file: "corridor-v1.adapt.pt".into(),
            adapter_path: "/tmp/corridor-v1.adapt.pt".into(),
            adapter_sha256: Some("abc".into()),
            base_model_sha256: Some("def".into()),
            receipt_sha256: Some("ghi".into()),
            active: true,
            n_accepted: 1,
            n_rejected: 1,
            layers: vec!["POLE".into()],
            before_metrics: AdaptMetrics {
                n_targets: 2,
                mean_margin: 0.4,
                ..Default::default()
            },
            after_metrics: AdaptMetrics {
                n_targets: 2,
                mean_margin: 0.82,
                margin_gain: Some(0.42),
                ..Default::default()
            },
            bg_kl_drift: BgKlDrift {
                mean: 0.002,
                max: 0.03,
                max_prob_shift: 0.04,
            },
        };
        app.apply_adapt_result(Ok(AdaptOutcome::Promoted(promoted)));
        assert_eq!(
            app.local_adapt.active_adapter.as_deref(),
            Some("corridor-v1.adapt.pt")
        );
        assert!(app.status_msg.contains("Adapted (corridor-v1)"));
        assert!(app.status_msg.contains("Margin +0.420"));
        assert!(app.status_msg.contains("Drift OK"));

        let refused = AdaptGateRefusal {
            ok: false,
            promoted: false,
            error: "gate rejected".into(),
            reasons: vec!["bg_kl_drift.mean 0.05 > 0.02".into()],
            before_metrics: None,
            after_metrics: None,
            bg_kl_drift: None,
        };
        app.apply_adapt_result(Ok(AdaptOutcome::GateRefused(refused)));
        // Active adapter MUST remain intact after 422 refusal.
        assert_eq!(
            app.local_adapt.active_adapter.as_deref(),
            Some("corridor-v1.adapt.pt")
        );
        assert!(app.status_msg.contains("bg_kl_drift.mean 0.05 > 0.02"));
    }
}
