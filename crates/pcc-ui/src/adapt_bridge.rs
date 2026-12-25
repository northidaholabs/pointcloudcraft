use crate::theme;
use crate::PccApp;
use eframe::egui;
use pcc_core::{
    adapt_local, build_adapt_payload_from_qa, sanitize_adapter_name, AdaptOutcome, AdaptRequest,
};
use std::sync::mpsc::{self, Receiver};
use std::time::Instant;

/// UI state for 1-click Zero-Cloud Local Adaptation (`POST /api/corridor/adapt`).
#[derive(Default)]
pub(crate) struct LocalAdaptState {
    /// Most recent completed local corridor `job_id` for the currently open cloud.
    pub(crate) last_local_job_id: Option<String>,
    /// Active adapter reported by `GET /api/corridor/health` or promoted via `POST /adapt`.
    pub(crate) active_adapter: Option<String>,
    /// When true, `POST /api/corridor/jobs` sends `options.adapter = "none"` to opt out.
    pub(crate) use_base_weights_only: bool,
    /// Non-blocking worker channel while `POST /api/corridor/adapt` is running.
    pub(crate) in_flight: Option<Receiver<pcc_core::Result<AdaptOutcome>>>,
    pub(crate) started: Option<Instant>,
    pub(crate) last_outcome: Option<AdaptOutcome>,
    pub(crate) last_error: Option<String>,
}

impl LocalAdaptState {
    /// Clear per-cloud job/result state when loading a different point cloud while keeping
    /// the local engine's active adapter and user opt-out preference intact.
    pub(crate) fn reset_for_new_cloud(&mut self) {
        self.last_local_job_id = None;
        self.last_outcome = None;
        self.last_error = None;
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
                Some("Run local Roadway Extraction AI first to enable local adaptation"),
            );
        }
        let (_pending, accepted, rejected) = self.qa_queue.counts();
        if accepted + rejected == 0 {
            return (false, Some("Review >=1 QA pin (A/R) to adapt locally"));
        }
        (true, None)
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
                    self.local_adapt.active_adapter = Some(active_label);
                    self.local_adapt.use_base_weights_only = false;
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

    /// Compact active-adapter badge + base-weights opt-out toggle (reused in Review & Extract panels).
    pub(crate) fn draw_active_adapter_badge(&mut self, ui: &mut egui::Ui) {
        let Some(active) = self.local_adapt.active_adapter.clone() else {
            return;
        };
        let display = active.trim_end_matches(".adapt.pt");
        ui.horizontal_wrapped(|ui| {
            let (accent, tint) = if self.local_adapt.use_base_weights_only {
                (theme::ACCENT_AMBER, theme::AMBER_TINT)
            } else {
                (theme::ACCENT_EMERALD, theme::EMERALD_TINT)
            };
            let badge_text = if self.local_adapt.use_base_weights_only {
                format!("Adapter Paused: {}", display)
            } else {
                format!("Adapter: {}", display)
            };
            theme::status_badge(ui, &badge_text, accent, tint);
            ui.checkbox(
                &mut self.local_adapt.use_base_weights_only,
                egui::RichText::new("Use Base Weights Only")
                    .small()
                    .color(theme::TEXT_SECONDARY),
            )
            .on_hover_text(
                "Pass options.adapter = \"none\" on next extraction to run base weights without the active adapter",
            );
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
        assert!(tip.unwrap().contains("Run local Roadway Extraction AI"));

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
