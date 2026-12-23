use crate::PccApp;
use pcc_core::{
    build_batch_items, probe_engine_health, run_batch_fifo, run_copilot_query,
    submit_narrow_ai_job, BatchItemState, CameraViewArg, ColorModeArg, CopilotContext, CopilotPlan,
    NarrowAiTarget, NarrowAiWorkflow, PccAction, QaStatus, PROFILE_DEPTH_MAX, PROFILE_DEPTH_MIN,
};
use pcc_render::ColorMode;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub(crate) struct ExternalAgentActivity {
    pub(crate) label: String,
    pub(crate) cloud_name: String,
    pub(crate) started: Instant,
    pub(crate) last_heartbeat: Instant,
    pub(crate) ttl: Duration,
}

pub(crate) fn format_external_activity_label(
    act: &ExternalAgentActivity,
    current_cloud: &str,
) -> String {
    if act.cloud_name == current_cloud {
        act.label.clone()
    } else {
        format!("{} (for {})", act.label, act.cloud_name)
    }
}

impl PccApp {
    pub(crate) fn submit_copilot_prompt(&mut self) {
        let prompt = self.copilot_prompt.trim().to_string();
        if prompt.is_empty() {
            return;
        }
        if self.copilot_rx.is_some() {
            self.status_msg = "Copilot is busy — wait for current response".into();
            return;
        }
        let active_lens = match self.color_mode {
            ColorMode::Rgb => "rgb",
            ColorMode::Intensity => "intensity",
            ColorMode::Elevation => "elevation",
            ColorMode::AsprsClass => "asprs",
        };
        let ctx = CopilotContext {
            cloud_name: self.cloud.name.clone(),
            point_count: self.cloud.points.len(),
            crs: self.cloud.crs.clone(),
            origin_world: self.cloud.origin_world.to_array(),
            active_lens: active_lens.to_string(),
            profile_station_x: self.profile_center_x,
            profile_depth: self.profile_depth,
            qa_flags: self.qa_queue.flags.clone(),
        };
        let cfg = self.copilot_config.clone();
        let (tx, rx) = mpsc::channel();
        self.copilot_rx = Some(rx);
        self.copilot_started = Some(Instant::now());
        self.copilot_reply = "Planning actions…".into();
        self.status_msg = format!("Copilot ({}): running…", cfg.model);
        std::thread::spawn(move || {
            let _ = tx.send(run_copilot_query(&cfg, &prompt, &ctx));
        });
    }

    pub(crate) fn apply_copilot_plan(&mut self, plan: CopilotPlan) {
        // Clear any prior staged confirmation before evaluating the new plan.
        self.pending_copilot_qa.clear();

        // Phase 1: Validate ALL QA flag references & ordering BEFORE mutating any state.
        let mut last_focused_id: Option<String> = None;
        for action in &plan.actions {
            match action {
                PccAction::FocusQaFlag { id } => {
                    let exists = self
                        .qa_queue
                        .flags
                        .iter()
                        .any(|f| f.id.eq_ignore_ascii_case(id));
                    if !exists {
                        let msg = format!("Copilot aborted: QA flag '{}' not found", id);
                        self.copilot_reply = msg.clone();
                        self.status_msg = msg;
                        return;
                    }
                    last_focused_id = Some(id.clone());
                }
                PccAction::AcceptQa | PccAction::RejectQa if last_focused_id.is_none() => {
                    let msg = "Copilot aborted: QA decision requires an explicit FocusQaFlag first"
                        .to_string();
                    self.copilot_reply = msg.clone();
                    self.status_msg = msg;
                    return;
                }
                _ => {}
            }
        }

        // Phase 2: Execute validated safe actions; stage QA sign-offs for explicit human click.
        let mut lines_dirty = false;
        let mut focused_id: Option<String> = None;
        for action in plan.actions {
            match action {
                PccAction::SetColorMode { mode } => {
                    self.color_mode = match mode {
                        ColorModeArg::Rgb => ColorMode::Rgb,
                        ColorModeArg::Intensity => ColorMode::Intensity,
                        ColorModeArg::Elevation => ColorMode::Elevation,
                        ColorModeArg::Asprs => ColorMode::AsprsClass,
                    };
                }
                PccAction::HighlightClass { class } => {
                    self.highlight_class = class;
                }
                PccAction::SetCameraView { view } => match view {
                    CameraViewArg::Top => self.camera.set_top_view(),
                    CameraViewArg::Iso => self.camera.set_iso_view(),
                    CameraViewArg::Front => self.camera.set_front_view(),
                    CameraViewArg::Fit => self
                        .camera
                        .fit_bounds(self.cloud.bounds.min_local, self.cloud.bounds.max_local),
                },
                PccAction::FocusQaFlag { id } => {
                    if let Some(idx) = self
                        .qa_queue
                        .flags
                        .iter()
                        .position(|f| f.id.eq_ignore_ascii_case(&id))
                    {
                        self.show_qa = true;
                        self.qa_queue.active_index = idx;
                        focused_id = Some(self.qa_queue.flags[idx].id.clone());
                        self.focus_active_qa();
                    }
                }
                PccAction::AcceptQa => {
                    if let Some(id) = focused_id.clone() {
                        self.pending_copilot_qa.push((id, QaStatus::Accepted));
                    }
                }
                PccAction::RejectQa => {
                    if let Some(id) = focused_id.clone() {
                        self.pending_copilot_qa.push((id, QaStatus::Rejected));
                    }
                }
                PccAction::SetProfile {
                    depth,
                    sync_3d,
                    visible,
                } => {
                    if let Some(v) = visible {
                        self.show_profile = v;
                    }
                    if let Some(d) = depth {
                        self.profile_depth = d.clamp(PROFILE_DEPTH_MIN, PROFILE_DEPTH_MAX);
                    }
                    if let Some(s) = sync_3d {
                        self.profile_sync_3d = s;
                    }
                    self.sync_slice_to_profile();
                    lines_dirty = true;
                }
                PccAction::StepProfile { delta } => {
                    self.step_profile(delta);
                }
                PccAction::ExportDxf => {
                    self.export_dxf_dialog();
                }
            }
        }
        if lines_dirty {
            self.refresh_lines();
        }
        self.copilot_reply = plan.reply.clone();
        self.status_msg = format!("Copilot: {}", plan.reply);
    }

    /// Handle a single live Desktop Control Protocol JSON-RPC call on the UI thread.
    /// Returns `Some(response)` immediately for synchronous commands, or `None` when
    pub(crate) fn refresh_narrow_ai_health(&mut self) {
        if self.narrow_ai_health_rx.is_some() {
            return;
        }
        let url = self.narrow_ai_config.local_url.clone();
        let (tx, rx) = mpsc::channel();
        self.narrow_ai_health_rx = Some(rx);
        std::thread::spawn(move || {
            let _ = tx.send(probe_engine_health(&url, true).reachable);
        });
    }

    pub(crate) fn trigger_narrow_ai(
        &mut self,
        workflow: NarrowAiWorkflow,
        target_override: Option<NarrowAiTarget>,
    ) {
        if self.narrow_ai_rx.is_some() {
            self.status_msg = "A Narrow AI extraction job is already running…".into();
            return;
        }
        let Some(path) = self.cloud.source_path.clone() else {
            let msg = format!(
                "Open a local .las/.laz file first to run {}",
                workflow.display_name()
            );
            self.narrow_ai_last_msg = msg.clone();
            self.status_msg = msg;
            return;
        };
        let mut cfg = self.narrow_ai_config.clone();
        if let Some(t) = target_override {
            cfg.target = t;
        }
        let (tx, rx) = mpsc::channel();
        self.narrow_ai_rx = Some(rx);
        self.narrow_ai_started = Some(Instant::now());
        self.narrow_ai_active_label = workflow.display_name().to_string();
        self.narrow_ai_last_msg = format!("Submitting {}…", workflow.display_name());
        self.status_msg = format!("Running {}…", workflow.display_name());
        std::thread::spawn(move || {
            let _ = tx.send(submit_narrow_ai_job(&cfg, workflow, &path));
        });
    }

    pub(crate) fn start_batch_queue(
        &mut self,
        files: Vec<PathBuf>,
        workflows: Vec<NarrowAiWorkflow>,
        target_override: Option<NarrowAiTarget>,
    ) -> Result<usize, String> {
        if self.batch_rx.is_some() {
            return Err("A batch queue is already running".into());
        }
        if files.is_empty() || workflows.is_empty() {
            return Err("Select at least one file and one Narrow AI workflow".into());
        }
        let items = build_batch_items(&files, &workflows);
        let total = items.len();
        self.batch_items = items.clone();
        let mut cfg = self.narrow_ai_config.clone();
        if let Some(t) = target_override {
            cfg.target = t;
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let (tx, rx) = mpsc::channel();
        self.batch_cancel = Some(cancel);
        self.batch_rx = Some(rx);
        self.batch_started = Some(Instant::now());
        self.status_msg = format!("Batch queue started ({} jobs)…", total);
        std::thread::spawn(move || {
            let _ = run_batch_fifo(&cfg, items, &cancel_worker, |it| {
                let _ = tx.send(it.clone());
            });
        });
        Ok(total)
    }

    pub(crate) fn poll_background_narrow_ai(&mut self) {
        if let Some(rx) = &self.pick_batch_files_rx {
            match rx.try_recv() {
                Ok(Some(paths)) => {
                    self.pick_batch_files_rx = None;
                    for p in paths {
                        if !self.batch_files.contains(&p) {
                            self.batch_files.push(p);
                        }
                    }
                }
                Ok(None) | Err(mpsc::TryRecvError::Disconnected) => {
                    self.pick_batch_files_rx = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
        if let Some(rx) = &self.batch_rx {
            let mut done = false;
            loop {
                match rx.try_recv() {
                    Ok(updated) => {
                        if let Some(slot) = self.batch_items.iter_mut().find(|i| i.id == updated.id)
                        {
                            *slot = updated;
                        }
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        done = true;
                        break;
                    }
                }
            }
            if done {
                self.batch_rx = None;
                self.batch_cancel = None;
                self.batch_started = None;
                let ok = self
                    .batch_items
                    .iter()
                    .filter(|i| i.state == BatchItemState::Completed)
                    .count();
                let err = self
                    .batch_items
                    .iter()
                    .filter(|i| i.state == BatchItemState::Failed)
                    .count();
                self.status_msg = format!(
                    "Batch finished: {} completed, {} failed ({} total)",
                    ok,
                    err,
                    self.batch_items.len()
                );
            }
        }
        if let Some(rx) = &self.narrow_ai_health_rx {
            match rx.try_recv() {
                Ok(ready) => {
                    self.narrow_ai_local_ready = ready;
                    self.narrow_ai_health_rx = None;
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.narrow_ai_health_rx = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
        if let Some(rx) = &self.narrow_ai_rx {
            match rx.try_recv() {
                Ok(Ok(outcome)) => {
                    self.narrow_ai_rx = None;
                    self.narrow_ai_started = None;
                    self.narrow_ai_last_msg = outcome.message.clone();
                    self.status_msg = outcome.message;
                }
                Ok(Err(e)) => {
                    self.narrow_ai_rx = None;
                    self.narrow_ai_started = None;
                    let msg = e.to_string();
                    self.narrow_ai_last_msg = msg.clone();
                    self.status_msg = msg;
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.narrow_ai_rx = None;
                    self.narrow_ai_started = None;
                    self.narrow_ai_last_msg = "Narrow AI worker disconnected".into();
                    self.status_msg = self.narrow_ai_last_msg.clone();
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
    }

    pub(crate) fn poll_background_copilot(&mut self) {
        let state = self.copilot_rx.as_ref().map(|rx| rx.try_recv());
        match state {
            Some(Ok(Ok(plan))) => {
                self.copilot_rx = None;
                self.copilot_started = None;
                self.apply_copilot_plan(plan);
            }
            Some(Ok(Err(err))) => {
                self.copilot_rx = None;
                self.copilot_started = None;
                self.copilot_reply = format!("Error: {}", err);
                self.status_msg = format!("Copilot error: {}", err);
            }
            Some(Err(mpsc::TryRecvError::Disconnected)) => {
                self.copilot_rx = None;
                self.copilot_started = None;
                self.copilot_reply = "Copilot worker terminated unexpectedly".into();
                self.status_msg = self.copilot_reply.clone();
            }
            _ => {}
        }
    }

    pub(crate) fn cancel_active_ai(&mut self) {
        if self.copilot_rx.take().is_some() {
            self.copilot_started = None;
            self.copilot_reply = "Cancelled.".into();
            self.status_msg = "Copilot request cancelled".into();
        }
        if self.narrow_ai_rx.take().is_some() {
            self.narrow_ai_started = None;
            self.narrow_ai_last_msg = "Cancelled.".into();
            self.status_msg = "Narrow AI submission cancelled".into();
        }
        if let Some(cancel) = self.batch_cancel.take() {
            cancel.store(true, Ordering::Relaxed);
            self.status_msg = "Batch queue cancellation requested".into();
        }
        if self.external_agent_activity.take().is_some() {
            self.external_agent_stop_requested = true;
            self.status_msg = "Requested external AI agent stop".into();
        }
    }

    pub(crate) fn expire_stale_external_activity(&mut self, now: Instant) {
        if let Some(act) = &self.external_agent_activity {
            if now.saturating_duration_since(act.last_heartbeat) >= act.ttl {
                self.external_agent_activity = None;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;
    use pcc_core::PointCloud;

    #[test]
    fn apply_copilot_plan_executes_validated_actions_deterministically() {
        let mut app = test_app(false);
        let plan = CopilotPlan {
            reply: "Switched to ASPRS and focused QA-002.".into(),
            actions: vec![
                PccAction::SetColorMode {
                    mode: ColorModeArg::Asprs,
                },
                PccAction::FocusQaFlag {
                    id: "QA-002".into(),
                },
                PccAction::StepProfile { delta: 5.0 },
            ],
        };
        app.apply_copilot_plan(plan);
        assert_eq!(app.color_mode, ColorMode::AsprsClass);
        assert_eq!(app.qa_queue.active_index, 1); // QA-002
        assert!(app.profile_visited);
        assert!(app.status_msg.contains("Switched to ASPRS"));
    }

    #[test]
    fn apply_plan_aborts_accept_when_focus_id_missing() {
        let mut app = test_app(false);
        assert_eq!(app.qa_queue.counts(), (3, 0, 0));
        let plan = CopilotPlan {
            reply: "Accepting QA-999.".into(),
            actions: vec![
                PccAction::FocusQaFlag {
                    id: "QA-999".into(),
                },
                PccAction::AcceptQa,
            ],
        };
        app.apply_copilot_plan(plan);
        // Must abort before AcceptQa so QA-001 is NOT silently accepted.
        assert_eq!(app.qa_queue.counts(), (3, 0, 0));
        assert!(app.status_msg.contains("not found"));
    }

    #[test]
    fn apply_plan_with_accept_before_missing_focus_changes_nothing() {
        let mut app = test_app(false);
        assert_eq!(app.qa_queue.counts(), (3, 0, 0));
        let plan = CopilotPlan {
            reply: "Bad order.".into(),
            actions: vec![
                PccAction::AcceptQa,
                PccAction::FocusQaFlag {
                    id: "QA-999".into(),
                },
            ],
        };
        app.apply_copilot_plan(plan);
        assert_eq!(app.qa_queue.counts(), (3, 0, 0));
        assert!(app.pending_copilot_qa.is_empty());
    }

    #[test]
    fn llm_qa_decision_stages_for_human_confirmation_and_large_step_clamps() {
        let mut app = test_app(false);
        let plan = CopilotPlan {
            reply: "Staged QA-001 acceptance and QA-002 rejection.".into(),
            actions: vec![
                PccAction::FocusQaFlag {
                    id: "QA-001".into(),
                },
                PccAction::AcceptQa,
                PccAction::FocusQaFlag {
                    id: "QA-002".into(),
                },
                PccAction::RejectQa,
                PccAction::StepProfile { delta: 10_000.0 },
            ],
        };
        app.apply_copilot_plan(plan);
        // Must NOT auto-accept into qa_queue without human confirmation click!
        assert_eq!(app.qa_queue.counts(), (3, 0, 0));
        assert_eq!(
            app.pending_copilot_qa,
            vec![
                ("QA-001".into(), QaStatus::Accepted),
                ("QA-002".into(), QaStatus::Rejected),
            ]
        );
        // Large step clamps cleanly to cloud bounds.
        assert_eq!(app.profile_center_x, app.cloud.bounds.max_local[0]);

        // Loading a new cloud must clear staged QA confirmations.
        app.apply_load_result(Ok(PointCloud::demo_corridor()), 5);
        assert!(app.pending_copilot_qa.is_empty());
    }
}
