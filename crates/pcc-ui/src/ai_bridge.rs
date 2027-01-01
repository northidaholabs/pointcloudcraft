use crate::palette::GuideStep;
use crate::viewport::compute_class_counts;
use crate::workspace::ReviewTab;
use crate::PccApp;
use pcc_core::{
    apply_asprs_grid_to_cloud, build_batch_items, input_sha256_mismatches, probe_engine_health,
    request_cloud_otp, run_batch_fifo, run_copilot_query, run_narrow_ai_extraction,
    verify_cloud_otp, AsprsGrid, BatchItemState, CameraViewArg, ColorModeArg, CopilotContext,
    CopilotPlan, DxfDocument, ExtractionArtifacts, ExtractionProgress, NarrowAiTarget,
    NarrowAiWorkflow, OtpRequestOutcome, OtpVerifyOutcome, PccAction, QaQueue, QaStatus, Receipt,
    PROFILE_DEPTH_MAX, PROFILE_DEPTH_MIN,
};
use pcc_render::ColorMode;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub(crate) enum NarrowAiWorkerEvent {
    Progress(ExtractionProgress),
    Finished(Box<pcc_core::Result<ExtractionArtifacts>>),
}

pub(crate) enum CloudOtpEvent {
    Requested(pcc_core::Result<OtpRequestOutcome>),
    Verified(pcc_core::Result<OtpVerifyOutcome>),
}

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
            ColorMode::ScalarField => "scalar",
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
            let _ = tx.send(probe_engine_health(&url, true));
        });
    }

    pub(crate) fn request_cloud_otp_async(&mut self) {
        if self.cloud_otp_rx.is_some() {
            return;
        }
        let email = self.cloud_otp_email.trim().to_string();
        let cloud_url = self.narrow_ai_config.cloud_url.clone();
        let (tx, rx) = mpsc::channel();
        self.cloud_otp_rx = Some(rx);
        self.cloud_otp_status = "Sending 6-digit code…".into();
        std::thread::spawn(move || {
            let res = request_cloud_otp(&cloud_url, &email);
            if tx.send(CloudOtpEvent::Requested(res)).is_err() {
                // UI closed before OTP request returned.
            }
        });
    }

    pub(crate) fn verify_cloud_otp_async(&mut self) {
        if self.cloud_otp_rx.is_some() {
            return;
        }
        let email = self.cloud_otp_email.trim().to_string();
        let code = self.cloud_otp_code.trim().to_string();
        let cloud_url = self.narrow_ai_config.cloud_url.clone();
        let (tx, rx) = mpsc::channel();
        self.cloud_otp_rx = Some(rx);
        self.cloud_otp_status = "Verifying 6-digit code…".into();
        std::thread::spawn(move || {
            let res = verify_cloud_otp(&cloud_url, &email, &code);
            if tx.send(CloudOtpEvent::Verified(res)).is_err() {
                // UI closed before OTP verification returned.
            }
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
        if cfg.target != NarrowAiTarget::Cloud {
            cfg.adapter = self.local_adapt.effective_adapter_option();
        }
        let out_dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("pcc_extract"));
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let (tx, rx) = mpsc::channel();
        self.narrow_ai_rx = Some(rx);
        self.narrow_ai_cancel = Some(cancel);
        self.narrow_ai_started = Some(Instant::now());
        self.narrow_ai_started_sha256 = self.cloud.input_sha256.clone();
        self.narrow_ai_active_label = workflow.display_name().to_string();
        self.narrow_ai_progress_text = format!("{} · Submitting…", workflow.display_name());
        self.narrow_ai_last_msg = self.narrow_ai_progress_text.clone();
        self.status_msg = format!("Running {}…", workflow.display_name());
        self.show_narrow_ai = false;
        std::thread::spawn(move || {
            let tx_prog = tx.clone();
            let res = run_narrow_ai_extraction(
                &cfg,
                workflow,
                &path,
                &out_dir,
                &cancel_worker,
                Duration::from_millis(500),
                |prog| {
                    if tx_prog.send(NarrowAiWorkerEvent::Progress(prog)).is_err() {
                        // UI closed during progress reporting.
                    }
                },
            );
            if tx
                .send(NarrowAiWorkerEvent::Finished(Box::new(res)))
                .is_err()
            {
                // UI closed before extraction completed.
            }
        });
    }

    pub(crate) fn apply_extraction_artifacts(&mut self, artifacts: ExtractionArtifacts) {
        self.apply_extraction_artifacts_with_sha(artifacts, None);
    }

    pub(crate) fn apply_extraction_artifacts_with_sha(
        &mut self,
        artifacts: ExtractionArtifacts,
        submitted_input_sha256: Option<String>,
    ) {
        // Guard against stale-cloud race: never overlay artifacts onto a different scan or modified bytes.
        if !artifacts.source_path.as_os_str().is_empty()
            && self.cloud.source_path.as_deref() != Some(artifacts.source_path.as_path())
        {
            let msg = format!(
                "Extraction completed for {}, but a different cloud is now open — results saved on disk",
                artifacts.source_path.display()
            );
            self.narrow_ai_last_msg = msg.clone();
            self.status_msg = msg;
            return;
        }
        if artifacts.job_id != "local-reload"
            && input_sha256_mismatches(
                submitted_input_sha256.as_deref(),
                self.cloud.input_sha256.as_deref(),
            )
        {
            let msg = format!(
                "Extraction completed for {}, but cloud changed on disk (input SHA-256 mismatch) — results saved on disk",
                artifacts.source_path.display()
            );
            self.narrow_ai_last_msg = msg.clone();
            self.status_msg = msg;
            return;
        }

        // Phase 1: Verify local-reload receipt (hard-refuse tampered DXF) & parse artifacts before mutating state.
        let verified_local_receipt = if artifacts.job_id == "local-reload" {
            if let Some(dxf_path) = &artifacts.dxf_path {
                let candidate = artifacts
                    .receipt_path
                    .as_ref()
                    .filter(|p| p.is_file())
                    .cloned()
                    .or_else(|| {
                        let fb = dxf_path.with_extension("receipt.json");
                        fb.is_file().then_some(fb)
                    });
                match candidate {
                    Some(rp) => match Receipt::verify_file_for_dxf(&rp, dxf_path) {
                        Ok(_) => Some(rp),
                        Err(e) => {
                            let msg = format!(
                                "Refused local reload: receipt verification failed ({})",
                                e
                            );
                            self.narrow_ai_last_msg = msg.clone();
                            self.status_msg = msg;
                            return;
                        }
                    },
                    None => None,
                }
            } else {
                None
            }
        } else {
            None
        };

        let loaded_dxf = match &artifacts.dxf_path {
            Some(dxf_path) => match DxfDocument::from_dxf_path(dxf_path) {
                Ok(doc) => Some(doc),
                Err(e) => {
                    let msg = format!("Extraction finished, but DXF load failed: {}", e);
                    self.narrow_ai_last_msg = msg.clone();
                    self.status_msg = msg;
                    return;
                }
            },
            None => None,
        };
        let loaded_qa = match &artifacts.qa_json_path {
            Some(qa_path) => match QaQueue::from_corridor_qa_json(qa_path, self.cloud.origin_world)
            {
                Ok(q) => q,
                Err(e) => {
                    let msg = format!("Extraction finished, but QA JSON load failed: {}", e);
                    self.narrow_ai_last_msg = msg.clone();
                    self.status_msg = msg;
                    return;
                }
            },
            None => QaQueue::default(),
        };
        let loaded_asprs_grid = match &artifacts.asprs_grid_path {
            Some(grid_path) => match AsprsGrid::from_path(grid_path) {
                Ok(grid) => Some(grid),
                Err(e) => {
                    let msg = format!("Extraction finished, but ASPRS grid load failed: {}", e);
                    self.narrow_ai_last_msg = msg.clone();
                    self.status_msg = msg;
                    return;
                }
            },
            None => None,
        };

        // Phase 2: Commit validated DXF + QA + ASPRS segmentation state atomically.
        self.pending_prior_artifacts = None;
        let loaded_dxf_counts = loaded_dxf
            .as_ref()
            .map(|d| (d.polylines.len(), d.points.len()));
        if let Some(doc) = loaded_dxf {
            self.overlay_dxf = Some(doc);
            self.overlay_hidden_layers.clear();
        }
        self.qa_queue = loaded_qa;
        self.undo_stack.clear();
        self.redo_stack.clear();

        let asprs_note = if let Some(grid) = loaded_asprs_grid {
            let classified =
                apply_asprs_grid_to_cloud(&mut self.cloud, &grid, self.overlay_dxf.as_ref());
            self.class_counts = compute_class_counts(&self.cloud.points);
            self.pending_gpu_upload = Some(Arc::clone(&self.cloud.points));
            self.pending_gpu_lod_rebuild = Some(Arc::clone(&self.cloud.points));
            format!(", {} pts ASPRS-classified", classified)
        } else {
            String::new()
        };

        // Phase 3: Use pre-verified receipt on local-reload (never re-sign), or guarantee one on fresh runs.
        let mut receipt_note = String::new();
        let mut final_receipt_path: Option<PathBuf> = None;
        if let Some(dxf_path) = &artifacts.dxf_path {
            let verified_receipt = if artifacts.job_id == "local-reload" {
                Ok(verified_local_receipt)
            } else {
                let expected_dir = dxf_path.parent();
                let server_receipt_ok = artifacts
                    .receipt_path
                    .as_ref()
                    .filter(|rp| rp.is_file() && rp.parent() == expected_dir)
                    .and_then(|rp| Receipt::verify_file(rp).ok().map(|_| rp.clone()));
                match server_receipt_ok {
                    Some(rp) => Ok(Some(rp)),
                    None => {
                        let fallback = dxf_path.with_extension("receipt.json");
                        let model_ver = artifacts
                            .receipt_path
                            .as_ref()
                            .and_then(|rp| Receipt::peek_nilabs_v1_model(rp))
                            .unwrap_or_else(|| format!("nilabs-{}", artifacts.workflow.job_type()));
                        Receipt::build_and_write_with_model(
                            &self.cloud,
                            dxf_path,
                            &self.qa_queue,
                            &fallback,
                            &model_ver,
                        )
                        .map(|_| Some(fallback))
                    }
                }
            };
            match verified_receipt {
                Ok(Some(rp)) => {
                    let name = rp
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("receipt.json");
                    receipt_note = format!(" + {}", name);
                    final_receipt_path = Some(rp);
                }
                Ok(None) => receipt_note = " (unverified local reload)".to_string(),
                Err(e) => receipt_note = format!(" (receipt warning: {})", e),
            }
        }

        // Phase 4: Switch focus straight to Punchcard Review (`A` Accept / `R` Reject).
        self.show_qa = true;
        self.review_tab = if !self.qa_queue.flags.is_empty() {
            ReviewTab::QaFlags
        } else {
            ReviewTab::AllFeatures
        };
        self.guide_step = GuideStep::ReviewQa;
        self.refresh_lines();
        if !self.qa_queue.flags.is_empty() {
            self.focus_active_qa();
        }
        let canopy_banner = crate::adapt_bridge::format_canopy_deliverables(&artifacts);
        let summary = if let Some(ref banner) = canopy_banner {
            format!("{}{}", banner, receipt_note)
        } else {
            match loaded_dxf_counts {
                Some((lines, pts)) => format!(
                    "{} ({} lines, {} pts, {} QA pins{}{})",
                    artifacts.message,
                    lines,
                    pts,
                    self.qa_queue.flags.len(),
                    asprs_note,
                    receipt_note
                ),
                None => format!("{}{}{}", artifacts.message, asprs_note, receipt_note),
            }
        };
        let toast_msg = canopy_banner.unwrap_or_else(|| {
            format!("{} ready for QA review", artifacts.workflow.display_name())
        });
        self.narrow_ai_last_msg = summary.clone();
        self.status_msg = summary.clone();
        self.agent_toast = Some((toast_msg, Instant::now()));

        if artifacts.is_local && artifacts.job_id != "local-reload" {
            self.local_adapt.last_local_job_id = Some(artifacts.job_id.clone());
            self.local_adapt.last_local_workflow = Some(artifacts.workflow);
        }

        if artifacts.job_id != "local-reload" && !artifacts.source_path.as_os_str().is_empty() {
            let attested_sha = submitted_input_sha256.or_else(|| self.cloud.input_sha256.clone());
            self.record_extraction_in_inventory(
                &artifacts,
                final_receipt_path,
                attested_sha,
                summary,
            );
        }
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
        if cfg.target != NarrowAiTarget::Cloud {
            cfg.adapter = self.local_adapt.effective_adapter_option();
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let (tx, rx) = mpsc::channel();
        self.batch_cancel = Some(cancel);
        self.batch_rx = Some(rx);
        self.batch_started = Some(Instant::now());
        self.status_msg = format!("Batch queue started ({} jobs)…", total);
        self.show_narrow_ai = false;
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
        if let Some(rx) = &self.cloud_otp_rx {
            match rx.try_recv() {
                Ok(CloudOtpEvent::Requested(Ok(out))) => {
                    self.cloud_otp_rx = None;
                    self.cloud_otp_code_sent = true;
                    self.cloud_otp_status = out.message;
                }
                Ok(CloudOtpEvent::Requested(Err(e))) => {
                    self.cloud_otp_rx = None;
                    self.cloud_otp_status = e.to_string();
                }
                Ok(CloudOtpEvent::Verified(Ok(out))) => {
                    self.cloud_otp_rx = None;
                    self.narrow_ai_config.token = Some(out.token);
                    self.cloud_credits_remaining = out.credits_remaining;
                    self.cloud_otp_code.clear();
                    self.cloud_otp_code_sent = false;
                    self.cloud_otp_status = out.message.clone();
                    self.status_msg = out.message;
                }
                Ok(CloudOtpEvent::Verified(Err(e))) => {
                    self.cloud_otp_rx = None;
                    self.cloud_otp_status = e.to_string();
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.cloud_otp_rx = None;
                    self.cloud_otp_status = "Cloud OTP worker disconnected".into();
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
        if let Some(rx) = &self.narrow_ai_health_rx {
            match rx.try_recv() {
                Ok(health) => {
                    self.narrow_ai_local_ready = health.reachable;
                    self.narrow_ai_health_rx = None;
                    if health.reachable {
                        self.local_adapt.active_adapter = health.active_adapter;
                        self.refresh_local_adapters();
                    }
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.narrow_ai_health_rx = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
        let mut events = Vec::new();
        let mut disconnected = false;
        if let Some(rx) = &self.narrow_ai_rx {
            loop {
                match rx.try_recv() {
                    Ok(ev) => events.push(ev),
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }
        for ev in events {
            match ev {
                NarrowAiWorkerEvent::Progress(prog) => {
                    let pct_str = prog
                        .percent
                        .map(|p| format!(" ({:.0}%)", p.clamp(0.0, 100.0)))
                        .unwrap_or_default();
                    self.narrow_ai_progress_text = format!("{}{}", prog.message, pct_str);
                    self.narrow_ai_last_msg = self.narrow_ai_progress_text.clone();
                }
                NarrowAiWorkerEvent::Finished(res) => match *res {
                    Ok(artifacts) => {
                        self.narrow_ai_rx = None;
                        self.narrow_ai_cancel = None;
                        self.narrow_ai_started = None;
                        let submitted_sha = self.narrow_ai_started_sha256.take();
                        self.narrow_ai_progress_text.clear();
                        self.apply_extraction_artifacts_with_sha(artifacts, submitted_sha);
                        return;
                    }
                    Err(e) => {
                        self.narrow_ai_rx = None;
                        self.narrow_ai_cancel = None;
                        self.narrow_ai_started = None;
                        self.narrow_ai_started_sha256 = None;
                        self.narrow_ai_progress_text.clear();
                        let msg = e.to_string();
                        self.narrow_ai_last_msg = msg.clone();
                        self.status_msg = msg;
                        return;
                    }
                },
            }
        }
        if disconnected {
            self.narrow_ai_rx = None;
            self.narrow_ai_cancel = None;
            self.narrow_ai_started = None;
            self.narrow_ai_started_sha256 = None;
            self.narrow_ai_progress_text.clear();
            self.narrow_ai_last_msg = "Narrow AI worker disconnected".into();
            self.status_msg = self.narrow_ai_last_msg.clone();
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
        if let Some(cancel) = self.narrow_ai_cancel.take() {
            cancel.store(true, Ordering::Relaxed);
            self.narrow_ai_progress_text = "Cancelling extraction…".into();
            self.narrow_ai_last_msg = "Cancellation requested…".into();
            self.status_msg = "Narrow AI extraction cancellation requested".into();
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
    use pcc_core::{PointCloud, ProcessedRunRecord};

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

    #[test]
    fn extraction_handoff_autoloads_dxf_qa_writes_receipt_and_focuses_punchcard() {
        let mut app = test_app(false);
        app.show_qa = false;
        app.qa_queue = QaQueue::default();

        let dir = std::env::temp_dir().join(format!("pcc_handoff_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        app.inventory_path = Some(dir.join("handoff_inventory.json"));
        let src_scan = dir.join("scan.laz");
        app.cloud.source_path = Some(src_scan.clone());
        app.cloud.input_sha256 = Some("deadbeef".into());
        let dxf_path = dir.join("corridor_out.dxf");
        let qa_path = dir.join("qa_flags.json");
        let bad_receipt = dir.join("bad.receipt.json");
        std::fs::write(&bad_receipt, r#"{"not":"a receipt"}"#).unwrap();

        let mut doc = DxfDocument::default();
        let o = app.cloud.origin_world;
        doc.add_polyline("CURB", vec![[o.x, o.y, o.z], [o.x + 10.0, o.y, o.z]], false)
            .unwrap();
        doc.write_dxf(&dxf_path).unwrap();
        std::fs::write(
            &qa_path,
            format!(
                r#"{{"flagged":[{{"layer":"CURB","kind":"polyline","x":{},"y":{},"z":{},"confidence":0.62,"vertices":2}}]}}"#,
                o.x + 5.0,
                o.y,
                o.z
            ),
        )
        .unwrap();

        // 1. Stale-cloud guard refuses overlaying onto a different scan.
        let stale_artifacts = ExtractionArtifacts {
            job_id: "job_stale".into(),
            workflow: NarrowAiWorkflow::Corridor,
            is_local: true,
            endpoint: "http://127.0.0.1:8787/api/corridor".into(),
            source_path: dir.join("other_scan.laz"),
            dxf_path: Some(dxf_path.clone()),
            qa_json_path: Some(qa_path.clone()),
            receipt_path: None,
            asprs_grid_path: None,
            gpkg_path: None,
            csv_path: None,
            message: "stale".into(),
        };
        app.apply_extraction_artifacts(stale_artifacts);
        assert!(app.overlay_dxf.is_none());
        assert!(!app.show_qa);

        // 2. Matching scan + malformed server receipt regenerates verified receipt with model_version.
        let artifacts = ExtractionArtifacts {
            job_id: "job_handoff_1".into(),
            workflow: NarrowAiWorkflow::Corridor,
            is_local: true,
            endpoint: "http://127.0.0.1:8787/api/corridor".into(),
            source_path: src_scan,
            dxf_path: Some(dxf_path.clone()),
            qa_json_path: Some(qa_path),
            receipt_path: Some(bad_receipt),
            asprs_grid_path: None,
            gpkg_path: None,
            csv_path: None,
            message: "Roadway Extraction AI completed".into(),
        };
        app.apply_extraction_artifacts(artifacts);

        assert!(app.overlay_dxf.is_some());
        assert_eq!(app.overlay_dxf.as_ref().unwrap().polylines.len(), 1);
        assert_eq!(app.qa_queue.flags.len(), 1);
        assert!(app.show_qa);
        assert_eq!(app.review_tab, ReviewTab::QaFlags);
        assert_eq!(app.guide_step, GuideStep::ReviewQa);

        let receipt_path = dxf_path.with_extension("receipt.json");
        let parsed = Receipt::verify_file(&receipt_path).unwrap();
        assert_eq!(parsed.model_version, "nilabs-corridor");
        assert_eq!(parsed.input_sha256.as_deref(), Some("deadbeef"));
        assert!(!parsed.output_sha256.is_empty());
        assert_eq!(parsed.qa_decisions.len(), 1);

        // 2b. Server nilabs-receipt/v1 is handled cleanly and propagates model name without error.
        let server_receipt = dir.join("receipt.json");
        std::fs::write(
            &server_receipt,
            r#"{"schema":"nilabs-receipt/v1","status":"ok","execution":"local","model":"corridor_v2.pt"}"#,
        )
        .unwrap();
        let v1_artifacts = ExtractionArtifacts {
            job_id: "job_handoff_v1".into(),
            workflow: NarrowAiWorkflow::Corridor,
            is_local: true,
            endpoint: "http://127.0.0.1:8787/api/corridor".into(),
            source_path: dir.join("scan.laz"),
            dxf_path: Some(dxf_path.clone()),
            qa_json_path: Some(dir.join("qa_flags.json")),
            receipt_path: Some(server_receipt),
            asprs_grid_path: None,
            gpkg_path: None,
            csv_path: None,
            message: "Roadway Extraction AI completed".into(),
        };
        app.apply_extraction_artifacts(v1_artifacts);
        let parsed_v1 = Receipt::verify_file(&receipt_path).unwrap();
        assert_eq!(parsed_v1.model_version, "corridor_v2.pt");
        assert!(!app.status_msg.contains("receipt warning"));

        // 2c. ASPRS grid artifact classifies points, updates class_counts, and queues GPU re-upload.
        for pt in Arc::make_mut(&mut app.cloud.points).iter_mut() {
            pt.set_classification(0);
        }
        app.cloud.has_classifications = false;
        app.class_counts = [0usize; 32];
        app.pending_gpu_upload = None;
        app.pending_gpu_lod_rebuild = None;

        let grid_path = dir.join("scan-asprs-grid.bin");
        let min_x = app.cloud.bounds.min_local[0] as f64;
        let min_y = app.cloud.bounds.min_local[1] as f64;
        let min_z = app.cloud.bounds.min_local[2] as f64;
        let mut grid_bytes = Vec::new();
        grid_bytes.extend_from_slice(b"PCCASPR1");
        grid_bytes.extend_from_slice(&1000.0f32.to_le_bytes()); // single coarse cell covering demo cloud
        grid_bytes.extend_from_slice(&(o.x + min_x - 1.0).to_le_bytes());
        grid_bytes.extend_from_slice(&(o.y + min_y - 1.0).to_le_bytes());
        grid_bytes.extend_from_slice(&(o.z + min_z).to_le_bytes());
        grid_bytes.extend_from_slice(&1u32.to_le_bytes());
        grid_bytes.extend_from_slice(&0i32.to_le_bytes());
        grid_bytes.extend_from_slice(&0i32.to_le_bytes());
        grid_bytes.extend_from_slice(&0.0f32.to_le_bytes());
        grid_bytes.push(11u8); // Road
        grid_bytes.push(5u8); // Veg
        std::fs::write(&grid_path, &grid_bytes).unwrap();

        let asprs_artifacts = ExtractionArtifacts {
            job_id: "job_handoff_asprs".into(),
            workflow: NarrowAiWorkflow::Corridor,
            is_local: true,
            endpoint: "http://127.0.0.1:8787/api/corridor".into(),
            source_path: dir.join("scan.laz"),
            dxf_path: Some(dxf_path.clone()),
            qa_json_path: Some(dir.join("qa_flags.json")),
            receipt_path: None,
            asprs_grid_path: Some(grid_path),
            gpkg_path: None,
            csv_path: None,
            message: "Roadway Extraction AI completed".into(),
        };
        app.apply_extraction_artifacts(asprs_artifacts);
        assert!(app.cloud.has_classifications);
        assert!(app.class_counts[11] > 0 || app.class_counts[3] > 0 || app.class_counts[5] > 0);
        assert!(app.pending_gpu_upload.is_some());
        assert!(app.pending_gpu_lod_rebuild.is_some());
        assert!(app.status_msg.contains("ASPRS-classified"));

        // 3. Cancel active AI sets narrow_ai_cancel and keeps narrow_ai_rx until worker finishes.
        let cancel = Arc::new(AtomicBool::new(false));
        let (_tx, rx) = mpsc::channel();
        app.narrow_ai_cancel = Some(Arc::clone(&cancel));
        app.narrow_ai_rx = Some(rx);
        app.narrow_ai_progress_text = "Extracting curbs (50%)".into();
        app.cancel_active_ai();
        assert!(cancel.load(Ordering::Relaxed));
        assert!(app.narrow_ai_rx.is_some());
        assert!(app.narrow_ai_progress_text.contains("Cancelling"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn extract_window_auto_closes_on_kickoff_and_stays_open_on_error() {
        let mut app = test_app(false);
        app.show_narrow_ai = true;

        // Demo cloud has no source_path -> error stays visible, window stays open.
        app.trigger_narrow_ai(NarrowAiWorkflow::Corridor, Some(NarrowAiTarget::Local));
        assert!(app.show_narrow_ai);
        assert!(app.narrow_ai_rx.is_none());

        // Empty batch fails validation -> window stays open.
        assert!(app
            .start_batch_queue(
                Vec::new(),
                vec![NarrowAiWorkflow::Corridor],
                Some(NarrowAiTarget::Local)
            )
            .is_err());
        assert!(app.show_narrow_ai);

        // Valid batch kickoff auto-closes the Extract window immediately.
        let started = app.start_batch_queue(
            vec![PathBuf::from("/tmp/pcc_nonexistent_autoclose_test.laz")],
            vec![NarrowAiWorkflow::Corridor],
            Some(NarrowAiTarget::Local),
        );
        assert_eq!(started, Ok(1));
        assert!(!app.show_narrow_ai);
        if let Some(cancel) = app.batch_cancel.take() {
            cancel.store(true, Ordering::Relaxed);
        }
    }

    #[test]
    fn prior_artifacts_auto_detected_and_inventory_recorded_on_apply() {
        let dir = std::env::temp_dir().join(format!("pcc_prior_inv_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let inv_path = dir.join("inventory.json");

        let mut app = test_app(false);
        app.inventory_path = Some(inv_path.clone());
        app.show_qa = false;
        app.qa_queue = QaQueue::default();

        let scan_path = dir.join("corridor_tile.laz");
        let dxf_path = dir.join("corridor_tile.dxf");
        let qa_path = dir.join("corridor_tile-qa.json");
        let grid_path = dir.join("corridor_tile-asprs-grid.bin");
        std::fs::write(&scan_path, b"laz").unwrap();

        let o = app.cloud.origin_world;
        let mut doc = DxfDocument::default();
        doc.add_polyline("CURB", vec![[o.x, o.y, o.z], [o.x + 8.0, o.y, o.z]], false)
            .unwrap();
        doc.write_dxf(&dxf_path).unwrap();
        std::fs::write(
            &qa_path,
            format!(
                r#"{{"flagged":[{{"layer":"CURB","kind":"polyline","x":{},"y":{},"z":{},"confidence":0.55,"vertices":2}}]}}"#,
                o.x + 4.0,
                o.y,
                o.z
            ),
        )
        .unwrap();

        let min_x = app.cloud.bounds.min_local[0] as f64;
        let min_y = app.cloud.bounds.min_local[1] as f64;
        let min_z = app.cloud.bounds.min_local[2] as f64;
        let mut grid_bytes = Vec::new();
        grid_bytes.extend_from_slice(b"PCCASPR1");
        grid_bytes.extend_from_slice(&1000.0f32.to_le_bytes());
        grid_bytes.extend_from_slice(&(o.x + min_x - 1.0).to_le_bytes());
        grid_bytes.extend_from_slice(&(o.y + min_y - 1.0).to_le_bytes());
        grid_bytes.extend_from_slice(&(o.z + min_z).to_le_bytes());
        grid_bytes.extend_from_slice(&1u32.to_le_bytes());
        grid_bytes.extend_from_slice(&0i32.to_le_bytes());
        grid_bytes.extend_from_slice(&0i32.to_le_bytes());
        grid_bytes.extend_from_slice(&0.0f32.to_le_bytes());
        grid_bytes.push(11u8);
        grid_bytes.push(5u8);
        std::fs::write(&grid_path, &grid_bytes).unwrap();

        // 1. check_prior_artifacts_for_open_cloud detects sibling DXF + QA + ASPRS.
        for pt in Arc::make_mut(&mut app.cloud.points).iter_mut() {
            pt.set_classification(0);
        }
        app.cloud.has_classifications = false;
        app.cloud.source_path = Some(scan_path.clone());
        app.cloud.input_sha256 = Some("feedface1234".into());
        app.check_prior_artifacts_for_open_cloud();
        let pending = app
            .pending_prior_artifacts
            .as_ref()
            .expect("should discover sibling DXF + QA + ASPRS");
        assert_eq!(pending.job_id, "local-reload");
        assert_eq!(pending.dxf_path.as_deref(), Some(dxf_path.as_path()));
        assert_eq!(pending.qa_json_path.as_deref(), Some(qa_path.as_path()));
        assert_eq!(
            pending.asprs_grid_path.as_deref(),
            Some(grid_path.as_path())
        );

        // 2. load_pending_prior_artifacts applies them cleanly without GPU re-run or duplicate inventory write.
        app.load_pending_prior_artifacts();
        assert!(app.pending_prior_artifacts.is_none());
        assert_eq!(app.overlay_dxf.as_ref().unwrap().polylines.len(), 1);
        assert_eq!(app.qa_queue.flags.len(), 1);
        assert!(app.cloud.has_classifications);
        assert!(!inv_path.exists());

        // 3. apply_extraction_artifacts from a real run persists to PCC_INVENTORY_PATH and refreshes inventory_runs.
        let real_artifacts = ExtractionArtifacts {
            job_id: "job_real_42".into(),
            workflow: NarrowAiWorkflow::Corridor,
            is_local: true,
            endpoint: "http://127.0.0.1:8787/api/corridor".into(),
            source_path: scan_path.clone(),
            dxf_path: Some(dxf_path.clone()),
            qa_json_path: Some(qa_path.clone()),
            receipt_path: None,
            asprs_grid_path: Some(grid_path.clone()),
            gpkg_path: None,
            csv_path: None,
            message: "Roadway Extraction AI completed".into(),
        };
        app.apply_extraction_artifacts(real_artifacts);
        assert!(inv_path.is_file());
        assert_eq!(app.inventory_runs.len(), 1);
        assert_eq!(app.inventory_runs[0].job_id, "job_real_42");
        assert_eq!(app.inventory_runs[0].cloud_path, scan_path);
        assert_eq!(
            app.inventory_runs[0].input_sha256.as_deref(),
            Some("feedface1234")
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn local_reload_never_resigns_tampered_dxf_receipt() {
        let dir = std::env::temp_dir().join(format!("pcc_tamper_reload_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut app = test_app(false);
        app.inventory_path = Some(dir.join("inventory.json"));
        let scan_path = dir.join("corridor_tamper.laz");
        let dxf_path = dir.join("corridor_tamper.dxf");
        std::fs::write(&scan_path, b"laz").unwrap();
        app.cloud.source_path = Some(scan_path.clone());
        app.cloud.input_sha256 = Some("1111222233334444".into());

        let o = app.cloud.origin_world;
        let mut doc = DxfDocument::default();
        doc.add_polyline("CURB", vec![[o.x, o.y, o.z], [o.x + 8.0, o.y, o.z]], false)
            .unwrap();
        doc.write_dxf(&dxf_path).unwrap();

        // 1. Real extraction run writes a valid verified receipt.
        let real_artifacts = ExtractionArtifacts {
            job_id: "job_orig_1".into(),
            workflow: NarrowAiWorkflow::Corridor,
            is_local: true,
            endpoint: "http://127.0.0.1:8787/api/corridor".into(),
            source_path: scan_path.clone(),
            dxf_path: Some(dxf_path.clone()),
            qa_json_path: None,
            receipt_path: None,
            asprs_grid_path: None,
            gpkg_path: None,
            csv_path: None,
            message: "Roadway Extraction AI completed".into(),
        };
        app.apply_extraction_artifacts(real_artifacts);
        let receipt_path = dxf_path.with_extension("receipt.json");
        let original_receipt_bytes = std::fs::read(&receipt_path).unwrap();
        Receipt::verify_file_for_dxf(&receipt_path, &dxf_path).unwrap();

        // 2. Tamper with DXF bytes on disk (still valid DXF, different bytes/hash).
        let mut tampered_doc = DxfDocument::default();
        tampered_doc
            .add_polyline("CURB", vec![[o.x, o.y, o.z], [o.x + 12.0, o.y, o.z]], false)
            .unwrap();
        tampered_doc.write_dxf(&dxf_path).unwrap();

        // 3. Reload via pending prior artifacts: hard-refuse tampered DXF without mutating state or receipt.
        app.overlay_dxf = None;
        app.check_prior_artifacts_for_open_cloud();
        assert!(app.pending_prior_artifacts.is_some());
        app.load_pending_prior_artifacts();

        assert!(
            app.overlay_dxf.is_none(),
            "tampered DXF must be refused before committing overlay_dxf"
        );
        assert_eq!(
            std::fs::read(&receipt_path).unwrap(),
            original_receipt_bytes,
            "local-reload must never re-sign or overwrite receipt.json"
        );
        assert!(
            app.status_msg.contains("Refused") && app.status_msg.contains("verification failed"),
            "status_msg should report refusal/verification failure, got: {}",
            app.status_msg
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_inventory_run_refuses_mismatched_input_sha256() {
        let dir = std::env::temp_dir().join(format!("pcc_sha_mismatch_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut app = test_app(false);
        app.inventory_path = Some(dir.join("inventory.json"));
        let scan_path = dir.join("scan_changed.laz");
        let dxf_path = dir.join("scan_changed.dxf");
        std::fs::write(&scan_path, b"laz").unwrap();

        let o = app.cloud.origin_world;
        let mut doc = DxfDocument::default();
        doc.add_polyline("CURB", vec![[o.x, o.y, o.z], [o.x + 5.0, o.y, o.z]], false)
            .unwrap();
        doc.write_dxf(&dxf_path).unwrap();

        app.cloud.source_path = Some(scan_path.clone());
        app.cloud.input_sha256 = Some("bbbbbbbbbbbbbbbb".into());
        app.overlay_dxf = None;

        let rec = ProcessedRunRecord {
            timestamp_unix: 1_700_000_000,
            workflow: "corridor".into(),
            workflow_label: "Roadway Extraction AI".into(),
            is_local: true,
            job_id: "job_old".into(),
            cloud_path: scan_path,
            input_sha256: Some("aaaaaaaaaaaaaaaa".into()),
            dxf_path: Some(dxf_path),
            qa_json_path: None,
            asprs_grid_path: None,
            receipt_path: None,
            summary: "Prior run".into(),
        };

        app.open_inventory_run(rec);
        assert!(app.overlay_dxf.is_none());
        assert!(
            app.status_msg.to_ascii_lowercase().contains("mismatch"),
            "status_msg should mention mismatch, got: {}",
            app.status_msg
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn queued_inventory_run_refused_when_cloud_sha_absent_but_record_sha_present() {
        let dir =
            std::env::temp_dir().join(format!("pcc_queued_sha_absent_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut app = test_app(false);
        app.inventory_path = Some(dir.join("inventory.json"));
        let scan_path = dir.join("unhashed_scan.laz");
        let dxf_path = dir.join("unhashed_scan.dxf");
        std::fs::write(&scan_path, b"laz").unwrap();

        let o = app.cloud.origin_world;
        let mut doc = DxfDocument::default();
        doc.add_polyline("CURB", vec![[o.x, o.y, o.z], [o.x + 5.0, o.y, o.z]], false)
            .unwrap();
        doc.write_dxf(&dxf_path).unwrap();

        let rec = ProcessedRunRecord {
            timestamp_unix: 1_700_000_000,
            workflow: "corridor".into(),
            workflow_label: "Roadway Extraction AI".into(),
            is_local: true,
            job_id: "job_sha_bound".into(),
            cloud_path: scan_path.clone(),
            input_sha256: Some("aaaaaaaaaaaaaaaa".into()),
            dxf_path: Some(dxf_path),
            qa_json_path: None,
            asprs_grid_path: None,
            receipt_path: None,
            summary: "Prior run".into(),
        };

        // Queue artifacts as if open_inventory_run triggered an async load, then open the cloud
        // with input_sha256 = None and drain queued_artifacts_for_cloud.
        app.queued_artifacts_for_cloud = Some((
            scan_path.clone(),
            rec.input_sha256.clone(),
            rec.to_extraction_artifacts(),
        ));
        app.cloud.source_path = Some(scan_path);
        app.cloud.input_sha256 = None;
        app.overlay_dxf = None;

        app.check_prior_artifacts_for_open_cloud();
        assert!(app.overlay_dxf.is_none());
        assert!(app.queued_artifacts_for_cloud.is_none());
        assert!(
            app.status_msg.to_ascii_lowercase().contains("mismatch"),
            "status_msg should mention mismatch, got: {}",
            app.status_msg
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn extraction_finished_after_same_path_reload_with_new_sha_is_refused() {
        let dir = std::env::temp_dir().join(format!("pcc_stale_sha_finish_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut app = test_app(false);
        app.inventory_path = Some(dir.join("inventory.json"));
        let scan_path = dir.join("corridor_reload.laz");
        let dxf_path = dir.join("corridor_reload.dxf");
        std::fs::write(&scan_path, b"laz").unwrap();

        let o = app.cloud.origin_world;
        let mut doc = DxfDocument::default();
        doc.add_polyline("CURB", vec![[o.x, o.y, o.z], [o.x + 6.0, o.y, o.z]], false)
            .unwrap();
        doc.write_dxf(&dxf_path).unwrap();

        // Simulate kickoff with SHA "aaaa...", then same-path reload with new SHA "bbbb..."
        // before the worker finishes.
        app.cloud.source_path = Some(scan_path.clone());
        app.cloud.input_sha256 = Some("bbbbbbbbbbbbbbbb".into());
        app.overlay_dxf = None;

        let (tx, rx) = mpsc::channel();
        app.narrow_ai_rx = Some(rx);
        app.narrow_ai_started_sha256 = Some("aaaaaaaaaaaaaaaa".into());
        let artifacts = ExtractionArtifacts {
            job_id: "job_stale_sha".into(),
            workflow: NarrowAiWorkflow::Corridor,
            is_local: true,
            endpoint: "http://127.0.0.1:8787/api/corridor".into(),
            source_path: scan_path,
            dxf_path: Some(dxf_path),
            qa_json_path: None,
            receipt_path: None,
            asprs_grid_path: None,
            gpkg_path: None,
            csv_path: None,
            message: "Roadway Extraction AI completed".into(),
        };
        tx.send(NarrowAiWorkerEvent::Finished(Box::new(Ok(artifacts))))
            .unwrap();

        app.poll_background_narrow_ai();
        assert!(app.overlay_dxf.is_none());
        assert!(app.narrow_ai_started_sha256.is_none());
        assert!(
            app.status_msg.to_ascii_lowercase().contains("mismatch"),
            "status_msg should report stale SHA mismatch, got: {}",
            app.status_msg
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn canopy_local_extraction_enables_local_adapt_and_names_deliverables() {
        let dir = std::env::temp_dir().join(format!("pcc_canopy_toast_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut app = test_app(false);
        app.inventory_path = Some(dir.join("inventory.json"));
        let scan_path = dir.join("plot.laz");
        let dxf_path = dir.join("trees.dxf");
        let gpkg_path = dir.join("trees.gpkg");
        let csv_path = dir.join("trees.csv");
        std::fs::write(&scan_path, b"laz").unwrap();
        std::fs::write(&gpkg_path, b"gpkg").unwrap();
        std::fs::write(&csv_path, b"id,h\n1,20\n").unwrap();

        let o = app.cloud.origin_world;
        let mut doc = DxfDocument::default();
        doc.add_point("TREE", [o.x, o.y, o.z]).unwrap();
        doc.write_dxf(&dxf_path).unwrap();

        app.cloud.source_path = Some(scan_path.clone());
        let artifacts = ExtractionArtifacts {
            job_id: "job_canopy_local_1".into(),
            workflow: NarrowAiWorkflow::Canopy,
            is_local: true,
            endpoint: "http://127.0.0.1:8787/api/corridor".into(),
            source_path: scan_path,
            dxf_path: Some(dxf_path),
            qa_json_path: None,
            receipt_path: None,
            asprs_grid_path: None,
            gpkg_path: Some(gpkg_path),
            csv_path: Some(csv_path),
            message: "Canopy & Tree AI completed".into(),
        };
        app.apply_extraction_artifacts(artifacts);

        assert_eq!(
            app.local_adapt.last_local_job_id.as_deref(),
            Some("job_canopy_local_1")
        );
        assert_eq!(
            app.local_adapt.last_local_workflow,
            Some(NarrowAiWorkflow::Canopy)
        );
        assert!(app
            .status_msg
            .contains("Canopy AI ready · trees.gpkg + trees.csv + DXF"));
        assert_eq!(
            app.agent_toast.as_ref().map(|(s, _)| s.as_str()),
            Some("Canopy AI ready · trees.gpkg + trees.csv + DXF")
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
