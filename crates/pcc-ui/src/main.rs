mod adapt_bridge;
mod ai_bridge;
mod cli_args;
mod control_server;
mod copc_bridge;
mod export_actions;
mod file_actions;
mod inventory_bridge;
mod loaders;
mod model_update_banner;
mod native_bridge;
mod palette;
mod panels;
mod profile;
mod profile_dxf;
mod profile_rpc;
mod render_settings;
mod rpc_actions;
mod rpc_export;
mod rpc_gcp;
mod rpc_handlers;
mod rpc_surface;
mod rpc_survey;
mod rpc_tiles;
mod rpc_ui;
mod spatial_bridge;
mod theme;
mod update_bridge;
mod viewport;
mod workspace;
mod x9_bridge;
use adapt_bridge::LocalAdaptState;
use ai_bridge::{CloudOtpEvent, ExternalAgentActivity, NarrowAiWorkerEvent};
use control_server::{spawn_control_server, ControlEnvelope};
use eframe::egui;
use loaders::InFlightLoad;
use palette::GuideStep;
use panels::extract::ExtractTab;
use pcc_core::{
    control_port_from_env, BatchQueueItem, CloudPointGpu, CopilotConfig, CopilotPlan, DxfDocument,
    DxfPoint3d, DxfPolyline3d, EngineHealth, ExtractionArtifacts, FeatureReviewStatus,
    NarrowAiConfig, PointCloud, PointMeasurement, ProcessedRunRecord, QaQueue, QaStatus,
};
use pcc_render::{ColorMode, LineVertexGpu, OrbitCamera, PointCloudRenderer, SliceBox};
use profile::{InFlightProfile, ProfileCacheKey, ProfileSample, ProfileSectionState};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::{
    atomic::AtomicBool,
    mpsc::{Receiver, Sender},
    Arc,
};
use std::time::Instant;
use viewport::{compute_class_counts, INTERACTIVE_REFINE_DELAY};
use workspace::{QaStatusFilter, ReviewTab, UndoSnapshot};

struct PccApp {
    cloud: PointCloud,
    units: panels::units_popover::UnitsState,
    pending_gpu_upload: Option<Arc<Vec<CloudPointGpu>>>,
    pending_gpu_clear: bool,
    pending_gpu_chunks: Vec<Vec<CloudPointGpu>>,
    pending_gpu_lod_rebuild: Option<Arc<Vec<CloudPointGpu>>>,
    pending_lines_upload: Option<Arc<[LineVertexGpu]>>,
    startup_load_pending: bool,
    camera: OrbitCamera,
    color_mode: ColorMode,
    highlight_class: Option<u8>,
    class_mask: u32,
    class_counts: [usize; 32],
    show_grid: bool,
    measure_mode: bool,
    measure_dxf_snap: bool,
    measure_points: Vec<PointMeasurement>,
    draft_mode: bool,
    draft_layer: String,
    draft_active: Vec<[f64; 3]>,
    draft_closed: bool,
    drafted_polylines: Vec<DxfPolyline3d>,
    drop_point_mode: bool,
    drop_point_layer: String,
    custom_layers: Vec<String>,
    custom_layer_input: String,
    added_points: Vec<DxfPoint3d>,
    fence: panels::fence_tool::FenceState,
    crop: panels::crop_segment::CropSegmentState,
    feature_reviews: BTreeMap<String, FeatureReviewStatus>,
    review_tab: ReviewTab,
    active_feature_id: Option<String>,
    inline_edit: panels::inline_edit::InlineEditState,
    scroll_to_active_review: bool,
    undo_stack: Vec<UndoSnapshot>,
    redo_stack: Vec<UndoSnapshot>,
    point_size: f32,
    auto_point_size: bool,
    intensity_range: [f32; 2],
    practitioner_fx: panels::quick_controls::PractitionerFxState,
    edl_enabled: bool,
    compute_raster: bool,
    fast_orbit_lod: bool,
    drag_res_scale: bool,
    render_prefs: render_settings::RenderSettingsState,
    spatial: spatial_bridge::SpatialIndexState,
    copc: copc_bridge::CopcStreamState,
    slice: SliceBox,
    show_slicer: bool,
    show_profile: bool,
    profile_visited: bool,
    profile_center_x: f32,
    profile_depth: f32,
    profile_step: f32,
    profile_sync_3d: bool,
    profile_measure: profile_dxf::ProfileMeasureState,
    section: ProfileSectionState,
    show_qa: bool,
    qa_queue: QaQueue,
    qa_status_filter: QaStatusFilter,
    overlay_dxf: Option<DxfDocument>,
    overlay_hidden_layers: BTreeSet<String>,
    show_palette: bool,
    palette_query: String,
    show_copilot: bool,
    show_narrow_ai: bool,
    show_mcp_connect: bool,
    extract_tab: ExtractTab,
    pending_prior_artifacts: Option<ExtractionArtifacts>,
    queued_artifacts_for_cloud: Option<(PathBuf, Option<String>, ExtractionArtifacts)>,
    pub(crate) inventory_path: Option<PathBuf>,
    inventory_runs: Vec<ProcessedRunRecord>,
    narrow_ai_config: NarrowAiConfig,
    narrow_ai_local_ready: bool,
    narrow_ai_health_rx: Option<Receiver<EngineHealth>>,
    local_adapt: LocalAdaptState,
    native_ai: native_bridge::NativeAiState,
    model_update: model_update_banner::ModelUpdateBannerState,
    x9_scanner: x9_bridge::X9ScannerState,
    gcp: panels::gcp_panel::GcpPanelState,
    surface: panels::surface_panel::SurfaceState,
    survey: panels::survey_state::SurveyEngineeringState,
    narrow_ai_rx: Option<Receiver<NarrowAiWorkerEvent>>,
    narrow_ai_cancel: Option<Arc<AtomicBool>>,
    narrow_ai_started: Option<Instant>,
    narrow_ai_started_sha256: Option<String>,
    narrow_ai_active_label: String,
    narrow_ai_progress_text: String,
    narrow_ai_last_msg: String,
    cloud_otp_email: String,
    cloud_otp_code: String,
    cloud_otp_code_sent: bool,
    cloud_otp_status: String,
    cloud_otp_rx: Option<Receiver<CloudOtpEvent>>,
    cloud_api_key_input: String,
    cloud_credits_remaining: Option<u32>,
    batch_files: Vec<PathBuf>,
    batch_wf_corridor: bool,
    batch_wf_canopy: bool,
    batch_items: Vec<BatchQueueItem>,
    batch_rx: Option<Receiver<BatchQueueItem>>,
    batch_cancel: Option<Arc<AtomicBool>>,
    batch_started: Option<Instant>,
    pick_batch_files_rx: Option<Receiver<Option<Vec<PathBuf>>>>,
    copilot_prompt: String,
    copilot_reply: String,
    copilot_config: CopilotConfig,
    copilot_rx: Option<Receiver<pcc_core::Result<CopilotPlan>>>,
    copilot_started: Option<Instant>,
    /// Brief activity toast for external MCP / control-socket agent actions.
    agent_toast: Option<(String, Instant)>,
    /// Persistent external agent activity indicator (heartbeat TTL auto-expires crashed agents).
    external_agent_activity: Option<ExternalAgentActivity>,
    /// Set true when user clicks Stop on external agent banner so MCP agents halt cleanly.
    external_agent_stop_requested: bool,
    /// Staged LLM-proposed QA decisions awaiting human click confirmation.
    pending_copilot_qa: Vec<(String, QaStatus)>,
    show_guide: bool,
    guide_step: GuideStep,
    exported_once: bool,
    status_msg: String,
    profile_cache: Option<(ProfileCacheKey, ProfileSample)>,
    profile_inflight: Option<InFlightProfile>,
    profile_queued_key: Option<(ProfileCacheKey, usize)>,
    profile_recomputes: usize,
    screenshot_out: Option<PathBuf>,
    screenshot_frames: u32,
    screenshot_requested: bool,
    rpc_screenshot_reply: Option<(Value, PathBuf, Instant, Sender<Value>)>,
    window_size: [f32; 2],
    control_port: Option<u16>,
    control_rx: Option<Receiver<ControlEnvelope>>,
    pick_file_rx: Option<Receiver<Option<PathBuf>>>,
    save_file_rx: Option<Receiver<Option<(pcc_core::SurveyExportFormat, PathBuf)>>>,
    file_dialogs: file_actions::FileDialogState,
    loading: Option<InFlightLoad>,
    tiles: loaders::MultiTileState,
    export_rx: Option<Receiver<Result<String, String>>>,
    last_frame: Instant,
    last_camera_interaction: Option<Instant>,
    fps_ema: f32,
    update_check: update_bridge::UpdateCheckState,
}

impl PccApp {
    fn new(
        cc: &eframe::CreationContext<'_>,
        initial_path: Option<PathBuf>,
        screenshot_out: Option<PathBuf>,
        offline: bool,
        render_prefs: render_settings::RenderSettingsState,
        adaptive_lod: bool,
    ) -> Self {
        theme::apply_spatial_studio_theme(&cc.egui_ctx);

        if let Some(render_state) = &cc.wgpu_render_state {
            let renderer =
                PointCloudRenderer::new(&render_state.device, render_state.target_format);
            render_state
                .renderer
                .write()
                .callback_resources
                .insert(renderer);
        }

        let cloud = PointCloud::demo_corridor();
        let mut camera = OrbitCamera::default();
        camera.fit_bounds(cloud.bounds.min_local, cloud.bounds.max_local);

        let profile_center_x = (cloud.bounds.min_local[0] + cloud.bounds.max_local[0]) * 0.5;
        let profile_depth = 2.0f32;
        let slice = SliceBox {
            enabled: false,
            min: cloud.bounds.min_local,
            max: cloud.bounds.max_local,
        };
        let has_initial = initial_path.is_some();
        let qa_queue = (!has_initial)
            .then(QaQueue::demo_corridor_flags)
            .unwrap_or_default();
        let pending_gpu_upload = (!has_initial).then(|| Arc::clone(&cloud.points));
        let pending_lines_upload = None;

        let (control_port, control_rx) =
            spawn_control_server(control_port_from_env(), cc.egui_ctx.clone()).unzip();
        let screenshot_mode = screenshot_out.is_some();

        let class_counts = if has_initial {
            [0usize; 32]
        } else {
            compute_class_counts(&cloud.points)
        };
        let mut app = Self {
            units: panels::units_popover::UnitsState::new(&cloud.crs),
            cloud,
            pending_gpu_upload,
            pending_gpu_clear: false,
            pending_gpu_chunks: Vec::new(),
            pending_gpu_lod_rebuild: None,
            pending_lines_upload,
            startup_load_pending: has_initial,
            camera,
            color_mode: ColorMode::Rgb,
            highlight_class: None,
            class_mask: u32::MAX,
            class_counts,
            show_grid: true,
            measure_mode: false,
            measure_dxf_snap: true,
            measure_points: Vec::new(),
            draft_mode: false,
            draft_layer: "CURB".to_string(),
            draft_active: Vec::new(),
            draft_closed: false,
            drafted_polylines: Vec::new(),
            drop_point_mode: false,
            drop_point_layer: "POLE".to_string(),
            custom_layers: Vec::new(),
            custom_layer_input: String::new(),
            added_points: Vec::new(),
            fence: Default::default(),
            crop: Default::default(),
            feature_reviews: BTreeMap::new(),
            review_tab: ReviewTab::QaFlags,
            active_feature_id: None,
            inline_edit: Default::default(),
            scroll_to_active_review: false,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            point_size: 2.6,
            auto_point_size: true,
            intensity_range: [0.0, 1.0],
            practitioner_fx: Default::default(),
            edl_enabled: true,
            compute_raster: false,
            fast_orbit_lod: false,
            drag_res_scale: true,
            render_prefs,
            spatial: spatial_bridge::SpatialIndexState {
                sse_lod_enabled: adaptive_lod,
                ..Default::default()
            },
            copc: copc_bridge::CopcStreamState::default(),
            slice,
            show_slicer: false,
            show_profile: true,
            profile_visited: false,
            profile_center_x,
            profile_depth,
            profile_step: 5.0,
            profile_sync_3d: false,
            profile_measure: Default::default(),
            section: ProfileSectionState::default(),
            show_qa: true,
            qa_queue,
            qa_status_filter: QaStatusFilter::All,
            overlay_dxf: None,
            overlay_hidden_layers: BTreeSet::new(),
            show_palette: false,
            palette_query: String::new(),
            show_copilot: false,
            show_narrow_ai: false,
            show_mcp_connect: false,
            extract_tab: ExtractTab::Single,
            pending_prior_artifacts: None,
            queued_artifacts_for_cloud: None,
            inventory_path: pcc_core::default_inventory_path().ok(),
            inventory_runs: Vec::new(),
            narrow_ai_config: NarrowAiConfig::from_env(),
            narrow_ai_local_ready: false,
            narrow_ai_health_rx: None,
            local_adapt: LocalAdaptState::default(),
            native_ai: native_bridge::NativeAiState::detect(),
            model_update: model_update_banner::ModelUpdateBannerState::default(),
            x9_scanner: x9_bridge::X9ScannerState::default(),
            gcp: panels::gcp_panel::GcpPanelState::default(),
            surface: panels::surface_panel::SurfaceState::default(),
            survey: Default::default(),
            narrow_ai_rx: None,
            narrow_ai_cancel: None,
            narrow_ai_started: None,
            narrow_ai_started_sha256: None,
            narrow_ai_active_label: String::new(),
            narrow_ai_progress_text: String::new(),
            narrow_ai_last_msg: String::new(),
            cloud_otp_email: String::new(),
            cloud_otp_code: String::new(),
            cloud_otp_code_sent: false,
            cloud_otp_status: String::new(),
            cloud_otp_rx: None,
            cloud_api_key_input: String::new(),
            cloud_credits_remaining: None,
            batch_files: Vec::new(),
            batch_wf_corridor: true,
            batch_wf_canopy: true,
            batch_items: Vec::new(),
            batch_rx: None,
            batch_cancel: None,
            batch_started: None,
            pick_batch_files_rx: None,
            copilot_prompt: String::new(),
            copilot_reply: String::new(),
            copilot_config: CopilotConfig::from_env(),
            copilot_rx: None,
            copilot_started: None,
            agent_toast: None,
            external_agent_activity: None,
            external_agent_stop_requested: false,
            pending_copilot_qa: Vec::new(),
            show_guide: !has_initial,
            guide_step: GuideStep::Inspect,
            exported_once: false,
            status_msg: "Ready · Drop any .las/.laz onto the viewport · Keys 1-4 Lenses · [ / ] Step Profile".into(),
            profile_cache: None,
            profile_inflight: None,
            profile_queued_key: None,
            profile_recomputes: 0,
            screenshot_out,
            screenshot_frames: 0,
            screenshot_requested: false,
            rpc_screenshot_reply: None,
            window_size: [1400.0, 880.0],
            control_port,
            control_rx,
            pick_file_rx: None,
            save_file_rx: None,
            file_dialogs: file_actions::FileDialogState::default(),
            loading: None,
            tiles: loaders::MultiTileState::default(),
            export_rx: None,
            last_frame: Instant::now(),
            last_camera_interaction: None,
            fps_ema: 60.0,
            update_check: update_bridge::UpdateCheckState::from_runtime(offline, screenshot_mode),
        };
        app.init_startup_lines(has_initial);
        app.local_adapt.detected_launcher = pcc_core::detect_local_engine_launcher();
        app.refresh_inventory();
        app.maybe_start_update_check(cc.egui_ctx.clone());
        if let Some(path) = initial_path {
            app.load_cloud_path(path);
        }
        app
    }

    pub(crate) fn init_startup_lines(&mut self, has_initial: bool) {
        self.reset_crop_scene_for_cloud();
        if has_initial {
            self.pending_lines_upload = Some(Arc::from(Vec::new()));
        } else {
            self.refresh_lines();
        }
    }
}

impl eframe::App for PccApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let dt = self.last_frame.elapsed().as_secs_f32().max(1e-4);
        self.last_frame = Instant::now();
        self.fps_ema = self.fps_ema * 0.9 + (1.0 / dt) * 0.1;
        if let Some(rect) = ctx.input(|i| i.viewport().inner_rect) {
            self.window_size = [rect.width(), rect.height()];
        }

        self.poll_file_dialogs();
        self.poll_workspace_and_dxf_dialogs();
        self.poll_gcp_dialogs();
        self.poll_background_load();
        self.poll_copc_stream();
        self.poll_spatial_index();
        self.poll_background_export();
        self.poll_background_profile();
        self.poll_background_copilot();
        self.poll_background_narrow_ai();
        self.poll_background_adapt();
        self.poll_native_ai();
        self.poll_model_update_status();
        self.poll_x9_scanner();
        self.poll_survey_engineering();
        self.poll_update_check();
        self.poll_control_requests(ctx);

        let (dropped, hovering_files) =
            ctx.input(|i| (i.raw.dropped_files.clone(), !i.raw.hovered_files.is_empty()));
        if !dropped.is_empty() {
            self.handle_dropped_files(&dropped);
        }
        self.handle_file_shortcuts(ctx);

        // Handle live RPC screenshot capture (`pcc.screenshot`) without closing the window.
        self.poll_rpc_screenshot(ctx);

        // Handle automated `--screenshot <out.png>` capture for visual UX critic loops.
        if let Some(out_path) = self.screenshot_out.clone() {
            let captured = ctx.input(|i| {
                i.events.iter().find_map(|ev| match ev {
                    egui::Event::Screenshot { image, .. } => Some(Arc::clone(image)),
                    _ => None,
                })
            });
            if let Some(img) = captured {
                let w = img.size[0] as u32;
                let h = img.size[1] as u32;
                let raw: Vec<u8> = img.pixels.iter().flat_map(|c| c.to_array()).collect();
                if let Some(buf) = image::RgbaImage::from_raw(w, h, raw) {
                    let _ = buf.save(&out_path);
                }
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                return;
            }
            self.screenshot_frames += 1;
            if !self.screenshot_requested
                && self.screenshot_frames >= 6
                && self.profile_cache.is_some()
            {
                self.screenshot_requested = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::default()));
            }
        }

        // Global shortcuts — strictly guarded on `!ctx.wants_keyboard_input()` AND
        // `modifiers.is_none()` so typing or Cmd/Ctrl+A/R can NEVER silently record QA decisions.
        let wants_kb = ctx.wants_keyboard_input();
        let (toggle_palette, toggle_copilot, do_undo, do_redo, pressed_keys, modifiers) = ctx
            .input(|i| {
                let toggle = i.modifiers.command && i.key_pressed(egui::Key::K);
                let copilot = i.modifiers.command && i.key_pressed(egui::Key::I);
                let undo = i.modifiers.command && !i.modifiers.shift && i.key_pressed(egui::Key::Z);
                let redo =
                    (i.modifiers.command && i.modifiers.shift && i.key_pressed(egui::Key::Z))
                        || (i.modifiers.command && i.key_pressed(egui::Key::Y));
                let keys: Vec<egui::Key> = [
                    egui::Key::Num1,
                    egui::Key::Num2,
                    egui::Key::Num3,
                    egui::Key::Num4,
                    egui::Key::OpenBracket,
                    egui::Key::CloseBracket,
                    egui::Key::F,
                    egui::Key::O,
                    egui::Key::M,
                    egui::Key::D,
                    egui::Key::C,
                    egui::Key::P,
                    egui::Key::X,
                    egui::Key::Enter,
                    egui::Key::Escape,
                    egui::Key::Q,
                    egui::Key::A,
                    egui::Key::E,
                    egui::Key::R,
                    egui::Key::Space,
                    egui::Key::Backspace,
                ]
                .into_iter()
                .filter(|&k| i.key_pressed(k))
                .collect();
                (toggle, copilot, undo, redo, keys, i.modifiers)
            });
        if toggle_palette {
            self.show_palette = !self.show_palette;
            self.palette_query.clear();
        }
        if toggle_copilot {
            self.show_copilot = !self.show_copilot;
        }
        self.dispatch_global_shortcuts(wants_kb, do_undo, do_redo, &pressed_keys, modifiers);

        // Modern Top HUD Bar: Brand + Workflow Stepper + Rerun-style Panel Toggles
        self.draw_top_bar(ctx);
        self.draw_update_banner(ctx);

        // Bottom Status Bar
        self.draw_status_bar(ctx);

        // Pix4Dsurvey-style Bottom Synced 2D Cross-Section Profile Pane
        self.draw_profile_panel(ctx);

        // Live GPU Cross-Section Slicer Panel
        self.draw_slicer_panel(ctx);

        // Interactive Glass-Box QA Review Queue
        self.draw_review_panel(ctx);

        // Narrow AI Extraction Drawer (Corridor Linework AI + Canopy & Tree AI)
        self.draw_extract_window(ctx);

        // Connect AI Agent (MCP) Modal & X9 Scanner 3D Cockpit
        self.draw_mcp_connect_window(ctx);
        self.draw_x9_scanner_window(ctx);
        self.draw_gcp_window(ctx);
        self.draw_surface_window(ctx);
        self.draw_survey_engineering_windows(ctx);

        // Cmd/Ctrl+K Unified Command Palette & AI Copilot
        self.draw_command_palette(ctx);

        // Central Native wgpu 3D Viewport + 3D Vector Overlay + Right-Click Mini-Toolbar
        self.draw_viewport_panel(ctx, hovering_files);

        self.schedule_idle_repaint(ctx);
    }
}

fn main() -> eframe::Result<()> {
    let (initial_path, screenshot_out, offline, present_mode_flag, no_frame_reuse, no_adaptive_lod) =
        match cli_args::parse_args(std::env::args_os().skip(1)) {
            cli_args::CliAction::Launch {
                initial_path,
                screenshot_out,
                offline,
                present_mode,
                no_frame_reuse,
                no_adaptive_lod,
            } => (
                initial_path,
                screenshot_out,
                offline,
                present_mode,
                no_frame_reuse,
                no_adaptive_lod,
            ),
            cli_args::CliAction::PrintAndExit(text) => {
                println!("{text}");
                return Ok(());
            }
            cli_args::CliAction::UsageError(msg) => {
                eprintln!("{msg}");
                std::process::exit(2);
            }
        };

    let prefs_path = render_settings::default_render_prefs_path();
    let saved_prefs = prefs_path
        .as_deref()
        .map(render_settings::load_render_prefs)
        .unwrap_or_default();
    let env_pm = std::env::var(render_settings::ENV_PRESENT_MODE).ok();
    let active_pm = render_settings::resolve_startup_present_mode(
        present_mode_flag,
        env_pm.as_deref(),
        &saved_prefs,
    );
    let startup_frame_reuse = render_settings::resolve_startup_bool(
        no_frame_reuse,
        render_settings::ENV_FRAME_REUSE,
        true,
    );
    let startup_adaptive_lod = render_settings::resolve_startup_bool(
        no_adaptive_lod,
        render_settings::ENV_ADAPTIVE_LOD,
        true,
    );
    let render_prefs = render_settings::RenderSettingsState::from_startup(
        active_pm,
        startup_frame_reuse,
        prefs_path,
    );
    let options = spatial_bridge::build_native_options(active_pm.to_wgpu());

    eframe::run_native(
        "PointCloudCraft",
        options,
        Box::new(move |cc| {
            Ok(Box::new(PccApp::new(
                cc,
                initial_path,
                screenshot_out,
                offline,
                render_prefs,
                startup_adaptive_lod,
            )))
        }),
    )
}

#[cfg(test)]
pub(crate) fn test_app(startup_pending: bool) -> PccApp {
    static TEST_INV_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let inv_seq = TEST_INV_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let test_inventory_path = std::env::temp_dir().join(format!(
        "pcc_test_inv_{}_{}.json",
        std::process::id(),
        inv_seq
    ));
    let cloud = PointCloud::demo_corridor();
    let class_counts = compute_class_counts(&cloud.points);
    let mut app = PccApp {
        units: panels::units_popover::UnitsState::new(&cloud.crs),
        cloud,
        pending_gpu_upload: None,
        pending_gpu_clear: false,
        pending_gpu_chunks: Vec::new(),
        pending_gpu_lod_rebuild: None,
        pending_lines_upload: None,
        startup_load_pending: startup_pending,
        camera: OrbitCamera::default(),
        color_mode: ColorMode::Rgb,
        highlight_class: None,
        class_mask: u32::MAX,
        class_counts,
        show_grid: true,
        measure_mode: false,
        measure_dxf_snap: true,
        measure_points: Vec::new(),
        draft_mode: false,
        draft_layer: "CURB".into(),
        draft_active: Vec::new(),
        draft_closed: false,
        drafted_polylines: Vec::new(),
        drop_point_mode: false,
        drop_point_layer: "POLE".into(),
        custom_layers: Vec::new(),
        custom_layer_input: String::new(),
        added_points: Vec::new(),
        fence: Default::default(),
        crop: Default::default(),
        feature_reviews: BTreeMap::new(),
        review_tab: ReviewTab::QaFlags,
        active_feature_id: None,
        inline_edit: Default::default(),
        scroll_to_active_review: false,
        undo_stack: Vec::new(),
        redo_stack: Vec::new(),
        point_size: 2.6,
        auto_point_size: true,
        intensity_range: [0.0, 1.0],
        practitioner_fx: Default::default(),
        edl_enabled: true,
        compute_raster: false,
        fast_orbit_lod: false,
        drag_res_scale: true,
        render_prefs: Default::default(),
        spatial: spatial_bridge::SpatialIndexState::default(),
        copc: copc_bridge::CopcStreamState::default(),
        slice: SliceBox::default(),
        show_slicer: false,
        show_profile: true,
        profile_visited: false,
        profile_center_x: 0.0,
        profile_depth: 2.0,
        profile_step: 5.0,
        profile_sync_3d: false,
        profile_measure: Default::default(),
        section: ProfileSectionState::default(),
        show_qa: true,
        qa_queue: QaQueue::demo_corridor_flags(),
        qa_status_filter: QaStatusFilter::All,
        overlay_dxf: None,
        overlay_hidden_layers: BTreeSet::new(),
        show_palette: false,
        palette_query: String::new(),
        show_copilot: false,
        show_narrow_ai: false,
        show_mcp_connect: false,
        extract_tab: ExtractTab::Single,
        pending_prior_artifacts: None,
        queued_artifacts_for_cloud: None,
        inventory_path: Some(test_inventory_path),
        inventory_runs: Vec::new(),
        narrow_ai_config: NarrowAiConfig::from_env(),
        narrow_ai_local_ready: false,
        narrow_ai_health_rx: None,
        local_adapt: LocalAdaptState::default(),
        native_ai: native_bridge::NativeAiState::default(),
        model_update: model_update_banner::ModelUpdateBannerState::default(),
        x9_scanner: x9_bridge::X9ScannerState::default(),
        gcp: panels::gcp_panel::GcpPanelState::default(),
        surface: panels::surface_panel::SurfaceState::default(),
        survey: Default::default(),
        narrow_ai_rx: None,
        narrow_ai_cancel: None,
        narrow_ai_started: None,
        narrow_ai_started_sha256: None,
        narrow_ai_active_label: String::new(),
        narrow_ai_progress_text: String::new(),
        narrow_ai_last_msg: String::new(),
        cloud_otp_email: String::new(),
        cloud_otp_code: String::new(),
        cloud_otp_code_sent: false,
        cloud_otp_status: String::new(),
        cloud_otp_rx: None,
        cloud_api_key_input: String::new(),
        cloud_credits_remaining: None,
        batch_files: Vec::new(),
        batch_wf_corridor: true,
        batch_wf_canopy: true,
        batch_items: Vec::new(),
        batch_rx: None,
        batch_cancel: None,
        batch_started: None,
        pick_batch_files_rx: None,
        copilot_prompt: String::new(),
        copilot_reply: String::new(),
        copilot_config: CopilotConfig {
            backend: pcc_core::CopilotBackend::OpenAiCompat,
            endpoint_url: "http://127.0.0.1:11434/v1/chat/completions".into(),
            model: "llama3.2".into(),
            api_key: None,
            timeout_secs: 5,
        },
        copilot_rx: None,
        copilot_started: None,
        agent_toast: None,
        external_agent_activity: None,
        external_agent_stop_requested: false,
        pending_copilot_qa: Vec::new(),
        show_guide: false,
        guide_step: GuideStep::Inspect,
        exported_once: false,
        status_msg: String::new(),
        profile_cache: None,
        profile_inflight: None,
        profile_queued_key: None,
        profile_recomputes: 0,
        screenshot_out: None,
        screenshot_frames: 0,
        screenshot_requested: false,
        rpc_screenshot_reply: None,
        window_size: [1400.0, 880.0],
        control_port: None,
        control_rx: None,
        pick_file_rx: None,
        save_file_rx: None,
        file_dialogs: file_actions::FileDialogState::default(),
        loading: None,
        tiles: loaders::MultiTileState::default(),
        export_rx: None,
        last_frame: Instant::now(),
        last_camera_interaction: None,
        fps_ema: 60.0,
        update_check: update_bridge::UpdateCheckState::disabled_for_tests(),
    };
    app.file_dialogs.skip_ascii_mapping_dialog = true;
    app.init_startup_lines(startup_pending);
    app
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startup_without_initial_cloud_populates_pending_lines_upload() {
        let app = test_app(false);
        assert!(app.pending_lines_upload.is_some());
        assert!(app
            .pending_lines_upload
            .as_ref()
            .is_some_and(|v| !v.is_empty()));

        let pending_app = test_app(true);
        assert!(pending_app.pending_lines_upload.is_some());
        assert!(pending_app
            .pending_lines_upload
            .as_ref()
            .is_some_and(|v| v.is_empty()));
    }
}
