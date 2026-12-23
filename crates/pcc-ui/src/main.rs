use eframe::egui;
use pcc_core::{
    audit_scan, build_batch_items, control_port_from_env, create_and_write_control_token,
    feature_id_for_point, feature_id_for_polyline, measure_distance, parse_control_line,
    pick_nearest_point_to_ray, polygon_area_2d, preflight_narrow_ai, probe_engine_health,
    run_batch_fifo, run_copilot_query, submit_narrow_ai_job, validate_screenshot_path,
    BatchItemState, BatchQueueItem, CameraViewArg, CloudPointGpu, ColorModeArg, CopilotConfig,
    CopilotContext, CopilotPlan, DxfDocument, DxfPoint3d, DxfPolyline3d, FeatureOrigin,
    FeatureReviewStatus, LayerPunchcardSummary, LoadStreamEvent, NarrowAiConfig,
    NarrowAiJobOutcome, NarrowAiTarget, NarrowAiWorkflow, PccAction, PointCloud, PointMeasurement,
    QaFlag, QaQueue, QaStatus, Receipt, DXF_FORMAT_LABEL, MAX_CONTROL_LINE_BYTES,
    PROFILE_DEPTH_MAX, PROFILE_DEPTH_MIN,
};
use pcc_render::{
    build_dxf_overlay_lines, build_ground_grid, build_slice_box_lines, push_segment_lines,
    ColorMode, LineVertexGpu, OrbitCamera, PointCloudRenderer, RenderParams, SliceBox,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

const MAX_CONTROL_CONNS: usize = 8;
/// Short pre-auth read timeout so idle local sockets cannot pin control slots.
const CONTROL_PRE_AUTH_READ_TIMEOUT: Duration = Duration::from_secs(2);
/// UI screenshot expiry sits 1 s below the TCP handler's 10 s reply timeout so the UI
/// always delivers a single clean timeout reply instead of racing with the TCP thread.
const RPC_SCREENSHOT_TIMEOUT: Duration = Duration::from_secs(9);
const CONTROL_HANDLER_TIMEOUT: Duration = Duration::from_secs(10);

struct ControlEnvelope {
    id: Value,
    method: String,
    params: Value,
    enqueued_at: Instant,
    reply_tx: Sender<Value>,
}

struct ControlConnGuard(Arc<AtomicUsize>);

impl Drop for ControlConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Spawn a strictly loopback (`127.0.0.1`), token-authenticated JSON-RPC 2.0 desktop
/// control listener. Closes the connection on the FIRST parse/auth error (blocking browser
/// cross-protocol `fetch(..., {mode:'no-cors'})` attacks), caps line length to 64 KiB,
/// and bounds concurrent handler threads to `MAX_CONTROL_CONNS`.
fn spawn_control_server(
    port: u16,
    egui_ctx: egui::Context,
) -> Option<(u16, Receiver<ControlEnvelope>)> {
    // Bind FIRST so a second launch on an occupied port NEVER clobbers the live token file.
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let listener = TcpListener::bind(addr).ok()?;
    let token = create_and_write_control_token().ok()?;
    spawn_control_server_on_listener(
        listener,
        token,
        CONTROL_PRE_AUTH_READ_TIMEOUT,
        move || egui_ctx.request_repaint(),
    )
}

fn spawn_control_server_on_listener<F>(
    listener: TcpListener,
    token: String,
    read_timeout: Duration,
    wake: F,
) -> Option<(u16, Receiver<ControlEnvelope>)>
where
    F: Fn() + Send + Sync + 'static,
{
    let bound_port = listener.local_addr().ok()?.port();
    let (tx, rx) = mpsc::channel::<ControlEnvelope>();
    let wake = Arc::new(wake);
    let active_conns = Arc::new(AtomicUsize::new(0));

    std::thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let acquired = loop {
                let n = active_conns.load(Ordering::Acquire);
                if n >= MAX_CONTROL_CONNS {
                    break false;
                }
                if active_conns
                    .compare_exchange_weak(n, n + 1, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    break true;
                }
            };
            if !acquired {
                let _ = stream.set_write_timeout(Some(Duration::from_millis(50)));
                let _ = writeln!(
                    stream,
                    "{}",
                    json!({
                        "jsonrpc": "2.0",
                        "id": null,
                        "error": { "code": -32002, "message": "Control server busy" }
                    })
                );
                let _ = stream.flush();
                let _ = stream.shutdown(std::net::Shutdown::Write);
                drop(stream);
                continue;
            }
            let guard = ControlConnGuard(Arc::clone(&active_conns));
            let tx = tx.clone();
            let wake = Arc::clone(&wake);
            let token = token.clone();
            std::thread::spawn(move || {
                let _guard = guard;
                let _ = stream.set_read_timeout(Some(read_timeout));
                let _ = stream.set_write_timeout(Some(CONTROL_HANDLER_TIMEOUT));
                let Ok(mut writer) = stream.try_clone() else {
                    return;
                };
                let mut reader = BufReader::new(stream.take(MAX_CONTROL_LINE_BYTES as u64));
                let mut line = String::new();
                if let Ok(n) = reader.read_line(&mut line) {
                    if n == 0 {
                        return;
                    }
                    let resp = match parse_control_line(&line, &token) {
                        Ok((id, method, params)) => {
                            let (rtx, rrx) = mpsc::channel();
                            if tx
                                .send(ControlEnvelope {
                                    id: id.clone(),
                                    method,
                                    params,
                                    enqueued_at: Instant::now(),
                                    reply_tx: rtx,
                                })
                                .is_err()
                            {
                                return;
                            }
                            wake();
                            rrx.recv_timeout(CONTROL_HANDLER_TIMEOUT).unwrap_or_else(|_| {
                                json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "error": { "code": -32000, "message": "Control handler timeout" }
                                })
                            })
                        }
                        Err(err_resp) => err_resp,
                    };
                    let _ = writeln!(writer, "{}", resp);
                    let _ = writer.flush();
                    let _ = writer.shutdown(std::net::Shutdown::Write);
                }
            });
        }
    });

    Some((bound_port, rx))
}

struct ViewportCallback {
    params: RenderParams,
    pending_upload: Option<Arc<Vec<CloudPointGpu>>>,
    clear_gpu_points: bool,
    pending_chunks: Vec<Vec<CloudPointGpu>>,
    pending_lod_rebuild: Option<Arc<Vec<CloudPointGpu>>>,
    pending_lines: Option<Arc<[LineVertexGpu]>>,
}

impl egui_wgpu::CallbackTrait for ViewportCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(renderer) = callback_resources.get_mut::<PointCloudRenderer>() {
            if self.clear_gpu_points {
                renderer.clear_points();
            }
            if let Some(points) = &self.pending_upload {
                renderer.upload_points(device, points);
            }
            for chunk in &self.pending_chunks {
                renderer.append_point_chunk(device, chunk);
            }
            if let Some(lod_src) = &self.pending_lod_rebuild {
                renderer.rebuild_lod_vbo(device, lod_src);
            }
            if let Some(lines) = &self.pending_lines {
                renderer.upload_lines(device, lines);
            }
            renderer.render_offscreen(device, queue, egui_encoder, &self.params);
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        if let Some(renderer) = callback_resources.get::<PointCloudRenderer>() {
            renderer.blit(render_pass);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReviewTab {
    QaFlags,
    AllFeatures,
}

#[derive(Debug, Clone)]
struct ReviewFeatureItem {
    id: String,
    layer: String,
    label: String,
    origin: FeatureOrigin,
    status: FeatureReviewStatus,
    center_local: [f32; 3],
    focus_dist: f32,
}

#[derive(Debug, Clone)]
struct UndoSnapshot {
    drafted_polylines: Vec<DxfPolyline3d>,
    added_points: Vec<DxfPoint3d>,
    qa_flags: Vec<QaFlag>,
    feature_reviews: BTreeMap<String, FeatureReviewStatus>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QaStatusFilter {
    All,
    Pending,
    Accepted,
    Rejected,
}

fn qa_flag_is_visible(
    flag: &QaFlag,
    hidden_layers: &BTreeSet<String>,
    status_filter: QaStatusFilter,
) -> bool {
    if hidden_layers.contains(&flag.layer) {
        return false;
    }
    match status_filter {
        QaStatusFilter::All => true,
        QaStatusFilter::Pending => flag.status == QaStatus::Pending,
        QaStatusFilter::Accepted => flag.status == QaStatus::Accepted,
        QaStatusFilter::Rejected => flag.status == QaStatus::Rejected,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GuideStep {
    Inspect,
    Profile,
    ReviewQa,
    Export,
}

/// Delay after camera orbit/strafe/zoom stops before automatically refining from
/// the 4M-point interactive LOD pass to the full-resolution point cloud.
const INTERACTIVE_REFINE_DELAY: Duration = Duration::from_millis(160);

fn is_interactive_lod_active(last_interaction: Option<Instant>, now: Instant) -> bool {
    last_interaction.is_some_and(|t| now.saturating_duration_since(t) < INTERACTIVE_REFINE_DELAY)
}

/// Compute effective logical point size in pixels.
/// When `auto_enabled` is true, projects the cloud's estimated world-space point spacing
/// (`sqrt(footprint_area / point_count)`) at `cam_distance` so dense 200 m+ corridors stay
/// crisp at close-up pole inspection while sparse scans smoothly close gaps on zoom-in.
fn effective_point_size(
    base_px: f32,
    auto_enabled: bool,
    cam_distance: f32,
    cloud_min: [f32; 3],
    cloud_max: [f32; 3],
    point_count: usize,
) -> f32 {
    if !auto_enabled {
        return base_px;
    }
    let dx = (cloud_max[0] - cloud_min[0]).abs().max(1.0);
    let dy = (cloud_max[1] - cloud_min[1]).abs().max(1.0);
    let area = (dx * dy).max(1.0);
    let n = (point_count as f32).max(1.0);
    let spacing_m = (area / n).sqrt().clamp(0.02, 1.5);
    let dist = cam_distance.max(0.5);
    let proj_px = (spacing_m / dist) * 965.0;
    let user_scale = (base_px / 2.6).clamp(0.35, 3.2);
    (proj_px * user_scale).clamp(1.4, 14.0)
}

/// Pick the zero-friction default lens for a newly loaded cloud so colorized scans
/// immediately show true RGB, classified LiDAR without RGB shows ASPRS classes, and
/// raw unclassified LiDAR shows a readable elevation ramp instead of flat gray.
fn default_color_mode_for_cloud(cloud: &PointCloud) -> ColorMode {
    if cloud.has_rgb {
        ColorMode::Rgb
    } else if cloud.has_classifications {
        ColorMode::AsprsClass
    } else {
        ColorMode::Elevation
    }
}

/// Build 3D overlay line segments: optional ground reference grid + imported DXF overlay +
/// manually drafted 3D polylines + active draft/measurement rubber-band lines +
/// DXF baseline/accepted vectors + pending/rejected QA polylines (dashed for `SUGGEST_*`) + cyan slice box.
#[allow(clippy::too_many_arguments)]
fn build_scene_lines(
    cloud: &PointCloud,
    qa: &QaQueue,
    slice: &SliceBox,
    overlay_dxf: Option<&DxfDocument>,
    hidden_layers: &BTreeSet<String>,
    show_grid: bool,
    drafted_polylines: &[DxfPolyline3d],
    added_points: &[DxfPoint3d],
    feature_reviews: &BTreeMap<String, FeatureReviewStatus>,
    status_filter: QaStatusFilter,
    draft_active: &[[f64; 3]],
    measure_points: &[PointMeasurement],
) -> Arc<[LineVertexGpu]> {
    let mut lines = if show_grid {
        build_ground_grid(cloud.bounds.min_local, cloud.bounds.max_local)
    } else {
        Vec::new()
    };

    let show_rejected = status_filter == QaStatusFilter::Rejected;
    let keep_id = |id: &str, default_status: FeatureReviewStatus| -> bool {
        let st = feature_reviews.get(id).copied().unwrap_or(default_status);
        st != FeatureReviewStatus::Rejected || show_rejected
    };

    if let Some(ov) = overlay_dxf {
        let filtered = DxfDocument {
            polylines: ov
                .polylines
                .iter()
                .filter(|pl| {
                    !hidden_layers.contains(&pl.layer)
                        && keep_id(
                            &feature_id_for_polyline(&pl.layer, &pl.vertices),
                            FeatureReviewStatus::Unreviewed,
                        )
                })
                .cloned()
                .collect(),
            points: ov
                .points
                .iter()
                .filter(|pt| {
                    !hidden_layers.contains(&pt.layer)
                        && keep_id(
                            &feature_id_for_point(&pt.layer, pt.pos),
                            FeatureReviewStatus::Unreviewed,
                        )
                })
                .cloned()
                .collect(),
        };
        lines.extend(build_dxf_overlay_lines(&filtered, cloud.origin_world));
    }

    if !drafted_polylines.is_empty() || !added_points.is_empty() {
        let draft_doc = DxfDocument {
            polylines: drafted_polylines
                .iter()
                .filter(|pl| {
                    !hidden_layers.contains(&pl.layer)
                        && keep_id(
                            &feature_id_for_polyline(&pl.layer, &pl.vertices),
                            FeatureReviewStatus::Verified,
                        )
                })
                .cloned()
                .collect(),
            points: added_points
                .iter()
                .filter(|pt| {
                    !hidden_layers.contains(&pt.layer)
                        && keep_id(
                            &feature_id_for_point(&pt.layer, pt.pos),
                            FeatureReviewStatus::Verified,
                        )
                })
                .cloned()
                .collect(),
        };
        lines.extend(build_dxf_overlay_lines(&draft_doc, cloud.origin_world));
    }

    if draft_active.len() >= 2 {
        let o = cloud.origin_world;
        for seg in draft_active.windows(2) {
            let a = [
                (seg[0][0] - o.x) as f32,
                (seg[0][1] - o.y) as f32,
                (seg[0][2] - o.z) as f32 + 0.05,
            ];
            let b = [
                (seg[1][0] - o.x) as f32,
                (seg[1][1] - o.y) as f32,
                (seg[1][2] - o.z) as f32 + 0.05,
            ];
            push_segment_lines(&mut lines, a, b, [0.18, 0.92, 0.98, 1.0], false);
        }
    }

    if measure_points.len() >= 2 {
        for seg in measure_points.windows(2) {
            let a = [
                seg[0].local_xyz[0],
                seg[0].local_xyz[1],
                seg[0].local_xyz[2] + 0.05,
            ];
            let b = [
                seg[1].local_xyz[0],
                seg[1].local_xyz[1],
                seg[1].local_xyz[2] + 0.05,
            ];
            push_segment_lines(&mut lines, a, b, [1.0, 0.88, 0.18, 1.0], false);
        }
    }

    if let Ok(doc) = DxfDocument::from_cloud_and_qa(cloud, qa) {
        if hidden_layers.is_empty() {
            lines.extend(build_dxf_overlay_lines(&doc, cloud.origin_world));
        } else {
            let filtered = DxfDocument {
                polylines: doc
                    .polylines
                    .into_iter()
                    .filter(|pl| !hidden_layers.contains(&pl.layer))
                    .collect(),
                points: doc
                    .points
                    .into_iter()
                    .filter(|pt| !hidden_layers.contains(&pt.layer))
                    .collect(),
            };
            lines.extend(build_dxf_overlay_lines(&filtered, cloud.origin_world));
        }
    }

    // Draw pending & rejected QA polylines directly over the cloud (accepted ones are in `doc`).
    for flag in &qa.flags {
        if flag.polyline_local.len() < 2
            || flag.status == QaStatus::Accepted
            || hidden_layers.contains(&flag.layer)
        {
            continue;
        }
        let dashed = flag.layer.starts_with("SUGGEST_");
        let col = match flag.status {
            QaStatus::Pending => [0.96, 0.70, 0.16, 1.0],
            QaStatus::Rejected => [0.92, 0.34, 0.34, 0.55],
            QaStatus::Accepted => unreachable!(),
        };
        for seg in flag.polyline_local.windows(2) {
            push_segment_lines(
                &mut lines,
                [seg[0][0], seg[0][1], seg[0][2] + 0.04],
                [seg[1][0], seg[1][1], seg[1][2] + 0.04],
                col,
                dashed,
            );
        }
    }

    lines.extend(build_slice_box_lines(slice));
    Arc::from(lines)
}

/// Compute the first grid line coordinate `<= min_val` aligned to `step` (safe for negative extents).
fn grid_start_aligned(min_val: f32, step: i32) -> i32 {
    let s = step.max(1);
    (min_val.floor() as i32).div_euclid(s) * s
}

/// Format a 2D profile elevation tick in true f64 world coordinates (`origin_z + local_z`).
fn format_world_z_label(origin_z: f64, local_z: i32, units: &str) -> String {
    format!("{:.0} {}", origin_z + local_z as f64, units)
}

#[derive(Debug, Clone, PartialEq)]
struct ProfileCacheKey {
    cloud_ptr: usize,
    point_count: usize,
    slice_enabled: bool,
    slice_min: [u32; 3],
    slice_max: [u32; 3],
    center_x_bits: u32,
    depth_bits: u32,
    sync_3d: bool,
}

impl ProfileCacheKey {
    fn from_state(
        cloud: &PointCloud,
        slice: &SliceBox,
        center_x: f32,
        depth: f32,
        sync_3d: bool,
    ) -> Self {
        Self {
            cloud_ptr: Arc::as_ptr(&cloud.points) as *const () as usize,
            point_count: cloud.points.len(),
            slice_enabled: slice.enabled,
            slice_min: [
                slice.min[0].to_bits(),
                slice.min[1].to_bits(),
                slice.min[2].to_bits(),
            ],
            slice_max: [
                slice.max[0].to_bits(),
                slice.max[1].to_bits(),
                slice.max[2].to_bits(),
            ],
            center_x_bits: center_x.to_bits(),
            depth_bits: depth.to_bits(),
            sync_3d,
        }
    }
}

#[derive(Clone)]
struct ProfilePoint {
    cross: f32,
    z: f32,
    rgba: [u8; 4],
}

#[derive(Clone)]
struct ProfileSample {
    points: Vec<ProfilePoint>,
    cross_min: f32,
    cross_max: f32,
}

/// Filter points inside the active station/slice window FIRST, then uniformly decimate
/// to `max_samples`, projecting `(cross_track, z)`.
/// When `slice.enabled && sync_3d`, uses the slice box directly; otherwise slices at
/// `center_x ± depth/2` (intersected with `slice` if enabled) so Station X / `[`/`]`
/// always stay live. For axis selection, if a thin slab is cut along Y (`dy < dx * 0.5`),
/// X is used as cross-track; otherwise Y is cross-track (preventing full-bounds 80×27
/// boxes from flipping into a long-section).
fn sample_profile_points(
    cloud: &PointCloud,
    slice: &SliceBox,
    center_x: f32,
    depth: f32,
    sync_3d: bool,
    max_samples: usize,
) -> ProfileSample {
    let half = (depth * 0.5).max(0.05);
    let (x0, x1, y0, y1, z0, z1, use_x_as_cross_track) = if slice.enabled && sync_3d {
        let dx = (slice.max[0] - slice.min[0]).abs();
        let dy = (slice.max[1] - slice.min[1]).abs();
        // Only treat X as cross-track when the user explicitly cut a thin slab in Y.
        let thin_y_slab = dy < dx * 0.5 && dy <= 10.0;
        (
            slice.min[0],
            slice.max[0],
            slice.min[1],
            slice.max[1],
            slice.min[2],
            slice.max[2],
            thin_y_slab,
        )
    } else if slice.enabled {
        // Left clip box is active independently: intersect station window with clip box.
        (
            (center_x - half).max(slice.min[0]),
            (center_x + half).min(slice.max[0]),
            slice.min[1],
            slice.max[1],
            slice.min[2],
            slice.max[2],
            false,
        )
    } else {
        (
            center_x - half,
            center_x + half,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
            false,
        )
    };

    let mut in_window: Vec<ProfilePoint> = Vec::new();
    for p in cloud.points.iter() {
        let [px, py, pz] = p.pos;
        if px >= x0 && px <= x1 && py >= y0 && py <= y1 && pz >= z0 && pz <= z1 {
            let cross = if use_x_as_cross_track { px } else { py };
            in_window.push(ProfilePoint {
                cross,
                z: pz,
                rgba: p.rgba,
            });
        }
    }

    let cap = max_samples.max(1);
    let points = if in_window.len() <= cap {
        in_window
    } else {
        let mut out = Vec::with_capacity(cap);
        let len = in_window.len();
        for i in 0..cap {
            let idx = (i * len) / cap;
            out.push(in_window[idx].clone());
        }
        out
    };

    let (cross_min, cross_max) = if slice.enabled {
        if use_x_as_cross_track {
            (x0, x1)
        } else {
            (y0, y1)
        }
    } else {
        (cloud.bounds.min_local[1], cloud.bounds.max_local[1])
    };
    ProfileSample {
        points,
        cross_min,
        cross_max,
    }
}

const PALETTE_COMMANDS: &[&str] = &[
    "open",
    "demo",
    "color:rgb",
    "color:intensity",
    "color:elevation",
    "color:asprs",
    "measure",
    "draft",
    "undo",
    "redo",
    "grid",
    "profile",
    "slice",
    "qa",
    "guide",
    "view:top",
    "view:iso",
    "view:front",
    "fit",
    "export dxf",
];

/// Return filtered palette commands in the exact order shown in the UI and executed by Enter:
/// prefix matches first, then substring matches.
fn filtered_palette_commands(query: &str) -> Vec<&'static str> {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() {
        return PALETTE_COMMANDS.to_vec();
    }
    let mut out: Vec<&'static str> = PALETTE_COMMANDS
        .iter()
        .copied()
        .filter(|cmd| cmd.starts_with(&q))
        .collect();
    for &cmd in PALETTE_COMMANDS {
        if !cmd.starts_with(&q) && cmd.contains(&q) {
            out.push(cmd);
        }
    }
    out
}

fn resolve_palette_enter(query: &str) -> String {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() {
        return String::new();
    }
    filtered_palette_commands(&q)
        .first()
        .map(|s| (*s).to_string())
        .unwrap_or(q)
}

struct InFlightLoad {
    started: Instant,
    cancel: Arc<AtomicBool>,
    rx: Receiver<LoadStreamEvent>,
    expected_points: u64,
    streamed_points: Vec<CloudPointGpu>,
    received_header: bool,
    lens_picked: bool,
    copc_node_count: Option<usize>,
}

const MAX_UNDO_HISTORY: usize = 64;

fn compute_class_counts(points: &[CloudPointGpu]) -> [usize; 32] {
    let mut counts = [0usize; 32];
    for p in points {
        counts[p.classification().min(31) as usize] += 1;
    }
    counts
}

fn asprs_class_name(code: u8) -> &'static str {
    match code {
        0 => "Never Classified",
        1 => "Unclassified",
        2 => "Ground",
        3 => "Low Veg",
        4 => "Med Veg",
        5 => "High Veg",
        6 => "Building",
        7 => "Low Point / Noise",
        9 => "Water",
        10 => "Rail",
        11 => "Road",
        13 => "Wire Guard",
        14 => "Wire Conductor",
        15 => "Pole / Tower",
        17 => "Bridge Deck",
        18 => "High Noise",
        _ => "Class",
    }
}

fn format_compact_count(n: usize) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        format!("{}", n)
    }
}

fn cloud_is_unclassified_only(counts: &[usize; 32]) -> bool {
    let total: usize = counts.iter().sum();
    if total == 0 {
        return false;
    }
    counts[2..].iter().all(|&c| c == 0)
}

fn visible_points_for_mask(counts: &[usize; 32], mask: u32) -> usize {
    counts
        .iter()
        .enumerate()
        .filter(|(c, _)| (mask & (1u32 << (*c as u32))) != 0)
        .map(|(_, &n)| n)
        .sum()
}

const DRAFT_LAYERS: &[&str] = &[
    "CURB",
    "EDGE_OF_PAVEMENT",
    "CENTERLINE",
    "FENCE",
    "UTILITY",
];

const DROP_POINT_LAYERS: &[&str] = &["POLE", "SIGN", "UTILITY"];

#[derive(Debug, Clone, Serialize, Deserialize)]
struct WorkspaceState {
    version: u32,
    source_path: Option<PathBuf>,
    camera_target: [f32; 3],
    camera_distance: f32,
    camera_yaw: f32,
    camera_pitch: f32,
    class_mask: u32,
    show_grid: bool,
    overlay_hidden_layers: BTreeSet<String>,
    qa_queue: QaQueue,
    drafted_polylines: Vec<DxfPolyline3d>,
    #[serde(default)]
    added_points: Vec<DxfPoint3d>,
    #[serde(default)]
    feature_reviews: BTreeMap<String, FeatureReviewStatus>,
}

struct ExternalAgentActivity {
    label: String,
    cloud_name: String,
    started: Instant,
    last_heartbeat: Instant,
    ttl: Duration,
}

fn format_external_activity_label(act: &ExternalAgentActivity, current_cloud: &str) -> String {
    if act.cloud_name == current_cloud {
        act.label.clone()
    } else {
        format!("{} (for {})", act.label, act.cloud_name)
    }
}

struct InFlightProfile {
    key: ProfileCacheKey,
    cancel: Arc<AtomicBool>,
    rx: Receiver<(ProfileCacheKey, ProfileSample)>,
}

struct PccApp {
    cloud: PointCloud,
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
    measure_points: Vec<PointMeasurement>,
    draft_mode: bool,
    draft_layer: String,
    draft_active: Vec<[f64; 3]>,
    drafted_polylines: Vec<DxfPolyline3d>,
    drop_point_mode: bool,
    drop_point_layer: String,
    added_points: Vec<DxfPoint3d>,
    feature_reviews: BTreeMap<String, FeatureReviewStatus>,
    review_tab: ReviewTab,
    active_feature_id: Option<String>,
    scroll_to_active_review: bool,
    undo_stack: Vec<UndoSnapshot>,
    redo_stack: Vec<UndoSnapshot>,
    point_size: f32,
    auto_point_size: bool,
    edl_enabled: bool,
    compute_raster: bool,
    fast_orbit_lod: bool,
    slice: SliceBox,
    show_slicer: bool,
    show_profile: bool,
    profile_visited: bool,
    profile_center_x: f32,
    profile_depth: f32,
    profile_step: f32,
    profile_sync_3d: bool,
    show_qa: bool,
    qa_queue: QaQueue,
    qa_status_filter: QaStatusFilter,
    overlay_dxf: Option<DxfDocument>,
    overlay_hidden_layers: BTreeSet<String>,
    show_palette: bool,
    palette_query: String,
    show_copilot: bool,
    show_narrow_ai: bool,
    narrow_ai_batch_tab: bool,
    narrow_ai_config: NarrowAiConfig,
    narrow_ai_local_ready: bool,
    narrow_ai_health_rx: Option<Receiver<bool>>,
    narrow_ai_rx: Option<Receiver<pcc_core::Result<NarrowAiJobOutcome>>>,
    narrow_ai_started: Option<Instant>,
    narrow_ai_active_label: String,
    narrow_ai_last_msg: String,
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
    /// Brief activity toast for external MCP / control-socket agent actions (shown in top-center AI island).
    agent_toast: Option<(String, Instant)>,
    /// Persistent external agent activity indicator (set via `pcc.activity` while external GPU jobs run),
    /// bound to the cloud it started on with a heartbeat TTL so crashed agents auto-expire.
    external_agent_activity: Option<ExternalAgentActivity>,
    /// Set to true when the user clicks Stop on an external agent banner so MCP agents can observe and kill their job.
    external_agent_stop_requested: bool,
    /// Staged LLM-proposed QA decisions awaiting explicit human click confirmation
    /// (prevents untrusted LAS/CRS prompt-injection from silently signing off QA receipts).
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
    control_port: Option<u16>,
    control_rx: Option<Receiver<ControlEnvelope>>,
    pick_file_rx: Option<Receiver<Option<PathBuf>>>,
    save_file_rx: Option<Receiver<Option<PathBuf>>>,
    loading: Option<InFlightLoad>,
    export_rx: Option<Receiver<Result<String, String>>>,
    last_frame: Instant,
    last_camera_interaction: Option<Instant>,
    fps_ema: f32,
}

impl PccApp {
    fn new(
        cc: &eframe::CreationContext<'_>,
        initial_path: Option<PathBuf>,
        screenshot_out: Option<PathBuf>,
    ) -> Self {
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = egui::Color32::from_rgb(15, 18, 24);
        visuals.window_fill = egui::Color32::from_rgb(20, 24, 33);
        visuals.selection.bg_fill = egui::Color32::from_rgb(38, 114, 214);
        visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(28, 33, 44);
        visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(40, 48, 64);
        cc.egui_ctx.set_visuals(visuals);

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
        let qa_queue = if has_initial {
            QaQueue::default()
        } else {
            QaQueue::demo_corridor_flags()
        };
        let pending_gpu_upload = if has_initial {
            None
        } else {
            Some(Arc::clone(&cloud.points))
        };
        let pending_lines_upload = if has_initial {
            Some(Arc::from(Vec::new()))
        } else {
            Some(build_scene_lines(
                &cloud,
                &qa_queue,
                &slice,
                None,
                &BTreeSet::new(),
                true,
                &[],
                &[],
                &BTreeMap::new(),
                QaStatusFilter::All,
                &[],
                &[],
            ))
        };

        let (control_port, control_rx) = match spawn_control_server(
            control_port_from_env(),
            cc.egui_ctx.clone(),
        ) {
            Some((p, rx)) => (Some(p), Some(rx)),
            None => (None, None),
        };

        let class_counts = if has_initial {
            [0usize; 32]
        } else {
            compute_class_counts(&cloud.points)
        };
        let mut app = Self {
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
            measure_points: Vec::new(),
            draft_mode: false,
            draft_layer: "CURB".to_string(),
            draft_active: Vec::new(),
            drafted_polylines: Vec::new(),
            drop_point_mode: false,
            drop_point_layer: "POLE".to_string(),
            added_points: Vec::new(),
            feature_reviews: BTreeMap::new(),
            review_tab: ReviewTab::QaFlags,
            active_feature_id: None,
            scroll_to_active_review: false,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            point_size: 2.6,
            auto_point_size: true,
            edl_enabled: true,
            compute_raster: false,
            fast_orbit_lod: false,
            slice,
            show_slicer: false,
            show_profile: true,
            profile_visited: false,
            profile_center_x,
            profile_depth,
            profile_step: 5.0,
            profile_sync_3d: false,
            show_qa: true,
            qa_queue,
            qa_status_filter: QaStatusFilter::All,
            overlay_dxf: None,
            overlay_hidden_layers: BTreeSet::new(),
            show_palette: false,
            palette_query: String::new(),
            show_copilot: false,
            show_narrow_ai: false,
            narrow_ai_batch_tab: false,
            narrow_ai_config: NarrowAiConfig::from_env(),
            narrow_ai_local_ready: false,
            narrow_ai_health_rx: None,
            narrow_ai_rx: None,
            narrow_ai_started: None,
            narrow_ai_active_label: String::new(),
            narrow_ai_last_msg: String::new(),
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
            control_port,
            control_rx,
            pick_file_rx: None,
            save_file_rx: None,
            loading: None,
            export_rx: None,
            last_frame: Instant::now(),
            last_camera_interaction: None,
            fps_ema: 60.0,
        };
        if let Some(path) = initial_path {
            app.load_cloud_path(path);
        }
        app
    }

    fn refresh_lines(&mut self) {
        self.pending_lines_upload = Some(build_scene_lines(
            &self.cloud,
            &self.qa_queue,
            &self.slice,
            self.overlay_dxf.as_ref(),
            &self.overlay_hidden_layers,
            self.show_grid,
            &self.drafted_polylines,
            &self.added_points,
            &self.feature_reviews,
            self.qa_status_filter,
            &self.draft_active,
            &self.measure_points,
        ));
    }

    fn all_review_features(&self) -> Vec<ReviewFeatureItem> {
        let mut out = Vec::new();
        let o = self.cloud.origin_world;
        let to_local = |p: [f64; 3]| -> [f32; 3] {
            [(p[0] - o.x) as f32, (p[1] - o.y) as f32, (p[2] - o.z) as f32]
        };

        // Point assets first (POLE, SIGN) so punchcarding through point assets is instant.
        if let Some(ov) = &self.overlay_dxf {
            let mut per_layer_idx: BTreeMap<&str, usize> = BTreeMap::new();
            for pt in &ov.points {
                let n = per_layer_idx.entry(pt.layer.as_str()).or_insert(0);
                *n += 1;
                let id = feature_id_for_point(&pt.layer, pt.pos);
                let status = self
                    .feature_reviews
                    .get(&id)
                    .copied()
                    .unwrap_or(FeatureReviewStatus::Unreviewed);
                out.push(ReviewFeatureItem {
                    id,
                    layer: pt.layer.clone(),
                    label: format!("{} #{}", pt.layer, *n),
                    origin: FeatureOrigin::AiExtracted,
                    status,
                    center_local: to_local(pt.pos),
                    focus_dist: 12.0,
                });
            }
        }
        for (i, pt) in self.added_points.iter().enumerate() {
            let id = feature_id_for_point(&pt.layer, pt.pos);
            let status = self
                .feature_reviews
                .get(&id)
                .copied()
                .unwrap_or(FeatureReviewStatus::Verified);
            out.push(ReviewFeatureItem {
                id,
                layer: pt.layer.clone(),
                label: format!("{} +{}", pt.layer, i + 1),
                origin: FeatureOrigin::AddedByHuman,
                status,
                center_local: to_local(pt.pos),
                focus_dist: 12.0,
            });
        }
        if let Some(ov) = &self.overlay_dxf {
            let mut per_layer_idx: BTreeMap<&str, usize> = BTreeMap::new();
            for pl in &ov.polylines {
                if pl.vertices.is_empty() {
                    continue;
                }
                let n = per_layer_idx.entry(pl.layer.as_str()).or_insert(0);
                *n += 1;
                let id = feature_id_for_polyline(&pl.layer, &pl.vertices);
                let status = self
                    .feature_reviews
                    .get(&id)
                    .copied()
                    .unwrap_or(FeatureReviewStatus::Unreviewed);
                let mid = pl.vertices[pl.vertices.len() / 2];
                let first = pl.vertices[0];
                let last = pl.vertices[pl.vertices.len() - 1];
                let span = ((last[0] - first[0]).hypot(last[1] - first[1]) as f32).clamp(10.0, 36.0);
                out.push(ReviewFeatureItem {
                    id,
                    layer: pl.layer.clone(),
                    label: format!("{} L#{} ({}v)", pl.layer, *n, pl.vertices.len()),
                    origin: FeatureOrigin::AiExtracted,
                    status,
                    center_local: to_local(mid),
                    focus_dist: span,
                });
            }
        }
        for (i, pl) in self.drafted_polylines.iter().enumerate() {
            if pl.vertices.is_empty() {
                continue;
            }
            let id = feature_id_for_polyline(&pl.layer, &pl.vertices);
            let status = self
                .feature_reviews
                .get(&id)
                .copied()
                .unwrap_or(FeatureReviewStatus::Verified);
            let mid = pl.vertices[pl.vertices.len() / 2];
            out.push(ReviewFeatureItem {
                id,
                layer: pl.layer.clone(),
                label: format!("{} +L{} ({}v)", pl.layer, i + 1, pl.vertices.len()),
                origin: FeatureOrigin::AddedByHuman,
                status,
                center_local: to_local(mid),
                focus_dist: 16.0,
            });
        }
        out
    }

    fn visible_review_features(&self) -> Vec<ReviewFeatureItem> {
        self.all_review_features()
            .into_iter()
            .filter(|it| {
                if self.overlay_hidden_layers.contains(&it.layer) {
                    return false;
                }
                match self.qa_status_filter {
                    QaStatusFilter::All => true,
                    QaStatusFilter::Pending => it.status == FeatureReviewStatus::Unreviewed,
                    QaStatusFilter::Accepted => it.status == FeatureReviewStatus::Verified,
                    QaStatusFilter::Rejected => it.status == FeatureReviewStatus::Rejected,
                }
            })
            .collect()
    }

    fn layer_punchcard_summary(&self) -> BTreeMap<String, LayerPunchcardSummary> {
        let mut map: BTreeMap<String, LayerPunchcardSummary> = BTreeMap::new();
        for it in self.all_review_features() {
            let entry = map.entry(it.layer).or_default();
            entry.total += 1;
            match it.status {
                FeatureReviewStatus::Verified => entry.verified += 1,
                FeatureReviewStatus::Rejected => entry.rejected += 1,
                FeatureReviewStatus::Unreviewed => entry.unreviewed += 1,
            }
            if it.origin == FeatureOrigin::AddedByHuman {
                entry.added_by_human += 1;
            }
        }
        map
    }

    fn focus_review_feature(&mut self, item: &ReviewFeatureItem) {
        self.active_feature_id = Some(item.id.clone());
        self.camera.focus_on(item.center_local, item.focus_dist);
        self.profile_center_x = item.center_local[0];
        self.sync_slice_to_profile();
        self.scroll_to_active_review = true;
    }

    fn sync_qa_flags_for_feature(
        &mut self,
        layer: &str,
        center_local: [f32; 3],
        status: FeatureReviewStatus,
    ) {
        let qa_st = match status {
            FeatureReviewStatus::Verified => QaStatus::Accepted,
            FeatureReviewStatus::Rejected => QaStatus::Rejected,
            FeatureReviewStatus::Unreviewed => QaStatus::Pending,
        };
        for f in &mut self.qa_queue.flags {
            if f.layer == layer {
                let dx = f.pos_local[0] - center_local[0];
                let dy = f.pos_local[1] - center_local[1];
                let dz = f.pos_local[2] - center_local[2];
                if dx * dx + dy * dy + dz * dz <= 0.5 * 0.5 {
                    f.status = qa_st;
                }
            }
        }
    }

    fn sync_features_for_qa_flag(&mut self, flag: &QaFlag, status: QaStatus) {
        let f_st = match status {
            QaStatus::Accepted => FeatureReviewStatus::Verified,
            QaStatus::Rejected => FeatureReviewStatus::Rejected,
            QaStatus::Pending => FeatureReviewStatus::Unreviewed,
        };
        let matching_ids: Vec<String> = self
            .all_review_features()
            .into_iter()
            .filter(|it| {
                if it.layer != flag.layer {
                    return false;
                }
                let dx = it.center_local[0] - flag.pos_local[0];
                let dy = it.center_local[1] - flag.pos_local[1];
                let dz = it.center_local[2] - flag.pos_local[2];
                dx * dx + dy * dy + dz * dz <= 0.5 * 0.5
            })
            .map(|it| it.id)
            .collect();
        for id in matching_ids {
            self.feature_reviews.insert(id, f_st);
        }
    }

    fn punch_active_feature(&mut self, new_status: FeatureReviewStatus) -> bool {
        let visible = self.visible_review_features();
        if visible.is_empty() {
            return false;
        }
        let cur_idx = self
            .active_feature_id
            .as_ref()
            .and_then(|id| visible.iter().position(|it| &it.id == id))
            .unwrap_or(0);
        let cur = visible[cur_idx].clone();
        let changed = cur.status != new_status;
        if changed {
            self.push_undo_snapshot();
            self.feature_reviews.insert(cur.id.clone(), new_status);
            self.sync_qa_flags_for_feature(&cur.layer, cur.center_local, new_status);
            self.refresh_lines();
        }
        // Advance to next visible Unreviewed item, falling back to next visible item.
        let visible_after = self.visible_review_features();
        if !visible_after.is_empty() {
            let next_start = (cur_idx + 1).min(visible_after.len() - 1);
            let next_item = visible_after[next_start..]
                .iter()
                .chain(visible_after[..next_start].iter())
                .find(|it| it.id != cur.id && it.status == FeatureReviewStatus::Unreviewed)
                .or_else(|| {
                    visible_after
                        .get((cur_idx + 1) % visible_after.len())
                        .or_else(|| visible_after.first())
                })
                .cloned();
            if let Some(target) = next_item {
                self.focus_review_feature(&target);
            }
        }
        changed
    }

    fn step_visible_review(&mut self, delta: isize) -> bool {
        match self.review_tab {
            ReviewTab::AllFeatures => {
                let visible = self.visible_review_features();
                if visible.is_empty() {
                    return false;
                }
                let cur_idx = self
                    .active_feature_id
                    .as_ref()
                    .and_then(|id| visible.iter().position(|it| &it.id == id))
                    .unwrap_or(0);
                let len = visible.len() as isize;
                let next_idx = ((cur_idx as isize + delta).rem_euclid(len)) as usize;
                let target = visible[next_idx].clone();
                self.focus_review_feature(&target);
                true
            }
            ReviewTab::QaFlags => {
                let vis_indices: Vec<usize> = self
                    .qa_queue
                    .flags
                    .iter()
                    .enumerate()
                    .filter(|(_, f)| {
                        qa_flag_is_visible(f, &self.overlay_hidden_layers, self.qa_status_filter)
                    })
                    .map(|(i, _)| i)
                    .collect();
                if vis_indices.is_empty() {
                    return false;
                }
                let cur_pos = vis_indices
                    .iter()
                    .position(|&i| i == self.qa_queue.active_index)
                    .unwrap_or(0);
                let len = vis_indices.len() as isize;
                let next_pos = ((cur_pos as isize + delta).rem_euclid(len)) as usize;
                self.qa_queue.active_index = vis_indices[next_pos];
                self.scroll_to_active_review = true;
                self.focus_active_qa();
                true
            }
        }
    }

    fn push_undo_snapshot(&mut self) {
        self.undo_stack.push(UndoSnapshot {
            drafted_polylines: self.drafted_polylines.clone(),
            added_points: self.added_points.clone(),
            qa_flags: self.qa_queue.flags.clone(),
            feature_reviews: self.feature_reviews.clone(),
        });
        if self.undo_stack.len() > MAX_UNDO_HISTORY {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
    }

    fn set_active_qa_status_with_undo(&mut self, status: QaStatus) -> bool {
        let Some(active_flag) = self.qa_queue.active().cloned() else {
            return false;
        };
        if active_flag.status == status {
            return false;
        }
        self.push_undo_snapshot();
        self.qa_queue.set_active_status(status);
        self.sync_features_for_qa_flag(&active_flag, status);
        // Ensure active_index lands on a visible item if filters are active.
        let vis_indices: Vec<usize> = self
            .qa_queue
            .flags
            .iter()
            .enumerate()
            .filter(|(_, f)| {
                qa_flag_is_visible(f, &self.overlay_hidden_layers, self.qa_status_filter)
            })
            .map(|(i, _)| i)
            .collect();
        if !vis_indices.is_empty() && !vis_indices.contains(&self.qa_queue.active_index) {
            self.qa_queue.active_index = vis_indices[0];
        }
        self.scroll_to_active_review = true;
        true
    }

    fn undo(&mut self) -> bool {
        let Some(prev) = self.undo_stack.pop() else {
            return false;
        };
        self.redo_stack.push(UndoSnapshot {
            drafted_polylines: self.drafted_polylines.clone(),
            added_points: self.added_points.clone(),
            qa_flags: self.qa_queue.flags.clone(),
            feature_reviews: self.feature_reviews.clone(),
        });
        self.drafted_polylines = prev.drafted_polylines;
        self.added_points = prev.added_points;
        self.qa_queue.flags = prev.qa_flags;
        self.feature_reviews = prev.feature_reviews;
        self.refresh_lines();
        self.status_msg = "Undo applied".into();
        true
    }

    fn redo(&mut self) -> bool {
        let Some(next) = self.redo_stack.pop() else {
            return false;
        };
        self.undo_stack.push(UndoSnapshot {
            drafted_polylines: self.drafted_polylines.clone(),
            added_points: self.added_points.clone(),
            qa_flags: self.qa_queue.flags.clone(),
            feature_reviews: self.feature_reviews.clone(),
        });
        self.drafted_polylines = next.drafted_polylines;
        self.added_points = next.added_points;
        self.qa_queue.flags = next.qa_flags;
        self.feature_reviews = next.feature_reviews;
        self.refresh_lines();
        self.status_msg = "Redo applied".into();
        true
    }

    fn finish_active_draft(&mut self) -> bool {
        if self.draft_active.len() < 2 {
            return false;
        }
        let mut check_doc = DxfDocument::default();
        if let Err(e) = check_doc.add_polyline(
            self.draft_layer.clone(),
            self.draft_active.clone(),
            false,
        ) {
            self.status_msg = format!("Draft error: {}", e);
            return false;
        }
        self.push_undo_snapshot();
        self.drafted_polylines.extend(check_doc.polylines);
        let n_verts = self.draft_active.len();
        self.draft_active.clear();
        self.refresh_lines();
        self.status_msg = format!(
            "Finished {} polyline ({} vertices; {} total drafted)",
            self.draft_layer,
            n_verts,
            self.drafted_polylines.len()
        );
        true
    }

    fn validate_workspace_path(path: &std::path::Path) -> Result<(), String> {
        let s = path.to_string_lossy();
        if s.trim().is_empty() || s.chars().any(|c| c.is_control()) {
            return Err("Invalid workspace path".into());
        }
        if !s.ends_with(".pcc.json") {
            return Err("Workspace path must end with .pcc.json".into());
        }
        if let Ok(meta) = std::fs::symlink_metadata(path) {
            if meta.file_type().is_symlink() {
                return Err("Refusing to access workspace through a symlink".into());
            }
        }
        Ok(())
    }

    fn save_workspace_to_path(&self, path: &std::path::Path) -> Result<(), String> {
        Self::validate_workspace_path(path)?;
        let ws = WorkspaceState {
            version: 1,
            source_path: self.cloud.source_path.clone(),
            camera_target: self.camera.target.to_array(),
            camera_distance: self.camera.distance,
            camera_yaw: self.camera.yaw,
            camera_pitch: self.camera.pitch,
            class_mask: self.class_mask,
            show_grid: self.show_grid,
            overlay_hidden_layers: self.overlay_hidden_layers.clone(),
            qa_queue: self.qa_queue.clone(),
            drafted_polylines: self.drafted_polylines.clone(),
            added_points: self.added_points.clone(),
            feature_reviews: self.feature_reviews.clone(),
        };
        let body = serde_json::to_string_pretty(&ws).map_err(|e| e.to_string())?;
        std::fs::write(path, body).map_err(|e| format!("Failed to write workspace: {}", e))
    }

    fn apply_workspace_state(&mut self, ws: WorkspaceState) -> Result<WorkspaceState, String> {
        if !ws.camera_target.iter().all(|v| v.is_finite())
            || !ws.camera_distance.is_finite()
            || !ws.camera_yaw.is_finite()
            || !ws.camera_pitch.is_finite()
        {
            return Err("Invalid workspace: camera fields must be finite numbers".into());
        }
        let norm = |p: &Option<PathBuf>| -> Option<PathBuf> {
            p.as_ref()
                .map(|path| std::fs::canonicalize(path).unwrap_or_else(|_| path.clone()))
        };
        let ws_norm = norm(&ws.source_path);
        let cur_norm = norm(&self.cloud.source_path);
        if ws_norm != cur_norm {
            return Err(format!(
                "Workspace source_path ({:?}) does not match currently loaded cloud ({:?})",
                ws.source_path, self.cloud.source_path
            ));
        }
        // Validate every drafted polyline (R12 layer name + >=2 finite vertices) to prevent DXF injection.
        let mut validated_drafts = DxfDocument::default();
        for pl in &ws.drafted_polylines {
            if pl.vertices.len() < 2
                || !pl
                    .vertices
                    .iter()
                    .all(|v| v[0].is_finite() && v[1].is_finite() && v[2].is_finite())
            {
                return Err(format!(
                    "Invalid workspace drafted polyline on layer {:?}: requires >=2 finite vertices",
                    pl.layer
                ));
            }
            validated_drafts
                .add_polyline(pl.layer.clone(), pl.vertices.clone(), pl.closed)
                .map_err(|e| format!("Invalid workspace drafted polyline: {}", e))?;
        }
        for pt in &ws.added_points {
            validated_drafts
                .add_point(pt.layer.clone(), pt.pos)
                .map_err(|e| format!("Invalid workspace added point: {}", e))?;
        }
        // Validate every QA flag layer name (even 0-1 vertex flags) and finite coordinates.
        for flag in &ws.qa_queue.flags {
            let mut qa_check = DxfDocument::default();
            qa_check
                .add_polyline(flag.layer.clone(), vec![[0.0; 3], [1.0; 3]], false)
                .map_err(|e| format!("Invalid workspace QA flag {}: {}", flag.id, e))?;
            if !flag
                .polyline_local
                .iter()
                .all(|v| v[0].is_finite() && v[1].is_finite() && v[2].is_finite())
            {
                return Err(format!("Invalid workspace QA flag {}: non-finite vertex", flag.id));
            }
        }
        // Loading a workspace replaces the session cleanly; clear undo/redo so undo never
        // produces a mixed camera/polyline state.
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.camera.target = glam::Vec3::from_array(ws.camera_target);
        self.camera.distance = ws.camera_distance.clamp(1.0, 20_000.0);
        self.camera.yaw = ws.camera_yaw;
        self.camera.pitch = ws.camera_pitch.clamp(-1.52, 1.52);
        self.class_mask = ws.class_mask;
        self.show_grid = ws.show_grid;
        self.overlay_hidden_layers = ws.overlay_hidden_layers.clone();
        self.qa_queue = ws.qa_queue.clone();
        self.drafted_polylines = validated_drafts.polylines;
        self.added_points = validated_drafts.points;
        self.feature_reviews = ws.feature_reviews.clone();
        self.active_feature_id = None;
        self.draft_active.clear();
        self.refresh_lines();
        Ok(ws)
    }

    fn load_workspace_from_path(&mut self, path: &std::path::Path) -> Result<WorkspaceState, String> {
        Self::validate_workspace_path(path)?;
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read workspace: {}", e))?;
        let ws: WorkspaceState =
            serde_json::from_str(&raw).map_err(|e| format!("Invalid workspace JSON: {}", e))?;
        self.apply_workspace_state(ws)
    }

    fn sync_slice_to_profile(&mut self) {
        if self.profile_sync_3d {
            let half = self.profile_depth * 0.5;
            self.slice.enabled = true;
            self.slice.min = [
                self.profile_center_x - half,
                self.cloud.bounds.min_local[1],
                self.cloud.bounds.min_local[2],
            ];
            self.slice.max = [
                self.profile_center_x + half,
                self.cloud.bounds.max_local[1],
                self.cloud.bounds.max_local[2],
            ];
            self.refresh_lines();
        }
    }

    fn step_profile(&mut self, delta: f32) {
        let min_x = self.cloud.bounds.min_local[0];
        let max_x = self.cloud.bounds.max_local[0];
        self.profile_center_x = (self.profile_center_x + delta).clamp(min_x, max_x);
        self.profile_visited = true;
        self.sync_slice_to_profile();
    }

    fn load_cloud_path(&mut self, path: PathBuf) {
        // Cancel any superseded in-flight decode so two clouds never decode in RAM at once.
        if let Some(prev) = self.loading.take() {
            prev.cancel.store(true, Ordering::Relaxed);
        }
        let label = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("pointcloud.laz")
            .to_string();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let (tx, rx) = mpsc::channel();
        self.status_msg = format!("Streaming {}…", label);
        self.loading = Some(InFlightLoad {
            started: Instant::now(),
            cancel,
            rx,
            expected_points: 0,
            streamed_points: Vec::new(),
            received_header: false,
            lens_picked: false,
            copc_node_count: None,
        });
        std::thread::spawn(move || {
            PointCloud::stream_from_las_path(&path, &cancel_worker, &tx);
        });
    }

    fn apply_load_result(&mut self, result: pcc_core::Result<PointCloud>, elapsed_ms: u128) {
        let was_startup = self.startup_load_pending;
        self.startup_load_pending = false;

        match result {
            Ok(c) => {
                self.camera
                    .fit_bounds(c.bounds.min_local, c.bounds.max_local);
                self.color_mode = default_color_mode_for_cloud(&c);
                self.highlight_class = None;
                self.class_mask = u32::MAX;
                self.class_counts = compute_class_counts(&c.points);
                self.measure_points.clear();
                self.draft_active.clear();
                self.drafted_polylines.clear();
                self.added_points.clear();
                self.feature_reviews.clear();
                self.active_feature_id = None;
                self.undo_stack.clear();
                self.redo_stack.clear();
                self.profile_center_x = (c.bounds.min_local[0] + c.bounds.max_local[0]) * 0.5;
                self.profile_sync_3d = false;
                self.show_slicer = false;
                self.slice = SliceBox {
                    enabled: false,
                    min: c.bounds.min_local,
                    max: c.bounds.max_local,
                };
                self.pending_gpu_upload = Some(Arc::clone(&c.points));
                self.qa_queue = QaQueue::default();
                self.overlay_dxf = None;
                self.overlay_hidden_layers.clear();
                self.pending_copilot_qa.clear();
                self.exported_once = false;
                self.status_msg = format!(
                    "Loaded {} ({} pts in {} ms)",
                    c.name,
                    c.points.len(),
                    elapsed_ms
                );
                self.cloud = c;
                self.refresh_lines();
            }
            Err(err) => {
                // Only restore demo GPU upload & QA flags when the initial CLI startup load fails.
                // A failed drag/drop or File->Open later must NEVER wipe existing QA progress.
                if was_startup && self.cloud.is_demo {
                    self.pending_gpu_upload = Some(Arc::clone(&self.cloud.points));
                    self.qa_queue = QaQueue::demo_corridor_flags();
                    self.refresh_lines();
                }
                self.status_msg = format!("Load error: {}", err);
            }
        }
    }

    fn poll_background_load(&mut self) {
        // Drain up to 4 chunks per frame (~2M pts/frame) so progressive streaming fills
        // smoothly while keeping the viewport at 60-120 FPS during background decode.
        let mut events = Vec::new();
        let mut disconnected = false;
        if let Some(load) = &self.loading {
            for _ in 0..4 {
                match load.rx.try_recv() {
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
                LoadStreamEvent::Header {
                    source_path,
                    name,
                    expected_points,
                    origin_world,
                    bounds,
                    crs,
                    copc_node_count,
                } => {
                    self.startup_load_pending = false;
                    self.camera.fit_bounds(bounds.min_local, bounds.max_local);
                    self.highlight_class = None;
                    self.class_mask = u32::MAX;
                    self.class_counts = [0usize; 32];
                    self.measure_points.clear();
                    self.draft_active.clear();
                    self.drafted_polylines.clear();
                    self.added_points.clear();
                    self.feature_reviews.clear();
                    self.active_feature_id = None;
                    self.undo_stack.clear();
                    self.redo_stack.clear();
                    self.profile_center_x = (bounds.min_local[0] + bounds.max_local[0]) * 0.5;
                    self.profile_sync_3d = false;
                    self.show_slicer = false;
                    self.slice = SliceBox {
                        enabled: false,
                        min: bounds.min_local,
                        max: bounds.max_local,
                    };
                    self.qa_queue = QaQueue::default();
                    self.overlay_dxf = None;
                    self.overlay_hidden_layers.clear();
                    self.pending_copilot_qa.clear();
                    self.exported_once = false;
                    self.pending_gpu_upload = None;
                    self.pending_gpu_chunks.clear();
                    self.pending_gpu_clear = true;
                    self.cloud = PointCloud {
                        source_path: Some(source_path),
                        input_sha256: None,
                        name: name.clone(),
                        is_demo: false,
                        origin_world,
                        bounds,
                        crs,
                        has_rgb: false,
                        has_classifications: false,
                        points: Arc::new(Vec::new()),
                    };
                    self.refresh_lines();
                    if let Some(load) = &mut self.loading {
                        load.expected_points = expected_points;
                        load.received_header = true;
                        load.copc_node_count = copc_node_count;
                        load.streamed_points
                            .reserve((expected_points as usize).min(16_000_000));
                    }
                    self.status_msg = match copc_node_count {
                        Some(n) => format!("Streaming {} (COPC {} nodes)…", name, n),
                        None => format!("Streaming {}…", name),
                    };
                }
                LoadStreamEvent::Chunk {
                    points,
                    has_rgb,
                    has_classifications,
                } => {
                    if let Some(load) = &mut self.loading {
                        if !load.lens_picked {
                            self.cloud.has_rgb = has_rgb;
                            self.cloud.has_classifications = has_classifications;
                            self.color_mode = default_color_mode_for_cloud(&self.cloud);
                            load.lens_picked = true;
                        } else {
                            self.cloud.has_rgb |= has_rgb;
                            self.cloud.has_classifications |= has_classifications;
                        }
                        for p in &points {
                            self.class_counts[p.classification().min(31) as usize] += 1;
                        }
                        load.streamed_points.extend_from_slice(&points);
                        self.pending_gpu_chunks.push(points);
                        let got = load.streamed_points.len();
                        let pct = if load.expected_points > 0 {
                            ((got as f64 / load.expected_points as f64) * 100.0).min(100.0)
                        } else {
                            0.0
                        };
                        self.status_msg = format!(
                            "Streaming {}: {:.1}M / {:.1}M pts ({:.0}%)…",
                            self.cloud.name,
                            got as f64 / 1_000_000.0,
                            load.expected_points as f64 / 1_000_000.0,
                            pct
                        );
                    }
                }
                LoadStreamEvent::Finished {
                    input_sha256,
                    bounds,
                    has_rgb,
                    has_classifications,
                } => {
                    if let Some(load) = self.loading.take() {
                        let elapsed_ms = load.started.elapsed().as_millis();
                        let pts = Arc::new(load.streamed_points);
                        self.cloud.input_sha256 = Some(input_sha256);
                        self.cloud.bounds = bounds;
                        self.cloud.has_rgb = has_rgb;
                        self.cloud.has_classifications = has_classifications;
                        self.cloud.points = Arc::clone(&pts);
                        self.pending_gpu_lod_rebuild = Some(pts);
                        self.status_msg = format!(
                            "Loaded {} ({} pts in {} ms)",
                            self.cloud.name,
                            self.cloud.points.len(),
                            elapsed_ms
                        );
                        self.refresh_lines();
                    }
                    return;
                }
                LoadStreamEvent::Error(err) => {
                    if let Some(load) = self.loading.take() {
                        self.apply_load_result(Err(err), load.started.elapsed().as_millis());
                    }
                    return;
                }
            }
        }

        if disconnected {
            if let Some(load) = self.loading.take() {
                self.apply_load_result(
                    Err(pcc_core::PccError::InvalidData(
                        "Background load worker terminated unexpectedly".into(),
                    )),
                    load.started.elapsed().as_millis(),
                );
            }
        }
    }

    fn poll_background_export(&mut self) {
        let state = self.export_rx.as_ref().map(|rx| rx.try_recv());
        match state {
            Some(Ok(res)) => {
                self.export_rx = None;
                match res {
                    Ok(msg) => {
                        self.exported_once = true;
                        self.status_msg = msg;
                    }
                    Err(err) => {
                        self.status_msg = err;
                    }
                }
            }
            Some(Err(mpsc::TryRecvError::Disconnected)) => {
                self.export_rx = None;
                self.status_msg = "Export worker terminated unexpectedly".into();
            }
            _ => {}
        }
    }

    fn focus_active_qa(&mut self) {
        if let Some(f) = self.qa_queue.active() {
            let pos = f.pos_local;
            self.camera.focus_on(pos, 14.0);
            self.profile_center_x = pos[0];
            self.sync_slice_to_profile();
        }
    }

    fn spawn_profile_worker(&mut self, key: ProfileCacheKey, max_samples: usize) {
        self.profile_recomputes += 1;
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let cloud = self.cloud.clone();
        let slice = self.slice;
        let center_x = self.profile_center_x;
        let depth = self.profile_depth;
        let sync_3d = self.profile_sync_3d;
        let (tx, rx) = mpsc::channel();
        let key_worker = key.clone();
        self.profile_inflight = Some(InFlightProfile { key, cancel, rx });
        std::thread::spawn(move || {
            if cancel_worker.load(Ordering::Relaxed) {
                return;
            }
            let sample =
                sample_profile_points(&cloud, &slice, center_x, depth, sync_3d, max_samples);
            let _ = tx.send((key_worker, sample));
        });
    }

    fn submit_copilot_prompt(&mut self) {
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

    fn apply_copilot_plan(&mut self, plan: CopilotPlan) {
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
                    let msg =
                        "Copilot aborted: QA decision requires an explicit FocusQaFlag first"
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
    /// an async screenshot capture will reply on the next frame.
    fn handle_control_rpc(&mut self, id: Value, method: &str, params: &Value) -> Option<Value> {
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

        match method {
            "pcc.ping" => ok(json!({
                "status": "ok",
                "version": env!("CARGO_PKG_VERSION"),
                "control_port": self.control_port,
            })),
            "pcc.state" => {
                self.expire_stale_external_activity(Instant::now());
                let (pending, accepted, rejected) = self.qa_queue.counts();
                let lens = match self.color_mode {
                    ColorMode::Rgb => "rgb",
                    ColorMode::Intensity => "intensity",
                    ColorMode::Elevation => "elevation",
                    ColorMode::AsprsClass => "asprs",
                };
                ok(json!({
                    "cloud_name": self.cloud.name,
                    "is_demo": self.cloud.is_demo,
                    "point_count": self.cloud.points.len(),
                    "crs": self.cloud.crs,
                    "origin_world": self.cloud.origin_world.to_array(),
                    "active_lens": lens,
                    "highlight_class": self.highlight_class,
                    "class_mask": self.class_mask,
                    "show_grid": self.show_grid,
                    "measure_points": self.measure_points,
                    "drafted_polylines_count": self.drafted_polylines.len(),
                    "undo_depth": self.undo_stack.len(),
                    "external_agent_active": self.external_agent_activity.is_some(),
                    "external_agent_stop_requested": self.external_agent_stop_requested,
                    "profile_station_x": self.profile_center_x,
                    "profile_depth": self.profile_depth,
                    "profile_sync_3d": self.profile_sync_3d,
                    "qa_counts": { "pending": pending, "accepted": accepted, "rejected": rejected },
                    "qa_flags": self.qa_queue.flags,
                }))
            }
            "pcc.audit" => {
                let audit = audit_scan(&self.cloud);
                ok(serde_json::to_value(audit).unwrap_or(Value::Null))
            }
            "pcc.open" => {
                if params.get("demo").and_then(|v| v.as_bool()) == Some(true) {
                    self.execute_command("demo");
                    return ok(json!({ "opened": "demo" }));
                }
                let Some(path_str) = params.get("path").and_then(|v| v.as_str()) else {
                    return err(-32602, "Invalid params: expected string 'path' or demo:true");
                };
                self.load_cloud_path(PathBuf::from(path_str));
                self.agent_toast = Some((format!("Opened {}", path_str), Instant::now()));
                ok(json!({ "loading": path_str }))
            }
            "pcc.view" => {
                // Phase 1: Parse and validate ALL parameters before mutating any state (atomic).
                let parsed_lens = match params.get("lens") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(s)) => match s.to_ascii_lowercase().as_str() {
                        "rgb" => Some(ColorMode::Rgb),
                        "intensity" => Some(ColorMode::Intensity),
                        "elevation" => Some(ColorMode::Elevation),
                        "asprs" => Some(ColorMode::AsprsClass),
                        _ => {
                            return err(
                                -32602,
                                "Invalid lens (expected rgb|intensity|elevation|asprs)",
                            );
                        }
                    },
                    Some(_) => return err(-32602, "Invalid lens: expected string"),
                };
                let parsed_highlight: Option<Option<u8>> = match params.get("highlight_class") {
                    None => None,
                    Some(Value::Null) => Some(None),
                    Some(Value::Number(n)) => match n.as_u64() {
                        Some(v) if v <= 255 => Some(Some(v as u8)),
                        _ => {
                            return err(
                                -32602,
                                "Invalid highlight_class: expected integer 0..=255, class name, or null",
                            );
                        }
                    },
                    Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                        "none" | "off" | "clear" | "" => Some(None),
                        "ground" => Some(Some(2)),
                        "low_veg" | "low-veg" => Some(Some(3)),
                        "med_veg" | "med-veg" => Some(Some(4)),
                        "veg" | "vegetation" | "high_veg" | "high-veg" | "trees" => Some(Some(5)),
                        "building" | "buildings" => Some(Some(6)),
                        "water" => Some(Some(9)),
                        "road" | "roads" | "pavement" => Some(Some(11)),
                        "wire" | "wires" | "conductor" => Some(Some(14)),
                        "pole" | "poles" | "tower" | "towers" => Some(Some(15)),
                        other => match other.parse::<u8>() {
                            Ok(v) => Some(Some(v)),
                            Err(_) => {
                                return err(
                                    -32602,
                                    "Invalid highlight_class (expected 0..=255, poles|ground|road|veg|building|water|wire|clear, or null)",
                                );
                            }
                        },
                    },
                    Some(_) => {
                        return err(
                            -32602,
                            "Invalid highlight_class: expected integer 0..=255, string, or null",
                        );
                    }
                };
                let parsed_cam = match params.get("camera") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(s)) => match s.to_ascii_lowercase().as_str() {
                        "top" => Some(CameraViewArg::Top),
                        "iso" => Some(CameraViewArg::Iso),
                        "front" => Some(CameraViewArg::Front),
                        "fit" => Some(CameraViewArg::Fit),
                        _ => return err(-32602, "Invalid camera (expected top|iso|front|fit)"),
                    },
                    Some(_) => return err(-32602, "Invalid camera: expected string"),
                };
                let parsed_qa_idx = match params.get("focus_qa") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(flag_id)) => {
                        match self
                            .qa_queue
                            .flags
                            .iter()
                            .position(|f| f.id.eq_ignore_ascii_case(flag_id))
                        {
                            Some(idx) => Some(idx),
                            None => return err(-32602, "QA flag id not found"),
                        }
                    }
                    Some(_) => return err(-32602, "Invalid focus_qa: expected string"),
                };
                let parsed_sync = match params.get("sync_3d") {
                    None | Some(Value::Null) => None,
                    Some(Value::Bool(b)) => Some(*b),
                    Some(_) => return err(-32602, "Invalid sync_3d: expected boolean"),
                };
                let parsed_step = match params.get("step_profile") {
                    None | Some(Value::Null) => None,
                    Some(v) => match v.as_f64() {
                        Some(d) if d.is_finite() => Some(d as f32),
                        _ => return err(-32602, "Invalid step_profile: expected finite number"),
                    },
                };
                let parsed_class_mask: Option<u32> = match params.get("hidden_classes") {
                    None => None,
                    Some(Value::Null) => Some(u32::MAX),
                    Some(Value::Array(arr)) => {
                        let mut mask = u32::MAX;
                        for item in arr {
                            match item.as_u64() {
                                Some(c) if c <= 31 => {
                                    mask &= !(1u32 << (c as u32));
                                }
                                _ => {
                                    return err(
                                        -32602,
                                        "Invalid hidden_classes: expected array of integers 0..=31",
                                    );
                                }
                            }
                        }
                        Some(mask)
                    }
                    Some(_) => {
                        return err(
                            -32602,
                            "Invalid hidden_classes: expected array of integers 0..=31 or null",
                        );
                    }
                };
                let parsed_show_grid = match params.get("show_grid") {
                    None | Some(Value::Null) => None,
                    Some(Value::Bool(b)) => Some(*b),
                    Some(_) => return err(-32602, "Invalid show_grid: expected boolean"),
                };
                let parsed_hidden_overlay: Option<BTreeSet<String>> =
                    match params.get("hidden_overlay_layers") {
                        None => None,
                        Some(Value::Null) => Some(BTreeSet::new()),
                        Some(Value::Array(arr)) => {
                            let mut set = BTreeSet::new();
                            for item in arr {
                                match item.as_str() {
                                    Some(s) => {
                                        set.insert(s.to_string());
                                    }
                                    None => {
                                        return err(
                                            -32602,
                                            "Invalid hidden_overlay_layers: expected array of strings",
                                        );
                                    }
                                }
                            }
                            Some(set)
                        }
                        Some(_) => {
                            return err(
                                -32602,
                                "Invalid hidden_overlay_layers: expected array of strings or null",
                            );
                        }
                    };
                let parsed_qa_filter = match params.get("qa_status_filter") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                        "all" => Some(QaStatusFilter::All),
                        "pending" => Some(QaStatusFilter::Pending),
                        "accepted" => Some(QaStatusFilter::Accepted),
                        "rejected" => Some(QaStatusFilter::Rejected),
                        _ => {
                            return err(
                                -32602,
                                "Invalid qa_status_filter (expected all|pending|accepted|rejected)",
                            );
                        }
                    },
                    Some(_) => return err(-32602, "Invalid qa_status_filter: expected string"),
                };

                // Phase 2: Apply all validated changes atomically.
                let mut lines_dirty = false;
                if let Some(lens) = parsed_lens {
                    self.color_mode = lens;
                }
                if let Some(hc) = parsed_highlight {
                    self.highlight_class = hc;
                }
                if let Some(mask) = parsed_class_mask {
                    self.class_mask = mask;
                }
                if let Some(grid) = parsed_show_grid {
                    self.show_grid = grid;
                    lines_dirty = true;
                }
                if let Some(hidden_ov) = parsed_hidden_overlay {
                    self.overlay_hidden_layers = hidden_ov;
                    lines_dirty = true;
                }
                if let Some(qf) = parsed_qa_filter {
                    self.qa_status_filter = qf;
                    lines_dirty = true;
                }
                if let Some(cam) = parsed_cam {
                    match cam {
                        CameraViewArg::Top => self.camera.set_top_view(),
                        CameraViewArg::Iso => self.camera.set_iso_view(),
                        CameraViewArg::Front => self.camera.set_front_view(),
                        CameraViewArg::Fit => self
                            .camera
                            .fit_bounds(self.cloud.bounds.min_local, self.cloud.bounds.max_local),
                    }
                }
                if let Some(idx) = parsed_qa_idx {
                    self.show_qa = true;
                    self.qa_queue.active_index = idx;
                    self.focus_active_qa();
                }
                if let Some(sync) = parsed_sync {
                    self.profile_sync_3d = sync;
                    if sync {
                        self.show_profile = true;
                        self.sync_slice_to_profile();
                    } else {
                        self.slice.enabled = self.show_slicer;
                    }
                    lines_dirty = true;
                }
                if let Some(delta) = parsed_step {
                    self.step_profile(delta);
                }
                if lines_dirty {
                    self.refresh_lines();
                }
                self.agent_toast = Some(("Updated viewport".into(), Instant::now()));
                ok(json!({ "updated": true }))
            }
            "pcc.run_ai" => {
                let Some(wf_str) = params.get("workflow").and_then(|v| v.as_str()) else {
                    return err(-32602, "Invalid params: expected string 'workflow' (corridor|canopy)");
                };
                let Some(workflow) = NarrowAiWorkflow::from_str_loose(wf_str) else {
                    return err(-32602, "Invalid workflow (expected corridor|canopy)");
                };
                let target = match params.get("target") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(s)) => match NarrowAiTarget::from_str_loose(s) {
                        Some(t) => Some(t),
                        None => return err(-32602, "Invalid target (expected auto|local|cloud)"),
                    },
                    Some(_) => return err(-32602, "Invalid target: expected string"),
                };
                let force = params.get("force").and_then(|v| v.as_bool()).unwrap_or(false);
                if self.cloud.source_path.is_none() {
                    return err(-32000, "No local .las/.laz file is currently loaded");
                }
                let preflight = preflight_narrow_ai(&self.cloud, workflow);
                if let Some(reason) = preflight.blocking_reason {
                    if !force {
                        return err(
                            -32000,
                            &format!(
                                "Pre-flight mismatch: {}. Pass force:true to override.",
                                reason
                            ),
                        );
                    }
                }
                self.trigger_narrow_ai(workflow, target);
                ok(json!({
                    "started": true,
                    "workflow": workflow.job_type(),
                    "display_name": workflow.display_name(),
                    "warnings": preflight.warnings,
                }))
            }
            "pcc.batch_submit" => {
                let Some(files_arr) = params.get("files").and_then(|v| v.as_array()) else {
                    return err(-32602, "Invalid params: expected string array 'files'");
                };
                let mut files = Vec::new();
                for f in files_arr {
                    let Some(s) = f.as_str() else {
                        return err(-32602, "Invalid params: every item in 'files' must be a string");
                    };
                    files.push(PathBuf::from(s));
                }
                let Some(wf_arr) = params.get("workflows").and_then(|v| v.as_array()) else {
                    return err(-32602, "Invalid params: expected string array 'workflows'");
                };
                let mut workflows = Vec::new();
                for w in wf_arr {
                    let Some(s) = w.as_str().and_then(NarrowAiWorkflow::from_str_loose) else {
                        return err(-32602, "Invalid workflow in 'workflows' (expected corridor|canopy)");
                    };
                    if !workflows.contains(&s) {
                        workflows.push(s);
                    }
                }
                let target = match params.get("target") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(s)) => match NarrowAiTarget::from_str_loose(s) {
                        Some(t) => Some(t),
                        None => return err(-32602, "Invalid target (expected auto|local|cloud)"),
                    },
                    Some(_) => return err(-32602, "Invalid target: expected string"),
                };
                match self.start_batch_queue(files, workflows, target) {
                    Ok(total) => {
                        self.show_narrow_ai = true;
                        self.narrow_ai_batch_tab = true;
                        self.agent_toast = Some((format!("Started batch ({} jobs)", total), Instant::now()));
                        ok(json!({ "started": true, "total_jobs": total }))
                    }
                    Err(msg) => err(-32000, &msg),
                }
            }
            "pcc.batch_status" => {
                let completed = self
                    .batch_items
                    .iter()
                    .filter(|i| i.state == BatchItemState::Completed)
                    .count();
                let failed = self
                    .batch_items
                    .iter()
                    .filter(|i| i.state == BatchItemState::Failed)
                    .count();
                ok(json!({
                    "running": self.batch_rx.is_some(),
                    "total": self.batch_items.len(),
                    "completed": completed,
                    "failed": failed,
                    "items": self.batch_items,
                }))
            }
            "pcc.load_overlay" => {
                let dxf_path = params.get("dxf_path").and_then(|v| v.as_str());
                let qa_path = params.get("qa_json_path").and_then(|v| v.as_str());
                if dxf_path.is_none() && qa_path.is_none() {
                    return err(
                        -32602,
                        "Invalid params: provide 'dxf_path' and/or 'qa_json_path'",
                    );
                }
                let mut poly_count = 0usize;
                let mut point_count = 0usize;
                if let Some(p) = dxf_path {
                    match DxfDocument::from_dxf_path(p) {
                        Ok(doc) => {
                            poly_count = doc.polylines.len();
                            point_count = doc.points.len();
                            self.overlay_dxf = Some(doc);
                            self.overlay_hidden_layers.clear();
                        }
                        Err(e) => return err(-32000, &format!("Failed to load DXF: {}", e)),
                    }
                }
                let mut qa_count = self.qa_queue.flags.len();
                if let Some(p) = qa_path {
                    match QaQueue::from_corridor_qa_json(p, self.cloud.origin_world) {
                        Ok(q) => {
                            qa_count = q.flags.len();
                            self.qa_queue = q;
                            self.undo_stack.clear();
                            self.redo_stack.clear();
                            self.show_qa = true;
                        }
                        Err(e) => return err(-32000, &format!("Failed to load QA JSON: {}", e)),
                    }
                }
                self.refresh_lines();
                let msg = format!(
                    "Loaded CAD overlay ({} lines, {} points, {} QA pins)",
                    poly_count, point_count, qa_count
                );
                self.status_msg = msg.clone();
                self.agent_toast = Some((msg, Instant::now()));
                ok(json!({
                    "loaded": true,
                    "polylines": poly_count,
                    "points": point_count,
                    "qa_flags": qa_count,
                }))
            }
            "pcc.activity" => {
                let active = params
                    .get("active")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let now = Instant::now();
                if active {
                    let label = params
                        .get("label")
                        .and_then(|v| v.as_str())
                        .unwrap_or("AI Agent working…")
                        .to_string();
                    let ttl_secs = params
                        .get("ttl_secs")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(600)
                        .clamp(10, 3600);
                    let ttl = Duration::from_secs(ttl_secs);
                    let cloud_name = self.cloud.name.clone();
                    let started = match &self.external_agent_activity {
                        Some(prev) if prev.label == label && prev.cloud_name == cloud_name => {
                            prev.started
                        }
                        _ => now,
                    };
                    self.external_agent_stop_requested = false;
                    self.external_agent_activity = Some(ExternalAgentActivity {
                        label,
                        cloud_name: cloud_name.clone(),
                        started,
                        last_heartbeat: now,
                        ttl,
                    });
                    ok(json!({
                        "active": true,
                        "cloud_name": cloud_name,
                        "ttl_secs": ttl_secs,
                        "stop_requested": false,
                    }))
                } else {
                    self.external_agent_activity = None;
                    ok(json!({
                        "active": false,
                        "stop_requested": self.external_agent_stop_requested,
                    }))
                }
            }
            "pcc.measure" => {
                let parse_pt3 = |v: &Value| -> Option<[f64; 3]> {
                    let arr = v.as_array()?;
                    if arr.len() != 3 {
                        return None;
                    }
                    let x = arr[0].as_f64()?;
                    let y = arr[1].as_f64()?;
                    let z = arr[2].as_f64()?;
                    if x.is_finite() && y.is_finite() && z.is_finite() {
                        Some([x, y, z])
                    } else {
                        None
                    }
                };
                if params.get("clear").and_then(|v| v.as_bool()) == Some(true) {
                    self.measure_points.clear();
                    self.refresh_lines();
                    return ok(json!({ "cleared": true }));
                }
                if let (Some(v1), Some(v2)) = (params.get("p1"), params.get("p2")) {
                    let (Some(p1), Some(p2)) = (parse_pt3(v1), parse_pt3(v2)) else {
                        return err(-32602, "Invalid params: p1 and p2 must be [x, y, z] finite numbers");
                    };
                    let d = measure_distance(p1, p2);
                    return ok(serde_json::to_value(d).unwrap_or(Value::Null));
                }
                if let Some(pts_val) = params.get("points") {
                    let Some(arr) = pts_val.as_array() else {
                        return err(-32602, "Invalid params: 'points' must be an array of [x, y, z]");
                    };
                    let mut pts = Vec::with_capacity(arr.len());
                    for item in arr {
                        let Some(p) = parse_pt3(item) else {
                            return err(-32602, "Invalid params: every point must be [x, y, z] finite numbers");
                        };
                        pts.push(p);
                    }
                    let mut total_slope = 0.0f64;
                    let mut total_horiz = 0.0f64;
                    for seg in pts.windows(2) {
                        let d = measure_distance(seg[0], seg[1]);
                        total_slope += d.slope_dist;
                        total_horiz += d.horiz_dist;
                    }
                    let area_2d = polygon_area_2d(&pts);
                    return ok(json!({
                        "point_count": pts.len(),
                        "total_slope_dist": total_slope,
                        "total_horiz_dist": total_horiz,
                        "polygon_area_2d": area_2d,
                    }));
                }
                let world_pts: Vec<[f64; 3]> =
                    self.measure_points.iter().map(|m| m.world_xyz).collect();
                let last_distance = if world_pts.len() >= 2 {
                    let n = world_pts.len();
                    Some(measure_distance(world_pts[n - 2], world_pts[n - 1]))
                } else {
                    None
                };
                let area_2d = polygon_area_2d(&world_pts);
                ok(json!({
                    "points": self.measure_points,
                    "last_distance": last_distance,
                    "polygon_area_2d": area_2d,
                }))
            }
            "pcc.draft" => {
                if params.get("undo").and_then(|v| v.as_bool()) == Some(true) {
                    let undone = self.undo();
                    return ok(json!({ "undone": undone, "drafted_count": self.drafted_polylines.len() }));
                }
                if params.get("redo").and_then(|v| v.as_bool()) == Some(true) {
                    let redone = self.redo();
                    return ok(json!({ "redone": redone, "drafted_count": self.drafted_polylines.len() }));
                }
                if params.get("clear").and_then(|v| v.as_bool()) == Some(true) {
                    self.push_undo_snapshot();
                    self.drafted_polylines.clear();
                    self.draft_active.clear();
                    self.refresh_lines();
                    return ok(json!({ "cleared": true, "drafted_count": 0 }));
                }
                let Some(layer) = params.get("layer").and_then(|v| v.as_str()) else {
                    return err(-32602, "Invalid params: expected string 'layer' or undo/redo/clear");
                };
                let Some(verts_arr) = params.get("vertices").and_then(|v| v.as_array()) else {
                    return err(-32602, "Invalid params: expected array 'vertices' of [x, y, z]");
                };
                if verts_arr.len() < 2 {
                    return err(-32602, "Invalid params: polyline requires at least 2 vertices");
                }
                let mut vertices = Vec::with_capacity(verts_arr.len());
                for v in verts_arr {
                    let Some(a) = v.as_array() else {
                        return err(-32602, "Invalid vertex: expected [x, y, z]");
                    };
                    if a.len() != 3 {
                        return err(-32602, "Invalid vertex: expected 3 coordinates [x, y, z]");
                    }
                    let (Some(x), Some(y), Some(z)) = (a[0].as_f64(), a[1].as_f64(), a[2].as_f64())
                    else {
                        return err(-32602, "Invalid vertex: coordinates must be numbers");
                    };
                    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                        return err(-32602, "Invalid vertex: coordinates must be finite");
                    }
                    vertices.push([x, y, z]);
                }
                let closed = params.get("closed").and_then(|v| v.as_bool()).unwrap_or(false);
                let mut check = DxfDocument::default();
                if let Err(e) = check.add_polyline(layer, vertices, closed) {
                    return err(-32602, &e.to_string());
                }
                self.push_undo_snapshot();
                let vcount = check.polylines[0].vertices.len();
                self.drafted_polylines.extend(check.polylines);
                self.refresh_lines();
                self.agent_toast = Some((format!("Drafted {} ({} pts)", layer, vcount), Instant::now()));
                ok(json!({
                    "added": true,
                    "layer": layer,
                    "vertex_count": vcount,
                    "drafted_count": self.drafted_polylines.len(),
                }))
            }
            "pcc.save_workspace" => {
                let Some(path_str) = params.get("path").and_then(|v| v.as_str()) else {
                    return err(-32602, "Invalid params: expected string 'path'");
                };
                if path_str.trim().is_empty() {
                    return err(-32602, "Invalid params: 'path' cannot be empty");
                }
                match self.save_workspace_to_path(std::path::Path::new(path_str)) {
                    Ok(()) => {
                        self.status_msg = format!("Saved workspace to {}", path_str);
                        self.agent_toast = Some(("Saved workspace".into(), Instant::now()));
                        ok(json!({ "saved": true, "path": path_str }))
                    }
                    Err(e) => err(-32000, &e),
                }
            }
            "pcc.load_workspace" => {
                let Some(path_str) = params.get("path").and_then(|v| v.as_str()) else {
                    return err(-32602, "Invalid params: expected string 'path'");
                };
                if path_str.trim().is_empty() {
                    return err(-32602, "Invalid params: 'path' cannot be empty");
                }
                match self.load_workspace_from_path(std::path::Path::new(path_str)) {
                    Ok(ws) => {
                        self.status_msg = format!("Loaded workspace from {}", path_str);
                        self.agent_toast = Some(("Loaded workspace".into(), Instant::now()));
                        ok(json!({
                            "loaded": true,
                            "path": path_str,
                            "drafted_polylines": ws.drafted_polylines.len(),
                            "qa_flags": ws.qa_queue.flags.len(),
                        }))
                    }
                    Err(e) => err(-32000, &e),
                }
            }
            "pcc.review" => {
                // Phase 1: Validate all parameters before mutating state.
                let parsed_tab = match params.get("tab") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                        "qa" | "qa_flags" => Some(ReviewTab::QaFlags),
                        "features" | "all_features" | "all" => Some(ReviewTab::AllFeatures),
                        _ => return err(-32602, "Invalid tab (expected 'qa' or 'features')"),
                    },
                    Some(_) => return err(-32602, "Invalid tab: expected string"),
                };
                let parsed_action = match params.get("action") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                        "accept" | "verify" => Some("accept"),
                        "reject" => Some("reject"),
                        "next" | "skip" => Some("next"),
                        "prev" | "back" => Some("prev"),
                        _ => {
                            return err(
                                -32602,
                                "Invalid action (expected accept|reject|next|prev)",
                            );
                        }
                    },
                    Some(_) => return err(-32602, "Invalid action: expected string"),
                };
                let parsed_add_point = match params.get("add_point") {
                    None | Some(Value::Null) => None,
                    Some(obj) => {
                        let Some(layer) = obj.get("layer").and_then(|v| v.as_str()) else {
                            return err(-32602, "Invalid add_point: expected string 'layer'");
                        };
                        let Some(arr) = obj.get("pos").and_then(|v| v.as_array()) else {
                            return err(-32602, "Invalid add_point: expected [x, y, z] 'pos'");
                        };
                        if arr.len() != 3 {
                            return err(-32602, "Invalid add_point: 'pos' must have 3 elements");
                        }
                        let (Some(x), Some(y), Some(z)) =
                            (arr[0].as_f64(), arr[1].as_f64(), arr[2].as_f64())
                        else {
                            return err(-32602, "Invalid add_point: coordinates must be numbers");
                        };
                        let mut check = DxfDocument::default();
                        if let Err(e) = check.add_point(layer, [x, y, z]) {
                            return err(-32602, &e.to_string());
                        }
                        Some(DxfPoint3d {
                            layer: layer.to_string(),
                            pos: [x, y, z],
                        })
                    }
                };

                let parsed_focus_id = match params.get("focus_id") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(s)) => {
                        let found = self
                            .all_review_features()
                            .into_iter()
                            .find(|it| it.id == *s);
                        match found {
                            Some(item) => Some(item),
                            None => return err(-32602, "focus_id not found in review features"),
                        }
                    }
                    Some(_) => return err(-32602, "Invalid focus_id: expected string"),
                };
                let want_list = params.get("list").and_then(|v| v.as_bool()).unwrap_or(false);

                // Phase 2: Apply validated changes.
                if let Some(tab) = parsed_tab {
                    self.review_tab = tab;
                    self.show_qa = true;
                }
                if let Some(item) = parsed_focus_id {
                    self.review_tab = ReviewTab::AllFeatures;
                    self.show_qa = true;
                    self.focus_review_feature(&item);
                }
                if let Some(pt) = parsed_add_point {
                    let id = feature_id_for_point(&pt.layer, pt.pos);
                    self.push_undo_snapshot();
                    self.added_points.push(pt);
                    self.feature_reviews
                        .insert(id.clone(), FeatureReviewStatus::Verified);
                    self.active_feature_id = Some(id);
                    self.refresh_lines();
                }
                if let Some(act) = parsed_action {
                    match act {
                        "accept" => match self.review_tab {
                            ReviewTab::AllFeatures => {
                                self.punch_active_feature(FeatureReviewStatus::Verified);
                            }
                            ReviewTab::QaFlags => {
                                if self.set_active_qa_status_with_undo(QaStatus::Accepted) {
                                    self.refresh_lines();
                                    self.focus_active_qa();
                                }
                            }
                        },
                        "reject" => match self.review_tab {
                            ReviewTab::AllFeatures => {
                                self.punch_active_feature(FeatureReviewStatus::Rejected);
                            }
                            ReviewTab::QaFlags => {
                                if self.set_active_qa_status_with_undo(QaStatus::Rejected) {
                                    self.refresh_lines();
                                    self.focus_active_qa();
                                }
                            }
                        },
                        "next" => {
                            self.step_visible_review(1);
                        }
                        "prev" => {
                            self.step_visible_review(-1);
                        }
                        _ => {}
                    }
                }
                let tab_str = match self.review_tab {
                    ReviewTab::QaFlags => "qa",
                    ReviewTab::AllFeatures => "features",
                };
                let mut res = json!({
                    "tab": tab_str,
                    "active_feature_id": self.active_feature_id,
                    "layers": self.layer_punchcard_summary(),
                });
                if want_list {
                    let vis: Vec<Value> = self
                        .visible_review_features()
                        .into_iter()
                        .take(200)
                        .map(|it| {
                            json!({
                                "id": it.id,
                                "layer": it.layer,
                                "label": it.label,
                                "origin": it.origin,
                                "status": it.status,
                            })
                        })
                        .collect();
                    res["features"] = Value::Array(vis);
                }
                ok(res)
            }
            _ => err(-32601, "Method not found"),
        }
    }

    fn expire_stale_rpc_screenshot(&mut self, timeout: Duration) {
        let expired = self
            .rpc_screenshot_reply
            .as_ref()
            .is_some_and(|(_, _, started, _)| started.elapsed() >= timeout);
        if expired {
            if let Some((id, _, _, reply_tx)) = self.rpc_screenshot_reply.take() {
                let _ = reply_tx.send(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32000, "message": "Screenshot capture timed out" }
                }));
            }
        }
    }

    fn poll_control_requests(&mut self, ctx: &egui::Context) {
        self.expire_stale_rpc_screenshot(RPC_SCREENSHOT_TIMEOUT);
        let mut envelopes = Vec::new();
        if let Some(rx) = &self.control_rx {
            while let Ok(env) = rx.try_recv() {
                envelopes.push(env);
            }
        }
        for env in envelopes {
            if env.method == "pcc.screenshot" {
                if self.rpc_screenshot_reply.is_some() {
                    let _ = env.reply_tx.send(json!({
                        "jsonrpc": "2.0",
                        "id": env.id,
                        "error": { "code": -32000, "message": "Screenshot already in progress" }
                    }));
                    continue;
                }
                let out_res = env
                    .params
                    .get("out")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| "Invalid params: expected string 'out'".to_string())
                    .and_then(|s| validate_screenshot_path(s).map_err(|e| e.to_string()));
                match out_res {
                    Ok(valid_path) => {
                        self.rpc_screenshot_reply =
                            Some((env.id, valid_path, env.enqueued_at, env.reply_tx));
                        ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(
                            egui::UserData::default(),
                        ));
                    }
                    Err(msg) => {
                        let _ = env.reply_tx.send(json!({
                            "jsonrpc": "2.0",
                            "id": env.id,
                            "error": { "code": -32602, "message": msg }
                        }));
                    }
                }
                continue;
            }
            if let Some(resp) = self.handle_control_rpc(env.id, &env.method, &env.params) {
                let _ = env.reply_tx.send(resp);
            }
        }
    }

    fn refresh_narrow_ai_health(&mut self) {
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

    fn trigger_narrow_ai(&mut self, workflow: NarrowAiWorkflow, target_override: Option<NarrowAiTarget>) {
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

    fn start_batch_queue(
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

    fn poll_background_narrow_ai(&mut self) {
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
                        if let Some(slot) = self.batch_items.iter_mut().find(|i| i.id == updated.id) {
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

    fn poll_background_copilot(&mut self) {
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

    fn cancel_active_ai(&mut self) {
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

    fn expire_stale_external_activity(&mut self, now: Instant) {
        if let Some(act) = &self.external_agent_activity {
            if now.saturating_duration_since(act.last_heartbeat) >= act.ttl {
                self.external_agent_activity = None;
            }
        }
    }

    /// Top-center floating AI Activity Island + subtle breathing viewport border.
    /// Zero footprint when idle; never collides with Top-Left Guide, Top-Right Legend/Drawer,
    /// or Bottom-Center Camera Pill.
    fn draw_ai_activity_overlay(&mut self, ctx: &egui::Context, viewport_rect: egui::Rect) {
        const AGENT_TOAST_TTL: Duration = Duration::from_secs(3);
        let now = Instant::now();
        self.expire_stale_external_activity(now);
        if let Some((_, t)) = &self.agent_toast {
            if now.saturating_duration_since(*t) >= AGENT_TOAST_TTL {
                self.agent_toast = None;
            }
        }

        let active_in_flight: Option<(String, Instant, bool)> = if let Some(t) = self.copilot_started
        {
            Some((
                format!("Copilot ({}) · Planning…", self.copilot_config.model),
                t,
                true,
            ))
        } else if let Some(t) = self.narrow_ai_started {
            Some((format!("{} · Running…", self.narrow_ai_active_label), t, true))
        } else if let Some(t) = self.batch_started {
            let done_cnt = self
                .batch_items
                .iter()
                .filter(|i| {
                    matches!(
                        i.state,
                        BatchItemState::Completed | BatchItemState::Failed | BatchItemState::Cancelled
                    )
                })
                .count();
            let total = self.batch_items.len().max(1);
            let cur_wf = self
                .batch_items
                .iter()
                .find(|i| i.state == BatchItemState::Running)
                .map(|i| i.workflow.display_name())
                .unwrap_or("Batch");
            Some((
                format!("Batch {}/{} · {}", (done_cnt + 1).min(total), total, cur_wf),
                t,
                true,
            ))
        } else if let Some(act) = &self.external_agent_activity {
            Some((
                format_external_activity_label(act, &self.cloud.name),
                act.started,
                true,
            ))
        } else {
            None
        };

        let toast_label = if active_in_flight.is_none() {
            self.agent_toast.as_ref().map(|(l, _)| l.clone())
        } else {
            None
        };

        if active_in_flight.is_none() && toast_label.is_none() {
            return;
        }

        // Subtle 2 px breathing cyan/indigo border around the 3D viewport perimeter.
        let phase = (ctx.input(|i| i.time) * 3.2).sin() as f32 * 0.5 + 0.5;
        let border_alpha = if active_in_flight.is_some() {
            (95.0 + phase * 115.0) as u8
        } else {
            130u8
        };
        let accent = egui::Color32::from_rgba_unmultiplied(78, 188, 255, border_alpha);
        ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("pcc_ai_border"),
        ))
        .rect_stroke(
            viewport_rect.shrink(1.0),
            0.0,
            egui::Stroke::new(2.0_f32, accent),
            egui::StrokeKind::Inside,
        );

        let top_center = egui::pos2(viewport_rect.center().x, viewport_rect.top() + 18.0);
        egui::Area::new(egui::Id::new("pcc_ai_activity_island"))
            .pivot(egui::Align2::CENTER_TOP)
            .fixed_pos(top_center)
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                egui::Frame::NONE
                    .fill(egui::Color32::from_rgba_unmultiplied(15, 22, 34, 240))
                    .stroke(egui::Stroke::new(
                        1.2_f32,
                        egui::Color32::from_rgb(74, 168, 248),
                    ))
                    .corner_radius(16.0)
                    .inner_margin(egui::Margin::symmetric(12, 6))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            if let Some((label, started, cancellable)) = &active_in_flight {
                                ui.add(egui::Spinner::new().size(14.0));
                                let secs = now.saturating_duration_since(*started).as_secs_f32();
                                ui.label(
                                    egui::RichText::new(format!("{}  {:.1}s", label, secs))
                                        .small()
                                        .strong()
                                        .color(egui::Color32::from_rgb(220, 238, 255)),
                                );
                                if *cancellable
                                    && ui
                                        .add(
                                            egui::Button::new(
                                                egui::RichText::new("Stop")
                                                    .small()
                                                    .color(egui::Color32::from_rgb(255, 195, 195)),
                                            )
                                            .fill(egui::Color32::from_rgb(96, 34, 38)),
                                        )
                                        .clicked()
                                {
                                    self.cancel_active_ai();
                                }
                            } else if let Some(label) = &toast_label {
                                ui.label(
                                    egui::RichText::new(format!("AI Agent -> {}", label))
                                        .small()
                                        .strong()
                                        .color(egui::Color32::from_rgb(138, 214, 255)),
                                );
                            }
                        });
                    });
            });
    }

    fn poll_background_profile(&mut self) {
        let state = self.profile_inflight.as_ref().map(|p| p.rx.try_recv());
        match state {
            Some(Ok((key, sample))) => {
                self.profile_inflight = None;
                self.profile_cache = Some((key, sample));
                if let Some((next_key, max_samples)) = self.profile_queued_key.take() {
                    if self.profile_cache.as_ref().map(|(k, _)| k) != Some(&next_key) {
                        self.spawn_profile_worker(next_key, max_samples);
                    }
                }
            }
            Some(Err(mpsc::TryRecvError::Disconnected)) => {
                // Previous worker was cancelled and exited without sending; launch queued key now.
                self.profile_inflight = None;
                if let Some((next_key, max_samples)) = self.profile_queued_key.take() {
                    if self.profile_cache.as_ref().map(|(k, _)| k) != Some(&next_key) {
                        self.spawn_profile_worker(next_key, max_samples);
                    }
                }
            }
            _ => {}
        }
    }

    /// Return the latest cached `ProfileSample` immediately (never blocking the UI thread).
    /// Allows at most ONE in-flight worker at a time; newer keys during rapid slider drags
    /// cancel the stale worker and coalesce into a single queued request.
    fn get_or_update_profile(&mut self, max_samples: usize) -> ProfileSample {
        let key = ProfileCacheKey::from_state(
            &self.cloud,
            &self.slice,
            self.profile_center_x,
            self.profile_depth,
            self.profile_sync_3d,
        );
        if let Some((cached_key, cached_sample)) = &self.profile_cache {
            if *cached_key == key {
                return cached_sample.clone();
            }
        }

        match &self.profile_inflight {
            Some(inflight) if inflight.key == key => {
                // Already computing this exact key.
            }
            Some(inflight) => {
                // Coalesce rapid drag updates: cancel stale worker and remember only the newest key.
                inflight.cancel.store(true, Ordering::Relaxed);
                self.profile_queued_key = Some((key, max_samples));
            }
            None => {
                self.spawn_profile_worker(key, max_samples);
            }
        }

        if let Some((_, prev)) = &self.profile_cache {
            prev.clone()
        } else {
            ProfileSample {
                points: Vec::new(),
                cross_min: self.cloud.bounds.min_local[1],
                cross_max: self.cloud.bounds.max_local[1],
            }
        }
    }

    /// Pure single-key shortcut handler (only fires when no modifier keys are held,
    /// so reflexive Cmd/Ctrl+A or Cmd/Ctrl+R can NEVER silently record QA decisions).
    fn handle_unmodified_key(&mut self, key: egui::Key, modifiers: egui::Modifiers) {
        if !modifiers.is_none() {
            return;
        }
        let mut qa_changed = false;
        match key {
            egui::Key::Num1 => self.color_mode = ColorMode::Rgb,
            egui::Key::Num2 => self.color_mode = ColorMode::Intensity,
            egui::Key::Num3 => self.color_mode = ColorMode::Elevation,
            egui::Key::Num4 => self.color_mode = ColorMode::AsprsClass,
            egui::Key::OpenBracket => self.step_profile(-self.profile_step),
            egui::Key::CloseBracket => self.step_profile(self.profile_step),
            egui::Key::F => {
                self.camera
                    .fit_bounds(self.cloud.bounds.min_local, self.cloud.bounds.max_local);
            }
            egui::Key::M => {
                self.measure_mode = !self.measure_mode;
                if self.measure_mode {
                    self.draft_mode = false;
                    self.drop_point_mode = false;
                    self.status_msg =
                        "Measure mode ON · Left-click cloud points for exact f64 E/N/Z & distance"
                            .into();
                } else {
                    self.status_msg = "Measure mode OFF".into();
                }
            }
            egui::Key::D => {
                self.draft_mode = !self.draft_mode;
                if self.draft_mode {
                    self.measure_mode = false;
                    self.drop_point_mode = false;
                    self.status_msg = format!(
                        "Draft mode ON ({}) · Left-click points, Enter to finish polyline",
                        self.draft_layer
                    );
                } else {
                    self.status_msg = "Draft mode OFF".into();
                }
            }
            egui::Key::P => {
                self.drop_point_mode = !self.drop_point_mode;
                if self.drop_point_mode {
                    self.measure_mode = false;
                    self.draft_mode = false;
                    self.status_msg = format!(
                        "Drop Point mode ON ({}) · Left-click cloud to add human-verified point",
                        self.drop_point_layer
                    );
                } else {
                    self.status_msg = "Drop Point mode OFF".into();
                }
            }
            egui::Key::Enter if self.draft_mode => {
                self.finish_active_draft();
            }
            egui::Key::Escape => {
                if self.draft_mode && !self.draft_active.is_empty() {
                    self.draft_active.clear();
                    self.refresh_lines();
                    self.status_msg = "Cleared active draft vertices".into();
                } else if self.measure_mode && !self.measure_points.is_empty() {
                    self.measure_points.clear();
                    self.refresh_lines();
                    self.status_msg = "Cleared measurement points".into();
                }
            }
            egui::Key::Q => self.show_qa = !self.show_qa,
            egui::Key::A if self.show_qa => match self.review_tab {
                ReviewTab::QaFlags => {
                    qa_changed = self.set_active_qa_status_with_undo(QaStatus::Accepted);
                }
                ReviewTab::AllFeatures => {
                    self.punch_active_feature(FeatureReviewStatus::Verified);
                }
            },
            egui::Key::R if self.show_qa => match self.review_tab {
                ReviewTab::QaFlags => {
                    qa_changed = self.set_active_qa_status_with_undo(QaStatus::Rejected);
                }
                ReviewTab::AllFeatures => {
                    self.punch_active_feature(FeatureReviewStatus::Rejected);
                }
            },
            egui::Key::Space if self.show_qa => {
                self.step_visible_review(1);
            }
            egui::Key::Backspace if self.show_qa => {
                self.step_visible_review(-1);
            }
            _ => {}
        }
        if qa_changed {
            self.refresh_lines();
            self.focus_active_qa();
        }
    }

    fn open_file_dialog_async(&mut self) {
        if self.pick_file_rx.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.pick_file_rx = Some(rx);
        self.status_msg = "Opening file picker…".into();
        std::thread::spawn(move || {
            let picked = rfd::FileDialog::new()
                .add_filter("Point Cloud (.laz, .las, .ply)", &["laz", "las", "ply", "LAZ", "LAS", "PLY"])
                .pick_file();
            let _ = tx.send(picked);
        });
    }

    fn export_dxf_dialog(&mut self) {
        if self.loading.is_some() {
            self.status_msg = "Wait for point cloud load to finish before exporting".into();
            return;
        }
        if self.export_rx.is_some() {
            self.status_msg = "Wait for current DXF export to finish".into();
            return;
        }
        if self.save_file_rx.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.save_file_rx = Some(rx);
        self.status_msg = "Choose export .dxf destination…".into();
        std::thread::spawn(move || {
            let out_path = rfd::FileDialog::new()
                .set_file_name("pointcloudcraft_export.dxf")
                .add_filter("AutoCAD 3D DXF", &["dxf"])
                .save_file();
            let _ = tx.send(out_path);
        });
    }

    fn build_export_dxf_document(
        cloud: &PointCloud,
        qa: &QaQueue,
        overlay: Option<&DxfDocument>,
        drafted: &[DxfPolyline3d],
        added_pts: &[DxfPoint3d],
        reviews: &BTreeMap<String, FeatureReviewStatus>,
    ) -> Result<DxfDocument, String> {
        let mut doc = DxfDocument::from_cloud_and_qa(cloud, qa)
            .map_err(|e| format!("DXF build failed: {}", e))?;
        if let Some(ov) = overlay {
            for pl in &ov.polylines {
                let id = feature_id_for_polyline(&pl.layer, &pl.vertices);
                if reviews.get(&id).copied() != Some(FeatureReviewStatus::Rejected) {
                    doc.polylines.push(pl.clone());
                }
            }
            for pt in &ov.points {
                let id = feature_id_for_point(&pt.layer, pt.pos);
                if reviews.get(&id).copied() != Some(FeatureReviewStatus::Rejected) {
                    doc.points.push(pt.clone());
                }
            }
        }
        for pl in drafted {
            let id = feature_id_for_polyline(&pl.layer, &pl.vertices);
            if reviews.get(&id).copied() != Some(FeatureReviewStatus::Rejected) {
                doc.polylines.push(pl.clone());
            }
        }
        for pt in added_pts {
            let id = feature_id_for_point(&pt.layer, pt.pos);
            if reviews.get(&id).copied() != Some(FeatureReviewStatus::Rejected) {
                doc.points.push(pt.clone());
            }
        }
        Ok(doc)
    }

    fn start_background_export(&mut self, out_path: PathBuf) {
        let cloud = self.cloud.clone();
        let qa = self.qa_queue.clone();
        let overlay = self.overlay_dxf.clone();
        let drafted = self.drafted_polylines.clone();
        let added_pts = self.added_points.clone();
        let reviews = self.feature_reviews.clone();
        let (tx, rx) = mpsc::channel();
        self.status_msg = format!("Exporting {} on background worker…", out_path.display());
        self.export_rx = Some(rx);

        std::thread::spawn(move || {
            let res = (|| -> Result<String, String> {
                let doc = Self::build_export_dxf_document(
                    &cloud,
                    &qa,
                    overlay.as_ref(),
                    &drafted,
                    &added_pts,
                    &reviews,
                )?;
                doc.write_dxf(&out_path)
                    .map_err(|e| format!("DXF export failed: {}", e))?;
                let receipt_path = out_path.with_extension("receipt.json");
                Receipt::build_and_write(&cloud, &out_path, &qa, &receipt_path).map_err(|e| {
                    format!("Exported DXF, but failed to write receipt.json: {}", e)
                })?;
                Ok(format!(
                    "Exported {} ({} lines, {} points) + {}",
                    out_path.display(),
                    doc.polylines.len(),
                    doc.points.len(),
                    receipt_path
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                ))
            })();
            let _ = tx.send(res);
        });
    }

    fn poll_file_dialogs(&mut self) {
        match self.pick_file_rx.as_ref().map(|rx| rx.try_recv()) {
            Some(Ok(opt_path)) => {
                self.pick_file_rx = None;
                if let Some(path) = opt_path {
                    self.load_cloud_path(path);
                } else {
                    self.status_msg = "Open cancelled".into();
                }
            }
            Some(Err(mpsc::TryRecvError::Disconnected)) => {
                self.pick_file_rx = None;
                self.status_msg = "File picker closed unexpectedly".into();
            }
            _ => {}
        }
        match self.save_file_rx.as_ref().map(|rx| rx.try_recv()) {
            Some(Ok(opt_path)) => {
                self.save_file_rx = None;
                if let Some(path) = opt_path {
                    self.start_background_export(path);
                } else {
                    self.status_msg = "Export cancelled".into();
                }
            }
            Some(Err(mpsc::TryRecvError::Disconnected)) => {
                self.save_file_rx = None;
                self.status_msg = "Save dialog closed unexpectedly".into();
            }
            _ => {}
        }
    }

    fn execute_command(&mut self, cmd: &str) {
        let c = cmd.trim().to_ascii_lowercase();
        if c == "open" {
            self.open_file_dialog_async();
        } else if c == "demo" {
            let demo = PointCloud::demo_corridor();
            self.camera
                .fit_bounds(demo.bounds.min_local, demo.bounds.max_local);
            self.profile_center_x = 0.0;
            self.profile_sync_3d = false;
            self.slice = SliceBox {
                enabled: self.show_slicer,
                min: demo.bounds.min_local,
                max: demo.bounds.max_local,
            };
            self.pending_gpu_upload = Some(Arc::clone(&demo.points));
            self.qa_queue = QaQueue::demo_corridor_flags();
            self.class_mask = u32::MAX;
            self.class_counts = compute_class_counts(&demo.points);
            self.cloud = demo;
            self.refresh_lines();
            self.status_msg = "Loaded built-in demo road corridor".into();
        } else if c == "color:rgb" {
            self.color_mode = ColorMode::Rgb;
        } else if c == "color:intensity" {
            self.color_mode = ColorMode::Intensity;
        } else if c == "color:elevation" {
            self.color_mode = ColorMode::Elevation;
        } else if c == "color:asprs" {
            self.color_mode = ColorMode::AsprsClass;
        } else if c == "measure" {
            self.measure_mode = !self.measure_mode;
            if self.measure_mode {
                self.draft_mode = false;
            }
        } else if c == "draft" {
            self.draft_mode = !self.draft_mode;
            if self.draft_mode {
                self.measure_mode = false;
            }
        } else if c == "undo" {
            self.undo();
        } else if c == "redo" {
            self.redo();
        } else if c == "grid" {
            self.show_grid = !self.show_grid;
            self.refresh_lines();
        } else if c == "slice" {
            self.show_slicer = !self.show_slicer;
            self.slice.enabled = self.show_slicer || self.profile_sync_3d;
            self.refresh_lines();
        } else if c == "profile" {
            self.show_profile = !self.show_profile;
        } else if c == "qa" {
            self.show_qa = !self.show_qa;
        } else if c == "guide" {
            self.show_guide = !self.show_guide;
        } else if c == "view:top" {
            self.camera.set_top_view();
        } else if c == "view:front" {
            self.camera.set_front_view();
        } else if c == "view:iso" {
            self.camera.set_iso_view();
        } else if c == "reset view" || c == "fit" {
            self.camera
                .fit_bounds(self.cloud.bounds.min_local, self.cloud.bounds.max_local);
        } else if c == "export dxf" {
            self.export_dxf_dialog();
        } else if !c.is_empty() {
            self.status_msg = format!("Unknown command: '{}'", c);
        }
    }

    fn draw_workflow_stepper(&mut self, ui: &mut egui::Ui) {
        let (pending, accepted, rejected) = self.qa_queue.counts();
        let qa_done = pending == 0 && (accepted + rejected) > 0;

        let step_pill = |ui: &mut egui::Ui, num: &str, label: &str, active: bool, done: bool| {
            let (bg, fg) = if done {
                (
                    egui::Color32::from_rgb(24, 68, 44),
                    egui::Color32::from_rgb(130, 235, 170),
                )
            } else if active {
                (
                    egui::Color32::from_rgb(33, 86, 168),
                    egui::Color32::from_rgb(235, 245, 255),
                )
            } else {
                (
                    egui::Color32::from_rgb(26, 30, 40),
                    egui::Color32::from_rgb(155, 165, 182),
                )
            };
            let prefix = if done { "[OK]" } else { num };
            let btn = egui::Button::new(
                egui::RichText::new(format!("{} {}", prefix, label))
                    .small()
                    .color(fg),
            )
            .fill(bg)
            .corner_radius(10.0);
            ui.add(btn)
        };

        if step_pill(ui, "1", "Load", false, true)
            .on_hover_text("Open a local .las/.laz file (or drag & drop onto the 3D viewport)")
            .clicked()
        {
            self.execute_command("open");
        }
        ui.label(egui::RichText::new("›").weak());

        if step_pill(
            ui,
            "2",
            "Profile",
            self.show_profile && self.guide_step == GuideStep::Profile,
            self.profile_visited || self.profile_sync_3d,
        )
        .on_hover_text("Toggle the synced 2D cross-section profile pane (Pix4Dsurvey-style)")
        .clicked()
        {
            self.show_profile = !self.show_profile;
            self.profile_visited = true;
            self.guide_step = GuideStep::Profile;
        }
        ui.label(egui::RichText::new("›").weak());

        if step_pill(
            ui,
            "3",
            &format!("QA ({}/{})", accepted + rejected, self.qa_queue.flags.len()),
            self.show_qa && !qa_done,
            qa_done,
        )
        .on_hover_text("Review flagged low-confidence features in 3D (A = Accept, R = Reject, Space = Next)")
        .clicked()
        {
            self.show_qa = true;
            self.guide_step = GuideStep::ReviewQa;
            self.focus_active_qa();
        }
        ui.label(egui::RichText::new("›").weak());

        if step_pill(
            ui,
            "4",
            "Export 3D DXF",
            qa_done && !self.exported_once,
            self.exported_once,
        )
        .on_hover_text(format!(
            "Export layered {} 3D DXF in f64 world coordinates + SHA-256 receipt.json",
            DXF_FORMAT_LABEL
        ))
        .clicked()
        {
            self.guide_step = GuideStep::Export;
            self.export_dxf_dialog();
        }
    }

    fn draw_lens_legend(&self, ctx: &egui::Context, viewport_rect: egui::Rect) {
        let show = matches!(self.color_mode, ColorMode::AsprsClass | ColorMode::Elevation);
        if !show {
            return;
        }
        let pos = egui::pos2(viewport_rect.right() - 16.0, viewport_rect.top() + 14.0);
        egui::Area::new(egui::Id::new("pcc_lens_legend"))
            .pivot(egui::Align2::RIGHT_TOP)
            .fixed_pos(pos)
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                egui::Frame::NONE
                    .fill(egui::Color32::from_rgba_unmultiplied(15, 19, 27, 224))
                    .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(48, 56, 72)))
                    .corner_radius(8.0)
                    .inner_margin(egui::Margin::same(8))
                    .show(ui, |ui| {
                        if self.color_mode == ColorMode::AsprsClass {
                            ui.label(egui::RichText::new("ASPRS LENS").small().strong());
                            let swatches = [
                                ("Ground (2)", egui::Color32::from_rgb(173, 140, 97)),
                                ("High Veg (5)", egui::Color32::from_rgb(36, 122, 56)),
                                ("Building (6)", egui::Color32::from_rgb(224, 87, 71)),
                                ("Road (11)", egui::Color32::from_rgb(92, 102, 122)),
                                ("Pole (15)", egui::Color32::from_rgb(242, 133, 36)),
                            ];
                            for (name, col) in swatches {
                                ui.horizontal(|ui| {
                                    let (r, _) = ui.allocate_exact_size(
                                        egui::vec2(10.0, 10.0),
                                        egui::Sense::hover(),
                                    );
                                    ui.painter().rect_filled(r, 2.0, col);
                                    ui.label(egui::RichText::new(name).small());
                                });
                            }
                        } else {
                            let z0 = self.cloud.origin_world.z + self.cloud.bounds.min_local[2] as f64;
                            let z1 = self.cloud.origin_world.z + self.cloud.bounds.max_local[2] as f64;
                            ui.label(egui::RichText::new("ELEVATION LENS").small().strong());
                            ui.label(
                                egui::RichText::new(format!(
                                    "{:.1} – {:.1} {}",
                                    z0, z1, self.cloud.crs.units
                                ))
                                .small(),
                            );
                        }
                    });
            });
    }

    fn draw_coach_card(&mut self, ctx: &egui::Context, viewport_rect: egui::Rect) {
        if !self.show_guide {
            return;
        }
        let pos = egui::pos2(viewport_rect.left() + 14.0, viewport_rect.top() + 14.0);
        egui::Area::new(egui::Id::new("pcc_guide_card"))
            .fixed_pos(pos)
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                egui::Frame::NONE
                    .fill(egui::Color32::from_rgba_unmultiplied(18, 22, 32, 238))
                    .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(56, 128, 232)))
                    .corner_radius(10.0)
                    .inner_margin(egui::Margin::same(12))
                    .show(ui, |ui| {
                        ui.set_max_width(300.0);
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new("QUICK GUIDE")
                                    .small()
                                    .strong()
                                    .color(egui::Color32::from_rgb(100, 180, 255)),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui
                                        .small_button("x")
                                        .on_hover_text("Hide guide (reopen with ?)")
                                        .clicked()
                                    {
                                        self.show_guide = false;
                                    }
                                },
                            );
                        });
                        ui.add_space(4.0);

                        match self.guide_step {
                            GuideStep::Inspect => {
                                ui.strong("1. Terrain Lenses (Keys 1–4)");
                                ui.label(
                                    egui::RichText::new(
                                        "Press 1–4 for RGB, Intensity, Elevation, or ASPRS. Right-click anywhere in 3D for the cursor Mini-Toolbar.",
                                    )
                                    .small()
                                    .color(egui::Color32::from_rgb(195, 204, 218)),
                                );
                                ui.add_space(6.0);
                                ui.horizontal(|ui| {
                                    if ui.button("Try ASPRS Lens (4)").clicked() {
                                        self.color_mode = ColorMode::AsprsClass;
                                        self.guide_step = GuideStep::Profile;
                                    }
                                    if ui.button("Next >").clicked() {
                                        self.guide_step = GuideStep::Profile;
                                    }
                                });
                            }
                            GuideStep::Profile => {
                                ui.strong("2. Synced 2D Cross-Section");
                                ui.label(
                                    egui::RichText::new(
                                        "Step down the corridor in the bottom Profile pane ([ / ]) to inspect curbs & road crown on a live meter grid.",
                                    )
                                    .small()
                                    .color(egui::Color32::from_rgb(195, 204, 218)),
                                );
                                ui.add_space(6.0);
                                ui.horizontal(|ui| {
                                    if ui.button("Sync 3D Cyan Slice").clicked() {
                                        self.show_profile = true;
                                        self.profile_sync_3d = true;
                                        self.sync_slice_to_profile();
                                        self.guide_step = GuideStep::ReviewQa;
                                    }
                                    if ui.button("Next >").clicked() {
                                        self.guide_step = GuideStep::ReviewQa;
                                    }
                                });
                            }
                            GuideStep::ReviewQa => {
                                ui.strong("3. Click Any 3D QA Pin");
                                ui.label(
                                    egui::RichText::new(
                                        "Amber pins mark low-confidence AI polylines directly on the cloud. Press A to Accept (promotes to solid layer) or R to Reject.",
                                    )
                                    .small()
                                    .color(egui::Color32::from_rgb(195, 204, 218)),
                                );
                                ui.add_space(6.0);
                                ui.horizontal(|ui| {
                                    if ui.button("Fly to QA-001").clicked() {
                                        self.show_qa = true;
                                        self.qa_queue.active_index = 0;
                                        self.focus_active_qa();
                                        self.guide_step = GuideStep::Export;
                                    }
                                    if ui.button("Next >").clicked() {
                                        self.guide_step = GuideStep::Export;
                                    }
                                });
                            }
                            GuideStep::Export => {
                                ui.strong("4. Export Clean 3D DXF + Receipt");
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Export layered {} 3D DXF in full f64 survey coordinates alongside a cryptographic receipt.json for Civil 3D, BricsCAD, or TBC.",
                                        DXF_FORMAT_LABEL
                                    ))
                                    .small()
                                    .color(egui::Color32::from_rgb(195, 204, 218)),
                                );
                                ui.add_space(6.0);
                                ui.horizontal(|ui| {
                                    if ui.button("Export 3D DXF").clicked() {
                                        self.export_dxf_dialog();
                                    }
                                    if ui.button("Got it").clicked() {
                                        self.show_guide = false;
                                    }
                                });
                            }
                        }
                    });
            });
    }

    fn draw_measure_hud(&mut self, ctx: &egui::Context, viewport_rect: egui::Rect) {
        if self.measure_points.is_empty() && !self.measure_mode {
            return;
        }
        let pos = egui::pos2(viewport_rect.left() + 14.0, viewport_rect.bottom() - 56.0);
        let mut clear_clicked = false;
        egui::Area::new(egui::Id::new("pcc_measure_hud"))
            .pivot(egui::Align2::LEFT_BOTTOM)
            .fixed_pos(pos)
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                egui::Frame::NONE
                    .fill(egui::Color32::from_rgba_unmultiplied(15, 20, 30, 236))
                    .stroke(egui::Stroke::new(
                        1.0_f32,
                        egui::Color32::from_rgb(245, 206, 66),
                    ))
                    .corner_radius(8.0)
                    .inner_margin(egui::Margin::same(10))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(format!(
                                    "MEASURE ({} pts)",
                                    self.measure_points.len()
                                ))
                                .small()
                                .strong()
                                .color(egui::Color32::from_rgb(255, 224, 96)),
                            );
                            if !self.measure_points.is_empty() && ui.small_button("Clear").clicked() {
                                clear_clicked = true;
                            }
                        });
                        if let Some(last) = self.measure_points.last() {
                            ui.label(
                                egui::RichText::new(format!(
                                    "E {:.3} · N {:.3} · Z {:.3} {} (Cls {})",
                                    last.world_xyz[0],
                                    last.world_xyz[1],
                                    last.world_xyz[2],
                                    self.cloud.crs.units,
                                    last.classification
                                ))
                                .small()
                                .monospace(),
                            );
                        } else {
                            ui.label(
                                egui::RichText::new("Click any point on the cloud to measure")
                                    .small()
                                    .weak(),
                            );
                        }
                        if self.measure_points.len() >= 2 {
                            let n = self.measure_points.len();
                            let d = measure_distance(
                                self.measure_points[n - 2].world_xyz,
                                self.measure_points[n - 1].world_xyz,
                            );
                            let grade_str = match d.grade_pct {
                                Some(g) => format!("{:+.1}%", g),
                                None => "vert".to_string(),
                            };
                            ui.label(
                                egui::RichText::new(format!(
                                    "3D {:.3} · Horiz {:.3} · dZ {:+.3} {} · Grade {}",
                                    d.slope_dist,
                                    d.horiz_dist,
                                    d.delta_z,
                                    self.cloud.crs.units,
                                    grade_str
                                ))
                                .small()
                                .color(egui::Color32::from_rgb(160, 228, 255)),
                            );
                        }
                        if self.measure_points.len() >= 3 {
                            let wpts: Vec<[f64; 3]> =
                                self.measure_points.iter().map(|m| m.world_xyz).collect();
                            let area = polygon_area_2d(&wpts);
                            ui.label(
                                egui::RichText::new(format!(
                                    "2D Area: {:.2} sq {}",
                                    area, self.cloud.crs.units
                                ))
                                .small()
                                .color(egui::Color32::from_rgb(132, 236, 174)),
                            );
                        }
                    });
            });
        if clear_clicked {
            self.measure_points.clear();
            self.refresh_lines();
        }
    }

    fn draw_viewport_hud_pill(&mut self, ctx: &egui::Context, viewport_rect: egui::Rect) {
        let center_bottom = egui::pos2(viewport_rect.center().x, viewport_rect.bottom() - 26.0);
        egui::Area::new(egui::Id::new("pcc_viewport_pill"))
            .pivot(egui::Align2::CENTER_CENTER)
            .fixed_pos(center_bottom)
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                egui::Frame::NONE
                    .fill(egui::Color32::from_rgba_unmultiplied(16, 20, 28, 224))
                    .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(48, 56, 72)))
                    .corner_radius(16.0)
                    .inner_margin(egui::Margin::symmetric(12, 5))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            if ui.small_button("Top").clicked() {
                                self.camera.set_top_view();
                            }
                            if ui.small_button("Iso").clicked() {
                                self.camera.set_iso_view();
                            }
                            if ui.small_button("Front").clicked() {
                                self.camera.set_front_view();
                            }
                            if ui.small_button("Fit (F)").clicked() {
                                self.camera.fit_bounds(
                                    self.cloud.bounds.min_local,
                                    self.cloud.bounds.max_local,
                                );
                            }
                            ui.separator();
                            ui.label(
                                egui::RichText::new(
                                    "L-Drag Orbit · R-Drag Strafe · R-Click Menu · Scroll Zoom · 1–4 Lenses",
                                )
                                .small()
                                .color(egui::Color32::from_rgb(148, 160, 178)),
                            );
                        });
                    });
            });
    }

    fn draw_3d_qa_pins(&mut self, ui: &mut egui::Ui, rect: egui::Rect) {
        if !self.show_qa {
            return;
        }
        let painter = ui.painter_at(rect);
        let mut clicked_idx: Option<usize> = None;

        for (idx, flag) in self.qa_queue.flags.iter().enumerate() {
            if !qa_flag_is_visible(flag, &self.overlay_hidden_layers, self.qa_status_filter) {
                continue;
            }
            let Some([sx, sy]) =
                self.camera
                    .project_to_viewport(flag.pos_local, rect.width(), rect.height())
            else {
                continue;
            };
            let screen_pos = egui::pos2(rect.left() + sx, rect.top() + sy);
            if !rect.contains(screen_pos) {
                continue;
            }

            let is_active = idx == self.qa_queue.active_index;
            let color = match flag.status {
                QaStatus::Pending => egui::Color32::from_rgb(245, 175, 42),
                QaStatus::Accepted => egui::Color32::from_rgb(66, 210, 125),
                QaStatus::Rejected => egui::Color32::from_rgb(235, 86, 86),
            };

            if is_active {
                painter.circle_stroke(
                    screen_pos,
                    12.0,
                    egui::Stroke::new(
                        2.0_f32,
                        egui::Color32::from_rgba_unmultiplied(255, 255, 255, 210),
                    ),
                );
            }
            painter.circle_filled(screen_pos, if is_active { 6.5 } else { 5.0 }, color);
            painter.circle_stroke(
                screen_pos,
                if is_active { 6.5 } else { 5.0 },
                egui::Stroke::new(1.5_f32, egui::Color32::from_rgb(12, 15, 20)),
            );

            let hit_rect = if is_active || self.qa_queue.flags.len() <= 12 {
                let label = format!("{} · {}", flag.id, flag.layer);
                let galley = painter.layout_no_wrap(
                    label,
                    egui::FontId::proportional(11.5),
                    egui::Color32::from_rgb(240, 245, 252),
                );
                let tag_pos = egui::pos2(screen_pos.x + 11.0, screen_pos.y - galley.size().y * 0.5);
                let tag_rect = egui::Rect::from_min_size(
                    tag_pos - egui::vec2(5.0, 2.0),
                    galley.size() + egui::vec2(10.0, 4.0),
                );
                painter.rect_filled(
                    tag_rect,
                    5.0,
                    egui::Color32::from_rgba_unmultiplied(
                        14,
                        18,
                        26,
                        if is_active { 235 } else { 190 },
                    ),
                );
                painter.rect_stroke(
                    tag_rect,
                    5.0,
                    egui::Stroke::new(1.0_f32, color),
                    egui::StrokeKind::Inside,
                );
                painter.galley(tag_pos, galley, egui::Color32::WHITE);
                tag_rect.union(egui::Rect::from_center_size(
                    screen_pos,
                    egui::vec2(24.0, 24.0),
                ))
            } else {
                egui::Rect::from_center_size(screen_pos, egui::vec2(16.0, 16.0))
            };
            let resp = ui.interact(
                hit_rect,
                egui::Id::new(("qa_pin", idx)),
                egui::Sense::click(),
            );
            if resp.clicked() {
                clicked_idx = Some(idx);
            }
        }

        if let Some(idx) = clicked_idx {
            self.qa_queue.active_index = idx;
            self.focus_active_qa();
        }

        // Draw a glowing white 3D halo around the active feature in `All Features` punchcard mode.
        if self.review_tab == ReviewTab::AllFeatures {
            if let Some(active_id) = &self.active_feature_id {
                if let Some(item) = self
                    .all_review_features()
                    .into_iter()
                    .find(|it| &it.id == active_id)
                {
                    if let Some([sx, sy]) = self.camera.project_to_viewport(
                        item.center_local,
                        rect.width(),
                        rect.height(),
                    ) {
                        let sp = egui::pos2(rect.left() + sx, rect.top() + sy);
                        if rect.contains(sp) {
                            painter.circle_stroke(
                                sp,
                                15.0,
                                egui::Stroke::new(2.5_f32, egui::Color32::WHITE),
                            );
                            painter.circle_stroke(
                                sp,
                                19.0,
                                egui::Stroke::new(
                                    1.2_f32,
                                    egui::Color32::from_rgba_unmultiplied(100, 210, 255, 220),
                                ),
                            );
                        }
                    }
                }
            }
        }
    }

    fn draw_profile_panel(&mut self, ctx: &egui::Context) {
        if !self.show_profile {
            return;
        }
        egui::TopBottomPanel::bottom("pcc_profile_panel")
            .resizable(true)
            .default_height(215.0)
            .min_height(140.0)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.strong("2D Cross-Section Profile");
                    ui.label(
                        egui::RichText::new(format!(
                            "Station X = {:.1} {} · Depth {:.1} {}",
                            self.profile_center_x,
                            self.cloud.crs.units,
                            self.profile_depth,
                            self.cloud.crs.units
                        ))
                        .small()
                        .color(egui::Color32::from_rgb(100, 200, 245)),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(format!(
                                "Major grid: 10 {} · Minor grid: 1 {}",
                                self.cloud.crs.units, self.cloud.crs.units
                            ))
                            .small()
                            .weak(),
                        );
                    });
                });
                ui.separator();

                ui.columns(4, |cols| {
                    // Left 3 columns (75%): crisp 2D profile canvas with Major/Minor grid
                    let canvas_rect = egui::Rect::from_min_max(
                        cols[0].min_rect().min,
                        egui::pos2(
                            cols[2].max_rect().right(),
                            cols[0].available_rect_before_wrap().bottom(),
                        ),
                    );
                    let painter = cols[0].painter_at(canvas_rect);
                    painter.rect_filled(canvas_rect, 4.0, egui::Color32::from_rgb(11, 14, 20));

                    let sample = self.get_or_update_profile(4_500);
                    let c_min = sample.cross_min - 1.0;
                    let c_max = (sample.cross_max + 1.0).max(c_min + 2.0);
                    let z_min = if self.slice.enabled {
                        self.slice.min[2] - 0.5
                    } else {
                        self.cloud.bounds.min_local[2] - 0.5
                    };
                    let z_max = if self.slice.enabled {
                        (self.slice.max[2] + 0.5).max(z_min + 2.0)
                    } else {
                        (self.cloud.bounds.max_local[2] + 0.5).max(z_min + 2.0)
                    };

                    let to_screen = |c: f32, z: f32| -> egui::Pos2 {
                        let tx = (c - c_min) / (c_max - c_min).max(0.1);
                        let ty = 1.0 - (z - z_min) / (z_max - z_min).max(0.1);
                        egui::pos2(
                            canvas_rect.left() + tx * canvas_rect.width(),
                            canvas_rect.top() + ty * canvas_rect.height(),
                        )
                    };

                    // Draw Major (every 5th step, or 10 units at step=1) and Minor grid lines,
                    // clamped to <= 200 lines per axis so huge bounds can never hang the UI.
                    let c_span = (c_max - c_min).max(1.0);
                    let c_step = (c_span / 150.0).ceil().max(1.0) as i32;
                    let c_major = if c_step == 1 { 10 } else { c_step * 5 };
                    let c_start = grid_start_aligned(c_min, c_step);
                    let c_end = c_max.ceil() as i32;
                    let mut ci = c_start;
                    let mut drawn = 0;
                    while ci <= c_end && drawn < 200 {
                        let p0 = to_screen(ci as f32, z_min);
                        let p1 = to_screen(ci as f32, z_max);
                        let col = if ci.rem_euclid(c_major) == 0 {
                            egui::Color32::from_rgb(42, 54, 72)
                        } else {
                            egui::Color32::from_rgb(20, 25, 34)
                        };
                        painter.line_segment([p0, p1], egui::Stroke::new(1.0_f32, col));
                        if ci.rem_euclid(c_major) == 0
                            && p0.x > canvas_rect.left() + 42.0
                            && p0.x < canvas_rect.right() - 18.0
                        {
                            painter.text(
                                egui::pos2(p0.x + 2.0, canvas_rect.bottom() - 12.0),
                                egui::Align2::LEFT_TOP,
                                format!("{}", ci),
                                egui::FontId::proportional(10.0),
                                egui::Color32::from_rgb(120, 134, 155),
                            );
                        }
                        ci = ci.saturating_add(c_step);
                        drawn += 1;
                    }
                    let z_span = (z_max - z_min).max(1.0);
                    let z_step = (z_span / 150.0).ceil().max(1.0) as i32;
                    let z_major = if z_step == 1 { 5 } else { z_step * 5 };
                    let z_start = grid_start_aligned(z_min, z_step);
                    let z_end = z_max.ceil() as i32;
                    let mut zi = z_start;
                    drawn = 0;
                    while zi <= z_end && drawn < 200 {
                        let p0 = to_screen(c_min, zi as f32);
                        let p1 = to_screen(c_max, zi as f32);
                        let col = if zi.rem_euclid(z_major) == 0 {
                            egui::Color32::from_rgb(42, 54, 72)
                        } else {
                            egui::Color32::from_rgb(20, 25, 34)
                        };
                        painter.line_segment([p0, p1], egui::Stroke::new(1.0_f32, col));
                        if zi.rem_euclid(z_major) == 0
                            && p0.y > canvas_rect.top() + 8.0
                            && p0.y < canvas_rect.bottom() - 14.0
                        {
                            painter.text(
                                egui::pos2(canvas_rect.left() + 4.0, p0.y - 6.0),
                                egui::Align2::LEFT_TOP,
                                format_world_z_label(
                                    self.cloud.origin_world.z,
                                    zi,
                                    &self.cloud.crs.units,
                                ),
                                egui::FontId::proportional(10.0),
                                egui::Color32::from_rgb(120, 134, 155),
                            );
                        }
                        zi = zi.saturating_add(z_step);
                        drawn += 1;
                    }

                    // Plot sampled cross-section points
                    for pt in sample.points {
                        let sp = to_screen(pt.cross, pt.z);
                        if canvas_rect.contains(sp) {
                            painter.circle_filled(
                                sp,
                                1.6,
                                egui::Color32::from_rgb(pt.rgba[0], pt.rgba[1], pt.rgba[2]),
                            );
                        }
                    }

                    // Border frame
                    painter.rect_stroke(
                        canvas_rect,
                        4.0,
                        egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(42, 54, 72)),
                        egui::StrokeKind::Inside,
                    );

                    // Right column (25%): Pix4Dsurvey-style Profile Controls
                    let ctrl = &mut cols[3];
                    let min_x = self.cloud.bounds.min_local[0];
                    let max_x = self.cloud.bounds.max_local[0];
                    if ctrl
                        .add(
                            egui::Slider::new(&mut self.profile_center_x, min_x..=max_x)
                                .text("Station X"),
                        )
                        .changed()
                    {
                        self.sync_slice_to_profile();
                    }
                    if ctrl
                        .add(
                            egui::Slider::new(
                                &mut self.profile_depth,
                                PROFILE_DEPTH_MIN..=PROFILE_DEPTH_MAX,
                            )
                            .text("Depth"),
                        )
                        .changed()
                    {
                        self.sync_slice_to_profile();
                    }
                    ctrl.add(
                        egui::Slider::new(&mut self.profile_step, 0.5..=25.0).text("Step"),
                    );
                    if ctrl
                        .checkbox(&mut self.profile_sync_3d, "Sync 3D Cyan Slice")
                        .changed()
                    {
                        if self.profile_sync_3d {
                            self.sync_slice_to_profile();
                        } else {
                            self.slice.enabled = self.show_slicer;
                            self.refresh_lines();
                        }
                    }
                    ctrl.add_space(4.0);
                    ctrl.horizontal(|ui| {
                        if ui.button("< Previous ([)").clicked() {
                            self.step_profile(-self.profile_step);
                        }
                        if ui.button("Next (]) >").clicked() {
                            self.step_profile(self.profile_step);
                        }
                    });
                });
            });
    }
}

impl eframe::App for PccApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let dt = self.last_frame.elapsed().as_secs_f32().max(1e-4);
        self.last_frame = Instant::now();
        self.fps_ema = self.fps_ema * 0.9 + (1.0 / dt) * 0.1;

        self.poll_file_dialogs();
        self.poll_background_load();
        self.poll_background_export();
        self.poll_background_profile();
        self.poll_background_copilot();
        self.poll_background_narrow_ai();
        self.poll_control_requests(ctx);

        // Drag-and-drop .las/.laz directly onto the window
        let (dropped, hovering_files) =
            ctx.input(|i| (i.raw.dropped_files.clone(), !i.raw.hovered_files.is_empty()));
        if let Some(file) = dropped.first() {
            if let Some(path) = &file.path {
                self.load_cloud_path(path.clone());
            }
        }

        // Handle live RPC screenshot capture (`pcc.screenshot`) without closing the window.
        if self.rpc_screenshot_reply.is_some() {
            let captured = ctx.input(|i| {
                i.events.iter().find_map(|ev| match ev {
                    egui::Event::Screenshot { image, .. } => Some(Arc::clone(image)),
                    _ => None,
                })
            });
            if let Some(img) = captured {
                if let Some((id, out_path, _, reply_tx)) = self.rpc_screenshot_reply.take() {
                    let w = img.size[0] as u32;
                    let h = img.size[1] as u32;
                    let raw: Vec<u8> = img.pixels.iter().flat_map(|c| c.to_array()).collect();
                    let resp = match image::RgbaImage::from_raw(w, h, raw)
                        .ok_or_else(|| "Failed to construct RGBA buffer".to_string())
                        .and_then(|buf| {
                            // Open with create_new(true) to eliminate TOCTOU overwrite races.
                            let file = std::fs::OpenOptions::new()
                                .write(true)
                                .create_new(true)
                                .open(&out_path)
                                .map_err(|e| format!("Failed to create PNG: {}", e))?;
                            let mut writer = std::io::BufWriter::new(file);
                            image::DynamicImage::ImageRgba8(buf)
                                .write_to(&mut writer, image::ImageFormat::Png)
                                .map_err(|e| e.to_string())
                        }) {
                        Ok(()) => json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "path": out_path.display().to_string(), "width": w, "height": h }
                        }),
                        Err(e) => json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "error": { "code": -32000, "message": e }
                        }),
                    };
                    let _ = reply_tx.send(resp);
                }
            }
        }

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
            if !self.screenshot_requested && self.screenshot_frames >= 6 && self.profile_cache.is_some()
            {
                self.screenshot_requested = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::default()));
            }
        }

        // Global shortcuts — strictly guarded on `!ctx.wants_keyboard_input()` AND
        // `modifiers.is_none()` so typing or Cmd/Ctrl+A/R can NEVER silently record QA decisions.
        let wants_kb = ctx.wants_keyboard_input();
        let (toggle_palette, toggle_copilot, do_undo, do_redo, pressed_keys, modifiers) = ctx.input(|i| {
            let toggle = i.modifiers.command && i.key_pressed(egui::Key::K);
            let copilot = i.modifiers.command && i.key_pressed(egui::Key::I);
            let undo = i.modifiers.command && !i.modifiers.shift && i.key_pressed(egui::Key::Z);
            let redo = (i.modifiers.command && i.modifiers.shift && i.key_pressed(egui::Key::Z))
                || (i.modifiers.command && i.key_pressed(egui::Key::Y));
            let keys: Vec<egui::Key> = [
                egui::Key::Num1,
                egui::Key::Num2,
                egui::Key::Num3,
                egui::Key::Num4,
                egui::Key::OpenBracket,
                egui::Key::CloseBracket,
                egui::Key::F,
                egui::Key::M,
                egui::Key::D,
                egui::Key::P,
                egui::Key::Enter,
                egui::Key::Escape,
                egui::Key::Q,
                egui::Key::A,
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
        if !self.show_palette && !wants_kb {
            if do_undo {
                self.undo();
            } else if do_redo {
                self.redo();
            }
            for k in pressed_keys {
                self.handle_unmodified_key(k, modifiers);
            }
        }

        // Modern Top HUD Bar: Brand + Workflow Stepper + Rerun-style Panel Toggles
        egui::TopBottomPanel::top("pcc_top_bar").show(ctx, |ui| {
            ui.add_space(3.0);
            ui.horizontal(|ui| {
                ui.strong("PointCloudCraft");
                ui.separator();
                self.draw_workflow_stepper(ui);

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .button("Cmd+K")
                        .on_hover_text("Command Palette (Cmd/Ctrl+K)")
                        .clicked()
                    {
                        self.show_palette = !self.show_palette;
                    }
                    if ui
                        .toggle_value(&mut self.show_narrow_ai, "Run AI")
                        .on_hover_text("Run Roadway Extraction AI or Canopy & Tree AI on the loaded cloud")
                        .changed()
                        && self.show_narrow_ai
                    {
                        self.refresh_narrow_ai_health();
                    }
                    ui.toggle_value(&mut self.show_copilot, "AI Copilot")
                        .on_hover_text("Toggle local-first Foundation LLM Copilot (Cmd/Ctrl+I)");
                    ui.toggle_value(&mut self.show_guide, "?")
                        .on_hover_text("Toggle Quick Guide");
                    ui.toggle_value(&mut self.show_qa, "Right")
                        .on_hover_text("Toggle QA Review Panel (Q)");
                    ui.toggle_value(&mut self.show_profile, "Bottom")
                        .on_hover_text("Toggle 2D Cross-Section Profile Pane");
                    if ui
                        .toggle_value(&mut self.show_slicer, "Left")
                        .on_hover_text("Toggle 3D Clip-Box Slicer Panel")
                        .changed()
                    {
                        self.slice.enabled = self.show_slicer || self.profile_sync_3d;
                        self.refresh_lines();
                    }
                    ui.separator();
                    ui.label(
                        egui::RichText::new(format!(
                            "{} · {}",
                            self.cloud.crs.label, self.cloud.crs.units
                        ))
                        .small()
                        .color(egui::Color32::from_rgb(130, 200, 255)),
                    )
                    .on_hover_text("Detected CRS & Linear Units (f64 world space)");
                });
            });
            ui.add_space(3.0);
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Lens:").small().weak());
                ui.selectable_value(&mut self.color_mode, ColorMode::Rgb, "1 RGB");
                ui.selectable_value(&mut self.color_mode, ColorMode::Intensity, "2 Intensity");
                ui.selectable_value(&mut self.color_mode, ColorMode::Elevation, "3 Elevation");
                ui.selectable_value(&mut self.color_mode, ColorMode::AsprsClass, "4 ASPRS");

                ui.separator();
                ui.add(egui::Slider::new(&mut self.point_size, 1.0..=8.0).text("Point px"));
                ui.checkbox(&mut self.auto_point_size, "Auto")
                    .on_hover_text("Automatically scale point size with camera zoom distance");
                ui.checkbox(&mut self.edl_enabled, "EDL")
                    .on_hover_text("Eye-Dome Lighting: real-time depth contrast shading");
                ui.menu_button("Engine", |ui| {
                    ui.checkbox(&mut self.compute_raster, "Compute Rasterizer")
                        .on_hover_text("Pure-WGSL compute-shader software rasterizer (atomicMin + screen-space gather)");
                    ui.checkbox(&mut self.fast_orbit_lod, "Fast Orbit LOD (16M)")
                        .on_hover_text("Use 16M-pt decimated preview while dragging huge (>16M pt) clouds");
                    if ui
                        .checkbox(&mut self.show_grid, "Ground Grid")
                        .on_hover_text("Show or hide the 3D ground reference grid")
                        .changed()
                    {
                        self.refresh_lines();
                    }
                });
                let hidden_populated = self
                    .class_counts
                    .iter()
                    .enumerate()
                    .filter(|(c, &n)| n > 0 && (self.class_mask & (1u32 << (*c as u32))) == 0)
                    .count();
                let unclassified_only = cloud_is_unclassified_only(&self.class_counts);
                let classes_label = if hidden_populated > 0 {
                    format!("Classes ({} hidden)", hidden_populated)
                } else if unclassified_only {
                    "Classes (Unclassified)".to_string()
                } else {
                    "Classes".to_string()
                };
                ui.menu_button(classes_label, |ui| {
                    if unclassified_only {
                        let total: usize = self.class_counts.iter().sum();
                        ui.label(
                            egui::RichText::new(format!(
                                "All {} pts in this scan are Unclassified (no ground/tree/building labels yet).",
                                format_compact_count(total)
                            ))
                            .small()
                            .color(egui::Color32::from_rgb(245, 206, 110)),
                        );
                        if ui
                            .button("Classify with Narrow AI…")
                            .on_hover_text("Open Roadway Extraction AI / Canopy & Tree AI")
                            .clicked()
                        {
                            self.show_narrow_ai = true;
                            self.refresh_narrow_ai_health();
                            ui.close_menu();
                        }
                        ui.separator();
                    }
                    ui.horizontal(|ui| {
                        if ui.small_button("Show All").clicked() {
                            self.class_mask = u32::MAX;
                        }
                        if self.class_counts[2] > 0 && ui.small_button("Ground Only").clicked() {
                            self.class_mask = 1u32 << 2;
                        }
                    });
                    ui.separator();
                    let mut any_shown = false;
                    for (code, &count) in self.class_counts.iter().enumerate() {
                        if count == 0 {
                            continue;
                        }
                        any_shown = true;
                        let bit = 1u32 << (code as u32);
                        let mut vis = (self.class_mask & bit) != 0;
                        let label = format!(
                            "{} ({}) · {}",
                            asprs_class_name(code as u8),
                            code,
                            format_compact_count(count)
                        );
                        if ui.checkbox(&mut vis, label).changed() {
                            if vis {
                                self.class_mask |= bit;
                            } else {
                                self.class_mask &= !bit;
                            }
                        }
                    }
                    if !any_shown {
                        ui.label(egui::RichText::new("Loading points…").small().weak());
                    }
                });
                ui.separator();
                if ui
                    .toggle_value(&mut self.measure_mode, "Measure (M)")
                    .on_hover_text("Click 3D cloud points to measure exact f64 E/N/Z, distance, grade%, and area")
                    .changed()
                    && self.measure_mode
                {
                    self.draft_mode = false;
                    self.drop_point_mode = false;
                }
                if ui
                    .toggle_value(&mut self.draft_mode, "Draft (D)")
                    .on_hover_text("Click 3D cloud points to snap manual 3D polylines into the DXF export")
                    .changed()
                    && self.draft_mode
                {
                    self.measure_mode = false;
                    self.drop_point_mode = false;
                }
                if self.draft_mode {
                    egui::ComboBox::from_id_salt("pcc_draft_layer_combo")
                        .selected_text(&self.draft_layer)
                        .width(120.0)
                        .show_ui(ui, |ui| {
                            for &layer in DRAFT_LAYERS {
                                ui.selectable_value(&mut self.draft_layer, layer.to_string(), layer);
                            }
                        });
                    if ui
                        .add_enabled(self.draft_active.len() >= 2, egui::Button::new("Finish"))
                        .on_hover_text("Finish current polyline (Enter)")
                        .clicked()
                    {
                        self.finish_active_draft();
                    }
                }
                if ui
                    .toggle_value(&mut self.drop_point_mode, "+ Point (P)")
                    .on_hover_text("Click 3D cloud to drop a human-verified POLE / SIGN point into the DXF")
                    .changed()
                    && self.drop_point_mode
                {
                    self.measure_mode = false;
                    self.draft_mode = false;
                }
                if self.drop_point_mode {
                    egui::ComboBox::from_id_salt("pcc_drop_point_layer_combo")
                        .selected_text(&self.drop_point_layer)
                        .width(80.0)
                        .show_ui(ui, |ui| {
                            for &layer in DROP_POINT_LAYERS {
                                ui.selectable_value(
                                    &mut self.drop_point_layer,
                                    layer.to_string(),
                                    layer,
                                );
                            }
                        });
                }
                if ui
                    .add_enabled(!self.undo_stack.is_empty(), egui::Button::new("Undo"))
                    .on_hover_text("Undo last draft or QA decision (Cmd/Ctrl+Z)")
                    .clicked()
                {
                    self.undo();
                }
                if let Some(cls) = self.highlight_class {
                    ui.separator();
                    let cls_name = match cls {
                        2 => "Ground",
                        3 => "Low Veg",
                        4 => "Med Veg",
                        5 => "Veg",
                        6 => "Building",
                        9 => "Water",
                        11 => "Road",
                        14 => "Wire",
                        15 => "Pole",
                        _ => "Class",
                    };
                    if ui
                        .add(
                            egui::Button::new(
                                egui::RichText::new(format!("Spotlight: {} ({}) [x]", cls_name, cls))
                                    .small()
                                    .strong()
                                    .color(egui::Color32::from_rgb(255, 200, 120)),
                            )
                            .fill(egui::Color32::from_rgb(72, 42, 16)),
                        )
                        .on_hover_text("Click to clear ASPRS class spotlight")
                        .clicked()
                    {
                        self.highlight_class = None;
                    }
                }
            });
            if self.show_copilot {
                ui.add_space(3.0);
                ui.horizontal(|ui| {
                    let mode_badge = self.copilot_config.badge_label();
                    ui.label(
                        egui::RichText::new(mode_badge)
                            .small()
                            .strong()
                            .color(egui::Color32::from_rgb(110, 220, 165)),
                    );
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut self.copilot_prompt)
                            .desired_width(420.0)
                            .hint_text("Ask Copilot: \"show ASPRS and fly to QA-002\", \"top view\", \"what CRS is this?\""),
                    );
                    let run_clicked = ui
                        .add_enabled(self.copilot_rx.is_none(), egui::Button::new("Run"))
                        .clicked();
                    if (resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                        || run_clicked
                    {
                        self.submit_copilot_prompt();
                    }
                    if !self.copilot_reply.is_empty() {
                        ui.separator();
                        ui.label(
                            egui::RichText::new(&self.copilot_reply)
                                .small()
                                .color(egui::Color32::from_rgb(200, 214, 232)),
                        );
                    }
                    if !self.pending_copilot_qa.is_empty() {
                        let summary = if self.pending_copilot_qa.len() == 1 {
                            let (id, st) = &self.pending_copilot_qa[0];
                            let verb = if *st == QaStatus::Accepted { "Accept" } else { "Reject" };
                            format!("Confirm {} {}", verb, id)
                        } else {
                            format!("Confirm {} QA Decisions", self.pending_copilot_qa.len())
                        };
                        if ui
                            .add(
                                egui::Button::new(summary)
                                    .fill(egui::Color32::from_rgb(38, 108, 66)),
                            )
                            .clicked()
                        {
                            self.push_undo_snapshot();
                            let staged = std::mem::take(&mut self.pending_copilot_qa);
                            let mut applied = 0usize;
                            for (flag_id, status) in staged {
                                if let Some(idx) = self
                                    .qa_queue
                                    .flags
                                    .iter()
                                    .position(|f| f.id.eq_ignore_ascii_case(&flag_id))
                                {
                                    self.qa_queue.active_index = idx;
                                    self.qa_queue.set_active_status(status);
                                    applied += 1;
                                }
                            }
                            self.refresh_lines();
                            self.focus_active_qa();
                            self.status_msg = format!("Confirmed {} QA decision(s)", applied);
                        }
                        if ui.button("Cancel").clicked() {
                            self.pending_copilot_qa.clear();
                        }
                    }
                });
            }
            ui.add_space(2.0);
        });

        // Bottom Status Bar
        egui::TopBottomPanel::bottom("pcc_status_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(&self.status_msg).small());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(egui::RichText::new(format!("{:.0} FPS", self.fps_ema)).small());
                    ui.separator();
                    ui.label(
                        egui::RichText::new(format!("{} pts", self.cloud.points.len())).small(),
                    );
                    ui.separator();
                    ui.label(
                        egui::RichText::new(format!(
                            "f64 Origin: ({:.1}, {:.1}, {:.1})",
                            self.cloud.origin_world.x,
                            self.cloud.origin_world.y,
                            self.cloud.origin_world.z
                        ))
                        .small()
                        .weak(),
                    );
                });
            });
        });

        // Pix4Dsurvey-style Bottom Synced 2D Cross-Section Profile Pane
        self.draw_profile_panel(ctx);

        // Live GPU Cross-Section Slicer Panel
        if self.show_slicer {
            egui::SidePanel::left("pcc_slicer")
                .default_width(245.0)
                .show(ctx, |ui| {
                    ui.heading("3D Clip-Box Slicer");
                    let mut changed = false;
                    changed |= ui.checkbox(&mut self.slice.enabled, "Enable Clip Box").changed();
                    let min_b = self.cloud.bounds.min_local;
                    let max_b = self.cloud.bounds.max_local;
                    changed |= ui
                        .add(egui::Slider::new(&mut self.slice.min[0], min_b[0]..=max_b[0]).text("X min"))
                        .changed();
                    changed |= ui
                        .add(egui::Slider::new(&mut self.slice.max[0], min_b[0]..=max_b[0]).text("X max"))
                        .changed();
                    changed |= ui
                        .add(egui::Slider::new(&mut self.slice.min[1], min_b[1]..=max_b[1]).text("Y min"))
                        .changed();
                    changed |= ui
                        .add(egui::Slider::new(&mut self.slice.max[1], min_b[1]..=max_b[1]).text("Y max"))
                        .changed();
                    changed |= ui
                        .add(egui::Slider::new(&mut self.slice.min[2], min_b[2]..=max_b[2]).text("Z min"))
                        .changed();
                    changed |= ui
                        .add(egui::Slider::new(&mut self.slice.max[2], min_b[2]..=max_b[2]).text("Z max"))
                        .changed();
                    if ui.button("Reset Bounds").clicked() {
                        self.slice.min = min_b;
                        self.slice.max = max_b;
                        changed = true;
                    }
                    if changed {
                        self.refresh_lines();
                    }
                });
        }

        // Interactive Glass-Box QA Review Queue
        if self.show_qa {
            egui::SidePanel::right("pcc_qa_panel")
                .default_width(285.0)
                .show(ctx, |ui| {
                    let (pending, accepted, rejected) = self.qa_queue.counts();
                    let total = self.qa_queue.flags.len().max(1);
                    let progress = (accepted + rejected) as f32 / total as f32;

                    ui.horizontal(|ui| {
                        ui.heading("Punchcard Review");
                    });
                    let all_feat_count = self.all_review_features().len();
                    ui.horizontal(|ui| {
                        ui.selectable_value(
                            &mut self.review_tab,
                            ReviewTab::QaFlags,
                            format!("QA Flags ({})", self.qa_queue.flags.len()),
                        );
                        ui.selectable_value(
                            &mut self.review_tab,
                            ReviewTab::AllFeatures,
                            format!("All Features ({})", all_feat_count),
                        );
                    });
                    // Build unified layer counts from CAD overlay (polylines + points) + added + QA flags so
                    // layer checkboxes filter 3D lines, 3D pole/sign beacons, AND QA pins/cards together.
                    let mut layer_counts: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new();
                    if let Some(ov) = &self.overlay_dxf {
                        for pl in &ov.polylines {
                            layer_counts.entry(pl.layer.clone()).or_default().0 += 1;
                        }
                        for pt in &ov.points {
                            layer_counts.entry(pt.layer.clone()).or_default().1 += 1;
                        }
                    }
                    for pt in &self.added_points {
                        layer_counts.entry(pt.layer.clone()).or_default().1 += 1;
                    }
                    for pl in &self.drafted_polylines {
                        layer_counts.entry(pl.layer.clone()).or_default().0 += 1;
                    }
                    for f in &self.qa_queue.flags {
                        layer_counts.entry(f.layer.clone()).or_default().2 += 1;
                    }
                    if !layer_counts.is_empty() {
                        let total_pl: usize = layer_counts.values().map(|(p, _, _)| *p).sum();
                        let total_pts: usize = layer_counts.values().map(|(_, pt, _)| *pt).sum();
                        let mut clear_dxf = false;
                        let mut clear_qa = false;
                        let mut layers_changed = false;
                        egui::CollapsingHeader::new(format!(
                            "CAD & QA Layer Filters ({} layers · {} lines · {} pts)",
                            layer_counts.len(),
                            total_pl,
                            total_pts
                        ))
                        .default_open(true)
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                if ui.small_button("All").clicked() {
                                    self.overlay_hidden_layers.clear();
                                    layers_changed = true;
                                }
                                if ui.small_button("None").clicked() {
                                    self.overlay_hidden_layers =
                                        layer_counts.keys().cloned().collect();
                                    layers_changed = true;
                                }
                                if self.overlay_dxf.is_some()
                                    && ui.small_button("Clear DXF").clicked()
                                {
                                    clear_dxf = true;
                                }
                                if !self.qa_queue.flags.is_empty()
                                    && ui.small_button("Clear QA").clicked()
                                {
                                    clear_qa = true;
                                }
                            });
                            for (layer, (pl_cnt, pt_cnt, qa_cnt)) in &layer_counts {
                                let mut visible = !self.overlay_hidden_layers.contains(layer);
                                let mut parts = Vec::new();
                                if *pl_cnt > 0 {
                                    parts.push(format!("{} lines", pl_cnt));
                                }
                                if *pt_cnt > 0 {
                                    parts.push(format!("{} pts", pt_cnt));
                                }
                                if *qa_cnt > 0 {
                                    parts.push(format!("{} QA", qa_cnt));
                                }
                                let label = format!("{} ({})", layer, parts.join(" · "));
                                if ui.checkbox(&mut visible, label).changed() {
                                    if visible {
                                        self.overlay_hidden_layers.remove(layer);
                                    } else {
                                        self.overlay_hidden_layers.insert(layer.clone());
                                    }
                                    layers_changed = true;
                                }
                            }
                        });
                        if clear_dxf {
                            self.overlay_dxf = None;
                            self.overlay_hidden_layers.clear();
                            self.status_msg = "Cleared CAD DXF overlay".into();
                            self.refresh_lines();
                        }
                        if clear_qa {
                            self.qa_queue = QaQueue::default();
                            self.undo_stack.clear();
                            self.redo_stack.clear();
                            self.status_msg = "Cleared Glass-Box QA queue".into();
                            self.refresh_lines();
                        }
                        if !clear_dxf && !clear_qa && layers_changed {
                            self.refresh_lines();
                        }
                        ui.separator();
                    }
                    let mut filter_changed = false;
                    ui.horizontal(|ui| {
                        filter_changed |= ui
                            .selectable_value(&mut self.qa_status_filter, QaStatusFilter::All, "All")
                            .changed();
                        filter_changed |= ui
                            .selectable_value(
                                &mut self.qa_status_filter,
                                QaStatusFilter::Pending,
                                "Unrev",
                            )
                            .changed();
                        filter_changed |= ui
                            .selectable_value(
                                &mut self.qa_status_filter,
                                QaStatusFilter::Accepted,
                                "Ok",
                            )
                            .changed();
                        filter_changed |= ui
                            .selectable_value(
                                &mut self.qa_status_filter,
                                QaStatusFilter::Rejected,
                                "Rej",
                            )
                            .changed();
                    });
                    if filter_changed {
                        self.refresh_lines();
                    }

                    if self.review_tab == ReviewTab::QaFlags {
                    ui.add(egui::ProgressBar::new(progress).text(format!(
                        "{}/{} QA reviewed · {} pending",
                        accepted + rejected,
                        self.qa_queue.flags.len(),
                        pending
                    )));
                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new("[A] Accept · [R] Reject · [Space] Next · [Bksp] Prev · [P] +Point")
                            .small()
                            .weak(),
                    );
                    ui.separator();

                    let mut clicked_idx = None;
                    let scroll_h = (ui.available_height() - 48.0).max(160.0);
                    let want_scroll = std::mem::take(&mut self.scroll_to_active_review);
                    egui::ScrollArea::vertical()
                        .id_salt("pcc_qa_scroll")
                        .max_height(scroll_h)
                        .show(ui, |ui| {
                    for (idx, flag) in self.qa_queue.flags.iter().enumerate() {
                        if !qa_flag_is_visible(
                            flag,
                            &self.overlay_hidden_layers,
                            self.qa_status_filter,
                        ) {
                            continue;
                        }
                        let selected = idx == self.qa_queue.active_index;
                        let (badge, color) = match flag.status {
                            QaStatus::Pending => ("PENDING", egui::Color32::from_rgb(245, 175, 42)),
                            QaStatus::Accepted => ("ACCEPTED", egui::Color32::from_rgb(66, 210, 125)),
                            QaStatus::Rejected => ("REJECTED", egui::Color32::from_rgb(235, 86, 86)),
                        };
                        let frame_bg = if selected {
                            egui::Color32::from_rgb(30, 42, 62)
                        } else {
                            egui::Color32::from_rgb(20, 24, 33)
                        };
                        let resp = egui::Frame::NONE
                            .fill(frame_bg)
                            .stroke(egui::Stroke::new(
                                if selected { 1.5_f32 } else { 1.0_f32 },
                                if selected {
                                    color
                                } else {
                                    egui::Color32::from_rgb(38, 44, 58)
                                },
                            ))
                            .corner_radius(7.0)
                            .inner_margin(egui::Margin::same(8))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.horizontal(|ui| {
                                    ui.label(
                                        egui::RichText::new(badge).small().strong().color(color),
                                    );
                                    ui.strong(&flag.layer);
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "{:.0}%",
                                                    flag.confidence * 100.0
                                                ))
                                                .small()
                                                .weak(),
                                            );
                                        },
                                    );
                                });
                                ui.label(
                                    egui::RichText::new(&flag.reason)
                                        .small()
                                        .color(egui::Color32::from_rgb(190, 200, 214)),
                                );
                            })
                            .response
                            .interact(egui::Sense::click());
                        if selected && want_scroll {
                            resp.scroll_to_me(Some(egui::Align::Center));
                        }
                        if resp.clicked() {
                            clicked_idx = Some(idx);
                        }
                        ui.add_space(6.0);
                    }
                    });
                    if let Some(idx) = clicked_idx {
                        self.qa_queue.active_index = idx;
                        self.focus_active_qa();
                    }

                    ui.separator();
                    ui.horizontal(|ui| {
                        if ui
                            .add(
                                egui::Button::new("+ Accept (A)")
                                    .fill(egui::Color32::from_rgb(28, 92, 58)),
                            )
                            .clicked()
                            && self.set_active_qa_status_with_undo(QaStatus::Accepted)
                        {
                            self.refresh_lines();
                            self.focus_active_qa();
                        }
                        if ui
                            .add(
                                egui::Button::new("x Reject (R)")
                                    .fill(egui::Color32::from_rgb(112, 38, 42)),
                            )
                            .clicked()
                            && self.set_active_qa_status_with_undo(QaStatus::Rejected)
                        {
                            self.refresh_lines();
                            self.focus_active_qa();
                        }
                    });
                    } else {
                        // All Features Punchcard Tab
                        let summary = self.layer_punchcard_summary();
                        let vis_features = self.visible_review_features();
                        let (tot_all, tot_ver, tot_rej) = summary.values().fold(
                            (0usize, 0usize, 0usize),
                            |(t, v, r), s| (t + s.total, v + s.verified, r + s.rejected),
                        );
                        let feat_prog = (tot_ver + tot_rej) as f32 / tot_all.max(1) as f32;
                        ui.add(egui::ProgressBar::new(feat_prog).text(format!(
                            "{}/{} punched ({} ok · {} rej)",
                            tot_ver + tot_rej,
                            tot_all,
                            tot_ver,
                            tot_rej
                        )));
                        ui.label(
                            egui::RichText::new("[A] Verify · [R] Reject · [Space] Next · [Bksp] Prev · [P] +Point")
                                .small()
                                .weak(),
                        );
                        ui.separator();

                        let mut clicked_feat: Option<ReviewFeatureItem> = None;
                        let scroll_h = (ui.available_height() - 48.0).max(160.0);
                        let want_scroll = std::mem::take(&mut self.scroll_to_active_review);
                        let cap = vis_features.len().min(400);
                        egui::ScrollArea::vertical()
                            .id_salt("pcc_features_scroll")
                            .max_height(scroll_h)
                            .show(ui, |ui| {
                                for item in &vis_features[..cap] {
                                    let selected = self
                                        .active_feature_id
                                        .as_deref()
                                        == Some(item.id.as_str());
                                    let (badge, color) = match item.status {
                                        FeatureReviewStatus::Unreviewed => {
                                            ("UNREV", egui::Color32::from_rgb(148, 172, 210))
                                        }
                                        FeatureReviewStatus::Verified => {
                                            ("OK", egui::Color32::from_rgb(66, 210, 125))
                                        }
                                        FeatureReviewStatus::Rejected => {
                                            ("REJ", egui::Color32::from_rgb(235, 86, 86))
                                        }
                                    };
                                    let frame_bg = if selected {
                                        egui::Color32::from_rgb(30, 46, 70)
                                    } else {
                                        egui::Color32::from_rgb(20, 24, 33)
                                    };
                                    let resp = egui::Frame::NONE
                                        .fill(frame_bg)
                                        .stroke(egui::Stroke::new(
                                            if selected { 1.5_f32 } else { 1.0_f32 },
                                            if selected {
                                                color
                                            } else {
                                                egui::Color32::from_rgb(38, 44, 58)
                                            },
                                        ))
                                        .corner_radius(6.0)
                                        .inner_margin(egui::Margin::symmetric(8, 5))
                                        .show(ui, |ui| {
                                            ui.set_width(ui.available_width());
                                            ui.horizontal(|ui| {
                                                ui.label(
                                                    egui::RichText::new(badge)
                                                        .small()
                                                        .strong()
                                                        .color(color),
                                                );
                                                ui.strong(&item.label);
                                                if item.origin == FeatureOrigin::AddedByHuman {
                                                    ui.label(
                                                        egui::RichText::new("HUMAN")
                                                            .small()
                                                            .color(egui::Color32::from_rgb(120, 220, 255)),
                                                    );
                                                }
                                            });
                                        })
                                        .response
                                        .interact(egui::Sense::click());
                                    if selected && want_scroll {
                                        resp.scroll_to_me(Some(egui::Align::Center));
                                    }
                                    if resp.clicked() {
                                        clicked_feat = Some(item.clone());
                                    }
                                    ui.add_space(4.0);
                                }
                                if vis_features.len() > cap {
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "Showing first {} of {} — uncheck large layers (e.g. CURB) to narrow",
                                            cap,
                                            vis_features.len()
                                        ))
                                        .small()
                                        .weak(),
                                    );
                                }
                            });
                        if let Some(item) = clicked_feat {
                            self.focus_review_feature(&item);
                        }
                        ui.separator();
                        ui.horizontal(|ui| {
                            if ui
                                .add(
                                    egui::Button::new("+ Verify (A)")
                                        .fill(egui::Color32::from_rgb(28, 92, 58)),
                                )
                                .clicked()
                            {
                                self.punch_active_feature(FeatureReviewStatus::Verified);
                            }
                            if ui
                                .add(
                                    egui::Button::new("x Reject (R)")
                                        .fill(egui::Color32::from_rgb(112, 38, 42)),
                                )
                                .clicked()
                            {
                                self.punch_active_feature(FeatureReviewStatus::Rejected);
                            }
                            if ui.small_button("<").on_hover_text("Previous (Backspace)").clicked() {
                                self.step_visible_review(-1);
                            }
                            if ui.small_button(">").on_hover_text("Next (Space)").clicked() {
                                self.step_visible_review(1);
                            }
                        });
                    }
                });
        }

        // Narrow AI Extraction Drawer (Corridor Linework AI + Canopy & Tree AI)
        if self.show_narrow_ai {
            egui::Window::new("North Idaho Labs — Narrow AI Extraction")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::RIGHT_TOP, [-14.0, 72.0])
                .show(ctx, |ui| {
                    ui.set_min_width(340.0);
                    ui.horizontal(|ui| {
                        let (badge, col) = if self.narrow_ai_local_ready {
                            ("Local Workstation GPU: Ready", egui::Color32::from_rgb(76, 214, 130))
                        } else if self.narrow_ai_config.token.is_some() {
                            ("Cloud GPU (PAYG): Ready", egui::Color32::from_rgb(100, 185, 255))
                        } else {
                            ("Local GPU Offline · Cloud Sign-In Required", egui::Color32::from_rgb(245, 180, 70))
                        };
                        ui.label(egui::RichText::new(badge).small().strong().color(col));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("x").clicked() {
                                self.show_narrow_ai = false;
                            }
                            if ui.small_button("Refresh").clicked() {
                                self.refresh_narrow_ai_health();
                            }
                        });
                    });
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut self.narrow_ai_batch_tab, false, "Single Cloud");
                        ui.selectable_value(
                            &mut self.narrow_ai_batch_tab,
                            true,
                            format!("Batch Queue ({})", self.batch_files.len()),
                        );
                    });
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Engine:").small().weak());
                        ui.selectable_value(&mut self.narrow_ai_config.target, NarrowAiTarget::Auto, "Auto");
                        ui.selectable_value(&mut self.narrow_ai_config.target, NarrowAiTarget::Local, "Local GPU");
                        ui.selectable_value(&mut self.narrow_ai_config.target, NarrowAiTarget::Cloud, "Cloud GPU");
                    });
                    ui.separator();

                    if !self.narrow_ai_batch_tab {
                        let busy = self.narrow_ai_rx.is_some();
                        for wf in NarrowAiWorkflow::ALL {
                            egui::Frame::NONE
                                .fill(egui::Color32::from_rgb(22, 27, 37))
                                .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(46, 56, 74)))
                                .corner_radius(7.0)
                                .inner_margin(egui::Margin::same(10))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.horizontal(|ui| {
                                        ui.vertical(|ui| {
                                            ui.strong(wf.display_name());
                                            ui.label(
                                                egui::RichText::new(wf.subtitle())
                                                    .small()
                                                    .color(egui::Color32::from_rgb(175, 188, 206)),
                                            );
                                        });
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            if ui
                                                .add_enabled(
                                                    !busy,
                                                    egui::Button::new("Run")
                                                        .fill(egui::Color32::from_rgb(34, 104, 196)),
                                                )
                                                .clicked()
                                            {
                                                self.trigger_narrow_ai(wf, None);
                                            }
                                        });
                                    });
                                });
                            ui.add_space(6.0);
                        }
                    } else {
                        ui.horizontal(|ui| {
                            if ui
                                .add_enabled(
                                    self.pick_batch_files_rx.is_none(),
                                    egui::Button::new("+ Add Files…"),
                                )
                                .clicked()
                            {
                                let (tx, rx) = mpsc::channel();
                                self.pick_batch_files_rx = Some(rx);
                                std::thread::spawn(move || {
                                    let picked = rfd::FileDialog::new()
                                        .add_filter(
                                            "Point Clouds (.laz, .las, .ply)",
                                            &["las", "laz", "ply", "LAS", "LAZ", "PLY"],
                                        )
                                        .pick_files();
                                    let _ = tx.send(picked);
                                });
                            }
                            if let Some(cur) = self.cloud.source_path.clone() {
                                if ui.button("+ Current").clicked() && !self.batch_files.contains(&cur) {
                                    self.batch_files.push(cur);
                                }
                            }
                            if ui.button("Clear").clicked() && self.batch_rx.is_none() {
                                self.batch_files.clear();
                                self.batch_items.clear();
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.checkbox(&mut self.batch_wf_corridor, "Roadway Extraction AI");
                            ui.checkbox(&mut self.batch_wf_canopy, "Canopy & Tree AI");
                        });
                        let mut selected_wfs = Vec::new();
                        if self.batch_wf_corridor {
                            selected_wfs.push(NarrowAiWorkflow::Corridor);
                        }
                        if self.batch_wf_canopy {
                            selected_wfs.push(NarrowAiWorkflow::Canopy);
                        }
                        let total_jobs = self.batch_files.len() * selected_wfs.len();
                        if ui
                            .add_enabled(
                                self.batch_rx.is_none() && total_jobs > 0,
                                egui::Button::new(format!("Start Batch ({} jobs)", total_jobs))
                                    .fill(egui::Color32::from_rgb(34, 104, 196)),
                            )
                            .clicked()
                        {
                            let files = self.batch_files.clone();
                            if let Err(e) = self.start_batch_queue(files, selected_wfs, None) {
                                self.narrow_ai_last_msg = e;
                            }
                        }
                        ui.add_space(4.0);
                        egui::ScrollArea::vertical().max_height(180.0).show(ui, |ui| {
                            if self.batch_items.is_empty() {
                                for p in &self.batch_files {
                                    let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("tile.laz");
                                    ui.label(egui::RichText::new(format!("• {}", name)).small());
                                }
                            } else {
                                for it in &self.batch_items {
                                    let (tag, col) = match it.state {
                                        BatchItemState::Queued => ("QUEUED", egui::Color32::GRAY),
                                        BatchItemState::Running => ("RUN", egui::Color32::from_rgb(100, 190, 255)),
                                        BatchItemState::Completed => ("DONE", egui::Color32::from_rgb(76, 214, 130)),
                                        BatchItemState::Failed => ("ERR", egui::Color32::from_rgb(235, 92, 92)),
                                        BatchItemState::Cancelled => ("STOP", egui::Color32::from_rgb(230, 180, 75)),
                                    };
                                    let name = it.file.file_name().and_then(|s| s.to_str()).unwrap_or("tile.laz");
                                    ui.horizontal(|ui| {
                                        ui.label(egui::RichText::new(tag).small().strong().color(col));
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "{} · {}",
                                                name,
                                                it.workflow.display_name()
                                            ))
                                            .small(),
                                        );
                                    });
                                }
                            }
                        });
                    }

                    if !self.narrow_ai_last_msg.is_empty() {
                        ui.label(
                            egui::RichText::new(&self.narrow_ai_last_msg)
                                .small()
                                .color(egui::Color32::from_rgb(200, 214, 232)),
                        );
                    }
                });
        }

        // Cmd/Ctrl+K Unified Command Palette & AI Copilot
        if self.show_palette {
            egui::Window::new("Command Palette & AI Copilot (Cmd/Ctrl+K)")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_TOP, [0.0, 68.0])
                .show(ctx, |ui| {
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut self.palette_query)
                            .desired_width(380.0)
                            .hint_text("Type a command (e.g. slice, export dxf) or ask Copilot…"),
                    );
                    resp.request_focus();
                    let matches = filtered_palette_commands(&self.palette_query);
                    let mut chosen: Option<String> = None;
                    for cmd in &matches {
                        if ui.selectable_label(false, *cmd).clicked() {
                            chosen = Some((*cmd).to_string());
                        }
                    }
                    let trimmed = self.palette_query.trim().to_string();
                    if !trimmed.is_empty()
                        && matches.is_empty()
                        && ui
                            .selectable_label(true, format!("Ask AI Copilot: \"{}\"", trimmed))
                            .clicked()
                    {
                        if self.copilot_rx.is_some() {
                            self.status_msg =
                                "Copilot is busy — wait for current response".into();
                        } else {
                            self.copilot_prompt = trimmed.clone();
                            self.show_copilot = true;
                            self.submit_copilot_prompt();
                            self.show_palette = false;
                        }
                    }
                    if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                        self.show_palette = false;
                    }
                    if ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                        if !matches.is_empty() {
                            chosen = Some(resolve_palette_enter(&self.palette_query));
                        } else if !trimmed.is_empty() {
                            if self.copilot_rx.is_some() {
                                self.status_msg =
                                    "Copilot is busy — wait for current response".into();
                            } else {
                                self.copilot_prompt = trimmed;
                                self.show_copilot = true;
                                self.submit_copilot_prompt();
                                self.show_palette = false;
                            }
                        }
                    }
                    if let Some(cmd) = chosen {
                        self.execute_command(&cmd);
                        self.show_palette = false;
                    }
                });
        }

        // Central Native wgpu 3D Viewport + 3D Vector Overlay + Right-Click Mini-Toolbar
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ctx, |ui| {
                let rect = ui.max_rect();
                let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());

                let mut camera_moved = false;
                if response.dragged_by(egui::PointerButton::Primary) {
                    let d = response.drag_delta();
                    if d.length_sq() > 1e-6 {
                        if ui.input(|i| i.modifiers.shift) {
                            self.camera.pan(d.x, d.y);
                        } else {
                            self.camera.orbit(d.x, d.y);
                        }
                        camera_moved = true;
                    }
                } else if response.dragged_by(egui::PointerButton::Middle)
                    || response.dragged_by(egui::PointerButton::Secondary)
                {
                    let d = response.drag_delta();
                    if d.length_sq() > 1e-6 {
                        self.camera.pan(d.x, d.y);
                        camera_moved = true;
                    }
                }

                // Virtual Surveyor-style Right-Click Contextual Mini-Toolbar at the cursor
                response.context_menu(|ui| {
                    ui.label(egui::RichText::new("Quick Actions").small().strong());
                    ui.separator();
                    if ui.button("Top View").clicked() {
                        self.camera.set_top_view();
                        ui.close_menu();
                    }
                    if ui.button("Iso View").clicked() {
                        self.camera.set_iso_view();
                        ui.close_menu();
                    }
                    if ui.button("Fit Cloud (F)").clicked() {
                        self.camera
                            .fit_bounds(self.cloud.bounds.min_local, self.cloud.bounds.max_local);
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui.button("Slice at View Center").clicked() {
                        self.show_profile = true;
                        self.profile_center_x = self.camera.target.x;
                        self.profile_sync_3d = true;
                        self.sync_slice_to_profile();
                        ui.close_menu();
                    }
                    if ui.button("Toggle 2D Profile").clicked() {
                        self.show_profile = !self.show_profile;
                        ui.close_menu();
                    }
                    if self.show_qa {
                        if ui.button("+ Accept Active QA (A)").clicked() {
                            self.qa_queue.set_active_status(QaStatus::Accepted);
                            self.refresh_lines();
                            self.focus_active_qa();
                            ui.close_menu();
                        }
                        if ui.button("x Reject Active QA (R)").clicked() {
                            self.qa_queue.set_active_status(QaStatus::Rejected);
                            self.refresh_lines();
                            self.focus_active_qa();
                            ui.close_menu();
                        }
                    }
                });

                if response.hovered() {
                    let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                    if scroll.abs() > 0.01 {
                        self.camera.zoom(scroll);
                        camera_moved = true;
                    }
                }

                let now = Instant::now();
                if self.fast_orbit_lod && camera_moved {
                    self.last_camera_interaction = Some(now);
                }
                let interactive_lod =
                    self.fast_orbit_lod && is_interactive_lod_active(self.last_camera_interaction, now);
                if !interactive_lod {
                    self.last_camera_interaction = None;
                }

                let ppp = ctx.pixels_per_point();
                let w = ((rect.width() * ppp).round() as u32).max(1);
                let h = ((rect.height() * ppp).round() as u32).max(1);
                let aspect = w as f32 / h as f32;

                let eff_px = effective_point_size(
                    self.point_size,
                    self.auto_point_size,
                    self.camera.distance,
                    self.cloud.bounds.min_local,
                    self.cloud.bounds.max_local,
                    self.cloud.points.len(),
                );
                if response.clicked_by(egui::PointerButton::Primary)
                    && (self.measure_mode || self.draft_mode || self.drop_point_mode)
                {
                    if let Some(pos) = response.interact_pointer_pos() {
                        let sx = pos.x - rect.left();
                        let sy = pos.y - rect.top();
                        let (orig, dir) = self.camera.screen_ray(sx, sy, rect.width(), rect.height());
                        let slice_bounds = self
                            .slice
                            .enabled
                            .then_some((self.slice.min, self.slice.max));
                        if let Some((_, pt)) = pick_nearest_point_to_ray(
                            &self.cloud.points,
                            orig,
                            dir,
                            0.015,
                            self.class_mask,
                            slice_bounds,
                        ) {
                            let m = PointMeasurement::from_gpu_point(pt, self.cloud.origin_world);
                            if self.measure_mode {
                                self.status_msg = format!(
                                    "Picked E {:.3}, N {:.3}, Z {:.3} {} (ASPRS {})",
                                    m.world_xyz[0],
                                    m.world_xyz[1],
                                    m.world_xyz[2],
                                    self.cloud.crs.units,
                                    m.classification
                                );
                                self.measure_points.push(m);
                                self.refresh_lines();
                            } else if self.draft_mode {
                                self.draft_active.push(m.world_xyz);
                                self.status_msg = format!(
                                    "Draft {}: {} vertices (Enter or Finish to commit)",
                                    self.draft_layer,
                                    self.draft_active.len()
                                );
                                self.refresh_lines();
                            } else if self.drop_point_mode {
                                let layer = self.drop_point_layer.clone();
                                let id = feature_id_for_point(&layer, m.world_xyz);
                                self.push_undo_snapshot();
                                self.added_points.push(DxfPoint3d {
                                    layer: layer.clone(),
                                    pos: m.world_xyz,
                                });
                                self.feature_reviews
                                    .insert(id.clone(), FeatureReviewStatus::Verified);
                                self.active_feature_id = Some(id);
                                self.status_msg = format!(
                                    "Added human-verified {} at E {:.2}, N {:.2}, Z {:.2}",
                                    layer, m.world_xyz[0], m.world_xyz[1], m.world_xyz[2]
                                );
                                self.refresh_lines();
                            }
                        } else {
                            self.status_msg = "No visible point under cursor".into();
                        }
                    }
                }

                let params = RenderParams {
                    view_proj: self.camera.view_proj(aspect),
                    viewport_size: [w, h],
                    point_size: eff_px * ppp,
                    color_mode: self.color_mode,
                    highlight_class: self.highlight_class,
                    class_mask: self.class_mask,
                    interactive_lod,
                    edl_strength: if self.edl_enabled { 0.6 } else { 0.0 },
                    use_compute_raster: self.compute_raster,
                    z_min: self.cloud.bounds.min_local[2],
                    z_max: self.cloud.bounds.max_local[2],
                    slice: self.slice,
                };

                let callback = ViewportCallback {
                    params,
                    pending_upload: self.pending_gpu_upload.take(),
                    clear_gpu_points: std::mem::take(&mut self.pending_gpu_clear),
                    pending_chunks: std::mem::take(&mut self.pending_gpu_chunks),
                    pending_lod_rebuild: self.pending_gpu_lod_rebuild.take(),
                    pending_lines: self.pending_lines_upload.take(),
                };
                ui.painter()
                    .add(egui_wgpu::Callback::new_paint_callback(rect, callback));

                self.draw_3d_qa_pins(ui, rect);

                if hovering_files {
                    let painter = ui.painter_at(rect);
                    painter.rect_filled(
                        rect,
                        0.0,
                        egui::Color32::from_rgba_unmultiplied(15, 32, 60, 175),
                    );
                    painter.rect_stroke(
                        rect.shrink(12.0),
                        12.0,
                        egui::Stroke::new(2.5_f32, egui::Color32::from_rgb(90, 175, 255)),
                        egui::StrokeKind::Inside,
                    );
                    painter.text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        "Drop .las, .laz, or .ply point cloud to load instantly",
                        egui::FontId::proportional(20.0),
                        egui::Color32::WHITE,
                    );
                }

                self.draw_coach_card(ctx, rect);
                self.draw_lens_legend(ctx, rect);
                self.draw_ai_activity_overlay(ctx, rect);
                self.draw_measure_hud(ctx, rect);
                if self.loading.is_none()
                    && !self.cloud.points.is_empty()
                    && visible_points_for_mask(&self.class_counts, self.class_mask) == 0
                {
                    egui::Area::new(egui::Id::new("pcc_all_hidden_banner"))
                        .pivot(egui::Align2::CENTER_CENTER)
                        .fixed_pos(rect.center())
                        .order(egui::Order::Foreground)
                        .show(ctx, |ui| {
                            egui::Frame::NONE
                                .fill(egui::Color32::from_rgba_unmultiplied(18, 22, 32, 240))
                                .stroke(egui::Stroke::new(
                                    1.2_f32,
                                    egui::Color32::from_rgb(245, 185, 66),
                                ))
                                .corner_radius(10.0)
                                .inner_margin(egui::Margin::same(12))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            egui::RichText::new(
                                                "All points are hidden by the Classes filter",
                                            )
                                            .strong()
                                            .color(egui::Color32::from_rgb(255, 220, 140)),
                                        );
                                        if ui.button("Show All Classes").clicked() {
                                            self.class_mask = u32::MAX;
                                        }
                                    });
                                });
                        });
                }
                self.draw_viewport_hud_pill(ctx, rect);
            });

        // Idle-friendly repainting: only keep polling when background workers or screenshot
        // capture are active; otherwise sleep at 0% GPU until the next user event.
        let has_bg_work = self.loading.is_some()
            || self.export_rx.is_some()
            || self.pick_file_rx.is_some()
            || self.save_file_rx.is_some()
            || self.profile_inflight.is_some()
            || self.copilot_rx.is_some()
            || self.narrow_ai_rx.is_some()
            || self.narrow_ai_health_rx.is_some()
            || self.batch_rx.is_some()
            || self.pick_batch_files_rx.is_some()
            || self.agent_toast.is_some()
            || self.external_agent_activity.is_some()
            || self.rpc_screenshot_reply.is_some()
            || self.screenshot_out.is_some();
        if has_bg_work {
            ctx.request_repaint_after(std::time::Duration::from_millis(16));
        } else if let Some(t) = self.last_camera_interaction {
            let elapsed = Instant::now().saturating_duration_since(t);
            if let Some(rem) = INTERACTIVE_REFINE_DELAY.checked_sub(elapsed) {
                ctx.request_repaint_after(rem.max(Duration::from_millis(16)));
            } else {
                ctx.request_repaint();
            }
        }
    }
}

fn main() -> eframe::Result<()> {
    let mut initial_path: Option<PathBuf> = None;
    let mut screenshot_out: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--screenshot" {
            if let Some(p) = args.next() {
                screenshot_out = Some(PathBuf::from(p));
            }
        } else if initial_path.is_none() {
            initial_path = Some(PathBuf::from(arg));
        }
    }

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("PointCloudCraft (PCC) — North Idaho Labs")
            .with_inner_size([1400.0, 880.0])
            .with_drag_and_drop(true),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };

    eframe::run_native(
        "PointCloudCraft",
        options,
        Box::new(move |cc| Ok(Box::new(PccApp::new(cc, initial_path, screenshot_out)))),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_app(startup_pending: bool) -> PccApp {
        let cloud = PointCloud::demo_corridor();
        let class_counts = compute_class_counts(&cloud.points);
        PccApp {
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
            measure_points: Vec::new(),
            draft_mode: false,
            draft_layer: "CURB".into(),
            draft_active: Vec::new(),
            drafted_polylines: Vec::new(),
            drop_point_mode: false,
            drop_point_layer: "POLE".into(),
            added_points: Vec::new(),
            feature_reviews: BTreeMap::new(),
            review_tab: ReviewTab::QaFlags,
            active_feature_id: None,
            scroll_to_active_review: false,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            point_size: 2.6,
            auto_point_size: true,
            edl_enabled: true,
            compute_raster: false,
            fast_orbit_lod: false,
            slice: SliceBox::default(),
            show_slicer: false,
            show_profile: true,
            profile_visited: false,
            profile_center_x: 0.0,
            profile_depth: 2.0,
            profile_step: 5.0,
            profile_sync_3d: false,
            show_qa: true,
            qa_queue: QaQueue::demo_corridor_flags(),
            qa_status_filter: QaStatusFilter::All,
            overlay_dxf: None,
            overlay_hidden_layers: BTreeSet::new(),
            show_palette: false,
            palette_query: String::new(),
            show_copilot: false,
            show_narrow_ai: false,
            narrow_ai_batch_tab: false,
            narrow_ai_config: NarrowAiConfig::from_env(),
            narrow_ai_local_ready: false,
            narrow_ai_health_rx: None,
            narrow_ai_rx: None,
            narrow_ai_started: None,
            narrow_ai_active_label: String::new(),
            narrow_ai_last_msg: String::new(),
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
            control_port: None,
            control_rx: None,
            pick_file_rx: None,
            save_file_rx: None,
            loading: None,
            export_rx: None,
            last_frame: Instant::now(),
            last_camera_interaction: None,
            fps_ema: 60.0,
        }
    }

    #[test]
    fn failed_startup_load_restores_consistent_demo_state() {
        let mut app = test_app(true);
        app.qa_queue = QaQueue::default();
        app.apply_load_result(
            Err(pcc_core::PccError::InvalidData("missing file".into())),
            5,
        );
        assert!(app.pending_gpu_upload.is_some());
        assert_eq!(app.qa_queue.flags.len(), 3);
        assert!(!app.startup_load_pending);
    }

    #[test]
    fn failed_drop_after_startup_preserves_existing_qa_progress() {
        let mut app = test_app(false);
        app.qa_queue.set_active_status(QaStatus::Accepted);
        assert_eq!(app.qa_queue.counts(), (2, 1, 0));

        app.apply_load_result(
            Err(pcc_core::PccError::InvalidData("corrupt drop".into())),
            3,
        );
        assert_eq!(app.qa_queue.counts(), (2, 1, 0));
        assert!(app.pending_gpu_upload.is_none());
    }

    #[test]
    fn profile_sampling_filters_first_then_decimates_accurately() {
        let cloud = PointCloud::demo_corridor();
        let slice = SliceBox::default();
        let brute_in_window = cloud
            .points
            .iter()
            .filter(|p| p.pos[0] >= -1.0 && p.pos[0] <= 1.0)
            .count();
        let max_samples = 4_500;
        let sample = sample_profile_points(&cloud, &slice, 0.0, 2.0, false, max_samples);
        assert_eq!(sample.points.len(), brute_in_window.min(max_samples));
        assert!(sample.points.len() > 1_000);
    }

    #[test]
    fn profile_sampling_uses_active_slice_box_for_exact_cross_track_and_z() {
        let mut cloud = PointCloud::demo_corridor();
        cloud.points = Arc::new(vec![
            CloudPointGpu::new([2.0, 3.0, 4.5], 1.0, [255, 0, 0, 255], 2),
            CloudPointGpu::new([8.0, 3.5, 5.25], 1.0, [0, 255, 0, 255], 2),
            // Outside slice box (Y = 20.0)
            CloudPointGpu::new([5.0, 20.0, 9.0], 1.0, [0, 0, 255, 255], 2),
        ]);
        // Thin slab in Y (dy = 2 <= 10, dy < dx * 0.5): cross-track axis is X.
        let slice = SliceBox {
            enabled: true,
            min: [0.0, 2.0, 0.0],
            max: [10.0, 4.0, 10.0],
        };
        let sample = sample_profile_points(&cloud, &slice, 0.0, 2.0, true, 100);
        assert_eq!(sample.points.len(), 2);
        assert_eq!((sample.cross_min, sample.cross_max), (0.0, 10.0));
        assert!((sample.points[0].cross - 2.0).abs() < 1e-5 && (sample.points[0].z - 4.5).abs() < 1e-5);
        assert!((sample.points[1].cross - 8.0).abs() < 1e-5 && (sample.points[1].z - 5.25).abs() < 1e-5);
    }

    #[test]
    fn full_bounds_slice_uses_y_as_cross_track_and_cache_reuses_sample() {
        let mut app = test_app(false);
        app.slice = SliceBox {
            enabled: true,
            min: app.cloud.bounds.min_local,
            max: app.cloud.bounds.max_local,
        };
        app.profile_sync_3d = true;

        // First call schedules background worker; wait briefly for worker to populate cache.
        let _ = app.get_or_update_profile(4_500);
        for _ in 0..50 {
            app.poll_background_profile();
            if app.profile_cache.is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let s1 = app.get_or_update_profile(4_500);
        assert_eq!(app.profile_recomputes, 1);
        assert!((s1.cross_min - (-13.5)).abs() < 0.01);
        assert!((s1.cross_max - 13.5).abs() < 0.01);

        // Second call with identical state must reuse cached sample without rescanning.
        let _s2 = app.get_or_update_profile(4_500);
        assert_eq!(app.profile_recomputes, 1);

        // When Left clip box is enabled without Sync 3D, stepping profile must schedule a new sample.
        app.profile_sync_3d = false;
        let _ = app.get_or_update_profile(4_500);
        for _ in 0..200 {
            app.poll_background_profile();
            if app.profile_inflight.is_none() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let before = app.profile_recomputes;
        app.step_profile(5.0);
        let _ = app.get_or_update_profile(4_500);
        assert_eq!(app.profile_recomputes, before + 1);
    }

    #[test]
    fn palette_enter_matches_first_displayed_command() {
        for q in ["s", "exp", "color:elev"] {
            let shown = filtered_palette_commands(q);
            assert!(!shown.is_empty());
            assert_eq!(resolve_palette_enter(q), shown[0]);
        }
        assert_eq!(resolve_palette_enter("s"), "slice");
        assert_eq!(resolve_palette_enter("exp"), "export dxf");
        assert_eq!(resolve_palette_enter("nonexistent"), "nonexistent");
    }

    #[test]
    fn ok_load_resets_sync_and_slicer_toggles_consistently() {
        let mut app = test_app(false);
        app.profile_sync_3d = true;
        app.show_slicer = true;
        app.slice.enabled = true;

        app.apply_load_result(Ok(PointCloud::demo_corridor()), 12);
        assert!(!app.slice.enabled);
        assert!(!app.profile_sync_3d);
        assert!(!app.show_slicer);
    }

    #[test]
    fn uncached_profile_step_is_non_blocking_on_large_cloud() {
        let mut app = test_app(false);
        // 1M-point synthetic cloud
        let big = vec![
            CloudPointGpu::new([0.0, 1.0, 2.0], 0.5, [100, 100, 100, 255], 2);
            1_000_000
        ];
        app.cloud.points = Arc::new(big);

        let t0 = Instant::now();
        app.step_profile(5.0);
        let _ = app.get_or_update_profile(4_500);
        assert!(
            t0.elapsed().as_millis() < 20,
            "uncached profile step blocked UI thread for {:?}",
            t0.elapsed()
        );
    }

    #[test]
    fn export_is_gated_while_background_load_is_in_flight() {
        let mut app = test_app(true);
        let (_tx, rx) = mpsc::channel();
        app.loading = Some(InFlightLoad {
            started: Instant::now(),
            cancel: Arc::new(AtomicBool::new(false)),
            rx,
            expected_points: 0,
            streamed_points: Vec::new(),
            received_header: false,
            lens_picked: false,
            copc_node_count: None,
        });
        app.export_dxf_dialog();
        assert!(app.save_file_rx.is_none());
        assert!(app.status_msg.contains("Wait for point cloud load"));
    }

    #[test]
    fn palette_slice_command_preserves_profile_sync_3d() {
        let mut app = test_app(false);
        app.profile_sync_3d = true;
        app.sync_slice_to_profile();
        assert!(app.slice.enabled);

        app.execute_command("slice");
        assert!(app.slice.enabled);
        app.execute_command("slice");
        assert!(app.slice.enabled);
    }

    #[test]
    fn cached_profile_reuses_sample_over_60_frames_without_recomputing() {
        let mut app = test_app(false);
        let _ = app.get_or_update_profile(4_500);
        // Wait structurally until the background worker populates the cache.
        for _ in 0..200 {
            app.poll_background_profile();
            if app.profile_cache.is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(app.profile_cache.is_some());
        let count_after_warm = app.profile_recomputes;
        for _ in 0..60 {
            let _ = app.get_or_update_profile(4_500);
        }
        assert_eq!(app.profile_recomputes, count_after_warm);
    }

    #[test]
    fn rapid_profile_drags_coalesce_to_single_inflight_worker() {
        let mut app = test_app(false);
        for i in 0..10 {
            app.profile_center_x = -20.0 + i as f32 * 4.0;
            let _ = app.get_or_update_profile(4_500);
        }
        // Only 1 worker spawned initially; remaining 9 coalesced into `profile_queued_key`.
        assert!(app.profile_inflight.is_some());
        assert_eq!(app.profile_recomputes, 1);

        // Drain until both initial and coalesced newest key settle into the cache.
        for _ in 0..200 {
            app.poll_background_profile();
            if app.profile_inflight.is_none() && app.profile_queued_key.is_none() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let expected_key = ProfileCacheKey::from_state(
            &app.cloud,
            &app.slice,
            app.profile_center_x,
            app.profile_depth,
            app.profile_sync_3d,
        );
        assert_eq!(
            app.profile_cache.as_ref().map(|(k, _)| k),
            Some(&expected_key)
        );
    }

    #[test]
    fn modifier_shortcuts_never_trigger_qa_decisions() {
        let mut app = test_app(false);
        assert_eq!(app.qa_queue.counts(), (3, 0, 0));

        // Reflexive Cmd+R or Ctrl+A must NOT reject or accept QA flags.
        app.handle_unmodified_key(egui::Key::R, egui::Modifiers::COMMAND);
        app.handle_unmodified_key(egui::Key::A, egui::Modifiers::CTRL);
        assert_eq!(app.qa_queue.counts(), (3, 0, 0));

        // Plain unmodified A accepts QA-001.
        app.handle_unmodified_key(egui::Key::A, egui::Modifiers::NONE);
        assert_eq!(app.qa_queue.counts(), (2, 1, 0));
    }

    #[test]
    fn load_worker_disconnect_clears_loading_and_reports_error() {
        let mut app = test_app(false);
        let (tx, rx) = mpsc::channel();
        app.loading = Some(InFlightLoad {
            started: Instant::now(),
            cancel: Arc::new(AtomicBool::new(false)),
            rx,
            expected_points: 0,
            streamed_points: Vec::new(),
            received_header: false,
            lens_picked: false,
            copc_node_count: None,
        });
        drop(tx);
        app.poll_background_load();
        assert!(app.loading.is_none());
        assert!(app.status_msg.contains("Load error"));
    }

    #[test]
    fn export_is_gated_while_export_in_flight() {
        let mut app = test_app(false);
        let (_tx, rx) = mpsc::channel();
        app.export_rx = Some(rx);
        app.export_dxf_dialog();
        assert!(app.save_file_rx.is_none());
        assert!(app.status_msg.contains("current DXF export"));
    }

    #[test]
    fn grid_start_and_world_z_labels_handle_negative_extents_and_origin() {
        let start = grid_start_aligned(-137.0, 3);
        assert!(start <= -137);
        assert_eq!(start.rem_euclid(3), 0);
        assert_eq!(format_world_z_label(650.0, 5, "m"), "655 m");
    }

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
    fn loading_cloud_auto_selects_best_lens_and_clears_stale_spotlight() {
        let mut app = test_app(false);
        app.color_mode = ColorMode::AsprsClass;
        app.highlight_class = Some(15);

        // 1. Colorized cloud must auto-select RGB and clear stale spotlight.
        let mut rgb_cloud = PointCloud::demo_corridor();
        rgb_cloud.has_rgb = true;
        rgb_cloud.has_classifications = true;
        app.apply_load_result(Ok(rgb_cloud), 5);
        assert_eq!(app.color_mode, ColorMode::Rgb);
        assert_eq!(app.highlight_class, None);

        // 2. Uncolorized classified cloud must auto-select ASPRS.
        let mut cls_cloud = PointCloud::demo_corridor();
        cls_cloud.has_rgb = false;
        cls_cloud.has_classifications = true;
        app.apply_load_result(Ok(cls_cloud), 5);
        assert_eq!(app.color_mode, ColorMode::AsprsClass);

        // 3. Uncolorized unclassified cloud must auto-select Elevation (never flat gray).
        let mut raw_cloud = PointCloud::demo_corridor();
        raw_cloud.has_rgb = false;
        raw_cloud.has_classifications = false;
        app.apply_load_result(Ok(raw_cloud), 5);
        assert_eq!(app.color_mode, ColorMode::Elevation);
    }

    #[test]
    fn auto_point_size_scales_with_zoom_and_respects_toggle() {
        let min = [-40.0, -13.5, 0.0];
        let max = [40.0, 13.5, 7.5];
        let far = effective_point_size(2.6, true, 120.0, min, max, 135_000);
        let mid = effective_point_size(2.6, true, 40.0, min, max, 135_000);
        let near = effective_point_size(2.6, true, 12.0, min, max, 135_000);
        assert!(far < mid && mid < near);
        assert!(far >= 1.4 && near <= 14.0);

        // Dense 200m Boreas mobile-LiDAR corridor (19.65M pts) at 12 m pole inspection must stay
        // crisp (< 5.0 px), NOT blow up into 15+ px polka-dot blobs!
        let boreas_close = effective_point_size(
            2.6,
            true,
            12.0,
            [-155.0, -36.5, -0.5],
            [48.4, 169.6, 16.1],
            19_653_820,
        );
        assert!(
            boreas_close >= 2.0 && boreas_close <= 5.0,
            "dense 200m corridor at 12 m should stay crisp, got {}",
            boreas_close
        );

        // Disabled auto mode returns the exact manual slider value.
        assert_eq!(effective_point_size(3.5, false, 12.0, min, max, 135_000), 3.5);
        assert_eq!(effective_point_size(3.5, false, 200.0, min, max, 135_000), 3.5);
    }

    #[test]
    fn interactive_lod_activates_during_drag_and_refines_after_delay() {
        let t0 = Instant::now();
        assert!(!is_interactive_lod_active(None, t0));
        assert!(is_interactive_lod_active(Some(t0), t0 + Duration::from_millis(50)));
        assert!(!is_interactive_lod_active(
            Some(t0),
            t0 + INTERACTIVE_REFINE_DELAY + Duration::from_millis(1)
        ));
    }

    #[test]
    fn control_rpc_handles_state_audit_and_view_deterministically() {
        let mut app = test_app(false);
        let state = app
            .handle_control_rpc(json!(1), "pcc.state", &json!({}))
            .unwrap();
        assert_eq!(state["result"]["point_count"], 135_000);

        let audit = app
            .handle_control_rpc(json!(2), "pcc.audit", &json!({}))
            .unwrap();
        assert_eq!(audit["result"]["meets_uav_15_spec"], true);

        let view = app
            .handle_control_rpc(
                json!(3),
                "pcc.view",
                &json!({"lens": "asprs", "camera": "top", "focus_qa": "QA-002"}),
            )
            .unwrap();
        assert_eq!(view["result"]["updated"], true);
        assert_eq!(app.color_mode, ColorMode::AsprsClass);
        assert_eq!(app.qa_queue.active_index, 1);

        let bad_qa = app
            .handle_control_rpc(json!(4), "pcc.view", &json!({"focus_qa": "QA-999"}))
            .unwrap();
        assert_eq!(bad_qa["error"]["code"], -32602);

        // Atomic validation: invalid camera must NOT mutate lens.
        app.color_mode = ColorMode::Rgb;
        let bad_combo = app
            .handle_control_rpc(
                json!(5),
                "pcc.view",
                &json!({"lens": "intensity", "camera": "bogus"}),
            )
            .unwrap();
        assert_eq!(bad_combo["error"]["code"], -32602);
        assert_eq!(app.color_mode, ColorMode::Rgb);

        // Class spotlight via friendly name, numeric code, clear, and atomic invalid rejection.
        let spot = app
            .handle_control_rpc(json!(6), "pcc.view", &json!({"highlight_class": "poles"}))
            .unwrap();
        assert_eq!(spot["result"]["updated"], true);
        assert_eq!(app.highlight_class, Some(15));

        let bad_spot = app
            .handle_control_rpc(
                json!(7),
                "pcc.view",
                &json!({"lens": "elevation", "highlight_class": "bogus"}),
            )
            .unwrap();
        assert_eq!(bad_spot["error"]["code"], -32602);
        assert_eq!(app.color_mode, ColorMode::Rgb);
        assert_eq!(app.highlight_class, Some(15));

        let clear = app
            .handle_control_rpc(json!(8), "pcc.view", &json!({"highlight_class": null}))
            .unwrap();
        assert_eq!(clear["result"]["updated"], true);
        assert_eq!(app.highlight_class, None);
        assert!(app.agent_toast.is_some());

        // External AI activity indicator (`pcc.activity`) binds cloud_name, refreshes heartbeat,
        // and sets observable `external_agent_stop_requested` when Stop is clicked.
        let act_on = app
            .handle_control_rpc(
                json!(9),
                "pcc.activity",
                &json!({"active": true, "label": "Canopy & Tree AI · RTX 4090", "ttl_secs": 30}),
            )
            .unwrap();
        assert_eq!(act_on["result"]["active"], true);
        assert_eq!(act_on["result"]["ttl_secs"], 30);
        assert!(app.external_agent_activity.is_some());
        assert!(!app.external_agent_stop_requested);
        app.cancel_active_ai();
        assert!(app.external_agent_activity.is_none());
        assert!(app.external_agent_stop_requested);

        // Pre-flight guard blocks Roadway Extraction AI on a small 20m plot unless force:true.
        app.cloud.source_path = Some(PathBuf::from("/tmp/small_plot.laz"));
        app.cloud.bounds.min_local = [-10.0, -10.0, 0.0];
        app.cloud.bounds.max_local = [10.0, 10.0, 25.0];
        let blocked = app
            .handle_control_rpc(json!(90), "pcc.run_ai", &json!({"workflow": "corridor"}))
            .unwrap();
        assert_eq!(blocked["error"]["code"], -32000);
        assert!(blocked["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Pre-flight mismatch"));
        app.cloud.source_path = None;

        // Batch RPC validation: reject invalid workflows/targets, accept valid batch, reject overlap.
        let bad_wf = app
            .handle_control_rpc(
                json!(10),
                "pcc.batch_submit",
                &json!({"files": ["/tmp/a.laz"], "workflows": ["bogus"]}),
            )
            .unwrap();
        assert_eq!(bad_wf["error"]["code"], -32602);

        let bad_tgt = app
            .handle_control_rpc(
                json!(11),
                "pcc.batch_submit",
                &json!({"files": ["/tmp/a.laz"], "workflows": ["corridor"], "target": "mars"}),
            )
            .unwrap();
        assert_eq!(bad_tgt["error"]["code"], -32602);

        let status0 = app
            .handle_control_rpc(json!(12), "pcc.batch_status", &json!({}))
            .unwrap();
        assert_eq!(status0["result"]["running"], false);
        assert_eq!(status0["result"]["total"], 0);

        // Simulate an already-running batch and verify overlapping submit returns -32000.
        let (_btx, brx) = mpsc::channel();
        app.batch_rx = Some(brx);
        let overlap = app
            .handle_control_rpc(
                json!(13),
                "pcc.batch_submit",
                &json!({"files": ["/tmp/a.laz"], "workflows": ["canopy"]}),
            )
            .unwrap();
        assert_eq!(overlap["error"]["code"], -32000);
        app.batch_rx = None;

        // Per-layer CAD overlay filtering skips hidden layers deterministically.
        let mut ov = DxfDocument::default();
        let o = app.cloud.origin_world;
        ov.add_polyline("CURB", vec![[o.x, o.y, o.z], [o.x + 5.0, o.y, o.z]], false)
            .unwrap();
        ov.add_polyline("MARKING", vec![[o.x, o.y + 1.0, o.z], [o.x + 5.0, o.y + 1.0, o.z]], false)
            .unwrap();
        let all_lines = build_scene_lines(
            &app.cloud,
            &app.qa_queue,
            &app.slice,
            Some(&ov),
            &BTreeSet::new(),
            true,
            &[],
            &[],
            &BTreeMap::new(),
            QaStatusFilter::All,
            &[],
            &[],
        );
        let mut hidden = BTreeSet::new();
        hidden.insert("CURB".to_string());
        let filtered_lines = build_scene_lines(
            &app.cloud,
            &app.qa_queue,
            &app.slice,
            Some(&ov),
            &hidden,
            true,
            &[],
            &[],
            &BTreeMap::new(),
            QaStatusFilter::All,
            &[],
            &[],
        );
        assert!(filtered_lines.len() < all_lines.len());
    }

    #[test]
    fn p0_rpcs_cover_class_mask_grid_measure_draft_undo_and_workspace_roundtrip() {
        let mut app = test_app(false);

        // 1. Multi-class bitmask & ground grid toggle via pcc.view (with atomic invalid rejection).
        let view_ok = app
            .handle_control_rpc(
                json!(101),
                "pcc.view",
                &json!({"hidden_classes": [5, 6], "show_grid": false}),
            )
            .unwrap();
        assert_eq!(view_ok["result"]["updated"], true);
        assert_eq!(app.class_mask & (1u32 << 5), 0);
        assert_eq!(app.class_mask & (1u32 << 6), 0);
        assert_ne!(app.class_mask & (1u32 << 2), 0);
        assert!(!app.show_grid);

        // Out-of-range class code (>31) must reject atomically without mutating show_grid.
        let view_bad = app
            .handle_control_rpc(
                json!(102),
                "pcc.view",
                &json!({"show_grid": true, "hidden_classes": [99]}),
            )
            .unwrap();
        assert_eq!(view_bad["error"]["code"], -32602);
        assert!(!app.show_grid);

        // 2. Exact f64 measurement via pcc.measure (distance + polygon area).
        let m_dist = app
            .handle_control_rpc(
                json!(103),
                "pcc.measure",
                &json!({"p1": [100.0, 200.0, 10.0], "p2": [103.0, 204.0, 11.0]}),
            )
            .unwrap();
        assert!((m_dist["result"]["horiz_dist"].as_f64().unwrap() - 5.0).abs() < 1e-9);
        assert!((m_dist["result"]["grade_pct"].as_f64().unwrap() - 20.0).abs() < 1e-9);

        let m_poly = app
            .handle_control_rpc(
                json!(104),
                "pcc.measure",
                &json!({"points": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 4.0, 0.0], [0.0, 4.0, 0.0]]}),
            )
            .unwrap();
        assert!((m_poly["result"]["polygon_area_2d"].as_f64().unwrap() - 40.0).abs() < 1e-9);

        // 3. Manual 3D polyline drafting + Undo/Redo via pcc.draft.
        let o = app.cloud.origin_world;
        let d_ok = app
            .handle_control_rpc(
                json!(105),
                "pcc.draft",
                &json!({
                    "layer": "CURB",
                    "vertices": [[o.x, o.y, o.z], [o.x + 12.0, o.y, o.z + 0.2]]
                }),
            )
            .unwrap();
        assert_eq!(d_ok["result"]["added"], true);
        assert_eq!(app.drafted_polylines.len(), 1);

        // Invalid R12 layer name (spaces) must fail with -32602.
        let d_bad = app
            .handle_control_rpc(
                json!(106),
                "pcc.draft",
                &json!({
                    "layer": "BAD LAYER",
                    "vertices": [[o.x, o.y, o.z], [o.x + 1.0, o.y, o.z]]
                }),
            )
            .unwrap();
        assert_eq!(d_bad["error"]["code"], -32602);
        assert_eq!(app.drafted_polylines.len(), 1);

        let u_res = app
            .handle_control_rpc(json!(107), "pcc.draft", &json!({"undo": true}))
            .unwrap();
        assert_eq!(u_res["result"]["undone"], true);
        assert_eq!(app.drafted_polylines.len(), 0);

        let r_res = app
            .handle_control_rpc(json!(108), "pcc.draft", &json!({"redo": true}))
            .unwrap();
        assert_eq!(r_res["result"]["redone"], true);
        assert_eq!(app.drafted_polylines.len(), 1);

        // 4. Workspace save/load round-trip (.pcc.json).
        let ws_path = std::env::temp_dir().join(format!(
            "pcc_ws_test_{}.pcc.json",
            std::process::id()
        ));
        let ws_str = ws_path.to_string_lossy().to_string();
        let save_res = app
            .handle_control_rpc(json!(109), "pcc.save_workspace", &json!({"path": ws_str}))
            .unwrap();
        assert_eq!(save_res["result"]["saved"], true);

        // Reset app state, then restore from .pcc.json and verify full fidelity.
        let mut app2 = test_app(false);
        assert!(app2.show_grid);
        assert_eq!(app2.drafted_polylines.len(), 0);
        let load_res = app2
            .handle_control_rpc(json!(110), "pcc.load_workspace", &json!({"path": ws_str}))
            .unwrap();
        assert_eq!(load_res["result"]["loaded"], true);
        assert!(!app2.show_grid);
        assert_eq!(app2.class_mask, app.class_mask);
        assert_eq!(app2.drafted_polylines.len(), 1);
        assert_eq!(app2.drafted_polylines[0].layer, "CURB");

        // Reject non-.pcc.json workspace path.
        let bad_ext = app
            .handle_control_rpc(
                json!(111),
                "pcc.save_workspace",
                &json!({"path": "/tmp/not_a_workspace.txt"}),
            )
            .unwrap();
        assert_eq!(bad_ext["error"]["code"], -32000);

        // Reject mismatched source_path: both Some(a) vs Some(b) AND Some(a) vs None (demo cloud).
        let mut ws_mismatch = serde_json::from_str::<WorkspaceState>(
            &std::fs::read_to_string(&ws_path).unwrap(),
        )
        .unwrap();
        ws_mismatch.source_path = Some(PathBuf::from("/tmp/cloud_b.laz"));
        std::fs::write(&ws_path, serde_json::to_string(&ws_mismatch).unwrap()).unwrap();
        // Loaded into demo cloud (source_path = None) must be rejected.
        app2.cloud.source_path = None;
        let mm_demo = app2
            .handle_control_rpc(json!(112), "pcc.load_workspace", &json!({"path": ws_str}))
            .unwrap();
        assert_eq!(mm_demo["error"]["code"], -32000);
        assert!(mm_demo["error"]["message"]
            .as_str()
            .unwrap()
            .contains("source_path"));

        // Loaded into different file cloud must also be rejected.
        app2.cloud.source_path = Some(PathBuf::from("/tmp/cloud_a.laz"));
        let mm_res = app2
            .handle_control_rpc(json!(113), "pcc.load_workspace", &json!({"path": ws_str}))
            .unwrap();
        assert_eq!(mm_res["error"]["code"], -32000);
        assert!(mm_res["error"]["message"]
            .as_str()
            .unwrap()
            .contains("source_path"));

        // Direct finite check on struct-level NaN and Inf must reject with "finite".
        let mut ws_inf = ws_mismatch;
        ws_inf.source_path = Some(PathBuf::from("/tmp/cloud_a.laz"));
        ws_inf.camera_yaw = f32::INFINITY;
        let err_inf = app2.apply_workspace_state(ws_inf.clone()).unwrap_err();
        assert!(err_inf.contains("finite"), "expected 'finite' error, got: {}", err_inf);
        ws_inf.camera_yaw = f32::NAN;
        let err_nan = app2.apply_workspace_state(ws_inf).unwrap_err();
        assert!(err_nan.contains("finite"), "expected 'finite' error, got: {}", err_nan);

        // Symlinked .pcc.json must be refused on load as well as save.
        #[cfg(unix)]
        {
            let sym_path = std::env::temp_dir().join(format!(
                "pcc_ws_sym_{}.pcc.json",
                std::process::id()
            ));
            let _ = std::fs::remove_file(&sym_path);
            std::os::unix::fs::symlink(&ws_path, &sym_path).unwrap();
            let sym_res = app2
                .handle_control_rpc(
                    json!(114),
                    "pcc.load_workspace",
                    &json!({"path": sym_path.to_string_lossy()}),
                )
                .unwrap();
            assert_eq!(sym_res["error"]["code"], -32000);
            assert!(sym_res["error"]["message"]
                .as_str()
                .unwrap()
                .contains("symlink"));
            let _ = std::fs::remove_file(&sym_path);
        }

        let _ = std::fs::remove_file(&ws_path);
    }

    #[test]
    fn load_workspace_rejects_invalid_draft_layer_and_vertices() {
        let mut app = test_app(false);
        let ws_bad_layer = WorkspaceState {
            version: 1,
            source_path: None,
            camera_target: [0.0, 0.0, 0.0],
            camera_distance: 50.0,
            camera_yaw: -0.75,
            camera_pitch: 0.5,
            class_mask: u32::MAX,
            show_grid: true,
            overlay_hidden_layers: BTreeSet::new(),
            qa_queue: QaQueue::default(),
            drafted_polylines: vec![DxfPolyline3d {
                layer: "X\n0\nEOF".into(),
                vertices: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                closed: false,
            }],
            added_points: Vec::new(),
            feature_reviews: BTreeMap::new(),
        };
        assert!(app.apply_workspace_state(ws_bad_layer).is_err());

        let ws_short_verts = WorkspaceState {
            version: 1,
            source_path: None,
            camera_target: [0.0, 0.0, 0.0],
            camera_distance: 50.0,
            camera_yaw: -0.75,
            camera_pitch: 0.5,
            class_mask: u32::MAX,
            show_grid: true,
            overlay_hidden_layers: BTreeSet::new(),
            qa_queue: QaQueue::default(),
            drafted_polylines: vec![DxfPolyline3d {
                layer: "CURB".into(),
                vertices: vec![[0.0, 0.0, 0.0]],
                closed: false,
            }],
            added_points: Vec::new(),
            feature_reviews: BTreeMap::new(),
        };
        assert!(app.apply_workspace_state(ws_short_verts).is_err());

        // Even a 0-vertex QA flag with an invalid layer name must be rejected.
        let ws_bad_qa_layer = WorkspaceState {
            version: 1,
            source_path: None,
            camera_target: [0.0, 0.0, 0.0],
            camera_distance: 50.0,
            camera_yaw: -0.75,
            camera_pitch: 0.5,
            class_mask: u32::MAX,
            show_grid: true,
            overlay_hidden_layers: BTreeSet::new(),
            qa_queue: QaQueue {
                flags: vec![QaFlag {
                    id: "QA-INJ".into(),
                    layer: "X\n0\nEOF".into(),
                    reason: "bad".into(),
                    confidence: 0.5,
                    pos_local: [0.0, 0.0, 0.0],
                    polyline_local: Vec::new(),
                    status: QaStatus::Pending,
                }],
                active_index: 0,
            },
            drafted_polylines: Vec::new(),
            added_points: Vec::new(),
            feature_reviews: BTreeMap::new(),
        };
        assert!(app.apply_workspace_state(ws_bad_qa_layer).is_err());
    }

    #[test]
    fn undo_does_not_resurrect_flags_from_replaced_qa_queue() {
        let mut app = test_app(false);
        // Accept QA-001 -> pushes 1 undo snapshot; repeating A on already-accepted QA-001 is a no-op.
        assert!(app.set_active_qa_status_with_undo(QaStatus::Accepted));
        assert_eq!(app.undo_stack.len(), 1);
        app.qa_queue.active_index = 0;
        assert!(!app.set_active_qa_status_with_undo(QaStatus::Accepted));
        assert_eq!(app.undo_stack.len(), 1);

        // Replacing the QA queue via pcc.load_overlay clears stale undo snapshots so Ctrl+Z
        // cannot resurrect old flags.
        let qa_path = std::env::temp_dir().join(format!("pcc_qa_replace_{}.json", std::process::id()));
        std::fs::write(&qa_path, r#"{"flagged":[]}"#).unwrap();
        let res = app
            .handle_control_rpc(
                json!(201),
                "pcc.load_overlay",
                &json!({"qa_json_path": qa_path.to_string_lossy()}),
            )
            .unwrap();
        assert_eq!(res["result"]["loaded"], true);
        assert!(!app.undo());
        assert!(app.qa_queue.flags.is_empty());
        let _ = std::fs::remove_file(&qa_path);
    }

    #[test]
    fn class_counts_detect_unclassified_scans_and_zero_visible_state() {
        let mut counts = [0usize; 32];
        counts[1] = 80_470_659;
        assert!(cloud_is_unclassified_only(&counts));
        assert_eq!(format_compact_count(80_470_659), "80.5M");
        assert_eq!(format_compact_count(42_100), "42.1k");
        assert_eq!(format_compact_count(512), "512");
        assert_eq!(visible_points_for_mask(&counts, u32::MAX), 80_470_659);
        assert_eq!(visible_points_for_mask(&counts, 1u32 << 2), 0);

        counts[2] = 1_000;
        assert!(!cloud_is_unclassified_only(&counts));
        assert_eq!(visible_points_for_mask(&counts, 1u32 << 2), 1_000);
    }

    #[test]
    fn mcp_guardrails_cover_heartbeat_ttl_cloud_switch_force_and_streaming_class_counts() {
        let mut app = test_app(false);

        // 1. Heartbeat preserves original `started` while updating `last_heartbeat`, and cloud switch tags label.
        let _ = app
            .handle_control_rpc(
                json!(301),
                "pcc.activity",
                &json!({"active": true, "label": "Roadway AI", "ttl_secs": 20}),
            )
            .unwrap();
        let started_1 = app.external_agent_activity.as_ref().unwrap().started;
        let orig_cloud = app.cloud.name.clone();
        assert_eq!(
            format_external_activity_label(
                app.external_agent_activity.as_ref().unwrap(),
                &orig_cloud
            ),
            "Roadway AI"
        );
        assert_eq!(
            format_external_activity_label(
                app.external_agent_activity.as_ref().unwrap(),
                "other_scan.laz"
            ),
            format!("Roadway AI (for {})", orig_cloud)
        );
        std::thread::sleep(Duration::from_millis(10));
        let _ = app
            .handle_control_rpc(
                json!(302),
                "pcc.activity",
                &json!({"active": true, "label": "Roadway AI", "ttl_secs": 20}),
            )
            .unwrap();
        assert_eq!(
            app.external_agent_activity.as_ref().unwrap().started,
            started_1
        );

        // 2. TTL auto-expiration clears orphaned external activity cleanly.
        let future = Instant::now() + Duration::from_secs(25);
        app.expire_stale_external_activity(future);
        assert!(app.external_agent_activity.is_none());

        // 3. `pcc.state` surfaces `external_agent_active` and `external_agent_stop_requested`.
        let _ = app
            .handle_control_rpc(
                json!(303),
                "pcc.activity",
                &json!({"active": true, "label": "SAT v2"}),
            )
            .unwrap();
        let st1 = app
            .handle_control_rpc(json!(304), "pcc.state", &json!({}))
            .unwrap();
        assert_eq!(st1["result"]["external_agent_active"], true);
        assert_eq!(st1["result"]["external_agent_stop_requested"], false);
        app.cancel_active_ai();
        let st2 = app
            .handle_control_rpc(json!(305), "pcc.state", &json!({}))
            .unwrap();
        assert_eq!(st2["result"]["external_agent_active"], false);
        assert_eq!(st2["result"]["external_agent_stop_requested"], true);

        // 4. `force: true` overrides pre-flight domain mismatch on `pcc.run_ai`.
        app.cloud.source_path = Some(PathBuf::from("/tmp/pcc_force_override_test.laz"));
        app.cloud.bounds.min_local = [-5.0, -5.0, 0.0];
        app.cloud.bounds.max_local = [5.0, 5.0, 20.0];
        let blocked = app
            .handle_control_rpc(json!(306), "pcc.run_ai", &json!({"workflow": "corridor"}))
            .unwrap();
        assert_eq!(blocked["error"]["code"], -32000);
        let forced = app
            .handle_control_rpc(
                json!(307),
                "pcc.run_ai",
                &json!({"workflow": "corridor", "force": true, "target": "local"}),
            )
            .unwrap();
        assert_eq!(forced["result"]["started"], true);
        app.narrow_ai_rx = None;
        app.narrow_ai_started = None;

        // 5. Streaming Header + Chunk accumulates `class_counts` accurately.
        let (tx, rx) = mpsc::channel();
        app.loading = Some(InFlightLoad {
            started: Instant::now(),
            cancel: Arc::new(AtomicBool::new(false)),
            rx,
            expected_points: 3,
            streamed_points: Vec::new(),
            received_header: false,
            lens_picked: false,
            copc_node_count: None,
        });
        tx.send(LoadStreamEvent::Header {
            source_path: PathBuf::from("/tmp/stream_cls.laz"),
            name: "stream_cls.laz".into(),
            expected_points: 3,
            origin_world: glam::DVec3::ZERO,
            bounds: app.cloud.bounds.clone(),
            crs: app.cloud.crs.clone(),
            copc_node_count: None,
        })
        .unwrap();
        tx.send(LoadStreamEvent::Chunk {
            points: vec![
                CloudPointGpu::new([0.0, 0.0, 0.0], 0.5, [100, 100, 100, 255], 2),
                CloudPointGpu::new([1.0, 0.0, 0.0], 0.5, [100, 100, 100, 255], 2),
                CloudPointGpu::new([2.0, 0.0, 5.0], 0.5, [0, 200, 0, 255], 5),
            ],
            has_rgb: true,
            has_classifications: true,
        })
        .unwrap();
        app.poll_background_load();
        assert_eq!(app.class_counts[2], 2);
        assert_eq!(app.class_counts[5], 1);
        assert_eq!(app.class_counts[1], 0);
        app.loading = None;
    }

    #[test]
    fn control_server_end_to_end_tcp_roundtrip_for_p0_and_activity_rpcs() {
        use std::net::TcpStream;

        let listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0))).unwrap();
        let tok = "e2e-p0-token".to_string();
        let (port, rx) = spawn_control_server_on_listener(
            listener,
            tok.clone(),
            CONTROL_PRE_AUTH_READ_TIMEOUT,
            || {},
        )
        .unwrap();

        let send_rpc = |id: i64, method: &str, params: Value, app: &mut PccApp| -> Value {
            let mut stream = TcpStream::connect(SocketAddr::from(([127, 0, 0, 1], port))).unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            let req = json!({
                "jsonrpc": "2.0",
                "id": id,
                "token": tok,
                "method": method,
                "params": params
            });
            writeln!(stream, "{}", req).unwrap();
            stream.flush().unwrap();

            // Process on the UI thread side via the channel.
            let env = rx.recv_timeout(Duration::from_secs(2)).unwrap();
            let resp = app
                .handle_control_rpc(env.id, &env.method, &env.params)
                .unwrap();
            env.reply_tx.send(resp).unwrap();

            let mut reader = BufReader::new(stream);
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            serde_json::from_str(&line).unwrap()
        };

        let mut app = test_app(false);
        let ping = send_rpc(1, "pcc.ping", json!({}), &mut app);
        assert_eq!(ping["result"]["status"], "ok");

        let meas = send_rpc(
            2,
            "pcc.measure",
            json!({"p1": [0.0, 0.0, 0.0], "p2": [3.0, 4.0, 0.0]}),
            &mut app,
        );
        assert!((meas["result"]["horiz_dist"].as_f64().unwrap() - 5.0).abs() < 1e-9);

        let draft = send_rpc(
            3,
            "pcc.draft",
            json!({"layer": "CURB", "vertices": [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]}),
            &mut app,
        );
        assert_eq!(draft["result"]["drafted_count"], 1);

        let undo = send_rpc(4, "pcc.draft", json!({"undo": true}), &mut app);
        assert_eq!(undo["result"]["undone"], true);
        assert_eq!(undo["result"]["drafted_count"], 0);

        // Also exercise `pcc.review` (add_point + list + focus_id) over the live loopback TCP server.
        let o = app.cloud.origin_world;
        let rev_add = send_rpc(
            5,
            "pcc.review",
            json!({
                "tab": "features",
                "add_point": {"layer": "POLE", "pos": [o.x + 15.0, o.y + 3.0, o.z]},
                "list": true
            }),
            &mut app,
        );
        assert_eq!(rev_add["result"]["layers"]["POLE"]["added_by_human"], 1);
        let feats = rev_add["result"]["features"].as_array().unwrap();
        assert_eq!(feats.len(), 1);
        let fid = feats[0]["id"].as_str().unwrap().to_string();
        let rev_focus = send_rpc(6, "pcc.review", json!({"focus_id": fid}), &mut app);
        assert_eq!(rev_focus["result"]["active_feature_id"], fid);
    }

    #[test]
    fn glass_box_qa_filters_control_cards_3d_pins_and_scene_lines() {
        let mut app = test_app(false);
        assert_eq!(app.qa_queue.flags.len(), 3);
        let first_layer = app.qa_queue.flags[0].layer.clone();

        // 1. Hiding a layer hides matching QA flags (cards + 3D pins) and removes their lines.
        let baseline_lines = build_scene_lines(
            &app.cloud,
            &app.qa_queue,
            &app.slice,
            None,
            &BTreeSet::new(),
            false,
            &[],
            &[],
            &BTreeMap::new(),
            QaStatusFilter::All,
            &[],
            &[],
        );
        let v_res = app
            .handle_control_rpc(
                json!(401),
                "pcc.view",
                &json!({"hidden_overlay_layers": [first_layer]}),
            )
            .unwrap();
        assert_eq!(v_res["result"]["updated"], true);
        assert!(!qa_flag_is_visible(
            &app.qa_queue.flags[0],
            &app.overlay_hidden_layers,
            app.qa_status_filter
        ));
        let filtered_lines = build_scene_lines(
            &app.cloud,
            &app.qa_queue,
            &app.slice,
            None,
            &app.overlay_hidden_layers,
            false,
            &[],
            &[],
            &BTreeMap::new(),
            QaStatusFilter::All,
            &[],
            &[],
        );
        assert!(filtered_lines.len() < baseline_lines.len());

        // 2. Status filter (Pending / Accepted / Rejected / All) filters QA queue accurately.
        app.overlay_hidden_layers.clear();
        app.set_active_qa_status_with_undo(QaStatus::Accepted); // accepts QA-001
        app.set_active_qa_status_with_undo(QaStatus::Rejected); // rejects QA-002

        let f_acc = app
            .handle_control_rpc(json!(402), "pcc.view", &json!({"qa_status_filter": "accepted"}))
            .unwrap();
        assert_eq!(f_acc["result"]["updated"], true);
        let visible_acc: Vec<&str> = app
            .qa_queue
            .flags
            .iter()
            .filter(|f| qa_flag_is_visible(f, &app.overlay_hidden_layers, app.qa_status_filter))
            .map(|f| f.id.as_str())
            .collect();
        assert_eq!(visible_acc, vec!["QA-001"]);

        let f_rej = app
            .handle_control_rpc(json!(403), "pcc.view", &json!({"qa_status_filter": "rejected"}))
            .unwrap();
        assert_eq!(f_rej["result"]["updated"], true);
        let visible_rej: Vec<&str> = app
            .qa_queue
            .flags
            .iter()
            .filter(|f| qa_flag_is_visible(f, &app.overlay_hidden_layers, app.qa_status_filter))
            .map(|f| f.id.as_str())
            .collect();
        assert_eq!(visible_rej, vec!["QA-002"]);

        let f_bad = app
            .handle_control_rpc(json!(404), "pcc.view", &json!({"qa_status_filter": "bogus"}))
            .unwrap();
        assert_eq!(f_bad["error"]["code"], -32602);
    }

    #[test]
    fn punchcard_review_syncs_qa_validates_add_point_persists_ids_and_handles_filters() {
        let mut app = test_app(false);
        let o = app.cloud.origin_world;

        // Populate 2 POLE points + 1 SIGN point in overlay_dxf, and a matching POLE QA flag at pole #1.
        let mut ov = DxfDocument::default();
        ov.add_point("POLE", [o.x + 10.0, o.y + 5.0, o.z]).unwrap();
        ov.add_point("POLE", [o.x + 30.0, o.y + 5.0, o.z]).unwrap();
        ov.add_point("SIGN", [o.x + 20.0, o.y - 5.0, o.z]).unwrap();
        app.overlay_dxf = Some(ov);
        app.qa_queue = QaQueue {
            flags: vec![QaFlag {
                id: "QA-POLE-1".into(),
                layer: "POLE".into(),
                reason: "Low-conf pole".into(),
                confidence: 0.35,
                pos_local: [10.0, 5.0, 0.0],
                polyline_local: Vec::new(),
                status: QaStatus::Pending,
            }],
            active_index: 0,
        };

        // 1. Switch to All Features tab and punch Accept on POLE #1 -> syncs QA-POLE-1 too!
        let r1 = app
            .handle_control_rpc(
                json!(501),
                "pcc.review",
                &json!({"tab": "features", "action": "accept"}),
            )
            .unwrap();
        assert_eq!(r1["result"]["tab"], "features");
        assert_eq!(r1["result"]["layers"]["POLE"]["verified"], 1);
        assert_eq!(r1["result"]["layers"]["POLE"]["unreviewed"], 1);
        assert_eq!(app.qa_queue.flags[0].status, QaStatus::Accepted);

        // 2. Reject POLE #2 -> removes its 3D beacon from normal build_scene_lines, but keeps it under Rejected filter.
        let _ = app
            .handle_control_rpc(json!(502), "pcc.review", &json!({"action": "reject"}))
            .unwrap();
        let norm_lines = build_scene_lines(
            &app.cloud,
            &app.qa_queue,
            &app.slice,
            app.overlay_dxf.as_ref(),
            &BTreeSet::new(),
            false,
            &[],
            &app.added_points,
            &app.feature_reviews,
            QaStatusFilter::All,
            &[],
            &[],
        );
        let rej_lines = build_scene_lines(
            &app.cloud,
            &app.qa_queue,
            &app.slice,
            app.overlay_dxf.as_ref(),
            &BTreeSet::new(),
            false,
            &[],
            &app.added_points,
            &app.feature_reviews,
            QaStatusFilter::Rejected,
            &[],
            &[],
        );
        assert!(rej_lines.len() > norm_lines.len());

        // 3. Undo restores POLE #2 cleanly.
        assert!(app.undo());
        assert_eq!(app.layer_punchcard_summary()["POLE"].rejected, 0);

        // 4. `add_point` validates R12 layer & finite coords, and adds orthogonal origin=AddedByHuman, status=Verified.
        let bad_layer = app
            .handle_control_rpc(
                json!(503),
                "pcc.review",
                &json!({"add_point": {"layer": "BAD\n0\nEOF", "pos": [o.x, o.y, o.z]}}),
            )
            .unwrap();
        assert_eq!(bad_layer["error"]["code"], -32602);

        let add_ok = app
            .handle_control_rpc(
                json!(504),
                "pcc.review",
                &json!({"add_point": {"layer": "POLE", "pos": [o.x + 40.0, o.y + 5.0, o.z]}}),
            )
            .unwrap();
        assert_eq!(add_ok["result"]["layers"]["POLE"]["added_by_human"], 1);
        assert_eq!(add_ok["result"]["layers"]["POLE"]["verified"], 2);
        assert_eq!(add_ok["result"]["layers"]["POLE"]["total"], 3);

        // 5. Reject POLE #2, then verify:
        //    (a) DXF export excludes rejected POLE #2 while exporting POLE #1 + human-added POLE #3 as R12 POINTs.
        let pole2_id = feature_id_for_point("POLE", [o.x + 30.0, o.y + 5.0, o.z]);
        let _ = app
            .handle_control_rpc(
                json!(505),
                "pcc.review",
                &json!({"focus_id": pole2_id, "action": "reject"}),
            )
            .unwrap();
        let export_doc = PccApp::build_export_dxf_document(
            &app.cloud,
            &app.qa_queue,
            app.overlay_dxf.as_ref(),
            &app.drafted_polylines,
            &app.added_points,
            &app.feature_reviews,
        )
        .unwrap();
        let dxf_out = std::env::temp_dir().join(format!("pcc_punch_export_{}.dxf", std::process::id()));
        export_doc.write_dxf(&dxf_out).unwrap();
        let reloaded_dxf = DxfDocument::from_dxf_path(&dxf_out).unwrap();
        let exported_pole_ids: Vec<String> = reloaded_dxf
            .points
            .iter()
            .filter(|p| p.layer == "POLE")
            .map(|p| feature_id_for_point(&p.layer, p.pos))
            .collect();
        assert_eq!(exported_pole_ids.len(), 2);
        assert!(!exported_pole_ids.contains(&pole2_id));
        let _ = std::fs::remove_file(&dxf_out);

        //    (b) Non-`All` filter advance: under `Rejected` filter, `next` lands on POLE #2 and `accept` un-rejects it.
        app.qa_status_filter = QaStatusFilter::Rejected;
        let _ = app
            .handle_control_rpc(json!(506), "pcc.review", &json!({"action": "next"}))
            .unwrap();
        assert_eq!(app.active_feature_id.as_deref(), Some(pole2_id.as_str()));
        let _ = app
            .handle_control_rpc(json!(507), "pcc.review", &json!({"action": "accept"}))
            .unwrap();
        assert_eq!(app.layer_punchcard_summary()["POLE"].rejected, 0);
        assert_eq!(app.layer_punchcard_summary()["POLE"].verified, 3);

        //    (c) Workspace `.pcc.json` round-trip after DXF re-import preserves `feature_reviews` + `added_points`.
        let ws_path = std::env::temp_dir().join(format!("pcc_punch_ws_{}.pcc.json", std::process::id()));
        let ws_str = ws_path.to_string_lossy().to_string();
        assert_eq!(
            app.handle_control_rpc(json!(508), "pcc.save_workspace", &json!({"path": ws_str}))
                .unwrap()["result"]["saved"],
            true
        );
        let mut app2 = test_app(false);
        app2.overlay_dxf = app.overlay_dxf.clone(); // simulate fresh DXF re-import
        assert_eq!(
            app2.handle_control_rpc(json!(509), "pcc.load_workspace", &json!({"path": ws_str}))
                .unwrap()["result"]["loaded"],
            true
        );
        let sum2 = app2.layer_punchcard_summary();
        assert_eq!(sum2["POLE"].verified, 3);
        assert_eq!(sum2["POLE"].added_by_human, 1);
        assert_eq!(sum2["POLE"].unreviewed, 0);
        let _ = std::fs::remove_file(&ws_path);
    }

    #[test]
    fn undo_after_load_workspace_restores_consistent_state() {
        let mut app = test_app(false);
        let ws = WorkspaceState {
            version: 1,
            source_path: None,
            camera_target: [1.0, 2.0, 3.0],
            camera_distance: 40.0,
            camera_yaw: 0.25,
            camera_pitch: 0.4,
            class_mask: u32::MAX & !(1u32 << 5),
            show_grid: false,
            overlay_hidden_layers: BTreeSet::new(),
            qa_queue: QaQueue::default(),
            drafted_polylines: vec![DxfPolyline3d {
                layer: "CURB".into(),
                vertices: vec![[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
                closed: false,
            }],
            added_points: Vec::new(),
            feature_reviews: BTreeMap::new(),
        };
        app.apply_workspace_state(ws).unwrap();
        // Undo immediately after workspace load must be a no-op (never leaves mixed camera/draft state).
        assert!(!app.undo());
        assert_eq!(app.drafted_polylines.len(), 1);
        assert!(!app.show_grid);
    }

    #[test]
    fn expired_rpc_screenshot_clears_slot() {
        let mut app = test_app(false);
        let (tx, rx) = mpsc::channel();
        app.rpc_screenshot_reply = Some((
            json!(9),
            PathBuf::from("/tmp/pcc_expire_test.png"),
            Instant::now() - Duration::from_secs(12),
            tx,
        ));
        app.expire_stale_rpc_screenshot(Duration::from_secs(10));
        assert!(app.rpc_screenshot_reply.is_none());
        let resp = rx.try_recv().unwrap();
        assert_eq!(resp["error"]["code"], -32000);
    }

    #[test]
    fn control_server_rejects_http_oversize_and_bad_token_over_tcp() {
        use std::net::TcpStream;

        let listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0))).unwrap();
        let (port, _rx) = spawn_control_server_on_listener(
            listener,
            "secret-token-xyz".into(),
            CONTROL_PRE_AUTH_READ_TIMEOUT,
            || {},
        )
        .unwrap();

        let send_and_expect_closed = |payload: &[u8]| -> Value {
            let mut stream = TcpStream::connect(SocketAddr::from(([127, 0, 0, 1], port))).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            stream
                .set_write_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            let _ = stream.write_all(payload);
            let _ = stream.flush();

            let mut reader = BufReader::new(stream);
            let mut resp_line = String::new();
            let n = reader.read_line(&mut resp_line).unwrap();
            assert!(n > 0, "expected JSON-RPC error response line");

            // Server must close the connection immediately after the single reply
            // (EOF or RST if unread client bytes remained in the kernel recv buffer).
            let mut trailing = String::new();
            match reader.read_line(&mut trailing) {
                Ok(0) => {}
                Err(e) if e.kind() == std::io::ErrorKind::ConnectionReset => {}
                other => panic!("expected server to close socket after error reply, got {:?}", other),
            }

            serde_json::from_str(&resp_line).unwrap()
        };

        // 1. Cross-protocol HTTP POST must be rejected immediately with -32700 and closed.
        let http_resp = send_and_expect_closed(
            b"POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 4\r\n\r\n{}\r\n",
        );
        assert_eq!(http_resp["error"]["code"], -32700);

        // 2. Oversize 70 KiB payload without newline must hit the 64 KiB cap, return -32700, and close.
        let mut oversize = Vec::with_capacity(70 * 1024);
        oversize.extend_from_slice(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"pad\":\"");
        oversize.resize(70 * 1024, b'a');
        let oversize_resp = send_and_expect_closed(&oversize);
        assert_eq!(oversize_resp["error"]["code"], -32700);

        // 3. Valid JSON with wrong token must return -32001 Unauthorized and close.
        let bad_tok_resp = send_and_expect_closed(
            b"{\"jsonrpc\":\"2.0\",\"id\":7,\"token\":\"wrong\",\"method\":\"pcc.ping\",\"params\":{}}\n",
        );
        assert_eq!(bad_tok_resp["error"]["code"], -32001);
        assert_eq!(bad_tok_resp["id"], 7);
    }

    #[test]
    fn control_server_returns_busy_when_full_and_reclaims_slots_after_timeout() {
        use std::net::TcpStream;

        let listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0))).unwrap();
        // Use a short 150ms pre-auth read timeout so the test exercises real slot reclaim quickly.
        let (port, _rx) = spawn_control_server_on_listener(
            listener,
            "busy-test-tok".into(),
            Duration::from_millis(150),
            || {},
        )
        .unwrap();

        // Hold all MAX_CONTROL_CONNS slots open without sending data.
        let mut stalled = Vec::new();
        for _ in 0..MAX_CONTROL_CONNS {
            stalled.push(TcpStream::connect(SocketAddr::from(([127, 0, 0, 1], port))).unwrap());
        }
        // Brief pause so the accept thread acquires all 8 slots.
        std::thread::sleep(Duration::from_millis(40));

        // 9th connection must receive -32002 Server Busy immediately.
        let ninth = TcpStream::connect(SocketAddr::from(([127, 0, 0, 1], port))).unwrap();
        ninth.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let mut reader = BufReader::new(ninth);
        let mut line = String::new();
        let n = reader.read_line(&mut line).unwrap();
        assert!(n > 0);
        let busy_resp: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(busy_resp["error"]["code"], -32002);

        // Wait past the 150ms pre-auth read timeout so idle handlers exit and reclaim slots.
        std::thread::sleep(Duration::from_millis(250));
        drop(stalled);

        // New connection must now be accepted and reach auth (-32001, not -32002).
        let mut after = TcpStream::connect(SocketAddr::from(([127, 0, 0, 1], port))).unwrap();
        after.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        after
            .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"token\":\"bad\",\"method\":\"pcc.ping\"}\n")
            .unwrap();
        let mut reader2 = BufReader::new(after);
        let mut line2 = String::new();
        reader2.read_line(&mut line2).unwrap();
        let resp2: Value = serde_json::from_str(&line2).unwrap();
        assert_eq!(resp2["error"]["code"], -32001);
    }
}
