use crate::viewport::{compute_class_counts, default_color_mode_for_cloud};
use crate::{PccApp, INTERACTIVE_REFINE_DELAY};
use eframe::egui;
use pcc_core::{
    export_cloud_las_laz, export_geojson, export_scope_for_cloud, export_survey_csv,
    feature_id_for_point, feature_id_for_polyline, receipt_path_for_export, receipt_tile_inputs,
    validate_export_path,
    write_export_receipt_with_meta, CloudPointGpu, CsvCoordOrder, DxfDocument, DxfPoint3d,
    DxfPolyline3d, ExportReceiptMeta, FeatureReviewStatus, LoadStreamEvent, PointCloud, QaQueue,
    Receipt, SurveyExportFormat, TileRecord, DEFAULT_INCLUDE_POLYLINE_VERTICES,
};
use pcc_render::SliceBox;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub(crate) type AppendBatchResult = Vec<std::result::Result<PointCloud, (PathBuf, String)>>;
pub(crate) type StampedAppendResult = (u64, AppendBatchResult);

/// State for multi-tile composite loading, drag-and-drop queueing, and the tile list popover.
#[derive(Default)]
pub(crate) struct MultiTileState {
    pub(crate) cloud_generation: u64,
    pub(crate) records: Vec<TileRecord>,
    pub(crate) pending_append_paths: Vec<PathBuf>,
    pub(crate) pick_files_rx: Option<Receiver<Option<Vec<PathBuf>>>>,
    pub(crate) append_rx: Option<Receiver<StampedAppendResult>>,
    pub(crate) show_popover: bool,
}

impl MultiTileState {
    pub(crate) fn has_bg_work(&self) -> bool {
        self.pick_files_rx.is_some() || self.append_rx.is_some()
    }

    /// Advance the monotonic cloud generation and drop in-flight tile append workers
    /// so stale background results arriving after a cloud/session change are discarded.
    pub(crate) fn bump_generation(&mut self) {
        self.cloud_generation = self.cloud_generation.wrapping_add(1);
        self.pick_files_rx = None;
        self.append_rx = None;
    }

    /// Clear composite tile records and invalidate stale append workers while keeping
    /// `pending_append_paths` queued by a multi-file drop for the newly loaded cloud.
    pub(crate) fn clear_for_new_cloud(&mut self) {
        self.bump_generation();
        self.records.clear();
        self.show_popover = false;
    }

    pub(crate) fn reset(&mut self) {
        self.clear_for_new_cloud();
        self.pending_append_paths.clear();
    }
}

/// Validate a DXF export destination path: append missing `.dxf`, reject control characters,
/// mismatched extensions, and symlink targets.
pub(crate) fn validate_dxf_export_path(path: &Path) -> std::result::Result<PathBuf, String> {
    let raw = path.to_string_lossy();
    if raw.trim().is_empty() || raw.chars().any(|c| c.is_control()) {
        return Err("Invalid DXF export path".into());
    }
    let normalized = match path.extension().and_then(|e| e.to_str()) {
        None => path.with_extension("dxf"),
        Some(ext) if ext.eq_ignore_ascii_case("dxf") => path.to_path_buf(),
        Some(ext) => {
            return Err(format!(
                "Export path extension '.{}' does not match required '.dxf'",
                ext
            ));
        }
    };
    if let Ok(meta) = std::fs::symlink_metadata(&normalized) {
        if meta.file_type().is_symlink() {
            return Err("Refusing to export DXF through a symlink".into());
        }
        if meta.is_dir() {
            return Err("Export destination path is a directory".into());
        }
    }
    Ok(normalized)
}

pub(crate) struct InFlightLoad {
    pub(crate) started: Instant,
    pub(crate) cancel: Arc<AtomicBool>,
    pub(crate) rx: Receiver<LoadStreamEvent>,
    pub(crate) expected_points: u64,
    pub(crate) streamed_points: Vec<CloudPointGpu>,
    pub(crate) received_header: bool,
    pub(crate) lens_picked: bool,
    pub(crate) copc_node_count: Option<usize>,
}

impl PccApp {
    pub(crate) fn load_cloud_path(&mut self, path: PathBuf) {
        // Cancel any superseded in-flight decode so two clouds never decode in RAM at once.
        if let Some(prev) = self.loading.take() {
            prev.cancel.store(true, Ordering::Relaxed);
        }
        self.tiles.reset();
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

    pub(crate) fn handle_dropped_cloud_files(&mut self, dropped: &[eframe::egui::DroppedFile]) {
        let mut paths = Vec::new();
        for file in dropped {
            if let Some(path) = &file.path {
                paths.push(path.clone());
            }
        }
        if paths.is_empty() {
            return;
        }
        let first = paths.remove(0);
        self.load_cloud_path(first);
        if !paths.is_empty() {
            let queued_count = paths.len();
            self.tiles.pending_append_paths = paths;
            self.status_msg = format!(
                "{} (+{} tile(s) queued to append)",
                self.status_msg, queued_count
            );
        }
    }

    pub(crate) fn apply_load_result(
        &mut self,
        result: pcc_core::Result<PointCloud>,
        elapsed_ms: u128,
    ) {
        let was_startup = self.startup_load_pending;
        self.startup_load_pending = false;

        match result {
            Ok(c) => {
                self.tiles.clear_for_new_cloud();
                self.camera
                    .fit_bounds(c.bounds.min_local, c.bounds.max_local);
                self.color_mode = default_color_mode_for_cloud(&c);
                self.highlight_class = None;
                self.class_mask = u32::MAX;
                self.class_counts = compute_class_counts(&c.points);
                self.measure_points.clear();
                self.profile_measure.clear_for_new_cloud();
                self.draft_active.clear();
                self.drafted_polylines.clear();
                self.added_points.clear();
                self.feature_reviews.clear();
                self.active_feature_id = None;
                self.inline_edit.clear_active_tools();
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
                self.local_adapt.reset_for_new_cloud();
                self.overlay_dxf = None;
                self.overlay_hidden_layers.clear();
                self.pending_prior_artifacts = None;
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
                if !self.cloud.is_demo && self.cloud.source_path.is_some() {
                    self.check_prior_artifacts_for_open_cloud();
                }
                self.drain_pending_append_paths();
            }
            Err(err) => {
                self.queued_artifacts_for_cloud = None;
                self.tiles.pending_append_paths.clear();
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

    pub(crate) fn poll_background_load(&mut self) {
        self.poll_tile_append();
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
                    self.tiles.clear_for_new_cloud();
                    self.camera.fit_bounds(bounds.min_local, bounds.max_local);
                    self.highlight_class = None;
                    self.class_mask = u32::MAX;
                    self.class_counts = [0usize; 32];
                    self.measure_points.clear();
                    self.profile_measure.clear_for_new_cloud();
                    self.draft_active.clear();
                    self.drafted_polylines.clear();
                    self.added_points.clear();
                    self.feature_reviews.clear();
                    self.active_feature_id = None;
                    self.inline_edit.clear_active_tools();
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
                    self.local_adapt.reset_for_new_cloud();
                    self.overlay_dxf = None;
                    self.overlay_hidden_layers.clear();
                    self.pending_prior_artifacts = None;
                    self.pending_copilot_qa.clear();
                    self.exported_once = false;
                    self.pending_gpu_upload = None;
                    self.pending_gpu_chunks.clear();
                    self.pending_gpu_clear = true;
                    self.cloud = PointCloud {
                        id: pcc_core::next_cloud_id(),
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
                    let took_load = if let Some(load) = self.loading.take() {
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
                        self.check_prior_artifacts_for_open_cloud();
                        true
                    } else {
                        false
                    };
                    if took_load {
                        // Drain queued multi-drop appends strictly after `self.loading` is None.
                        self.drain_pending_append_paths();
                    }
                    return;
                }
                LoadStreamEvent::Error(err) => {
                    self.queued_artifacts_for_cloud = None;
                    if let Some(load) = self.loading.take() {
                        self.apply_load_result(Err(err), load.started.elapsed().as_millis());
                    }
                    return;
                }
            }
        }

        if disconnected {
            self.queued_artifacts_for_cloud = None;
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

    pub(crate) fn poll_background_export(&mut self) {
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

    pub(crate) fn open_file_dialog_async(&mut self) {
        if self.pick_file_rx.is_some() {
            return;
        }
        let rx = self.file_dialogs.open_dialog(
            crate::file_actions::WorkspaceDialogKind::OpenCloud,
            None,
            || {
                let (tx, rx) = mpsc::channel();
                std::thread::spawn(move || {
                    let picked = rfd::FileDialog::new()
                        .add_filter(
                            "Point Cloud (.laz, .las, .tzf, .ply, .e57)",
                            &[
                                "laz", "las", "tzf", "ply", "e57", "LAZ", "LAS", "TZF", "PLY",
                                "E57",
                            ],
                        )
                        .pick_file();
                    if tx.send(picked).is_err() {
                        // UI closed before dialog returned.
                    }
                });
                rx
            },
        );
        self.pick_file_rx = Some(rx);
        self.status_msg = "Opening file picker…".into();
    }

    pub(crate) fn open_batch_files_dialog_async(&mut self) {
        if self.pick_batch_files_rx.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.pick_batch_files_rx = Some(rx);
        std::thread::spawn(move || {
            let picked = rfd::FileDialog::new()
                .add_filter(
                    "Point Clouds (.laz, .las, .tzf, .ply, .e57)",
                    &[
                        "las", "laz", "tzf", "ply", "e57", "LAS", "LAZ", "TZF", "PLY", "E57",
                    ],
                )
                .pick_files();
            if tx.send(picked).is_err() {
                // UI closed before batch dialog returned.
            }
        });
    }

    pub(crate) fn export_dxf_dialog(&mut self) {
        self.export_survey_dialog(SurveyExportFormat::Dxf);
    }

    pub(crate) fn export_survey_dialog(&mut self, fmt: SurveyExportFormat) {
        if self.loading.is_some() {
            self.status_msg = "Wait for point cloud load to finish before exporting".into();
            return;
        }
        if self.export_rx.is_some() {
            self.status_msg = "Wait for current export to finish".into();
            return;
        }
        if self.save_file_rx.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.save_file_rx = Some(rx);
        self.status_msg = format!("Choose export .{} destination…", fmt.extension());
        let default_name = fmt.default_filename().to_string();
        let filter_name = fmt.filter_name().to_string();
        let ext = fmt.extension().to_string();
        std::thread::spawn(move || {
            let out_path = rfd::FileDialog::new()
                .set_file_name(&default_name)
                .add_filter(&filter_name, &[ext.as_str()])
                .save_file()
                .map(|p| (fmt, p));
            if tx.send(out_path).is_err() {
                // UI closed before save dialog returned.
            }
        });
    }

    pub(crate) fn draw_export_menu(&mut self, ui: &mut eframe::egui::Ui) {
        for fmt in [
            SurveyExportFormat::Dxf,
            SurveyExportFormat::Laz,
            SurveyExportFormat::Las,
            SurveyExportFormat::CsvPnezd,
            SurveyExportFormat::CsvPenzd,
            SurveyExportFormat::GeoJson,
        ] {
            if ui.button(fmt.label()).clicked() {
                self.export_survey_dialog(fmt);
                ui.close_menu();
            }
        }
    }

    pub(crate) fn build_export_dxf_document(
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_survey_export(
        fmt: SurveyExportFormat,
        out_path: &std::path::Path,
        cloud: &PointCloud,
        qa: &QaQueue,
        overlay: Option<&DxfDocument>,
        drafted: &[DxfPolyline3d],
        added_pts: &[DxfPoint3d],
        reviews: &BTreeMap<String, FeatureReviewStatus>,
        class_mask: u32,
        slice_bounds: Option<([f32; 3], [f32; 3])>,
        include_polyline_vertices: bool,
    ) -> Result<(usize, PathBuf, Receipt), String> {
        let mut receipt_meta = ExportReceiptMeta {
            format: Some(fmt),
            ..Default::default()
        };
        let count = match fmt {
            SurveyExportFormat::Dxf => {
                let doc = Self::build_export_dxf_document(
                    cloud, qa, overlay, drafted, added_pts, reviews,
                )?;
                doc.write_dxf(out_path)
                    .map_err(|e| format!("DXF export failed: {}", e))?;
                receipt_meta.export_scope = Some(if overlay.is_some() {
                    "overlay_dxf".into()
                } else {
                    "cloud_derived".into()
                });
                doc.polylines.len() + doc.points.len()
            }
            SurveyExportFormat::Laz | SurveyExportFormat::Las => {
                let exported = export_cloud_las_laz(cloud, out_path, class_mask, slice_bounds)
                    .map_err(|e| format!("LAS/LAZ export failed: {}", e))?;
                receipt_meta.exported_point_count = Some(exported);
                receipt_meta.export_scope =
                    Some(export_scope_for_cloud(class_mask, slice_bounds).into());
                receipt_meta.class_mask = (class_mask != u32::MAX).then_some(class_mask);
                exported
            }
            SurveyExportFormat::CsvPnezd | SurveyExportFormat::CsvPenzd => {
                let doc = Self::build_export_dxf_document(
                    cloud, qa, overlay, drafted, added_pts, reviews,
                )?;
                let order = if fmt == SurveyExportFormat::CsvPnezd {
                    CsvCoordOrder::Pnezd
                } else {
                    CsvCoordOrder::Penzd
                };
                receipt_meta.export_scope = Some(if overlay.is_some() {
                    "overlay_dxf".into()
                } else {
                    "cloud_derived".into()
                });
                export_survey_csv(&doc, out_path, order, include_polyline_vertices)
                    .map_err(|e| format!("CSV export failed: {}", e))?
            }
            SurveyExportFormat::GeoJson => {
                let doc = Self::build_export_dxf_document(
                    cloud, qa, overlay, drafted, added_pts, reviews,
                )?;
                receipt_meta.export_scope = Some(if overlay.is_some() {
                    "overlay_dxf".into()
                } else {
                    "cloud_derived".into()
                });
                export_geojson(&doc, &cloud.crs, out_path)
                    .map_err(|e| format!("GeoJSON export failed: {}", e))?
            }
        };
        let receipt_path = receipt_path_for_export(out_path);
        let receipt =
            write_export_receipt_with_meta(cloud, out_path, qa, &receipt_path, &receipt_meta)
                .map_err(|e| {
                    format!(
                        "Exported {}, but failed to write receipt.json: {}",
                        fmt.as_str(),
                        e
                    )
                })?;
        Ok((count, receipt_path, receipt))
    }

    #[allow(dead_code)]
    pub(crate) fn start_background_export(&mut self, out_path: PathBuf) {
        let out_path = match validate_dxf_export_path(&out_path) {
            Ok(p) => p,
            Err(msg) => {
                self.status_msg = format!("Export error: {}", msg);
                return;
            }
        };
        self.start_background_survey_export(SurveyExportFormat::Dxf, out_path, false, true, false);
    }

    /// Append `fmt.extension()` when a save-dialog path has no extension, then always
    /// enforce `validate_export_path` (rejects mismatches, control chars, and symlinks).
    pub(crate) fn prepare_dialog_export_path(
        fmt: SurveyExportFormat,
        out_path: PathBuf,
    ) -> Result<PathBuf, String> {
        let is_blank = out_path.to_string_lossy().trim().is_empty();
        let candidate =
            if !is_blank && out_path.file_name().is_some() && out_path.extension().is_none() {
                let mut s = out_path.into_os_string();
                s.push(".");
                s.push(fmt.extension());
                PathBuf::from(s)
            } else {
                out_path
            };
        validate_export_path(&candidate, fmt).map_err(|e| format!("Export path rejected: {}", e))
    }

    pub(crate) fn start_background_survey_export(
        &mut self,
        fmt: SurveyExportFormat,
        out_path: PathBuf,
        apply_slice: bool,
        apply_class_mask: bool,
        include_polyline_vertices: bool,
    ) {
        let out_path = match Self::prepare_dialog_export_path(fmt, out_path) {
            Ok(p) => p,
            Err(err) => {
                self.status_msg = err;
                return;
            }
        };
        let cloud = self.cloud.clone();
        let qa = self.qa_queue.clone();
        let overlay = self.overlay_dxf.clone();
        let drafted = self.drafted_polylines.clone();
        let added_pts = self.added_points.clone();
        let reviews = self.feature_reviews.clone();
        let input_tiles = if self.tiles.records.len() > 1 {
            receipt_tile_inputs(&self.tiles.records)
        } else {
            Vec::new()
        };
        let _ = &input_tiles;
        let class_mask = if apply_class_mask {
            self.class_mask
        } else {
            u32::MAX
        };
        let slice_bounds =
            (apply_slice && self.slice.enabled).then_some((self.slice.min, self.slice.max));
        let (tx, rx) = mpsc::channel();
        self.status_msg = format!(
            "Exporting {} ({}) on background worker…",
            out_path.display(),
            fmt.as_str()
        );
        self.export_rx = Some(rx);

        std::thread::spawn(move || {
            let res = Self::execute_survey_export(
                fmt,
                &out_path,
                &cloud,
                &qa,
                overlay.as_ref(),
                &drafted,
                &added_pts,
                &reviews,
                class_mask,
                slice_bounds,
                include_polyline_vertices,
            )
            .map(|(count, receipt_path, _)| {
                let unit = match fmt {
                    SurveyExportFormat::Laz | SurveyExportFormat::Las => "pts",
                    SurveyExportFormat::CsvPnezd | SurveyExportFormat::CsvPenzd => "rows",
                    SurveyExportFormat::GeoJson => "features",
                    SurveyExportFormat::Dxf => "entities",
                };
                format!(
                    "Exported {} ({} {}) + {}",
                    out_path.display(),
                    count,
                    unit,
                    receipt_path
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                )
            });
            if tx.send(res).is_err() {
                // UI closed before background export finished.
            }
        });
    }

    pub(crate) fn poll_file_dialogs(&mut self) {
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
            Some(Ok(opt_entry)) => {
                self.save_file_rx = None;
                if let Some((fmt, path)) = opt_entry {
                    self.start_background_survey_export(
                        fmt,
                        path,
                        self.slice.enabled,
                        true,
                        DEFAULT_INCLUDE_POLYLINE_VERTICES,
                    );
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

    /// Idle-friendly repainting: keep polling only when background workers or screenshot
    /// capture are active; otherwise sleep at 0% GPU until the next user event.
    pub(crate) fn schedule_idle_repaint(&self, ctx: &egui::Context) {
        let has_bg_work = self.loading.is_some()
            || self.tiles.has_bg_work()
            || self.export_rx.is_some()
            || self.pick_file_rx.is_some()
            || self.save_file_rx.is_some()
            || self.file_dialogs.has_bg_work()
            || self.profile_inflight.is_some()
            || self.copilot_rx.is_some()
            || self.narrow_ai_rx.is_some()
            || self.native_ai.pick_model_dir_rx.is_some()
            || self.x9_scanner.has_bg_work()
            || self.narrow_ai_health_rx.is_some()
            || self.local_adapt.in_flight.is_some()
            || self.local_adapt.adapters_rx.is_some()
            || self.local_adapt.starting_engine_since.is_some()
            || self.cloud_otp_rx.is_some()
            || self.batch_rx.is_some()
            || self.pick_batch_files_rx.is_some()
            || self.agent_toast.is_some()
            || self.external_agent_activity.is_some()
            || self.rpc_screenshot_reply.is_some()
            || self.screenshot_out.is_some();
        if has_bg_work {
            ctx.request_repaint_after(Duration::from_millis(16));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;
    use pcc_core::QaStatus;
    use pcc_render::ColorMode;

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
        assert!(app.status_msg.contains("current export"));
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
    fn queued_inventory_run_cleared_when_cloud_load_fails() {
        let mut app = test_app(false);
        let path = PathBuf::from("/tmp/pcc_missing_queued_cloud.laz");
        app.queued_artifacts_for_cloud = Some((
            path.clone(),
            Some("deadbeef".into()),
            pcc_core::ExtractionArtifacts {
                job_id: "local-reload".into(),
                workflow: pcc_core::NarrowAiWorkflow::Corridor,
                is_local: true,
                endpoint: String::new(),
                source_path: path,
                dxf_path: None,
                qa_json_path: None,
                receipt_path: None,
                asprs_grid_path: None,
                gpkg_path: None,
                csv_path: None,
                message: "Prior".into(),
            },
        ));

        app.apply_load_result(
            Err(pcc_core::PccError::InvalidData("missing file".into())),
            2,
        );
        assert!(app.queued_artifacts_for_cloud.is_none());
        assert!(app.status_msg.contains("Load error"));
    }

    #[test]
    fn single_load_resets_tile_records_and_validate_dxf_path_normalizes() {
        let mut app = test_app(false);
        app.tiles.records.push(TileRecord {
            id: 0,
            name: "old_tile".into(),
            source_path: None,
            input_sha256: Some("abc".into()),
            point_range: 0..10,
            bounds_local: ([0.0; 3], [1.0; 3]),
            visible: true,
        });
        app.tiles.show_popover = true;

        app.apply_load_result(Ok(PointCloud::demo_corridor()), 4);
        assert!(app.tiles.records.is_empty());
        assert!(!app.tiles.show_popover);

        let appended_ext = validate_dxf_export_path(Path::new("/tmp/pcc_out_no_ext")).unwrap();
        assert_eq!(appended_ext, PathBuf::from("/tmp/pcc_out_no_ext.dxf"));
        assert!(validate_dxf_export_path(Path::new("/tmp/pcc_wrong.txt")).is_err());
        assert!(validate_dxf_export_path(Path::new("/tmp/bad\nname.dxf")).is_err());
    }

    #[test]
    fn multi_file_drop_queues_remaining_tiles_after_first() {
        let mut app = test_app(false);
        let d1 = eframe::egui::DroppedFile {
            path: Some(PathBuf::from("/tmp/pcc_nonexistent_drop_1.laz")),
            ..Default::default()
        };
        let d2 = eframe::egui::DroppedFile {
            path: Some(PathBuf::from("/tmp/pcc_nonexistent_drop_2.laz")),
            ..Default::default()
        };
        let d3 = eframe::egui::DroppedFile {
            path: Some(PathBuf::from("/tmp/pcc_nonexistent_drop_3.laz")),
            ..Default::default()
        };
        app.handle_dropped_cloud_files(&[d1, d2, d3]);
        assert_eq!(app.tiles.pending_append_paths.len(), 2);
        assert_eq!(
            app.tiles.pending_append_paths[0],
            PathBuf::from("/tmp/pcc_nonexistent_drop_2.laz")
        );
        assert_eq!(
            app.tiles.pending_append_paths[1],
            PathBuf::from("/tmp/pcc_nonexistent_drop_3.laz")
        );
        // Cancel background worker cleanly so test leaves no dangling work.
        if let Some(load) = app.loading.take() {
            load.cancel.store(true, Ordering::Relaxed);
        }
    }

    #[test]
    fn multi_drop_non_streaming_first_file_appends_queued_tiles_and_rejects_symlink() {
        let dir = std::env::temp_dir().join(format!("pcc_drop_nonstream_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        let write_ply = |path: &Path, ox: f64, count: usize| {
            let mut s = format!(
                "ply\nformat ascii 1.0\nelement vertex {}\nproperty double x\nproperty double y\nproperty double z\nend_header\n",
                count
            );
            for i in 0..count {
                s.push_str(&format!("{:.4} 4500000.0 650.0\n", ox + i as f64));
            }
            std::fs::write(path, s).expect("write ply");
        };

        let first = dir.join("first.ply");
        let tile_b = dir.join("tile_b.ply");
        let bad_ext = dir.join("notes.txt");
        write_ply(&first, 500_000.0, 5);
        write_ply(&tile_b, 500_100.0, 7);
        std::fs::write(&bad_ext, "not a cloud").expect("write txt");

        let mut dropped = vec![
            eframe::egui::DroppedFile {
                path: Some(first.clone()),
                ..Default::default()
            },
            eframe::egui::DroppedFile {
                path: Some(bad_ext),
                ..Default::default()
            },
        ];
        #[cfg(unix)]
        {
            let sym = dir.join("sym_tile.ply");
            std::os::unix::fs::symlink(&tile_b, &sym).expect("symlink");
            dropped.push(eframe::egui::DroppedFile {
                path: Some(sym),
                ..Default::default()
            });
        }
        dropped.push(eframe::egui::DroppedFile {
            path: Some(tile_b.clone()),
            ..Default::default()
        });

        let mut app = test_app(false);
        app.handle_dropped_cloud_files(&dropped);
        if let Some(load) = app.loading.take() {
            load.cancel.store(true, Ordering::Relaxed);
        }

        // Simulate non-streaming completion of the first cloud.
        let first_cloud = PointCloud::from_las_path(&first).expect("load first");
        app.apply_load_result(Ok(first_cloud), 2);
        assert!(app.tiles.pending_append_paths.is_empty());
        assert!(app.tiles.append_rx.is_some());
        assert!(
            app.status_msg.contains("Skipped"),
            "expected invalid queued tile warning, got: {}",
            app.status_msg
        );
        #[cfg(unix)]
        assert!(
            app.status_msg.contains("symlink"),
            "expected symlink rejection warning, got: {}",
            app.status_msg
        );

        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        while app.tiles.append_rx.is_some() && Instant::now() < deadline {
            app.poll_tile_append();
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(app.tiles.append_rx.is_none());
        assert_eq!(app.tiles.records.len(), 2);
        assert_eq!(app.cloud.points.len(), 12);
        assert_eq!(app.tiles.records[0].name, "first.ply");
        assert_eq!(app.tiles.records[1].name, "tile_b.ply");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn multi_drop_streaming_first_file_appends_queued_tiles() {
        let dir = std::env::temp_dir().join(format!("pcc_drop_stream_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        let write_ply = |path: &Path, ox: f64, count: usize| {
            let mut s = format!(
                "ply\nformat ascii 1.0\nelement vertex {}\nproperty double x\nproperty double y\nproperty double z\nend_header\n",
                count
            );
            for i in 0..count {
                s.push_str(&format!("{:.4} 4500000.0 650.0\n", ox + i as f64));
            }
            std::fs::write(path, s).expect("write ply");
        };

        let first = dir.join("stream_first.ply");
        let second = dir.join("stream_second.ply");
        write_ply(&first, 500_000.0, 5);
        write_ply(&second, 500_100.0, 7);

        let first_cloud = PointCloud::from_las_path(&first).expect("load first");
        let first_sha = first_cloud.input_sha256.clone().unwrap_or_default();

        let mut app = test_app(false);
        let (tx, rx) = mpsc::channel();
        app.loading = Some(InFlightLoad {
            started: Instant::now(),
            cancel: Arc::new(AtomicBool::new(false)),
            rx,
            expected_points: first_cloud.points.len() as u64,
            streamed_points: Vec::new(),
            received_header: false,
            lens_picked: false,
            copc_node_count: None,
        });
        app.tiles.pending_append_paths = vec![second.clone()];

        tx.send(LoadStreamEvent::Header {
            source_path: first.clone(),
            name: "stream_first.ply".into(),
            expected_points: first_cloud.points.len() as u64,
            origin_world: first_cloud.origin_world,
            bounds: first_cloud.bounds.clone(),
            crs: first_cloud.crs.clone(),
            copc_node_count: None,
        })
        .expect("send header");
        tx.send(LoadStreamEvent::Chunk {
            points: (*first_cloud.points).clone(),
            has_rgb: first_cloud.has_rgb,
            has_classifications: first_cloud.has_classifications,
        })
        .expect("send chunk");
        tx.send(LoadStreamEvent::Finished {
            input_sha256: first_sha,
            bounds: first_cloud.bounds,
            has_rgb: first_cloud.has_rgb,
            has_classifications: first_cloud.has_classifications,
        })
        .expect("send finished");

        app.poll_background_load();
        assert!(app.loading.is_none());
        assert!(app.tiles.pending_append_paths.is_empty());
        assert!(app.tiles.append_rx.is_some());

        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        while app.tiles.append_rx.is_some() && Instant::now() < deadline {
            app.poll_tile_append();
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(app.tiles.append_rx.is_none());
        assert_eq!(app.tiles.records.len(), 2);
        assert_eq!(app.cloud.points.len(), 12);
        assert_eq!(app.tiles.records[0].name, "stream_first.ply");
        assert_eq!(app.tiles.records[1].name, "stream_second.ply");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_dialog_appends_missing_extension_and_validates_symlinks() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir =
            std::env::temp_dir().join(format!("pcc_save_dialog_{}_{}", std::process::id(), nanos));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Extensionless paths get fmt.extension() appended for every format.
        for (fmt, expected_name) in [
            (SurveyExportFormat::Laz, "out.laz"),
            (SurveyExportFormat::Las, "out.las"),
            (SurveyExportFormat::CsvPnezd, "out.csv"),
            (SurveyExportFormat::CsvPenzd, "out.csv"),
            (SurveyExportFormat::GeoJson, "out.geojson"),
            (SurveyExportFormat::Dxf, "out.dxf"),
        ] {
            let resolved =
                PccApp::prepare_dialog_export_path(fmt, dir.join("out")).expect("append ext");
            assert_eq!(resolved, dir.join(expected_name));
        }

        // 2. Feeding an extensionless path through save_file_rx writes <path>.laz + receipt.
        let mut app = test_app(false);
        app.cloud = PointCloud::demo_corridor();
        let (tx, rx) = mpsc::channel();
        app.save_file_rx = Some(rx);
        let bare_path = dir.join("dialog_export");
        tx.send(Some((SurveyExportFormat::Laz, bare_path.clone())))
            .unwrap();
        app.poll_file_dialogs();
        assert!(app.export_rx.is_some());
        for _ in 0..200 {
            app.poll_background_export();
            if app.export_rx.is_none() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(app.export_rx.is_none());
        let expected_laz = dir.join("dialog_export.laz");
        assert!(expected_laz.is_file());
        assert!(receipt_path_for_export(&expected_laz).is_file());

        // 3. Mismatched extension is rejected before spawning a worker.
        let bad_ext = dir.join("wrong.csv");
        let (tx, rx) = mpsc::channel();
        app.save_file_rx = Some(rx);
        tx.send(Some((SurveyExportFormat::Laz, bad_ext.clone())))
            .unwrap();
        app.poll_file_dialogs();
        assert!(app.export_rx.is_none());
        assert!(app.status_msg.contains("Export path rejected"));
        assert!(!bad_ext.exists());

        // 4. Symlink target path is rejected without modifying the destination file.
        #[cfg(unix)]
        {
            let real_target = dir.join("real.laz");
            std::fs::write(&real_target, b"untouched").unwrap();
            let link_path = dir.join("link.laz");
            std::os::unix::fs::symlink(&real_target, &link_path).unwrap();

            assert!(
                PccApp::prepare_dialog_export_path(SurveyExportFormat::Laz, link_path.clone())
                    .is_err()
            );

            let (tx, rx) = mpsc::channel();
            app.save_file_rx = Some(rx);
            tx.send(Some((SurveyExportFormat::Laz, link_path))).unwrap();
            app.poll_file_dialogs();
            assert!(app.export_rx.is_none());
            assert!(app.status_msg.contains("symlink"));
            assert_eq!(std::fs::read(&real_target).unwrap(), b"untouched");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
