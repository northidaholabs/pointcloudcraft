use crate::PccApp;
use eframe::egui;
use pcc_core::DxfDocument;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, TryRecvError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DroppedFileKind {
    PointCloud,
    DxfOverlay,
    Workspace,
    Unsupported,
}

#[derive(Default)]
pub(crate) struct FileDialogState {
    pub(crate) save_workspace_rx: Option<Receiver<Option<PathBuf>>>,
    pub(crate) load_workspace_rx: Option<Receiver<Option<PathBuf>>>,
    pub(crate) open_dxf_rx: Option<Receiver<Option<PathBuf>>>,
}

impl FileDialogState {
    pub(crate) fn has_bg_work(&self) -> bool {
        self.save_workspace_rx.is_some()
            || self.load_workspace_rx.is_some()
            || self.open_dxf_rx.is_some()
    }
}

/// Classify a dropped or picked path without touching the filesystem.
///
/// Handles `.pcc.json` (case-insensitive) as `Workspace`, `.dxf` as `DxfOverlay`,
/// and `.las`, `.laz`, `.ply`, `.tzf`, `.e57` as `PointCloud`. Plain `.json` and
/// all other extensions are classified as `Unsupported`.
pub(crate) fn classify_dropped_path(path: &Path) -> DroppedFileKind {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return DroppedFileKind::Unsupported;
    };
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".pcc.json") {
        return DroppedFileKind::Workspace;
    }
    match path
        .extension()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("dxf") => DroppedFileKind::DxfOverlay,
        Some("las" | "laz" | "ply" | "tzf" | "e57") => DroppedFileKind::PointCloud,
        _ => DroppedFileKind::Unsupported,
    }
}

fn ensure_workspace_extension(path: PathBuf) -> PathBuf {
    let lower = path.to_string_lossy().to_ascii_lowercase();
    if lower.ends_with(".pcc.json") {
        path
    } else if lower.ends_with(".json") {
        path.with_extension("pcc.json")
    } else {
        let mut os = path.into_os_string();
        os.push(".pcc.json");
        PathBuf::from(os)
    }
}

fn default_workspace_filename(cloud_name: &str) -> String {
    let trimmed = cloud_name.trim();
    let lower = trimmed.to_ascii_lowercase();
    let stem = [".laz", ".las", ".ply", ".tzf", ".e57"]
        .iter()
        .find_map(|ext| {
            lower
                .ends_with(ext)
                .then(|| &trimmed[..trimmed.len().saturating_sub(ext.len())])
        })
        .unwrap_or(trimmed);
    let sanitized: String = stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let base = sanitized.trim_matches('_');
    if base.is_empty() {
        "workspace.pcc.json".to_string()
    } else {
        format!("{base}.pcc.json")
    }
}

fn validate_dxf_overlay_path(path: &Path) -> Result<(), String> {
    let s = path.to_string_lossy();
    if s.trim().is_empty() || s.chars().any(|c| c.is_control()) {
        return Err("Invalid DXF overlay path".into());
    }
    if let Ok(meta) = std::fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err("Refusing to load DXF overlay through a symlink".into());
        }
    }
    Ok(())
}

fn mod_label() -> &'static str {
    if cfg!(target_os = "macos") {
        "Cmd"
    } else {
        "Ctrl"
    }
}

impl PccApp {
    pub(crate) fn draw_file_menu(&mut self, ui: &mut egui::Ui) {
        let m = mod_label();
        ui.menu_button("File", |ui| {
            if ui
                .button(format!("Open Cloud… ({m}+O)"))
                .on_hover_text("Open a .laz, .las, .tzf, or .ply point cloud")
                .clicked()
            {
                self.open_file_dialog_async();
                ui.close_menu();
            }
            if ui
                .button("Open DXF Overlay…")
                .on_hover_text("Load an R12 3D .dxf vector overlay over the active cloud")
                .clicked()
            {
                self.open_dxf_overlay_dialog_async();
                ui.close_menu();
            }
            ui.separator();
            if ui
                .button(format!("Save Workspace… ({m}+S)"))
                .on_hover_text("Save camera, QA decisions, and drafts to a .pcc.json workspace")
                .clicked()
            {
                self.save_workspace_dialog_async();
                ui.close_menu();
            }
            if ui
                .button("Load Workspace…")
                .on_hover_text("Restore a saved .pcc.json workspace for the active cloud")
                .clicked()
            {
                self.load_workspace_dialog_async();
                ui.close_menu();
            }
            ui.separator();
            if ui
                .button("Export DXF…")
                .on_hover_text("Export verified linework and QA receipt to AutoCAD 3D .dxf")
                .clicked()
            {
                self.export_dxf_dialog();
                ui.close_menu();
            }
        });
    }

    pub(crate) fn handle_file_shortcuts(&mut self, ctx: &egui::Context) {
        if self.show_palette || ctx.wants_keyboard_input() {
            return;
        }
        let (save_ws, open_cloud) = ctx.input(|i| {
            let cmd = i.modifiers.command && !i.modifiers.shift && !i.modifiers.alt;
            (
                cmd && i.key_pressed(egui::Key::S),
                cmd && i.key_pressed(egui::Key::O),
            )
        });
        if save_ws {
            self.save_workspace_dialog_async();
        } else if open_cloud {
            self.open_file_dialog_async();
        }
    }

    pub(crate) fn handle_dropped_files(&mut self, dropped: &[egui::DroppedFile]) {
        if let Some(file) = dropped.first() {
            if let Some(path) = &file.path {
                self.route_dropped_file(path.clone());
            }
        }
    }

    pub(crate) fn load_dxf_overlay_from_path(&mut self, path: &Path) -> Result<usize, String> {
        validate_dxf_overlay_path(path)?;
        let doc = DxfDocument::from_dxf_path(path)
            .map_err(|e| format!("Failed to load DXF overlay: {e}"))?;
        let poly_count = doc.polylines.len();
        let point_count = doc.points.len();
        let total = poly_count + point_count;
        self.overlay_dxf = Some(doc);
        self.overlay_hidden_layers.clear();
        self.active_feature_id = None;
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.refresh_lines();
        let label = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("overlay.dxf");
        self.status_msg =
            format!("Loaded DXF overlay {label} ({poly_count} polylines, {point_count} points)");
        Ok(total)
    }

    pub(crate) fn route_dropped_file(&mut self, path: PathBuf) {
        match classify_dropped_path(&path) {
            DroppedFileKind::PointCloud => self.load_cloud_path(path),
            DroppedFileKind::DxfOverlay => {
                if let Err(err) = self.load_dxf_overlay_from_path(&path) {
                    self.status_msg = err;
                }
            }
            DroppedFileKind::Workspace => {
                let label = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("workspace.pcc.json")
                    .to_string();
                match self.load_workspace_from_path(&path) {
                    Ok(ws) => {
                        self.status_msg = format!(
                            "Loaded workspace {label} ({} QA flags, {} drafted polylines)",
                            ws.qa_queue.flags.len(),
                            ws.drafted_polylines.len()
                        );
                    }
                    Err(err) => {
                        self.status_msg = format!("Workspace load error: {err}");
                    }
                }
            }
            DroppedFileKind::Unsupported => {
                let label = path.file_name().and_then(|s| s.to_str()).unwrap_or("file");
                self.status_msg = format!(
                    "Unsupported file type: {label} (expected .las, .laz, .ply, .tzf, .e57, .dxf, or .pcc.json)"
                );
            }
        }
    }

    pub(crate) fn save_workspace_dialog_async(&mut self) {
        if self.file_dialogs.save_workspace_rx.is_some() {
            return;
        }
        let default_name = default_workspace_filename(&self.cloud.name);
        let (tx, rx) = mpsc::channel();
        self.file_dialogs.save_workspace_rx = Some(rx);
        self.status_msg = "Choose workspace .pcc.json destination…".into();
        std::thread::spawn(move || {
            let picked = rfd::FileDialog::new()
                .set_file_name(&default_name)
                .add_filter("PointCloudCraft Workspace (.pcc.json)", &["json"])
                .save_file();
            if tx.send(picked).is_err() {
                // UI closed before save workspace dialog returned.
            }
        });
    }

    pub(crate) fn load_workspace_dialog_async(&mut self) {
        if self.file_dialogs.load_workspace_rx.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.file_dialogs.load_workspace_rx = Some(rx);
        self.status_msg = "Opening workspace picker…".into();
        std::thread::spawn(move || {
            let picked = rfd::FileDialog::new()
                .add_filter("PointCloudCraft Workspace (.pcc.json)", &["json"])
                .pick_file();
            if tx.send(picked).is_err() {
                // UI closed before load workspace dialog returned.
            }
        });
    }

    pub(crate) fn open_dxf_overlay_dialog_async(&mut self) {
        if self.file_dialogs.open_dxf_rx.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.file_dialogs.open_dxf_rx = Some(rx);
        self.status_msg = "Opening DXF overlay picker…".into();
        std::thread::spawn(move || {
            let picked = rfd::FileDialog::new()
                .add_filter("AutoCAD 3D DXF (.dxf)", &["dxf", "DXF"])
                .pick_file();
            if tx.send(picked).is_err() {
                // UI closed before DXF picker returned.
            }
        });
    }

    pub(crate) fn poll_workspace_and_dxf_dialogs(&mut self) {
        match self
            .file_dialogs
            .save_workspace_rx
            .as_ref()
            .map(Receiver::try_recv)
        {
            Some(Ok(opt_path)) => {
                self.file_dialogs.save_workspace_rx = None;
                if let Some(raw_path) = opt_path {
                    let target = ensure_workspace_extension(raw_path);
                    match self.save_workspace_to_path(&target) {
                        Ok(()) => {
                            let label = target
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or("workspace.pcc.json");
                            self.status_msg = format!("Saved workspace {label}");
                        }
                        Err(err) => {
                            self.status_msg = format!("Workspace save error: {err}");
                        }
                    }
                } else {
                    self.status_msg = "Workspace save cancelled".into();
                }
            }
            Some(Err(TryRecvError::Disconnected)) => {
                self.file_dialogs.save_workspace_rx = None;
                self.status_msg = "Workspace save dialog closed unexpectedly".into();
            }
            _ => {}
        }

        match self
            .file_dialogs
            .load_workspace_rx
            .as_ref()
            .map(Receiver::try_recv)
        {
            Some(Ok(opt_path)) => {
                self.file_dialogs.load_workspace_rx = None;
                if let Some(path) = opt_path {
                    let label = path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("workspace.pcc.json")
                        .to_string();
                    match self.load_workspace_from_path(&path) {
                        Ok(ws) => {
                            self.status_msg = format!(
                                "Loaded workspace {label} ({} QA flags, {} drafted polylines)",
                                ws.qa_queue.flags.len(),
                                ws.drafted_polylines.len()
                            );
                        }
                        Err(err) => {
                            self.status_msg = format!("Workspace load error: {err}");
                        }
                    }
                } else {
                    self.status_msg = "Workspace load cancelled".into();
                }
            }
            Some(Err(TryRecvError::Disconnected)) => {
                self.file_dialogs.load_workspace_rx = None;
                self.status_msg = "Workspace load dialog closed unexpectedly".into();
            }
            _ => {}
        }

        match self
            .file_dialogs
            .open_dxf_rx
            .as_ref()
            .map(Receiver::try_recv)
        {
            Some(Ok(opt_path)) => {
                self.file_dialogs.open_dxf_rx = None;
                if let Some(path) = opt_path {
                    if let Err(err) = self.load_dxf_overlay_from_path(&path) {
                        self.status_msg = err;
                    }
                } else {
                    self.status_msg = "DXF overlay open cancelled".into();
                }
            }
            Some(Err(TryRecvError::Disconnected)) => {
                self.file_dialogs.open_dxf_rx = None;
                self.status_msg = "DXF overlay picker closed unexpectedly".into();
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;
    use pcc_core::{DxfPolyline3d, QaStatus};
    use std::sync::atomic::{AtomicU64, Ordering};

    fn unique_temp_path(name: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "pcc_file_actions_{}_{}_{}",
            std::process::id(),
            n,
            name
        ))
    }

    #[test]
    fn classify_dropped_path_handles_supported_and_rejects_others() {
        let clouds = [
            "scan.las",
            "scan.LAS",
            "corridor.laz",
            "Corridor.LAZ",
            "mesh.ply",
            "cloud.PLY",
            "station.tzf",
            "STATION.TZF",
            "site.e57",
            "Site.E57",
            "/data/sub/cloud.LaZ",
        ];
        for p in clouds {
            assert_eq!(
                classify_dropped_path(Path::new(p)),
                DroppedFileKind::PointCloud,
                "expected PointCloud for {p}"
            );
        }

        for p in ["overlay.dxf", "OVERLAY.DXF", "/tmp/linework.Dxf"] {
            assert_eq!(
                classify_dropped_path(Path::new(p)),
                DroppedFileKind::DxfOverlay,
                "expected DxfOverlay for {p}"
            );
        }

        for p in ["job.pcc.json", "JOB.PCC.JSON", "/tmp/My.Project.Pcc.Json"] {
            assert_eq!(
                classify_dropped_path(Path::new(p)),
                DroppedFileKind::Workspace,
                "expected Workspace for {p}"
            );
        }

        for p in [
            "notes.txt",
            "data.foo",
            "plain.json",
            "pcc.json",
            "README",
            ".dxf",
            "",
        ] {
            assert_eq!(
                classify_dropped_path(Path::new(p)),
                DroppedFileKind::Unsupported,
                "expected Unsupported for {p}"
            );
        }
    }

    #[test]
    fn ensure_workspace_extension_normalizes_suffix() {
        assert_eq!(
            ensure_workspace_extension(PathBuf::from("/tmp/my_ws")),
            PathBuf::from("/tmp/my_ws.pcc.json")
        );
        assert_eq!(
            ensure_workspace_extension(PathBuf::from("/tmp/my_ws.pcc.json")),
            PathBuf::from("/tmp/my_ws.pcc.json")
        );
        assert_eq!(
            ensure_workspace_extension(PathBuf::from("/tmp/MY_WS.PCC.JSON")),
            PathBuf::from("/tmp/MY_WS.PCC.JSON")
        );
        assert_eq!(
            ensure_workspace_extension(PathBuf::from("/tmp/my_ws.json")),
            PathBuf::from("/tmp/my_ws.pcc.json")
        );
    }

    #[test]
    fn default_workspace_filename_strips_cloud_extension() {
        assert_eq!(
            default_workspace_filename("demo_corridor.laz"),
            "demo_corridor.pcc.json"
        );
        assert_eq!(default_workspace_filename("Site A.E57"), "Site_A.pcc.json");
        assert_eq!(default_workspace_filename("   "), "workspace.pcc.json");
    }

    #[test]
    fn dropping_unsupported_file_preserves_cloud_overlay_and_qa() {
        let mut app = test_app(false);
        let orig_name = app.cloud.name.clone();
        let orig_pts = app.cloud.points.len();
        let mut ov = DxfDocument::default();
        ov.add_point("POLE", [1.0, 2.0, 3.0]).unwrap();
        app.overlay_dxf = Some(ov);
        app.set_active_qa_status_with_undo(QaStatus::Accepted);
        let orig_counts = app.qa_queue.counts();
        let orig_undo = app.undo_stack.len();

        for bad in ["notes.txt", "data.foo", "plain.json"] {
            app.route_dropped_file(PathBuf::from(bad));
            assert!(
                app.status_msg.contains("Unsupported file type"),
                "unexpected status for {bad}: {}",
                app.status_msg
            );
            assert_eq!(app.cloud.name, orig_name);
            assert_eq!(app.cloud.points.len(), orig_pts);
            assert_eq!(app.overlay_dxf.as_ref().unwrap().points.len(), 1);
            assert_eq!(app.qa_queue.counts(), orig_counts);
            assert_eq!(app.undo_stack.len(), orig_undo);
        }
    }

    #[test]
    fn dropping_dxf_loads_overlay_without_wiping_cloud_or_qa() {
        let mut app = test_app(false);
        let orig_name = app.cloud.name.clone();
        let orig_pts = app.cloud.points.len();
        let o = app.cloud.origin_world;
        app.set_active_qa_status_with_undo(QaStatus::Accepted);
        let orig_counts = app.qa_queue.counts();
        assert_eq!(app.undo_stack.len(), 1);

        let dxf_path = unique_temp_path("overlay.dxf");
        let mut doc = DxfDocument::default();
        doc.add_polyline("CURB", vec![[o.x, o.y, o.z], [o.x + 10.0, o.y, o.z]], false)
            .unwrap();
        doc.add_point("POLE", [o.x + 5.0, o.y + 2.0, o.z]).unwrap();
        doc.write_dxf(&dxf_path).unwrap();

        app.route_dropped_file(dxf_path.clone());
        assert_eq!(app.cloud.name, orig_name);
        assert_eq!(app.cloud.points.len(), orig_pts);
        assert_eq!(app.qa_queue.counts(), orig_counts);
        let loaded = app.overlay_dxf.as_ref().unwrap();
        assert_eq!(loaded.polylines.len(), 1);
        assert_eq!(loaded.points.len(), 1);
        assert!(app.undo_stack.is_empty());
        assert!(app.redo_stack.is_empty());
        assert!(app.status_msg.contains("Loaded DXF overlay"));
        drop(std::fs::remove_file(&dxf_path));
    }

    #[test]
    fn dropping_invalid_dxf_preserves_existing_state() {
        let mut app = test_app(false);
        let orig_pts = app.cloud.points.len();
        let mut existing = DxfDocument::default();
        existing.add_point("SIGN", [1.0, 2.0, 3.0]).unwrap();
        app.overlay_dxf = Some(existing);
        app.set_active_qa_status_with_undo(QaStatus::Accepted);
        let orig_counts = app.qa_queue.counts();
        let orig_undo = app.undo_stack.len();

        let bad_path = unique_temp_path("missing_overlay.dxf");
        app.route_dropped_file(bad_path);
        assert!(app.status_msg.contains("Failed to load DXF overlay"));
        assert_eq!(app.cloud.points.len(), orig_pts);
        assert_eq!(app.overlay_dxf.as_ref().unwrap().points.len(), 1);
        assert_eq!(app.qa_queue.counts(), orig_counts);
        assert_eq!(app.undo_stack.len(), orig_undo);
    }

    #[test]
    fn workspace_save_and_drop_load_round_trip_case_insensitive() {
        let mut app = test_app(false);
        app.camera.target = glam::Vec3::new(12.0, -4.5, 3.25);
        app.camera.distance = 88.0;
        app.class_mask = !(1u32 << 5);
        app.show_grid = false;
        app.qa_queue.set_active_status(QaStatus::Accepted);
        app.drafted_polylines.push(DxfPolyline3d {
            layer: "CURB".into(),
            vertices: vec![[0.0, 0.0, 0.0], [10.0, 1.0, 0.0]],
            closed: false,
        });

        let ws_path = unique_temp_path("ROUNDTRIP.PCC.JSON");
        app.save_workspace_to_path(&ws_path).unwrap();

        // Mutate state and verify dropping uppercase .PCC.JSON restores everything cleanly.
        app.camera.target = glam::Vec3::ZERO;
        app.camera.distance = 10.0;
        app.class_mask = u32::MAX;
        app.show_grid = true;
        app.qa_queue = pcc_core::QaQueue::default();
        app.drafted_polylines.clear();

        app.route_dropped_file(ws_path.clone());
        assert!(app.status_msg.contains("Loaded workspace"));
        assert_eq!(app.camera.target, glam::Vec3::new(12.0, -4.5, 3.25));
        assert!((app.camera.distance - 88.0).abs() < 1e-4);
        assert_eq!(app.class_mask, !(1u32 << 5));
        assert!(!app.show_grid);
        assert_eq!(app.qa_queue.counts(), (2, 1, 0));
        assert_eq!(app.drafted_polylines.len(), 1);
        drop(std::fs::remove_file(&ws_path));
    }

    #[test]
    fn poll_workspace_and_dxf_dialogs_handles_results_cancel_and_disconnect() {
        let mut app = test_app(false);
        let ws_path = unique_temp_path("polled_ws");

        let (tx, rx) = mpsc::channel();
        app.file_dialogs.save_workspace_rx = Some(rx);
        tx.send(Some(ws_path.clone())).unwrap();
        app.poll_workspace_and_dxf_dialogs();
        assert!(app.file_dialogs.save_workspace_rx.is_none());
        let expected_ws = ensure_workspace_extension(ws_path);
        assert!(expected_ws.is_file());
        assert!(app.status_msg.contains("Saved workspace"));

        let (tx, rx) = mpsc::channel();
        app.file_dialogs.load_workspace_rx = Some(rx);
        tx.send(None).unwrap();
        app.poll_workspace_and_dxf_dialogs();
        assert!(app.file_dialogs.load_workspace_rx.is_none());
        assert_eq!(app.status_msg, "Workspace load cancelled");

        let (tx, rx) = mpsc::channel::<Option<PathBuf>>();
        app.file_dialogs.open_dxf_rx = Some(rx);
        drop(tx);
        app.poll_workspace_and_dxf_dialogs();
        assert!(app.file_dialogs.open_dxf_rx.is_none());
        assert!(app.status_msg.contains("closed unexpectedly"));

        drop(std::fs::remove_file(&expected_ws));
    }

    #[cfg(unix)]
    #[test]
    fn dxf_overlay_refuses_symlink() {
        let mut app = test_app(false);
        let real_dxf = unique_temp_path("real_sym.dxf");
        let link_dxf = unique_temp_path("link_sym.dxf");
        let mut doc = DxfDocument::default();
        doc.add_point("POLE", [0.0, 0.0, 0.0]).unwrap();
        doc.write_dxf(&real_dxf).unwrap();
        std::os::unix::fs::symlink(&real_dxf, &link_dxf).unwrap();

        let err = app.load_dxf_overlay_from_path(&link_dxf).unwrap_err();
        assert!(err.contains("symlink"));
        assert!(app.overlay_dxf.is_none());

        drop(std::fs::remove_file(&link_dxf));
        drop(std::fs::remove_file(&real_dxf));
    }
}
