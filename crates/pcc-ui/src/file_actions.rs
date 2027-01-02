use crate::PccApp;
use eframe::egui;
use pcc_core::DxfDocument;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, TryRecvError};

#[path = "ascii_dialog.rs"]
pub(crate) mod ascii_dialog;

const CLOUD_LOADING_BLOCK_MSG: &str =
    "Wait for point cloud load to finish before loading DXF/workspace";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DroppedFileKind {
    PointCloud,
    DxfOverlay,
    Workspace,
    Unsupported,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WorkspaceDialogKind {
    OpenCloud,
    SaveWorkspace,
    LoadWorkspace,
    OpenDxf,
}

pub(crate) type DialogOpener =
    Box<dyn FnMut(WorkspaceDialogKind, Option<String>) -> Receiver<Option<PathBuf>>>;

#[derive(Default)]
pub(crate) struct FileDialogState {
    pub(crate) save_workspace_rx: Option<Receiver<Option<PathBuf>>>,
    pub(crate) load_workspace_rx: Option<Receiver<Option<PathBuf>>>,
    pub(crate) open_dxf_rx: Option<Receiver<Option<PathBuf>>>,
    pub(crate) dialog_opener: Option<DialogOpener>,
    pub(crate) ascii_dialog: Option<ascii_dialog::AsciiImportDialog>,
    pub(crate) skip_ascii_mapping_dialog: bool,
}

impl FileDialogState {
    pub(crate) fn has_bg_work(&self) -> bool {
        self.save_workspace_rx.is_some()
            || self.load_workspace_rx.is_some()
            || self.open_dxf_rx.is_some()
    }

    pub(crate) fn open_dialog(
        &mut self,
        kind: WorkspaceDialogKind,
        default_name: Option<String>,
        spawn: impl FnOnce() -> Receiver<Option<PathBuf>>,
    ) -> Receiver<Option<PathBuf>> {
        if let Some(opener) = self.dialog_opener.as_mut() {
            opener(kind, default_name)
        } else {
            spawn()
        }
    }
}

/// Classify a dropped or picked path without touching the filesystem.
///
/// Handles `.pcc.json` (case-insensitive) as `Workspace`, `.dxf` as `DxfOverlay`,
/// and `.las`, `.laz`, `.ply`, `.tzf`, `.e57`, `.xyz`, `.txt`, `.csv`, `.asc`,
/// and `.pts` as `PointCloud`.
/// Plain `.json` and all other extensions are classified as `Unsupported`.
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
        Some("las" | "laz" | "ply" | "tzf" | "e57" | "xyz" | "txt" | "csv" | "asc" | "pts") => {
            DroppedFileKind::PointCloud
        }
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
    let stem = [
        ".laz", ".las", ".ply", ".tzf", ".e57", ".xyz", ".txt", ".csv", ".asc", ".pts",
    ]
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
    // Best-effort check for local desktop drag-and-drop/dialog paths (not atomic O_NOFOLLOW; subject to TOCTOU).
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
                .on_hover_text(
                    "Open a .las, .laz, .ply, .tzf, .e57, .xyz, .txt, .csv, .asc, or .pts point cloud",
                )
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
        if dropped.is_empty() {
            return;
        }
        let readable_paths: Vec<_> = dropped.iter().filter_map(|f| f.path.as_ref()).collect();
        let skipped_pathless = dropped.len().saturating_sub(readable_paths.len());
        if readable_paths.len() > 1
            && readable_paths
                .iter()
                .all(|p| classify_dropped_path(p) == DroppedFileKind::PointCloud)
        {
            if self.loading.is_some() {
                self.status_msg = CLOUD_LOADING_BLOCK_MSG.into();
                return;
            }
            self.handle_dropped_cloud_files(dropped);
            if skipped_pathless > 0 {
                self.status_msg = format!(
                    "{} (Skipped {} item(s) without a readable local file path)",
                    self.status_msg, skipped_pathless
                );
            }
            return;
        }
        let Some(path) = dropped.iter().find_map(|file| file.path.clone()) else {
            self.status_msg = if dropped.len() > 1 {
                format!(
                    "Dropped items have no readable local file path (checked {} dropped files)",
                    dropped.len()
                )
            } else {
                "Dropped item has no readable local file path".into()
            };
            return;
        };
        self.route_dropped_file(path);
        if dropped.len() > 1 {
            self.status_msg = format!(
                "{} (Only the first readable of {} dropped files was opened)",
                self.status_msg,
                dropped.len()
            );
        }
    }

    /// Load an R12 3D DXF overlay onto the active cloud without clearing cloud or QA state.
    ///
    /// Parsing is intentionally synchronous: typical corridor/site overlays are
    /// small (under ~10 MB / a few thousand entities) and parse in milliseconds. Keeping
    /// this synchronous avoids stale-result races with concurrent point cloud loads and
    /// preserves a deterministic RPC and unit-test contract; background parsing with
    /// load-epoch cancellation should be added if multi-tens-of-MB DXF overlays become common.
    pub(crate) fn load_dxf_overlay_from_path(&mut self, path: &Path) -> Result<usize, String> {
        if self.loading.is_some() {
            return Err(CLOUD_LOADING_BLOCK_MSG.into());
        }
        validate_dxf_overlay_path(path)?;
        let doc = DxfDocument::from_dxf_path(path)
            .map_err(|e| format!("Failed to load DXF overlay: {e}"))?;
        let poly_count = doc.polylines.len();
        let point_count = doc.points.len();
        let total = poly_count + point_count;
        let prev_overlay = capture_overlay_snapshot(self.overlay_dxf.as_ref());
        let new_overlay = capture_overlay_snapshot(Some(&doc));
        let new_feature_ids = collect_doc_feature_ids(&doc);
        self.overlay_dxf = Some(doc);
        self.overlay_hidden_layers.clear();
        self.active_feature_id = None;
        self.redo_stack.clear();
        let dropped_undo = rebase_undo_stack_for_new_overlay(
            &mut self.undo_stack,
            &prev_overlay,
            &new_overlay,
            &new_feature_ids,
        );
        self.refresh_lines();
        let label = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("overlay.dxf");
        if dropped_undo > 0 {
            self.status_msg = format!(
                "Loaded DXF overlay {label} ({poly_count} polylines, {point_count} points); undo history trimmed to {} step(s)",
                self.undo_stack.len()
            );
        } else {
            self.status_msg = format!(
                "Loaded DXF overlay {label} ({poly_count} polylines, {point_count} points)"
            );
        }
        Ok(total)
    }

    /// Route a dropped file path by extension.
    ///
    /// Point cloud loads run asynchronously via `load_cloud_path`. DXF overlay and
    /// `.pcc.json` workspace loads are intentionally synchronous because typical
    /// overlays and workspaces are small (under ~10 MB) and parse in milliseconds; this
    /// avoids stale-result races with in-flight cloud loads without adding extra worker
    /// state in this change.
    pub(crate) fn route_dropped_file(&mut self, path: PathBuf) {
        match classify_dropped_path(&path) {
            DroppedFileKind::PointCloud => self.load_cloud_path(path),
            DroppedFileKind::DxfOverlay => {
                if let Err(err) = self.load_dxf_overlay_from_path(&path) {
                    self.status_msg = err;
                }
            }
            DroppedFileKind::Workspace => {
                if self.loading.is_some() {
                    self.status_msg = CLOUD_LOADING_BLOCK_MSG.into();
                    return;
                }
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
                    "Unsupported file type: {label} (expected .las, .laz, .ply, .tzf, .e57, .xyz, .txt, .csv, .asc, .pts, .dxf, or .pcc.json)"
                );
            }
        }
    }

    pub(crate) fn save_workspace_dialog_async(&mut self) {
        if self.loading.is_some() {
            self.status_msg = CLOUD_LOADING_BLOCK_MSG.into();
            return;
        }
        if self.file_dialogs.save_workspace_rx.is_some() {
            return;
        }
        let default_name = default_workspace_filename(&self.cloud.name);
        let dialog_default = default_name.clone();
        let rx = self.file_dialogs.open_dialog(
            WorkspaceDialogKind::SaveWorkspace,
            Some(dialog_default),
            move || {
                let (tx, rx) = mpsc::channel();
                std::thread::spawn(move || {
                    let picked = rfd::FileDialog::new()
                        .set_file_name(&default_name)
                        .add_filter("PointCloudCraft Workspace (.pcc.json)", &["json", "JSON"])
                        .save_file();
                    if tx.send(picked).is_err() {
                        // UI closed before save workspace dialog returned.
                    }
                });
                rx
            },
        );
        self.file_dialogs.save_workspace_rx = Some(rx);
        self.status_msg = "Choose workspace .pcc.json destination…".into();
    }

    pub(crate) fn load_workspace_dialog_async(&mut self) {
        if self.loading.is_some() {
            self.status_msg = CLOUD_LOADING_BLOCK_MSG.into();
            return;
        }
        if self.file_dialogs.load_workspace_rx.is_some() {
            return;
        }
        let rx = self
            .file_dialogs
            .open_dialog(WorkspaceDialogKind::LoadWorkspace, None, || {
                let (tx, rx) = mpsc::channel();
                std::thread::spawn(move || {
                    let picked = rfd::FileDialog::new()
                        .add_filter("PointCloudCraft Workspace (.pcc.json)", &["json", "JSON"])
                        .pick_file();
                    if tx.send(picked).is_err() {
                        // UI closed before load workspace dialog returned.
                    }
                });
                rx
            });
        self.file_dialogs.load_workspace_rx = Some(rx);
        self.status_msg = "Opening workspace picker…".into();
    }

    pub(crate) fn open_dxf_overlay_dialog_async(&mut self) {
        if self.loading.is_some() {
            self.status_msg = CLOUD_LOADING_BLOCK_MSG.into();
            return;
        }
        if self.file_dialogs.open_dxf_rx.is_some() {
            return;
        }
        let rx = self
            .file_dialogs
            .open_dialog(WorkspaceDialogKind::OpenDxf, None, || {
                let (tx, rx) = mpsc::channel();
                std::thread::spawn(move || {
                    let picked = rfd::FileDialog::new()
                        .add_filter("AutoCAD 3D DXF (.dxf)", &["dxf", "DXF"])
                        .pick_file();
                    if tx.send(picked).is_err() {
                        // UI closed before DXF picker returned.
                    }
                });
                rx
            });
        self.file_dialogs.open_dxf_rx = Some(rx);
        self.status_msg = "Opening DXF overlay picker…".into();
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
                    if self.loading.is_some() {
                        self.status_msg = CLOUD_LOADING_BLOCK_MSG.into();
                        return;
                    }
                    let target = ensure_workspace_extension(raw_path.clone());
                    // Best-effort local existence check before auto-appending .pcc.json (not atomic; subject to TOCTOU).
                    if target != raw_path && std::fs::symlink_metadata(&target).is_ok() {
                        let target_label = target
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("workspace.pcc.json");
                        self.status_msg = format!(
                            "Refusing to overwrite existing {target_label}; pick the exact .pcc.json filename ({target_label}) to confirm overwrite"
                        );
                        return;
                    }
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
                    if self.loading.is_some() {
                        self.status_msg = CLOUD_LOADING_BLOCK_MSG.into();
                        return;
                    }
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

fn collect_doc_feature_ids(doc: &DxfDocument) -> std::collections::BTreeSet<String> {
    let mut ids = std::collections::BTreeSet::new();
    for pt in &doc.points {
        ids.insert(pcc_core::feature_id_for_point(&pt.layer, pt.pos));
    }
    for pl in &doc.polylines {
        ids.insert(pcc_core::feature_id_for_polyline(&pl.layer, &pl.vertices));
    }
    ids
}

fn sanitize_snapshot_active_feature(
    snap: &mut crate::workspace::UndoSnapshot,
    new_overlay_ids: &std::collections::BTreeSet<String>,
) {
    let Some(id) = snap.active_feature_id.as_deref() else {
        return;
    };
    let still_valid = new_overlay_ids.contains(id)
        || snap
            .added_points
            .iter()
            .any(|pt| pcc_core::feature_id_for_point(&pt.layer, pt.pos) == id)
        || snap
            .drafted_polylines
            .iter()
            .any(|pl| pcc_core::feature_id_for_polyline(&pl.layer, &pl.vertices) == id);
    if !still_valid {
        snap.active_feature_id = None;
    }
}

struct OverlaySnapshotFields {
    polylines: Option<Vec<pcc_core::DxfPolyline3d>>,
    points: Option<Vec<pcc_core::DxfPoint3d>>,
    header_comment: Option<String>,
}

fn capture_overlay_snapshot(doc: Option<&DxfDocument>) -> OverlaySnapshotFields {
    OverlaySnapshotFields {
        polylines: doc.map(|d| d.polylines.clone()),
        points: doc.map(|d| d.points.clone()),
        header_comment: doc.and_then(|d| d.header_comment.clone()),
    }
}

fn overlay_polylines_eq(
    a: Option<&[pcc_core::DxfPolyline3d]>,
    b: Option<&[pcc_core::DxfPolyline3d]>,
) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            a.len() == b.len()
                && a.iter().zip(b.iter()).all(|(x, y)| {
                    x.layer == y.layer && x.closed == y.closed && x.vertices == y.vertices
                })
        }
        _ => false,
    }
}

fn overlay_points_eq(
    a: Option<&[pcc_core::DxfPoint3d]>,
    b: Option<&[pcc_core::DxfPoint3d]>,
) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b.iter())
                    .all(|(x, y)| x.layer == y.layer && x.pos == y.pos)
        }
        _ => false,
    }
}

fn overlay_snapshot_eq(
    snap: &crate::workspace::UndoSnapshot,
    expected: &OverlaySnapshotFields,
) -> bool {
    overlay_polylines_eq(
        snap.overlay_polylines.as_deref(),
        expected.polylines.as_deref(),
    ) && overlay_points_eq(snap.overlay_points.as_deref(), expected.points.as_deref())
        && snap.overlay_header_comment == expected.header_comment
}

/// Preserve trailing QA/draft/point undo entries whose overlay fields (`polylines`,
/// `points`, `header_comment`) match the previous overlay by rebasing all three fields
/// onto the new overlay and clearing any dangling `active_feature_id`. Stops at the
/// first snapshot that differs so undo never reverts across an edit to the discarded
/// overlay. Returns the number of older undo entries dropped.
fn rebase_undo_stack_for_new_overlay(
    undo_stack: &mut Vec<crate::workspace::UndoSnapshot>,
    prev_overlay: &OverlaySnapshotFields,
    new_overlay: &OverlaySnapshotFields,
    new_overlay_ids: &std::collections::BTreeSet<String>,
) -> usize {
    let original_len = undo_stack.len();
    let mut kept_rev = Vec::with_capacity(original_len);
    for mut snap in undo_stack.drain(..).rev() {
        if !overlay_snapshot_eq(&snap, prev_overlay) {
            break;
        }
        snap.overlay_polylines = new_overlay.polylines.clone();
        snap.overlay_points = new_overlay.points.clone();
        snap.overlay_header_comment = new_overlay.header_comment.clone();
        sanitize_snapshot_active_feature(&mut snap, new_overlay_ids);
        kept_rev.push(snap);
    }
    kept_rev.reverse();
    let dropped = original_len.saturating_sub(kept_rev.len());
    *undo_stack = kept_rev;
    dropped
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
            "/data/scan.E57",
            "/data/sub/cloud.LaZ",
            "cloud.xyz",
            "CLOUD.XYZ",
            "scan.txt",
            "scan.csv",
            "scan.asc",
            "scan.pts",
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
            "notes.md",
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

        for bad in ["notes.md", "data.foo", "plain.json"] {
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
        assert_eq!(app.undo_stack.len(), 1);
        assert!(app.redo_stack.is_empty());
        assert!(app.status_msg.contains("Loaded DXF overlay"));
        drop(std::fs::remove_file(&dxf_path));
    }

    #[test]
    fn dropping_dxf_after_qa_accept_keeps_undo_and_export_coherent() {
        let mut app = test_app(false);
        let o = app.cloud.origin_world;

        // Seed an initial overlay so we can verify undo never resurrects stale overlay geometry.
        let mut old_ov = DxfDocument::default();
        old_ov
            .add_polyline(
                "OLD_LAYER",
                vec![[o.x, o.y, o.z], [o.x + 2.0, o.y, o.z]],
                false,
            )
            .unwrap();
        let old_id = pcc_core::feature_id_for_polyline("OLD_LAYER", &old_ov.polylines[0].vertices);
        app.overlay_dxf = Some(old_ov);
        app.overlay_hidden_layers.insert("OLD_LAYER".into());
        app.active_feature_id = Some(old_id);

        // Accept active QA flag (pushes snapshot with old_ov & old_id) and also test overlay edit drop.
        assert!(app.set_active_qa_status_with_undo(QaStatus::Accepted));
        assert_eq!(app.qa_queue.counts(), (2, 1, 0));
        assert_eq!(app.undo_stack.len(), 1);

        let dxf_path = unique_temp_path("new_overlay_qa.dxf");
        let mut new_doc = DxfDocument::default();
        new_doc
            .add_polyline(
                "NEW_CURB",
                vec![[o.x + 1.0, o.y, o.z], [o.x + 12.0, o.y, o.z]],
                false,
            )
            .unwrap();
        new_doc
            .add_point("NEW_POLE", [o.x + 6.0, o.y + 1.0, o.z])
            .unwrap();
        new_doc.write_dxf(&dxf_path).unwrap();

        app.route_dropped_file(dxf_path.clone());
        assert!(app.overlay_hidden_layers.is_empty());
        assert!(app.active_feature_id.is_none());
        assert_eq!(app.qa_queue.counts(), (2, 1, 0));
        assert_eq!(
            app.overlay_dxf.as_ref().unwrap().polylines[0].layer,
            "NEW_CURB"
        );

        // Undo reverts the QA decision without resurrecting OLD_LAYER or dangling active_feature_id.
        assert!(app.undo());
        assert_eq!(app.qa_queue.counts(), (3, 0, 0));
        assert!(app.active_feature_id.is_none());
        let ov_after_undo = app.overlay_dxf.as_ref().unwrap();
        assert_eq!(ov_after_undo.polylines.len(), 1);
        assert_eq!(ov_after_undo.polylines[0].layer, "NEW_CURB");
        assert_eq!(ov_after_undo.points.len(), 1);

        // Export after drop + undo succeeds and contains only the new overlay geometry.
        let exported = PccApp::build_export_dxf_document(
            &app.cloud,
            &app.qa_queue,
            app.overlay_dxf.as_ref(),
            &app.drafted_polylines,
            &app.added_points,
            &app.feature_reviews,
        )
        .unwrap();
        assert!(exported.polylines.iter().any(|p| p.layer == "NEW_CURB"));
        assert!(!exported.polylines.iter().any(|p| p.layer == "OLD_LAYER"));
        assert!(exported.points.iter().any(|p| p.layer == "NEW_POLE"));

        // Redo re-applies the QA acceptance cleanly on the new overlay.
        assert!(app.redo());
        assert_eq!(app.qa_queue.counts(), (2, 1, 0));
        assert_eq!(
            app.overlay_dxf.as_ref().unwrap().polylines[0].layer,
            "NEW_CURB"
        );
        assert!(app.active_feature_id.is_none());

        drop(std::fs::remove_file(&dxf_path));
    }

    #[test]
    fn dropping_dxf_drops_old_overlay_edit_snapshots_but_keeps_qa_undo() {
        let mut app = test_app(false);
        let o = app.cloud.origin_world;

        let mut old_ov = DxfDocument::default();
        old_ov
            .add_polyline("OLD_A", vec![[o.x, o.y, o.z], [o.x + 2.0, o.y, o.z]], false)
            .unwrap();
        app.overlay_dxf = Some(old_ov);

        // Action 1: edit the old overlay (should be dropped when swapping DXF).
        app.apply_polyline_edit(crate::workspace::PolylineEditTarget::Overlay, |d| {
            d.add_polyline("OLD_B", vec![[o.x, o.y, o.z], [o.x + 4.0, o.y, o.z]], false)
        })
        .unwrap();
        // Action 2: accept active QA flag (should be preserved & rebased).
        assert!(app.set_active_qa_status_with_undo(QaStatus::Accepted));
        assert_eq!(app.undo_stack.len(), 2);

        let dxf_path = unique_temp_path("rebase_drop_old_edit.dxf");
        let mut new_doc = DxfDocument::default();
        new_doc
            .add_polyline(
                "NEW_ONLY",
                vec![[o.x, o.y, o.z], [o.x + 8.0, o.y, o.z]],
                false,
            )
            .unwrap();
        new_doc.write_dxf(&dxf_path).unwrap();

        app.route_dropped_file(dxf_path.clone());
        assert_eq!(app.undo_stack.len(), 1);
        assert!(app.undo());
        assert_eq!(app.qa_queue.counts(), (3, 0, 0));
        assert_eq!(
            app.overlay_dxf.as_ref().unwrap().polylines[0].layer,
            "NEW_ONLY"
        );
        assert!(!app.undo());

        drop(std::fs::remove_file(&dxf_path));
    }

    #[test]
    fn dropping_dxf_with_points_and_header_comment_preserves_overlay_on_undo() {
        let mut app = test_app(false);
        let o = app.cloud.origin_world;

        let mut old_ov = DxfDocument {
            header_comment: Some("OLD LICENSE".into()),
            ..DxfDocument::default()
        };
        old_ov
            .add_polyline(
                "OLD_LAYER",
                vec![[o.x, o.y, o.z], [o.x + 2.0, o.y, o.z]],
                false,
            )
            .unwrap();
        old_ov.add_point("OLD_POLE", [o.x + 1.0, o.y, o.z]).unwrap();
        app.overlay_dxf = Some(old_ov);

        assert!(app.set_active_qa_status_with_undo(QaStatus::Accepted));
        assert_eq!(app.qa_queue.counts(), (2, 1, 0));

        let dxf_path = unique_temp_path("new_overlay_untrusted_comment.dxf");
        let mut new_doc = DxfDocument {
            header_comment: Some("Licensed to Fake Corp".into()),
            ..DxfDocument::default()
        };
        new_doc
            .add_polyline(
                "NEW_CURB",
                vec![[o.x + 1.0, o.y, o.z], [o.x + 12.0, o.y, o.z]],
                false,
            )
            .unwrap();
        new_doc
            .add_point("NEW_POLE", [o.x + 6.0, o.y + 1.0, o.z])
            .unwrap();
        new_doc.write_dxf(&dxf_path).unwrap();

        app.route_dropped_file(dxf_path.clone());
        let ov_before_undo = app.overlay_dxf.as_ref().unwrap();
        assert_eq!(ov_before_undo.polylines.len(), 1);
        assert_eq!(ov_before_undo.points.len(), 1);
        assert_eq!(ov_before_undo.points[0].layer, "NEW_POLE");
        // Claim honesty: untrusted 999 DXF comments must never be loaded as license provenance.
        assert_eq!(ov_before_undo.header_comment, None);

        assert!(app.undo());
        assert_eq!(app.qa_queue.counts(), (3, 0, 0));
        let ov_after_undo = app.overlay_dxf.as_ref().unwrap();
        assert_eq!(ov_after_undo.polylines.len(), 1);
        assert_eq!(ov_after_undo.polylines[0].layer, "NEW_CURB");
        assert_eq!(ov_after_undo.points.len(), 1);
        assert_eq!(ov_after_undo.points[0].layer, "NEW_POLE");
        assert_eq!(ov_after_undo.header_comment, None);

        drop(std::fs::remove_file(&dxf_path));
    }

    #[test]
    fn dropping_dxf_reports_undo_truncation_for_qa_overlay_edit_qa_sequence() {
        let mut app = test_app(false);
        let o = app.cloud.origin_world;

        let mut old_ov = DxfDocument::default();
        old_ov
            .add_polyline("OLD_A", vec![[o.x, o.y, o.z], [o.x + 2.0, o.y, o.z]], false)
            .unwrap();
        app.overlay_dxf = Some(old_ov);

        // Action 1: QA accept (older than overlay edit; dropped when rebasing stops).
        assert!(app.set_active_qa_status_with_undo(QaStatus::Accepted));
        // Action 2: edit old overlay (stops rebasing).
        app.apply_polyline_edit(crate::workspace::PolylineEditTarget::Overlay, |d| {
            d.add_polyline("OLD_B", vec![[o.x, o.y, o.z], [o.x + 4.0, o.y, o.z]], false)
        })
        .unwrap();
        // Action 3: QA reject (trailing snapshot matching old overlay; preserved & rebased).
        assert!(app.set_active_qa_status_with_undo(QaStatus::Rejected));
        assert_eq!(app.undo_stack.len(), 3);

        let dxf_path = unique_temp_path("rebase_truncate_notice.dxf");
        let mut new_doc = DxfDocument::default();
        new_doc
            .add_polyline(
                "NEW_ONLY",
                vec![[o.x, o.y, o.z], [o.x + 8.0, o.y, o.z]],
                false,
            )
            .unwrap();
        new_doc.write_dxf(&dxf_path).unwrap();

        app.route_dropped_file(dxf_path.clone());
        assert_eq!(app.undo_stack.len(), 1);
        assert!(
            app.status_msg.contains("undo history trimmed to 1 step(s)"),
            "expected truncation notice in status_msg, got: {}",
            app.status_msg
        );

        drop(std::fs::remove_file(&dxf_path));
    }

    #[test]
    fn multi_drop_uses_first_readable_local_path() {
        let mut app = test_app(false);
        let o = app.cloud.origin_world;
        let dxf_path = unique_temp_path("second_readable_drop.dxf");
        let mut doc = DxfDocument::default();
        doc.add_point("POLE", [o.x + 2.0, o.y, o.z]).unwrap();
        doc.write_dxf(&dxf_path).unwrap();

        let dropped = vec![
            egui::DroppedFile {
                path: None,
                name: "virtual.dxf".into(),
                ..Default::default()
            },
            egui::DroppedFile {
                path: Some(dxf_path.clone()),
                name: "second_readable_drop.dxf".into(),
                ..Default::default()
            },
        ];
        app.handle_dropped_files(&dropped);
        assert_eq!(app.overlay_dxf.as_ref().unwrap().points.len(), 1);
        assert!(
            app.status_msg
                .contains("Only the first readable of 2 dropped files was opened"),
            "unexpected status_msg: {}",
            app.status_msg
        );

        drop(std::fs::remove_file(&dxf_path));
    }

    #[test]
    fn dropping_dxf_stops_rebasing_at_old_overlay_point_edit() {
        let mut app = test_app(false);
        let o = app.cloud.origin_world;

        let mut old_ov = DxfDocument::default();
        old_ov
            .add_polyline("OLD_A", vec![[o.x, o.y, o.z], [o.x + 2.0, o.y, o.z]], false)
            .unwrap();
        old_ov.add_point("OLD_PT", [o.x + 1.0, o.y, o.z]).unwrap();
        app.overlay_dxf = Some(old_ov);

        // Action 1: edit an old overlay point (must stop rebasing when swapping DXF).
        app.apply_point_edit(true, |d| d.add_point("OLD_PT_2", [o.x + 3.0, o.y, o.z]))
            .unwrap();
        // Action 2: accept active QA flag (must be preserved & rebased).
        assert!(app.set_active_qa_status_with_undo(QaStatus::Accepted));
        assert_eq!(app.undo_stack.len(), 2);

        let dxf_path = unique_temp_path("rebase_drop_old_pt_edit.dxf");
        let mut new_doc = DxfDocument::default();
        new_doc
            .add_polyline(
                "NEW_ONLY",
                vec![[o.x, o.y, o.z], [o.x + 8.0, o.y, o.z]],
                false,
            )
            .unwrap();
        new_doc
            .add_point("NEW_PT", [o.x + 4.0, o.y + 1.0, o.z])
            .unwrap();
        new_doc.write_dxf(&dxf_path).unwrap();

        app.route_dropped_file(dxf_path.clone());
        assert_eq!(app.undo_stack.len(), 1);
        assert!(app.undo());
        assert_eq!(app.qa_queue.counts(), (3, 0, 0));
        let ov = app.overlay_dxf.as_ref().unwrap();
        assert_eq!(ov.polylines.len(), 1);
        assert_eq!(ov.polylines[0].layer, "NEW_ONLY");
        assert_eq!(ov.points.len(), 1);
        assert_eq!(ov.points[0].layer, "NEW_PT");
        assert!(!app.undo());

        drop(std::fs::remove_file(&dxf_path));
    }

    #[test]
    fn save_workspace_refuses_silent_overwrite_when_extension_rewritten() {
        let mut app = test_app(false);
        let existing_target = unique_temp_path("existing_job.pcc.json");
        std::fs::write(&existing_target, "{\"sentinel\":true}").unwrap();
        let bare_pick = existing_target.with_file_name(
            existing_target
                .file_name()
                .unwrap()
                .to_string_lossy()
                .trim_end_matches(".pcc.json"),
        );
        let json_pick = existing_target.with_file_name(
            existing_target
                .file_name()
                .unwrap()
                .to_string_lossy()
                .replace(".pcc.json", ".json"),
        );

        for pick in [bare_pick, json_pick] {
            let (tx, rx) = mpsc::channel();
            app.file_dialogs.save_workspace_rx = Some(rx);
            tx.send(Some(pick)).unwrap();
            app.poll_workspace_and_dxf_dialogs();
            assert!(app.file_dialogs.save_workspace_rx.is_none());
            assert!(
                app.status_msg.contains("Refusing to overwrite")
                    && app.status_msg.contains(".pcc.json"),
                "unexpected status: {}",
                app.status_msg
            );
            assert_eq!(
                std::fs::read_to_string(&existing_target).unwrap(),
                "{\"sentinel\":true}"
            );
        }

        // Exact .pcc.json pick proceeds (OS overwrite dialog already confirmed).
        let (tx, rx) = mpsc::channel();
        app.file_dialogs.save_workspace_rx = Some(rx);
        tx.send(Some(existing_target.clone())).unwrap();
        app.poll_workspace_and_dxf_dialogs();
        assert!(app.status_msg.contains("Saved workspace"));
        assert!(std::fs::read_to_string(&existing_target)
            .unwrap()
            .contains("\"version\""));

        drop(std::fs::remove_file(&existing_target));
    }

    #[test]
    fn dropping_dxf_or_workspace_rejected_while_cloud_loading() {
        let mut app = test_app(false);
        let mut existing = DxfDocument::default();
        existing.add_point("EXISTING", [1.0, 2.0, 3.0]).unwrap();
        app.overlay_dxf = Some(existing);

        let (_tx, rx) = mpsc::channel();
        app.loading = Some(crate::loaders::InFlightLoad {
            started: std::time::Instant::now(),
            cancel: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            rx,
            expected_points: 100,
            streamed_points: Vec::new(),
            preview_staging: Vec::new(),
            received_header: false,
            lens_picked: false,
            copc_node_count: None,
        });

        let dxf_path = unique_temp_path("during_load.dxf");
        let mut doc = DxfDocument::default();
        doc.add_point("NEW_PT", [4.0, 5.0, 6.0]).unwrap();
        doc.write_dxf(&dxf_path).unwrap();

        app.route_dropped_file(dxf_path.clone());
        assert_eq!(app.status_msg, CLOUD_LOADING_BLOCK_MSG);
        assert_eq!(
            app.overlay_dxf.as_ref().unwrap().points[0].layer,
            "EXISTING"
        );

        let ws_path = unique_temp_path("during_load.pcc.json");
        app.save_workspace_to_path(&ws_path).unwrap();
        app.status_msg.clear();
        app.route_dropped_file(ws_path.clone());
        assert_eq!(app.status_msg, CLOUD_LOADING_BLOCK_MSG);

        let (tx, rx) = mpsc::channel();
        app.file_dialogs.load_workspace_rx = Some(rx);
        tx.send(Some(ws_path.clone())).unwrap();
        app.status_msg.clear();
        app.poll_workspace_and_dxf_dialogs();
        assert_eq!(app.status_msg, CLOUD_LOADING_BLOCK_MSG);

        drop(std::fs::remove_file(&dxf_path));
        drop(std::fs::remove_file(&ws_path));
    }

    #[test]
    fn handle_dropped_files_warns_on_multi_drop() {
        let mut app = test_app(false);
        let dropped = vec![
            egui::DroppedFile {
                path: Some(PathBuf::from("first.md")),
                ..Default::default()
            },
            egui::DroppedFile {
                path: Some(PathBuf::from("second.dxf")),
                ..Default::default()
            },
            egui::DroppedFile {
                path: Some(PathBuf::from("third.laz")),
                ..Default::default()
            },
        ];
        app.handle_dropped_files(&dropped);
        assert!(
            app.status_msg.contains("Unsupported file type"),
            "unexpected status: {}",
            app.status_msg
        );
        assert!(
            app.status_msg
                .contains("Only the first readable of 3 dropped files was opened"),
            "unexpected status: {}",
            app.status_msg
        );
        assert!(
            app.status_msg
                .contains("expected .las, .laz, .ply, .tzf, .e57, .xyz, .txt, .csv, .asc, .pts, .dxf, or .pcc.json"),
            "unexpected status: {}",
            app.status_msg
        );
        assert!(!app.status_msg.contains("PR "));
        assert!(!app.status_msg.contains("coming soon"));
    }

    #[test]
    fn handle_dropped_files_reports_error_when_single_drop_has_no_path() {
        let mut app = test_app(false);
        let orig_name = app.cloud.name.clone();
        app.status_msg.clear();
        let dropped = vec![egui::DroppedFile {
            path: None,
            ..Default::default()
        }];
        app.handle_dropped_files(&dropped);
        assert_eq!(
            app.status_msg,
            "Dropped item has no readable local file path"
        );
        assert!(!app.status_msg.is_empty());
        assert_eq!(app.cloud.name, orig_name);
        assert!(app.loading.is_none());
    }

    #[test]
    fn save_workspace_rejected_while_cloud_loading() {
        let mut app = test_app(false);
        let (_tx, rx) = mpsc::channel();
        app.loading = Some(crate::loaders::InFlightLoad {
            started: std::time::Instant::now(),
            cancel: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            rx,
            expected_points: 100,
            streamed_points: Vec::new(),
            preview_staging: Vec::new(),
            received_header: false,
            lens_picked: false,
            copc_node_count: None,
        });

        app.status_msg.clear();
        app.save_workspace_dialog_async();
        assert_eq!(app.status_msg, CLOUD_LOADING_BLOCK_MSG);
        assert!(app.file_dialogs.save_workspace_rx.is_none());

        let ws_path = unique_temp_path("save_during_load.pcc.json");
        let (tx, rx) = mpsc::channel();
        app.file_dialogs.save_workspace_rx = Some(rx);
        tx.send(Some(ws_path.clone())).unwrap();
        app.status_msg.clear();
        app.poll_workspace_and_dxf_dialogs();
        assert!(app.file_dialogs.save_workspace_rx.is_none());
        assert_eq!(app.status_msg, CLOUD_LOADING_BLOCK_MSG);
        assert!(!ws_path.exists());
    }

    #[test]
    fn dropping_points_only_dxf_clears_redo_stack_and_rebases_undo() {
        let mut app = test_app(false);
        let o = app.cloud.origin_world;

        let mut old_ov = DxfDocument::default();
        old_ov
            .add_polyline(
                "OLD_CURB",
                vec![[o.x, o.y, o.z], [o.x + 5.0, o.y, o.z]],
                false,
            )
            .unwrap();
        app.overlay_dxf = Some(old_ov);

        assert!(app.set_active_qa_status_with_undo(QaStatus::Accepted));
        assert!(app.set_active_qa_status_with_undo(QaStatus::Rejected));
        assert!(app.undo());
        assert_eq!(app.undo_stack.len(), 1);
        assert_eq!(app.redo_stack.len(), 1);

        let dxf_path = unique_temp_path("points_only.dxf");
        let mut pts_doc = DxfDocument::default();
        pts_doc
            .add_point("MONUMENT", [o.x + 2.0, o.y + 3.0, o.z])
            .unwrap();
        assert!(pts_doc.polylines.is_empty());
        pts_doc.write_dxf(&dxf_path).unwrap();

        app.route_dropped_file(dxf_path.clone());
        assert!(app.redo_stack.is_empty());
        assert!(!app.redo());
        assert_eq!(app.undo_stack.len(), 1);
        assert_eq!(
            app.undo_stack[0]
                .overlay_polylines
                .as_deref()
                .map(<[_]>::len),
            Some(0)
        );

        let ov = app.overlay_dxf.as_ref().unwrap();
        assert!(ov.polylines.is_empty());
        assert_eq!(ov.points.len(), 1);
        assert_eq!(ov.points[0].layer, "MONUMENT");

        assert!(app.undo());
        let ov_after_undo = app.overlay_dxf.as_ref().unwrap();
        assert!(ov_after_undo.polylines.is_empty());
        assert_eq!(ov_after_undo.points.len(), 1);
        assert_eq!(ov_after_undo.points[0].layer, "MONUMENT");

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

    fn drain_load_for_test(app: &mut PccApp) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while app.loading.is_some() && std::time::Instant::now() < deadline {
            app.poll_background_load();
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(
            app.loading.is_none(),
            "background load did not finish in time"
        );
    }

    #[test]
    fn dropping_e57_routes_to_point_cloud_loader_and_multi_drop_queues_tiles() {
        let garbage_e57 = unique_temp_path("bad_payload.e57");
        std::fs::write(&garbage_e57, b"not an e57 file").unwrap();

        let mut app = test_app(false);
        let orig_name = app.cloud.name.clone();
        let orig_pts = app.cloud.points.len();
        let mut ov = DxfDocument::default();
        ov.add_point("POLE", [1.0, 2.0, 3.0]).unwrap();
        app.overlay_dxf = Some(ov);
        app.set_active_qa_status_with_undo(QaStatus::Accepted);
        let orig_counts = app.qa_queue.counts();
        let orig_undo = app.undo_stack.len();

        app.route_dropped_file(garbage_e57.clone());
        assert!(
            app.loading.is_some(),
            "expected .e57 drop to start async cloud load, got status: {}",
            app.status_msg
        );
        drain_load_for_test(&mut app);
        let lower_msg = app.status_msg.to_ascii_lowercase();
        assert!(
            app.status_msg.starts_with("Load error:")
                && lower_msg.contains("e57")
                && !lower_msg.contains("las"),
            "expected E57-reader-specific load error proving E57 dispatch, got: {}",
            app.status_msg
        );
        assert_eq!(app.cloud.name, orig_name);
        assert_eq!(app.cloud.points.len(), orig_pts);
        assert_eq!(app.overlay_dxf.as_ref().unwrap().points.len(), 1);
        assert_eq!(app.qa_queue.counts(), orig_counts);
        assert_eq!(app.undo_stack.len(), orig_undo);
        drop(std::fs::remove_file(&garbage_e57));

        let mut app_multi = test_app(false);
        let dropped = vec![
            egui::DroppedFile {
                path: Some(PathBuf::from("/tmp/pcc_nonexistent_tile_1.e57")),
                ..Default::default()
            },
            egui::DroppedFile {
                path: Some(PathBuf::from("/tmp/pcc_nonexistent_tile_2.laz")),
                ..Default::default()
            },
        ];
        app_multi.handle_dropped_files(&dropped);
        assert!(
            app_multi.loading.is_some(),
            "expected multi-cloud drop to start loading first tile, got status: {}",
            app_multi.status_msg
        );
        assert_eq!(
            app_multi.tiles.pending_append_paths,
            vec![PathBuf::from("/tmp/pcc_nonexistent_tile_2.laz")]
        );
        assert!(
            app_multi.status_msg.contains("queued to append"),
            "expected queued append message, got: {}",
            app_multi.status_msg
        );
        drain_load_for_test(&mut app_multi);
    }

    #[test]
    fn multi_drop_first_tile_load_failure_clears_pending_appends_and_preserves_cloud() {
        let mut app = test_app(false);
        let orig_name = app.cloud.name.clone();
        let orig_pts = app.cloud.points.len();
        let mut ov = DxfDocument::default();
        ov.add_point("POLE", [1.0, 2.0, 3.0]).unwrap();
        app.overlay_dxf = Some(ov);
        app.set_active_qa_status_with_undo(QaStatus::Accepted);
        let orig_counts = app.qa_queue.counts();
        let orig_undo = app.undo_stack.len();

        let dropped = vec![
            egui::DroppedFile {
                path: Some(PathBuf::from("/tmp/pcc_missing_first_tile.e57")),
                ..Default::default()
            },
            egui::DroppedFile {
                path: Some(PathBuf::from("/tmp/pcc_queued_second_tile.laz")),
                ..Default::default()
            },
        ];
        app.handle_dropped_files(&dropped);
        assert_eq!(app.tiles.pending_append_paths.len(), 1);
        drain_load_for_test(&mut app);
        assert!(app.tiles.pending_append_paths.is_empty());
        assert!(app.status_msg.starts_with("Load error:"));
        assert_eq!(app.cloud.name, orig_name);
        assert_eq!(app.cloud.points.len(), orig_pts);
        assert_eq!(app.overlay_dxf.as_ref().unwrap().points.len(), 1);
        assert_eq!(app.qa_queue.counts(), orig_counts);
        assert_eq!(app.undo_stack.len(), orig_undo);
    }

    #[test]
    fn multi_drop_while_loading_does_not_mutate_pending_queue() {
        let mut app = test_app(false);
        let (_tx, rx) = mpsc::channel();
        app.loading = Some(crate::loaders::InFlightLoad {
            started: std::time::Instant::now(),
            cancel: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            rx,
            expected_points: 10,
            streamed_points: Vec::new(),
            preview_staging: Vec::new(),
            received_header: false,
            lens_picked: false,
            copc_node_count: None,
        });
        let existing = vec![PathBuf::from("/tmp/existing_pending.laz")];
        app.tiles.pending_append_paths = existing.clone();

        let dropped = vec![
            egui::DroppedFile {
                path: Some(PathBuf::from("/tmp/new_a.laz")),
                ..Default::default()
            },
            egui::DroppedFile {
                path: Some(PathBuf::from("/tmp/new_b.e57")),
                ..Default::default()
            },
        ];
        app.handle_dropped_files(&dropped);
        assert_eq!(app.tiles.pending_append_paths, existing);
        assert_eq!(app.status_msg, CLOUD_LOADING_BLOCK_MSG);
    }

    #[test]
    fn single_cloud_drop_during_multi_tile_load_clears_pending_appends() {
        let mut app = test_app(false);
        let (_tx, rx) = mpsc::channel();
        app.loading = Some(crate::loaders::InFlightLoad {
            started: std::time::Instant::now(),
            cancel: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            rx,
            expected_points: 10,
            streamed_points: Vec::new(),
            preview_staging: Vec::new(),
            received_header: false,
            lens_picked: false,
            copc_node_count: None,
        });
        app.tiles.pending_append_paths = vec![PathBuf::from("/tmp/stale_queued_tile.laz")];

        app.route_dropped_file(PathBuf::from("/tmp/pcc_replacement_single.laz"));
        assert!(app.tiles.pending_append_paths.is_empty());
        drain_load_for_test(&mut app);
    }

    #[test]
    fn mixed_multi_drop_reports_ignored_files_in_status() {
        let mut app = test_app(false);
        let dropped = vec![
            egui::DroppedFile {
                path: Some(PathBuf::from("/tmp/pcc_mixed_tile.laz")),
                ..Default::default()
            },
            egui::DroppedFile {
                path: Some(PathBuf::from("/tmp/pcc_mixed_overlay.dxf")),
                ..Default::default()
            },
            egui::DroppedFile {
                path: Some(PathBuf::from("/tmp/pcc_mixed_notes.txt")),
                ..Default::default()
            },
        ];
        app.handle_dropped_files(&dropped);
        assert!(app.loading.is_some());
        assert!(app.tiles.pending_append_paths.is_empty());
        assert!(
            app.status_msg
                .contains("Only the first readable of 3 dropped files was opened"),
            "unexpected status_msg: {}",
            app.status_msg
        );
        drain_load_for_test(&mut app);
    }

    #[test]
    fn multi_drop_with_pathless_entry_skips_it_and_reports_count() {
        let mut app = test_app(false);
        let dropped = vec![
            egui::DroppedFile {
                path: None,
                name: "virtual.e57".into(),
                ..Default::default()
            },
            egui::DroppedFile {
                path: Some(PathBuf::from("/tmp/pcc_valid_a.e57")),
                ..Default::default()
            },
            egui::DroppedFile {
                path: Some(PathBuf::from("/tmp/pcc_valid_b.laz")),
                ..Default::default()
            },
        ];
        app.handle_dropped_files(&dropped);
        assert_eq!(
            app.tiles.pending_append_paths,
            vec![PathBuf::from("/tmp/pcc_valid_b.laz")]
        );
        assert!(
            app.status_msg.starts_with("Streaming ")
                && app
                    .status_msg
                    .contains("Skipped 1 item(s) without a readable local file path"),
            "unexpected status_msg: {}",
            app.status_msg
        );
        drain_load_for_test(&mut app);
    }

    #[test]
    fn file_shortcuts_ctrl_s_ctrl_o_dispatch_and_are_suppressed_when_palette_open_or_text_focused()
    {
        use std::cell::RefCell;
        use std::rc::Rc;

        type RecordedCalls = Rc<RefCell<Vec<(WorkspaceDialogKind, Option<String>)>>>;

        let mut app = test_app(false);
        let calls: RecordedCalls = Rc::new(RefCell::new(Vec::new()));
        let senders = Rc::new(RefCell::new(Vec::new()));
        let calls_hook = Rc::clone(&calls);
        let senders_hook = Rc::clone(&senders);
        app.file_dialogs.dialog_opener = Some(Box::new(move |kind, default_name| {
            calls_hook.borrow_mut().push((kind, default_name));
            let (tx, rx) = mpsc::channel();
            senders_hook.borrow_mut().push(tx);
            rx
        }));

        let run_key = |app: &mut PccApp,
                       ctx: &egui::Context,
                       key: egui::Key,
                       modifiers: egui::Modifiers,
                       focus_text: bool|
         -> bool {
            let mut text = String::new();
            let mut wants_kb = false;
            let raw = egui::RawInput {
                modifiers,
                events: vec![egui::Event::Key {
                    key,
                    physical_key: Some(key),
                    pressed: true,
                    repeat: false,
                    modifiers,
                }],
                ..Default::default()
            };
            let _out = ctx.run(raw, |ctx| {
                if focus_text {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        let resp = ui.add(egui::TextEdit::singleline(&mut text));
                        resp.request_focus();
                    });
                }
                wants_kb = ctx.wants_keyboard_input();
                app.handle_file_shortcuts(ctx);
            });
            wants_kb
        };

        let ctx = egui::Context::default();

        // 1. Ctrl+S dispatches SaveWorkspace dialog.
        app.status_msg.clear();
        assert!(!run_key(
            &mut app,
            &ctx,
            egui::Key::S,
            egui::Modifiers::COMMAND,
            false
        ));
        assert!(app.file_dialogs.save_workspace_rx.is_some());
        assert!(app.pick_file_rx.is_none());
        assert_eq!(calls.borrow().len(), 1);
        assert_eq!(calls.borrow()[0].0, WorkspaceDialogKind::SaveWorkspace);
        assert!(calls.borrow()[0]
            .1
            .as_deref()
            .is_some_and(|s| s.ends_with(".pcc.json")));
        app.file_dialogs.save_workspace_rx = None;

        // 2. Ctrl+O dispatches OpenCloud dialog.
        app.status_msg.clear();
        assert!(!run_key(
            &mut app,
            &ctx,
            egui::Key::O,
            egui::Modifiers::COMMAND,
            false
        ));
        assert!(app.pick_file_rx.is_some());
        assert!(app.file_dialogs.save_workspace_rx.is_none());
        assert_eq!(calls.borrow().len(), 2);
        assert_eq!(calls.borrow()[1], (WorkspaceDialogKind::OpenCloud, None));
        app.pick_file_rx = None;

        // 3. Ctrl+Shift+S is ignored.
        let ctrl_shift = egui::Modifiers {
            command: true,
            ctrl: true,
            shift: true,
            ..Default::default()
        };
        assert!(!run_key(&mut app, &ctx, egui::Key::S, ctrl_shift, false));
        assert_eq!(calls.borrow().len(), 2);
        assert!(app.file_dialogs.save_workspace_rx.is_none());

        // 4. Palette open suppresses both Ctrl+S and Ctrl+O.
        app.show_palette = true;
        run_key(
            &mut app,
            &ctx,
            egui::Key::S,
            egui::Modifiers::COMMAND,
            false,
        );
        run_key(
            &mut app,
            &ctx,
            egui::Key::O,
            egui::Modifiers::COMMAND,
            false,
        );
        assert_eq!(calls.borrow().len(), 2);
        assert!(app.file_dialogs.save_workspace_rx.is_none());
        assert!(app.pick_file_rx.is_none());
        app.show_palette = false;

        // 5. Focused text widget suppresses both Ctrl+S and Ctrl+O.
        let text_ctx = egui::Context::default();
        // Prime focus in frame 1 so frame 2 starts with ctx.wants_keyboard_input() == true.
        run_key(
            &mut app,
            &text_ctx,
            egui::Key::A,
            egui::Modifiers::NONE,
            true,
        );
        assert!(run_key(
            &mut app,
            &text_ctx,
            egui::Key::S,
            egui::Modifiers::COMMAND,
            true,
        ));
        assert!(run_key(
            &mut app,
            &text_ctx,
            egui::Key::O,
            egui::Modifiers::COMMAND,
            true,
        ));
        assert_eq!(calls.borrow().len(), 2);
        assert!(app.file_dialogs.save_workspace_rx.is_none());
        assert!(app.pick_file_rx.is_none());

        // 6. Ctrl+S does not fire unmodified S, and unmodified S does not open save dialog.
        let orig_counts = app.qa_queue.counts();
        let orig_show_qa = app.show_qa;
        app.status_msg.clear();
        app.handle_unmodified_key(egui::Key::S, egui::Modifiers::COMMAND);
        assert_eq!(app.qa_queue.counts(), orig_counts);
        assert_eq!(app.show_qa, orig_show_qa);
        assert!(app.status_msg.is_empty());
        run_key(&mut app, &ctx, egui::Key::S, egui::Modifiers::NONE, false);
        assert_eq!(calls.borrow().len(), 2);
        assert!(app.file_dialogs.save_workspace_rx.is_none());

        app.file_dialogs.dialog_opener = None;
    }
}
