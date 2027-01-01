use crate::theme;
use crate::viewport::compute_class_counts;
use crate::workspace::{UndoSnapshot, MAX_UNDO_HISTORY};
use crate::PccApp;
use eframe::egui;
use pcc_core::{
    apply_world_xy_fence, apply_world_xy_fence_in_place, capture_fence_class_snapshot,
    count_world_xy_fence_affected, swap_fence_class_snapshot, swap_fence_deltas, FenceAction,
    FenceDelta, ERR_FENCE_EMPTY_UNDO, ERR_FENCE_INVALID_ACTION, ERR_FENCE_INVALID_CLASS,
    ERR_FENCE_LOADING, ERR_FENCE_MISSING_POLYGON, ERR_FENCE_MISSING_TARGET_CLASS,
    ERR_FENCE_NON_FINITE, ERR_FENCE_TOO_FEW_VERTICES, ERR_FENCE_UNDO_BUDGET_EXCEEDED,
    ERR_TOO_MANY_FENCE_VERTICES, FENCE_NOISE_CLASS, MAX_FENCE_VERTICES,
};
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Instant;

/// Target ASPRS classes surfaced in the Fence HUD dropdown.
pub(crate) const FENCE_TARGET_CLASSES: &[(u8, &str)] = &[
    (7, "7 Noise"),
    (2, "2 Ground"),
    (11, "11 Road"),
    (1, "1 Unclassified"),
    (5, "5 High Veg"),
    (6, "6 Building"),
];

/// Maximum total compact `FenceDelta` entries retained across `undo_stack` (~40 MB at 8 B/pt).
pub(crate) const MAX_FENCE_UNDO_DELTAS: usize = 5_000_000;

/// Maximum total bytes retained for full-cloud 1 B/pt classification snapshots (64 MB).
pub(crate) const MAX_FENCE_SNAPSHOT_BYTES: usize = 64 * 1024 * 1024;

/// Maximum number of full-cloud classification snapshots retained across `undo_stack`.
pub(crate) const MAX_FENCE_SNAPSHOTS: usize = 1;

/// Reversible payload stored inside `FenceUndoEntry`.
#[derive(Debug, Clone)]
pub(crate) enum FenceUndoData {
    Deltas(Vec<FenceDelta>),
    /// Compact 1 B/pt fallback when `affected > points.len() / 8` or `affected > MAX_FENCE_UNDO_DELTAS`.
    FullClassSnapshot(Vec<u8>),
}

/// Reversible snapshot stored inside `UndoSnapshot` for fence reclassification / hide edits.
#[derive(Debug, Clone)]
pub(crate) struct FenceUndoEntry {
    pub(crate) data: FenceUndoData,
    /// Tracks only ASPRS Class 7 visibility bit (`1 << 7`) when changed by a hide/crop action.
    /// `None` preserves the entire current `class_mask` untouched on Undo/Redo.
    pub(crate) changed_noise_mask_bit: Option<bool>,
}

fn total_fence_deltas(stack: &[UndoSnapshot]) -> usize {
    stack
        .iter()
        .filter_map(|s| s.fence_undo.as_ref())
        .map(|e| match &e.data {
            FenceUndoData::Deltas(d) => d.len(),
            FenceUndoData::FullClassSnapshot(_) => 0,
        })
        .sum()
}

fn total_fence_snapshot_bytes(stack: &[UndoSnapshot]) -> usize {
    stack
        .iter()
        .filter_map(|s| s.fence_undo.as_ref())
        .map(|e| match &e.data {
            FenceUndoData::Deltas(_) => 0,
            FenceUndoData::FullClassSnapshot(s) => s.len(),
        })
        .sum()
}

fn total_fence_snapshots(stack: &[UndoSnapshot]) -> usize {
    stack
        .iter()
        .filter_map(|s| s.fence_undo.as_ref())
        .filter(|e| matches!(e.data, FenceUndoData::FullClassSnapshot(_)))
        .count()
}

fn prune_fence_undo_budget(
    stack: &mut Vec<UndoSnapshot>,
    max_deltas: usize,
    max_snapshot_bytes: usize,
    max_snapshots: usize,
) {
    while stack.len() > 1
        && (total_fence_deltas(stack) > max_deltas
            || total_fence_snapshot_bytes(stack) > max_snapshot_bytes
            || total_fence_snapshots(stack) > max_snapshots)
    {
        stack.remove(0);
    }
}

/// Interactive state for the `Fence (X)` 2D polygon crop & reclassify tool.
#[derive(Debug, Clone)]
pub(crate) struct FenceState {
    pub(crate) active: bool,
    pub(crate) polygon_xy: Vec<[f64; 2]>,
    pub(crate) preview_z_world: Option<f64>,
    pub(crate) target_class: u8,
}

impl Default for FenceState {
    fn default() -> Self {
        Self {
            active: false,
            polygon_xy: Vec::new(),
            preview_z_world: None,
            target_class: FENCE_NOISE_CLASS,
        }
    }
}

impl FenceState {
    pub(crate) fn clear_polygon(&mut self) {
        self.polygon_xy.clear();
        self.preview_z_world = None;
    }

    pub(crate) fn reset(&mut self) {
        self.active = false;
        self.clear_polygon();
        self.target_class = FENCE_NOISE_CLASS;
    }

    pub(crate) fn push_vertex(&mut self, world_xyz: [f64; 3]) {
        self.polygon_xy.push([world_xyz[0], world_xyz[1]]);
        self.preview_z_world = Some(world_xyz[2]);
    }

    pub(crate) fn preview_z_local(&self, min_z: f32, max_z: f32, origin_z: f64) -> f32 {
        match self.preview_z_world {
            Some(wz) if wz.is_finite() => (wz - origin_z) as f32 + 0.08,
            _ => (min_z + max_z) * 0.5,
        }
    }
}

fn target_class_label(code: u8) -> String {
    FENCE_TARGET_CLASSES
        .iter()
        .find(|(c, _)| *c == code)
        .map(|(_, label)| (*label).to_string())
        .unwrap_or_else(|| format!("Class {}", code))
}

pub(crate) fn target_class_status_label(code: u8) -> String {
    match FENCE_TARGET_CLASSES.iter().find(|(c, _)| *c == code) {
        Some((_, label)) => {
            let name = label.split_once(' ').map(|(_, rest)| rest).unwrap_or(label);
            format!("Class {} ({})", code, name)
        }
        None => format!("Class {}", code),
    }
}

fn parse_polygon_xy(params: &Value) -> Result<Vec<[f64; 2]>, &'static str> {
    let Some(arr) = params.get("polygon_xy").and_then(|v| v.as_array()) else {
        return Err(ERR_FENCE_MISSING_POLYGON);
    };
    if arr.len() < 3 {
        return Err(ERR_FENCE_TOO_FEW_VERTICES);
    }
    if arr.len() > MAX_FENCE_VERTICES {
        return Err(ERR_TOO_MANY_FENCE_VERTICES);
    }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(pair) = item.as_array() else {
            return Err(ERR_FENCE_MISSING_POLYGON);
        };
        if pair.len() != 2 {
            return Err(ERR_FENCE_MISSING_POLYGON);
        }
        let (Some(x), Some(y)) = (pair[0].as_f64(), pair[1].as_f64()) else {
            return Err(ERR_FENCE_NON_FINITE);
        };
        if !x.is_finite() || !y.is_finite() {
            return Err(ERR_FENCE_NON_FINITE);
        }
        out.push([x, y]);
    }
    Ok(out)
}

impl PccApp {
    pub(crate) fn capture_undo_snapshot(&self, fence_undo: Option<FenceUndoEntry>) -> UndoSnapshot {
        let ov = self.overlay_dxf.as_ref();
        UndoSnapshot {
            overlay_polylines: ov.map(|d| d.polylines.clone()),
            overlay_points: ov.map(|d| d.points.clone()),
            overlay_header_comment: ov.and_then(|d| d.header_comment.clone()),
            drafted_polylines: self.drafted_polylines.clone(),
            added_points: self.added_points.clone(),
            qa_flags: self.qa_queue.flags.clone(),
            feature_reviews: self.feature_reviews.clone(),
            active_feature_id: self.active_feature_id.clone(),
            fence_undo,
            cloud_restore: None,
            cloud_edit_undo: None,
            cloud_geom: None,
            scalar_display_undo: None,
            scalar_field_undo: None,
        }
    }

    fn release_stale_gpu_arcs(&mut self) -> (bool, bool) {
        let had_upload = self
            .pending_gpu_upload
            .as_ref()
            .is_some_and(|u| Arc::ptr_eq(u, &self.cloud.points));
        let had_lod = self
            .pending_gpu_lod_rebuild
            .as_ref()
            .is_some_and(|l| Arc::ptr_eq(l, &self.cloud.points));
        if had_upload {
            self.pending_gpu_upload = None;
        }
        if had_lod {
            self.pending_gpu_lod_rebuild = None;
        }
        (had_upload, had_lod)
    }

    fn restore_gpu_arcs(&mut self, (had_upload, had_lod): (bool, bool)) {
        if had_upload {
            self.pending_gpu_upload = Some(Arc::clone(&self.cloud.points));
        }
        if had_lod {
            self.pending_gpu_lod_rebuild = Some(Arc::clone(&self.cloud.points));
        }
    }

    pub(crate) fn swap_fence_undo(&mut self, entry: FenceUndoEntry) -> FenceUndoEntry {
        let hide_bit = 1u32 << (FENCE_NOISE_CLASS as u32);
        let inverse_noise_bit = entry.changed_noise_mask_bit.map(|target_visible| {
            let currently_visible = (self.class_mask & hide_bit) != 0;
            if target_visible {
                self.class_mask |= hide_bit;
            } else {
                self.class_mask &= !hide_bit;
            }
            currently_visible
        });
        // Drop stale pending upload/LOD Arc clones before `Arc::make_mut` so
        // consecutive edits/undos mutate in place instead of cloning the full buffer.
        let had_arcs = self.release_stale_gpu_arcs();
        let (inverse_data, changed_count) = match entry.data {
            FenceUndoData::Deltas(deltas) => {
                let pts = Arc::make_mut(&mut self.cloud.points);
                let inverse_deltas = swap_fence_deltas(pts, &deltas);
                let count = inverse_deltas.len();
                (FenceUndoData::Deltas(inverse_deltas), count)
            }
            FenceUndoData::FullClassSnapshot(mut snapshot) => {
                let pts = Arc::make_mut(&mut self.cloud.points);
                let count = swap_fence_class_snapshot(pts, &mut snapshot);
                (FenceUndoData::FullClassSnapshot(snapshot), count)
            }
        };
        if changed_count > 0 {
            self.sync_cloud_classification_buffers();
            self.invalidate_spatial_index();
            self.schedule_spatial_index_build();
        } else {
            self.restore_gpu_arcs(had_arcs);
        }
        FenceUndoEntry {
            data: inverse_data,
            changed_noise_mask_bit: inverse_noise_bit,
        }
    }

    pub(crate) fn sync_cloud_classification_buffers(&mut self) {
        self.class_counts = compute_class_counts(&self.cloud.points);
        self.cloud.has_classifications =
            self.cloud.has_classifications || self.class_counts[2..].iter().any(|&c| c > 0);
        // Always replace any prior pending upload/LOD Arc references cleanly; callers
        // drop stale slots before `Arc::make_mut` to avoid full-buffer clones.
        self.pending_gpu_upload = Some(Arc::clone(&self.cloud.points));
        self.pending_gpu_lod_rebuild = Some(Arc::clone(&self.cloud.points));
    }

    pub(crate) fn deactivate_fence(&mut self) {
        let had_polygon = !self.fence.polygon_xy.is_empty();
        self.fence.reset();
        if had_polygon {
            self.refresh_lines();
        }
    }

    pub(crate) fn can_undo_fence(&self) -> bool {
        self.undo_stack
            .last()
            .is_some_and(|snap| snap.fence_undo.is_some())
    }

    pub(crate) fn toggle_fence_mode(&mut self) {
        self.fence.active = !self.fence.active;
        if self.fence.active {
            self.measure_mode = false;
            self.draft_mode = false;
            self.drop_point_mode = false;
            self.inline_edit.clear_active_tools();
            self.status_msg = format!(
                "Fence mode ON (X) · Click vertices in 3D, Enter to reclassify -> {}, Esc to clear",
                target_class_status_label(self.fence.target_class)
            );
        } else {
            self.fence.clear_polygon();
            self.refresh_lines();
            self.status_msg = "Fence mode OFF".into();
        }
    }

    pub(crate) fn execute_fence_action(
        &mut self,
        polygon_xy: &[[f64; 2]],
        action: FenceAction,
    ) -> Result<(usize, u8, bool), String> {
        self.execute_fence_action_with_budget(
            polygon_xy,
            action,
            MAX_FENCE_UNDO_DELTAS,
            MAX_FENCE_SNAPSHOT_BYTES,
            MAX_FENCE_SNAPSHOTS,
        )
    }

    fn execute_fence_action_with_budget(
        &mut self,
        polygon_xy: &[[f64; 2]],
        action: FenceAction,
        max_deltas: usize,
        max_snapshot_bytes: usize,
        max_snapshots: usize,
    ) -> Result<(usize, u8, bool), String> {
        if self.loading.is_some() {
            return Err(ERR_FENCE_LOADING.into());
        }
        let prev_mask = self.class_mask;
        let slice_bounds = self
            .slice
            .enabled
            .then_some((self.slice.min, self.slice.max));
        let origin = self.cloud.origin_world;
        let n = self.cloud.points.len();
        // Validate and count affected points read-only before mutating or allocating undo buffers.
        let affected_count = count_world_xy_fence_affected(
            &self.cloud.points,
            origin,
            polygon_xy,
            prev_mask,
            slice_bounds,
            action,
        )
        .map_err(|e| e.to_string())?;
        let need_snapshot =
            affected_count > 0 && (affected_count > n / 8 || affected_count > max_deltas);
        if need_snapshot && n > max_snapshot_bytes {
            return Err(ERR_FENCE_UNDO_BUDGET_EXCEEDED.into());
        }
        let target_cls = action.target_class();
        let hide_bit = 1u32 << (FENCE_NOISE_CLASS as u32);
        let changed_noise_mask_bit =
            (action.is_hide_action() && (prev_mask & hide_bit) != 0).then_some(true);
        let mask_changes = changed_noise_mask_bit.is_some();
        if affected_count > 0 || mask_changes {
            // Drop stale pending upload/LOD Arc clones before `Arc::make_mut` so
            // consecutive edits mutate in place instead of cloning the full buffer.
            let had_arcs = self.release_stale_gpu_arcs();
            let (undo_data, applied_count) = if affected_count == 0 {
                (FenceUndoData::Deltas(Vec::new()), 0)
            } else if need_snapshot {
                let snapshot = capture_fence_class_snapshot(&self.cloud.points);
                let applied = {
                    let pts = Arc::make_mut(&mut self.cloud.points);
                    apply_world_xy_fence_in_place(
                        pts,
                        origin,
                        polygon_xy,
                        prev_mask,
                        slice_bounds,
                        action,
                    )
                };
                match applied {
                    Ok(c) => (FenceUndoData::FullClassSnapshot(snapshot), c),
                    Err(e) => {
                        self.restore_gpu_arcs(had_arcs);
                        return Err(e.to_string());
                    }
                }
            } else {
                let res = {
                    let pts = Arc::make_mut(&mut self.cloud.points);
                    apply_world_xy_fence(pts, origin, polygon_xy, prev_mask, slice_bounds, action)
                };
                match res {
                    Ok(r) => (FenceUndoData::Deltas(r.deltas), r.affected_count),
                    Err(e) => {
                        self.restore_gpu_arcs(had_arcs);
                        return Err(e.to_string());
                    }
                }
            };
            self.undo_stack
                .push(self.capture_undo_snapshot(Some(FenceUndoEntry {
                    data: undo_data,
                    changed_noise_mask_bit,
                })));
            if self.undo_stack.len() > MAX_UNDO_HISTORY {
                self.undo_stack.remove(0);
            }
            prune_fence_undo_budget(
                &mut self.undo_stack,
                max_deltas,
                max_snapshot_bytes,
                max_snapshots,
            );
            self.redo_stack.clear();
            self.invalidate_spatial_index();
            self.schedule_spatial_index_build();
            if action.is_hide_action() {
                self.class_mask &= !hide_bit;
            }
            if applied_count > 0 {
                self.sync_cloud_classification_buffers();
            } else {
                self.restore_gpu_arcs(had_arcs);
            }
        }
        let undo_note = if affected_count > 0 || mask_changes {
            " (Undo restores exact classes)"
        } else {
            ""
        };
        self.status_msg = match action {
            FenceAction::Reclassify(cls) => format!(
                "Fence reclassified {} pts to {}{}",
                affected_count,
                target_class_label(cls),
                undo_note
            ),
            FenceAction::HideInside => format!(
                "Fence: Hide Inside (→ Class 7 Noise; points remain in cloud & exports unless masked) — {} pts{}",
                affected_count, undo_note
            ),
            FenceAction::HideOutside => format!(
                "Fence: Crop Outside (→ Class 7 Noise; points remain in cloud & exports unless masked) — {} pts{}",
                affected_count, undo_note
            ),
        };
        Ok((affected_count, target_cls, true))
    }

    pub(crate) fn undo_last_fence(&mut self) -> Result<(), &'static str> {
        if !self.can_undo_fence() {
            return Err(ERR_FENCE_EMPTY_UNDO);
        }
        if self.undo() {
            self.status_msg = "Fence edit undone — restored original ASPRS classes".into();
            Ok(())
        } else {
            Err(ERR_FENCE_EMPTY_UNDO)
        }
    }

    pub(crate) fn handle_rpc_fence(&mut self, id: Value, params: &Value) -> Option<Value> {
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

        let Some(action_raw) = params.get("action").and_then(|v| v.as_str()) else {
            return err(-32602, ERR_FENCE_INVALID_ACTION);
        };
        let action_key = action_raw.trim().to_ascii_lowercase();
        if action_key == "undo" {
            return match self.undo_last_fence() {
                Ok(()) => ok(json!({
                    "action": "undo",
                    "undone": true,
                    "undo_depth": self.undo_stack.len(),
                    "class_mask": self.class_mask,
                    "class_counts": self.class_counts.to_vec(),
                    "has_classifications": self.cloud.has_classifications,
                })),
                Err(msg) => err(-32000, msg),
            };
        }

        let action = match action_key.as_str() {
            "reclassify" => match params.get("target_class").and_then(|v| v.as_i64()) {
                Some(c) if (0..=31).contains(&c) => FenceAction::Reclassify(c as u8),
                Some(_) => return err(-32602, ERR_FENCE_INVALID_CLASS),
                None => return err(-32602, ERR_FENCE_MISSING_TARGET_CLASS),
            },
            "hide_inside" => FenceAction::HideInside,
            "hide_outside" => FenceAction::HideOutside,
            _ => return err(-32602, ERR_FENCE_INVALID_ACTION),
        };

        let polygon_xy = match parse_polygon_xy(params) {
            Ok(poly) => poly,
            Err(msg) => return err(-32602, msg),
        };

        match self.execute_fence_action(&polygon_xy, action) {
            Ok((affected_count, target_class, undoable)) => {
                self.agent_toast = Some((
                    format!("Fence {} ({} pts)", action_key, affected_count),
                    Instant::now(),
                ));
                ok(json!({
                    "action": action_key,
                    "target_class": target_class,
                    "affected_count": affected_count,
                    "undoable": undoable,
                    "undo_depth": self.undo_stack.len(),
                    "class_mask": self.class_mask,
                    "class_counts": self.class_counts.to_vec(),
                    "has_classifications": self.cloud.has_classifications,
                }))
            }
            Err(msg) => err(-32000, &msg),
        }
    }

    pub(crate) fn draw_fence_hud(&mut self, ctx: &egui::Context, viewport_rect: egui::Rect) {
        if !self.fence.active {
            return;
        }
        let pos = egui::pos2(viewport_rect.center().x, viewport_rect.bottom() - 62.0);
        let ready = self.fence.polygon_xy.len() >= 3;
        let can_undo = self.can_undo_fence();
        let mut pending_action: Option<FenceAction> = None;
        let mut undo_clicked = false;
        let mut clear_clicked = false;
        let mut close_clicked = false;
        let mut select_inside_clicked = false;
        let mut segment_inside_clicked = false;

        egui::Area::new(egui::Id::new("pcc_fence_hud"))
            .pivot(egui::Align2::CENTER_BOTTOM)
            .fixed_pos(pos)
            .order(theme::HUD_OVERLAY_ORDER)
            .show(ctx, |ui| {
                theme::glass_frame()
                    .stroke(egui::Stroke::new(1.2_f32, theme::ACCENT_AMBER))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;
                            ui.label(
                                egui::RichText::new(format!(
                                    "FENCE ({} pts)",
                                    self.fence.polygon_xy.len()
                                ))
                                .small()
                                .strong()
                                .color(theme::ACCENT_AMBER),
                            );
                            egui::ComboBox::from_id_salt("pcc_fence_target_class")
                                .selected_text(target_class_label(self.fence.target_class))
                                .width(112.0)
                                .show_ui(ui, |ui| {
                                    for &(code, label) in FENCE_TARGET_CLASSES {
                                        ui.selectable_value(
                                            &mut self.fence.target_class,
                                            code,
                                            label,
                                        );
                                    }
                                });
                            if ui
                                .add_enabled(
                                    ready,
                                    theme::accent_button(
                                        "Reclassify",
                                        theme::ACCENT_CYAN,
                                        theme::INK_ON_CYAN,
                                    ),
                                )
                                .on_hover_text(format!(
                                    "Reclassify visible points inside fence -> {} (Enter)",
                                    target_class_status_label(self.fence.target_class)
                                ))
                                .clicked()
                            {
                                pending_action =
                                    Some(FenceAction::Reclassify(self.fence.target_class));
                            }
                            if ui
                                .add_enabled(
                                    ready,
                                    theme::pill_button("Hide Inside (→ Class 7 Noise)", false),
                                )
                                .on_hover_text(
                                    "Hide Inside (→ Class 7 Noise; points remain in cloud & exports unless masked). Undo restores exact prior classes.",
                                )
                                .clicked()
                            {
                                pending_action = Some(FenceAction::HideInside);
                            }
                            if ui
                                .add_enabled(
                                    ready,
                                    theme::pill_button("Crop Outside (→ Class 7 Noise)", false),
                                )
                                .on_hover_text(
                                    "Crop Outside (→ Class 7 Noise; points remain in cloud & exports unless masked). Undo restores exact prior classes.",
                                )
                                .clicked()
                            {
                                pending_action = Some(FenceAction::HideOutside);
                            }
                            if ui
                                .add_enabled(ready, theme::pill_button("Select Inside", false))
                                .on_hover_text("Select visible points inside the fence")
                                .clicked()
                            {
                                select_inside_clicked = true;
                            }
                            if ui
                                .add_enabled(ready, theme::pill_button("Segment Inside", false))
                                .on_hover_text(
                                    "Write points inside the fence to a new cloud and leave the source intact",
                                )
                                .clicked()
                            {
                                segment_inside_clicked = true;
                            }
                            if ui
                                .add_enabled(can_undo, theme::pill_button("Undo Fence", false))
                                .on_hover_text("Restore original ASPRS classes from last fence edit")
                                .clicked()
                            {
                                undo_clicked = true;
                            }
                            if ui
                                .add_enabled(
                                    !self.fence.polygon_xy.is_empty(),
                                    egui::Button::new("Clear"),
                                )
                                .on_hover_text("Clear fence polygon vertices (Esc)")
                                .clicked()
                            {
                                clear_clicked = true;
                            }
                            if ui.small_button("Close (X)").clicked() {
                                close_clicked = true;
                            }
                        });
                    });
            });

        if let Some(action) = pending_action {
            let poly = self.fence.polygon_xy.clone();
            match self.execute_fence_action(&poly, action) {
                Ok(_) => {
                    self.fence.clear_polygon();
                    self.refresh_lines();
                }
                Err(msg) => {
                    self.status_msg = format!("Fence error: {}", msg);
                }
            }
        } else if select_inside_clicked {
            if let Err(msg) = self.select_points_from_fence() {
                self.status_msg = format!("Fence error: {msg}");
            }
        } else if segment_inside_clicked {
            let poly = self.fence.polygon_xy.clone();
            match self.segment_by_world_polygon(&poly, pcc_core::SegmentKeep::Inside, false) {
                Ok(_) => {
                    self.fence.clear_polygon();
                    self.refresh_lines();
                }
                Err(msg) => self.status_msg = format!("Segment error: {msg}"),
            }
        } else if undo_clicked {
            if let Err(msg) = self.undo_last_fence() {
                self.status_msg = msg.into();
            }
        } else if clear_clicked {
            self.fence.clear_polygon();
            self.refresh_lines();
            self.status_msg = "Cleared fence polygon".into();
        } else if close_clicked {
            self.fence.reset();
            self.refresh_lines();
            self.status_msg = "Fence mode OFF".into();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;
    use pcc_core::CloudPointGpu;

    #[test]
    fn rpc_fence_edit_reclassify_hide_and_undo_redo_cycle() {
        let mut app = test_app(false);
        let o = app.cloud.origin_world;
        // Replace cloud with a small deterministic 6-point cloud.
        app.cloud.points = Arc::new(vec![
            CloudPointGpu::new([1.0, 1.0, 0.0], 0.5, [255, 255, 255, 255], 1),
            CloudPointGpu::new([2.0, 2.0, 0.0], 0.5, [255, 255, 255, 255], 2),
            CloudPointGpu::new([3.0, 1.0, 0.0], 0.5, [255, 255, 255, 255], 5),
            CloudPointGpu::new([8.0, 8.0, 0.0], 0.5, [255, 255, 255, 255], 6),
        ]);
        app.class_counts = compute_class_counts(&app.cloud.points);
        app.cloud.has_classifications = true;
        app.class_mask = u32::MAX;

        let poly = json!([
            [o.x, o.y],
            [o.x + 5.0, o.y],
            [o.x + 5.0, o.y + 5.0],
            [o.x, o.y + 5.0],
        ]);

        // Reclassify inside points to Road (11)
        let resp = app
            .handle_control_rpc(
                json!(1),
                "pcc.fence_edit",
                &json!({ "polygon_xy": poly, "action": "reclassify", "target_class": 11 }),
            )
            .expect("rpc response");
        assert_eq!(resp["result"]["affected_count"], 3);
        assert_eq!(app.cloud.points[0].classification(), 11);
        assert_eq!(app.cloud.points[1].classification(), 11);
        assert_eq!(app.cloud.points[2].classification(), 11);
        assert_eq!(app.cloud.points[3].classification(), 6);
        assert_eq!(app.class_counts[11], 3);
        assert!(app.pending_gpu_upload.is_some());

        // Undo via RPC restores exact prior classes
        let undo_resp = app
            .handle_control_rpc(json!(2), "pcc.fence_edit", &json!({ "action": "undo" }))
            .expect("undo response");
        assert_eq!(undo_resp["result"]["undone"], true);
        assert_eq!(app.cloud.points[0].classification(), 1);
        assert_eq!(app.cloud.points[1].classification(), 2);
        assert_eq!(app.cloud.points[2].classification(), 5);
        assert_eq!(app.cloud.points[3].classification(), 6);

        // Redo via workspace redo() re-applies Road (11)
        assert!(app.redo());
        assert_eq!(app.cloud.points[0].classification(), 11);
        assert_eq!(app.cloud.points[2].classification(), 11);

        // HideOutside maps outside point to Class 7 Noise and clears bit 7 in class_mask
        let hide_resp = app
            .handle_control_rpc(
                json!(3),
                "pcc.fence_edit",
                &json!({ "polygon_xy": poly, "action": "hide_outside" }),
            )
            .expect("hide response");
        assert_eq!(hide_resp["result"]["affected_count"], 1);
        assert_eq!(hide_resp["result"]["target_class"], FENCE_NOISE_CLASS);
        assert_eq!(app.cloud.points[3].classification(), FENCE_NOISE_CLASS);
        assert_eq!(app.class_mask & (1u32 << FENCE_NOISE_CLASS), 0);

        // Undo hide restores class 6 and class_mask bit 7
        assert!(app.undo());
        assert_eq!(app.cloud.points[3].classification(), 6);
        assert_ne!(app.class_mask & (1u32 << FENCE_NOISE_CLASS), 0);
    }

    #[test]
    fn rpc_fence_edit_rejects_invalid_inputs_with_shared_constants() {
        let mut app = test_app(false);

        let r_action = app
            .handle_control_rpc(json!(1), "pcc.fence_edit", &json!({ "action": "explode" }))
            .expect("response");
        assert_eq!(r_action["error"]["message"], ERR_FENCE_INVALID_ACTION);

        let r_empty_undo = app
            .handle_control_rpc(json!(2), "pcc.fence_edit", &json!({ "action": "undo" }))
            .expect("response");
        assert_eq!(r_empty_undo["error"]["message"], ERR_FENCE_EMPTY_UNDO);

        let r_missing_cls = app
            .handle_control_rpc(
                json!(3),
                "pcc.fence_edit",
                &json!({ "action": "reclassify", "polygon_xy": [[0,0],[1,0],[0,1]] }),
            )
            .expect("response");
        assert_eq!(
            r_missing_cls["error"]["message"],
            ERR_FENCE_MISSING_TARGET_CLASS
        );

        let r_bad_cls = app
            .handle_control_rpc(
                json!(4),
                "pcc.fence_edit",
                &json!({ "action": "reclassify", "target_class": 32, "polygon_xy": [[0,0],[1,0],[0,1]] }),
            )
            .expect("response");
        assert_eq!(r_bad_cls["error"]["message"], ERR_FENCE_INVALID_CLASS);

        let r_few = app
            .handle_control_rpc(
                json!(5),
                "pcc.fence_edit",
                &json!({ "action": "hide_inside", "polygon_xy": [[0,0],[1,0]] }),
            )
            .expect("response");
        assert_eq!(r_few["error"]["message"], ERR_FENCE_TOO_FEW_VERTICES);

        let r_non_num = app
            .handle_control_rpc(
                json!(6),
                "pcc.fence_edit",
                &json!({ "action": "hide_inside", "polygon_xy": [[0,0],["bad",0],[0,1]] }),
            )
            .expect("response");
        assert_eq!(r_non_num["error"]["message"], ERR_FENCE_NON_FINITE);

        let too_many: Vec<[f64; 2]> = (0..=MAX_FENCE_VERTICES)
            .map(|i| [i as f64, (i % 2) as f64])
            .collect();
        let r_too_many = app
            .handle_control_rpc(
                json!(7),
                "pcc.fence_edit",
                &json!({ "action": "hide_inside", "polygon_xy": too_many }),
            )
            .expect("response");
        assert_eq!(r_too_many["error"]["message"], ERR_TOO_MANY_FENCE_VERTICES);
    }

    #[test]
    fn hotkey_x_toggles_fence_and_clears_other_modes() {
        let mut app = test_app(false);
        app.measure_mode = true;
        app.draft_mode = true;
        app.drop_point_mode = true;

        app.handle_unmodified_key(egui::Key::X, egui::Modifiers::NONE);
        assert!(app.fence.active);
        assert!(!app.measure_mode);
        assert!(!app.draft_mode);
        assert!(!app.drop_point_mode);

        app.fence.push_vertex([0.0, 0.0, 0.0]);
        assert_eq!(app.fence.polygon_xy.len(), 1);
        app.handle_unmodified_key(egui::Key::Escape, egui::Modifiers::NONE);
        assert!(app.fence.polygon_xy.is_empty());
        assert!(app.fence.active);

        app.handle_unmodified_key(egui::Key::Escape, egui::Modifiers::NONE);
        assert!(!app.fence.active);
    }

    #[test]
    fn undo_fence_preserves_unrelated_class_mask_changes() {
        let mut app = test_app(false);
        let o = app.cloud.origin_world;
        app.cloud.points = Arc::new(vec![
            CloudPointGpu::new([1.0, 1.0, 0.0], 0.5, [255, 255, 255, 255], 1),
            CloudPointGpu::new([8.0, 8.0, 0.0], 0.5, [255, 255, 255, 255], 6),
        ]);
        app.class_counts = compute_class_counts(&app.cloud.points);
        app.cloud.has_classifications = true;
        app.class_mask = u32::MAX;

        let poly = [
            [o.x, o.y],
            [o.x + 5.0, o.y],
            [o.x + 5.0, o.y + 5.0],
            [o.x, o.y + 5.0],
        ];
        app.execute_fence_action(&poly, FenceAction::Reclassify(11))
            .expect("reclassify ok");
        assert_eq!(app.cloud.points[0].classification(), 11);

        // User hides unrelated Class 2 after reclassify; Undo must keep bit 2 cleared.
        let bit2 = 1u32 << 2;
        app.class_mask &= !bit2;
        assert!(app.undo());
        assert_eq!(app.cloud.points[0].classification(), 1);
        assert_eq!(app.class_mask & bit2, 0, "unrelated Class 2 bit cleared");

        // HideOutside toggles bit 7 only; Undo restores bit 7 while preserving bit 2 cleared.
        let bit7 = 1u32 << FENCE_NOISE_CLASS;
        app.execute_fence_action(&poly, FenceAction::HideOutside)
            .expect("hide outside ok");
        assert_eq!(app.class_mask & bit7, 0);
        assert_eq!(app.class_mask & bit2, 0);

        assert!(app.undo());
        assert_eq!(app.cloud.points[1].classification(), 6);
        assert_ne!(app.class_mask & bit7, 0, "Class 7 bit restored");
        assert_eq!(app.class_mask & bit2, 0, "Class 2 bit still cleared");

        assert!(app.redo());
        assert_eq!(app.cloud.points[1].classification(), FENCE_NOISE_CLASS);
        assert_eq!(app.class_mask & bit7, 0, "Class 7 bit re-hidden on redo");
        assert_eq!(
            app.class_mask & bit2,
            0,
            "Class 2 bit still cleared on redo"
        );
    }

    #[test]
    fn fence_undo_after_demo_reload_is_rejected_or_stack_cleared() {
        let mut app = test_app(false);
        let o = app.cloud.origin_world;
        app.cloud.points = Arc::new(vec![
            CloudPointGpu::new([1.0, 1.0, 0.0], 0.5, [255, 255, 255, 255], 1),
            CloudPointGpu::new([2.0, 2.0, 0.0], 0.5, [255, 255, 255, 255], 2),
        ]);
        app.class_counts = compute_class_counts(&app.cloud.points);
        app.cloud.has_classifications = true;
        app.class_mask = u32::MAX;

        let poly = [
            [o.x, o.y],
            [o.x + 5.0, o.y],
            [o.x + 5.0, o.y + 5.0],
            [o.x, o.y + 5.0],
        ];
        app.execute_fence_action(&poly, FenceAction::Reclassify(11))
            .expect("reclassify ok");
        assert!(app.can_undo_fence());

        // Reloading built-in demo must clear fence undo/redo so stale indices cannot mutate demo.
        app.execute_command("demo");
        assert!(app.undo_stack.is_empty());
        assert!(app.redo_stack.is_empty());
        assert!(!app.can_undo_fence());
        assert_eq!(app.undo_last_fence(), Err(ERR_FENCE_EMPTY_UNDO));
    }

    #[test]
    fn fence_undo_after_workspace_load_is_cleared() {
        let mut app = test_app(false);
        let o = app.cloud.origin_world;
        app.cloud.points = Arc::new(vec![CloudPointGpu::new(
            [1.0, 1.0, 0.0],
            0.5,
            [255, 255, 255, 255],
            1,
        )]);
        app.class_counts = compute_class_counts(&app.cloud.points);
        app.cloud.has_classifications = true;
        app.class_mask = u32::MAX;

        let ws_path = std::env::temp_dir().join(format!(
            "pcc_fence_ws_{}_{}.pcc.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        app.save_workspace_to_path(&ws_path)
            .expect("save workspace ok");

        let poly = [
            [o.x, o.y],
            [o.x + 5.0, o.y],
            [o.x + 5.0, o.y + 5.0],
            [o.x, o.y + 5.0],
        ];
        app.execute_fence_action(&poly, FenceAction::Reclassify(11))
            .expect("reclassify ok");
        assert!(app.can_undo_fence());

        app.load_workspace_from_path(&ws_path)
            .expect("load workspace ok");
        assert!(app.undo_stack.is_empty());
        assert!(app.redo_stack.is_empty());
        assert!(!app.can_undo_fence());
        let _ = std::fs::remove_file(&ws_path);
    }

    #[test]
    fn fence_undo_delta_cap_prunes_old_entries() {
        let app = test_app(false);
        let mk = |n: u32| {
            app.capture_undo_snapshot(Some(FenceUndoEntry {
                data: FenceUndoData::Deltas((0..n).map(|i| FenceDelta::new(i, 1)).collect()),
                changed_noise_mask_bit: None,
            }))
        };
        let mk_snap = |len: usize| {
            app.capture_undo_snapshot(Some(FenceUndoEntry {
                data: FenceUndoData::FullClassSnapshot(vec![2u8; len]),
                changed_noise_mask_bit: None,
            }))
        };
        let mut stack = vec![mk(3), mk(3), mk(3)];
        prune_fence_undo_budget(&mut stack, 6, 64, 1);
        assert_eq!(stack.len(), 2);
        assert_eq!(total_fence_deltas(&stack), 6);

        // Single newest entry larger than cap stays alone so prune never panics or empties itself.
        let mut stack2 = vec![mk(2), mk(10)];
        prune_fence_undo_budget(&mut stack2, 6, 64, 1);
        assert_eq!(stack2.len(), 1);
        assert_eq!(total_fence_deltas(&stack2), 10);

        // Snapshot count cap (max 1) evicts older snapshot while keeping latest snapshot.
        let mut stack3 = vec![mk_snap(8), mk(2), mk_snap(8)];
        prune_fence_undo_budget(&mut stack3, 10, 64, 1);
        assert_eq!(total_fence_snapshots(&stack3), 1);
        assert_eq!(total_fence_snapshot_bytes(&stack3), 8);
        assert_eq!(stack3.len(), 2);
    }

    #[test]
    fn cap_exceeding_hide_outside_uses_full_snapshot_and_is_undoable() {
        let mut app = test_app(false);
        let o = app.cloud.origin_world;
        let orig_classes = [1u8, 2, 5, 6, 11, 2, 6, 5];
        app.cloud.points = Arc::new(vec![
            CloudPointGpu::new([1.0, 1.0, 0.0], 0.5, [255, 255, 255, 255], orig_classes[0]),
            CloudPointGpu::new([8.0, 8.0, 0.0], 0.5, [255, 255, 255, 255], orig_classes[1]),
            CloudPointGpu::new([9.0, 1.0, 0.0], 0.5, [255, 255, 255, 255], orig_classes[2]),
            CloudPointGpu::new([1.0, 9.0, 0.0], 0.5, [255, 255, 255, 255], orig_classes[3]),
            CloudPointGpu::new(
                [12.0, 12.0, 0.0],
                0.5,
                [255, 255, 255, 255],
                orig_classes[4],
            ),
            CloudPointGpu::new([15.0, 2.0, 0.0], 0.5, [255, 255, 255, 255], orig_classes[5]),
            CloudPointGpu::new([2.0, 15.0, 0.0], 0.5, [255, 255, 255, 255], orig_classes[6]),
            CloudPointGpu::new(
                [20.0, 20.0, 0.0],
                0.5,
                [255, 255, 255, 255],
                orig_classes[7],
            ),
        ]);
        app.class_counts = compute_class_counts(&app.cloud.points);
        app.cloud.has_classifications = true;
        app.class_mask = u32::MAX;

        let poly = [
            [o.x, o.y],
            [o.x + 5.0, o.y],
            [o.x + 5.0, o.y + 5.0],
            [o.x, o.y + 5.0],
        ];
        // Delta cap of 2 is strictly below the 7 affected outside points, so it MUST fall back
        // to FullClassSnapshot (8 bytes = 1 B/pt) instead of dropping undo history!
        let (affected, target_cls, undoable) = app
            .execute_fence_action_with_budget(&poly, FenceAction::HideOutside, 2, 16, 1)
            .expect("snapshot fallback succeeds");
        assert_eq!(affected, 7);
        assert_eq!(target_cls, FENCE_NOISE_CLASS);
        assert!(undoable);
        assert_eq!(app.class_mask & (1u32 << FENCE_NOISE_CLASS), 0);
        assert!(matches!(
            app.undo_stack.last().and_then(|s| s.fence_undo.as_ref()).map(|e| &e.data),
            Some(FenceUndoData::FullClassSnapshot(s)) if s.len() == orig_classes.len()
        ));

        // Undo restores 100% of original ASPRS bytes and Class 7 visibility bit.
        assert!(app.undo());
        for (i, &cls) in orig_classes.iter().enumerate() {
            assert_eq!(app.cloud.points[i].classification(), cls, "idx {i}");
        }
        assert_ne!(app.class_mask & (1u32 << FENCE_NOISE_CLASS), 0);

        // Redo re-applies HideOutside cleanly.
        assert!(app.redo());
        assert_eq!(app.cloud.points[0].classification(), orig_classes[0]);
        for i in 1..orig_classes.len() {
            assert_eq!(app.cloud.points[i].classification(), FENCE_NOISE_CLASS);
        }
        assert_eq!(app.class_mask & (1u32 << FENCE_NOISE_CLASS), 0);

        // When a single edit exceeds max_snapshot_bytes, refuse BEFORE mutating any point.
        assert!(app.undo());
        let err = app
            .execute_fence_action_with_budget(&poly, FenceAction::HideOutside, 2, 4, 1)
            .expect_err("must refuse before mutating when snapshot exceeds budget");
        assert_eq!(err, ERR_FENCE_UNDO_BUDGET_EXCEEDED);
        for (i, &cls) in orig_classes.iter().enumerate() {
            assert_eq!(
                app.cloud.points[i].classification(),
                cls,
                "untouched idx {i}"
            );
        }
        assert_ne!(app.class_mask & (1u32 << FENCE_NOISE_CLASS), 0);
    }

    #[test]
    fn rpc_fence_edit_respects_enabled_slice_box() {
        let mut app = test_app(false);
        let o = app.cloud.origin_world;
        app.cloud.points = Arc::new(vec![
            CloudPointGpu::new([2.0, 2.0, 1.0], 0.5, [255, 255, 255, 255], 2), // inside poly & slice
            CloudPointGpu::new([2.0, 2.0, 9.0], 0.5, [255, 255, 255, 255], 2), // clipped above Z max
            CloudPointGpu::new([2.0, 2.0, -3.0], 0.5, [255, 255, 255, 255], 5), // clipped below Z min
            CloudPointGpu::new([8.0, 8.0, 1.0], 0.5, [255, 255, 255, 255], 6),  // outside poly
        ]);
        app.class_counts = compute_class_counts(&app.cloud.points);
        app.cloud.has_classifications = true;
        app.class_mask = u32::MAX;
        app.slice.enabled = true;
        app.slice.min = [0.0, 0.0, 0.0];
        app.slice.max = [5.0, 5.0, 2.0];

        let poly = json!([
            [o.x, o.y],
            [o.x + 5.0, o.y],
            [o.x + 5.0, o.y + 5.0],
            [o.x, o.y + 5.0],
        ]);
        let resp = app
            .handle_control_rpc(
                json!(1),
                "pcc.fence_edit",
                &json!({ "polygon_xy": poly, "action": "reclassify", "target_class": 11 }),
            )
            .expect("rpc response");
        assert_eq!(resp["result"]["affected_count"], 1);
        assert_eq!(app.cloud.points[0].classification(), 11);
        assert_eq!(app.cloud.points[1].classification(), 2);
        assert_eq!(app.cloud.points[2].classification(), 5);
        assert_eq!(app.cloud.points[3].classification(), 6);

        // HideOutside must also leave points outside the enabled slice box untouched.
        let hide_resp = app
            .handle_control_rpc(
                json!(2),
                "pcc.fence_edit",
                &json!({ "polygon_xy": poly, "action": "hide_outside" }),
            )
            .expect("hide response");
        assert_eq!(hide_resp["result"]["affected_count"], 0);
        assert_eq!(app.cloud.points[1].classification(), 2);
        assert_eq!(app.cloud.points[2].classification(), 5);
        assert_eq!(app.cloud.points[3].classification(), 6);
    }

    #[test]
    fn reclassifying_all_points_to_unclassified_preserves_has_classifications() {
        let mut app = test_app(false);
        let o = app.cloud.origin_world;
        app.cloud.points = Arc::new(vec![
            CloudPointGpu::new([1.0, 1.0, 0.0], 0.5, [255, 255, 255, 255], 2),
            CloudPointGpu::new([2.0, 2.0, 0.0], 0.5, [255, 255, 255, 255], 6),
        ]);
        app.class_counts = compute_class_counts(&app.cloud.points);
        app.cloud.has_classifications = true;
        app.class_mask = u32::MAX;

        let poly = json!([
            [o.x, o.y],
            [o.x + 5.0, o.y],
            [o.x + 5.0, o.y + 5.0],
            [o.x, o.y + 5.0],
        ]);
        let resp = app
            .handle_control_rpc(
                json!(1),
                "pcc.fence_edit",
                &json!({ "polygon_xy": poly, "action": "reclassify", "target_class": 1 }),
            )
            .expect("rpc response");
        assert_eq!(resp["result"]["affected_count"], 2);
        assert_eq!(app.class_counts[1], 2);
        assert!(app.class_counts[2..].iter().all(|&c| c == 0));
        assert!(app.cloud.has_classifications);
        assert_eq!(resp["result"]["has_classifications"], true);
    }

    #[test]
    fn fence_status_text_names_explicit_target_class() {
        let mut app = test_app(false);
        assert_eq!(target_class_status_label(7), "Class 7 (Noise)");
        assert_eq!(target_class_status_label(11), "Class 11 (Road)");
        assert_eq!(target_class_status_label(19), "Class 19");

        app.fence.target_class = 7;
        app.toggle_fence_mode();
        assert!(app
            .status_msg
            .contains("Enter to reclassify -> Class 7 (Noise)"));
        assert!(!app.status_msg.contains("Enter to reclassify,"));
    }

    #[test]
    fn consecutive_fence_edits_reuse_cloud_buffer_without_cloning() {
        let mut app = test_app(false);
        let o = app.cloud.origin_world;
        app.cloud.points = Arc::new(vec![
            CloudPointGpu::new([1.0, 1.0, 0.0], 0.5, [255, 255, 255, 255], 1),
            CloudPointGpu::new([2.0, 2.0, 0.0], 0.5, [255, 255, 255, 255], 2),
        ]);
        app.class_counts = compute_class_counts(&app.cloud.points);
        app.cloud.has_classifications = true;
        app.class_mask = u32::MAX;

        let poly = [
            [o.x, o.y],
            [o.x + 5.0, o.y],
            [o.x + 5.0, o.y + 5.0],
            [o.x, o.y + 5.0],
        ];
        app.execute_fence_action(&poly, FenceAction::Reclassify(11))
            .expect("first edit ok");
        assert!(app.pending_gpu_upload.is_some());
        assert!(app.pending_gpu_lod_rebuild.is_some());
        let ptr_after_first = Arc::as_ptr(&app.cloud.points);

        // Second edit while pending GPU upload/LOD still hold references must mutate in place.
        app.execute_fence_action(&poly, FenceAction::Reclassify(6))
            .expect("second edit ok");
        assert_eq!(Arc::as_ptr(&app.cloud.points), ptr_after_first);

        // Immediate undo while pending GPU upload/LOD still hold references must also mutate in place.
        assert!(app.undo());
        assert_eq!(Arc::as_ptr(&app.cloud.points), ptr_after_first);
        assert_eq!(app.cloud.points[0].classification(), 11);
    }

    #[test]
    fn switching_to_measure_clears_fence_polygon() {
        let mut app = test_app(false);
        app.fence.active = true;
        app.fence.push_vertex([0.0, 0.0, 1.0]);
        app.fence.push_vertex([5.0, 0.0, 1.0]);
        app.fence.push_vertex([2.5, 5.0, 1.0]);

        app.handle_unmodified_key(egui::Key::M, egui::Modifiers::NONE);
        assert!(app.measure_mode);
        assert!(!app.fence.active);
        assert!(app.fence.polygon_xy.is_empty());
        assert!(app.fence.preview_z_world.is_none());

        // Also verify Draft (D), Drop Point (P), command palette, and pcc.measure RPC.
        app.fence.active = true;
        app.fence.push_vertex([1.0, 1.0, 2.0]);
        app.handle_unmodified_key(egui::Key::D, egui::Modifiers::NONE);
        assert!(app.draft_mode);
        assert!(!app.fence.active);
        assert!(app.fence.polygon_xy.is_empty());

        app.fence.active = true;
        app.fence.push_vertex([1.0, 1.0, 2.0]);
        app.handle_unmodified_key(egui::Key::P, egui::Modifiers::NONE);
        assert!(app.drop_point_mode);
        assert!(!app.fence.active);
        assert!(app.fence.polygon_xy.is_empty());

        app.fence.active = true;
        app.fence.push_vertex([1.0, 1.0, 2.0]);
        app.execute_command("measure");
        assert!(!app.fence.active);
        assert!(app.fence.polygon_xy.is_empty());

        app.fence.active = true;
        app.fence.push_vertex([1.0, 1.0, 2.0]);
        let resp =
            app.handle_control_rpc(json!(9), "pcc.measure", &json!({ "measure_mode": true }));
        assert!(resp.is_some());
        assert!(!app.fence.active);
        assert!(app.fence.polygon_xy.is_empty());
    }
}
