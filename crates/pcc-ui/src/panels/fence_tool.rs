use crate::theme;
use crate::viewport::compute_class_counts;
use crate::workspace::{UndoSnapshot, MAX_UNDO_HISTORY};
use crate::PccApp;
use eframe::egui;
use pcc_core::{
    apply_world_xy_fence, swap_fence_deltas, FenceAction, FenceDelta, ERR_FENCE_EMPTY_UNDO,
    ERR_FENCE_INVALID_ACTION, ERR_FENCE_INVALID_CLASS, ERR_FENCE_LOADING,
    ERR_FENCE_MISSING_POLYGON, ERR_FENCE_MISSING_TARGET_CLASS, ERR_FENCE_NON_FINITE,
    ERR_FENCE_TOO_FEW_VERTICES, FENCE_NOISE_CLASS,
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

/// Reversible snapshot stored inside `UndoSnapshot` for fence reclassification / hide edits.
#[derive(Debug, Clone)]
pub(crate) struct FenceUndoEntry {
    pub(crate) deltas: Vec<FenceDelta>,
    /// Tracks only ASPRS Class 7 visibility bit (`1 << 7`) when changed by a hide/crop action.
    /// `None` preserves the entire current `class_mask` untouched on Undo/Redo.
    pub(crate) changed_noise_mask_bit: Option<bool>,
}

fn total_fence_deltas(stack: &[UndoSnapshot]) -> usize {
    stack
        .iter()
        .filter_map(|s| s.fence_undo.as_ref())
        .map(|e| e.deltas.len())
        .sum()
}

fn prune_fence_undo_budget(stack: &mut Vec<UndoSnapshot>, max_deltas: usize) {
    while stack.len() > 1 && total_fence_deltas(stack) > max_deltas {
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

fn parse_polygon_xy(params: &Value) -> Result<Vec<[f64; 2]>, &'static str> {
    let Some(arr) = params.get("polygon_xy").and_then(|v| v.as_array()) else {
        return Err(ERR_FENCE_MISSING_POLYGON);
    };
    if arr.len() < 3 {
        return Err(ERR_FENCE_TOO_FEW_VERTICES);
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
        let inverse_deltas = {
            let pts = Arc::make_mut(&mut self.cloud.points);
            swap_fence_deltas(pts, &entry.deltas)
        };
        if !inverse_deltas.is_empty() {
            self.sync_cloud_classification_buffers();
        } else {
            self.restore_gpu_arcs(had_arcs);
        }
        FenceUndoEntry {
            deltas: inverse_deltas,
            changed_noise_mask_bit: inverse_noise_bit,
        }
    }

    pub(crate) fn sync_cloud_classification_buffers(&mut self) {
        self.class_counts = compute_class_counts(&self.cloud.points);
        self.cloud.has_classifications = self.class_counts[2..].iter().any(|&c| c > 0);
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
            self.status_msg =
                "Fence mode ON (X) · Click vertices in 3D, Enter to apply, Esc to clear".into();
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
        if self.loading.is_some() {
            return Err(ERR_FENCE_LOADING.into());
        }
        let prev_mask = self.class_mask;
        let slice_bounds = self
            .slice
            .enabled
            .then_some((self.slice.min, self.slice.max));
        let origin = self.cloud.origin_world;
        // Drop stale pending upload/LOD Arc clones before `Arc::make_mut` so
        // consecutive edits mutate in place instead of cloning the full buffer.
        let had_arcs = self.release_stale_gpu_arcs();
        let res = {
            let pts = Arc::make_mut(&mut self.cloud.points);
            apply_world_xy_fence(pts, origin, polygon_xy, prev_mask, slice_bounds, action)
        };
        let res = match res {
            Ok(r) => r,
            Err(e) => {
                self.restore_gpu_arcs(had_arcs);
                return Err(e.to_string());
            }
        };
        let target_cls = action.target_class();
        let hide_bit = 1u32 << (FENCE_NOISE_CLASS as u32);
        let changed_noise_mask_bit =
            (action.is_hide_action() && (prev_mask & hide_bit) != 0).then_some(true);
        let mask_changes = changed_noise_mask_bit.is_some();
        let mut undoable = true;
        if res.affected_count > 0 || mask_changes {
            if res.deltas.len() > MAX_FENCE_UNDO_DELTAS {
                // Keep RAM bounded and prevent older undo entries from crossing an unrecorded edit.
                self.undo_stack.clear();
                self.redo_stack.clear();
                undoable = false;
            } else {
                self.undo_stack
                    .push(self.capture_undo_snapshot(Some(FenceUndoEntry {
                        deltas: res.deltas,
                        changed_noise_mask_bit,
                    })));
                if self.undo_stack.len() > MAX_UNDO_HISTORY {
                    self.undo_stack.remove(0);
                }
                prune_fence_undo_budget(&mut self.undo_stack, MAX_FENCE_UNDO_DELTAS);
                self.redo_stack.clear();
            }
            if action.is_hide_action() {
                self.class_mask &= !hide_bit;
            }
            if res.affected_count > 0 {
                self.sync_cloud_classification_buffers();
            } else {
                self.restore_gpu_arcs(had_arcs);
            }
        } else {
            self.restore_gpu_arcs(had_arcs);
        }
        let undo_note = if !undoable {
            format!(
                " — non-undoable: exceeds {} delta cap",
                MAX_FENCE_UNDO_DELTAS
            )
        } else if res.affected_count > 0 || mask_changes {
            " (Undo restores exact classes)".to_string()
        } else {
            String::new()
        };
        self.status_msg = match action {
            FenceAction::Reclassify(cls) => format!(
                "Fence reclassified {} pts to {}{}",
                res.affected_count,
                target_class_label(cls),
                undo_note
            ),
            FenceAction::HideInside => format!(
                "Fence: Hide Inside (→ Class 7 Noise; points remain in cloud & exports unless masked) — {} pts{}",
                res.affected_count, undo_note
            ),
            FenceAction::HideOutside => format!(
                "Fence: Crop Outside (→ Class 7 Noise; points remain in cloud & exports unless masked) — {} pts{}",
                res.affected_count, undo_note
            ),
        };
        Ok((res.affected_count, target_cls, undoable))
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
                                .on_hover_text("Reclassify visible points inside fence (Enter)")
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
                deltas: (0..n).map(|i| FenceDelta::new(i, 1)).collect(),
                changed_noise_mask_bit: None,
            }))
        };
        let mut stack = vec![mk(3), mk(3), mk(3)];
        prune_fence_undo_budget(&mut stack, 6);
        assert_eq!(stack.len(), 2);
        assert_eq!(total_fence_deltas(&stack), 6);

        // Single newest entry larger than cap stays alone so prune never panics or empties itself.
        let mut stack2 = vec![mk(2), mk(10)];
        prune_fence_undo_budget(&mut stack2, 6);
        assert_eq!(stack2.len(), 1);
        assert_eq!(total_fence_deltas(&stack2), 10);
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
