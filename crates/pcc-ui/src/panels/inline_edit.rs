use crate::theme;
use crate::workspace::{FeatureRef, PolylineEditTarget, ReviewFeatureItem, ReviewTab};
use crate::PccApp;
use eframe::egui;
use glam::Vec3;
use pcc_core::{
    feature_id_for_point, move_point, move_polyline_vertex, move_qa_flag, move_qa_polyline_vertex,
    pick_nearest_point_to_ray, reassign_polyline_layer, reclassify_point, reclassify_qa_flag,
};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) const POINT_ASSET_LAYERS: &[&str] = &["POLE", "SIGN", "SIGNAL"];
pub(crate) const QA_RECLASSIFY_LAYERS: &[&str] = &[
    "POLE",
    "SIGN",
    "SIGNAL",
    "CURB",
    "PAVEMENT_EDGE",
    "MARKING",
    "CENTERLINE",
    "BREAKLINE",
];
pub(crate) const NUDGE_STEPS_M: &[f32] = &[0.05, 0.10, 0.25];
pub(crate) const VERTEX_HANDLE_HIT_PX: f32 = 10.0;
pub(crate) const ALL_FEATURES_ACTION_BAR_RESERVE: f32 = 40.0;
pub(crate) const ALL_FEATURES_POLYLINE_EDIT_RESERVE: f32 = 76.0;
pub(crate) const ALL_FEATURES_POINT_EDIT_RESERVE: f32 = 116.0;
pub(crate) const ALL_FEATURES_MIN_LIST_H: f32 = 56.0;

/// Compute `(list_scroll_h, optional_edit_scroll_h)` for the All Features tab.
/// When space allows, returns `(remaining_list_h, None)` so inline edit controls
/// and Verify/Reject stay visible without scrolling. In compact viewports, splits
/// the body height so both list and edit block scroll while Verify/Reject stays pinned.
pub(crate) fn all_features_layout_heights(
    available_height: f32,
    selected: Option<FeatureRef>,
) -> (f32, Option<f32>) {
    let body_h = (available_height - ALL_FEATURES_ACTION_BAR_RESERVE).max(0.0);
    let edit_reserve = match selected {
        Some(FeatureRef::OverlayPoint(_) | FeatureRef::AddedPoint(_)) => {
            ALL_FEATURES_POINT_EDIT_RESERVE
        }
        Some(FeatureRef::OverlayPolyline(_) | FeatureRef::DraftedPolyline(_)) => {
            ALL_FEATURES_POLYLINE_EDIT_RESERVE
        }
        None => 0.0,
    };
    if edit_reserve == 0.0 {
        return (body_h, None);
    }
    if body_h >= edit_reserve + ALL_FEATURES_MIN_LIST_H {
        return (body_h - edit_reserve, None);
    }
    let list_h = (body_h * 0.45).min(body_h);
    let edit_h = (body_h - list_h).max(0.0);
    (list_h, Some(edit_h))
}

pub(crate) const QA_FLAGS_VERIFY_ROW_RESERVE: f32 = 40.0;
pub(crate) const QA_FLAGS_ACTION_ROWS_RESERVE: f32 = 82.0;
pub(crate) const QA_FLAGS_MODIFY_CARD_RESERVE: f32 = 160.0;
pub(crate) const QA_FLAGS_MIN_LIST_H: f32 = 52.0;

/// Compute `(list_scroll_h, optional_modify_scroll_h)` for the QA Flags tab.
/// Keeps Verify/Reject and the inline Modify/Drag Vtx row visible even in compact viewports.
pub(crate) fn qa_flags_layout_heights(
    available_height: f32,
    has_modify_bar: bool,
    modify_open: bool,
) -> (f32, Option<f32>) {
    let actions_reserve = if has_modify_bar {
        QA_FLAGS_ACTION_ROWS_RESERVE
    } else {
        QA_FLAGS_VERIFY_ROW_RESERVE
    };
    let body_h = (available_height - actions_reserve).max(0.0);
    if !has_modify_bar || !modify_open {
        return (body_h, None);
    }
    if body_h >= QA_FLAGS_MODIFY_CARD_RESERVE + QA_FLAGS_MIN_LIST_H {
        return (body_h - QA_FLAGS_MODIFY_CARD_RESERVE, None);
    }
    let list_h = (body_h * 0.40).min(QA_FLAGS_MIN_LIST_H);
    let modify_h = (body_h - list_h - 6.0).max(0.0);
    (list_h, Some(modify_h))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MovePickTarget {
    QaFlag(usize),
    OverlayPoint(usize),
    AddedPoint(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VertexDragTarget {
    QaFlag(usize),
    OverlayPolyline(usize),
    DraftedPolyline(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ActiveVertexDrag {
    pub(crate) target: VertexDragTarget,
    pub(crate) vertex_idx: usize,
    pub(crate) undo_pushed: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct InlineEditState {
    pub(crate) modify_open: bool,
    pub(crate) pick_move_target: Option<MovePickTarget>,
    pub(crate) vertex_drag_mode: bool,
    pub(crate) dragging_vertex: Option<ActiveVertexDrag>,
    pub(crate) nudge_step_m: f32,
}

impl Default for InlineEditState {
    fn default() -> Self {
        Self {
            modify_open: false,
            pick_move_target: None,
            vertex_drag_mode: false,
            dragging_vertex: None,
            nudge_step_m: 0.10,
        }
    }
}

impl InlineEditState {
    pub(crate) fn clear_active_tools(&mut self) -> bool {
        let had = self.pick_move_target.is_some()
            || self.vertex_drag_mode
            || self.dragging_vertex.is_some();
        self.pick_move_target = None;
        self.vertex_drag_mode = false;
        self.dragging_vertex = None;
        had
    }
}

/// Find the closest projected vertex handle within `hit_radius_px` of `cursor_px`.
pub(crate) fn pick_editable_vertex_handle(
    cursor_px: [f32; 2],
    handles_px: &[[f32; 2]],
    hit_radius_px: f32,
) -> Option<usize> {
    let r = hit_radius_px.max(1.0);
    let r2 = r * r;
    let mut best: Option<(usize, f32)> = None;
    for (idx, h) in handles_px.iter().enumerate() {
        let dx = cursor_px[0] - h[0];
        let dy = cursor_px[1] - h[1];
        let d2 = dx * dx + dy * dy;
        if d2 <= r2 && best.is_none_or(|(_, bd)| d2 < bd) {
            best = Some((idx, d2));
        }
    }
    best.map(|(i, _)| i)
}

/// Intersect a ray `(ray_origin, ray_dir)` with the camera-facing plane passing through `anchor`
/// (normal = `plane_normal`). Rejects parallel, behind-camera (`t <= 0.0`), and non-finite hits.
pub(crate) fn project_drag_onto_plane(
    ray_origin: [f32; 3],
    ray_dir: [f32; 3],
    anchor: [f32; 3],
    plane_normal: [f32; 3],
) -> Option<[f32; 3]> {
    let o = Vec3::from_array(ray_origin);
    let d = Vec3::from_array(ray_dir).normalize_or_zero();
    let a = Vec3::from_array(anchor);
    let n = Vec3::from_array(plane_normal).normalize_or_zero();
    if d.length_squared() < 1e-8 || n.length_squared() < 1e-8 {
        return None;
    }
    let denom = d.dot(n);
    if denom.abs() < 1e-3 {
        return None;
    }
    let t = (a - o).dot(n) / denom;
    if !t.is_finite() || t <= 0.0 || t > 100_000.0 {
        return None;
    }
    let hit = o + d * t;
    hit.is_finite().then_some(hit.to_array())
}

impl PccApp {
    pub(crate) fn apply_point_edit<T>(
        &mut self,
        is_overlay: bool,
        op: impl FnOnce(&mut pcc_core::DxfDocument) -> pcc_core::Result<T>,
    ) -> std::result::Result<T, String> {
        let points = if is_overlay {
            self.overlay_dxf
                .as_ref()
                .map(|d| d.points.clone())
                .unwrap_or_default()
        } else {
            self.added_points.clone()
        };
        let mut temp = pcc_core::DxfDocument {
            points,
            ..pcc_core::DxfDocument::default()
        };
        let out = op(&mut temp).map_err(|e| e.to_string())?;
        self.push_undo_snapshot();
        if is_overlay {
            if let Some(ov) = &mut self.overlay_dxf {
                ov.points = temp.points;
            } else {
                self.overlay_dxf = Some(temp);
            }
        } else {
            self.added_points = temp.points;
        }
        Ok(out)
    }

    pub(crate) fn point_id_at(&self, is_overlay: bool, point_idx: usize) -> Option<String> {
        let pt = if is_overlay {
            self.overlay_dxf.as_ref()?.points.get(point_idx)?
        } else {
            self.added_points.get(point_idx)?
        };
        Some(feature_id_for_point(&pt.layer, pt.pos))
    }

    /// Nudge active QA flag without auto-accepting so users can adjust repeatedly
    /// under `Unrev` filter and explicitly verify with `A`.
    pub(crate) fn nudge_active_qa_flag(
        &mut self,
        delta: [f32; 3],
    ) -> std::result::Result<(), String> {
        let idx = self.qa_queue.active_index;
        let Some(flag) = self.qa_queue.flags.get(idx) else {
            return Err("No active QA flag".into());
        };
        let next = [
            flag.pos_local[0] + delta[0],
            flag.pos_local[1] + delta[1],
            flag.pos_local[2] + delta[2],
        ];
        let mut preview = self.qa_queue.clone();
        move_qa_flag(&mut preview, idx, next).map_err(|e| e.to_string())?;
        self.push_undo_snapshot();
        self.qa_queue = preview;
        self.refresh_lines();
        self.status_msg = format!(
            "Nudged {} to local ({:.2}, {:.2}, {:.2}) · press A to Verify",
            self.qa_queue.flags[idx].id, next[0], next[1], next[2]
        );
        Ok(())
    }

    /// Reclassify active QA flag without auto-accepting (explicit Verify with `A`).
    pub(crate) fn reclassify_active_qa_flag(
        &mut self,
        new_layer: &str,
    ) -> std::result::Result<(), String> {
        let idx = self.qa_queue.active_index;
        if idx >= self.qa_queue.flags.len() {
            return Err("No active QA flag".into());
        }
        let mut preview = self.qa_queue.clone();
        reclassify_qa_flag(&mut preview, idx, new_layer).map_err(|e| e.to_string())?;
        self.push_undo_snapshot();
        self.qa_queue = preview;
        self.refresh_lines();
        self.status_msg = format!(
            "Reclassified {} to {} · press A to Verify",
            self.qa_queue.flags[idx].id, new_layer
        );
        Ok(())
    }

    pub(crate) fn handle_pick_move_click(&mut self, orig: [f32; 3], dir: [f32; 3]) -> bool {
        let Some(target) = self.inline_edit.pick_move_target else {
            return false;
        };
        let slice_bounds = self
            .slice
            .enabled
            .then_some((self.slice.min, self.slice.max));
        let Some((_, pt)) = pick_nearest_point_to_ray(
            &self.cloud.points,
            orig,
            dir,
            0.015,
            self.class_mask,
            slice_bounds,
        ) else {
            self.status_msg = "No visible cloud point under cursor — click again or Esc".into();
            return true;
        };
        let o = self.cloud.origin_world;
        let world = [
            o.x + pt.pos[0] as f64,
            o.y + pt.pos[1] as f64,
            o.z + pt.pos[2] as f64,
        ];
        match target {
            MovePickTarget::QaFlag(idx) => {
                let mut preview = self.qa_queue.clone();
                match move_qa_flag(&mut preview, idx, pt.pos) {
                    Ok(()) => {
                        self.push_undo_snapshot();
                        self.qa_queue = preview;
                        self.inline_edit.pick_move_target = None;
                        self.refresh_lines();
                        self.status_msg = format!(
                            "Moved {} to picked cloud point · press A to Verify",
                            self.qa_queue.flags[idx].id
                        );
                    }
                    Err(e) => {
                        self.status_msg = format!("Edit error: {}", e);
                    }
                }
            }
            MovePickTarget::OverlayPoint(idx) | MovePickTarget::AddedPoint(idx) => {
                let is_ov = matches!(target, MovePickTarget::OverlayPoint(_));
                let old_id = self.point_id_at(is_ov, idx);
                match self.apply_point_edit(is_ov, |doc| move_point(doc, idx, world)) {
                    Ok(()) => {
                        if let (Some(old), Some(new_id)) = (old_id, self.point_id_at(is_ov, idx)) {
                            self.reconcile_point_edit_metadata(&old, new_id);
                        }
                        self.refresh_lines();
                        self.inline_edit.pick_move_target = None;
                        self.status_msg = "Moved point asset to picked cloud return".into();
                    }
                    Err(e) => {
                        self.status_msg = format!("Edit error: {}", e);
                    }
                }
            }
        }
        true
    }

    pub(crate) fn draw_qa_inline_modify_bar(
        &mut self,
        ui: &mut egui::Ui,
        modify_scroll_h: Option<f32>,
    ) {
        let Some(active_flag) = self.qa_queue.active().cloned() else {
            return;
        };
        let active_idx = self.qa_queue.active_index;
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let toggle = theme::pill_button("Modify (E)", self.inline_edit.modify_open);
            if ui
                .add(toggle)
                .on_hover_text("Inline Modify: Move/Nudge, Reclassify, or drag 3D vertices (E)")
                .clicked()
            {
                self.inline_edit.modify_open = !self.inline_edit.modify_open;
                if !self.inline_edit.modify_open {
                    self.inline_edit.clear_active_tools();
                }
            }
            if active_flag.polyline_local.len() >= 2 {
                let drag_on = self.inline_edit.vertex_drag_mode;
                if ui
                    .add(theme::pill_button("Drag Vtx", drag_on))
                    .on_hover_text("Toggle draggable 3D vertex handles for the active QA polyline")
                    .clicked()
                {
                    self.inline_edit.vertex_drag_mode = !drag_on;
                    if self.inline_edit.vertex_drag_mode {
                        self.inline_edit.pick_move_target = None;
                    }
                }
            }
        });
        if !self.inline_edit.modify_open {
            return;
        }
        if let Some(max_h) = modify_scroll_h {
            egui::ScrollArea::vertical()
                .id_salt("pcc_qa_modify_scroll")
                .max_height(max_h)
                .min_scrolled_height(0.0)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    self.draw_qa_inline_modify_card(ui, &active_flag, active_idx);
                });
        } else {
            self.draw_qa_inline_modify_card(ui, &active_flag, active_idx);
        }
    }

    fn draw_qa_inline_modify_card(
        &mut self,
        ui: &mut egui::Ui,
        active_flag: &pcc_core::QaFlag,
        active_idx: usize,
    ) {
        theme::card_frame(Some(theme::BORDER_CYAN_ACTIVE)).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.spacing_mut().item_spacing.x = 4.0;
            ui.spacing_mut().button_padding.x = 6.0;
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("Reclassify:")
                        .small()
                        .color(theme::TEXT_MUTED),
                );
                let mut picked_lyr: Option<String> = None;
                egui::ComboBox::from_id_salt("pcc_qa_reclass_combo")
                    .selected_text(&active_flag.layer)
                    .width(120.0)
                    .truncate()
                    .show_ui(ui, |ui| {
                        for &lyr in QA_RECLASSIFY_LAYERS {
                            if ui.selectable_label(active_flag.layer == lyr, lyr).clicked()
                                && active_flag.layer != lyr
                            {
                                picked_lyr = Some(lyr.to_string());
                            }
                        }
                    });
                if let Some(lyr) = picked_lyr {
                    if let Err(e) = self.reclassify_active_qa_flag(&lyr) {
                        self.status_msg = format!("Edit error: {}", e);
                    }
                }
            });
            ui.horizontal_wrapped(|ui| {
                for &lyr in POINT_ASSET_LAYERS {
                    if ui
                        .add(theme::pill_button(lyr, active_flag.layer == lyr))
                        .clicked()
                        && active_flag.layer != lyr
                    {
                        if let Err(e) = self.reclassify_active_qa_flag(lyr) {
                            self.status_msg = format!("Edit error: {}", e);
                        }
                    }
                }
            });
            ui.add_space(3.0);
            self.draw_nudge_controls_row(ui, MovePickTarget::QaFlag(active_idx));
            let step = self.inline_edit.nudge_step_m;
            ui.horizontal_wrapped(|ui| {
                for (lbl, d) in [
                    ("-X", [-step, 0.0, 0.0]),
                    ("+X", [step, 0.0, 0.0]),
                    ("-Y", [0.0, -step, 0.0]),
                    ("+Y", [0.0, step, 0.0]),
                    ("-Z", [0.0, 0.0, -step]),
                    ("+Z", [0.0, 0.0, step]),
                ] {
                    if ui.small_button(lbl).clicked() {
                        if let Err(e) = self.nudge_active_qa_flag(d) {
                            self.status_msg = format!("Edit error: {}", e);
                        }
                    }
                }
            });
        });
    }

    fn draw_nudge_controls_row(&mut self, ui: &mut egui::Ui, target: MovePickTarget) {
        ui.horizontal_wrapped(|ui| {
            let picking = self.inline_edit.pick_move_target == Some(target);
            if ui
                .add(theme::pill_button(
                    if picking {
                        "Click Cloud…"
                    } else {
                        "Pick on Cloud"
                    },
                    picking,
                ))
                .on_hover_text("Left-click the 3D cloud to snap this feature to a return")
                .clicked()
            {
                if picking {
                    self.inline_edit.pick_move_target = None;
                } else {
                    self.inline_edit.pick_move_target = Some(target);
                    self.inline_edit.vertex_drag_mode = false;
                    self.measure_mode = false;
                    self.draft_mode = false;
                    self.drop_point_mode = false;
                }
            }
            for &s in NUDGE_STEPS_M {
                let active = (self.inline_edit.nudge_step_m - s).abs() < 1e-4;
                if ui
                    .add(theme::pill_button(format!("{:.2}m", s), active))
                    .clicked()
                {
                    self.inline_edit.nudge_step_m = s;
                }
            }
        });
    }

    pub(crate) fn draw_polyline_layer_picker(
        &mut self,
        ui: &mut egui::Ui,
        sel: &ReviewFeatureItem,
        target: PolylineEditTarget,
        poly_idx: usize,
        layer_counts: &BTreeMap<String, (usize, usize, usize)>,
    ) {
        let mut layer_choices: BTreeSet<String> = crate::panels::review::STANDARD_SURVEY_LAYERS
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        layer_choices.extend(layer_counts.keys().cloned());
        let mut chosen_layer: Option<String> = None;
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("Layer:")
                    .small()
                    .color(theme::TEXT_MUTED),
            );
            egui::ComboBox::from_id_salt("pcc_edit_poly_layer")
                .selected_text(&sel.layer)
                .width(140.0)
                .show_ui(ui, |ui| {
                    for lyr in &layer_choices {
                        if ui.selectable_label(sel.layer == *lyr, lyr).clicked()
                            && *lyr != sel.layer
                        {
                            chosen_layer = Some(lyr.clone());
                        }
                    }
                });
        });
        if let Some(new_lyr) = chosen_layer {
            let old_id = sel.id.clone();
            match self.apply_polyline_edit(target, |doc| {
                reassign_polyline_layer(doc, poly_idx, &new_lyr)
            }) {
                Ok(()) => {
                    if let Some(new_id) = self.polyline_id_at(target, poly_idx) {
                        self.reconcile_polyline_edit_metadata(&[old_id], &[new_id]);
                        self.refresh_lines();
                    }
                    self.status_msg = format!("Reassigned polyline to {}", new_lyr);
                }
                Err(e) => self.status_msg = format!("Edit error: {}", e),
            }
        }
    }

    pub(crate) fn draw_point_asset_inline_edit(
        &mut self,
        ui: &mut egui::Ui,
        sel: &ReviewFeatureItem,
    ) {
        let (is_overlay, idx, target) = match sel.source {
            FeatureRef::OverlayPoint(i) => (true, i, MovePickTarget::OverlayPoint(i)),
            FeatureRef::AddedPoint(i) => (false, i, MovePickTarget::AddedPoint(i)),
            _ => return,
        };
        ui.separator();
        ui.horizontal_wrapped(|ui| {
            ui.label(
                egui::RichText::new("Reclassify:")
                    .small()
                    .color(theme::TEXT_MUTED),
            );
            for &lyr in POINT_ASSET_LAYERS {
                if ui.add(theme::pill_button(lyr, sel.layer == lyr)).clicked() && sel.layer != lyr {
                    let old_id = sel.id.clone();
                    match self.apply_point_edit(is_overlay, |doc| reclassify_point(doc, idx, lyr)) {
                        Ok(()) => {
                            if let Some(new_id) = self.point_id_at(is_overlay, idx) {
                                self.reconcile_point_edit_metadata(&old_id, new_id);
                            }
                            self.refresh_lines();
                            self.status_msg = format!("Reclassified point asset to {}", lyr);
                        }
                        Err(e) => self.status_msg = format!("Edit error: {}", e),
                    }
                }
            }
        });
        self.draw_nudge_controls_row(ui, target);
        let step = self.inline_edit.nudge_step_m as f64;
        ui.horizontal_wrapped(|ui| {
            for (lbl, d) in [
                ("-X", [-step, 0.0, 0.0]),
                ("+X", [step, 0.0, 0.0]),
                ("-Y", [0.0, -step, 0.0]),
                ("+Y", [0.0, step, 0.0]),
                ("-Z", [0.0, 0.0, -step]),
                ("+Z", [0.0, 0.0, step]),
            ] {
                if ui.small_button(lbl).clicked() {
                    let cur = if is_overlay {
                        self.overlay_dxf
                            .as_ref()
                            .and_then(|d| d.points.get(idx))
                            .map(|p| p.pos)
                    } else {
                        self.added_points.get(idx).map(|p| p.pos)
                    };
                    if let Some(p) = cur {
                        let old_id = sel.id.clone();
                        let next = [p[0] + d[0], p[1] + d[1], p[2] + d[2]];
                        match self.apply_point_edit(is_overlay, |doc| move_point(doc, idx, next)) {
                            Ok(()) => {
                                if let Some(new_id) = self.point_id_at(is_overlay, idx) {
                                    self.reconcile_point_edit_metadata(&old_id, new_id);
                                }
                                self.refresh_lines();
                                self.status_msg = format!("Nudged {}", sel.layer);
                            }
                            Err(e) => self.status_msg = format!("Edit error: {}", e),
                        }
                    }
                }
            }
        });
    }

    fn active_drag_vertices(&self) -> Option<(VertexDragTarget, Vec<[f32; 3]>)> {
        let o = self.cloud.origin_world;
        match self.review_tab {
            ReviewTab::QaFlags => {
                let idx = self.qa_queue.active_index;
                let flag = self.qa_queue.flags.get(idx)?;
                (flag.polyline_local.len() >= 2)
                    .then(|| (VertexDragTarget::QaFlag(idx), flag.polyline_local.clone()))
            }
            ReviewTab::AllFeatures => {
                let aid = self.active_feature_id.as_deref()?;
                let item = self
                    .all_review_features()
                    .into_iter()
                    .find(|it| it.id == aid)?;
                match item.source {
                    FeatureRef::OverlayPolyline(idx) => {
                        let pl = self.overlay_dxf.as_ref()?.polylines.get(idx)?;
                        let local = pl
                            .vertices
                            .iter()
                            .map(|v| {
                                [
                                    (v[0] - o.x) as f32,
                                    (v[1] - o.y) as f32,
                                    (v[2] - o.z) as f32,
                                ]
                            })
                            .collect();
                        Some((VertexDragTarget::OverlayPolyline(idx), local))
                    }
                    FeatureRef::DraftedPolyline(idx) => {
                        let pl = self.drafted_polylines.get(idx)?;
                        let local = pl
                            .vertices
                            .iter()
                            .map(|v| {
                                [
                                    (v[0] - o.x) as f32,
                                    (v[1] - o.y) as f32,
                                    (v[2] - o.z) as f32,
                                ]
                            })
                            .collect();
                        Some((VertexDragTarget::DraftedPolyline(idx), local))
                    }
                    _ => None,
                }
            }
        }
    }

    /// Process 3D vertex drag pointer input BEFORE camera orbit runs so dragging a handle
    /// consumes the drag cleanly. Uses `pointer.press_origin()` so fast drags still hit.
    pub(crate) fn handle_vertex_drag_input(
        &mut self,
        ui: &egui::Ui,
        rect: egui::Rect,
        response: &egui::Response,
    ) -> bool {
        if !self.inline_edit.vertex_drag_mode {
            self.inline_edit.dragging_vertex = None;
            return false;
        }
        let Some((target, verts)) = self.active_drag_vertices() else {
            return false;
        };

        if response.drag_started_by(egui::PointerButton::Primary) {
            let press_pos = ui
                .input(|i| i.pointer.press_origin())
                .or_else(|| response.interact_pointer_pos());
            if let Some(pos) = press_pos {
                let mut handles_px = Vec::with_capacity(verts.len());
                let mut handle_valid = Vec::with_capacity(verts.len());
                for &v in &verts {
                    if let Some([sx, sy]) =
                        self.camera
                            .project_to_viewport(v, rect.width(), rect.height())
                    {
                        handles_px.push([rect.left() + sx, rect.top() + sy]);
                        handle_valid.push(true);
                    } else {
                        handles_px.push([-10_000.0, -10_000.0]);
                        handle_valid.push(false);
                    }
                }
                if let Some(vi) =
                    pick_editable_vertex_handle([pos.x, pos.y], &handles_px, VERTEX_HANDLE_HIT_PX)
                {
                    if handle_valid[vi] {
                        self.inline_edit.dragging_vertex = Some(ActiveVertexDrag {
                            target,
                            vertex_idx: vi,
                            undo_pushed: false,
                        });
                    }
                }
            }
        }

        let Some(mut drag) = self.inline_edit.dragging_vertex else {
            return false;
        };
        if response.drag_stopped() || !ui.input(|i| i.pointer.primary_down()) {
            self.inline_edit.dragging_vertex = None;
            return true;
        }
        if let Some(pos) = response.interact_pointer_pos() {
            let anchor = verts.get(drag.vertex_idx).copied().unwrap_or([0.0; 3]);
            let sx = pos.x - rect.left();
            let sy = pos.y - rect.top();
            let (orig, dir) = self.camera.screen_ray(sx, sy, rect.width(), rect.height());
            let plane_normal = (self.camera.target - self.camera.eye()).to_array();
            let new_local = if ui.input(|i| i.modifiers.shift) {
                let slice_bounds = self
                    .slice
                    .enabled
                    .then_some((self.slice.min, self.slice.max));
                pick_nearest_point_to_ray(
                    &self.cloud.points,
                    orig,
                    dir,
                    0.015,
                    self.class_mask,
                    slice_bounds,
                )
                .map(|(_, p)| p.pos)
            } else {
                project_drag_onto_plane(orig, dir, anchor, plane_normal)
            };
            if let Some(nl) = new_local {
                if !drag.undo_pushed {
                    self.push_undo_snapshot();
                    drag.undo_pushed = true;
                }
                let o = self.cloud.origin_world;
                let world = [o.x + nl[0] as f64, o.y + nl[1] as f64, o.z + nl[2] as f64];
                match drag.target {
                    VertexDragTarget::QaFlag(fi) => {
                        if let Err(e) =
                            move_qa_polyline_vertex(&mut self.qa_queue, fi, drag.vertex_idx, nl)
                        {
                            self.status_msg = format!("Edit error: {}", e);
                        }
                    }
                    VertexDragTarget::OverlayPolyline(pi) => {
                        if let Some(ov) = &mut self.overlay_dxf {
                            let old_id = ov
                                .polylines
                                .get(pi)
                                .map(|p| pcc_core::feature_id_for_polyline(&p.layer, &p.vertices));
                            if move_polyline_vertex(ov, pi, drag.vertex_idx, world).is_ok() {
                                if let (Some(old), Some(pl)) = (old_id, ov.polylines.get(pi)) {
                                    let new_id =
                                        pcc_core::feature_id_for_polyline(&pl.layer, &pl.vertices);
                                    self.reconcile_polyline_edit_metadata(&[old], &[new_id]);
                                }
                            }
                        }
                    }
                    VertexDragTarget::DraftedPolyline(pi) => {
                        let old_id = self
                            .drafted_polylines
                            .get(pi)
                            .map(|p| pcc_core::feature_id_for_polyline(&p.layer, &p.vertices));
                        let mut doc = pcc_core::DxfDocument {
                            polylines: self.drafted_polylines.clone(),
                            ..pcc_core::DxfDocument::default()
                        };
                        if move_polyline_vertex(&mut doc, pi, drag.vertex_idx, world).is_ok() {
                            self.drafted_polylines = doc.polylines;
                            if let (Some(old), Some(new_id)) =
                                (old_id, self.polyline_id_at(PolylineEditTarget::Drafted, pi))
                            {
                                self.reconcile_polyline_edit_metadata(&[old], &[new_id]);
                            }
                        }
                    }
                }
                self.refresh_lines();
            }
        }
        self.inline_edit.dragging_vertex = Some(drag);
        true
    }

    /// Paint 3D vertex drag handles AFTER the opaque wgpu viewport blit so they stay visible.
    pub(crate) fn draw_vertex_drag_handles(&self, ui: &egui::Ui, rect: egui::Rect) {
        if !self.inline_edit.vertex_drag_mode {
            return;
        }
        let Some((target, verts)) = self.active_drag_vertices() else {
            return;
        };
        let painter = ui.painter_at(rect);
        for (i, &v) in verts.iter().enumerate() {
            if let Some([sx, sy]) = self
                .camera
                .project_to_viewport(v, rect.width(), rect.height())
            {
                let is_dragging = self
                    .inline_edit
                    .dragging_vertex
                    .is_some_and(|d| d.target == target && d.vertex_idx == i);
                let center = egui::pos2(rect.left() + sx, rect.top() + sy);
                painter.circle_filled(
                    center,
                    if is_dragging { 7.0 } else { 5.5 },
                    if is_dragging {
                        theme::ACCENT_AMBER
                    } else {
                        theme::ACCENT_CYAN
                    },
                );
                painter.circle_stroke(
                    center,
                    if is_dragging { 7.0 } else { 5.5 },
                    egui::Stroke::new(1.5_f32, theme::VOID_CANVAS),
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;
    use pcc_core::{DxfDocument, DxfPoint3d, FeatureReviewStatus, QaStatus};
    use serde_json::json;

    #[test]
    fn vertex_handle_hit_test_picks_closest_within_radius() {
        let handles = [[100.0, 100.0], [106.0, 100.0], [200.0, 200.0]];
        assert_eq!(
            pick_editable_vertex_handle([105.0, 100.0], &handles, 10.0),
            Some(1)
        );
        assert_eq!(
            pick_editable_vertex_handle([101.0, 100.0], &handles, 10.0),
            Some(0)
        );
        assert_eq!(
            pick_editable_vertex_handle([150.0, 150.0], &handles, 10.0),
            None
        );
    }

    #[test]
    fn project_drag_onto_camera_plane_hits_exact_offset_and_rejects_bad_rays() {
        let hit = project_drag_onto_plane(
            [3.0, 4.0, 10.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 2.0],
            [0.0, 0.0, 1.0],
        )
        .unwrap();
        assert!((hit[0] - 3.0).abs() < 1e-5);
        assert!((hit[1] - 4.0).abs() < 1e-5);
        assert!((hit[2] - 2.0).abs() < 1e-5);

        // Parallel & zero rays rejected.
        assert!(project_drag_onto_plane(
            [0.0, 0.0, 10.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0]
        )
        .is_none());
        assert!(project_drag_onto_plane(
            [0.0, 0.0, 10.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0]
        )
        .is_none());
        // Behind-camera plane intersection (t < 0) rejected.
        assert!(project_drag_onto_plane(
            [0.0, 0.0, 10.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 2.0],
            [0.0, 0.0, 1.0]
        )
        .is_none());
    }

    #[test]
    fn qa_inline_nudge_and_reclassify_keep_pending_status_and_undo_cleanly() {
        let mut app = test_app(false);
        app.qa_queue.active_index = 1; // QA-002 POLE Pending
        assert_eq!(app.qa_queue.flags[1].status, QaStatus::Pending);
        let orig_pos = app.qa_queue.flags[1].pos_local;

        app.nudge_active_qa_flag([0.25, 0.0, 0.0]).unwrap();
        assert_eq!(app.qa_queue.flags[1].status, QaStatus::Pending);
        assert!((app.qa_queue.flags[1].pos_local[0] - (orig_pos[0] + 0.25)).abs() < 1e-5);

        app.reclassify_active_qa_flag("SIGNAL").unwrap();
        assert_eq!(app.qa_queue.flags[1].layer, "SIGNAL");
        assert_eq!(app.qa_queue.flags[1].status, QaStatus::Pending);

        assert!(app.undo());
        assert_eq!(app.qa_queue.flags[1].layer, "POLE");
        assert!(app.undo());
        assert_eq!(app.qa_queue.flags[1].pos_local, orig_pos);
    }

    #[test]
    fn rpc_point_added_target_status_preservation_and_qa_validation() {
        let mut app = test_app(false);
        let mut ov = DxfDocument {
            header_comment: Some("NILABS LICENSED v6.2".into()),
            ..DxfDocument::default()
        };
        ov.points.push(DxfPoint3d {
            layer: "POLE".into(),
            pos: [10.0, 20.0, 1.0],
        });
        let orig_id = feature_id_for_point("POLE", [10.0, 20.0, 1.0]);
        app.overlay_dxf = Some(ov);
        app.feature_reviews
            .insert(orig_id.clone(), FeatureReviewStatus::Rejected);
        app.active_feature_id = Some(orig_id.clone());

        // Move preserves Rejected status and does NOT silently stamp Verified.
        let mv = app
            .handle_control_rpc(
                json!(1),
                "pcc.edit",
                &json!({"action": "move_point", "target": "overlay", "point_idx": 0, "pos": [10.5, 20.25, 1.0]}),
            )
            .unwrap();
        assert_eq!(mv["result"]["edited"], true);
        assert_eq!(mv["result"]["status"], "rejected");
        let moved_id = mv["result"]["feature_id"].as_str().unwrap().to_string();
        assert_eq!(
            app.feature_reviews.get(&moved_id).copied(),
            Some(FeatureReviewStatus::Rejected)
        );

        // Explicit target: "added" MUST work (not rejected by polyline target check).
        app.added_points.push(DxfPoint3d {
            layer: "POLE".into(),
            pos: [1.0, 2.0, 3.0],
        });
        let add_mv = app
            .handle_control_rpc(
                json!(2),
                "pcc.edit",
                &json!({"action": "move_point", "target": "added", "point_idx": 0, "pos": [1.5, 2.5, 3.0]}),
            )
            .unwrap();
        assert_eq!(add_mv["result"]["edited"], true);
        assert_eq!(add_mv["result"]["target"], "added");
        assert_eq!(add_mv["result"]["status"], "unreviewed");
        assert_eq!(app.added_points[0].pos, [1.5, 2.5, 3.0]);
        let add_rc = app
            .handle_control_rpc(
                json!(3),
                "pcc.edit",
                &json!({"action": "reclassify_point", "target": "added", "point_idx": 0, "layer": "SIGN"}),
            )
            .unwrap();
        assert_eq!(add_rc["result"]["layer"], "SIGN");
        assert_eq!(app.added_points[0].layer, "SIGN");

        // Non-string flag_id must error instead of falling through to flag_idx.
        assert_eq!(
            app.handle_control_rpc(
                json!(4),
                "pcc.edit",
                &json!({"action": "move_qa_flag", "flag_id": 123, "flag_idx": 0, "pos_local": [0.0, 0.0, 0.0]}),
            )
            .unwrap()["error"]["code"],
            -32602
        );

        // flag_idx + pos_world works and converts cleanly relative to origin_world.
        let o = app.cloud.origin_world;
        let qw = app
            .handle_control_rpc(
                json!(5),
                "pcc.edit",
                &json!({"action": "move_qa_flag", "flag_idx": 1, "pos_world": [o.x + 11.0, o.y + 7.0, o.z + 1.6]}),
            )
            .unwrap();
        assert_eq!(qw["result"]["edited"], true);
        assert_eq!(app.qa_queue.flags[1].pos_local, [11.0, 7.0, 1.6]);

        // move_qa_vertex returns explicit vertex_pos_local alongside centroid pos_local.
        let qmv = app
            .handle_control_rpc(
                json!(6),
                "pcc.edit",
                &json!({"action": "move_qa_vertex", "flag_id": "QA-001", "vertex_idx": 0, "pos_local": [-15.0, 1.0, 0.2]}),
            )
            .unwrap();
        let vpl = qmv["result"]["vertex_pos_local"].as_array().unwrap();
        assert!((vpl[0].as_f64().unwrap() + 15.0).abs() < 1e-5);
        assert!((vpl[1].as_f64().unwrap() - 1.0).abs() < 1e-5);
        assert!((vpl[2].as_f64().unwrap() - 0.2).abs() < 1e-5);
    }

    #[test]
    fn header_comment_survives_undo_redo_through_none_and_mode_resets_clear_tools() {
        let mut app = test_app(false);
        app.overlay_dxf = None;
        app.push_undo_snapshot(); // snapshot with None overlay
        app.overlay_dxf = Some(DxfDocument {
            header_comment: Some("ATTRIBUTION-KEEP".into()),
            points: vec![DxfPoint3d {
                layer: "POLE".into(),
                pos: [1.0, 2.0, 3.0],
            }],
            polylines: Vec::new(),
        });
        assert!(app.undo());
        assert!(app.overlay_dxf.is_none());
        assert!(app.redo());
        assert_eq!(
            app.overlay_dxf
                .as_ref()
                .and_then(|d| d.header_comment.as_deref()),
            Some("ATTRIBUTION-KEEP")
        );

        // Mode activation clears active inline edit tools.
        app.inline_edit.pick_move_target = Some(MovePickTarget::QaFlag(0));
        app.inline_edit.vertex_drag_mode = true;
        app.handle_unmodified_key(egui::Key::M, egui::Modifiers::NONE);
        assert!(app.measure_mode);
        assert!(app.inline_edit.pick_move_target.is_none());
        assert!(!app.inline_edit.vertex_drag_mode);

        // Escape cancels active inline edit tool cleanly.
        app.inline_edit.pick_move_target = Some(MovePickTarget::AddedPoint(0));
        app.handle_unmodified_key(egui::Key::Escape, egui::Modifiers::NONE);
        assert!(app.inline_edit.pick_move_target.is_none());
    }

    #[test]
    fn pick_move_click_moves_qa_flag_and_keeps_tool_on_miss() {
        let mut app = test_app(false);
        let target_pt = app.cloud.points[0].pos;
        app.inline_edit.pick_move_target = Some(MovePickTarget::QaFlag(0));
        // Ray pointing away misses cloud -> keeps pick_move_target armed.
        assert!(app.handle_pick_move_click([0.0, 0.0, 100.0], [0.0, 0.0, 1.0]));
        assert_eq!(
            app.inline_edit.pick_move_target,
            Some(MovePickTarget::QaFlag(0))
        );
        // Ray straight through first cloud point moves QA flag and clears pick_move_target.
        assert!(app.handle_pick_move_click(
            [target_pt[0], target_pt[1], target_pt[2] + 5.0],
            [0.0, 0.0, -1.0]
        ));
        assert!(app.inline_edit.pick_move_target.is_none());
        assert_eq!(app.qa_queue.flags[0].status, QaStatus::Pending);

        // Switching to demo clears active inline edit tools.
        app.inline_edit.pick_move_target = Some(MovePickTarget::QaFlag(0));
        app.execute_command("demo");
        assert!(app.inline_edit.pick_move_target.is_none());
    }

    #[test]
    fn undo_clears_stale_agent_toast_and_rejected_point_stays_unrendered() {
        let mut app = test_app(false);
        app.added_points.push(pcc_core::DxfPoint3d {
            layer: "POLE".into(),
            pos: [10.0, 20.0, 30.0],
        });
        let pid = app.point_id_at(false, 0).unwrap();
        app.feature_reviews
            .insert(pid.clone(), FeatureReviewStatus::Rejected);
        app.pending_lines_upload = None;
        app.qa_status_filter = crate::workspace::QaStatusFilter::All;

        // Reclassify via RPC edit path preserves Rejected status and keeps point hidden from scene lines.
        let res = app
            .handle_control_rpc(
                serde_json::json!(42),
                "pcc.edit",
                &serde_json::json!({
                    "action": "reclassify_point",
                    "target": "added",
                    "point_idx": 0,
                    "layer": "SIGN",
                }),
            )
            .unwrap();
        assert_eq!(res["result"]["status"], "rejected");
        assert!(app.agent_toast.is_some());
        let o = app.cloud.origin_world;
        let expected_local = [
            (10.0 - o.x) as f32,
            (20.0 - o.y) as f32,
            (30.0 - o.z) as f32,
        ];
        let lines = app
            .pending_lines_upload
            .as_ref()
            .expect("refresh_lines must enqueue line upload");
        assert!(
            lines.iter().all(|v| {
                let dx = v.pos[0] - expected_local[0];
                let dy = v.pos[1] - expected_local[1];
                let dz = v.pos[2] - expected_local[2];
                (dx * dx + dy * dy + dz * dz).sqrt() > 0.1
            }),
            "rejected point must stay absent from uploaded scene lines"
        );

        // Undo clears stale agent_toast immediately.
        assert!(app.undo());
        assert!(app.agent_toast.is_none());
    }

    #[test]
    fn all_features_layout_heights_reserves_inline_edit_and_splits_when_tight() {
        // No selection: full body height minus action bar, no edit scroll.
        assert_eq!(all_features_layout_heights(340.0, None), (300.0, None));

        // Normal viewport with point asset selected: reserves point edit block cleanly.
        assert_eq!(
            all_features_layout_heights(340.0, Some(FeatureRef::OverlayPoint(0))),
            (300.0 - ALL_FEATURES_POINT_EDIT_RESERVE, None)
        );

        // Normal viewport with polyline selected: reserves polyline edit block cleanly.
        assert_eq!(
            all_features_layout_heights(340.0, Some(FeatureRef::OverlayPolyline(0))),
            (300.0 - ALL_FEATURES_POLYLINE_EDIT_RESERVE, None)
        );

        // Tight viewport where body_h < point_edit + min_list: never exceeds available height.
        let (list_h, edit_scroll) =
            all_features_layout_heights(106.0, Some(FeatureRef::AddedPoint(0)));
        let edit_h = edit_scroll.expect("tight viewport should bound inline edit block in scroll");
        assert!(list_h + edit_h <= 106.0 - ALL_FEATURES_ACTION_BAR_RESERVE + 1e-3);
        assert!(list_h > 0.0);
        assert!(edit_h > 0.0);
    }

    #[test]
    fn qa_flags_layout_heights_handles_normal_compact_and_empty_states() {
        // Normal height with modify open: no scroll wrapper needed on modify card.
        let (list_h, mod_h) = qa_flags_layout_heights(360.0, true, true);
        assert_eq!(mod_h, None);
        assert!(
            (list_h - (360.0 - QA_FLAGS_ACTION_ROWS_RESERVE - QA_FLAGS_MODIFY_CARD_RESERVE)).abs()
                < 1e-4
        );

        // Compact height with modify closed: reserves both Verify/Reject and Modify/Drag Vtx rows.
        let (list_h, mod_h) = qa_flags_layout_heights(120.0, true, false);
        assert_eq!(mod_h, None);
        assert!((list_h - (120.0 - QA_FLAGS_ACTION_ROWS_RESERVE)).abs() < 1e-4);

        // Compact height with modify open: splits space so both list and modify card scroll.
        let (list_h, mod_h) = qa_flags_layout_heights(160.0, true, true);
        let body_h = 160.0 - QA_FLAGS_ACTION_ROWS_RESERVE;
        let expected_list = (body_h * 0.40).min(QA_FLAGS_MIN_LIST_H);
        let expected_mod = (body_h - expected_list - 6.0).max(0.0);
        assert!((list_h - expected_list).abs() < 1e-4);
        assert_eq!(mod_h, Some(expected_mod));

        // No modify bar: only reserves the single Verify/Reject row.
        let (list_h, mod_h) = qa_flags_layout_heights(100.0, false, true);
        assert_eq!(mod_h, None);
        assert!((list_h - (100.0 - QA_FLAGS_VERIFY_ROW_RESERVE)).abs() < 1e-4);
    }

    fn measure_qa_panel_layout(
        app: &mut PccApp,
        size: [f32; 2],
    ) -> (
        f32,
        f32,
        f32,
        std::collections::BTreeMap<String, egui::accesskit::Rect>,
    ) {
        let ctx = egui::Context::default();
        crate::theme::apply_spatial_studio_theme(&ctx);
        ctx.enable_accesskit();
        let mut qa_panel_top = 0.0;
        let mut qa_panel_bottom = size[1];
        let mut qa_panel_left = size[0] - 296.0;
        let mut qa_panel_width = 0.0;
        let mut last_update = None;
        for _ in 0..2 {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::pos2(0.0, 0.0),
                    egui::vec2(size[0], size[1]),
                )),
                ..Default::default()
            };
            let out = ctx.run(input, |ctx| {
                app.draw_top_bar(ctx);
                app.draw_status_bar(ctx);
                app.draw_profile_panel(ctx);
                app.draw_slicer_panel(ctx);
                let avail_before = ctx.available_rect();
                qa_panel_top = avail_before.top();
                qa_panel_bottom = avail_before.bottom();
                app.draw_review_panel(ctx);
                let avail_after = ctx.available_rect();
                qa_panel_left = avail_after.right();
                qa_panel_width = avail_before.right() - avail_after.right();
            });
            last_update = out.platform_output.accesskit_update;
        }
        let update =
            last_update.expect("accesskit_update should be emitted when accesskit is enabled");
        let mut buttons = std::collections::BTreeMap::new();
        for (_id, node) in update.nodes {
            if node.role() == egui::accesskit::Role::Button {
                if let (Some(label), Some(bounds)) = (node.label(), node.bounds()) {
                    if bounds.x0 as f32 >= qa_panel_left - 1.0 && bounds.y0 as f32 >= qa_panel_top {
                        buttons.insert(label.to_string(), bounds);
                    }
                }
            }
        }
        (qa_panel_width, qa_panel_left, qa_panel_bottom, buttons)
    }

    #[test]
    fn qa_modify_card_keeps_right_panel_width_unchanged() {
        let mut app = test_app(false);
        assert!(app.show_qa);
        assert_eq!(app.review_tab, ReviewTab::QaFlags);

        let (closed_w, _, _, _) = measure_qa_panel_layout(&mut app, [1600.0, 900.0]);
        assert!(
            (closed_w - 296.0).abs() <= 2.0,
            "expected closed QA panel width ~296px, got {closed_w}"
        );

        app.inline_edit.modify_open = true;
        let (open_w, open_left, open_bottom, open_buttons) =
            measure_qa_panel_layout(&mut app, [1600.0, 900.0]);
        assert!(
            (open_w - closed_w).abs() <= 1.0,
            "opening Modify (E) changed QA panel width from {closed_w} to {open_w}"
        );
        assert!(
            open_w <= 298.0,
            "expected open QA panel width <= 298px at 1600x900, got {open_w}"
        );
        for label in [
            "POLE",
            "SIGN",
            "SIGNAL",
            "Pick on Cloud",
            "0.05m",
            "0.10m",
            "0.25m",
            "-X",
            "+X",
            "-Y",
            "+Y",
            "-Z",
            "+Z",
        ] {
            let rect = open_buttons.get(label).unwrap_or_else(|| {
                panic!(
                    "expected Modify button {label:?} in right panel at 1600x900; got {:?}",
                    open_buttons.keys().collect::<Vec<_>>()
                )
            });
            assert!(
                rect.x0 as f32 >= open_left - 1.0
                    && rect.x1 as f32 <= 1600.0
                    && rect.y1 as f32 <= open_bottom,
                "button {label:?} bounds {:?} fell outside right panel [{open_left}..=1600.0, bottom {open_bottom}]",
                rect
            );
        }

        let active_idx = app.qa_queue.active_index;
        app.qa_queue.flags[active_idx].layer = "PAVEMENT_EDGE".into();
        app.inline_edit.pick_move_target = Some(MovePickTarget::QaFlag(active_idx));
        let (long_w, _, _, long_buttons) = measure_qa_panel_layout(&mut app, [1600.0, 900.0]);
        assert!(
            long_w <= 298.0,
            "expected open QA panel width <= 298px with long layer and Click Cloud…, got {long_w}"
        );
        assert!(
            long_buttons.contains_key("Click Cloud…"),
            "expected Click Cloud… button when pick_move_target is active"
        );

        let (compact_w, _, _, _) = measure_qa_panel_layout(&mut app, [1280.0, 720.0]);
        assert!(
            compact_w <= 298.0,
            "expected open QA panel width <= 298px at 1280x720, got {compact_w}"
        );
    }
}
