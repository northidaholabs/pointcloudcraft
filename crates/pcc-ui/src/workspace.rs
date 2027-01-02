use crate::panels::fence_tool::FenceUndoEntry;
use crate::panels::scalar_field_panel::{ScalarDisplayUndo, ScalarFieldUndo};
use crate::viewport::{build_scene_lines, build_scene_lines_with_fence};
use crate::PccApp;
use pcc_core::{
    feature_id_for_point, feature_id_for_polyline, find_nearest_same_layer_polyline, DxfDocument,
    DxfPoint3d, DxfPolyline3d, FeatureOrigin, FeatureReviewStatus, LayerPunchcardSummary, QaFlag,
    QaQueue, QaStatus,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReviewTab {
    QaFlags,
    AllFeatures,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PolylineEditTarget {
    Overlay,
    Drafted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FeatureRef {
    OverlayPoint(usize),
    AddedPoint(usize),
    OverlayPolyline(usize),
    DraftedPolyline(usize),
}

#[derive(Debug, Clone)]
pub(crate) struct ReviewFeatureItem {
    pub(crate) id: String,
    pub(crate) layer: String,
    pub(crate) label: String,
    pub(crate) origin: FeatureOrigin,
    pub(crate) status: FeatureReviewStatus,
    pub(crate) center_local: [f32; 3],
    pub(crate) focus_dist: f32,
    pub(crate) source: FeatureRef,
    pub(crate) vertex_count: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct UndoSnapshot {
    pub(crate) overlay_polylines: Option<Vec<DxfPolyline3d>>,
    pub(crate) overlay_points: Option<Vec<DxfPoint3d>>,
    pub(crate) overlay_header_comment: Option<String>,
    pub(crate) drafted_polylines: Vec<DxfPolyline3d>,
    pub(crate) added_points: Vec<DxfPoint3d>,
    pub(crate) qa_flags: Vec<QaFlag>,
    pub(crate) feature_reviews: BTreeMap<String, FeatureReviewStatus>,
    pub(crate) active_feature_id: Option<String>,
    pub(crate) fence_undo: Option<FenceUndoEntry>,
    pub(crate) cloud_restore: Option<pcc_core::PointCloud>,
    pub(crate) cloud_edit_undo: Option<crate::panels::crop_segment::CloudEditUndo>,
    pub(crate) cloud_geom: Option<crate::panels::pair_pick_panel::CloudGeomUndo>,
    pub(crate) scalar_display_undo: Option<ScalarDisplayUndo>,
    pub(crate) scalar_field_undo: Option<ScalarFieldUndo>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QaStatusFilter {
    All,
    Pending,
    Accepted,
    Rejected,
}

pub(crate) fn qa_flag_is_visible(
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

pub(crate) const MAX_UNDO_HISTORY: usize = 64;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct WorkspaceState {
    pub(crate) version: u32,
    pub(crate) source_path: Option<PathBuf>,
    pub(crate) camera_target: [f32; 3],
    pub(crate) camera_distance: f32,
    pub(crate) camera_yaw: f32,
    pub(crate) camera_pitch: f32,
    pub(crate) class_mask: u32,
    pub(crate) show_grid: bool,
    pub(crate) overlay_hidden_layers: BTreeSet<String>,
    pub(crate) qa_queue: QaQueue,
    pub(crate) drafted_polylines: Vec<DxfPolyline3d>,
    #[serde(default)]
    pub(crate) added_points: Vec<DxfPoint3d>,
    #[serde(default)]
    pub(crate) feature_reviews: BTreeMap<String, FeatureReviewStatus>,
    #[serde(default)]
    pub(crate) custom_layers: Vec<String>,
    #[serde(default)]
    pub(crate) unit_override: Option<pcc_core::LinearUnit>,
    #[serde(default)]
    pub(crate) export_unit: Option<pcc_core::LinearUnit>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) crs_label_override: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) viewpoints: Vec<pcc_core::CameraViewpoint>,
}

impl PccApp {
    pub(crate) fn refresh_lines(&mut self) {
        let base = build_scene_lines(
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
            self.draft_closed,
            &self.measure_points,
            self.active_feature_id.as_deref(),
            self.section.alignment.as_ref(),
        );
        let z = self.fence.preview_z_local(
            self.cloud.bounds.min_local[2],
            self.cloud.bounds.max_local[2],
            self.cloud.origin_world.z,
        );
        let with_fence =
            build_scene_lines_with_fence(base, &self.fence.polygon_xy, z, self.cloud.origin_world);
        let with_contours = self.with_surface_contours(with_fence);
        let with_survey = self.with_survey_overlays(with_contours);
        self.pending_lines_upload = Some(self.append_crop_overlay_lines(with_survey));
    }

    pub(crate) fn all_review_features(&self) -> Vec<ReviewFeatureItem> {
        let mut out = Vec::new();
        let o = self.cloud.origin_world;
        let to_local = |p: [f64; 3]| -> [f32; 3] {
            [
                (p[0] - o.x) as f32,
                (p[1] - o.y) as f32,
                (p[2] - o.z) as f32,
            ]
        };

        // Point assets first (POLE, SIGN) so punchcarding through point assets is instant.
        if let Some(ov) = &self.overlay_dxf {
            let mut per_layer_idx: BTreeMap<&str, usize> = BTreeMap::new();
            for (idx, pt) in ov.points.iter().enumerate() {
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
                    source: FeatureRef::OverlayPoint(idx),
                    vertex_count: 1,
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
                source: FeatureRef::AddedPoint(i),
                vertex_count: 1,
            });
        }
        if let Some(ov) = &self.overlay_dxf {
            let mut per_layer_idx: BTreeMap<&str, usize> = BTreeMap::new();
            for (idx, pl) in ov.polylines.iter().enumerate() {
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
                let span =
                    ((last[0] - first[0]).hypot(last[1] - first[1]) as f32).clamp(10.0, 36.0);
                out.push(ReviewFeatureItem {
                    id,
                    layer: pl.layer.clone(),
                    label: format!("{} L#{} ({}v)", pl.layer, *n, pl.vertices.len()),
                    origin: FeatureOrigin::AiExtracted,
                    status,
                    center_local: to_local(mid),
                    focus_dist: span,
                    source: FeatureRef::OverlayPolyline(idx),
                    vertex_count: pl.vertices.len(),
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
                source: FeatureRef::DraftedPolyline(i),
                vertex_count: pl.vertices.len(),
            });
        }
        out
    }

    pub(crate) fn visible_review_features(&self) -> Vec<ReviewFeatureItem> {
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

    pub(crate) fn layer_punchcard_summary(&self) -> BTreeMap<String, LayerPunchcardSummary> {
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

    pub(crate) fn focus_review_feature(&mut self, item: &ReviewFeatureItem) {
        self.active_feature_id = Some(item.id.clone());
        self.camera.focus_on(item.center_local, item.focus_dist);
        if matches!(
            item.source,
            FeatureRef::OverlayPoint(_) | FeatureRef::AddedPoint(_)
        ) && self.camera.pitch > 1.15
        {
            self.camera.pitch = 0.45;
        }
        self.profile_center_x = item.center_local[0];
        self.sync_slice_to_profile();
        self.refresh_lines();
        self.scroll_to_active_review = true;
    }

    pub(crate) fn sync_qa_flags_for_feature(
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

    pub(crate) fn sync_features_for_qa_flag(&mut self, flag: &QaFlag, status: QaStatus) {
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

    pub(crate) fn punch_active_feature(&mut self, new_status: FeatureReviewStatus) -> bool {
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

    pub(crate) fn step_visible_review(&mut self, delta: isize) -> bool {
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

    pub(crate) fn push_undo_snapshot(&mut self) {
        self.undo_stack.push(self.capture_undo_snapshot(None));
        if self.undo_stack.len() > MAX_UNDO_HISTORY {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
    }

    pub(crate) fn reconcile_polyline_edit_metadata(
        &mut self,
        old_ids: &[String],
        new_ids: &[String],
    ) {
        let mut preserved_status: Option<FeatureReviewStatus> = None;
        let mut active_matched = false;
        for old_id in old_ids {
            if self.active_feature_id.as_deref() == Some(old_id.as_str()) {
                active_matched = true;
            }
            if let Some(st) = self.feature_reviews.remove(old_id) {
                preserved_status = match (preserved_status, st) {
                    (Some(FeatureReviewStatus::Rejected), _)
                    | (_, FeatureReviewStatus::Rejected) => Some(FeatureReviewStatus::Rejected),
                    (Some(FeatureReviewStatus::Verified), _)
                    | (_, FeatureReviewStatus::Verified) => Some(FeatureReviewStatus::Verified),
                    _ => Some(st),
                };
            }
        }
        if let Some(st) = preserved_status {
            for new_id in new_ids {
                self.feature_reviews.insert(new_id.clone(), st);
            }
        }
        if active_matched {
            self.active_feature_id = new_ids.first().cloned();
        }
    }

    pub(crate) fn apply_polyline_edit<T>(
        &mut self,
        target: PolylineEditTarget,
        op: impl FnOnce(&mut DxfDocument) -> pcc_core::Result<T>,
    ) -> std::result::Result<T, String> {
        let polylines = match target {
            PolylineEditTarget::Overlay => self
                .overlay_dxf
                .as_ref()
                .map(|d| d.polylines.clone())
                .unwrap_or_default(),
            PolylineEditTarget::Drafted => self.drafted_polylines.clone(),
        };
        let mut temp_doc = DxfDocument {
            polylines,
            ..DxfDocument::default()
        };
        let out = op(&mut temp_doc).map_err(|e| e.to_string())?;
        self.push_undo_snapshot();
        match target {
            PolylineEditTarget::Overlay => {
                if let Some(ov) = &mut self.overlay_dxf {
                    ov.polylines = temp_doc.polylines;
                } else {
                    self.overlay_dxf = Some(temp_doc);
                }
            }
            PolylineEditTarget::Drafted => {
                self.drafted_polylines = temp_doc.polylines;
            }
        }
        self.refresh_lines();
        Ok(out)
    }

    pub(crate) fn polyline_count_for(&self, target: PolylineEditTarget) -> usize {
        match target {
            PolylineEditTarget::Overlay => self
                .overlay_dxf
                .as_ref()
                .map(|d| d.polylines.len())
                .unwrap_or(0),
            PolylineEditTarget::Drafted => self.drafted_polylines.len(),
        }
    }

    pub(crate) fn polyline_id_at(
        &self,
        target: PolylineEditTarget,
        poly_idx: usize,
    ) -> Option<String> {
        let pl = match target {
            PolylineEditTarget::Overlay => self.overlay_dxf.as_ref()?.polylines.get(poly_idx)?,
            PolylineEditTarget::Drafted => self.drafted_polylines.get(poly_idx)?,
        };
        Some(feature_id_for_polyline(&pl.layer, &pl.vertices))
    }

    pub(crate) fn find_nearest_join_partner(
        &self,
        target: PolylineEditTarget,
        poly_idx: usize,
    ) -> Option<usize> {
        match target {
            PolylineEditTarget::Overlay => {
                let ov = self.overlay_dxf.as_ref()?;
                find_nearest_same_layer_polyline(ov, poly_idx)
            }
            PolylineEditTarget::Drafted => {
                let temp = DxfDocument {
                    polylines: self.drafted_polylines.clone(),
                    ..DxfDocument::default()
                };
                find_nearest_same_layer_polyline(&temp, poly_idx)
            }
        }
    }

    pub(crate) fn set_active_qa_status_with_undo(&mut self, status: QaStatus) -> bool {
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

    fn apply_undo_entry(&mut self, entry: UndoSnapshot) -> UndoSnapshot {
        let inv_fence = entry.fence_undo.map(|e| self.swap_fence_undo(e));
        let inv_cloud = entry.cloud_edit_undo.map(|e| self.restore_cloud_edit(e));
        let (inv_sdisp, inv_sfield) =
            self.swap_scalar_undo_pair(entry.scalar_display_undo, entry.scalar_field_undo);
        let mut inv = self.capture_undo_snapshot(inv_fence);
        inv.cloud_edit_undo = inv_cloud;
        inv.scalar_display_undo = inv_sdisp;
        inv.scalar_field_undo = inv_sfield;
        if entry.cloud_restore.is_some() {
            inv.cloud_restore = Some(self.cloud.clone());
        }
        inv.cloud_geom = entry.cloud_geom.as_ref().map(|_| self.capture_cloud_geom());
        if let Some(geom) = entry.cloud_geom {
            self.restore_cloud_geom(geom);
        }
        self.restore_overlay(
            entry.overlay_polylines,
            entry.overlay_points,
            entry.overlay_header_comment,
        );
        self.restore_subsample_undo(entry.cloud_restore);
        self.survey.scalar.invalidate_gpu_aux();
        self.inline_edit.clear_active_tools();
        self.agent_toast = None;
        self.drafted_polylines = entry.drafted_polylines;
        self.added_points = entry.added_points;
        self.qa_queue.flags = entry.qa_flags;
        self.feature_reviews = entry.feature_reviews;
        self.active_feature_id = entry.active_feature_id;
        inv
    }

    pub(crate) fn undo(&mut self) -> bool {
        let Some(prev) = self.undo_stack.pop() else {
            return false;
        };
        let redo_snap = self.apply_undo_entry(prev);
        self.redo_stack.push(redo_snap);
        self.enforce_app_undo_budget();
        self.refresh_lines();
        self.status_msg = "Undo applied".into();
        true
    }

    pub(crate) fn redo(&mut self) -> bool {
        let Some(next) = self.redo_stack.pop() else {
            return false;
        };
        let undo_snap = self.apply_undo_entry(next);
        self.undo_stack.push(undo_snap);
        self.enforce_app_undo_budget();
        self.refresh_lines();
        self.status_msg = "Redo applied".into();
        true
    }

    pub(crate) fn validate_workspace_path(path: &std::path::Path) -> Result<(), String> {
        let s = path.to_string_lossy();
        if s.trim().is_empty() || s.chars().any(|c| c.is_control()) {
            return Err("Invalid workspace path".into());
        }
        if !s.to_ascii_lowercase().ends_with(".pcc.json") {
            return Err("Workspace path must end with .pcc.json".into());
        }
        // Best-effort check for local desktop drag-and-drop/dialog paths (not atomic O_NOFOLLOW; subject to TOCTOU).
        if let Ok(meta) = std::fs::symlink_metadata(path) {
            if meta.file_type().is_symlink() {
                return Err("Refusing to access workspace through a symlink".into());
            }
        }
        Ok(())
    }

    pub(crate) fn apply_workspace_state(
        &mut self,
        ws: WorkspaceState,
    ) -> Result<WorkspaceState, String> {
        if !ws.camera_target.iter().all(|v| v.is_finite())
            || !ws.camera_distance.is_finite()
            || !ws.camera_yaw.is_finite()
            || !ws.camera_pitch.is_finite()
        {
            return Err("Invalid workspace: camera fields must be finite numbers".into());
        }
        let validated_crs_label =
            Self::validate_workspace_crs_label(ws.crs_label_override.as_deref())?;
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
                return Err(format!(
                    "Invalid workspace QA flag {}: non-finite vertex",
                    flag.id
                ));
            }
        }
        let validated_custom_layers =
            crate::panels::draft_controls::validate_custom_layers(&ws.custom_layers)?;
        for vp in &ws.viewpoints {
            pcc_core::validate_viewpoint(vp)
                .map_err(|e| format!("Invalid workspace viewpoint {}: {e}", vp.id))?;
        }
        // Loading a workspace replaces the session cleanly; clear undo/redo so undo never
        // produces a mixed camera/polyline state or applies stale fence point indices,
        // and invalidate in-flight tile appends.
        self.tiles.bump_generation();
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.camera.target = glam::Vec3::from_array(ws.camera_target);
        self.camera.distance = ws.camera_distance.clamp(1.0, 20_000.0);
        self.camera.yaw = ws.camera_yaw;
        self.camera.pitch = ws.camera_pitch.clamp(-1.52, 1.52);
        self.stop_camera_path_internal();
        self.camera_path.viewpoints = ws.viewpoints.clone();
        self.camera_path.bump_viewpoint_seq_from_loaded();
        self.class_mask = ws.class_mask;
        self.sync_gcp_class_mask();
        self.show_grid = ws.show_grid;
        self.overlay_hidden_layers = ws.overlay_hidden_layers.clone();
        self.qa_queue = ws.qa_queue.clone();
        self.drafted_polylines = validated_drafts.polylines;
        self.added_points = validated_drafts.points;
        self.feature_reviews = ws.feature_reviews.clone();
        self.custom_layers = validated_custom_layers;
        self.active_feature_id = None;
        self.draft_active.clear();
        self.inline_edit.clear_active_tools();
        self.draft_closed = false;
        self.fence.reset();
        self.surface.reset_for_new_cloud();
        self.apply_unit_settings(ws.unit_override, ws.export_unit, validated_crs_label);
        self.refresh_lines();
        Ok(ws)
    }

    pub(crate) fn load_workspace_from_path(
        &mut self,
        path: &std::path::Path,
    ) -> Result<WorkspaceState, String> {
        Self::validate_workspace_path(path)?;
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read workspace: {}", e))?;
        let ws: WorkspaceState =
            serde_json::from_str(&raw).map_err(|e| format!("Invalid workspace JSON: {}", e))?;
        self.apply_workspace_state(ws)
    }

    pub(crate) fn focus_active_qa(&mut self) {
        if let Some(f) = self.qa_queue.active() {
            let pos = f.pos_local;
            self.camera.focus_on(pos, 14.0);
            if self.camera.pitch > 1.15 {
                self.camera.pitch = 0.45;
            }
            self.profile_center_x = pos[0];
            self.sync_slice_to_profile();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;
    use pcc_core::DxfDocument;
    use serde_json::json;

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
            custom_layers: Vec::new(),
            unit_override: None,
            export_unit: None,
            crs_label_override: None,
            viewpoints: Vec::new(),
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
            custom_layers: Vec::new(),
            unit_override: None,
            export_unit: None,
            crs_label_override: None,
            viewpoints: Vec::new(),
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
            custom_layers: Vec::new(),
            unit_override: None,
            export_unit: None,
            crs_label_override: None,
            viewpoints: Vec::new(),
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
        let qa_path =
            std::env::temp_dir().join(format!("pcc_qa_replace_{}.json", std::process::id()));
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
            false,
            &[],
            None,
            None,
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
            false,
            &[],
            None,
            None,
        );
        assert!(filtered_lines.len() < baseline_lines.len());

        // 2. Status filter (Pending / Accepted / Rejected / All) filters QA queue accurately.
        app.overlay_hidden_layers.clear();
        app.set_active_qa_status_with_undo(QaStatus::Accepted); // accepts QA-001
        app.set_active_qa_status_with_undo(QaStatus::Rejected); // rejects QA-002

        let f_acc = app
            .handle_control_rpc(
                json!(402),
                "pcc.view",
                &json!({"qa_status_filter": "accepted"}),
            )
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
            .handle_control_rpc(
                json!(403),
                "pcc.view",
                &json!({"qa_status_filter": "rejected"}),
            )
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
            .handle_control_rpc(
                json!(404),
                "pcc.view",
                &json!({"qa_status_filter": "bogus"}),
            )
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
            false,
            &[],
            None,
            None,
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
            false,
            &[],
            None,
            None,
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
        let dxf_out =
            std::env::temp_dir().join(format!("pcc_punch_export_{}.dxf", std::process::id()));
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
        let ws_path =
            std::env::temp_dir().join(format!("pcc_punch_ws_{}.pcc.json", std::process::id()));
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
            class_mask: !(1u32 << 5),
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
            custom_layers: Vec::new(),
            unit_override: None,
            export_unit: None,
            crs_label_override: None,
            viewpoints: Vec::new(),
        };
        app.apply_workspace_state(ws).unwrap();
        // Undo immediately after workspace load must be a no-op (never leaves mixed camera/draft state).
        assert!(!app.undo());
        assert_eq!(app.drafted_polylines.len(), 1);
        assert!(!app.show_grid);
    }

    #[test]
    fn focusing_point_or_qa_from_top_view_tilts_to_oblique_pitch() {
        let mut app = test_app(false);
        let o = app.cloud.origin_world;
        let mut ov = DxfDocument::default();
        ov.add_point("POLE", [o.x + 5.0, o.y + 3.0, o.z]).unwrap();
        app.overlay_dxf = Some(ov);

        // Top-down view on QA flag tilts obliquely so vertical poles remain visible.
        app.camera.set_top_view();
        assert!(app.camera.pitch > 1.15);
        app.focus_active_qa();
        assert!((app.camera.pitch - 0.45).abs() < 1e-4);

        // Top-down view on All Features point tilts obliquely and refreshes lines.
        app.camera.set_top_view();
        app.pending_lines_upload = None;
        let item = app
            .all_review_features()
            .into_iter()
            .find(|it| it.layer == "POLE")
            .unwrap();
        app.focus_review_feature(&item);
        assert!((app.camera.pitch - 0.45).abs() < 1e-4);
        assert!(app.pending_lines_upload.is_some());
    }

    #[test]
    fn workspace_custom_layers_roundtrip_and_rejects_invalid() {
        let mut app = test_app(false);
        app.custom_layers = vec!["BUILDING_PAD".into(), "EDGE_GRAVEL".into()];
        let ws_path = std::env::temp_dir().join(format!(
            "pcc_custom_layers_ws_{}.pcc.json",
            std::process::id()
        ));
        app.save_workspace_to_path(&ws_path).unwrap();

        let mut app2 = test_app(false);
        let loaded = app2.load_workspace_from_path(&ws_path).unwrap();
        assert_eq!(loaded.custom_layers, vec!["BUILDING_PAD", "EDGE_GRAVEL"]);
        assert_eq!(app2.custom_layers, vec!["BUILDING_PAD", "EDGE_GRAVEL"]);
        let _ = std::fs::remove_file(&ws_path);

        // Invalid custom layer name must be rejected on load.
        let ws_bad = WorkspaceState {
            version: 1,
            source_path: None,
            camera_target: [0.0, 0.0, 0.0],
            camera_distance: 50.0,
            camera_yaw: 0.0,
            camera_pitch: 0.5,
            class_mask: u32::MAX,
            show_grid: true,
            overlay_hidden_layers: BTreeSet::new(),
            qa_queue: QaQueue::default(),
            drafted_polylines: Vec::new(),
            added_points: Vec::new(),
            feature_reviews: BTreeMap::new(),
            custom_layers: vec!["BAD LAYER".into()],
            unit_override: None,
            export_unit: None,
            crs_label_override: None,
            viewpoints: Vec::new(),
        };
        assert!(app2.apply_workspace_state(ws_bad).is_err());
    }

    #[test]
    fn workspace_legacy_json_without_custom_layers_loads_cleanly() {
        let legacy_json = r#"{
            "version": 1,
            "source_path": null,
            "camera_target": [0.0, 0.0, 0.0],
            "camera_distance": 50.0,
            "camera_yaw": -0.75,
            "camera_pitch": 0.5,
            "class_mask": 4294967295,
            "show_grid": true,
            "overlay_hidden_layers": [],
            "qa_queue": { "flags": [], "active_index": 0 },
            "drafted_polylines": []
        }"#;
        let ws: WorkspaceState = serde_json::from_str(legacy_json).unwrap();
        assert!(ws.custom_layers.is_empty());
        assert!(ws.viewpoints.is_empty());
        let mut app = test_app(false);
        app.custom_layers = vec!["OLD".into()];
        app.draft_closed = true;
        app.apply_workspace_state(ws).unwrap();
        assert!(app.custom_layers.is_empty());
        assert!(!app.draft_closed);
    }

    #[test]
    fn workspace_viewpoints_roundtrip_and_validate() {
        let mut app = test_app(false);
        let vp = pcc_core::CameraViewpoint {
            id: "vp-7".into(),
            name: "Culvert".into(),
            eye: [12.0, -18.0, 8.0],
            target: [0.0, 0.0, 1.0],
            up: Some([0.0, 0.0, 1.0]),
            fov_y_deg: 46.0,
            orthographic: false,
            duration_s: 2.5,
        };
        app.camera_path.viewpoints.push(vp.clone());
        let ws_path =
            std::env::temp_dir().join(format!("pcc_vp_ws_{}.pcc.json", std::process::id()));
        app.save_workspace_to_path(&ws_path).expect("save ws");

        let mut app2 = test_app(false);
        app2.load_workspace_from_path(&ws_path).expect("load ws");
        drop(std::fs::remove_file(&ws_path));
        assert_eq!(app2.camera_path.viewpoints, vec![vp]);
        assert!(app2.camera_path.next_viewpoint_seq >= 8);
    }
}
