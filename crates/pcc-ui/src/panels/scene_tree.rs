//! Multi-object Scene Tree window, CRUD operations, 4×4 affine transforms, merge, and
//! unified RAM-scaled Tier-2 undo/redo budget enforcement.

use super::crop_segment::SceneCloudEntity;
use crate::theme;
use crate::workspace::UndoSnapshot;
use crate::PccApp;
use eframe::egui;
use pcc_core::{
    default_undo_budget_bytes, enforce_tier2_undo_budget, merge_clouds, parse_matrix4x4_file,
    parse_matrix4x4_str, point_buffer_bytes, transform_cloud, write_transform_matrix4x4,
    MergeOptions, MergeResult, PointCloud, SceneCloud, SceneCloudSummary, SceneTree,
    TransformOptions, TransformResult, MAX_SCENE_CLOUDS,
};
use std::collections::{BTreeSet, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Clone)]
pub(crate) struct SceneTreeUiState {
    pub(crate) rename_target: Option<u64>,
    pub(crate) rename_buf: String,
    pub(crate) merge_selected: BTreeSet<u64>,
    pub(crate) merge_name: String,
    pub(crate) merge_allow_coarse: bool,
    pub(crate) merge_allow_mixed_crs: bool,
    pub(crate) show_transform_modal: bool,
    pub(crate) transform_target: Option<u64>,
    pub(crate) matrix_text: String,
    pub(crate) matrix_path: String,
    pub(crate) transform_allow_coarse: bool,
    pub(crate) message: String,
}

impl Default for SceneTreeUiState {
    fn default() -> Self {
        Self {
            rename_target: None,
            rename_buf: String::new(),
            merge_selected: BTreeSet::new(),
            merge_name: "merged".into(),
            merge_allow_coarse: false,
            merge_allow_mixed_crs: false,
            show_transform_modal: false,
            transform_target: None,
            matrix_text: "1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1".into(),
            matrix_path: String::new(),
            transform_allow_coarse: false,
            message: String::new(),
        }
    }
}

fn push_scalar_field_buffers(sf: &pcc_core::ScalarField, out: &mut Vec<(usize, usize)>) {
    let ptr = sf.values.ptr_usize();
    let bytes = sf.values.byte_size();
    if ptr != 0 && bytes != 0 {
        out.push((ptr, bytes));
    }
    if let Some(vm) = &sf.valid_mask {
        out.push((vm.as_ptr() as usize, vm.len()));
    }
}

fn push_cloud_scalar_buffers(cloud: &PointCloud, out: &mut Vec<(usize, usize)>) {
    for sf in cloud.scalar_fields.values() {
        push_scalar_field_buffers(sf, out);
    }
}

fn insert_cloud_live_ptrs(cloud: &PointCloud, live_ptrs: &mut HashSet<usize>) {
    live_ptrs.insert(cloud.points.as_ptr() as usize);
    for sf in cloud.scalar_fields.values() {
        live_ptrs.insert(sf.values.ptr_usize());
        if let Some(vm) = &sf.valid_mask {
            live_ptrs.insert(vm.as_ptr() as usize);
        }
    }
}

pub(crate) fn collect_snapshot_buffers(snap: &UndoSnapshot) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    if let Some(edit) = &snap.cloud_edit_undo {
        out.push((
            edit.active_cloud.points.as_ptr() as usize,
            point_buffer_bytes(edit.active_cloud.points.len()),
        ));
        push_cloud_scalar_buffers(&edit.active_cloud, &mut out);
        for ent in &edit.scene {
            out.push((
                ent.cloud.points.as_ptr() as usize,
                point_buffer_bytes(ent.cloud.points.len()),
            ));
            push_cloud_scalar_buffers(&ent.cloud, &mut out);
        }
        if let Some(sel) = &edit.selection {
            out.push((sel.as_ptr() as usize, sel.len()));
        }
    }
    if let Some(rest) = &snap.cloud_restore {
        out.push((
            rest.points.as_ptr() as usize,
            point_buffer_bytes(rest.points.len()),
        ));
        push_cloud_scalar_buffers(rest, &mut out);
    }
    if let Some(geom) = &snap.cloud_geom {
        out.push((
            geom.points.as_ptr() as usize,
            point_buffer_bytes(geom.points.len()),
        ));
    }
    if let Some(sf_undo) = &snap.scalar_field_undo {
        if let Some(sf) = &sf_undo.prev_field {
            push_scalar_field_buffers(sf, &mut out);
        }
    }
    out
}

impl PccApp {
    pub(crate) fn enforce_app_undo_budget(&mut self) {
        let mut live_ptrs = HashSet::new();
        insert_cloud_live_ptrs(&self.cloud, &mut live_ptrs);
        for ent in &self.crop.scene {
            insert_cloud_live_ptrs(&ent.cloud, &mut live_ptrs);
        }
        let budget = default_undo_budget_bytes();
        let report = enforce_tier2_undo_budget(
            budget,
            &live_ptrs,
            &mut self.undo_stack,
            &mut self.redo_stack,
            collect_snapshot_buffers,
        );
        if let Some(warn) = report.warning {
            self.status_msg = warn.clone();
            self.crop.scene_ui.message = warn;
            self.survey.scalar.status = self.status_msg.clone();
        }
    }

    pub(crate) fn snapshot_scene_tree(&self) -> SceneTree {
        let mut clouds = Vec::with_capacity(self.crop.scene.len() + 1);
        clouds.push(SceneCloud {
            id: self.cloud.id,
            visible: self.crop.active_visible,
            cloud: self.cloud.clone(),
        });
        for ent in &self.crop.scene {
            clouds.push(SceneCloud {
                id: ent.id,
                visible: ent.visible,
                cloud: ent.cloud.clone(),
            });
        }
        SceneTree::from_parts(clouds, self.cloud.id)
    }

    pub(crate) fn apply_scene_tree(&mut self, tree: SceneTree, activate_changed: bool) {
        let (clouds, active_id) = tree.into_parts();
        let prev_active_id = self.cloud.id;
        let mut next_active: Option<SceneCloud> = None;
        let mut stashed = Vec::with_capacity(clouds.len().saturating_sub(1));
        for sc in clouds {
            if sc.id == active_id && next_active.is_none() {
                next_active = Some(sc);
            } else {
                stashed.push(SceneCloudEntity {
                    id: sc.id,
                    visible: sc.visible,
                    cloud: sc.cloud,
                });
            }
        }
        self.crop.scene = stashed;
        if let Some(act) = next_active {
            self.crop.active_visible = act.visible;
            if activate_changed && act.id != prev_active_id {
                self.activate_cloud_entity(act.cloud);
                if !act.visible {
                    self.pending_gpu_upload = None;
                    self.pending_gpu_clear = true;
                }
            } else {
                self.cloud = act.cloud;
            }
        }
    }

    pub(crate) fn scene_list_summaries(&self) -> Vec<SceneCloudSummary> {
        self.snapshot_scene_tree().list_summaries()
    }

    pub(crate) fn scene_cloud_by_id(&self, id: u64) -> Option<&PointCloud> {
        if self.cloud.id == id {
            Some(&self.cloud)
        } else {
            self.crop
                .scene
                .iter()
                .find(|e| e.id == id)
                .map(|e| &e.cloud)
        }
    }

    pub(crate) fn scene_select_cloud(&mut self, id: u64) -> Result<(), String> {
        if id == self.cloud.id {
            return Ok(());
        }
        let before = self.snapshot_cloud_metadata();
        let mut tree = self.snapshot_scene_tree();
        tree.select(id).map_err(|e| e.to_string())?;
        self.apply_scene_tree(tree, true);
        self.push_cloud_undo(before);
        self.status_msg = format!(
            "Active cloud: {} ({} pts)",
            self.cloud.name,
            self.cloud.points.len()
        );
        Ok(())
    }

    pub(crate) fn scene_rename_cloud(&mut self, id: u64, name: String) -> Result<String, String> {
        let prev = self.scene_cloud_by_id(id).map(|c| c.name.clone());
        let before = self.snapshot_cloud_metadata();
        let mut tree = self.snapshot_scene_tree();
        let clean = tree.rename(id, name).map_err(|e| e.to_string())?;
        self.apply_scene_tree(tree, false);
        if prev.as_deref() != Some(clean.as_str()) {
            self.push_cloud_undo(before);
        }
        self.status_msg = format!("Renamed cloud {id} to {clean}");
        Ok(clean)
    }

    pub(crate) fn scene_set_visibility(&mut self, id: u64, visible: bool) -> Result<(), String> {
        let prev = if id == self.cloud.id {
            Some(self.crop.active_visible)
        } else {
            self.crop
                .scene
                .iter()
                .find(|e| e.id == id)
                .map(|e| e.visible)
        };
        let before = self.snapshot_cloud_metadata();
        let mut tree = self.snapshot_scene_tree();
        tree.set_visibility(id, visible)
            .map_err(|e| e.to_string())?;
        self.apply_scene_tree(tree, false);
        if prev != Some(visible) {
            self.push_cloud_undo(before);
        }
        if id == self.cloud.id {
            if visible {
                self.pending_gpu_clear = false;
                self.pending_gpu_upload = Some(Arc::clone(&self.cloud.points));
            } else {
                self.pending_gpu_upload = None;
                self.pending_gpu_clear = true;
            }
            self.refresh_lines();
        }
        Ok(())
    }

    pub(crate) fn scene_clone_cloud(
        &mut self,
        id: u64,
        new_name: Option<String>,
    ) -> Result<u64, String> {
        let before = self.snapshot_cloud_edit();
        let mut tree = self.snapshot_scene_tree();
        let new_id = tree.clone_cloud(id, new_name).map_err(|e| e.to_string())?;
        self.apply_scene_tree(tree, false);
        self.push_cloud_undo(before);
        self.status_msg = format!("Cloned scene cloud -> id {new_id}");
        Ok(new_id)
    }

    pub(crate) fn scene_delete_cloud(&mut self, id: u64) -> Result<(), String> {
        let before = self.snapshot_cloud_edit();
        let mut tree = self.snapshot_scene_tree();
        tree.delete(id).map_err(|e| e.to_string())?;
        self.apply_scene_tree(tree, true);
        self.crop.scene_ui.merge_selected.remove(&id);
        self.push_cloud_undo(before);
        self.status_msg = format!("Deleted scene cloud {id}");
        Ok(())
    }

    pub(crate) fn scene_merge_clouds(
        &mut self,
        ids: &[u64],
        opts: MergeOptions,
    ) -> Result<(u64, MergeResult), String> {
        if self.loading.is_some() {
            return Err("Cannot merge while a point cloud is loading".into());
        }
        if self.scene_cloud_count() >= MAX_SCENE_CLOUDS {
            return Err(format!(
                "Scene cloud limit reached ({MAX_SCENE_CLOUDS}); delete a cloud before merging"
            ));
        }
        if ids.len() < 2 {
            return Err("Select at least 2 scene clouds to merge".into());
        }
        let mut refs = Vec::with_capacity(ids.len());
        let mut seen = BTreeSet::new();
        for &id in ids {
            if !seen.insert(id) {
                continue;
            }
            let Some(c) = self.scene_cloud_by_id(id) else {
                return Err(format!("Scene cloud {id} not found"));
            };
            refs.push(c);
        }
        let (merged, res) = merge_clouds(&refs, opts).map_err(|e| e.to_string())?;
        let merged_count = refs.len();
        drop(refs);
        let new_id = merged.id;
        let before = self.snapshot_cloud_edit();
        let mut tree = self.snapshot_scene_tree();
        tree.add(merged, true).map_err(|e| e.to_string())?;
        self.apply_scene_tree(tree, true);
        self.push_cloud_undo(before);
        self.status_msg = format!(
            "Merged {} clouds -> {} ({} pts)",
            merged_count, res.name, res.point_count
        );
        Ok((new_id, res))
    }

    pub(crate) fn scene_transform_cloud(
        &mut self,
        id: Option<u64>,
        matrix: [[f64; 4]; 4],
        opts: TransformOptions,
    ) -> Result<TransformResult, String> {
        if self.loading.is_some() {
            return Err("Cannot transform while a point cloud is loading".into());
        }
        let target_id = id.unwrap_or(self.cloud.id);
        let Some(src) = self.scene_cloud_by_id(target_id) else {
            return Err(format!("Scene cloud {target_id} not found"));
        };
        let (transformed, res) = transform_cloud(src, &matrix, opts).map_err(|e| e.to_string())?;
        let before = self.snapshot_cloud_edit();
        if self.cloud.id == target_id {
            self.cloud = transformed;
            self.class_counts = crate::viewport::compute_class_counts(&self.cloud.points);
            self.pending_gpu_upload = Some(Arc::clone(&self.cloud.points));
            self.invalidate_spatial_index();
            self.schedule_spatial_index_build();
            self.refresh_lines();
        } else if let Some(ent) = self.crop.scene.iter_mut().find(|e| e.id == target_id) {
            ent.cloud = transformed;
        }
        self.push_cloud_undo(before);
        self.status_msg = format!(
            "Applied 4x4 affine transform to cloud {target_id} ({} pts)",
            res.point_count
        );
        Ok(res)
    }

    pub(crate) fn draw_scene_tree_window(&mut self, ctx: &egui::Context) {
        if !self.crop.show_scene_window {
            return;
        }
        let mut open = self.crop.show_scene_window;
        let summaries = self.scene_list_summaries();
        let mut action_select = None;
        let mut action_vis = None;
        let mut action_clone = None;
        let mut action_delete = None;
        let mut action_rename_commit: Option<(u64, String)> = None;
        let mut action_merge = false;

        egui::Window::new("Scene Tree")
            .open(&mut open)
            .default_width(380.0)
            .show(ctx, |ui| {
                ui.label(
                    egui::RichText::new(format!(
                        "{} / {} clouds (each retains its own f64 origin_world)",
                        summaries.len(),
                        MAX_SCENE_CLOUDS
                    ))
                    .small()
                    .color(theme::TEXT_MUTED),
                );
                ui.separator();
                for s in &summaries {
                    ui.horizontal(|ui| {
                        let mut vis = s.visible;
                        let tip = if s.active {
                            "Toggle active cloud visibility"
                        } else {
                            "Select cloud to toggle visibility (active cloud renders)"
                        };
                        if ui
                            .add_enabled(s.active, egui::Checkbox::without_text(&mut vis))
                            .on_hover_text(tip)
                            .clicked()
                        {
                            action_vis = Some((s.id, vis));
                        }
                        let mut checked_merge = self.crop.scene_ui.merge_selected.contains(&s.id);
                        if ui
                            .checkbox(&mut checked_merge, "")
                            .on_hover_text("Select for Merge")
                            .clicked()
                        {
                            if checked_merge {
                                self.crop.scene_ui.merge_selected.insert(s.id);
                            } else {
                                self.crop.scene_ui.merge_selected.remove(&s.id);
                            }
                        }
                        let label = if s.active {
                            format!("* {} ({} pts)", s.name, s.point_count)
                        } else {
                            format!("{} ({} pts)", s.name, s.point_count)
                        };
                        if ui.selectable_label(s.active, label).clicked() && !s.active {
                            action_select = Some(s.id);
                        }
                        if ui.small_button("Ren").clicked() {
                            self.crop.scene_ui.rename_target = Some(s.id);
                            self.crop.scene_ui.rename_buf = s.name.clone();
                        }
                        if ui.small_button("Clone").clicked() {
                            action_clone = Some(s.id);
                        }
                        if ui.small_button("4×4").clicked() {
                            self.crop.scene_ui.transform_target = Some(s.id);
                            self.crop.scene_ui.show_transform_modal = true;
                        }
                        if summaries.len() > 1 && ui.small_button("Del").clicked() {
                            action_delete = Some(s.id);
                        }
                    });
                    ui.label(
                        egui::RichText::new(format!(
                            "   origin: [{:.2}, {:.2}, {:.2}] ({})",
                            s.origin_world[0], s.origin_world[1], s.origin_world[2], s.crs_units
                        ))
                        .small()
                        .color(theme::TEXT_MUTED),
                    );
                }

                if let Some(tid) = self.crop.scene_ui.rename_target {
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.label("Rename:");
                        ui.text_edit_singleline(&mut self.crop.scene_ui.rename_buf);
                        if ui.button("Apply").clicked() {
                            action_rename_commit =
                                Some((tid, self.crop.scene_ui.rename_buf.clone()));
                        }
                        if ui.button("Cancel").clicked() {
                            self.crop.scene_ui.rename_target = None;
                        }
                    });
                }

                ui.separator();
                ui.horizontal(|ui| {
                    ui.label("Merge name:");
                    ui.text_edit_singleline(&mut self.crop.scene_ui.merge_name);
                    let enabled = self.crop.scene_ui.merge_selected.len() >= 2;
                    if ui
                        .add_enabled(enabled, egui::Button::new("Merge Selected"))
                        .clicked()
                    {
                        action_merge = true;
                    }
                });
                ui.horizontal(|ui| {
                    ui.checkbox(&mut self.crop.scene_ui.merge_allow_coarse, "Allow >8km");
                    ui.checkbox(
                        &mut self.crop.scene_ui.merge_allow_mixed_crs,
                        "Allow mixed CRS",
                    );
                });
                if !self.crop.scene_ui.message.is_empty() {
                    ui.label(
                        egui::RichText::new(&self.crop.scene_ui.message)
                            .small()
                            .color(theme::ACCENT_CYAN),
                    );
                }
            });

        self.crop.show_scene_window = open;
        if let Some(id) = action_select {
            if let Err(e) = self.scene_select_cloud(id) {
                self.crop.scene_ui.message = e;
            }
        }
        if let Some((id, vis)) = action_vis {
            if let Err(e) = self.scene_set_visibility(id, vis) {
                self.crop.scene_ui.message = e;
            }
        }
        if let Some(id) = action_clone {
            if let Err(e) = self.scene_clone_cloud(id, None) {
                self.crop.scene_ui.message = e;
            }
        }
        if let Some(id) = action_delete {
            if let Err(e) = self.scene_delete_cloud(id) {
                self.crop.scene_ui.message = e;
            }
        }
        if let Some((id, name)) = action_rename_commit {
            match self.scene_rename_cloud(id, name) {
                Ok(_) => self.crop.scene_ui.rename_target = None,
                Err(e) => self.crop.scene_ui.message = e,
            }
        }
        if action_merge {
            let ids: Vec<u64> = self.crop.scene_ui.merge_selected.iter().copied().collect();
            let opts = MergeOptions {
                name: self.crop.scene_ui.merge_name.clone(),
                allow_coarse_origin: self.crop.scene_ui.merge_allow_coarse,
                allow_mixed_crs: self.crop.scene_ui.merge_allow_mixed_crs,
                allow_lossy_scalar_widen: false,
            };
            match self.scene_merge_clouds(&ids, opts) {
                Ok((_, res)) => {
                    self.crop.scene_ui.merge_selected.clear();
                    self.crop.scene_ui.message = format!("Merged {} pts", res.point_count);
                }
                Err(e) => self.crop.scene_ui.message = e,
            }
        }

        self.draw_scene_transform_modal(ctx);
    }

    fn draw_scene_transform_modal(&mut self, ctx: &egui::Context) {
        if !self.crop.scene_ui.show_transform_modal {
            return;
        }
        let mut open = self.crop.scene_ui.show_transform_modal;
        let mut do_apply = false;
        let mut do_load = false;
        let mut do_export = false;
        egui::Window::new("4×4 Affine Transform")
            .open(&mut open)
            .default_width(360.0)
            .show(ctx, |ui| {
                ui.label("Row-major 4×4 f64 matrix (bottom row must be [0 0 0 1]):");
                ui.add(
                    egui::TextEdit::multiline(&mut self.crop.scene_ui.matrix_text)
                        .desired_rows(4)
                        .desired_width(f32::INFINITY)
                        .code_editor(),
                );
                ui.horizontal(|ui| {
                    ui.label("File:");
                    ui.text_edit_singleline(&mut self.crop.scene_ui.matrix_path);
                    if ui.button("Load").clicked() {
                        do_load = true;
                    }
                    if ui.button("Export").clicked() {
                        do_export = true;
                    }
                });
                ui.checkbox(
                    &mut self.crop.scene_ui.transform_allow_coarse,
                    "Allow >8,192 m half-extent",
                );
                if ui.button("Apply Transform (Undoable)").clicked() {
                    do_apply = true;
                }
            });
        self.crop.scene_ui.show_transform_modal = open;
        if do_load {
            let p = PathBuf::from(self.crop.scene_ui.matrix_path.trim());
            match parse_matrix4x4_file(&p) {
                Ok(m) => {
                    self.crop.scene_ui.matrix_text = m
                        .iter()
                        .map(|r| format!("{:.9} {:.9} {:.9} {:.9}", r[0], r[1], r[2], r[3]))
                        .collect::<Vec<_>>()
                        .join("\n");
                    self.crop.scene_ui.message = format!("Loaded {}", p.display());
                }
                Err(e) => self.crop.scene_ui.message = e.to_string(),
            }
        }
        if do_export {
            let p = PathBuf::from(self.crop.scene_ui.matrix_path.trim());
            match parse_matrix4x4_str(&self.crop.scene_ui.matrix_text)
                .and_then(|m| write_transform_matrix4x4(&p, &m))
            {
                Ok(()) => self.crop.scene_ui.message = format!("Exported {}", p.display()),
                Err(e) => self.crop.scene_ui.message = e.to_string(),
            }
        }
        if do_apply {
            match parse_matrix4x4_str(&self.crop.scene_ui.matrix_text) {
                Ok(m) => {
                    let opts = TransformOptions {
                        allow_coarse_origin: self.crop.scene_ui.transform_allow_coarse,
                    };
                    match self.scene_transform_cloud(self.crop.scene_ui.transform_target, m, opts) {
                        Ok(res) => {
                            self.crop.scene_ui.message = format!(
                                "Transformed {} pts (half-extent {:.2} m)",
                                res.point_count, res.max_half_extent_m
                            );
                        }
                        Err(e) => self.crop.scene_ui.message = e,
                    }
                }
                Err(e) => self.crop.scene_ui.message = e.to_string(),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;
    use pcc_core::{CloudPointGpu, ENV_UNDO_BUDGET_MB};

    #[test]
    fn large_cloud_3_5m_sheared_transform_undo_is_bit_exact() {
        // Ensure we use the default >=256 MiB floor (3.5M * 20 B = 70 MiB).
        std::env::remove_var(ENV_UNDO_BUDGET_MB);
        let mut app = test_app(false);
        let n = 3_500_000usize;
        let pts: Vec<CloudPointGpu> = (0..n)
            .map(|i| {
                CloudPointGpu::from_raw_intensity(
                    [(i % 1000) as f32 * 0.1, (i / 1000) as f32 * 0.05, 1.25],
                    (i % 65535) as u16,
                    [100, 150, 200, 255],
                    2,
                )
            })
            .collect();
        app.cloud.points = Arc::new(pts);
        pcc_core::recompute_cloud_bounds(&mut app.cloud);
        let before_pts = Arc::clone(&app.cloud.points);
        let before_origin = app.cloud.origin_world;

        let shear = [
            [1.1, 0.2, 0.0, 10.0],
            [0.0, 0.9, 0.1, -5.0],
            [0.0, 0.0, 1.05, 2.5],
            [0.0, 0.0, 0.0, 1.0],
        ];
        app.scene_transform_cloud(None, shear, TransformOptions::default())
            .expect("sheared transform on 3.5M pts should succeed");
        assert!(
            app.undo(),
            "Tier-2 undo must be retained for 3.5M pts (~70 MiB)"
        );
        assert_eq!(app.cloud.origin_world, before_origin);
        assert_eq!(app.cloud.points.len(), before_pts.len());
        // Check exact bit equality across head, middle, and tail samples + full Arc pointer check.
        assert!(Arc::ptr_eq(&app.cloud.points, &before_pts));
        for idx in [0, n / 3, n / 2, n - 1] {
            for k in 0..3 {
                assert_eq!(
                    app.cloud.points[idx].pos[k].to_bits(),
                    before_pts[idx].pos[k].to_bits()
                );
            }
            assert_eq!(app.cloud.points[idx].rgba, before_pts[idx].rgba);
            assert_eq!(app.cloud.points[idx].packed_ic, before_pts[idx].packed_ic);
        }
    }

    #[test]
    fn scene_merge_at_max_32_clouds_errors() {
        let mut app = test_app(false);
        let base_id = app.cloud.id;
        let mut second_id = base_id;
        for i in 1..MAX_SCENE_CLOUDS {
            let id = app
                .scene_clone_cloud(base_id, Some(format!("c_{i}")))
                .unwrap();
            second_id = id;
        }
        assert_eq!(app.scene_cloud_count(), MAX_SCENE_CLOUDS);
        let err = app
            .scene_merge_clouds(&[base_id, second_id], MergeOptions::default())
            .expect_err("merging at MAX_SCENE_CLOUDS must fail instead of producing 33");
        assert!(err.contains("limit"), "unexpected error: {err}");
        assert_eq!(app.scene_cloud_count(), MAX_SCENE_CLOUDS);
    }

    #[test]
    fn undo_selection_mask_counted_and_budget_capped_on_repeated_edits() {
        let mut app = test_app(false);
        let base_id = app.cloud.id;
        app.crop.selection = Some(vec![true; 4096]);
        let snap = app.snapshot_cloud_edit();
        let mut with_edit = app.capture_undo_snapshot(None);
        with_edit.cloud_edit_undo = Some(snap);
        let bufs = collect_snapshot_buffers(&with_edit);
        assert!(bufs.iter().any(|&(_, len)| len == 4096));

        for _ in 0..(crate::workspace::MAX_UNDO_HISTORY + 12) {
            let cid = app.scene_clone_cloud(base_id, None).unwrap();
            app.scene_delete_cloud(cid).unwrap();
        }
        assert!(app.undo_stack.len() <= crate::workspace::MAX_UNDO_HISTORY);
        assert!(app.undo());
        assert!(
            app.undo_stack.len() + app.redo_stack.len() <= crate::workspace::MAX_UNDO_HISTORY + 1
        );
    }

    #[test]
    fn scene_hide_active_cloud_clears_gpu_upload_and_reshow_reuploads() {
        let mut app = test_app(false);
        let id = app.cloud.id;
        app.pending_gpu_upload = Some(Arc::clone(&app.cloud.points));
        app.pending_gpu_clear = false;

        app.scene_set_visibility(id, false).unwrap();
        assert!(!app.crop.active_visible);
        assert!(app.pending_gpu_upload.is_none());
        assert!(app.pending_gpu_clear);

        app.scene_set_visibility(id, true).unwrap();
        assert!(app.crop.active_visible);
        assert!(!app.pending_gpu_clear);
        assert!(app.pending_gpu_upload.is_some());
    }

    #[test]
    fn rename_and_visibility_are_undoable_with_zero_retained_bytes() {
        let mut app = test_app(false);
        let id = app.cloud.id;
        let orig_name = app.cloud.name.clone();
        let mut live = HashSet::new();
        live.insert(app.cloud.points.as_ptr() as usize);

        app.crop.selection = Some(vec![true; 8192]);
        app.scene_rename_cloud(id, "renamed_cloud".into()).unwrap();
        app.scene_set_visibility(id, false).unwrap();
        assert_eq!(app.undo_stack.len(), 2);
        let retained: usize = app
            .undo_stack
            .iter()
            .map(|s| pcc_core::unique_retained_bytes(&live, collect_snapshot_buffers(s)))
            .sum();
        assert_eq!(
            retained, 0,
            "Tier-1 metadata undo must retain 0 point bytes"
        );

        assert!(app.undo());
        assert!(app.crop.active_visible);
        assert!(app.pending_gpu_upload.is_some());
        assert!(!app.pending_gpu_clear);
        assert_eq!(app.crop.selection.as_ref().map(|v| v.len()), Some(8192));

        assert!(app.undo());
        assert_eq!(app.cloud.name, orig_name);
        assert_eq!(app.crop.selection.as_ref().map(|v| v.len()), Some(8192));

        let id2 = app.scene_clone_cloud(id, Some("second".into())).unwrap();
        app.scene_select_cloud(id2).unwrap();
        assert_eq!(app.cloud.id, id2);
        assert!(app.undo());
        assert_eq!(app.cloud.id, id);
    }
}
