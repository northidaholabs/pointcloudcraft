//! Multi-object Scene Tree window, CRUD operations, 4×4 affine transforms, merge, and
//! unified RAM-scaled Tier-2 undo/redo budget enforcement.

use super::crop_segment::SceneCloudEntity;
use crate::theme;
use crate::workspace::UndoSnapshot;
use crate::PccApp;
use eframe::egui;
use pcc_core::{
    default_undo_budget_bytes, enforce_tier2_undo_budget, merge_clouds, next_cloud_id,
    parse_matrix4x4_file, parse_matrix4x4_str, point_buffer_bytes, transform_cloud,
    validate_cloud_name, write_transform_matrix4x4, MergeOptions, MergeResult, PointCloud,
    SceneCloudSummary, TransformOptions, TransformResult, MAX_SCENE_CLOUDS,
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

fn collect_snapshot_buffers(snap: &UndoSnapshot) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    if let Some(edit) = &snap.cloud_edit_undo {
        out.push((
            edit.active_cloud.points.as_ptr() as usize,
            point_buffer_bytes(edit.active_cloud.points.len()),
        ));
        for ent in &edit.scene {
            out.push((
                ent.cloud.points.as_ptr() as usize,
                point_buffer_bytes(ent.cloud.points.len()),
            ));
        }
    }
    if let Some(rest) = &snap.cloud_restore {
        out.push((
            rest.points.as_ptr() as usize,
            point_buffer_bytes(rest.points.len()),
        ));
    }
    if let Some(geom) = &snap.cloud_geom {
        out.push((
            geom.points.as_ptr() as usize,
            point_buffer_bytes(geom.points.len()),
        ));
    }
    out
}

impl PccApp {
    pub(crate) fn enforce_app_undo_budget(&mut self) {
        let mut live_ptrs = HashSet::new();
        live_ptrs.insert(self.cloud.points.as_ptr() as usize);
        for ent in &self.crop.scene {
            live_ptrs.insert(ent.cloud.points.as_ptr() as usize);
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
        }
    }

    pub(crate) fn scene_list_summaries(&self) -> Vec<SceneCloudSummary> {
        let mut out = Vec::with_capacity(self.crop.scene.len() + 1);
        out.push(SceneCloudSummary {
            id: self.cloud.id,
            name: self.cloud.name.clone(),
            point_count: self.cloud.points.len(),
            visible: self.crop.active_visible,
            active: true,
            origin_world: self.cloud.origin_world.to_array(),
            crs_label: self.cloud.crs.label.clone(),
            crs_units: self.cloud.crs.units.clone(),
            source_path: self
                .cloud
                .source_path
                .as_ref()
                .map(|p| p.display().to_string()),
        });
        for ent in &self.crop.scene {
            out.push(SceneCloudSummary {
                id: ent.id,
                name: ent.cloud.name.clone(),
                point_count: ent.cloud.points.len(),
                visible: ent.visible,
                active: false,
                origin_world: ent.cloud.origin_world.to_array(),
                crs_label: ent.cloud.crs.label.clone(),
                crs_units: ent.cloud.crs.units.clone(),
                source_path: ent
                    .cloud
                    .source_path
                    .as_ref()
                    .map(|p| p.display().to_string()),
            });
        }
        out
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
        self.activate_scene_cloud(id)
    }

    pub(crate) fn scene_rename_cloud(&mut self, id: u64, name: String) -> Result<String, String> {
        let clean = validate_cloud_name(&name).map_err(|e| e.to_string())?;
        if self.cloud.id == id {
            self.cloud.name = clean.clone();
            self.status_msg = format!("Renamed active cloud to {clean}");
            return Ok(clean);
        }
        let Some(ent) = self.crop.scene.iter_mut().find(|e| e.id == id) else {
            return Err(format!("Scene cloud {id} not found"));
        };
        ent.cloud.name = clean.clone();
        self.status_msg = format!("Renamed cloud {id} to {clean}");
        Ok(clean)
    }

    pub(crate) fn scene_set_visibility(&mut self, id: u64, visible: bool) -> Result<(), String> {
        if self.cloud.id == id {
            self.crop.active_visible = visible;
            self.refresh_lines();
            return Ok(());
        }
        let Some(ent) = self.crop.scene.iter_mut().find(|e| e.id == id) else {
            return Err(format!("Scene cloud {id} not found"));
        };
        ent.visible = visible;
        Ok(())
    }

    pub(crate) fn scene_clone_cloud(
        &mut self,
        id: u64,
        new_name: Option<String>,
    ) -> Result<u64, String> {
        if self.scene_cloud_count() >= MAX_SCENE_CLOUDS {
            return Err(format!(
                "Scene cloud limit reached ({MAX_SCENE_CLOUDS}); delete a cloud first"
            ));
        }
        let (src_cloud, src_vis) = if self.cloud.id == id {
            (self.cloud.clone(), self.crop.active_visible)
        } else if let Some(ent) = self.crop.scene.iter().find(|e| e.id == id) {
            (ent.cloud.clone(), ent.visible)
        } else {
            return Err(format!("Scene cloud {id} not found"));
        };
        let before = self.snapshot_cloud_edit();
        let mut cloned = src_cloud;
        cloned.id = next_cloud_id();
        cloned.name = match new_name {
            Some(n) => validate_cloud_name(&n).map_err(|e| e.to_string())?,
            None => format!("{} (copy)", cloned.name),
        };
        let new_id = cloned.id;
        self.crop.scene.push(SceneCloudEntity {
            id: new_id,
            visible: src_vis,
            cloud: cloned,
        });
        self.push_cloud_undo(before);
        self.status_msg = format!("Cloned scene cloud -> id {new_id}");
        Ok(new_id)
    }

    pub(crate) fn scene_delete_cloud(&mut self, id: u64) -> Result<(), String> {
        if self.crop.scene.is_empty() {
            return Err("Cannot delete the last remaining scene cloud".into());
        }
        let before = self.snapshot_cloud_edit();
        if self.cloud.id == id {
            let next = self.crop.scene.remove(0);
            self.crop.active_visible = next.visible;
            self.activate_cloud_entity(next.cloud);
        } else {
            let Some(idx) = self.crop.scene.iter().position(|e| e.id == id) else {
                return Err(format!("Scene cloud {id} not found"));
            };
            self.crop.scene.remove(idx);
        }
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
        if self.crop.scene.len() >= MAX_SCENE_CLOUDS {
            return Err(format!(
                "Scene cloud limit reached ({MAX_SCENE_CLOUDS}); delete a cloud before merging"
            ));
        }
        self.crop.scene.push(SceneCloudEntity {
            id: self.cloud.id,
            visible: self.crop.active_visible,
            cloud: self.cloud.clone(),
        });
        self.crop.active_visible = true;
        self.activate_cloud_entity(merged);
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
                        if ui.checkbox(&mut vis, "").clicked() {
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
}
