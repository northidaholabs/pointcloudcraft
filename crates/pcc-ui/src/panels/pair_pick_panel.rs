//! On-screen point-pair picking for Helmert / rigid registration.

use crate::theme;
use crate::workspace::MAX_UNDO_HISTORY;
use crate::PccApp;
use eframe::egui;
use pcc_core::{
    align_cloud_helmert_with_options, align_icp_point_to_plane, load_correspondences_csv_pairs,
    pick_nearest_point_to_ray_ex, preview_helmert_pairs, rigid_transform_to_matrix4x4,
    write_correspondences_csv, write_transform_matrix4x4, AlignmentReport, CloudBounds,
    CloudPointGpu, ControlCorrespondence, HelmertOptions, HelmertPreview, PointCloud,
    RegistrationProvenance,
};
use std::path::PathBuf;
use std::sync::mpsc::Receiver;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub(crate) struct CloudGeomUndo {
    pub(crate) points: Arc<Vec<CloudPointGpu>>,
    pub(crate) origin_world: glam::DVec3,
    pub(crate) bounds: CloudBounds,
    pub(crate) registration: Option<RegistrationProvenance>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PairPickTarget {
    Auto,
    Aligned,
    Reference,
}

pub(crate) struct PairPickState {
    pub(crate) show_window: bool,
    pub(crate) picking: bool,
    pub(crate) reference: Option<PointCloud>,
    pub(crate) reference_path: Option<PathBuf>,
    pub(crate) reference_local: Option<Arc<Vec<CloudPointGpu>>>,
    pub(crate) aligned_picks: Vec<[f64; 3]>,
    pub(crate) reference_picks: Vec<[f64; 3]>,
    pub(crate) pick_target: PairPickTarget,
    pub(crate) show_aligned: bool,
    pub(crate) show_reference: bool,
    pub(crate) allow_scale: bool,
    pub(crate) lock_z_rotation: bool,
    pub(crate) refine_icp: bool,
    pub(crate) selected_aligned: Option<usize>,
    pub(crate) selected_reference: Option<usize>,
    pub(crate) preview: Option<HelmertPreview>,
    pub(crate) status: String,
    pub(crate) last_error: Option<String>,
    pub(crate) load_ref_rx: Option<Receiver<Option<PathBuf>>>,
    pub(crate) load_aligned_rx: Option<Receiver<Option<PathBuf>>>,
    pub(crate) load_csv_rx: Option<Receiver<Option<PathBuf>>>,
    pub(crate) save_csv_rx: Option<Receiver<Option<PathBuf>>>,
    pub(crate) save_matrix_rx: Option<Receiver<Option<PathBuf>>>,
}

impl Default for PairPickState {
    fn default() -> Self {
        Self {
            show_window: false,
            picking: false,
            reference: None,
            reference_path: None,
            reference_local: None,
            aligned_picks: Vec::new(),
            reference_picks: Vec::new(),
            pick_target: PairPickTarget::Auto,
            show_aligned: true,
            show_reference: true,
            allow_scale: false,
            lock_z_rotation: false,
            refine_icp: false,
            selected_aligned: None,
            selected_reference: None,
            preview: None,
            status: String::new(),
            last_error: None,
            load_ref_rx: None,
            load_aligned_rx: None,
            load_csv_rx: None,
            save_csv_rx: None,
            save_matrix_rx: None,
        }
    }
}

impl PairPickState {
    pub(crate) fn has_bg_work(&self) -> bool {
        self.load_ref_rx.is_some()
            || self.load_aligned_rx.is_some()
            || self.load_csv_rx.is_some()
            || self.save_csv_rx.is_some()
            || self.save_matrix_rx.is_some()
    }

    pub(crate) fn reset_for_new_cloud(&mut self) {
        self.aligned_picks.clear();
        self.reference_picks.clear();
        self.preview = None;
        self.selected_aligned = None;
        self.selected_reference = None;
        self.status.clear();
        self.last_error = None;
        self.reference_local = None;
        self.picking = self.show_window;
    }

    pub(crate) fn complete_pair_count(&self) -> usize {
        self.aligned_picks.len().min(self.reference_picks.len())
    }

    pub(crate) fn labeled_pairs(&self) -> Vec<ControlCorrespondence> {
        let n = self.complete_pair_count();
        (0..n)
            .map(|i| {
                (
                    format!("P{}", i + 1),
                    self.aligned_picks[i],
                    self.reference_picks[i],
                )
            })
            .collect()
    }

    pub(crate) fn helmert_options(&self) -> HelmertOptions {
        HelmertOptions {
            allow_scale: self.allow_scale,
            lock_z_rotation: self.lock_z_rotation,
        }
    }
}

fn world_of(cloud: &PointCloud, pt: CloudPointGpu) -> [f64; 3] {
    [
        cloud.origin_world.x + pt.pos[0] as f64,
        cloud.origin_world.y + pt.pos[1] as f64,
        cloud.origin_world.z + pt.pos[2] as f64,
    ]
}

fn local_of(origin: glam::DVec3, world: [f64; 3]) -> [f32; 3] {
    [
        (world[0] - origin.x) as f32,
        (world[1] - origin.y) as f32,
        (world[2] - origin.z) as f32,
    ]
}

fn tint_rgba(src: [u8; 4], tint: [u8; 3], mix: f32) -> [u8; 4] {
    let m = mix.clamp(0.0, 1.0);
    [
        (src[0] as f32 * (1.0 - m) + tint[0] as f32 * m).round() as u8,
        (src[1] as f32 * (1.0 - m) + tint[1] as f32 * m).round() as u8,
        (src[2] as f32 * (1.0 - m) + tint[2] as f32 * m).round() as u8,
        255,
    ]
}

impl PccApp {
    pub(crate) fn capture_cloud_geom(&self) -> CloudGeomUndo {
        CloudGeomUndo {
            points: Arc::clone(&self.cloud.points),
            origin_world: self.cloud.origin_world,
            bounds: self.cloud.bounds.clone(),
            registration: self.cloud.registration.clone(),
        }
    }

    pub(crate) fn restore_cloud_geom(&mut self, geom: CloudGeomUndo) {
        self.cloud.points = geom.points;
        self.cloud.origin_world = geom.origin_world;
        self.cloud.bounds = geom.bounds;
        self.cloud.registration = geom.registration;
        self.invalidate_after_cloud_geometry_change();
        if self.survey.align.pair.picking {
            self.refresh_pair_pick_gpu();
        }
    }

    pub(crate) fn push_cloud_geom_undo(&mut self) {
        let mut snap = self.capture_undo_snapshot(None);
        snap.cloud_geom = Some(self.capture_cloud_geom());
        self.undo_stack.push(snap);
        if self.undo_stack.len() > MAX_UNDO_HISTORY {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
    }

    pub(crate) fn poll_pair_pick_bg(&mut self) {
        if let Some(Ok(opt)) = self
            .survey
            .align
            .pair
            .load_ref_rx
            .as_ref()
            .map(|r| r.try_recv())
        {
            self.survey.align.pair.load_ref_rx = None;
            if let Some(p) = opt {
                if let Err(e) = self.load_pair_pick_reference(p) {
                    self.survey.align.pair.last_error = Some(e);
                }
            }
        }
        if let Some(Ok(opt)) = self
            .survey
            .align
            .pair
            .load_aligned_rx
            .as_ref()
            .map(|r| r.try_recv())
        {
            self.survey.align.pair.load_aligned_rx = None;
            if let Some(p) = opt {
                self.load_cloud_path(p);
                self.survey.align.pair.show_window = true;
                self.survey.align.pair.picking = true;
            }
        }
        if let Some(Ok(opt)) = self
            .survey
            .align
            .pair
            .load_csv_rx
            .as_ref()
            .map(|r| r.try_recv())
        {
            self.survey.align.pair.load_csv_rx = None;
            if let Some(p) = opt {
                if let Err(e) = self.load_pair_pick_csv(p) {
                    self.survey.align.pair.last_error = Some(e);
                }
            }
        }
        if let Some(Ok(opt)) = self
            .survey
            .align
            .pair
            .save_csv_rx
            .as_ref()
            .map(|r| r.try_recv())
        {
            self.survey.align.pair.save_csv_rx = None;
            if let Some(p) = opt {
                if let Err(e) = self.save_pair_pick_csv(p) {
                    self.survey.align.pair.last_error = Some(e);
                }
            }
        }
        if let Some(Ok(opt)) = self
            .survey
            .align
            .pair
            .save_matrix_rx
            .as_ref()
            .map(|r| r.try_recv())
        {
            self.survey.align.pair.save_matrix_rx = None;
            if let Some(p) = opt {
                if let Err(e) = self.save_pair_pick_matrix(p) {
                    self.survey.align.pair.last_error = Some(e);
                }
            }
        }
    }

    pub(crate) fn load_pair_pick_reference(&mut self, path: PathBuf) -> Result<(), String> {
        let cloud = PointCloud::from_las_path(&path).map_err(|e| e.to_string())?;
        self.survey.align.pair.reference_path = Some(path);
        self.survey.align.pair.reference = Some(cloud);
        self.rebuild_pair_pick_reference_local();
        self.survey.align.pair.picking = true;
        self.survey.align.pair.show_window = true;
        self.survey.align.pair.last_error = None;
        self.survey.align.pair.status = "Reference cloud loaded. Click matching points.".into();
        self.refresh_pair_pick_gpu();
        Ok(())
    }

    pub(crate) fn use_current_cloud_as_pair_reference(&mut self) {
        self.survey.align.pair.reference = Some(self.cloud.clone());
        self.survey.align.pair.reference_path = self.cloud.source_path.clone();
        self.rebuild_pair_pick_reference_local();
        self.survey.align.pair.picking = true;
        self.refresh_pair_pick_gpu();
    }

    pub(crate) fn rebuild_pair_pick_reference_local(&mut self) {
        let Some(reference) = self.survey.align.pair.reference.as_ref() else {
            self.survey.align.pair.reference_local = None;
            return;
        };
        let origin = self.cloud.origin_world;
        let mut pts = Vec::with_capacity(reference.points.len());
        for pt in reference.points.iter() {
            let world = world_of(reference, *pt);
            let mut local_pt = *pt;
            local_pt.pos = local_of(origin, world);
            local_pt.rgba = tint_rgba(pt.rgba, [251, 191, 36], 0.45);
            pts.push(local_pt);
        }
        self.survey.align.pair.reference_local = Some(Arc::new(pts));
    }

    pub(crate) fn refresh_pair_pick_gpu(&mut self) {
        if !self.survey.align.pair.show_window {
            return;
        }
        if self.survey.align.pair.reference.is_some()
            && self.survey.align.pair.reference_local.is_none()
        {
            self.rebuild_pair_pick_reference_local();
        }
        let mut composite = Vec::new();
        if self.survey.align.pair.show_aligned {
            composite.extend(self.cloud.points.iter().copied());
        }
        if self.survey.align.pair.show_reference {
            if let Some(local) = &self.survey.align.pair.reference_local {
                composite.extend(local.iter().copied());
            }
        }
        if composite.is_empty() {
            composite.extend(self.cloud.points.iter().copied());
        }
        self.pending_gpu_upload = Some(Arc::new(composite));
        self.spatial.pending_gpu_upload = None;
    }

    pub(crate) fn refresh_pair_pick_preview(&mut self) {
        let pairs = self.survey.align.pair.labeled_pairs();
        if pairs.len() < 3 {
            self.survey.align.pair.preview = None;
            return;
        }
        match preview_helmert_pairs(&pairs, self.survey.align.pair.helmert_options()) {
            Ok(preview) => {
                self.survey.align.pair.preview = Some(preview);
                self.survey.align.pair.last_error = None;
            }
            Err(e) => {
                self.survey.align.pair.preview = None;
                self.survey.align.pair.last_error = Some(e.to_string());
            }
        }
    }

    fn push_pair_pick_world(&mut self, target: PairPickTarget, world: [f64; 3]) {
        match target {
            PairPickTarget::Aligned => {
                if let Some(idx) = self.survey.align.pair.selected_aligned {
                    if idx < self.survey.align.pair.aligned_picks.len() {
                        self.survey.align.pair.aligned_picks[idx] = world;
                    }
                    self.survey.align.pair.selected_aligned = None;
                } else {
                    self.survey.align.pair.aligned_picks.push(world);
                }
            }
            PairPickTarget::Reference => {
                if let Some(idx) = self.survey.align.pair.selected_reference {
                    if idx < self.survey.align.pair.reference_picks.len() {
                        self.survey.align.pair.reference_picks[idx] = world;
                    }
                    self.survey.align.pair.selected_reference = None;
                } else {
                    self.survey.align.pair.reference_picks.push(world);
                }
            }
            PairPickTarget::Auto => {}
        }
        self.refresh_pair_pick_preview();
        let n = self.survey.align.pair.complete_pair_count();
        self.survey.align.pair.status = format!(
            "Picked A{} / R{} ({} complete pair{})",
            self.survey.align.pair.aligned_picks.len(),
            self.survey.align.pair.reference_picks.len(),
            n,
            if n == 1 { "" } else { "s" }
        );
        self.status_msg = self.survey.align.pair.status.clone();
    }

    pub(crate) fn handle_pair_pick_click(
        &mut self,
        orig: [f32; 3],
        dir: [f32; 3],
        slice_bounds: Option<([f32; 3], [f32; 3])>,
        ortho_radius: Option<f32>,
    ) -> bool {
        if !self.survey.align.pair.picking || !self.survey.align.pair.show_window {
            return false;
        }
        let aligned_hit = if self.survey.align.pair.show_aligned {
            self.pick_cloud_point(orig, dir, 0.015, slice_bounds, ortho_radius)
                .map(|(_, pt)| {
                    let t = (glam::Vec3::from_array(pt.pos) - glam::Vec3::from_array(orig))
                        .dot(glam::Vec3::from_array(dir).normalize_or_zero());
                    (t, world_of(&self.cloud, pt))
                })
        } else {
            None
        };
        let reference_hit = if self.survey.align.pair.show_reference {
            self.survey
                .align
                .pair
                .reference_local
                .as_ref()
                .and_then(|pts| {
                    pick_nearest_point_to_ray_ex(
                        pts,
                        orig,
                        dir,
                        0.015,
                        u32::MAX,
                        slice_bounds,
                        ortho_radius,
                        false,
                    )
                    .map(|(_, pt)| {
                        let t = (glam::Vec3::from_array(pt.pos) - glam::Vec3::from_array(orig))
                            .dot(glam::Vec3::from_array(dir).normalize_or_zero());
                        let world = [
                            self.cloud.origin_world.x + pt.pos[0] as f64,
                            self.cloud.origin_world.y + pt.pos[1] as f64,
                            self.cloud.origin_world.z + pt.pos[2] as f64,
                        ];
                        (t, world)
                    })
                })
        } else {
            None
        };

        let chosen = match self.survey.align.pair.pick_target {
            PairPickTarget::Aligned => aligned_hit.map(|(_, w)| (PairPickTarget::Aligned, w)),
            PairPickTarget::Reference => reference_hit.map(|(_, w)| (PairPickTarget::Reference, w)),
            PairPickTarget::Auto => match (aligned_hit, reference_hit) {
                (Some((ta, wa)), Some((tr, wr))) => {
                    if ta <= tr {
                        Some((PairPickTarget::Aligned, wa))
                    } else {
                        Some((PairPickTarget::Reference, wr))
                    }
                }
                (Some((_, wa)), None) => Some((PairPickTarget::Aligned, wa)),
                (None, Some((_, wr))) => Some((PairPickTarget::Reference, wr)),
                (None, None) => None,
            },
        };
        if let Some((target, world)) = chosen {
            self.push_pair_pick_world(target, world);
        } else {
            self.survey.align.pair.status =
                "No real point under cursor. Click closer to a point.".into();
            self.status_msg = self.survey.align.pair.status.clone();
        }
        true
    }

    pub(crate) fn apply_pair_pick_alignment(&mut self) -> Result<AlignmentReport, String> {
        if self.loading.is_some() {
            return Err("Wait for point cloud load to finish before applying alignment".into());
        }
        let pairs = self.survey.align.pair.labeled_pairs();
        if pairs.len() < 3 {
            return Err("Pick at least 3 complete point pairs before aligning".into());
        }
        if self.survey.align.pair.aligned_picks.len()
            != self.survey.align.pair.reference_picks.len()
        {
            return Err("Pick the same number of aligned and reference points".into());
        }
        self.push_cloud_geom_undo();
        let report = align_cloud_helmert_with_options(
            &mut self.cloud,
            &pairs,
            self.survey.align.pair.helmert_options(),
            self.survey
                .align
                .pair
                .reference_path
                .as_ref()
                .map(|p| p.display().to_string()),
            self.survey
                .align
                .pair
                .reference
                .as_ref()
                .and_then(|c| c.input_sha256.clone()),
        )
        .map_err(|e| e.to_string())?;
        for p in &mut self.survey.align.pair.aligned_picks {
            *p = report.provenance.transform.transform_point_world(*p);
        }
        self.rebuild_pair_pick_reference_local();
        self.invalidate_after_cloud_geometry_change();
        self.refresh_pair_pick_preview();
        self.refresh_pair_pick_gpu();

        if self.survey.align.pair.refine_icp {
            if let Some(reference) = self.survey.align.pair.reference.clone() {
                self.push_cloud_geom_undo();
                match align_icp_point_to_plane(
                    &mut self.cloud,
                    &reference,
                    &self.survey.align.icp_params,
                    self.survey
                        .align
                        .pair
                        .reference_path
                        .as_ref()
                        .map(|p| p.display().to_string()),
                ) {
                    Ok(icp) => {
                        self.rebuild_pair_pick_reference_local();
                        self.invalidate_after_cloud_geometry_change();
                        self.refresh_pair_pick_gpu();
                        let msg = format!(
                            "Aligned {} pairs, then ICP RMSE {:.4} to {:.4}",
                            pairs.len(),
                            icp.provenance.before_rmse,
                            icp.provenance.after_rmse
                        );
                        self.survey.align.pair.status = msg.clone();
                        self.survey.align.last_report = Some(icp.clone());
                        self.status_msg = msg;
                        return Ok(icp);
                    }
                    Err(e) => {
                        self.survey.align.pair.last_error =
                            Some(format!("Helmert applied, ICP refine failed: {e}"));
                    }
                }
            }
        }

        let msg = format!(
            "Applied {} ({} pairs). RMS {:.4} to {:.4}",
            report.provenance.method,
            report.provenance.control_count,
            report.provenance.before_rmse,
            report.provenance.after_rmse
        );
        self.survey.align.pair.status = msg.clone();
        self.survey.align.last_report = Some(report.clone());
        self.status_msg = msg;
        Ok(report)
    }

    pub(crate) fn load_pair_pick_csv(&mut self, path: PathBuf) -> Result<(), String> {
        let rows = load_correspondences_csv_pairs(&path).map_err(|e| e.to_string())?;
        self.survey.align.pair.aligned_picks = rows.iter().map(|(_, s, _)| *s).collect();
        self.survey.align.pair.reference_picks = rows.iter().map(|(_, _, t)| *t).collect();
        self.refresh_pair_pick_preview();
        self.survey.align.pair.status = format!("Loaded {} pairs from CSV", rows.len());
        Ok(())
    }

    pub(crate) fn save_pair_pick_csv(&mut self, path: PathBuf) -> Result<(), String> {
        let rows = self.survey.align.pair.labeled_pairs();
        write_correspondences_csv(&path, &rows).map_err(|e| e.to_string())?;
        self.survey.align.pair.status = format!("Saved {} pairs to CSV", rows.len());
        Ok(())
    }

    pub(crate) fn save_pair_pick_matrix(&mut self, path: PathBuf) -> Result<(), String> {
        let transform = if let Some(preview) = &self.survey.align.pair.preview {
            preview.transform.clone()
        } else if let Some(report) = &self.survey.align.last_report {
            report.provenance.transform.clone()
        } else {
            return Err("Solve at least 3 pairs before exporting the 4x4 matrix".into());
        };
        let matrix = rigid_transform_to_matrix4x4(&transform);
        write_transform_matrix4x4(&path, &matrix).map_err(|e| e.to_string())?;
        self.survey.align.pair.status = "Saved 4x4 transform matrix".into();
        Ok(())
    }

    pub(crate) fn draw_pair_pick_markers(&self, ui: &mut egui::Ui, rect: egui::Rect) {
        if !self.survey.align.pair.show_window {
            return;
        }
        let painter = ui.painter_at(rect);
        let origin = self.cloud.origin_world;
        let draw = |world: [f64; 3], label: String, color: egui::Color32| {
            let local = local_of(origin, world);
            let Some([sx, sy]) =
                self.camera
                    .project_to_viewport(local, rect.width(), rect.height())
            else {
                return;
            };
            let sp = egui::pos2(rect.left() + sx, rect.top() + sy);
            if !rect.contains(sp) {
                return;
            }
            painter.circle_filled(sp, 5.0, color);
            painter.circle_stroke(sp, 8.0, egui::Stroke::new(1.4_f32, color));
            painter.text(
                egui::pos2(sp.x + 9.0, sp.y - 9.0),
                egui::Align2::LEFT_BOTTOM,
                label,
                egui::FontId::proportional(12.0),
                color,
            );
        };
        if self.survey.align.pair.show_aligned {
            for (i, p) in self.survey.align.pair.aligned_picks.iter().enumerate() {
                draw(*p, format!("A{}", i + 1), theme::ACCENT_CYAN);
            }
        }
        if self.survey.align.pair.show_reference {
            for (i, p) in self.survey.align.pair.reference_picks.iter().enumerate() {
                draw(*p, format!("R{}", i + 1), theme::ACCENT_AMBER);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::test_app;

    #[test]
    fn pair_lists_form_complete_pairs_and_preview_rms() {
        let mut app = test_app(false);
        app.survey.align.pair.aligned_picks = vec![
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 8.0, 0.0],
            [10.0, 8.0, 1.0],
        ];
        app.survey.align.pair.reference_picks = vec![
            [1.0, 2.0, 0.5],
            [11.0, 2.0, 0.5],
            [1.0, 10.0, 0.5],
            [11.0, 10.0, 1.5],
        ];
        app.refresh_pair_pick_preview();
        let preview = app.survey.align.pair.preview.as_ref().unwrap();
        assert!(preview.after_rmse < 1e-9);
        assert_eq!(preview.residuals.len(), 4);
        app.survey.align.pair.aligned_picks.pop();
        app.refresh_pair_pick_preview();
        assert_eq!(app.survey.align.pair.complete_pair_count(), 3);
        assert!(app.survey.align.pair.preview.is_some());
    }

    #[test]
    fn apply_pair_pick_moves_cloud_and_undo_restores_origin() {
        let mut app = test_app(false);
        let origin = app.cloud.origin_world;
        app.survey.align.pair.aligned_picks = vec![
            [origin.x, origin.y, origin.z],
            [origin.x + 10.0, origin.y, origin.z],
            [origin.x, origin.y + 8.0, origin.z],
        ];
        app.survey.align.pair.reference_picks = vec![
            [origin.x + 1.0, origin.y + 2.0, origin.z + 0.5],
            [origin.x + 11.0, origin.y + 2.0, origin.z + 0.5],
            [origin.x + 1.0, origin.y + 10.0, origin.z + 0.5],
        ];
        app.apply_pair_pick_alignment().unwrap();
        assert!((app.cloud.origin_world.x - (origin.x + 1.0)).abs() < 1e-6);
        assert!(app.undo());
        assert!((app.cloud.origin_world.x - origin.x).abs() < 1e-9);
        assert!((app.cloud.origin_world.y - origin.y).abs() < 1e-9);
    }

    #[test]
    fn pair_pick_csv_round_trip_uses_cli_layout() {
        let mut app = test_app(false);
        app.survey.align.pair.aligned_picks =
            vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
        app.survey.align.pair.reference_picks =
            vec![[1.5, 2.5, 3.5], [4.5, 5.5, 6.5], [7.5, 8.5, 9.5]];
        let dir = std::env::temp_dir().join(format!("pcc_ui_pair_csv_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("pairs.csv");
        app.save_pair_pick_csv(path.clone()).unwrap();
        app.survey.align.pair.aligned_picks.clear();
        app.survey.align.pair.reference_picks.clear();
        app.load_pair_pick_csv(path).unwrap();
        assert_eq!(app.survey.align.pair.complete_pair_count(), 3);
        assert!((app.survey.align.pair.aligned_picks[0][0] - 1.0).abs() < 1e-8);
        assert!((app.survey.align.pair.reference_picks[2][2] - 9.5).abs() < 1e-8);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
