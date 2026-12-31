//! Scene entities, selection, segment, and oriented box crop actions.

use crate::viewport::compute_class_counts;
use crate::PccApp;
use pcc_core::{
    mask_oriented_box, mask_screen_polygon, mask_visible_points, mask_world_xy_polygon,
    split_cloud, subset_cloud, OrientedCropBox, PointCloud, SegmentKeep, ERR_SEGMENT_EMPTY,
};
use pcc_render::SliceBox;
use serde_json::{json, Value};
use std::sync::Arc;

const MAX_SCENE_CLOUDS: usize = 32;
const COPC_MATERIALIZE_CAP: usize = 8_000_000;
const COPC_CROP_NOTE_CAPPED: &str = "COPC crop loaded up to 8 million points for this region.";
const COPC_CROP_NOTE_FULL: &str = "Loaded the full COPC data for this region before cropping.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CropHandle {
    Center,
    Face(usize),
}

#[derive(Clone, Debug)]
pub(crate) struct SceneCloudEntity {
    pub(crate) id: u64,
    pub(crate) visible: bool,
    pub(crate) cloud: PointCloud,
}

#[derive(Clone, Debug)]
pub(crate) struct CloudEditUndo {
    pub(crate) active_cloud: PointCloud,
    pub(crate) active_visible: bool,
    pub(crate) scene: Vec<SceneCloudEntity>,
    pub(crate) selection: Option<Vec<bool>>,
}

#[derive(Clone)]
pub(crate) struct CropSegmentState {
    pub(crate) scene: Vec<SceneCloudEntity>,
    pub(crate) active_visible: bool,
    pub(crate) scene_ui: crate::panels::scene_tree::SceneTreeUiState,
    pub(crate) selection: Option<Vec<bool>>,
    pub(crate) segment_active: bool,
    pub(crate) polygon_screen: Vec<[f32; 2]>,
    pub(crate) cut: bool,
    pub(crate) crop_box_active: bool,
    pub(crate) crop_box: Option<OrientedCropBox>,
    pub(crate) show_crop_window: bool,
    pub(crate) show_scene_window: bool,
    pub(crate) drag_handle: Option<CropHandle>,
    pub(crate) last_viewport: [f32; 2],
    pub(crate) copc_note: Option<String>,
}

impl Default for CropSegmentState {
    fn default() -> Self {
        Self {
            scene: Vec::new(),
            active_visible: true,
            scene_ui: crate::panels::scene_tree::SceneTreeUiState::default(),
            selection: None,
            segment_active: false,
            polygon_screen: Vec::new(),
            cut: false,
            crop_box_active: false,
            crop_box: None,
            show_crop_window: false,
            show_scene_window: false,
            drag_handle: None,
            last_viewport: [1400.0, 880.0],
            copc_note: None,
        }
    }
}

impl CropSegmentState {
    pub(crate) fn reset_for_new_cloud(&mut self, cloud: &PointCloud) {
        *self = Self::default();
        self.crop_box = OrientedCropBox::from_local_aabb(
            cloud.origin_world,
            cloud.bounds.min_local,
            cloud.bounds.max_local,
        )
        .ok();
    }

    pub(crate) fn selection_count(&self) -> usize {
        self.selection
            .as_ref()
            .map(|m| m.iter().filter(|b| **b).count())
            .unwrap_or(0)
    }
}

impl PccApp {
    fn stash_active_cloud(&mut self) {
        if self.crop.scene.iter().any(|e| e.id == self.cloud.id) {
            return;
        }
        if self.crop.scene.len() >= MAX_SCENE_CLOUDS {
            self.crop.scene.remove(0);
        }
        self.crop.scene.push(SceneCloudEntity {
            id: self.cloud.id,
            visible: self.crop.active_visible,
            cloud: self.cloud.clone(),
        });
    }

    pub(crate) fn scene_cloud_count(&self) -> usize {
        self.crop.scene.len() + 1
    }

    pub(crate) fn reset_crop_scene_for_cloud(&mut self) {
        let cloud = self.cloud.clone();
        self.crop.reset_for_new_cloud(&cloud);
    }

    fn slice_bounds_opt(&self) -> Option<([f32; 3], [f32; 3])> {
        self.slice
            .enabled
            .then_some((self.slice.min, self.slice.max))
    }

    fn working_cloud_for_extract(
        &mut self,
        region_local: Option<([f32; 3], [f32; 3])>,
    ) -> PointCloud {
        if !self.copc.is_active() {
            self.crop.copc_note = None;
            return self.cloud.clone();
        }
        if let (Some(src), Some((lo, hi))) = (self.copc.source.clone(), region_local) {
            match src.materialize_region(lo, hi, COPC_MATERIALIZE_CAP) {
                Ok(region) if !region.points.is_empty() => {
                    self.crop.copc_note = Some(if region.truncated {
                        COPC_CROP_NOTE_CAPPED.into()
                    } else {
                        COPC_CROP_NOTE_FULL.into()
                    });
                    let mut cloud = self.cloud.clone();
                    cloud.points = Arc::new(region.points);
                    cloud.has_rgb = src.has_rgb;
                    cloud.has_classifications = src.has_classifications;
                    pcc_core::recompute_cloud_bounds(&mut cloud);
                    return cloud;
                }
                Ok(_) => {}
                Err(e) => {
                    self.crop.copc_note = Some(format!("COPC region load failed: {e}"));
                }
            }
        }
        let mut pts = Vec::new();
        for chunk in self.copc.resident_points.values() {
            pts.extend_from_slice(chunk);
        }
        if pts.is_empty() {
            pts = self.cloud.points.as_ref().clone();
        }
        self.crop.copc_note = Some(
            "COPC streaming: extract used currently resident points. Load Region first for a full sub-cloud.".into(),
        );
        let mut cloud = self.cloud.clone();
        cloud.points = Arc::new(pts);
        pcc_core::recompute_cloud_bounds(&mut cloud);
        cloud
    }

    fn polygon_region_local(cloud: &PointCloud, polygon_xy: &[[f64; 2]]) -> ([f32; 3], [f32; 3]) {
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for v in polygon_xy {
            min_x = min_x.min(v[0]);
            max_x = max_x.max(v[0]);
            min_y = min_y.min(v[1]);
            max_y = max_y.max(v[1]);
        }
        (
            [
                (min_x - cloud.origin_world.x) as f32,
                (min_y - cloud.origin_world.y) as f32,
                cloud.bounds.min_local[2],
            ],
            [
                (max_x - cloud.origin_world.x) as f32,
                (max_y - cloud.origin_world.y) as f32,
                cloud.bounds.max_local[2],
            ],
        )
    }

    pub(crate) fn snapshot_cloud_edit(&self) -> CloudEditUndo {
        CloudEditUndo {
            active_cloud: self.cloud.clone(),
            active_visible: self.crop.active_visible,
            scene: self.crop.scene.clone(),
            selection: self.crop.selection.clone(),
        }
    }

    /// Lightweight metadata-only snapshot for Tier-1 undo (rename / visibility / select)
    /// that avoids deep-copying `selection: Option<Vec<bool>>`.
    pub(crate) fn snapshot_cloud_metadata(&self) -> CloudEditUndo {
        CloudEditUndo {
            active_cloud: self.cloud.clone(),
            active_visible: self.crop.active_visible,
            scene: self.crop.scene.clone(),
            selection: None,
        }
    }

    pub(crate) fn restore_cloud_edit(&mut self, snap: CloudEditUndo) -> CloudEditUndo {
        let same_active = snap.active_cloud.id == self.cloud.id;
        let inverse = if snap.selection.is_none() && same_active {
            self.snapshot_cloud_metadata()
        } else {
            self.snapshot_cloud_edit()
        };
        self.cloud = snap.active_cloud;
        self.crop.active_visible = snap.active_visible;
        self.crop.scene = snap.scene;
        if snap.selection.is_some() || !same_active {
            self.crop.selection = snap.selection;
        }
        self.class_counts = compute_class_counts(&self.cloud.points);
        if self.crop.active_visible {
            self.pending_gpu_clear = false;
            self.pending_gpu_upload = Some(Arc::clone(&self.cloud.points));
        } else {
            self.pending_gpu_upload = None;
            self.pending_gpu_clear = true;
        }
        self.invalidate_spatial_index();
        self.schedule_spatial_index_build();
        self.refresh_lines();
        inverse
    }

    pub(crate) fn push_cloud_undo(&mut self, before: CloudEditUndo) {
        let mut snap = self.capture_undo_snapshot(None);
        snap.cloud_edit_undo = Some(before);
        self.undo_stack.push(snap);
        if self.undo_stack.len() > crate::workspace::MAX_UNDO_HISTORY {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
        self.enforce_app_undo_budget();
    }

    pub(crate) fn activate_cloud_entity(&mut self, cloud: PointCloud) {
        self.cloud = cloud;
        self.class_counts = compute_class_counts(&self.cloud.points);
        self.class_mask = u32::MAX;
        self.crop.selection = None;
        self.slice = SliceBox {
            enabled: self.slice.enabled,
            min: self.cloud.bounds.min_local,
            max: self.cloud.bounds.max_local,
        };
        self.pending_gpu_upload = Some(Arc::clone(&self.cloud.points));
        self.invalidate_spatial_index();
        self.schedule_spatial_index_build();
        self.refresh_lines();
    }

    fn add_extracted_cloud(&mut self, extracted: PointCloud, activate: bool) {
        self.crop.show_scene_window = true;
        if activate {
            self.stash_active_cloud();
            self.activate_cloud_entity(extracted);
        } else {
            if self.crop.scene.len() >= MAX_SCENE_CLOUDS {
                self.crop.scene.remove(0);
            }
            self.crop.scene.push(SceneCloudEntity {
                id: extracted.id,
                visible: true,
                cloud: extracted,
            });
        }
    }

    fn apply_extract_mask(
        &mut self,
        source: &PointCloud,
        mask: &[bool],
        name: String,
        cut: bool,
    ) -> Result<usize, String> {
        if self.loading.is_some() {
            return Err("Cannot segment or crop while a point cloud is loading".into());
        }
        if cut && self.copc.is_active() {
            return Err(
                "Cut is unavailable while COPC streaming. Load Region first, or extract without cut."
                    .into(),
            );
        }
        let extracted_count = mask.iter().filter(|b| **b).count();
        if extracted_count == 0 {
            return Err(ERR_SEGMENT_EMPTY.into());
        }
        let before = self.snapshot_cloud_edit();
        if cut {
            let (remaining, extracted) =
                split_cloud(source, mask, name).map_err(|e| e.to_string())?;
            if self.cloud.id == source.id {
                self.cloud = remaining;
            } else if let Some(ent) = self.crop.scene.iter_mut().find(|e| e.id == source.id) {
                ent.cloud = remaining.clone();
                ent.id = remaining.id;
            }
            let n = extracted.points.len();
            self.add_extracted_cloud(extracted, true);
            self.push_cloud_undo(before);
            Ok(n)
        } else {
            let extracted = subset_cloud(source, mask, name).map_err(|e| e.to_string())?;
            let n = extracted.points.len();
            self.add_extracted_cloud(extracted, true);
            self.push_cloud_undo(before);
            Ok(n)
        }
    }

    pub(crate) fn select_points_from_fence(&mut self) -> Result<usize, String> {
        if self.fence.polygon_xy.len() < 3 {
            return Err("Fence polygon requires at least 3 vertices".into());
        }
        let source = self.working_cloud_for_extract(Some(Self::polygon_region_local(
            &self.cloud,
            &self.fence.polygon_xy,
        )));
        let mask = mask_world_xy_polygon(
            &source,
            &self.fence.polygon_xy,
            SegmentKeep::Inside,
            self.class_mask,
            self.slice_bounds_opt(),
        )
        .map_err(|e| e.to_string())?;
        let n = mask.iter().filter(|b| **b).count();
        if source.points.len() == self.cloud.points.len() {
            self.crop.selection = Some(mask);
        } else {
            self.crop.selection = None;
        }
        self.status_msg = format!("Selected {n} points");
        Ok(n)
    }

    pub(crate) fn select_visible_points(&mut self) -> usize {
        let mask = mask_visible_points(&self.cloud, self.class_mask, self.slice_bounds_opt());
        let n = mask.iter().filter(|b| **b).count();
        self.crop.selection = Some(mask);
        self.status_msg = format!("Selected {n} visible points");
        n
    }

    pub(crate) fn segment_by_world_polygon(
        &mut self,
        polygon_xy: &[[f64; 2]],
        keep: SegmentKeep,
        cut: bool,
    ) -> Result<usize, String> {
        let region = Self::polygon_region_local(&self.cloud, polygon_xy);
        let source = self.working_cloud_for_extract(Some(region));
        let mask = mask_world_xy_polygon(
            &source,
            polygon_xy,
            keep,
            self.class_mask,
            self.slice_bounds_opt(),
        )
        .map_err(|e| e.to_string())?;
        let name = format!("{} (segment)", source.name);
        let n = self.apply_extract_mask(&source, &mask, name, cut)?;
        self.status_msg = format!(
            "Segmented {n} points to a new cloud ({}){}",
            keep.as_str(),
            if cut {
                ". Source cut is undoable."
            } else {
                ". Source unchanged."
            }
        );
        Ok(n)
    }

    pub(crate) fn segment_by_screen_polygon(
        &mut self,
        keep: SegmentKeep,
        cut: bool,
    ) -> Result<usize, String> {
        if self.crop.polygon_screen.len() < 3 {
            return Err("Screen polygon requires at least 3 vertices".into());
        }
        let poly: Vec<[f64; 2]> = self
            .crop
            .polygon_screen
            .iter()
            .map(|p| [p[0] as f64, p[1] as f64])
            .collect();
        let vw = self.crop.last_viewport[0];
        let vh = self.crop.last_viewport[1];
        let camera = self.camera.clone();
        let source = self.working_cloud_for_extract(None);
        let mask = mask_screen_polygon(
            &source,
            &poly,
            keep,
            self.class_mask,
            self.slice_bounds_opt(),
            |local| {
                camera
                    .project_to_viewport(local, vw, vh)
                    .map(|p| [p[0], p[1]])
            },
        )
        .map_err(|e| e.to_string())?;
        let name = format!("{} (segment)", source.name);
        let n = self.apply_extract_mask(&source, &mask, name, cut)?;
        self.crop.polygon_screen.clear();
        self.status_msg = format!(
            "Segmented {n} points to a new cloud ({}){}",
            keep.as_str(),
            if cut {
                ". Source cut is undoable."
            } else {
                ". Source unchanged."
            }
        );
        Ok(n)
    }

    pub(crate) fn segment_by_selection(
        &mut self,
        keep: SegmentKeep,
        cut: bool,
    ) -> Result<usize, String> {
        let source = self.working_cloud_for_extract(None);
        let mut mask = if let Some(sel) = &self.crop.selection {
            if sel.len() != source.points.len() {
                return Err("Current selection does not match the active cloud".into());
            }
            sel.clone()
        } else {
            mask_visible_points(&source, self.class_mask, self.slice_bounds_opt())
        };
        if keep == SegmentKeep::Outside {
            for bit in &mut mask {
                *bit = !*bit;
            }
        }
        let name = format!("{} (segment)", source.name);
        let n = self.apply_extract_mask(&source, &mask, name, cut)?;
        self.status_msg = format!(
            "Segmented {n} selected points to a new cloud{}",
            if cut {
                ". Source cut is undoable."
            } else {
                ". Source unchanged."
            }
        );
        Ok(n)
    }

    pub(crate) fn extract_crop_box(
        &mut self,
        keep: SegmentKeep,
        cut: bool,
    ) -> Result<usize, String> {
        let crop_box = self
            .crop
            .crop_box
            .ok_or_else(|| "Crop box is not active".to_string())?;
        let (lo, hi) = crop_box.aabb_local(self.cloud.origin_world);
        let source = self.working_cloud_for_extract(Some((lo, hi)));
        let mask = mask_oriented_box(&source, &crop_box, keep, self.class_mask)
            .map_err(|e| e.to_string())?;
        let name = format!("{} (crop)", source.name);
        let n = self.apply_extract_mask(&source, &mask, name, cut)?;
        self.status_msg = format!(
            "Extracted {n} points from the crop box to a new cloud{}",
            if cut {
                ". Source cut is undoable."
            } else {
                ". Source unchanged."
            }
        );
        Ok(n)
    }

    pub(crate) fn toggle_segment_mode(&mut self) {
        self.crop.segment_active = !self.crop.segment_active;
        if self.crop.segment_active {
            self.measure_mode = false;
            self.draft_mode = false;
            self.drop_point_mode = false;
            self.deactivate_fence();
            self.crop.crop_box_active = false;
            self.status_msg =
                "Segment mode ON. Click a screen polygon, then Keep Inside or Keep Outside.".into();
        } else {
            self.crop.polygon_screen.clear();
            self.status_msg = "Segment mode OFF".into();
        }
        self.refresh_lines();
    }

    pub(crate) fn toggle_crop_box_mode(&mut self) {
        self.crop.crop_box_active = !self.crop.crop_box_active;
        self.crop.show_crop_window = self.crop.crop_box_active;
        if self.crop.crop_box_active {
            self.measure_mode = false;
            self.draft_mode = false;
            self.drop_point_mode = false;
            self.deactivate_fence();
            self.crop.segment_active = false;
            if self.crop.crop_box.is_none() {
                self.crop.crop_box = OrientedCropBox::from_local_aabb(
                    self.cloud.origin_world,
                    self.cloud.bounds.min_local,
                    self.cloud.bounds.max_local,
                )
                .ok();
            }
            self.status_msg =
                "Crop box ON. Drag handles or edit center, size, and rotation, then Extract Inside as New Cloud.".into();
        } else {
            self.status_msg = "Crop box OFF".into();
        }
        self.refresh_lines();
    }

    pub(crate) fn handle_rpc_crop_box(&mut self, id: Value, params: &Value) -> Option<Value> {
        let ok = |result: Value| crate::rpc_tiles::rpc_ok(&id, result);
        let err = |code: i32, msg: &str| crate::rpc_tiles::rpc_err(&id, code, msg);
        let keep = match params.get("keep").and_then(|v| v.as_str()) {
            None => SegmentKeep::Inside,
            Some(raw) => match SegmentKeep::from_str_loose(raw) {
                Some(k) => k,
                None => return err(-32602, pcc_core::ERR_SEGMENT_KEEP),
            },
        };
        let cut = params.get("cut").and_then(|v| v.as_bool()).unwrap_or(false);
        let crop_box = match crate_crop_box_from_rpc(params) {
            Ok(b) => b,
            Err(msg) => return err(-32602, &msg),
        };
        self.crop.crop_box = Some(crop_box);
        self.crop.crop_box_active = true;
        match self.extract_crop_box(keep, cut) {
            Ok(n) => ok(json!({
                "point_count": n,
                "cloud_name": self.cloud.name,
                "cloud_id": self.cloud.id,
                "scene_count": self.scene_cloud_count(),
                "cut": cut,
                "keep": keep.as_str(),
                "copc_note": self.crop.copc_note,
            })),
            Err(msg) => err(-32000, &msg),
        }
    }

    pub(crate) fn handle_rpc_segment(&mut self, id: Value, params: &Value) -> Option<Value> {
        let ok = |result: Value| crate::rpc_tiles::rpc_ok(&id, result);
        let err = |code: i32, msg: &str| crate::rpc_tiles::rpc_err(&id, code, msg);
        let keep = match params.get("keep").and_then(|v| v.as_str()) {
            None => SegmentKeep::Inside,
            Some(raw) => match SegmentKeep::from_str_loose(raw) {
                Some(k) => k,
                None => return err(-32602, pcc_core::ERR_SEGMENT_KEEP),
            },
        };
        let cut = params.get("cut").and_then(|v| v.as_bool()).unwrap_or(false);
        let use_selection = params
            .get("use_selection")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let result = if use_selection {
            self.segment_by_selection(keep, cut)
        } else if let Some(path) = params.get("polygon_file").and_then(|v| v.as_str()) {
            match pcc_core::parse_polygon_file(std::path::Path::new(path)) {
                Ok(poly) => self.segment_by_world_polygon(&poly, keep, cut),
                Err(e) => Err(e.to_string()),
            }
        } else if let Some(arr) = params.get("polygon_xy").and_then(|v| v.as_array()) {
            match parse_polygon_xy_value(arr) {
                Ok(poly) => self.segment_by_world_polygon(&poly, keep, cut),
                Err(msg) => Err(msg),
            }
        } else if self.fence.polygon_xy.len() >= 3 {
            let poly = self.fence.polygon_xy.clone();
            self.segment_by_world_polygon(&poly, keep, cut)
        } else {
            Err(
                "Provide polygon_xy, polygon_file, use_selection, or an active fence polygon"
                    .into(),
            )
        };
        match result {
            Ok(n) => ok(json!({
                "point_count": n,
                "cloud_name": self.cloud.name,
                "cloud_id": self.cloud.id,
                "scene_count": self.scene_cloud_count(),
                "cut": cut,
                "keep": keep.as_str(),
                "copc_note": self.crop.copc_note,
            })),
            Err(msg) => err(-32000, &msg),
        }
    }
}

fn parse_polygon_xy_value(arr: &[Value]) -> Result<Vec<[f64; 2]>, String> {
    if arr.len() < 3 {
        return Err(pcc_core::ERR_SEGMENT_TOO_FEW_VERTICES.into());
    }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let pair = item
            .as_array()
            .ok_or_else(|| "polygon_xy entries must be [x, y]".to_string())?;
        if pair.len() != 2 {
            return Err("polygon_xy entries must be [x, y]".into());
        }
        let x = pair[0]
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| pcc_core::ERR_SEGMENT_NON_FINITE.to_string())?;
        let y = pair[1]
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| pcc_core::ERR_SEGMENT_NON_FINITE.to_string())?;
        out.push([x, y]);
    }
    Ok(out)
}

fn json_xyz_rpc(params: &Value, key: &str) -> Result<[f64; 3], String> {
    let arr = params
        .get(key)
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("Expected '{key}' as [x, y, z]"))?;
    if arr.len() != 3 {
        return Err(format!("Expected '{key}' as [x, y, z]"));
    }
    let mut out = [0.0; 3];
    for (i, item) in arr.iter().enumerate() {
        out[i] = item
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("'{key}' values must be finite numbers"))?;
    }
    Ok(out)
}

fn crate_crop_box_from_rpc(params: &Value) -> Result<OrientedCropBox, String> {
    if params.get("min").is_some() || params.get("max").is_some() {
        return OrientedCropBox::from_aabb_world(
            json_xyz_rpc(params, "min")?,
            json_xyz_rpc(params, "max")?,
        )
        .map_err(|e| e.to_string());
    }
    if params.get("center").is_some() || params.get("size").is_some() {
        let rotation = if params.get("rotation").is_some() {
            json_xyz_rpc(params, "rotation")?
        } else {
            [0.0, 0.0, 0.0]
        };
        return OrientedCropBox::new(
            json_xyz_rpc(params, "center")?,
            json_xyz_rpc(params, "size")?,
            rotation,
        )
        .map_err(|e| e.to_string());
    }
    Err("Provide min+max bounds or center+size".into())
}

pub(crate) fn crop_box_wire_lines(
    crop_box: &OrientedCropBox,
    origin: glam::DVec3,
) -> Vec<pcc_render::LineVertexGpu> {
    let corners = crop_box.corners_local(origin);
    let color = [0.98, 0.72, 0.22, 0.95];
    let edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    let mut out = Vec::with_capacity(24);
    for (a, b) in edges {
        out.push(pcc_render::LineVertexGpu {
            pos: corners[a],
            color,
        });
        out.push(pcc_render::LineVertexGpu {
            pos: corners[b],
            color,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;
    use pcc_core::export_cloud_las_laz;

    #[test]
    fn segment_and_crop_add_scene_clouds_and_cut_undo_restores_source() {
        let mut app = test_app(false);
        app.reset_crop_scene_for_cloud();
        let source_n = app.cloud.points.len();
        let origin = app.cloud.origin_world;
        let poly = vec![
            [origin.x - 5.0, origin.y - 2.0],
            [origin.x + 5.0, origin.y - 2.0],
            [origin.x + 5.0, origin.y + 2.0],
            [origin.x - 5.0, origin.y + 2.0],
        ];
        let n = app
            .segment_by_world_polygon(&poly, SegmentKeep::Inside, false)
            .unwrap();
        assert!(n > 0 && n < source_n);
        assert_eq!(app.cloud.points.len(), n);
        assert_eq!(app.scene_cloud_count(), 2);
        let source_id = app.crop.scene[0].id;
        app.scene_select_cloud(source_id).unwrap();
        assert_eq!(app.cloud.points.len(), source_n);

        let cut_n = app
            .segment_by_world_polygon(&poly, SegmentKeep::Inside, true)
            .unwrap();
        assert_eq!(cut_n, n);
        assert!(app.undo());
        if app.cloud.points.len() != source_n {
            let source_id = app.crop.scene[0].id;
            app.scene_select_cloud(source_id).unwrap();
        }
        assert_eq!(app.cloud.points.len(), source_n);

        app.crop.crop_box = OrientedCropBox::from_local_aabb(
            app.cloud.origin_world,
            [-2.0, -2.0, -1.0],
            [2.0, 2.0, 2.0],
        )
        .ok();
        let cropped = app.extract_crop_box(SegmentKeep::Inside, false).unwrap();
        assert!(cropped > 0);
        let path = std::env::temp_dir().join(format!("pcc_ui_crop_{}.laz", std::process::id()));
        let exported = export_cloud_las_laz(&app.cloud, &path, u32::MAX, None).unwrap();
        assert_eq!(exported, cropped);
        let loaded = PointCloud::from_las_path(&path).unwrap();
        assert_eq!(loaded.points.len(), cropped);
        assert!(loaded.has_rgb);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn rpc_segment_and_crop_box_live_paths() {
        let mut app = test_app(false);
        app.reset_crop_scene_for_cloud();
        let origin = app.cloud.origin_world;
        let resp = app
            .handle_control_rpc(
                json!(1),
                "pcc.segment",
                &json!({
                    "polygon_xy": [
                        [origin.x - 4.0, origin.y - 1.5],
                        [origin.x + 4.0, origin.y - 1.5],
                        [origin.x + 4.0, origin.y + 1.5],
                        [origin.x - 4.0, origin.y + 1.5]
                    ],
                    "keep": "inside"
                }),
            )
            .unwrap();
        assert!(resp.get("error").is_none(), "{resp}");
        assert!(resp["result"]["point_count"].as_u64().unwrap() > 0);

        let crop = app
            .handle_control_rpc(
                json!(2),
                "pcc.crop_box",
                &json!({
                    "min": [origin.x - 3.0, origin.y - 3.0, origin.z - 1.0],
                    "max": [origin.x + 3.0, origin.y + 3.0, origin.z + 8.0]
                }),
            )
            .unwrap();
        assert!(crop.get("error").is_none(), "{crop}");
        assert!(crop["result"]["point_count"].as_u64().unwrap() > 0);
    }

    #[test]
    fn copc_crop_notes_use_load_wording() {
        assert_eq!(
            COPC_CROP_NOTE_FULL,
            "Loaded the full COPC data for this region before cropping."
        );
        assert_eq!(
            COPC_CROP_NOTE_CAPPED,
            "COPC crop loaded up to 8 million points for this region."
        );
        assert!(!COPC_CROP_NOTE_FULL.contains("materializ"));
        assert!(!COPC_CROP_NOTE_CAPPED.contains("materializ"));

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let readme = std::fs::read_to_string(root.join("README.md")).unwrap();
        let practitioner = readme
            .lines()
            .find(|line| line.contains("Practitioner planimetric"))
            .expect("practitioner bullet");
        assert!(practitioner
            .contains("and released in `v1.0.0` (PRs #55 to #57, #62 to #66, #68 to #73)"));
        assert!(!practitioner.contains('\u{2013}'));
        assert!(!practitioner.contains('\u{2014}'));

        let changelog = std::fs::read_to_string(root.join("CHANGELOG.md")).unwrap();
        assert!(changelog.contains(
            "With COPC streaming you can load a crop region in full. Cut stays unavailable until that region is loaded."
        ));
        assert!(!changelog.contains("COPC streaming can materialize a crop region"));
    }
}
