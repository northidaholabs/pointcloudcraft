//! Lossless Scalar Fields inspection, histogram, colormap, clamp, arithmetic, and range-filter UI
//! backed by lazy per-chunk GPU `aux_u32` storage buffers (zero vertex mutation on display).

use crate::viewport::compute_class_counts;
use crate::workspace::MAX_UNDO_HISTORY;
use crate::PccApp;
use pcc_core::{
    apply_scalar_op, subset_cloud, ScalarColormap, ScalarOp, SpatialIndex, MAX_SCENE_CLOUDS,
};
use pcc_render::ColorMode;
use serde_json::{json, Value};
use std::sync::Arc;

#[derive(Debug, Clone)]
pub(crate) struct ScalarDisplayUndo {
    pub(crate) active_scalar_field: Option<String>,
    pub(crate) color_mode: ColorMode,
    pub(crate) colormap: ScalarColormap,
    pub(crate) clamp_min: f64,
    pub(crate) clamp_max: f64,
}

#[derive(Debug, Clone)]
pub(crate) struct ScalarFieldUndo {
    pub(crate) field_name: String,
    pub(crate) prev_field: Option<pcc_core::ScalarField>,
    pub(crate) prev_display: ScalarDisplayUndo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum ScalarCalcUiOp {
    #[default]
    Add,
    Sub,
    Scale,
    Clamp,
    AddField,
    SubField,
}

impl ScalarCalcUiOp {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Add => "Add constant",
            Self::Sub => "Sub constant",
            Self::Scale => "Scale ×",
            Self::Clamp => "Clamp [min, max]",
            Self::AddField => "Add field",
            Self::SubField => "Sub field",
        }
    }
}

pub(crate) struct ScalarFieldPanelState {
    pub(crate) show_window: bool,
    pub(crate) colormap: ScalarColormap,
    pub(crate) clamp_min: f64,
    pub(crate) clamp_max: f64,
    pub(crate) bake_rgb_on_export: bool,
    /// Tracks `(cloud_id, field_name, values_ptr)` currently uploaded into GPU `aux_u32`.
    pub(crate) uploaded_key: Option<(u64, String, usize)>,
    pub(crate) pending_aux_clear: bool,
    // Range filter UI state
    pub(crate) filter_min: f64,
    pub(crate) filter_max: f64,
    pub(crate) filter_include_nodata: bool,
    pub(crate) filter_assign_class: bool,
    pub(crate) filter_target_class: u8,
    // Arithmetic UI state
    pub(crate) calc_op: ScalarCalcUiOp,
    pub(crate) calc_value: f64,
    pub(crate) calc_clamp_min: f64,
    pub(crate) calc_clamp_max: f64,
    pub(crate) calc_other_field: String,
    pub(crate) calc_out_field: String,
    pub(crate) status: String,
    pub(crate) last_error: Option<String>,
}

impl Default for ScalarFieldPanelState {
    fn default() -> Self {
        Self {
            show_window: false,
            colormap: ScalarColormap::Viridis,
            clamp_min: 0.0,
            clamp_max: 1.0,
            bake_rgb_on_export: false,
            uploaded_key: None,
            pending_aux_clear: false,
            filter_min: 0.0,
            filter_max: 1.0,
            filter_include_nodata: false,
            filter_assign_class: false,
            filter_target_class: 2,
            calc_op: ScalarCalcUiOp::Add,
            calc_value: 0.0,
            calc_clamp_min: 0.0,
            calc_clamp_max: 1.0,
            calc_other_field: String::new(),
            calc_out_field: "derived".into(),
            status: String::new(),
            last_error: None,
        }
    }
}

impl ScalarFieldPanelState {
    pub(crate) fn reset_for_new_cloud(&mut self) {
        self.uploaded_key = None;
        self.pending_aux_clear = true;
        self.status.clear();
        self.last_error = None;
    }

    pub(crate) fn invalidate_gpu_aux(&mut self) {
        self.uploaded_key = None;
    }
}

pub(crate) fn default_clamp_for_field(min: f64, max: f64, p2: f64, p98: f64) -> (f64, f64) {
    if p98.is_finite() && p2.is_finite() && p98 > p2 {
        (p2, p98)
    } else if min.is_finite() && max.is_finite() && max >= min {
        (min, max)
    } else {
        (0.0, 1.0)
    }
}

impl PccApp {
    pub(crate) fn capture_scalar_display_undo(&self) -> ScalarDisplayUndo {
        ScalarDisplayUndo {
            active_scalar_field: self.cloud.active_scalar_field.clone(),
            color_mode: self.color_mode,
            colormap: self.survey.scalar.colormap,
            clamp_min: self.survey.scalar.clamp_min,
            clamp_max: self.survey.scalar.clamp_max,
        }
    }

    pub(crate) fn swap_scalar_undo_pair(
        &mut self,
        disp: Option<ScalarDisplayUndo>,
        field: Option<ScalarFieldUndo>,
    ) -> (Option<ScalarDisplayUndo>, Option<ScalarFieldUndo>) {
        let out_disp = disp.map(|e| self.swap_scalar_display_undo(e));
        let out_field = field.map(|e| self.swap_scalar_field_undo(e));
        (out_disp, out_field)
    }

    pub(crate) fn swap_scalar_display_undo(
        &mut self,
        entry: ScalarDisplayUndo,
    ) -> ScalarDisplayUndo {
        let inverse = self.capture_scalar_display_undo();
        self.cloud.active_scalar_field = entry.active_scalar_field;
        self.color_mode = entry.color_mode;
        self.survey.scalar.colormap = entry.colormap;
        self.survey.scalar.clamp_min = entry.clamp_min;
        self.survey.scalar.clamp_max = entry.clamp_max;
        self.survey.scalar.invalidate_gpu_aux();
        inverse
    }

    pub(crate) fn swap_scalar_field_undo(&mut self, entry: ScalarFieldUndo) -> ScalarFieldUndo {
        let prev_in_live = self.cloud.scalar_fields.get(&entry.field_name).cloned();
        let prev_display = self.capture_scalar_display_undo();
        match entry.prev_field {
            Some(sf) => {
                self.cloud
                    .scalar_fields
                    .insert(entry.field_name.clone(), sf);
            }
            None => {
                self.cloud.scalar_fields.remove(&entry.field_name);
            }
        }
        self.cloud.active_scalar_field = entry.prev_display.active_scalar_field;
        self.color_mode = entry.prev_display.color_mode;
        self.survey.scalar.colormap = entry.prev_display.colormap;
        self.survey.scalar.clamp_min = entry.prev_display.clamp_min;
        self.survey.scalar.clamp_max = entry.prev_display.clamp_max;
        self.survey.scalar.invalidate_gpu_aux();
        ScalarFieldUndo {
            field_name: entry.field_name,
            prev_field: prev_in_live,
            prev_display,
        }
    }

    /// Ensure `active_scalar_field` points to an existing key and optionally reset clamp bounds.
    pub(crate) fn sync_scalar_state_for_active_field(&mut self, reset_clamps: bool) {
        let active_name = self
            .cloud
            .active_scalar_field
            .clone()
            .filter(|k| self.cloud.scalar_fields.contains_key(k))
            .or_else(|| self.cloud.scalar_fields.keys().next().cloned());
        self.cloud.active_scalar_field = active_name.clone();
        if let Some(name) = active_name {
            if let Some(sf) = self.cloud.scalar_fields.get(&name) {
                if reset_clamps
                    || !self.survey.scalar.clamp_min.is_finite()
                    || !self.survey.scalar.clamp_max.is_finite()
                    || self.survey.scalar.clamp_max < self.survey.scalar.clamp_min
                {
                    let (lo, hi) = default_clamp_for_field(sf.min, sf.max, sf.p2, sf.p98);
                    self.survey.scalar.clamp_min = lo;
                    self.survey.scalar.clamp_max = hi;
                    self.survey.scalar.filter_min = lo;
                    self.survey.scalar.filter_max = hi;
                }
            }
        }
    }

    /// Activate a scalar field for non-mutating GPU display without touching `cloud.points` RGB.
    pub(crate) fn activate_scalar_field_display(
        &mut self,
        field_name: &str,
        colormap: Option<ScalarColormap>,
        clamp: Option<(f64, f64)>,
        enable_lens: bool,
        record_undo: bool,
    ) -> Result<(), String> {
        let sf = self
            .cloud
            .scalar_fields
            .get(field_name)
            .ok_or_else(|| format!("Scalar field '{field_name}' not found"))?;
        let (default_lo, default_hi) = default_clamp_for_field(sf.min, sf.max, sf.p2, sf.p98);
        let (lo, hi) = match clamp {
            Some((a, b)) => {
                if !a.is_finite() || !b.is_finite() || b < a {
                    return Err("Clamp bounds must be finite with clamp_min <= clamp_max".into());
                }
                (a, b)
            }
            None => (default_lo, default_hi),
        };
        let prev_active = self.cloud.active_scalar_field.clone();
        let next_cmap = colormap.unwrap_or(self.survey.scalar.colormap);
        let next_mode = if enable_lens {
            ColorMode::ScalarField
        } else {
            self.color_mode
        };
        let changed = prev_active.as_deref() != Some(field_name)
            || self.survey.scalar.colormap != next_cmap
            || self.survey.scalar.clamp_min.to_bits() != lo.to_bits()
            || self.survey.scalar.clamp_max.to_bits() != hi.to_bits()
            || self.color_mode != next_mode;

        if record_undo && changed {
            let mut snap = self.capture_undo_snapshot(None);
            snap.scalar_display_undo = Some(self.capture_scalar_display_undo());
            self.undo_stack.push(snap);
            if self.undo_stack.len() > MAX_UNDO_HISTORY {
                self.undo_stack.remove(0);
            }
            self.redo_stack.clear();
        }
        self.cloud.active_scalar_field = Some(field_name.to_string());
        self.survey.scalar.colormap = next_cmap;
        self.survey.scalar.clamp_min = lo;
        self.survey.scalar.clamp_max = hi;
        self.survey.scalar.filter_min = lo;
        self.survey.scalar.filter_max = hi;
        if enable_lens {
            self.color_mode = ColorMode::ScalarField;
        }
        Ok(())
    }

    /// Return `(pending_scalar_aux, clear_scalar_aux)` for the current GPU frame.
    ///
    /// Re-uploads `aux_u32` only when switching clouds/fields/buffers or when point buffers are
    /// being re-uploaded. Clamp slider drags and colormap changes return `(None, false)`.
    #[allow(clippy::type_complexity)]
    pub(crate) fn prepare_scalar_aux_for_frame(
        &mut self,
        points_reuploading: bool,
    ) -> (Option<(Arc<Vec<u32>>, Option<Arc<SpatialIndex>>)>, bool) {
        let inactive = self.color_mode != ColorMode::ScalarField
            || !self.crop.active_visible
            || self.copc.is_active();
        if inactive {
            if self.survey.scalar.uploaded_key.is_some() || self.survey.scalar.pending_aux_clear {
                self.survey.scalar.uploaded_key = None;
                self.survey.scalar.pending_aux_clear = false;
                return (None, true);
            }
            return (None, false);
        }
        let Some(name) = self.cloud.active_scalar_field.clone() else {
            if self.survey.scalar.uploaded_key.is_some() || self.survey.scalar.pending_aux_clear {
                self.survey.scalar.uploaded_key = None;
                self.survey.scalar.pending_aux_clear = false;
                return (None, true);
            }
            return (None, false);
        };
        let Some(sf) = self.cloud.scalar_fields.get(&name) else {
            if self.survey.scalar.uploaded_key.is_some() || self.survey.scalar.pending_aux_clear {
                self.survey.scalar.uploaded_key = None;
                self.survey.scalar.pending_aux_clear = false;
                return (None, true);
            }
            return (None, false);
        };
        let key = (self.cloud.id, sf.name.clone(), sf.values.ptr_usize());
        if !points_reuploading && self.survey.scalar.uploaded_key.as_ref() == Some(&key) {
            self.survey.scalar.pending_aux_clear = false;
            return (None, false);
        }
        let aux = Arc::new(sf.encode_aux_u32());
        let spatial_idx = (self.spatial.cloud_id == Some(self.cloud.id))
            .then(|| self.spatial.index.clone())
            .flatten();
        self.survey.scalar.uploaded_key = Some(key);
        self.survey.scalar.pending_aux_clear = false;
        (Some((aux, spatial_idx)), false)
    }

    /// Return offset-shifted `(scalar_min, scalar_max, colormap)` matching `ScalarField::encode_aux_u32`.
    pub(crate) fn scalar_render_uniforms(&self) -> (f32, f32, ScalarColormap) {
        let cmap = self.survey.scalar.colormap;
        let Some(sf) = self
            .cloud
            .active_scalar_field
            .as_deref()
            .and_then(|k| self.cloud.scalar_fields.get(k))
        else {
            return (0.0, 1.0, cmap);
        };
        let lo = (self.survey.scalar.clamp_min - sf.min) as f32;
        let hi = (self.survey.scalar.clamp_max - sf.min) as f32;
        (lo, hi, cmap)
    }

    /// Build optional export RGB bake config when the user enabled `"Bake active colormap into RGB on export"`.
    pub(crate) fn active_scalar_bake_rgb(&self) -> Option<(String, ScalarColormap, f64, f64)> {
        if !self.survey.scalar.bake_rgb_on_export {
            return None;
        }
        let name = self.cloud.active_scalar_field.clone()?;
        if !self.cloud.scalar_fields.contains_key(&name) {
            return None;
        }
        let lo = self.survey.scalar.clamp_min;
        let hi = self.survey.scalar.clamp_max;
        if !lo.is_finite() || !hi.is_finite() || hi < lo {
            return None;
        }
        Some((name, self.survey.scalar.colormap, lo, hi))
    }

    pub(crate) fn run_scalar_calc(
        &mut self,
        field: &str,
        op: ScalarOp,
        out_field: &str,
    ) -> Result<String, String> {
        if self.copc.is_active() {
            return Err(
                "Materialize/load a COPC region before computing derived scalar fields".into(),
            );
        }
        let out_name = out_field.trim();
        if out_name.is_empty() {
            return Err("Output scalar field name cannot be empty".into());
        }
        let derived =
            apply_scalar_op(&self.cloud, field, op, out_name).map_err(|e| e.to_string())?;
        let prev_field = self.cloud.scalar_fields.get(out_name).cloned();
        let prev_display = self.capture_scalar_display_undo();
        let mut snap = self.capture_undo_snapshot(None);
        snap.scalar_field_undo = Some(ScalarFieldUndo {
            field_name: out_name.to_string(),
            prev_field,
            prev_display,
        });
        self.undo_stack.push(snap);
        if self.undo_stack.len() > MAX_UNDO_HISTORY {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();

        let (lo, hi) = default_clamp_for_field(derived.min, derived.max, derived.p2, derived.p98);
        let msg = format!(
            "Computed '{}' (valid {}/{}, min {:.4}, max {:.4})",
            out_name,
            derived.valid_count,
            derived.values.len(),
            derived.min,
            derived.max
        );
        self.cloud
            .scalar_fields
            .insert(out_name.to_string(), derived);
        self.cloud.active_scalar_field = Some(out_name.to_string());
        self.survey.scalar.clamp_min = lo;
        self.survey.scalar.clamp_max = hi;
        self.survey.scalar.filter_min = lo;
        self.survey.scalar.filter_max = hi;
        self.survey.scalar.invalidate_gpu_aux();
        self.color_mode = ColorMode::ScalarField;
        self.survey.scalar.status = msg.clone();
        self.survey.scalar.last_error = None;
        self.status_msg = msg.clone();
        self.enforce_app_undo_budget();
        Ok(msg)
    }

    pub(crate) fn delete_scalar_field(&mut self, field_name: &str) -> Result<(), String> {
        let Some(old) = self.cloud.scalar_fields.remove(field_name) else {
            return Err(format!("Scalar field '{field_name}' not found"));
        };
        let prev_display = self.capture_scalar_display_undo();
        let mut snap = self.capture_undo_snapshot(None);
        snap.scalar_field_undo = Some(ScalarFieldUndo {
            field_name: field_name.to_string(),
            prev_field: Some(old),
            prev_display,
        });
        self.undo_stack.push(snap);
        if self.undo_stack.len() > MAX_UNDO_HISTORY {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();

        if self.cloud.active_scalar_field.as_deref() == Some(field_name) {
            self.cloud.active_scalar_field = self.cloud.scalar_fields.keys().next().cloned();
            if self.cloud.active_scalar_field.is_none() && self.color_mode == ColorMode::ScalarField
            {
                self.color_mode = if self.cloud.has_rgb {
                    ColorMode::Rgb
                } else {
                    ColorMode::Elevation
                };
            }
            self.sync_scalar_state_for_active_field(true);
        }
        self.survey.scalar.invalidate_gpu_aux();
        self.survey.scalar.status = format!("Deleted scalar field '{field_name}'");
        self.survey.scalar.last_error = None;
        self.enforce_app_undo_budget();
        Ok(())
    }

    pub(crate) fn run_scalar_filter(
        &mut self,
        field: &str,
        min: f64,
        max: f64,
        include_nodata: bool,
        assign_class: Option<u8>,
    ) -> Result<Value, String> {
        if self.copc.is_active() {
            return Err("Materialize/load a COPC region before filtering scalar fields".into());
        }
        let sf = self
            .cloud
            .scalar_fields
            .get(field)
            .ok_or_else(|| format!("Scalar field '{field}' not found"))?;
        let mask = sf
            .range_mask(min, max, include_nodata)
            .map_err(|e| e.to_string())?;
        let matched_count = mask.iter().filter(|&&m| m).count();

        if let Some(cls) = assign_class {
            if cls > 31 {
                return Err(format!("ASPRS class {cls} out of range (expected 0..=31)"));
            }
            let mut snap = self.capture_undo_snapshot(None);
            snap.cloud_restore = Some(self.cloud.clone());
            self.undo_stack.push(snap);
            if self.undo_stack.len() > MAX_UNDO_HISTORY {
                self.undo_stack.remove(0);
            }
            self.redo_stack.clear();

            {
                let pts = Arc::make_mut(&mut self.cloud.points);
                for (pt, &keep) in pts.iter_mut().zip(mask.iter()) {
                    if keep {
                        pt.set_classification(cls);
                    }
                }
            }
            if cls >= 2 && matched_count > 0 {
                self.cloud.has_classifications = true;
            }
            self.class_counts = compute_class_counts(&self.cloud.points);
            self.pending_gpu_upload = Some(Arc::clone(&self.cloud.points));
            self.survey.scalar.invalidate_gpu_aux();
            let msg = format!(
                "Assigned ASPRS class {cls} to {matched_count} points matching '{field}' in [{min:.4}, {max:.4}]"
            );
            self.survey.scalar.status = msg.clone();
            self.survey.scalar.last_error = None;
            self.status_msg = msg;
            self.enforce_app_undo_budget();
            return Ok(json!({
                "field": field,
                "matched_count": matched_count,
                "assigned_class": cls,
            }));
        }

        if self.scene_cloud_count() >= MAX_SCENE_CLOUDS {
            return Err(format!(
                "Scene cloud limit reached ({MAX_SCENE_CLOUDS}); delete a cloud before creating a subset"
            ));
        }
        if matched_count == 0 {
            return Err(format!(
                "No points matched '{field}' in [{min:.4}, {max:.4}]"
            ));
        }
        let new_name = format!("{}_{}", self.cloud.name, field);
        let sub = subset_cloud(&self.cloud, &mask, new_name).map_err(|e| e.to_string())?;
        let new_id = sub.id;
        let before = self.snapshot_cloud_edit();
        let mut tree = self.snapshot_scene_tree();
        tree.add(sub, true).map_err(|e| e.to_string())?;
        self.apply_scene_tree(tree, true);
        self.push_cloud_undo(before);
        self.survey.scalar.invalidate_gpu_aux();
        let msg = format!(
            "Created subset cloud id {new_id} ({matched_count} pts) from '{field}' in [{min:.4}, {max:.4}]"
        );
        self.survey.scalar.status = msg.clone();
        self.survey.scalar.last_error = None;
        self.status_msg = msg;
        self.enforce_app_undo_budget();
        Ok(json!({
            "field": field,
            "matched_count": matched_count,
            "new_cloud_id": new_id,
        }))
    }
}
