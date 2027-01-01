//! Live JSON-RPC handlers for PointCloudCraft v1.3 Scalar Fields (`pcc.scalar_*`).

use crate::PccApp;
use pcc_core::{ScalarColormap, ScalarOp};
use pcc_render::ColorMode;
use serde_json::{json, Value};

fn parse_scalar_op_json(params: &Value) -> Result<ScalarOp, String> {
    let op = params
        .get("op")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "Missing string 'op'".to_string())?;
    let key = op.trim().to_ascii_lowercase();
    let req_finite = |field: &str| -> Result<f64, String> {
        let x = params
            .get(field)
            .and_then(|v| v.as_f64())
            .ok_or_else(|| format!("Operation '{key}' requires numeric '{field}'"))?;
        if !x.is_finite() {
            return Err(format!("Operation '{key}' requires finite '{field}'"));
        }
        Ok(x)
    };
    match key.as_str() {
        "add" => Ok(ScalarOp::AddScalar(req_finite("value")?)),
        "sub" => Ok(ScalarOp::SubScalar(req_finite("value")?)),
        "scale" | "mul" => Ok(ScalarOp::Scale(req_finite("value")?)),
        "clamp" => {
            let min = req_finite("min")?;
            let max = req_finite("max")?;
            if min > max {
                return Err("Operation 'clamp' requires min <= max".into());
            }
            Ok(ScalarOp::Clamp { min, max })
        }
        "add_field" | "sub_field" => {
            let other = params
                .get("other_field")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("Operation '{key}' requires string 'other_field'"))?;
            if key == "add_field" {
                Ok(ScalarOp::AddField(other.to_string()))
            } else {
                Ok(ScalarOp::SubField(other.to_string()))
            }
        }
        _ => Err(format!(
            "Unknown scalar op '{op}' (expected add|sub|scale|clamp|add_field|sub_field)"
        )),
    }
}

fn color_mode_str(mode: ColorMode) -> &'static str {
    match mode {
        ColorMode::Rgb => "rgb",
        ColorMode::Intensity => "intensity",
        ColorMode::Elevation => "elevation",
        ColorMode::AsprsClass => "asprs",
        ColorMode::ScalarField => "scalar",
    }
}

impl PccApp {
    pub(crate) fn handle_scalar_rpc(
        &mut self,
        id: Value,
        method: &str,
        params: &Value,
    ) -> Option<Value> {
        let ok = |result: Value| crate::rpc_tiles::rpc_ok(&id, result);
        let err = |code: i32, msg: &str| crate::rpc_tiles::rpc_err(&id, code, msg);

        match method {
            "pcc.scalar_list" => {
                let bins = params
                    .get("bins")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(20)
                    .clamp(1, 256) as usize;
                let fields: Vec<Value> = self
                    .cloud
                    .scalar_fields
                    .values()
                    .map(|sf| {
                        let invalid_count = sf.values.len().saturating_sub(sf.valid_count);
                        json!({
                            "name": sf.name,
                            "dtype": sf.values.type_name(),
                            "las_data_type": sf.values.las_data_type(),
                            "valid_count": sf.valid_count,
                            "invalid_count": invalid_count,
                            "min": sf.min,
                            "max": sf.max,
                            "p2": sf.p2,
                            "p98": sf.p98,
                            "scale": sf.scale,
                            "offset": sf.offset,
                            "unit": sf.unit,
                            "histogram": sf.histogram(bins),
                        })
                    })
                    .collect();
                ok(json!({
                    "active_field": self.cloud.active_scalar_field,
                    "color_mode": color_mode_str(self.color_mode),
                    "colormap": self.survey.scalar.colormap.as_str(),
                    "clamp_min": self.survey.scalar.clamp_min,
                    "clamp_max": self.survey.scalar.clamp_max,
                    "bake_rgb_on_export": self.survey.scalar.bake_rgb_on_export,
                    "fields": fields,
                }))
            }
            "pcc.scalar_display" => {
                let cmap = match params.get("colormap") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(s)) => match ScalarColormap::from_str_loose(s) {
                        Some(c) => Some(c),
                        None => {
                            return err(
                                -32602,
                                "Invalid colormap (expected viridis|cividis|turbo|diverging|grayscale)",
                            );
                        }
                    },
                    Some(_) => return err(-32602, "Invalid colormap: expected string"),
                };
                let enable = match params.get("enable") {
                    None | Some(Value::Null) => None,
                    Some(Value::Bool(b)) => Some(*b),
                    Some(_) => return err(-32602, "Invalid 'enable': expected boolean"),
                };
                let clamp_min_opt = match params.get("clamp_min") {
                    None | Some(Value::Null) => None,
                    Some(v) => match v.as_f64() {
                        Some(x) if x.is_finite() => Some(x),
                        _ => return err(-32602, "Invalid 'clamp_min': expected finite number"),
                    },
                };
                let clamp_max_opt = match params.get("clamp_max") {
                    None | Some(Value::Null) => None,
                    Some(v) => match v.as_f64() {
                        Some(x) if x.is_finite() => Some(x),
                        _ => return err(-32602, "Invalid 'clamp_max': expected finite number"),
                    },
                };
                let target_field = match params.get("field") {
                    None | Some(Value::Null) => self
                        .cloud
                        .active_scalar_field
                        .clone()
                        .or_else(|| self.cloud.scalar_fields.keys().next().cloned()),
                    Some(Value::String(s)) => Some(s.clone()),
                    Some(_) => return err(-32602, "Invalid 'field': expected string"),
                };
                if enable == Some(false) && params.get("field").is_none() {
                    if let Some(c) = cmap {
                        self.survey.scalar.colormap = c;
                    }
                    if self.color_mode == ColorMode::ScalarField {
                        self.color_mode = if self.cloud.has_rgb {
                            ColorMode::Rgb
                        } else {
                            ColorMode::Elevation
                        };
                    }
                    return ok(json!({
                        "active_field": self.cloud.active_scalar_field,
                        "color_mode": color_mode_str(self.color_mode),
                        "colormap": self.survey.scalar.colormap.as_str(),
                        "clamp_min": self.survey.scalar.clamp_min,
                        "clamp_max": self.survey.scalar.clamp_max,
                        "enabled": false,
                    }));
                }
                let Some(field_name) = target_field else {
                    return err(-32000, "No scalar fields attached to active cloud");
                };
                let clamp = match (clamp_min_opt, clamp_max_opt) {
                    (Some(lo), Some(hi)) => Some((lo, hi)),
                    (Some(lo), None) => Some((lo, self.survey.scalar.clamp_max)),
                    (None, Some(hi)) => Some((self.survey.scalar.clamp_min, hi)),
                    (None, None) => None,
                };
                let enable_lens = enable.unwrap_or(self.color_mode == ColorMode::ScalarField);
                if let Err(e) =
                    self.activate_scalar_field_display(&field_name, cmap, clamp, enable_lens, true)
                {
                    return err(-32000, &e);
                }
                if enable == Some(false) && self.color_mode == ColorMode::ScalarField {
                    self.color_mode = if self.cloud.has_rgb {
                        ColorMode::Rgb
                    } else {
                        ColorMode::Elevation
                    };
                }
                ok(json!({
                    "active_field": self.cloud.active_scalar_field,
                    "color_mode": color_mode_str(self.color_mode),
                    "colormap": self.survey.scalar.colormap.as_str(),
                    "clamp_min": self.survey.scalar.clamp_min,
                    "clamp_max": self.survey.scalar.clamp_max,
                    "enabled": self.color_mode == ColorMode::ScalarField,
                }))
            }
            "pcc.scalar_filter" => {
                let Some(field) = params.get("field").and_then(|v| v.as_str()) else {
                    return err(-32602, "Missing string 'field'");
                };
                let Some(min) = params.get("min").and_then(|v| v.as_f64()) else {
                    return err(-32602, "Missing numeric 'min'");
                };
                let Some(max) = params.get("max").and_then(|v| v.as_f64()) else {
                    return err(-32602, "Missing numeric 'max'");
                };
                let include_nodata = params
                    .get("include_nodata")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let assign_class = match params.get("assign_class") {
                    None | Some(Value::Null) => None,
                    Some(v) => match v.as_u64() {
                        Some(c) if c <= 31 => Some(c as u8),
                        _ => {
                            return err(-32602, "Invalid 'assign_class': expected integer 0..=31");
                        }
                    },
                };
                match self.run_scalar_filter(field, min, max, include_nodata, assign_class) {
                    Ok(res) => ok(res),
                    Err(e) => err(-32000, &e),
                }
            }
            "pcc.scalar_calc" => {
                let Some(field) = params.get("field").and_then(|v| v.as_str()) else {
                    return err(-32602, "Missing string 'field'");
                };
                let Some(out_field) = params.get("out_field").and_then(|v| v.as_str()) else {
                    return err(-32602, "Missing string 'out_field'");
                };
                let op = match parse_scalar_op_json(params) {
                    Ok(o) => o,
                    Err(e) => return err(-32602, &e),
                };
                if let Err(e) = self.run_scalar_calc(field, op, out_field) {
                    return err(-32000, &e);
                }
                let Some(sf) = self.cloud.scalar_fields.get(out_field.trim()) else {
                    return err(-32000, "Derived scalar field missing after computation");
                };
                ok(json!({
                    "name": sf.name,
                    "dtype": sf.values.type_name(),
                    "valid_count": sf.valid_count,
                    "invalid_count": sf.values.len().saturating_sub(sf.valid_count),
                    "min": sf.min,
                    "max": sf.max,
                    "p2": sf.p2,
                    "p98": sf.p98,
                    "unit": sf.unit,
                }))
            }
            _ => err(-32601, "Method not found"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::panels::scene_tree::collect_snapshot_buffers;
    use crate::test_app;
    use pcc_core::{enforce_tier2_undo_budget, PointCloud, ScalarField, ScalarValues};
    use std::collections::HashSet;
    use std::sync::Arc;

    fn attach_demo_scalar(app: &mut PccApp, name: &str, base: f64) {
        let n = app.cloud.points.len();
        let vals: Vec<f64> = (0..n).map(|i| base + (i % 100) as f64 * 0.1).collect();
        let sf = ScalarField::new(
            name,
            ScalarValues::F64(Arc::new(vals)),
            None,
            None,
            None,
            Some("m".into()),
        )
        .expect("scalar field");
        app.cloud.scalar_fields.insert(name.into(), sf);
        app.cloud.active_scalar_field = Some(name.into());
    }

    #[test]
    fn scalar_rpc_list_display_calc_filter_and_zero_reupload() {
        let mut app = test_app(false);
        attach_demo_scalar(&mut app, "height", 10.0);
        let orig_rgba: Vec<[u8; 4]> = app.cloud.points.iter().map(|p| p.rgba).collect();

        // List
        let list_resp = app
            .handle_control_rpc(json!(1), "pcc.scalar_list", &json!({ "bins": 16 }))
            .unwrap();
        assert!(list_resp["error"].is_null(), "{list_resp}");
        assert_eq!(list_resp["result"]["fields"].as_array().unwrap().len(), 1);
        assert_eq!(list_resp["result"]["fields"][0]["name"], "height");
        assert_eq!(
            list_resp["result"]["fields"][0]["histogram"]["counts"]
                .as_array()
                .unwrap()
                .len(),
            16
        );

        // Display + lens activation
        let disp_resp = app
            .handle_control_rpc(
                json!(2),
                "pcc.scalar_display",
                &json!({
                    "field": "height",
                    "colormap": "turbo",
                    "clamp_min": 11.0,
                    "clamp_max": 18.0,
                    "enable": true
                }),
            )
            .unwrap();
        assert!(disp_resp["error"].is_null(), "{disp_resp}");
        assert_eq!(app.color_mode, ColorMode::ScalarField);
        assert_eq!(app.survey.scalar.colormap, ScalarColormap::Turbo);
        // Zero RGB mutation
        let after_rgba: Vec<[u8; 4]> = app.cloud.points.iter().map(|p| p.rgba).collect();
        assert_eq!(after_rgba, orig_rgba);

        // First frame uploads aux_u32
        let (aux1, clr1) = app.prepare_scalar_aux_for_frame(false);
        assert!(aux1.is_some());
        assert!(!clr1);

        // Changing colormap or clamp bounds triggers ZERO re-upload
        app.survey.scalar.colormap = ScalarColormap::Cividis;
        app.survey.scalar.clamp_min = 12.0;
        app.survey.scalar.clamp_max = 17.0;
        let (aux2, clr2) = app.prepare_scalar_aux_for_frame(false);
        assert!(aux2.is_none());
        assert!(!clr2);

        // points_reuploading triggers re-upload
        let (aux3, clr3) = app.prepare_scalar_aux_for_frame(true);
        assert!(aux3.is_some());
        assert!(!clr3);

        // Leaving ColorMode::ScalarField clears aux_u32
        app.color_mode = ColorMode::Rgb;
        let (aux4, clr4) = app.prepare_scalar_aux_for_frame(false);
        assert!(aux4.is_none());
        assert!(clr4);

        // pcc.view lens: "scalar" works when field exists
        let view_resp = app
            .handle_control_rpc(json!(3), "pcc.view", &json!({ "lens": "scalar" }))
            .unwrap();
        assert!(view_resp["error"].is_null(), "{view_resp}");
        assert_eq!(app.color_mode, ColorMode::ScalarField);

        // Arithmetic calc
        let calc_resp = app
            .handle_control_rpc(
                json!(4),
                "pcc.scalar_calc",
                &json!({
                    "field": "height",
                    "op": "add",
                    "value": 5.0,
                    "out_field": "height_plus_5"
                }),
            )
            .unwrap();
        assert!(calc_resp["error"].is_null(), "{calc_resp}");
        assert!(app.cloud.scalar_fields.contains_key("height_plus_5"));
        // Active field changed -> re-upload triggered
        let (aux5, _) = app.prepare_scalar_aux_for_frame(false);
        assert!(aux5.is_some());

        // Filter assigning ASPRS class
        let cls_resp = app
            .handle_control_rpc(
                json!(5),
                "pcc.scalar_filter",
                &json!({
                    "field": "height",
                    "min": 10.0,
                    "max": 12.0,
                    "assign_class": 11
                }),
            )
            .unwrap();
        assert!(cls_resp["error"].is_null(), "{cls_resp}");
        assert!(cls_resp["result"]["matched_count"].as_u64().unwrap() > 0);
        assert_eq!(cls_resp["result"]["assigned_class"], 11);

        // Filter subsetting into a new scene cloud
        let sub_resp = app
            .handle_control_rpc(
                json!(6),
                "pcc.scalar_filter",
                &json!({
                    "field": "height",
                    "min": 10.0,
                    "max": 12.0
                }),
            )
            .unwrap();
        assert!(sub_resp["error"].is_null(), "{sub_resp}");
        let new_id = sub_resp["result"]["new_cloud_id"].as_u64().unwrap();
        assert_eq!(app.cloud.id, new_id);
        assert_eq!(
            app.cloud.points.len(),
            sub_resp["result"]["matched_count"].as_u64().unwrap() as usize
        );
        assert!(app.cloud.scalar_fields.contains_key("height"));
    }

    #[test]
    fn scalar_tier1_and_tier2_undo_redo_budget_accounting() {
        let mut app = test_app(false);
        attach_demo_scalar(&mut app, "elev_off", 0.0);
        let n = app.cloud.points.len();
        assert!(n > 0);

        // Tier 1 undo: display change retains 0 bytes on both stacks
        app.activate_scalar_field_display(
            "elev_off",
            Some(ScalarColormap::Diverging),
            Some((-1.0, 2.0)),
            true,
            true,
        )
        .unwrap();
        let snap_bytes: usize = app
            .undo_stack
            .iter()
            .flat_map(collect_snapshot_buffers)
            .map(|(_, b)| b)
            .sum();
        assert_eq!(snap_bytes, 0);
        assert!(app.undo());
        assert_ne!(app.survey.scalar.colormap, ScalarColormap::Diverging);

        // Tier 2 undo -> redo: newly created ScalarOp field moves removed Arc to redo_stack
        app.run_scalar_calc("elev_off", ScalarOp::Scale(2.0), "scaled")
            .unwrap();
        assert!(app.cloud.scalar_fields.contains_key("scaled"));
        let expected_bytes = n * std::mem::size_of::<f64>();
        let scaled_ptr = app.cloud.scalar_fields["scaled"].values.ptr_usize();

        assert!(app.undo());
        assert!(!app.cloud.scalar_fields.contains_key("scaled"));
        assert!(!app.redo_stack.is_empty());
        let redo_bufs = collect_snapshot_buffers(app.redo_stack.last().unwrap());
        assert!(
            redo_bufs
                .iter()
                .any(|&(p, b)| p == scaled_ptr && b == expected_bytes),
            "expected redo_stack to retain scaled Arc bytes ({expected_bytes}), got {redo_bufs:?}"
        );

        // Enforcing a smaller budget than the single redo buffer drops redo cleanly with warning
        let live_ptrs: HashSet<usize> = [app.cloud.points.as_ptr() as usize].into_iter().collect();
        let report = enforce_tier2_undo_budget(
            expected_bytes.saturating_sub(1).max(1),
            &live_ptrs,
            &mut app.undo_stack,
            &mut app.redo_stack,
            collect_snapshot_buffers,
        );
        assert!(report.evicted_redo >= 1);
        assert!(report.warning.is_some());
        assert!(app.redo_stack.is_empty());

        // Tier 2 undo of deleted scalar field restores original Arc verbatim
        let orig_ptr = app.cloud.scalar_fields["elev_off"].values.ptr_usize();
        app.delete_scalar_field("elev_off").unwrap();
        assert!(!app.cloud.scalar_fields.contains_key("elev_off"));
        assert!(app.undo());
        assert_eq!(
            app.cloud.scalar_fields["elev_off"].values.ptr_usize(),
            orig_ptr
        );
    }

    #[test]
    fn scalar_compute_refused_on_unmaterialized_copc() {
        let mut app = test_app(false);
        attach_demo_scalar(&mut app, "s", 1.0);
        app.copc.force_active_for_test = true;
        let calc_err = app
            .run_scalar_calc("s", ScalarOp::AddScalar(1.0), "s2")
            .unwrap_err();
        assert!(calc_err.to_ascii_lowercase().contains("copc"));
        let filt_err = app
            .run_scalar_filter("s", 0.0, 10.0, false, None)
            .unwrap_err();
        assert!(filt_err.to_ascii_lowercase().contains("copc"));
    }

    #[test]
    fn opt_in_bake_rgb_export_preserves_live_cloud_rgba() {
        let mut app = test_app(false);
        attach_demo_scalar(&mut app, "diff_delta", -1.0);
        let orig_rgba: Vec<[u8; 4]> = app.cloud.points.iter().map(|p| p.rgba).collect();
        app.activate_scalar_field_display(
            "diff_delta",
            Some(ScalarColormap::Diverging),
            Some((-1.0, 5.0)),
            true,
            false,
        )
        .unwrap();
        app.survey.scalar.bake_rgb_on_export = true;

        let out_laz =
            std::env::temp_dir().join(format!("pcc_ui_bake_rgb_{}.laz", std::process::id()));
        let resp = app
            .handle_control_rpc(
                json!(42),
                "pcc.export_survey",
                &json!({
                    "format": "laz",
                    "path": out_laz.to_str().unwrap(),
                    "bake_rgb": true
                }),
            )
            .unwrap();
        assert!(resp["error"].is_null(), "{resp}");

        // Live cloud RGB stays completely untouched
        let live_rgba: Vec<[u8; 4]> = app.cloud.points.iter().map(|p| p.rgba).collect();
        assert_eq!(live_rgba, orig_rgba);

        // Reloaded LAZ retains diff_delta scalar field AND baked RGB differs from orig
        let reloaded = PointCloud::from_las_path(&out_laz).expect("reload baked laz");
        assert!(reloaded.scalar_fields.contains_key("diff_delta"));
        let reloaded_rgba: Vec<[u8; 4]> = reloaded.points.iter().map(|p| p.rgba).collect();
        assert_ne!(reloaded_rgba, orig_rgba);

        let _ = std::fs::remove_file(&out_laz);
        let _ = std::fs::remove_file(pcc_core::receipt_path_for_export(&out_laz));
    }
}
