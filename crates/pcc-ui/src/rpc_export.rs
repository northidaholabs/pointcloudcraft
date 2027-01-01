use crate::PccApp;
use eframe::egui;
use pcc_core::{
    validate_export_path as core_validate_export_path, Receipt, SurveyExportFormat,
    DEFAULT_INCLUDE_POLYLINE_VERTICES,
};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Sender};
use std::time::Instant;

struct PreparedRpcExport {
    fmt: SurveyExportFormat,
    path_str: String,
    out_path: PathBuf,
    class_mask: u32,
    slice_bounds: Option<([f32; 3], [f32; 3])>,
    include_polyline_vertices: bool,
    bake_rgb: Option<(String, pcc_core::ScalarColormap, f64, f64)>,
}

fn validate_export_path(path_str: &str, fmt: SurveyExportFormat) -> Result<PathBuf, String> {
    core_validate_export_path(Path::new(path_str), fmt)
        .map_err(|e| format!("Invalid params: {}", e))
}

fn rpc_err_json(id: Value, code: i32, msg: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": { "code": code, "message": msg }
    })
}

fn build_rpc_export_response(
    id: Value,
    fmt: SurveyExportFormat,
    path_str: &str,
    res: &Result<(usize, PathBuf, Receipt), String>,
) -> Value {
    match res {
        Ok((count, receipt_path, receipt)) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "exported": true,
                "format": fmt.as_str(),
                "path": path_str,
                "receipt_path": receipt_path.display().to_string(),
                "output_sha256": receipt.output_sha256,
                "count": count
            }
        }),
        Err(e) => rpc_err_json(id, -32000, e),
    }
}

fn export_unit(fmt: SurveyExportFormat) -> &'static str {
    match fmt {
        SurveyExportFormat::Laz | SurveyExportFormat::Las => "pts",
        SurveyExportFormat::CsvPnezd | SurveyExportFormat::CsvPenzd => "rows",
        SurveyExportFormat::GeoJson => "features",
        SurveyExportFormat::Dxf => "entities",
    }
}

impl PccApp {
    fn prepare_rpc_export(&self, id: &Value, params: &Value) -> Result<PreparedRpcExport, Value> {
        let Some(fmt_raw) = params.get("format").and_then(|v| v.as_str()) else {
            return Err(rpc_err_json(
                id.clone(),
                -32602,
                "Invalid params: expected string 'format' (dxf|laz|las|csv_pnezd|csv_penzd|geojson)",
            ));
        };
        let Some(fmt) = SurveyExportFormat::from_str_loose(fmt_raw) else {
            return Err(rpc_err_json(
                id.clone(),
                -32602,
                "Invalid format (expected dxf|laz|las|csv_pnezd|csv_penzd|geojson)",
            ));
        };
        let Some(path_str) = params.get("path").and_then(|v| v.as_str()) else {
            return Err(rpc_err_json(
                id.clone(),
                -32602,
                "Invalid params: expected string 'path'",
            ));
        };
        let out_path = validate_export_path(path_str, fmt)
            .map_err(|e| rpc_err_json(id.clone(), -32602, &e))?;

        let parse_opt_bool = |key: &str, default: bool| -> Result<bool, String> {
            match params.get(key) {
                None | Some(Value::Null) => Ok(default),
                Some(Value::Bool(b)) => Ok(*b),
                Some(_) => Err(format!("Invalid params: '{}' must be a boolean", key)),
            }
        };
        let apply_slice = parse_opt_bool("apply_slice", self.slice.enabled)
            .map_err(|e| rpc_err_json(id.clone(), -32602, &e))?;
        let apply_class_mask = parse_opt_bool("apply_class_mask", true)
            .map_err(|e| rpc_err_json(id.clone(), -32602, &e))?;
        // Default matches GUI and CLI export (`true`) so polyline vertices are included unless opted out.
        let include_polyline_vertices = parse_opt_bool(
            "include_polyline_vertices",
            DEFAULT_INCLUDE_POLYLINE_VERTICES,
        )
        .map_err(|e| rpc_err_json(id.clone(), -32602, &e))?;
        let bake_rgb_flag = parse_opt_bool("bake_rgb", self.survey.scalar.bake_rgb_on_export)
            .map_err(|e| rpc_err_json(id.clone(), -32602, &e))?;
        let bake_rgb = if bake_rgb_flag {
            match self.cloud.active_scalar_field.clone() {
                Some(name) if self.cloud.scalar_fields.contains_key(&name) => {
                    let lo = self.survey.scalar.clamp_min;
                    let hi = self.survey.scalar.clamp_max;
                    if !lo.is_finite() || !hi.is_finite() || hi < lo {
                        return Err(rpc_err_json(
                            id.clone(),
                            -32602,
                            "Invalid scalar clamp bounds for bake_rgb",
                        ));
                    }
                    Some((name, self.survey.scalar.colormap, lo, hi))
                }
                _ => {
                    if params.get("bake_rgb").and_then(|v| v.as_bool()) == Some(true) {
                        return Err(rpc_err_json(
                            id.clone(),
                            -32602,
                            "bake_rgb requires an active scalar field on the cloud",
                        ));
                    }
                    None
                }
            }
        } else {
            None
        };

        let class_mask = if apply_class_mask {
            self.class_mask
        } else {
            u32::MAX
        };
        let slice_bounds =
            (apply_slice && self.slice.enabled).then_some((self.slice.min, self.slice.max));

        Ok(PreparedRpcExport {
            fmt,
            path_str: path_str.to_string(),
            out_path,
            class_mask,
            slice_bounds,
            include_polyline_vertices,
            bake_rgb,
        })
    }

    /// Live control-server entrypoint invoked from `poll_control_requests`.
    /// Validates parameters on the UI thread, dispatches the heavy export onto a background
    /// thread so the viewport never freezes, reports UI status via `self.export_rx`, and
    /// replies asynchronously on `reply_tx` with the final `count` and `receipt_path`.
    pub(crate) fn handle_rpc_export_survey_async(
        &mut self,
        id: Value,
        params: &Value,
        reply_tx: Sender<Value>,
        ctx: &egui::Context,
    ) {
        let send_reply = |resp: Value| {
            if reply_tx.send(resp).is_err() {
                // Control client timed out or disconnected before export completed.
            }
        };
        let prep = match self.prepare_rpc_export(&id, params) {
            Ok(p) => p,
            Err(err_resp) => {
                send_reply(err_resp);
                return;
            }
        };
        if self.loading.is_some() {
            send_reply(rpc_err_json(
                id,
                -32000,
                "Wait for point cloud load to finish before exporting",
            ));
            return;
        }
        if self.export_rx.is_some() {
            send_reply(rpc_err_json(id, -32000, "Export already in progress"));
            return;
        }

        let cloud = self.cloud_with_original_rgba();
        let qa = self.qa_queue.clone();
        let overlay = self.overlay_dxf.clone();
        let drafted = self.drafted_polylines.clone();
        let added_pts = self.added_points.clone();
        let reviews = self.feature_reviews.clone();
        let input_tiles = if self.tiles.records.len() > 1 {
            pcc_core::receipt_tile_inputs(&self.tiles.records)
        } else {
            Vec::new()
        };
        let gcp_summary = self.gcp.report.as_ref().map(|r| r.summary.clone());
        let source_unit = self.units.effective_source_unit();
        let target_export_unit = self.units.export_unit;
        let (status_tx, status_rx) = mpsc::channel();
        self.export_rx = Some(status_rx);
        self.status_msg = format!(
            "Exporting {} ({}) on background worker…",
            prep.out_path.display(),
            prep.fmt.as_str()
        );
        self.agent_toast = Some((format!("Exporting {}…", prep.fmt.as_str()), Instant::now()));
        let repaint_ctx = ctx.clone();

        std::thread::spawn(move || {
            let res = Self::execute_survey_export(
                prep.fmt,
                &prep.out_path,
                &cloud,
                &qa,
                overlay.as_ref(),
                &drafted,
                &added_pts,
                &reviews,
                prep.class_mask,
                prep.slice_bounds,
                prep.include_polyline_vertices,
                &input_tiles,
                gcp_summary.as_ref(),
                source_unit,
                target_export_unit,
                prep.bake_rgb,
            );
            let status_res = res
                .as_ref()
                .map(|(count, receipt_path, _)| {
                    format!(
                        "Exported {} ({} {}) + {}",
                        prep.out_path.display(),
                        count,
                        export_unit(prep.fmt),
                        receipt_path
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                    )
                })
                .map_err(Clone::clone);
            if status_tx.send(status_res).is_err() {
                // UI closed before background export finished.
            }
            let rpc_resp = build_rpc_export_response(id, prep.fmt, &prep.path_str, &res);
            if reply_tx.send(rpc_resp).is_err() {
                // Control client timed out or disconnected before export completed.
            }
            repaint_ctx.request_repaint();
        });
    }

    /// Synchronous fallback used when unit tests invoke `handle_control_rpc` directly.
    /// Live TCP control requests use `handle_rpc_export_survey_async` in `poll_control_requests`
    /// so the UI thread never blocks during export I/O.
    pub(crate) fn handle_rpc_export_survey(&mut self, id: Value, params: &Value) -> Option<Value> {
        let prep = match self.prepare_rpc_export(&id, params) {
            Ok(p) => p,
            Err(err_resp) => return Some(err_resp),
        };
        let input_tiles = if self.tiles.records.len() > 1 {
            pcc_core::receipt_tile_inputs(&self.tiles.records)
        } else {
            Vec::new()
        };
        let res = Self::execute_survey_export(
            prep.fmt,
            &prep.out_path,
            &self.cloud,
            &self.qa_queue,
            self.overlay_dxf.as_ref(),
            &self.drafted_polylines,
            &self.added_points,
            &self.feature_reviews,
            prep.class_mask,
            prep.slice_bounds,
            prep.include_polyline_vertices,
            &input_tiles,
            self.gcp.report.as_ref().map(|r| &r.summary),
            self.units.effective_source_unit(),
            self.units.export_unit,
            prep.bake_rgb,
        );
        if let Ok((count, ref receipt_path, _)) = res {
            self.exported_once = true;
            self.status_msg = format!(
                "Exported {} ({} {}) + {}",
                prep.path_str,
                count,
                export_unit(prep.fmt),
                receipt_path
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
            );
            self.agent_toast = Some((
                format!("Exported {} ({})", prep.fmt.as_str(), count),
                Instant::now(),
            ));
        }
        Some(build_rpc_export_response(
            id,
            prep.fmt,
            &prep.path_str,
            &res,
        ))
    }

    pub(crate) fn handle_rpc_save_workspace(&mut self, id: Value, params: &Value) -> Option<Value> {
        let Some(path_str) = params.get("path").and_then(|v| v.as_str()) else {
            return Some(rpc_err_json(
                id,
                -32602,
                "Invalid params: expected string 'path'",
            ));
        };
        if path_str.trim().is_empty() {
            return Some(rpc_err_json(
                id,
                -32602,
                "Invalid params: 'path' cannot be empty",
            ));
        }
        match self.save_workspace_to_path(Path::new(path_str)) {
            Ok(()) => {
                self.status_msg = format!("Saved workspace to {}", path_str);
                self.agent_toast = Some(("Saved workspace".into(), Instant::now()));
                Some(json!({
                    "jsonrpc": "2.0", "id": id,
                    "result": { "saved": true, "path": path_str }
                }))
            }
            Err(e) => Some(rpc_err_json(id, -32000, &e)),
        }
    }

    pub(crate) fn handle_rpc_load_workspace(&mut self, id: Value, params: &Value) -> Option<Value> {
        let Some(path_str) = params.get("path").and_then(|v| v.as_str()) else {
            return Some(rpc_err_json(
                id,
                -32602,
                "Invalid params: expected string 'path'",
            ));
        };
        if path_str.trim().is_empty() {
            return Some(rpc_err_json(
                id,
                -32602,
                "Invalid params: 'path' cannot be empty",
            ));
        }
        match self.load_workspace_from_path(Path::new(path_str)) {
            Ok(ws) => {
                self.status_msg = format!("Loaded workspace from {}", path_str);
                self.agent_toast = Some(("Loaded workspace".into(), Instant::now()));
                Some(json!({
                    "jsonrpc": "2.0", "id": id,
                    "result": {
                        "loaded": true,
                        "path": path_str,
                        "drafted_polylines": ws.drafted_polylines.len(),
                        "qa_flags": ws.qa_queue.flags.len(),
                    }
                }))
            }
            Err(e) => Some(rpc_err_json(id, -32000, &e)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;
    use pcc_core::{receipt_path_for_export, DxfDocument, PointCloud};

    fn tmp_out(name: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "pcc_rpc_export_{}_{}_{}",
            std::process::id(),
            nanos,
            name
        ))
    }

    #[test]
    fn rpc_export_survey_supports_all_formats_and_validates_inputs() {
        let mut app = test_app(false);
        app.cloud = PointCloud::demo_corridor();
        let mut ov = DxfDocument::default();
        ov.add_point("POLE", [100.0, 200.0, 10.0]).unwrap();
        ov.add_polyline(
            "PAD",
            vec![[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 5.0, 0.0]],
            true,
        )
        .unwrap();
        app.overlay_dxf = Some(ov);

        // Reject invalid format, empty path, and non-bool option.
        let bad_fmt = app
            .handle_control_rpc(
                json!(1),
                "pcc.export_survey",
                &json!({"format": "shapefile", "path": "/tmp/a.shp"}),
            )
            .unwrap();
        assert_eq!(bad_fmt["error"]["code"], -32602);

        let empty_path = app
            .handle_control_rpc(
                json!(2),
                "pcc.export_survey",
                &json!({"format": "laz", "path": "   "}),
            )
            .unwrap();
        assert_eq!(empty_path["error"]["code"], -32602);

        let bad_bool = app
            .handle_control_rpc(
                json!(3),
                "pcc.export_survey",
                &json!({"format": "csv_pnezd", "path": "/tmp/a.csv", "include_polyline_vertices": "yes"}),
            )
            .unwrap();
        assert_eq!(bad_bool["error"]["code"], -32602);

        // LAZ export with receipt check
        let laz_out = tmp_out("out.laz");
        let laz_resp = app
            .handle_control_rpc(
                json!(4),
                "pcc.export_survey",
                &json!({"format": "laz", "path": laz_out.to_string_lossy()}),
            )
            .unwrap();
        assert_eq!(laz_resp["result"]["exported"], true);
        assert!(laz_resp["result"].get("disclaimer").is_none());
        assert!(laz_resp["result"]["count"].as_u64().unwrap() > 0);
        let laz_rec = PathBuf::from(laz_resp["result"]["receipt_path"].as_str().unwrap());
        assert_eq!(laz_rec, receipt_path_for_export(&laz_out));
        assert!(Receipt::verify_file_for_dxf(&laz_rec, &laz_out).is_ok());

        // PNEZD CSV defaults to include_polyline_vertices = true (matching GUI export).
        let csv_out = tmp_out("out.csv");
        let csv_resp = app
            .handle_control_rpc(
                json!(5),
                "pcc.export_survey",
                &json!({
                    "format": "csv_pnezd",
                    "path": csv_out.to_string_lossy(),
                }),
            )
            .unwrap();
        assert_eq!(csv_resp["result"]["exported"], true);
        let default_csv_count = csv_resp["result"]["count"].as_u64().unwrap();
        assert!(default_csv_count >= 4);
        let csv_txt = std::fs::read_to_string(&csv_out).unwrap();
        assert!(csv_txt.starts_with("Point,Northing,Easting,Elevation,Description\n"));
        assert!(csv_txt
            .lines()
            .any(|l| l.contains(",PAD_P") && l.ends_with("_V1")));

        // Explicit include_polyline_vertices = false excludes polyline vertices.
        let csv_no_pl = tmp_out("out_no_pl.csv");
        let csv_no_pl_resp = app
            .handle_control_rpc(
                json!(51),
                "pcc.export_survey",
                &json!({
                    "format": "csv_pnezd",
                    "path": csv_no_pl.to_string_lossy(),
                    "include_polyline_vertices": false
                }),
            )
            .unwrap();
        assert_eq!(csv_no_pl_resp["result"]["exported"], true);
        assert!(csv_no_pl_resp["result"]["count"].as_u64().unwrap() < default_csv_count);
        let csv_no_pl_txt = std::fs::read_to_string(&csv_no_pl).unwrap();
        assert!(!csv_no_pl_txt.contains(",PAD_P"));

        // GeoJSON export
        let gj_out = tmp_out("out.geojson");
        let gj_resp = app
            .handle_control_rpc(
                json!(6),
                "pcc.export_survey",
                &json!({"format": "geojson", "path": gj_out.to_string_lossy()}),
            )
            .unwrap();
        assert_eq!(gj_resp["result"]["exported"], true);
        let gj_rec = PathBuf::from(gj_resp["result"]["receipt_path"].as_str().unwrap());
        assert_eq!(gj_rec, receipt_path_for_export(&gj_out));
        let gj_val: Value =
            serde_json::from_str(&std::fs::read_to_string(&gj_out).unwrap()).unwrap();
        assert_eq!(gj_val["type"], "FeatureCollection");

        let _ = std::fs::remove_file(&laz_out);
        let _ = std::fs::remove_file(&laz_rec);
        let _ = std::fs::remove_file(&csv_out);
        let _ = std::fs::remove_file(receipt_path_for_export(&csv_out));
        let _ = std::fs::remove_file(&csv_no_pl);
        let _ = std::fs::remove_file(receipt_path_for_export(&csv_no_pl));
        let _ = std::fs::remove_file(&gj_out);
        let _ = std::fs::remove_file(&gj_rec);
    }

    #[test]
    fn rpc_export_survey_rejects_mismatched_extension_and_control_chars() {
        let mut app = test_app(false);
        app.cloud = PointCloud::demo_corridor();

        for bad_path in [
            "/tmp/evil\n.laz",
            "/tmp/evil\r.laz",
            "/tmp/evil\0.laz",
            "/tmp/evil\t.csv",
        ] {
            let resp = app
                .handle_control_rpc(
                    json!(10),
                    "pcc.export_survey",
                    &json!({"format": "laz", "path": bad_path}),
                )
                .unwrap();
            assert_eq!(
                resp["error"]["code"], -32602,
                "should reject {:?}",
                bad_path
            );
        }

        for (fmt, bad_path) in [
            ("laz", "/tmp/out.csv"),
            ("las", "/tmp/out.laz"),
            ("csv_pnezd", "/tmp/out.txt"),
            ("csv_penzd", "/tmp/out.geojson"),
            ("geojson", "/tmp/out.csv"),
            ("dxf", "/tmp/out.laz"),
            ("laz", "/tmp/no_extension"),
        ] {
            let resp = app
                .handle_control_rpc(
                    json!(11),
                    "pcc.export_survey",
                    &json!({"format": fmt, "path": bad_path}),
                )
                .unwrap();
            assert_eq!(
                resp["error"]["code"], -32602,
                "format {} should reject {}",
                fmt, bad_path
            );
        }

        // Valid alternate extensions: .json for geojson, uppercase .LAZ for laz.
        let json_out = tmp_out("alt.json");
        let resp = app
            .handle_control_rpc(
                json!(12),
                "pcc.export_survey",
                &json!({"format": "geojson", "path": json_out.to_string_lossy()}),
            )
            .unwrap();
        assert_eq!(resp["result"]["exported"], true);
        let _ = std::fs::remove_file(&json_out);
        let _ = std::fs::remove_file(receipt_path_for_export(&json_out));
    }

    #[cfg(unix)]
    #[test]
    fn rpc_export_survey_rejects_symlinks() {
        use std::os::unix::fs::symlink;

        let dir = tmp_out("symlink_dir");
        std::fs::create_dir_all(&dir).unwrap();
        let real_file = dir.join("real.laz");
        std::fs::write(&real_file, b"untouched").unwrap();

        let mut app = test_app(false);
        app.cloud = PointCloud::demo_corridor();

        // 1. Symlink at target path
        let link_target = dir.join("link.laz");
        symlink(&real_file, &link_target).unwrap();
        let resp = app
            .handle_control_rpc(
                json!(20),
                "pcc.export_survey",
                &json!({"format": "laz", "path": link_target.to_string_lossy()}),
            )
            .unwrap();
        assert_eq!(resp["error"]["code"], -32602);
        assert_eq!(std::fs::read(&real_file).unwrap(), b"untouched");

        // 2. Symlink at companion receipt path
        let normal_out = dir.join("normal.laz");
        let link_rec = receipt_path_for_export(&normal_out);
        symlink(&real_file, &link_rec).unwrap();
        let resp = app
            .handle_control_rpc(
                json!(21),
                "pcc.export_survey",
                &json!({"format": "laz", "path": normal_out.to_string_lossy()}),
            )
            .unwrap();
        assert_eq!(resp["error"]["code"], -32602);
        assert!(!normal_out.exists());

        // 3. Symlink parent directory
        let real_sub = dir.join("real_sub");
        std::fs::create_dir_all(&real_sub).unwrap();
        let link_sub = dir.join("link_sub");
        symlink(&real_sub, &link_sub).unwrap();
        let under_link = link_sub.join("out.laz");
        let resp = app
            .handle_control_rpc(
                json!(22),
                "pcc.export_survey",
                &json!({"format": "laz", "path": under_link.to_string_lossy()}),
            )
            .unwrap();
        assert_eq!(resp["error"]["code"], -32602);
        assert!(!real_sub.join("out.laz").exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rpc_export_survey_async_replies_on_background_thread() {
        let mut app = test_app(false);
        app.cloud = PointCloud::demo_corridor();
        let out = tmp_out("async.laz");
        let (reply_tx, reply_rx) = mpsc::channel();
        let ctx = egui::Context::default();

        app.handle_rpc_export_survey_async(
            json!(99),
            &json!({"format": "laz", "path": out.to_string_lossy()}),
            reply_tx,
            &ctx,
        );
        assert!(app.export_rx.is_some());

        let resp = reply_rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .unwrap();
        assert_eq!(resp["id"], 99);
        assert_eq!(resp["result"]["exported"], true);
        let rec = PathBuf::from(resp["result"]["receipt_path"].as_str().unwrap());
        assert_eq!(rec, receipt_path_for_export(&out));
        assert!(Receipt::verify_file_for_dxf(&rec, &out).is_ok());

        // Wait briefly for status_tx delivery, then confirm poll_background_export clears state.
        for _ in 0..50 {
            app.poll_background_export();
            if app.export_rx.is_none() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(app.export_rx.is_none());
        assert!(app.exported_once);

        let _ = std::fs::remove_file(&out);
        let _ = std::fs::remove_file(&rec);
    }

    #[test]
    fn rpc_export_default_csv_matches_cli_default_and_masked_laz_receipt() {
        let mut app = test_app(false);
        app.cloud = PointCloud::demo_corridor();
        app.cloud.is_demo = false;
        app.qa_queue = pcc_core::QaQueue::default();

        // Same overlay as CLI E2E test: 1 point + 1 closed 3-vertex polyline => 4 CSV rows by default.
        let mut ov = DxfDocument::default();
        ov.add_point("POLE", [2_450_125.0, 1_980_655.0, 2_150.5])
            .unwrap();
        ov.add_polyline(
            "BLDG",
            vec![
                [2_450_123.0, 1_980_654.0, 2_150.0],
                [2_450_128.0, 1_980_654.0, 2_150.0],
                [2_450_128.0, 1_980_659.0, 2_150.0],
            ],
            true,
        )
        .unwrap();
        app.overlay_dxf = Some(ov);

        let csv_out = tmp_out("cli_parity.csv");
        let csv_resp = app
            .handle_control_rpc(
                json!(201),
                "pcc.export_survey",
                &json!({"format": "csv_pnezd", "path": csv_out.to_string_lossy()}),
            )
            .unwrap();
        assert_eq!(csv_resp["result"]["exported"], true);
        let ref_csv = tmp_out("ref_parity.csv");
        let expected_cli_default_rows = pcc_core::export_survey_csv(
            app.overlay_dxf.as_ref().unwrap(),
            &ref_csv,
            pcc_core::CsvCoordOrder::Pnezd,
            DEFAULT_INCLUDE_POLYLINE_VERTICES,
        )
        .unwrap();
        assert_eq!(expected_cli_default_rows, 4);
        assert_eq!(
            csv_resp["result"]["count"].as_u64(),
            Some(expected_cli_default_rows as u64)
        );
        let _ = std::fs::remove_file(&ref_csv);
        let _ = std::fs::remove_file(&csv_out);
        let _ = std::fs::remove_file(receipt_path_for_export(&csv_out));

        // Class-masked LAZ receipt must record actual exported count, not full cloud count.
        let full_count = app.cloud.points.len();
        app.class_mask = 1u32 << 2; // Ground only
        let laz_out = tmp_out("masked_rpc.laz");
        let laz_resp = app
            .handle_control_rpc(
                json!(202),
                "pcc.export_survey",
                &json!({"format": "laz", "path": laz_out.to_string_lossy(), "apply_class_mask": true}),
            )
            .unwrap();
        assert_eq!(laz_resp["result"]["exported"], true);
        let exported = laz_resp["result"]["count"].as_u64().unwrap() as usize;
        assert!(exported > 0 && exported < full_count);
        let rec_path = PathBuf::from(laz_resp["result"]["receipt_path"].as_str().unwrap());
        let rec = Receipt::verify_file_for_dxf(&rec_path, &laz_out).unwrap();
        assert_eq!(rec.exported_point_count, Some(exported));
        assert_eq!(rec.export_scope.as_deref(), Some("class_masked"));
        assert_eq!(rec.class_mask, Some(1u32 << 2));
        let _ = std::fs::remove_file(&laz_out);
        let _ = std::fs::remove_file(&rec_path);
    }

    #[test]
    fn rpc_export_survey_preserves_gcp_summary_in_receipt() {
        let mut app = test_app(false);
        app.cloud = PointCloud::demo_corridor();
        let o = app.cloud.origin_world;
        let dir = tmp_out("gcp_receipt_dir");
        std::fs::create_dir_all(&dir).unwrap();
        let csv_path = dir.join("checkshots.csv");
        std::fs::write(
            &csv_path,
            format!(
                "id,easting,northing,z,desc\nCS1,{},{},{},Center\n",
                o.x, o.y, o.z
            ),
        )
        .unwrap();
        let report = app
            .load_gcp_from_path(&csv_path, pcc_core::GcpCoordOrder::Auto, 2.0, 0.5)
            .expect("load gcp");

        let dxf_out = dir.join("with_gcp.dxf");
        let resp = app
            .handle_control_rpc(
                json!(301),
                "pcc.export_survey",
                &json!({"format": "dxf", "path": dxf_out.to_string_lossy()}),
            )
            .unwrap();
        assert_eq!(resp["result"]["exported"], true);
        let rec_path = PathBuf::from(resp["result"]["receipt_path"].as_str().unwrap());
        let rec = Receipt::verify_file_for_dxf(&rec_path, &dxf_out).unwrap();
        assert_eq!(rec.gcp_summary, Some(report.summary));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
