use crate::PccApp;
use pcc_core::SurveyExportFormat;
use serde_json::{json, Value};
use std::time::Instant;

impl PccApp {
    pub(crate) fn handle_rpc_export_survey(&mut self, id: Value, params: &Value) -> Option<Value> {
        let err = |code: i32, msg: &str| {
            Some(json!({
                "jsonrpc": "2.0", "id": id,
                "error": { "code": code, "message": msg }
            }))
        };
        let Some(fmt_raw) = params.get("format").and_then(|v| v.as_str()) else {
            return err(
                -32602,
                "Invalid params: expected string 'format' (dxf|laz|las|csv_pnezd|csv_penzd|geojson)",
            );
        };
        let Some(fmt) = SurveyExportFormat::from_str_loose(fmt_raw) else {
            return err(
                -32602,
                "Invalid format (expected dxf|laz|las|csv_pnezd|csv_penzd|geojson)",
            );
        };
        let Some(path_str) = params.get("path").and_then(|v| v.as_str()) else {
            return err(-32602, "Invalid params: expected string 'path'");
        };
        if path_str.trim().is_empty() {
            return err(-32602, "Invalid params: 'path' cannot be empty");
        }
        let parse_opt_bool = |key: &str, default: bool| -> Result<bool, String> {
            match params.get(key) {
                None | Some(Value::Null) => Ok(default),
                Some(Value::Bool(b)) => Ok(*b),
                Some(_) => Err(format!("Invalid params: '{}' must be a boolean", key)),
            }
        };
        let apply_slice = match parse_opt_bool("apply_slice", self.slice.enabled) {
            Ok(b) => b,
            Err(e) => return err(-32602, &e),
        };
        let apply_class_mask = match parse_opt_bool("apply_class_mask", true) {
            Ok(b) => b,
            Err(e) => return err(-32602, &e),
        };
        let include_polyline_vertices = match parse_opt_bool("include_polyline_vertices", false) {
            Ok(b) => b,
            Err(e) => return err(-32602, &e),
        };
        let class_mask = if apply_class_mask {
            self.class_mask
        } else {
            u32::MAX
        };
        let slice_bounds =
            (apply_slice && self.slice.enabled).then_some((self.slice.min, self.slice.max));
        let out_path = std::path::Path::new(path_str);
        match Self::execute_survey_export(
            fmt,
            out_path,
            &self.cloud,
            &self.qa_queue,
            self.overlay_dxf.as_ref(),
            &self.drafted_polylines,
            &self.added_points,
            &self.feature_reviews,
            class_mask,
            slice_bounds,
            include_polyline_vertices,
        ) {
            Ok((count, receipt_path, receipt)) => {
                self.exported_once = true;
                self.status_msg = format!(
                    "Exported {} ({}, {} items) + receipt.json",
                    path_str,
                    fmt.as_str(),
                    count
                );
                self.agent_toast = Some((
                    format!("Exported {} ({})", fmt.as_str(), count),
                    Instant::now(),
                ));
                Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "exported": true,
                        "format": fmt.as_str(),
                        "path": path_str,
                        "receipt_path": receipt_path.display().to_string(),
                        "output_sha256": receipt.output_sha256,
                        "count": count,
                        "disclaimer": "Drafting aid for licensed PLS review — not a sealed survey."
                    }
                }))
            }
            Err(e) => err(-32000, &e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;
    use pcc_core::{DxfDocument, PointCloud, Receipt};
    use std::path::PathBuf;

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
        assert!(laz_resp["result"]["count"].as_u64().unwrap() > 0);
        let laz_rec = PathBuf::from(laz_resp["result"]["receipt_path"].as_str().unwrap());
        assert!(Receipt::verify_file_for_dxf(&laz_rec, &laz_out).is_ok());

        // PNEZD CSV with polyline vertices
        let csv_out = tmp_out("out.csv");
        let csv_resp = app
            .handle_control_rpc(
                json!(5),
                "pcc.export_survey",
                &json!({
                    "format": "csv_pnezd",
                    "path": csv_out.to_string_lossy(),
                    "include_polyline_vertices": true
                }),
            )
            .unwrap();
        assert_eq!(csv_resp["result"]["exported"], true);
        assert!(csv_resp["result"]["count"].as_u64().unwrap() >= 4);
        let csv_txt = std::fs::read_to_string(&csv_out).unwrap();
        assert!(csv_txt.starts_with("Point,Northing,Easting,Elevation,Description\n"));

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
        let gj_val: Value =
            serde_json::from_str(&std::fs::read_to_string(&gj_out).unwrap()).unwrap();
        assert_eq!(gj_val["type"], "FeatureCollection");

        let _ = std::fs::remove_file(&laz_out);
        let _ = std::fs::remove_file(&laz_rec);
        let _ = std::fs::remove_file(&csv_out);
        let _ = std::fs::remove_file(csv_out.with_extension("receipt.json"));
        let _ = std::fs::remove_file(&gj_out);
        let _ = std::fs::remove_file(gj_out.with_extension("receipt.json"));
    }
}
