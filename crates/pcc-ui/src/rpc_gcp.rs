//! Desktop Control Protocol handler for `pcc.load_gcp`.

use crate::panels::gcp_panel::GCP_LOADING_BLOCK_MSG;
use crate::PccApp;
use pcc_core::{
    validate_gcp_params, GcpCoordOrder, DEFAULT_GCP_SEARCH_RADIUS, DEFAULT_GCP_TOLERANCE,
    GCP_ERR_EMPTY_PATH, GCP_ERR_INVALID_RADIUS, GCP_ERR_INVALID_TOLERANCE,
};
use serde_json::{json, Value};
use std::path::Path;
use std::time::Instant;

impl PccApp {
    pub(crate) fn handle_rpc_load_gcp(&mut self, id: Value, params: &Value) -> Option<Value> {
        let ok = |result: Value| {
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": result
            }))
        };
        let err = |code: i32, msg: &str| {
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": code, "message": msg }
            }))
        };

        if self.loading.is_some() {
            return err(-32000, GCP_LOADING_BLOCK_MSG);
        }

        let Some(path_str) = params.get("path").and_then(|v| v.as_str()) else {
            return err(-32602, "Invalid params: expected string 'path'");
        };
        if path_str.trim().is_empty() {
            return err(-32602, GCP_ERR_EMPTY_PATH);
        }

        let order = match params.get("order") {
            None | Some(Value::Null) => GcpCoordOrder::Auto,
            Some(Value::String(s)) => match GcpCoordOrder::parse_loose(s) {
                Ok(o) => o,
                Err(e) => return err(-32602, &e.to_string()),
            },
            Some(_) => return err(-32602, "Invalid order: expected string (auto|pnezd|penzd)"),
        };

        let search_radius = match params.get("search_radius") {
            None | Some(Value::Null) => DEFAULT_GCP_SEARCH_RADIUS,
            Some(v) => match v.as_f64() {
                Some(r) => r,
                None => return err(-32602, GCP_ERR_INVALID_RADIUS),
            },
        };

        let tolerance = match params.get("tolerance") {
            None | Some(Value::Null) => DEFAULT_GCP_TOLERANCE,
            Some(v) => match v.as_f64() {
                Some(t) => t,
                None => return err(-32602, GCP_ERR_INVALID_TOLERANCE),
            },
        };

        if let Err(e) = validate_gcp_params(search_radius, tolerance) {
            return err(-32602, &e.to_string());
        }

        match self.load_gcp_from_path(Path::new(path_str), order, search_radius, tolerance) {
            Ok(report) => {
                self.gcp.show_window = true;
                self.agent_toast = Some((
                    format!("Loaded {} GCP check-shots", report.summary.count),
                    Instant::now(),
                ));
                ok(json!({
                    "loaded": true,
                    "path": path_str,
                    "order": order.as_str(),
                    "search_radius": search_radius,
                    "tolerance": tolerance,
                    "summary": report.summary,
                    "residuals": report.residuals,
                }))
            }
            Err(msg) => err(-32602, &msg),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;
    use pcc_core::{GCP_ERR_CONTROL_CHARS, GCP_ERR_INPUT_EXT};

    #[test]
    fn rpc_load_gcp_validates_paths_and_computes_residuals() {
        let mut app = test_app(false);

        let bad_ext = app
            .handle_control_rpc(
                json!(1),
                "pcc.load_gcp",
                &json!({ "path": "/tmp/bad.json" }),
            )
            .unwrap();
        assert_eq!(bad_ext["error"]["code"], -32602);
        assert!(bad_ext["error"]["message"]
            .as_str()
            .unwrap()
            .contains(GCP_ERR_INPUT_EXT));

        let bad_ctrl = app
            .handle_control_rpc(
                json!(2),
                "pcc.load_gcp",
                &json!({ "path": "/tmp/bad\nfile.csv" }),
            )
            .unwrap();
        assert_eq!(bad_ctrl["error"]["code"], -32602);
        assert!(bad_ctrl["error"]["message"]
            .as_str()
            .unwrap()
            .contains(GCP_ERR_CONTROL_CHARS));

        let bad_radius = app
            .handle_control_rpc(
                json!(3),
                "pcc.load_gcp",
                &json!({ "path": "/tmp/ok.csv", "search_radius": -1.0 }),
            )
            .unwrap();
        assert_eq!(bad_radius["error"]["code"], -32602);
        assert!(bad_radius["error"]["message"]
            .as_str()
            .unwrap()
            .contains(GCP_ERR_INVALID_RADIUS));

        // Happy path against demo corridor origin.
        let o = app.cloud.origin_world;
        let dir = std::env::temp_dir().join(format!("pcc_rpc_gcp_ok_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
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

        let resp = app
            .handle_control_rpc(
                json!(4),
                "pcc.load_gcp",
                &json!({
                    "path": csv_path.display().to_string(),
                    "order": "auto",
                    "search_radius": 2.0,
                    "tolerance": 0.5
                }),
            )
            .unwrap();
        assert!(resp["error"].is_null(), "unexpected error: {}", resp);
        assert_eq!(resp["result"]["loaded"], true);
        assert!(resp["result"].get("disclaimer").is_none());
        assert_eq!(resp["result"]["summary"]["count"], 1);
        assert_eq!(resp["result"]["summary"]["class_mask"], u32::MAX);
        assert!((resp["result"]["summary"]["search_radius"].as_f64().unwrap() - 2.0).abs() < 1e-9);
        assert_eq!(
            resp["result"]["summary"]["source_file"],
            csv_path.display().to_string()
        );
        assert_eq!(
            resp["result"]["summary"]["source_sha256"]
                .as_str()
                .map(str::len),
            Some(64)
        );
        assert_eq!(resp["result"]["summary"]["coord_order"], "auto");
        assert!(app.gcp.show_window);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rpc_load_gcp_rejects_while_cloud_loading() {
        let mut app = test_app(false);
        let (_tx, rx) = std::sync::mpsc::channel();
        app.loading = Some(crate::loaders::InFlightLoad {
            started: Instant::now(),
            cancel: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            rx,
            expected_points: 0,
            streamed_points: Vec::new(),
            preview_staging: Vec::new(),
            received_header: false,
            lens_picked: false,
            copc_node_count: None,
        });

        let resp = app
            .handle_control_rpc(json!(7), "pcc.load_gcp", &json!({ "path": "/tmp/ok.csv" }))
            .unwrap();
        assert_eq!(resp["error"]["code"], -32000);
        assert!(resp["error"]["message"]
            .as_str()
            .unwrap()
            .contains(GCP_LOADING_BLOCK_MSG));

        app.open_gcp_csv_dialog_async();
        assert!(app.gcp.pick_csv_rx.is_none());
        assert_eq!(app.gcp.last_error.as_deref(), Some(GCP_LOADING_BLOCK_MSG));

        let direct =
            app.load_gcp_from_path(Path::new("/tmp/ok.csv"), GcpCoordOrder::Auto, 0.5, 0.05);
        assert_eq!(direct.unwrap_err(), GCP_LOADING_BLOCK_MSG);
    }

    #[test]
    fn rpc_load_gcp_rejects_radius_above_max() {
        let mut app = test_app(false);
        for bad in [
            0.0,
            0.01,
            pcc_core::MIN_GCP_SEARCH_RADIUS - 0.001,
            pcc_core::MAX_GCP_SEARCH_RADIUS + 0.01,
            1000.0,
        ] {
            let resp = app
                .handle_control_rpc(
                    json!(99),
                    "pcc.load_gcp",
                    &json!({ "path": "/tmp/ok.csv", "search_radius": bad }),
                )
                .unwrap();
            assert_eq!(resp["error"]["code"], -32602, "bad={bad}: {resp}");
            assert!(
                resp["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains(GCP_ERR_INVALID_RADIUS),
                "bad={bad}: {resp}"
            );
        }
    }
}
