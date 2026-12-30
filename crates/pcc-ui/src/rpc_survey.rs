//! Live JSON-RPC handlers for PointCloudCraft v1.2 Survey Engineering Layer features.

use crate::PccApp;
use pcc_core::{CsfParams, IcpParams};
use serde_json::{json, Value};
use std::path::PathBuf;

impl PccApp {
    pub(crate) fn handle_survey_rpc(
        &mut self,
        id: Value,
        method: &str,
        params: &Value,
    ) -> Option<Value> {
        let ok = |result: Value| crate::rpc_tiles::rpc_ok(&id, result);
        let err = |code: i32, msg: &str| crate::rpc_tiles::rpc_err(&id, code, msg);

        match method {
            "pcc.classify_ground" => {
                let mut cfg = CsfParams::default();
                if let Some(v) = params.get("cloth_resolution").and_then(|v| v.as_f64()) {
                    cfg.cloth_resolution = v;
                }
                if let Some(v) = params.get("rigidness").and_then(|v| v.as_u64()) {
                    cfg.rigidness = v.min(u8::MAX as u64) as u8;
                }
                if let Some(v) = params.get("class_threshold").and_then(|v| v.as_f64()) {
                    cfg.class_threshold = v;
                }
                if let Some(v) = params.get("max_iterations").and_then(|v| v.as_u64()) {
                    cfg.max_iterations = v as usize;
                }
                if let Some(v) = params.get("slope_smooth").and_then(|v| v.as_bool()) {
                    cfg.slope_smooth = v;
                }
                if let Some(v) = params.get("non_ground_class").and_then(|v| v.as_u64()) {
                    cfg.non_ground_class = v.min(u8::MAX as u64) as u8;
                }
                if let Some(v) = params
                    .get("preserve_existing_non_ground")
                    .and_then(|v| v.as_bool())
                {
                    cfg.preserve_existing_non_ground = v;
                }
                let use_slice = params
                    .get("use_slice")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                match self.run_ground_classify_csf(cfg, use_slice) {
                    Ok(res) => ok(serde_json::to_value(&res).unwrap_or_else(|_| json!({}))),
                    Err(e) => err(-32000, &e),
                }
            }
            "pcc.align" => {
                if params.get("apply_gcp_bias").and_then(|v| v.as_bool()) == Some(true) {
                    let Some(report) = &self.gcp.report else {
                        return err(-32000, "No GCP check-shots loaded to compute vertical bias");
                    };
                    if report.summary.matched == 0 {
                        return err(-32000, "No matched GCP check-shots available");
                    }
                    let corr = -report.summary.mean_dz;
                    return match self.apply_vertical_bias_action(corr) {
                        Ok(r) => ok(serde_json::to_value(&r).unwrap_or_else(|_| json!({}))),
                        Err(e) => err(-32000, &e),
                    };
                }
                if let Some(dz) = params.get("dz").and_then(|v| v.as_f64()) {
                    return match self.apply_vertical_bias_action(dz) {
                        Ok(r) => ok(serde_json::to_value(&r).unwrap_or_else(|_| json!({}))),
                        Err(e) => err(-32000, &e),
                    };
                }
                if let Some(csv) = params.get("correspondences").and_then(|v| v.as_str()) {
                    let allow_scale = params
                        .get("allow_scale")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    return match self
                        .apply_helmert_from_csv_action(&PathBuf::from(csv), allow_scale)
                    {
                        Ok(r) => ok(serde_json::to_value(&r).unwrap_or_else(|_| json!({}))),
                        Err(e) => err(-32000, &e),
                    };
                }
                if let Some(ref_path) = params.get("reference").and_then(|v| v.as_str()) {
                    let mut icp = IcpParams::default();
                    if let Some(v) = params.get("voxel_size").and_then(|v| v.as_f64()) {
                        icp.voxel_size = v;
                    }
                    if let Some(v) = params
                        .get("max_correspondence_dist")
                        .and_then(|v| v.as_f64())
                    {
                        icp.max_correspondence_dist = v;
                    }
                    if let Some(v) = params.get("max_iterations").and_then(|v| v.as_u64()) {
                        icp.max_iterations = v as usize;
                    }
                    return match self.apply_icp_align_sync(&PathBuf::from(ref_path), icp) {
                        Ok(r) => ok(serde_json::to_value(&r).unwrap_or_else(|_| json!({}))),
                        Err(e) => err(-32000, &e),
                    };
                }
                err(
                    -32602,
                    "Invalid params: provide one of apply_gcp_bias:true, dz, correspondences, or reference",
                )
            }
            _ => err(-32601, "Method not found"),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::test_app;
    use pcc_core::GcpCoordOrder;
    use serde_json::json;

    #[test]
    fn rpc_classify_ground_is_undoable_and_restores_exact_class_counts() {
        let mut app = test_app(false);
        let before_counts = app.class_counts;
        let resp = app
            .handle_control_rpc(
                json!(1),
                "pcc.classify_ground",
                &json!({
                    "cloth_resolution": 1.5,
                    "rigidness": 2,
                    "class_threshold": 0.4,
                    "max_iterations": 120
                }),
            )
            .unwrap();
        assert!(resp["error"].is_null(), "unexpected error: {resp}");
        assert!(resp["result"]["ground_count"].as_u64().unwrap() > 1_000);
        assert!(app.cloud.has_classifications);
        assert_ne!(app.class_counts, before_counts);

        app.undo();
        app.class_counts = crate::viewport::compute_class_counts(&app.cloud.points);
        assert_eq!(app.class_counts, before_counts);
    }

    #[test]
    fn rpc_align_dz_and_apply_gcp_bias_update_rmse_and_registration_provenance() {
        let mut app = test_app(false);
        let orig_z = app.cloud.origin_world.z;
        let r1 = app
            .handle_control_rpc(json!(1), "pcc.align", &json!({ "dz": 0.25 }))
            .unwrap();
        assert!(r1["error"].is_null(), "unexpected error: {r1}");
        assert!((app.cloud.origin_world.z - (orig_z + 0.25)).abs() < 1e-9);
        assert_eq!(
            app.cloud.registration.as_ref().unwrap().method,
            "vertical_datum_shift"
        );

        let pt = app.cloud.points[0];
        let o = app.cloud.origin_world;
        let dir = std::env::temp_dir().join(format!("pcc_rpc_align_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let csv = dir.join("gcp.csv");
        std::fs::write(
            &csv,
            format!(
                "id,easting,northing,z,desc\nP1,{:.6},{:.6},{:.6},BM\n",
                o.x + pt.pos[0] as f64,
                o.y + pt.pos[1] as f64,
                o.z + pt.pos[2] as f64 - 0.18,
            ),
        )
        .unwrap();
        app.load_gcp_from_path(&csv, GcpCoordOrder::Auto, 0.5, 0.05)
            .unwrap();
        let before_rmse = app.gcp.report.as_ref().unwrap().summary.rmse_z;
        assert!(before_rmse > 0.05);

        let r2 = app
            .handle_control_rpc(json!(2), "pcc.align", &json!({ "apply_gcp_bias": true }))
            .unwrap();
        assert!(r2["error"].is_null(), "unexpected error: {r2}");
        let after_rmse = app.gcp.report.as_ref().unwrap().summary.rmse_z;
        assert!(
            after_rmse < 1e-6,
            "expected after_rmse < 1e-6, got {after_rmse}"
        );
        assert_eq!(r2["result"]["provenance"]["method"], "vertical_datum_shift");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
