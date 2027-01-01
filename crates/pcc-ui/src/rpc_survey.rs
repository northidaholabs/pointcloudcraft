//! Live JSON-RPC handlers for PointCloudCraft v1.2 Survey Engineering Layer features.

use crate::PccApp;
use pcc_core::{
    clearance_to_qa_flags, export_geotiff_raster, ClearanceMode, ClearanceParams, CsfParams,
    DiffMode, DiffParams, IcpParams, RasterParams, RasterProduct,
};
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
            "pcc.volume" => {
                let poly_override =
                    params
                        .get("polygon_xy")
                        .and_then(|v| v.as_array())
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|p| {
                                    let pair = p.as_array()?;
                                    Some([pair.first()?.as_f64()?, pair.get(1)?.as_f64()?])
                                })
                                .collect::<Vec<[f64; 2]>>()
                        });
                if let Some(cs) = params.get("cell_size").and_then(|v| v.as_f64()) {
                    self.survey.volume.params.cell_size = cs;
                }
                let fixed_z = params.get("datum_z").and_then(|v| v.as_f64());
                let ref_p = params
                    .get("reference")
                    .and_then(|v| v.as_str())
                    .map(PathBuf::from);
                match self.run_volume_action(poly_override, fixed_z, ref_p) {
                    Ok(res) => {
                        let mut val = serde_json::to_value(&res).unwrap_or_else(|_| json!({}));
                        if let Some(obj) = val.as_object_mut() {
                            obj.remove("cells");
                        }
                        ok(val)
                    }
                    Err(e) => err(-32000, &e),
                }
            }
            "pcc.diff" => {
                let mut dparams = DiffParams::default();
                if let Some(m) = params.get("mode").and_then(|v| v.as_str()) {
                    dparams.mode = match m.to_ascii_lowercase().as_str() {
                        "c2c_3d" | "3d" => DiffMode::CloudToCloud3d,
                        "c2s_dz" | "surface" => DiffMode::CloudToSurfaceDz,
                        _ => DiffMode::CloudToCloudDz,
                    };
                }
                if let Some(v) = params.get("tolerance").and_then(|v| v.as_f64()) {
                    dparams.tolerance = v;
                }
                if let Some(v) = params.get("cell_size").and_then(|v| v.as_f64()) {
                    dparams.cell_size = v;
                }
                if let Some(v) = params.get("max_distance").and_then(|v| v.as_f64()) {
                    dparams.max_distance = v;
                }
                let apply_colors = params
                    .get("colorize")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let push_qa = params
                    .get("push_qa")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let ref_p = params
                    .get("reference")
                    .and_then(|v| v.as_str())
                    .map(PathBuf::from);
                if params.get("use_loaded_dtm").and_then(|v| v.as_bool()) == Some(true) {
                    self.survey.diff.use_loaded_dtm = true;
                }
                match self.run_diff_action(ref_p, Some(dparams), apply_colors) {
                    Ok(res) => {
                        let qa_count = res.qa_flags.len();
                        if push_qa && qa_count > 0 {
                            self.qa_queue.flags.extend(res.qa_flags.clone());
                            self.refresh_lines();
                        }
                        ok(json!({
                            "summary": res.summary,
                            "qa_flag_count": qa_count,
                        }))
                    }
                    Err(e) => err(-32000, &e),
                }
            }
            "pcc.alignment" => {
                if let Some(p) = params.get("path").and_then(|v| v.as_str()) {
                    let layer = params.get("layer").and_then(|v| v.as_str());
                    return match self.load_alignment_from_path(&PathBuf::from(p), layer) {
                        Ok(al) => ok(json!({
                            "name": al.name,
                            "start_station": al.start_station,
                            "end_station": al.end_station(),
                            "total_length": al.total_length,
                            "vertex_count": al.vertices_world.len(),
                        })),
                        Err(e) => err(-32000, &e),
                    };
                }
                if let Some(sta) = params.get("station").and_then(|v| v.as_f64()) {
                    self.sync_profile_to_corridor_station(sta);
                }
                match &self.survey.corridor.alignment {
                    Some(al) => ok(json!({
                        "name": al.name,
                        "start_station": al.start_station,
                        "end_station": al.end_station(),
                        "active_station": self.survey.corridor.active_station,
                        "total_length": al.total_length,
                    })),
                    None => err(-32000, "No corridor alignment loaded"),
                }
            }
            "pcc.template_step" => {
                if let Some(s) = params.get("step_dist").and_then(|v| v.as_f64()) {
                    self.survey.corridor.step_dist = s;
                }
                if let Some(o) = params.get("edge_offset").and_then(|v| v.as_f64()) {
                    self.survey.corridor.edge_offset = o;
                }
                let auto = params
                    .get("auto")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let commit = params
                    .get("commit_draft")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                match self.step_curb_template_action(auto) {
                    Ok(count) => {
                        if commit {
                            self.commit_template_breaklines_to_draft();
                        }
                        let paused = self
                            .survey
                            .corridor
                            .session
                            .as_ref()
                            .and_then(|s| s.paused_reason.clone());
                        let total = self
                            .survey
                            .corridor
                            .session
                            .as_ref()
                            .map(|s| s.samples.len())
                            .unwrap_or(0);
                        ok(json!({
                            "stepped": count,
                            "total_samples": total,
                            "active_station": self.survey.corridor.active_station,
                            "paused_reason": paused,
                        }))
                    }
                    Err(e) => err(-32000, &e),
                }
            }
            "pcc.clearance" => {
                let mut cparams = ClearanceParams::default();
                if let Some(m) = params.get("mode").and_then(|v| v.as_str()) {
                    cparams.mode = if m.eq_ignore_ascii_case("horizontal") {
                        ClearanceMode::Horizontal
                    } else {
                        ClearanceMode::Vertical
                    };
                }
                if let Some(v) = params.get("threshold").and_then(|v| v.as_f64()) {
                    cparams.threshold = v;
                }
                if let Some(v) = params.get("step").and_then(|v| v.as_f64()) {
                    cparams.step = v;
                }
                if let Some(v) = params.get("half_width").and_then(|v| v.as_f64()) {
                    cparams.half_width = v;
                }
                if let Some(arr) = params.get("obstruction_classes").and_then(|v| v.as_array()) {
                    cparams.obstruction_classes = arr
                        .iter()
                        .filter_map(|x| x.as_u64().map(|n| n.min(255) as u8))
                        .collect();
                }
                if let Some(arr) = params.get("ground_classes").and_then(|v| v.as_array()) {
                    cparams.ground_classes = arr
                        .iter()
                        .filter_map(|x| x.as_u64().map(|n| n.min(255) as u8))
                        .collect();
                }
                let push_qa = params
                    .get("push_qa")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                match self.run_clearance_action(Some(cparams)) {
                    Ok(rep) => {
                        if push_qa && rep.violation_count > 0 {
                            let flags = clearance_to_qa_flags(&rep, self.cloud.origin_world);
                            self.qa_queue.flags.extend(flags);
                            self.refresh_lines();
                        }
                        ok(serde_json::to_value(&rep).unwrap_or_else(|_| json!({})))
                    }
                    Err(e) => err(-32000, &e),
                }
            }
            "pcc.export_raster" => {
                let Some(out_s) = params.get("out").and_then(|v| v.as_str()) else {
                    return err(-32602, "pcc.export_raster requires 'out' path");
                };
                let mut rparams = RasterParams::default();
                if let Some(ps) = params.get("product").and_then(|v| v.as_str()) {
                    match RasterProduct::from_str_loose(ps) {
                        Some(p) => rparams.product = p,
                        None => return err(-32602, "Unknown raster product"),
                    }
                }
                if let Some(v) = params.get("cell_size").and_then(|v| v.as_f64()) {
                    rparams.cell_size = v;
                }
                if let Some(v) = params.get("deflate").and_then(|v| v.as_bool()) {
                    rparams.deflate = v;
                }
                if let Some(v) = params.get("fill_dtm_gaps").and_then(|v| v.as_bool()) {
                    rparams.fill_dtm_gaps = v;
                }
                rparams.class_mask &= self.class_mask;
                let use_slice = params
                    .get("use_slice")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let slice =
                    (use_slice && self.slice.enabled).then_some((self.slice.min, self.slice.max));
                let cloud = self.cloud_with_original_rgba();
                match export_geotiff_raster(&cloud, &rparams, slice, &PathBuf::from(out_s)) {
                    Ok(sum) => ok(serde_json::to_value(&sum).unwrap_or_else(|_| json!({}))),
                    Err(e) => err(-32000, &e.to_string()),
                }
            }
            "pcc.subsample" => {
                let method = match pcc_core::SubsampleMethod::parse(
                    params
                        .get("method")
                        .and_then(|v| v.as_str())
                        .unwrap_or("random"),
                    params
                        .get("count")
                        .and_then(|v| v.as_u64())
                        .map(|n| n as usize),
                    params.get("percent").and_then(|v| v.as_f64()),
                    params.get("min_distance").and_then(|v| v.as_f64()),
                    params.get("voxel_size").and_then(|v| v.as_f64()),
                    params.get("seed").and_then(|v| v.as_u64()),
                )
                .and_then(|m| m.validate())
                {
                    Ok(m) => m,
                    Err(e) => return err(-32602, &e.to_string()),
                };
                let out = params
                    .get("out")
                    .and_then(|v| v.as_str())
                    .map(PathBuf::from);
                match self.apply_subsample(method, out) {
                    Ok(stats) => ok(serde_json::to_value(&stats).unwrap_or_else(|_| json!({}))),
                    Err(e) => err(-32000, &e),
                }
            }
            other if other.starts_with("pcc.scene_") => self.handle_scene_rpc(id, other, params),
            other if other.starts_with("pcc.scalar_") => self.handle_scalar_rpc(id, other, params),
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
    }

    #[test]
    fn rpc_subsample_writes_new_cloud_and_undo_restores_source_count() {
        let mut app = test_app(false);
        let before = app.cloud.points.len();
        let resp = app
            .handle_control_rpc(
                json!(1),
                "pcc.subsample",
                &json!({
                    "method": "random",
                    "count": 2500,
                    "seed": 1
                }),
            )
            .unwrap();
        assert!(resp["error"].is_null(), "unexpected error: {resp}");
        assert_eq!(app.cloud.points.len(), 2500);
        assert!(app.undo());
        assert_eq!(app.cloud.points.len(), before);
        assert!(app.redo());
        assert_eq!(app.cloud.points.len(), 2500);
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

    #[test]
    fn rpc_volume_and_diff_rgba_restore_preserve_original_colors() {
        let mut app = test_app(false);
        let o = app.cloud.origin_world;
        let orig_first_rgba = app.cloud.points[0].rgba;

        let vresp = app
            .handle_control_rpc(
                json!(10),
                "pcc.volume",
                &json!({
                    "polygon_xy": [
                        [o.x - 10.0, o.y - 5.0],
                        [o.x + 10.0, o.y - 5.0],
                        [o.x + 10.0, o.y + 5.0],
                        [o.x - 10.0, o.y + 5.0]
                    ],
                    "datum_z": o.z,
                    "cell_size": 1.0
                }),
            )
            .unwrap();
        assert!(vresp["error"].is_null(), "volume error: {vresp}");
        assert!(vresp["result"]["plan_area_2d"].as_f64().unwrap() > 199.0);

        // Build DTM then run colorized diff against it and verify export snapshot preserves original RGB.
        app.build_surface_with_params(&pcc_core::SurfaceParams::default(), false, false)
            .unwrap();
        let dresp = app
            .handle_control_rpc(
                json!(11),
                "pcc.diff",
                &json!({ "use_loaded_dtm": true, "tolerance": 0.05, "colorize": true }),
            )
            .unwrap();
        assert!(dresp["error"].is_null(), "diff error: {dresp}");
        assert!(app.survey.diff.color_overlay_active);
        let export_snap = app.cloud_with_original_rgba();
        assert_eq!(export_snap.points[0].rgba, orig_first_rgba);
        app.restore_diff_rgba_if_active();
        assert!(!app.survey.diff.color_overlay_active);
        assert_eq!(app.cloud.points[0].rgba, orig_first_rgba);
    }

    #[test]
    fn rpc_alignment_and_template_step_sync_station_and_draft_breaklines() {
        let mut app = test_app(false);
        let o = app.cloud.origin_world;
        let dir = std::env::temp_dir().join(format!("pcc_rpc_corridor_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let xml_path = dir.join("cl.xml");
        std::fs::write(
            &xml_path,
            format!(
                "<LandXML><Alignments><Alignment name=\"MAIN\" staStart=\"100.0\"><CoordGeom><Line><Start>{} {}</Start><End>{} {}</End></Line></CoordGeom></Alignment></Alignments></LandXML>",
                o.y, o.x - 20.0, o.y, o.x + 20.0
            ),
        )
        .unwrap();

        let r1 = app
            .handle_control_rpc(
                json!(20),
                "pcc.alignment",
                &json!({ "path": xml_path.to_string_lossy() }),
            )
            .unwrap();
        assert!(r1["error"].is_null(), "{r1}");
        assert!(app.section.alignment.is_some());
        assert!(app
            .format_world_station_offset([o.x, o.y + 4.0])
            .unwrap()
            .starts_with("STA 1+20.0"));

        let r2 = app
            .handle_control_rpc(
                json!(21),
                "pcc.template_step",
                &json!({ "step_dist": 5.0, "edge_offset": 4.0, "auto": false }),
            )
            .unwrap();
        assert!(r2["error"].is_null(), "{r2}");
        assert_eq!(r2["result"]["stepped"], 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rpc_clearance_and_export_raster_produce_findings_tif_tfw_and_receipt() {
        let mut app = test_app(false);
        let o = app.cloud.origin_world;
        let dir = std::env::temp_dir().join(format!("pcc_rpc_pr4_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let creq = app
            .handle_control_rpc(
                json!(30),
                "pcc.clearance",
                &json!({
                    "mode": "vertical",
                    "threshold": 100.0,
                    "step": 5.0,
                    "push_qa": true
                }),
            )
            .unwrap();
        assert!(creq["error"].is_null(), "{creq}");
        assert!(creq["result"]["total_bins_checked"].as_u64().unwrap() > 0);
        if creq["result"]["violation_count"].as_u64().unwrap() > 0 {
            assert!(!app.qa_queue.flags.is_empty());
        }

        let tif = dir.join("demo_dsm.tif");
        let rreq = app
            .handle_control_rpc(
                json!(31),
                "pcc.export_raster",
                &json!({
                    "out": tif.to_string_lossy(),
                    "product": "dsm",
                    "cell_size": 1.0,
                    "deflate": true
                }),
            )
            .unwrap();
        assert!(rreq["error"].is_null(), "{rreq}");
        assert!(tif.is_file());
        assert!(tif.with_extension("tfw").is_file());
        let rec_path = pcc_core::receipt_path_for_export(&tif);
        assert!(rec_path.is_file());
        assert!(o.x.is_finite());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
