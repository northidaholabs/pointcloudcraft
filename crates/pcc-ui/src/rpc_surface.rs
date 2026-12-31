use crate::PccApp;
use pcc_core::{
    validate_surface_output_path, write_contours_dxf, write_landxml_1_2, SurfaceParams,
    SURFACE_ERR_INVALID_CELL_SIZE, SURFACE_ERR_INVALID_CONTOUR_INTERVAL,
    SURFACE_ERR_INVALID_MAJOR_EVERY, SURFACE_ERR_INVALID_PERCENTILE,
};
use serde_json::{json, Value};

impl PccApp {
    pub(crate) fn handle_rpc_build_surface(&mut self, id: Value, params: &Value) -> Option<Value> {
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

        let cell_size = match params.get("cell_size") {
            None | Some(Value::Null) => 1.0,
            Some(v) => match v.as_f64() {
                Some(n) if n.is_finite() && n > 0.0 => n,
                _ => return err(-32602, SURFACE_ERR_INVALID_CELL_SIZE),
            },
        };
        let contour_interval = match params.get("contour_interval") {
            None | Some(Value::Null) => 0.5,
            Some(v) => match v.as_f64() {
                Some(n) if n.is_finite() && n > 0.0 => n,
                _ => return err(-32602, SURFACE_ERR_INVALID_CONTOUR_INTERVAL),
            },
        };
        let low_percentile = match params.get("low_percentile") {
            None | Some(Value::Null) => 0.10_f32,
            Some(v) => match v.as_f64() {
                Some(n) if n.is_finite() && (0.0..=1.0).contains(&n) => n as f32,
                _ => return err(-32602, SURFACE_ERR_INVALID_PERCENTILE),
            },
        };
        let major_every = match params.get("major_every") {
            None | Some(Value::Null) => 5_usize,
            Some(v) => match v.as_u64() {
                Some(n) if n >= 1 => n as usize,
                _ => return err(-32602, SURFACE_ERR_INVALID_MAJOR_EVERY),
            },
        };
        let ground_only = match params.get("ground_only") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => return err(-32602, "Invalid params: 'ground_only' must be a boolean"),
        };
        let use_slice = match params.get("use_slice") {
            None | Some(Value::Null) => true,
            Some(Value::Bool(b)) => *b,
            Some(_) => return err(-32602, "Invalid params: 'use_slice' must be a boolean"),
        };
        let show_overlay = match params.get("show_overlay") {
            None | Some(Value::Null) => true,
            Some(Value::Bool(b)) => *b,
            Some(_) => return err(-32602, "Invalid params: 'show_overlay' must be a boolean"),
        };

        let out_landxml = match params.get("out_landxml") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => match validate_surface_output_path(s, "xml") {
                Ok(p) => Some(p),
                Err(e) => return err(-32602, &e.to_string()),
            },
            Some(_) => return err(-32602, "Invalid params: 'out_landxml' must be a string"),
        };
        let out_dxf = match params.get("out_dxf") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => match validate_surface_output_path(s, "dxf") {
                Ok(p) => Some(p),
                Err(e) => return err(-32602, &e.to_string()),
            },
            Some(_) => return err(-32602, "Invalid params: 'out_dxf' must be a string"),
        };

        let surface_params = SurfaceParams {
            cell_size,
            low_percentile,
            ground_classes: if ground_only { vec![2] } else { Vec::new() },
            class_mask: self.class_mask,
            contour_interval,
            major_every,
        };

        let surface = match self.compute_surface(&surface_params, use_slice) {
            Ok(s) => s,
            Err(e) => return err(-32602, &e.to_string()),
        };

        // Pre-validate contours deliverable before writing LandXML so we never emit a
        // partial LandXML when DXF export is guaranteed to fail due to empty contours.
        if out_dxf.is_some() {
            if let Err(e) = surface.to_contours_dxf() {
                return err(-32000, &e.to_string());
            }
        }

        let mut written_xml = None;
        if let Some(path) = out_landxml {
            if let Err(e) = write_landxml_1_2(&surface, &self.cloud.crs, &path) {
                return err(-32000, &e.to_string());
            }
            written_xml = Some(path.display().to_string());
        }
        let mut written_dxf = None;
        if let Some(path) = out_dxf {
            if let Err(e) = write_contours_dxf(&surface, &path) {
                let mut err_obj = json!({
                    "code": -32000,
                    "message": e.to_string(),
                });
                if let Some(xml_path) = written_xml {
                    err_obj["message"] = json!(format!("{} (landxml_written: {})", e, xml_path));
                    err_obj["data"] = json!({ "landxml_written": xml_path });
                }
                return Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": err_obj,
                }));
            }
            written_dxf = Some(path.display().to_string());
        }

        let summary = surface.summary();
        self.surface.cell_size = cell_size;
        self.surface.contour_interval = contour_interval;
        self.surface.major_every = major_every;
        self.surface.ground_only = ground_only;
        self.commit_built_surface(surface, show_overlay);

        ok(json!({
            "origin_world": summary.origin_world,
            "node_count": summary.node_count,
            "face_count": summary.face_count,
            "contour_count": summary.contour_count,
            "major_contour_count": summary.major_contour_count,
            "minor_contour_count": summary.minor_contour_count,
            "z_min": summary.z_min,
            "z_max": summary.z_max,
            "show_overlay": self.surface.show_overlay,
            "out_landxml": written_xml,
            "out_dxf": written_dxf,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;
    use pcc_core::SURFACE_ERR_INVALID_OUT_PATH;

    #[test]
    fn rpc_build_surface_happy_path_and_exports_landxml_and_dxf() {
        let mut app = test_app(false);
        let dir = std::env::temp_dir().join(format!("pcc_rpc_surface_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let xml_path = dir.join("dtm.xml");
        let dxf_path = dir.join("contours.dxf");

        let resp = app
            .handle_control_rpc(
                json!(1),
                "pcc.build_surface",
                &json!({
                    "cell_size": 2.0,
                    "contour_interval": 0.5,
                    "ground_only": false,
                    "out_landxml": xml_path.display().to_string(),
                    "out_dxf": dxf_path.display().to_string(),
                }),
            )
            .unwrap();
        assert!(resp.get("error").is_none(), "unexpected error: {}", resp);
        let res = &resp["result"];
        assert!(res.get("disclaimer").is_none());
        assert!(res["node_count"].as_u64().unwrap() > 0);
        assert!(res["face_count"].as_u64().unwrap() > 0);
        assert!(res["contour_count"].as_u64().unwrap() > 0);
        assert!(app.surface.surface.is_some());
        assert!(app.surface.show_overlay);
        assert!(xml_path.is_file());
        assert!(dxf_path.is_file());
        let xml = std::fs::read_to_string(&xml_path).unwrap();
        let dxf = std::fs::read_to_string(&dxf_path).unwrap();
        assert!(!xml.to_ascii_lowercase().contains("sealed survey"));
        assert!(!dxf.to_ascii_lowercase().contains("sealed survey"));
        assert!(!xml.to_ascii_lowercase().contains("drafting aid"));
        assert!(!dxf.to_ascii_lowercase().contains("drafting aid"));

        drop(std::fs::remove_dir_all(&dir));
    }

    #[test]
    fn rpc_build_surface_rejects_bad_params_and_paths() {
        let mut app = test_app(false);

        let bad_cell = app
            .handle_control_rpc(
                json!(2),
                "pcc.build_surface",
                &json!({ "cell_size": 0.0, "contour_interval": 0.5 }),
            )
            .unwrap();
        assert_eq!(bad_cell["error"]["message"], SURFACE_ERR_INVALID_CELL_SIZE);

        let bad_int = app
            .handle_control_rpc(
                json!(3),
                "pcc.build_surface",
                &json!({ "cell_size": 1.0, "contour_interval": 0.0 }),
            )
            .unwrap();
        assert_eq!(
            bad_int["error"]["message"],
            SURFACE_ERR_INVALID_CONTOUR_INTERVAL
        );

        let bad_ext = app
            .handle_control_rpc(
                json!(4),
                "pcc.build_surface",
                &json!({ "cell_size": 1.0, "contour_interval": 0.5, "out_landxml": "/tmp/bad.txt" }),
            )
            .unwrap();
        assert!(bad_ext["error"]["message"]
            .as_str()
            .unwrap()
            .contains(SURFACE_ERR_INVALID_OUT_PATH));

        let ctrl_path = app
            .handle_control_rpc(
                json!(5),
                "pcc.build_surface",
                &json!({ "cell_size": 1.0, "contour_interval": 0.5, "out_dxf": "/tmp/bad\nname.dxf" }),
            )
            .unwrap();
        assert!(ctrl_path["error"]["message"]
            .as_str()
            .unwrap()
            .contains(SURFACE_ERR_INVALID_OUT_PATH));
    }

    #[test]
    fn rpc_build_surface_excludes_hidden_class_7_low_noise() {
        let mut app = test_app(false);
        let mut pts = (*app.cloud.points).clone();
        let base_z = app.cloud.bounds.min_local[2];
        let ox = app.cloud.bounds.min_local[0];
        let oy = app.cloud.bounds.min_local[1];
        for i in 0..4 {
            pts.push(pcc_core::CloudPointGpu::new(
                [ox + i as f32, oy + i as f32, base_z - 5.0],
                0.5,
                [255, 0, 0, 255],
                7,
            ));
        }
        app.cloud.points = std::sync::Arc::new(pts);

        app.class_mask = u32::MAX;
        let resp_all = app
            .handle_control_rpc(
                json!(10),
                "pcc.build_surface",
                &json!({ "cell_size": 2.0, "contour_interval": 0.5, "ground_only": false }),
            )
            .unwrap();
        let z_min_all = resp_all["result"]["z_min"].as_f64().unwrap();

        app.class_mask = !(1u32 << 7);
        let resp_masked = app
            .handle_control_rpc(
                json!(11),
                "pcc.build_surface",
                &json!({ "cell_size": 2.0, "contour_interval": 0.5, "ground_only": false }),
            )
            .unwrap();
        let z_min_masked = resp_masked["result"]["z_min"].as_f64().unwrap();
        assert!(
            z_min_masked > z_min_all + 4.0,
            "expected hidden class 7 to be excluded: masked={}, all={}",
            z_min_masked,
            z_min_all
        );
    }

    #[cfg(unix)]
    #[test]
    fn rpc_build_surface_unwritable_dxf_leaves_surface_state_unchanged() {
        use std::os::unix::fs::PermissionsExt;

        let mut app = test_app(false);
        assert!(app.surface.surface.is_none());
        let orig_cell_size = app.surface.cell_size;
        let orig_overlay = app.surface.show_overlay;

        let dir = std::env::temp_dir().join(format!("pcc_rpc_atomic_{}", std::process::id()));
        let ro_dir = dir.join("readonly");
        drop(std::fs::remove_dir_all(&dir));
        std::fs::create_dir_all(&ro_dir).unwrap();
        let xml_path = dir.join("dtm.xml");
        let dxf_path = ro_dir.join("contours.dxf");

        let mut perms = std::fs::metadata(&ro_dir).unwrap().permissions();
        perms.set_mode(0o555);
        std::fs::set_permissions(&ro_dir, perms).unwrap();

        let resp = app
            .handle_control_rpc(
                json!(20),
                "pcc.build_surface",
                &json!({
                    "cell_size": 2.5,
                    "contour_interval": 0.5,
                    "ground_only": false,
                    "out_landxml": xml_path.display().to_string(),
                    "out_dxf": dxf_path.display().to_string(),
                }),
            )
            .unwrap();

        // Restore write permission so cleanup succeeds regardless of assertion outcomes.
        let mut restore = std::fs::metadata(&ro_dir).unwrap().permissions();
        restore.set_mode(0o755);
        std::fs::set_permissions(&ro_dir, restore).unwrap();
        let xml_exists = xml_path.is_file();
        drop(std::fs::remove_dir_all(&dir));

        assert!(
            resp.get("error").is_some(),
            "expected DXF write error: {}",
            resp
        );
        assert!(
            app.surface.surface.is_none(),
            "self.surface must remain unchanged on export failure"
        );
        assert_eq!(app.surface.show_overlay, orig_overlay);
        assert!((app.surface.cell_size - orig_cell_size).abs() < 1e-12);
        if xml_exists {
            let err_msg = resp["error"]["message"].as_str().unwrap_or("");
            assert!(
                err_msg.contains("landxml_written"),
                "expected landxml_written in error message: {}",
                err_msg
            );
            assert_eq!(
                resp["error"]["data"]["landxml_written"],
                xml_path.display().to_string()
            );
        }
    }

    #[test]
    fn rpc_unknown_method_returns_method_not_found() {
        let mut app = test_app(false);
        let resp = app
            .handle_control_rpc(json!(99), "pcc.does_not_exist", &json!({}))
            .unwrap();
        assert_eq!(resp["error"]["code"], -32601);
        assert_eq!(resp["error"]["message"], "Method not found");
    }
}
