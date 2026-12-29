use crate::PccApp;
use pcc_core::{validate_append_cloud_paths, ERR_APPEND_EMPTY_PATHS};
use serde_json::{json, Value};
use std::time::Instant;

pub(crate) const ERR_APPEND_NON_STRING: &str =
    "Invalid params: every item in 'paths' must be a string";
pub(crate) const ERR_APPEND_LOADING_BUSY: &str =
    "Wait for point cloud load to finish before appending tiles";

pub(crate) fn rpc_ok(id: &Value, result: Value) -> Option<Value> {
    Some(json!({ "jsonrpc": "2.0", "id": id, "result": result }))
}

pub(crate) fn rpc_err(id: &Value, code: i32, msg: &str) -> Option<Value> {
    Some(json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": msg } }))
}

impl PccApp {
    pub(crate) fn handle_rpc_append_clouds(&mut self, id: Value, params: &Value) -> Option<Value> {
        let ok = |result: Value| rpc_ok(&id, result);
        let err = |code: i32, msg: &str| rpc_err(&id, code, msg);

        let Some(arr) = params.get("paths").and_then(|v| v.as_array()) else {
            return err(-32602, ERR_APPEND_EMPTY_PATHS);
        };
        let mut raw_paths = Vec::with_capacity(arr.len());
        for item in arr {
            let Some(s) = item.as_str() else {
                return err(-32602, ERR_APPEND_NON_STRING);
            };
            raw_paths.push(s.to_string());
        }
        if self.loading.is_some() {
            return err(-32000, ERR_APPEND_LOADING_BUSY);
        }

        let validated = match validate_append_cloud_paths(&raw_paths) {
            Ok(p) => p,
            Err(e) => return err(-32602, &e.to_string()),
        };

        match self.append_clouds_from_paths(&validated) {
            Ok(added) => {
                let msg = format!(
                    "Appended {} tile(s) · {} total ({} pts)",
                    added.len(),
                    self.tiles.records.len(),
                    self.cloud.points.len()
                );
                self.status_msg = msg.clone();
                self.agent_toast = Some((msg, Instant::now()));
                ok(json!({
                    "appended": added.len(),
                    "tile_count": self.tiles.records.len(),
                    "point_count": self.cloud.points.len(),
                    "tiles": added,
                }))
            }
            Err(msg) => err(-32000, &msg),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;
    use glam::DVec3;
    use pcc_core::{
        receipt_tile_inputs, PointCloud, Receipt, ERR_APPEND_CONTROL_CHAR, ERR_APPEND_SYMLINK,
    };
    use std::path::Path;

    fn write_state_plane_ply(path: &Path, ox: f64, oy: f64, oz: f64, count: usize) {
        let mut s = format!(
            "ply\nformat ascii 1.0\nelement vertex {}\nproperty double x\nproperty double y\nproperty double z\nend_header\n",
            count
        );
        for i in 0..count {
            s.push_str(&format!(
                "{:.4} {:.4} {:.4}\n",
                ox + i as f64 * 0.5,
                oy + i as f64 * 0.25,
                oz + i as f64 * 0.05
            ));
        }
        std::fs::write(path, s).expect("write ply");
    }

    #[test]
    fn rpc_append_clouds_rejects_bad_paths_without_mutating_state() {
        let mut app = test_app(false);
        let initial_pts = app.cloud.points.len();

        let empty = app
            .handle_control_rpc(json!(1), "pcc.append_clouds", &json!({ "paths": [] }))
            .expect("resp");
        assert!(empty["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains(ERR_APPEND_EMPTY_PATHS));
        assert_eq!(app.cloud.points.len(), initial_pts);
        assert!(app.tiles.records.is_empty());

        let ctrl = app
            .handle_control_rpc(
                json!(2),
                "pcc.append_clouds",
                &json!({ "paths": ["/tmp/bad\n.laz"] }),
            )
            .expect("resp");
        assert!(ctrl["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains(ERR_APPEND_CONTROL_CHAR));
        assert_eq!(app.cloud.points.len(), initial_pts);

        let missing = app
            .handle_control_rpc(
                json!(3),
                "pcc.append_clouds",
                &json!({ "paths": ["/tmp/pcc_missing_tile_xyz_999.laz"] }),
            )
            .expect("resp");
        assert!(missing["error"].is_object());
        assert_eq!(app.cloud.points.len(), initial_pts);

        #[cfg(unix)]
        {
            let dir = std::env::temp_dir().join(format!("pcc_rpc_sym_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("mkdir");
            let real_ply = dir.join("real.ply");
            let sym_ply = dir.join("sym.ply");
            write_state_plane_ply(&real_ply, 500_000.0, 4_500_000.0, 100.0, 4);
            std::os::unix::fs::symlink(&real_ply, &sym_ply).expect("symlink");

            let sym_resp = app
                .handle_control_rpc(
                    json!(4),
                    "pcc.append_clouds",
                    &json!({ "paths": [sym_ply.to_string_lossy()] }),
                )
                .expect("resp");
            assert!(sym_resp["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains(ERR_APPEND_SYMLINK));
            assert_eq!(app.cloud.points.len(), initial_pts);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn rpc_append_clouds_merges_state_plane_tiles_and_records_receipt_hashes() {
        let dir = std::env::temp_dir().join(format!("pcc_rpc_merge_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        let tile_a = dir.join("tile_a.ply");
        let tile_b = dir.join("tile_b.ply");
        write_state_plane_ply(&tile_a, 500_000.0, 4_500_000.0, 650.0, 6);
        write_state_plane_ply(&tile_b, 500_200.0, 4_500_000.0, 650.5, 8);

        let mut app = test_app(false);
        let base_cloud = PointCloud::from_las_path(&tile_a).expect("load tile_a");
        let base_sha = base_cloud.input_sha256.clone();
        app.apply_load_result(Ok(base_cloud), 1);

        let resp = app
            .handle_control_rpc(
                json!(10),
                "pcc.append_clouds",
                &json!({ "paths": [tile_b.to_string_lossy()] }),
            )
            .expect("resp");
        assert!(resp["error"].is_null(), "unexpected error: {}", resp);
        assert_eq!(resp["result"]["appended"], 1);
        assert_eq!(resp["result"]["tile_count"], 2);
        assert_eq!(resp["result"]["point_count"], 14);

        let expected_b_sha = pcc_core::qa::sha256_file(&tile_b).expect("sha b");
        assert_eq!(app.tiles.records[0].input_sha256, base_sha);
        assert_eq!(
            app.tiles.records[1].input_sha256.as_deref(),
            Some(expected_b_sha.as_str())
        );

        // Verify alignment of first point of tile_b in base origin_world frame (< 0.001 m).
        let p = app.cloud.points[6];
        let world =
            app.cloud.origin_world + DVec3::new(p.pos[0] as f64, p.pos[1] as f64, p.pos[2] as f64);
        let target = DVec3::new(500_200.0, 4_500_000.0, 650.5);
        assert!(
            (world - target).length() < 0.001,
            "alignment error too large: {:?}",
            world - target
        );

        // Verify receipt records both input tiles with SHA-256 hashes.
        let dxf = dir.join("composite.dxf");
        let rec_path = dir.join("composite.receipt.json");
        std::fs::write(&dxf, "0\nEOF\n").expect("write dxf");
        let inputs = receipt_tile_inputs(&app.tiles.records);
        let rec = Receipt::build_and_write_with_tiles(
            &app.cloud,
            &dxf,
            &app.qa_queue,
            &rec_path,
            &inputs,
        )
        .expect("write receipt");
        assert_eq!(rec.input_tiles.len(), 2);
        assert_eq!(rec.input_tiles[0].input_sha256, base_sha);
        assert_eq!(
            rec.input_tiles[1].input_sha256.as_deref(),
            Some(expected_b_sha.as_str())
        );
        assert_eq!(rec.input_tiles[0].point_count, 6);
        assert_eq!(rec.input_tiles[1].point_count, 8);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
