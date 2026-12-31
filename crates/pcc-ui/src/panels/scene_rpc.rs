//! Live JSON-RPC handlers for PointCloudCraft v1.3 Scene Tree operations.

use crate::PccApp;
use pcc_core::{parse_matrix4x4_file, parse_matrix4x4_str, MergeOptions, TransformOptions};
use serde_json::{json, Value};
use std::path::PathBuf;

fn parse_matrix_param(params: &Value) -> Result<[[f64; 4]; 4], String> {
    if let Some(arr) = params.get("matrix").and_then(|v| v.as_array()) {
        if arr.len() == 4 && arr[0].is_array() {
            let mut m = [[0.0f64; 4]; 4];
            for (r, row_v) in arr.iter().enumerate() {
                let row = row_v
                    .as_array()
                    .ok_or_else(|| "matrix rows must be arrays of 4 numbers".to_string())?;
                if row.len() != 4 {
                    return Err("matrix rows must have exactly 4 entries".into());
                }
                for (c, val) in row.iter().enumerate() {
                    m[r][c] = val
                        .as_f64()
                        .ok_or_else(|| "matrix entries must be numbers".to_string())?;
                }
            }
            pcc_core::validate_affine_matrix4x4(&m).map_err(|e| e.to_string())?;
            return Ok(m);
        }
        if arr.len() == 16 {
            let mut m = [[0.0f64; 4]; 4];
            for (i, val) in arr.iter().enumerate() {
                m[i / 4][i % 4] = val
                    .as_f64()
                    .ok_or_else(|| "matrix entries must be numbers".to_string())?;
            }
            pcc_core::validate_affine_matrix4x4(&m).map_err(|e| e.to_string())?;
            return Ok(m);
        }
        return Err("matrix must be a 4x4 nested array or 16-element flat array".into());
    }
    if let Some(raw) = params.get("matrix").and_then(|v| v.as_str()) {
        return parse_matrix4x4_str(raw).map_err(|e| e.to_string());
    }
    if let Some(path) = params.get("matrix_file").and_then(|v| v.as_str()) {
        return parse_matrix4x4_file(&PathBuf::from(path)).map_err(|e| e.to_string());
    }
    Err("Missing 'matrix' or 'matrix_file' parameter".into())
}

impl PccApp {
    pub(crate) fn handle_scene_rpc(
        &mut self,
        id: Value,
        method: &str,
        params: &Value,
    ) -> Option<Value> {
        let ok = |result: Value| crate::rpc_tiles::rpc_ok(&id, result);
        let err = |code: i32, msg: &str| crate::rpc_tiles::rpc_err(&id, code, msg);

        match method {
            "pcc.scene_list" => ok(json!({
                "clouds": self.scene_list_summaries(),
                "active_id": self.cloud.id,
                "count": self.scene_cloud_count(),
            })),
            "pcc.scene_select" => {
                let Some(cid) = params.get("id").and_then(|v| v.as_u64()) else {
                    return err(-32602, "Missing numeric 'id'");
                };
                match self.scene_select_cloud(cid) {
                    Ok(()) => ok(json!({ "active_id": self.cloud.id })),
                    Err(e) => err(-32000, &e),
                }
            }
            "pcc.scene_rename" => {
                let Some(cid) = params.get("id").and_then(|v| v.as_u64()) else {
                    return err(-32602, "Missing numeric 'id'");
                };
                let Some(name) = params.get("name").and_then(|v| v.as_str()) else {
                    return err(-32602, "Missing string 'name'");
                };
                match self.scene_rename_cloud(cid, name.to_string()) {
                    Ok(clean) => ok(json!({ "id": cid, "name": clean })),
                    Err(e) => err(-32000, &e),
                }
            }
            "pcc.scene_clone" => {
                let cid = params
                    .get("id")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(self.cloud.id);
                let name = params
                    .get("name")
                    .and_then(|v| v.as_str())
                    .map(String::from);
                match self.scene_clone_cloud(cid, name) {
                    Ok(new_id) => ok(json!({ "id": new_id, "count": self.scene_cloud_count() })),
                    Err(e) => err(-32000, &e),
                }
            }
            "pcc.scene_delete" => {
                let Some(cid) = params.get("id").and_then(|v| v.as_u64()) else {
                    return err(-32602, "Missing numeric 'id'");
                };
                match self.scene_delete_cloud(cid) {
                    Ok(()) => ok(json!({
                        "deleted_id": cid,
                        "active_id": self.cloud.id,
                        "count": self.scene_cloud_count()
                    })),
                    Err(e) => err(-32000, &e),
                }
            }
            "pcc.scene_set_visibility" => {
                let Some(cid) = params.get("id").and_then(|v| v.as_u64()) else {
                    return err(-32602, "Missing numeric 'id'");
                };
                let Some(visible) = params.get("visible").and_then(|v| v.as_bool()) else {
                    return err(-32602, "Missing boolean 'visible'");
                };
                match self.scene_set_visibility(cid, visible) {
                    Ok(()) => ok(json!({ "id": cid, "visible": visible })),
                    Err(e) => err(-32000, &e),
                }
            }
            "pcc.scene_merge" => {
                let Some(ids_arr) = params.get("ids").and_then(|v| v.as_array()) else {
                    return err(-32602, "Missing array 'ids'");
                };
                let ids: Vec<u64> = ids_arr.iter().filter_map(|v| v.as_u64()).collect();
                let opts = MergeOptions {
                    name: params
                        .get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("merged")
                        .to_string(),
                    allow_coarse_origin: params
                        .get("allow_coarse_origin")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false),
                    allow_mixed_crs: params
                        .get("allow_mixed_crs")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false),
                };
                match self.scene_merge_clouds(&ids, opts) {
                    Ok((new_id, res)) => ok(json!({ "id": new_id, "merge": res })),
                    Err(e) => err(-32000, &e),
                }
            }
            "pcc.scene_transform" => {
                let cid = params.get("id").and_then(|v| v.as_u64());
                let matrix = match parse_matrix_param(params) {
                    Ok(m) => m,
                    Err(e) => return err(-32602, &e),
                };
                let opts = TransformOptions {
                    allow_coarse_origin: params
                        .get("allow_coarse_origin")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false),
                };
                match self.scene_transform_cloud(cid, matrix, opts) {
                    Ok(res) => ok(serde_json::to_value(&res).unwrap_or_else(|_| json!({}))),
                    Err(e) => err(-32000, &e),
                }
            }
            _ => err(-32601, "Method not found"),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::test_app;
    use serde_json::json;

    #[test]
    fn rpc_scene_crud_merge_transform_and_undo() {
        let mut app = test_app(false);
        let id1 = app.cloud.id;

        // Refuses deleting last cloud
        let del_last = app
            .handle_control_rpc(json!(1), "pcc.scene_delete", &json!({ "id": id1 }))
            .unwrap();
        assert!(!del_last["error"].is_null());

        // Clone
        let cloned = app
            .handle_control_rpc(
                json!(2),
                "pcc.scene_clone",
                &json!({ "id": id1, "name": "copy_a" }),
            )
            .unwrap();
        assert!(cloned["error"].is_null(), "{cloned}");
        let id2 = cloned["result"]["id"].as_u64().unwrap();

        // Rename, visibility, select
        let ren = app
            .handle_control_rpc(
                json!(3),
                "pcc.scene_rename",
                &json!({ "id": id2, "name": "renamed_b" }),
            )
            .unwrap();
        assert_eq!(ren["result"]["name"], "renamed_b");

        let vis = app
            .handle_control_rpc(
                json!(4),
                "pcc.scene_set_visibility",
                &json!({ "id": id2, "visible": false }),
            )
            .unwrap();
        assert_eq!(vis["result"]["visible"], false);

        let sel = app
            .handle_control_rpc(json!(5), "pcc.scene_select", &json!({ "id": id2 }))
            .unwrap();
        assert_eq!(sel["result"]["active_id"], id2);

        // Merge
        let merged = app
            .handle_control_rpc(
                json!(6),
                "pcc.scene_merge",
                &json!({ "ids": [id1, id2], "name": "pair_merged" }),
            )
            .unwrap();
        assert!(merged["error"].is_null(), "{merged}");
        assert_eq!(
            merged["result"]["merge"]["point_count"],
            app.cloud.points.len()
        );

        // Reject projective bottom row
        let bad_xform = app
            .handle_control_rpc(
                json!(7),
                "pcc.scene_transform",
                &json!({
                    "matrix": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0.1,1]]
                }),
            )
            .unwrap();
        assert!(!bad_xform["error"].is_null());

        // Valid transform + undo
        let before_origin = app.cloud.origin_world;
        let good_xform = app
            .handle_control_rpc(
                json!(8),
                "pcc.scene_transform",
                &json!({
                    "matrix": [[1,0,0,10],[0,1,0,20],[0,0,1,5],[0,0,0,1]]
                }),
            )
            .unwrap();
        assert!(good_xform["error"].is_null(), "{good_xform}");
        assert!((app.cloud.origin_world.x - (before_origin.x + 10.0)).abs() < 1e-6);
        assert!(app.undo());
        assert_eq!(app.cloud.origin_world, before_origin);

        // List & delete
        let list = app
            .handle_control_rpc(json!(9), "pcc.scene_list", &json!({}))
            .unwrap();
        assert_eq!(list["result"]["count"], 3);

        let del = app
            .handle_control_rpc(json!(10), "pcc.scene_delete", &json!({ "id": id2 }))
            .unwrap();
        assert!(del["error"].is_null(), "{del}");
        assert_eq!(del["result"]["count"], 2);
    }
}
