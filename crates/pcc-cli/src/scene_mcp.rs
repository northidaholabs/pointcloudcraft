//! MCP tool schemas and headless/live dispatch for v1.3 Scene Tree operations.

use pcc_core::{
    parse_matrix4x4_file, parse_matrix4x4_str, send_control_request, stream_merge_las_files,
    transform_cloud, validate_affine_matrix4x4, write_transformed_las_laz, PointCloud,
    StreamMergeOptions, TransformOptions,
};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

pub(crate) fn scene_mcp_tool_defs() -> Vec<Value> {
    vec![
        json!({
            "name": "pcc_scene_list",
            "description": "List all clouds in the live PointCloudCraft Scene Tree with id, name, point count, visibility, active status, origin_world, and CRS.",
            "inputSchema": { "type": "object", "properties": {} }
        }),
        json!({
            "name": "pcc_scene_select",
            "description": "Select the active cloud by id in the live PointCloudCraft Scene Tree.",
            "inputSchema": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": { "type": "integer", "description": "Scene cloud id" }
                }
            }
        }),
        json!({
            "name": "pcc_scene_mutate",
            "description": "Mutate a cloud in the live PointCloudCraft Scene Tree: rename, clone, delete, or visibility.",
            "inputSchema": {
                "type": "object",
                "required": ["action", "id"],
                "properties": {
                    "action": { "type": "string", "enum": ["rename", "clone", "delete", "visibility"] },
                    "id": { "type": "integer", "description": "Target scene cloud id" },
                    "name": { "type": "string", "description": "New name for rename or optional clone name" },
                    "visible": { "type": "boolean", "description": "Visibility state for action=visibility" }
                }
            }
        }),
        json!({
            "name": "pcc_scene_merge",
            "description": "Merge two or more point clouds. Pass paths+out for headless streaming LAS/LAZ merge (exact-grid preservation & CRS check), or ids for live Scene Tree merge.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "paths": { "type": "array", "items": { "type": "string" }, "description": "Headless mode: input .las/.laz paths (>=2)" },
                    "out": { "type": "string", "description": "Headless mode: output .las/.laz path" },
                    "ids": { "type": "array", "items": { "type": "integer" }, "description": "Live mode: scene cloud ids to merge (>=2)" },
                    "name": { "type": "string", "description": "Live mode: name for merged cloud" },
                    "allow_mixed_crs": { "type": "boolean" },
                    "allow_coarse_scale": { "type": "boolean" },
                    "allow_coarse_origin": { "type": "boolean" },
                    "live": { "type": "boolean" }
                }
            }
        }),
        json!({
            "name": "pcc_scene_transform",
            "description": "Apply a validated row-major 4x4 affine transform (bottom row [0,0,0,1], non-singular) in f64 world space. Pass path+out for headless export, or omit path / pass live:true for live Scene Tree transform with bit-exact undo.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Headless mode: input cloud path" },
                    "out": { "type": "string", "description": "Headless mode: output .las/.laz path" },
                    "id": { "type": "integer", "description": "Live mode: optional scene cloud id (default active)" },
                    "matrix": { "description": "Row-major 4x4 array, 16-element array, or whitespace/comma string" },
                    "matrix_file": { "type": "string", "description": "Path to plain-text 4x4 matrix file" },
                    "allow_coarse_origin": { "type": "boolean" },
                    "live": { "type": "boolean" }
                }
            }
        }),
    ]
}

fn parse_matrix_value(args: &Value) -> Result<[[f64; 4]; 4], String> {
    if let Some(arr) = args.get("matrix").and_then(|v| v.as_array()) {
        if arr.len() == 4 && arr[0].is_array() {
            let mut m = [[0.0f64; 4]; 4];
            for (r, rv) in arr.iter().enumerate() {
                let row = rv
                    .as_array()
                    .ok_or_else(|| "matrix rows must be arrays of 4 numbers".to_string())?;
                if row.len() != 4 {
                    return Err("matrix rows must have 4 entries".into());
                }
                for (c, v) in row.iter().enumerate() {
                    m[r][c] = v
                        .as_f64()
                        .ok_or_else(|| "matrix entries must be numbers".to_string())?;
                }
            }
            validate_affine_matrix4x4(&m).map_err(|e| e.to_string())?;
            return Ok(m);
        }
        if arr.len() == 16 {
            let mut m = [[0.0f64; 4]; 4];
            for (i, v) in arr.iter().enumerate() {
                m[i / 4][i % 4] = v
                    .as_f64()
                    .ok_or_else(|| "matrix entries must be numbers".to_string())?;
            }
            validate_affine_matrix4x4(&m).map_err(|e| e.to_string())?;
            return Ok(m);
        }
        return Err("matrix must be a 4x4 nested array or 16-element array".into());
    }
    if let Some(s) = args.get("matrix").and_then(|v| v.as_str()) {
        return parse_matrix4x4_str(s).map_err(|e| e.to_string());
    }
    if let Some(p) = args.get("matrix_file").and_then(|v| v.as_str()) {
        return parse_matrix4x4_file(Path::new(p)).map_err(|e| e.to_string());
    }
    Err("Missing 'matrix' or 'matrix_file'".into())
}

pub(crate) fn try_handle_scene_mcp_tool(
    name: &str,
    args: &Value,
    port: u16,
) -> Option<Result<Value, String>> {
    match name {
        "pcc_scene_list" => {
            Some(send_control_request(port, "pcc.scene_list", json!({})).map_err(|e| e.to_string()))
        }
        "pcc_scene_select" => Some(
            send_control_request(port, "pcc.scene_select", args.clone()).map_err(|e| e.to_string()),
        ),
        "pcc_scene_mutate" => Some(handle_mutate(args, port)),
        "pcc_scene_merge" => Some(handle_merge(args, port)),
        "pcc_scene_transform" => Some(handle_transform(args, port)),
        _ => None,
    }
}

fn handle_mutate(args: &Value, port: u16) -> Result<Value, String> {
    let action = args
        .get("action")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "Missing 'action' (rename|clone|delete|visibility)".to_string())?;
    match action {
        "rename" => {
            send_control_request(port, "pcc.scene_rename", args.clone()).map_err(|e| e.to_string())
        }
        "clone" => {
            send_control_request(port, "pcc.scene_clone", args.clone()).map_err(|e| e.to_string())
        }
        "delete" => {
            send_control_request(port, "pcc.scene_delete", args.clone()).map_err(|e| e.to_string())
        }
        "visibility" => send_control_request(port, "pcc.scene_set_visibility", args.clone())
            .map_err(|e| e.to_string()),
        other => Err(format!(
            "Invalid action '{other}' (expected rename|clone|delete|visibility)"
        )),
    }
}

fn handle_merge(args: &Value, port: u16) -> Result<Value, String> {
    let live = args.get("live").and_then(|v| v.as_bool()) == Some(true);
    let paths = args.get("paths").and_then(|v| v.as_array());
    if let (Some(arr), false) = (paths, live) {
        let Some(out_s) = args.get("out").and_then(|v| v.as_str()) else {
            return Err("Headless pcc_scene_merge requires 'out' path".into());
        };
        let inputs: Vec<PathBuf> = arr
            .iter()
            .filter_map(|v| v.as_str().map(PathBuf::from))
            .collect();
        let opts = StreamMergeOptions {
            allow_mixed_crs: args
                .get("allow_mixed_crs")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            allow_coarse_scale: args
                .get("allow_coarse_scale")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
        };
        let rep =
            stream_merge_las_files(&inputs, Path::new(out_s), opts).map_err(|e| e.to_string())?;
        serde_json::to_value(&rep).map_err(|e| e.to_string())
    } else {
        send_control_request(port, "pcc.scene_merge", args.clone()).map_err(|e| e.to_string())
    }
}

fn handle_transform(args: &Value, port: u16) -> Result<Value, String> {
    let live = args.get("live").and_then(|v| v.as_bool()) == Some(true);
    let path = args.get("path").and_then(|v| v.as_str()).map(PathBuf::from);
    if let (Some(cloud_p), false) = (path, live) {
        let Some(out_s) = args.get("out").and_then(|v| v.as_str()) else {
            return Err("Headless pcc_scene_transform requires 'out' path".into());
        };
        let matrix = parse_matrix_value(args)?;
        let opts = TransformOptions {
            allow_coarse_origin: args
                .get("allow_coarse_origin")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
        };
        let cloud = PointCloud::from_las_path(cloud_p).map_err(|e| e.to_string())?;
        let (transformed, result) =
            transform_cloud(&cloud, &matrix, opts).map_err(|e| e.to_string())?;
        let (receipt_path, output_sha256) =
            write_transformed_las_laz(&transformed, &result, Path::new(out_s))
                .map_err(|e| e.to_string())?;
        Ok(json!({
            "out_path": out_s,
            "receipt_path": receipt_path,
            "output_sha256": output_sha256,
            "transform": result,
        }))
    } else {
        send_control_request(port, "pcc.scene_transform", args.clone()).map_err(|e| e.to_string())
    }
}
