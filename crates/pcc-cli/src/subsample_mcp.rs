//! MCP schema and headless/live dispatch for `pcc_subsample`.

use crate::subsample_cmd::parse_method;
use pcc_core::{send_control_request, subsample_las_path};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

pub(crate) fn subsample_mcp_tool_def() -> Value {
    json!({
        "name": "pcc_subsample",
        "description": "Write a new subsampled point cloud and leave the source unchanged. Methods: random (count), random_percent, spatial (minimum spacing in cloud units), and voxel (keeps one point per voxel). Pass path+out for headless LAS/LAZ/COPC streaming, or omit path / pass live:true to subsample the live PointCloudCraft window with Undo.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Optional input cloud path (headless mode)" },
                "out": { "type": "string", "description": "Output .las or .laz path" },
                "method": { "type": "string", "description": "random | random_percent | spatial | voxel" },
                "count": { "type": "integer", "description": "Target point count for random" },
                "percent": { "type": "number", "description": "Percent of points to keep for random_percent" },
                "min_distance": { "type": "number", "description": "Minimum point spacing for spatial" },
                "voxel_size": { "type": "number", "description": "Voxel edge length for voxel" },
                "seed": { "type": "integer", "description": "Deterministic seed for random methods" },
                "live": { "type": "boolean", "description": "Force routing to the live window" }
            }
        }
    })
}

pub(crate) fn try_handle_subsample_mcp_tool(
    name: &str,
    args: &Value,
    port: u16,
) -> Option<Result<Value, String>> {
    match name {
        "pcc_subsample" => {
            let live = args.get("live").and_then(|v| v.as_bool()) == Some(true);
            let path = args.get("path").and_then(|v| v.as_str()).map(PathBuf::from);
            if let (Some(in_path), false) = (path, live) {
                let Some(out_s) = args.get("out").and_then(|v| v.as_str()) else {
                    return Some(Err("Headless pcc_subsample requires 'out' path".into()));
                };
                let method = match parse_method(
                    args.get("method")
                        .and_then(|v| v.as_str())
                        .unwrap_or("random"),
                    args.get("count")
                        .and_then(|v| v.as_u64())
                        .map(|n| n as usize),
                    args.get("percent").and_then(|v| v.as_f64()),
                    args.get("min_distance").and_then(|v| v.as_f64()),
                    args.get("voxel_size").and_then(|v| v.as_f64()),
                    args.get("seed").and_then(|v| v.as_u64()),
                ) {
                    Ok(m) => m,
                    Err(e) => return Some(Err(e)),
                };
                let cancel = AtomicBool::new(false);
                let res = subsample_las_path(&in_path, &PathBuf::from(out_s), method, &cancel)
                    .map(|r| {
                        json!({
                            "ok": true,
                            "method": r.stats.method,
                            "input_count": r.stats.input_count,
                            "output_count": r.stats.output_count,
                            "out": r.out_path,
                            "receipt_path": r.receipt_path,
                            "output_sha256": r.output_sha256,
                            "streamed": r.streamed,
                            "source_unchanged": true,
                        })
                    })
                    .map_err(|e| e.to_string());
                Some(res)
            } else {
                Some(
                    send_control_request(port, "pcc.subsample", args.clone())
                        .map_err(|e| e.to_string()),
                )
            }
        }
        _ => None,
    }
}
