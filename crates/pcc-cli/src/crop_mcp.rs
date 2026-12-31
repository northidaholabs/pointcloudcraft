//! MCP tool schemas and headless/live dispatch for crop and segment.

use crate::crop_cmd::{
    crop_box_from_json, extracted_name, polygon_from_json_or_file, write_extracted_las_laz,
};
use pcc_core::{
    crop_cloud_by_box, mask_oriented_box, segment_cloud_by_polygon, send_control_request,
    subset_cloud, PointCloud, SegmentKeep,
};
use serde_json::{json, Value};
use std::path::PathBuf;

pub(crate) fn crop_mcp_tool_defs() -> Vec<Value> {
    vec![
        json!({
            "name": "pcc_crop_box",
            "description": "Extract points inside or outside an axis-aligned or oriented 3D box into a new LAS/LAZ cloud. Pass path+out for headless file output, or omit path / pass live:true to add the new cloud to the live PointCloudCraft scene.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Optional input .las/.laz path (headless mode)" },
                    "out": { "type": "string", "description": "Output .las/.laz path (required for headless mode)" },
                    "min": { "type": "array", "items": { "type": "number" }, "description": "Axis-aligned world min [x, y, z]" },
                    "max": { "type": "array", "items": { "type": "number" }, "description": "Axis-aligned world max [x, y, z]" },
                    "center": { "type": "array", "items": { "type": "number" }, "description": "Oriented box center [x, y, z]" },
                    "size": { "type": "array", "items": { "type": "number" }, "description": "Oriented box full size [sx, sy, sz]" },
                    "rotation": { "type": "array", "items": { "type": "number" }, "description": "Yaw, pitch, roll in degrees" },
                    "keep": { "type": "string", "enum": ["inside", "outside"], "description": "Keep points inside or outside the box (default inside)" },
                    "cut": { "type": "boolean", "description": "Live mode only: remove extracted points from the source cloud (undoable)" },
                    "live": { "type": "boolean", "description": "Force routing to the live window" }
                }
            }
        }),
        json!({
            "name": "pcc_segment",
            "description": "Segment a cloud by a world-XY polygon from polygon_xy or polygon_file, keeping inside or outside points as a new LAS/LAZ cloud. Pass path+out for headless output, or omit path / pass live:true to add the new cloud to the live scene. Live mode can also segment the current selection.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Optional input .las/.laz path (headless mode)" },
                    "out": { "type": "string", "description": "Output .las/.laz path (required for headless mode)" },
                    "polygon_xy": { "type": "array", "items": { "type": "array", "items": { "type": "number" } }, "description": "World-XY polygon vertices [[x, y], ...]" },
                    "polygon_file": { "type": "string", "description": "Path to a .json, .csv, or .dxf polygon file" },
                    "keep": { "type": "string", "enum": ["inside", "outside"], "description": "Keep points inside or outside (default inside)" },
                    "use_selection": { "type": "boolean", "description": "Live mode: segment the current point selection instead of a polygon" },
                    "cut": { "type": "boolean", "description": "Live mode only: remove extracted points from the source cloud (undoable)" },
                    "live": { "type": "boolean", "description": "Force routing to the live window" }
                }
            }
        }),
    ]
}

fn keep_from_args(args: &Value) -> Result<SegmentKeep, String> {
    match args.get("keep").and_then(|v| v.as_str()) {
        None => Ok(SegmentKeep::Inside),
        Some(raw) => {
            SegmentKeep::from_str_loose(raw).ok_or_else(|| pcc_core::ERR_SEGMENT_KEEP.into())
        }
    }
}

pub(crate) fn try_handle_crop_mcp_tool(
    name: &str,
    args: &Value,
    port: u16,
) -> Option<Result<Value, String>> {
    match name {
        "pcc_crop_box" => Some(handle_crop_box(args, port)),
        "pcc_segment" => Some(handle_segment(args, port)),
        _ => None,
    }
}

fn handle_crop_box(args: &Value, port: u16) -> Result<Value, String> {
    let live = args.get("live").and_then(|v| v.as_bool()) == Some(true);
    let path = args.get("path").and_then(|v| v.as_str()).map(PathBuf::from);
    if let (Some(cloud_p), false) = (path, live) {
        let Some(out_s) = args.get("out").and_then(|v| v.as_str()) else {
            return Err("Headless pcc_crop_box requires 'out' path".into());
        };
        let keep = keep_from_args(args)?;
        let crop_box = crop_box_from_json(args)?;
        let cloud = PointCloud::from_las_path(cloud_p).map_err(|e| e.to_string())?;
        let extracted = if keep == SegmentKeep::Inside {
            crop_cloud_by_box(&cloud, &crop_box, u32::MAX, extracted_name(&cloud, "crop"))
                .map_err(|e| e.to_string())?
        } else {
            let mask =
                mask_oriented_box(&cloud, &crop_box, keep, u32::MAX).map_err(|e| e.to_string())?;
            subset_cloud(&cloud, &mask, extracted_name(&cloud, "crop"))
                .map_err(|e| e.to_string())?
        };
        write_extracted_las_laz(&extracted, std::path::Path::new(out_s), "crop_box")
    } else {
        send_control_request(port, "pcc.crop_box", args.clone()).map_err(|e| e.to_string())
    }
}

fn handle_segment(args: &Value, port: u16) -> Result<Value, String> {
    let live = args.get("live").and_then(|v| v.as_bool()) == Some(true);
    let path = args.get("path").and_then(|v| v.as_str()).map(PathBuf::from);
    if let (Some(cloud_p), false) = (path, live) {
        let Some(out_s) = args.get("out").and_then(|v| v.as_str()) else {
            return Err("Headless pcc_segment requires 'out' path".into());
        };
        let keep = keep_from_args(args)?;
        let polygon = polygon_from_json_or_file(args)?;
        let cloud = PointCloud::from_las_path(cloud_p).map_err(|e| e.to_string())?;
        let extracted = segment_cloud_by_polygon(
            &cloud,
            &polygon,
            keep,
            u32::MAX,
            None,
            extracted_name(&cloud, "segment"),
        )
        .map_err(|e| e.to_string())?;
        write_extracted_las_laz(&extracted, std::path::Path::new(out_s), "segment_polygon")
    } else {
        send_control_request(port, "pcc.segment", args.clone()).map_err(|e| e.to_string())
    }
}
