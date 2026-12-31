//! MCP tool schemas and headless/live dispatchers for PointCloudCraft v1.4 OpenBIM features.

use crate::bim_cmd::{run_export_ifc_core, ExportIfcArgs};
use pcc_core::send_control_request;
use serde_json::{json, Value};
use std::path::PathBuf;

pub(crate) fn v14_mcp_tool_defs() -> Vec<Value> {
    vec![json!({
        "name": "pcc_export_ifc",
        "description": "Export bare-earth TIN surface, corridor alignment, and/or extracted DXF/QA features as a pure-Rust IFC4X3_ADD2 STEP file (.ifc) with IfcMapConversion f64 georeferencing and sibling receipt.json. Pass live:true to export the active PointCloudCraft desktop scene, or supply out + cloud/dxf/surface_xml/alignment for headless export.",
        "inputSchema": {
            "type": "object",
            "required": ["out"],
            "properties": {
                "out": { "type": "string", "description": "Destination .ifc file path" },
                "cloud": { "type": "string", "description": "Optional headless point cloud path (.las/.laz/.e57/.xyz)" },
                "dxf": { "type": "string", "description": "Optional headless 3D DXF features path" },
                "surface_xml": { "type": "string", "description": "Optional headless LandXML 1.2 TIN surface path" },
                "alignment": { "type": "string", "description": "Optional headless corridor alignment path (LandXML 1.2 or DXF)" },
                "build_surface": { "type": "boolean", "description": "Build bare-earth TIN from cloud when surface_xml is omitted" },
                "cell_size": { "type": "number", "description": "TIN grid cell size when build_surface is true (default 1.0)" },
                "facility": { "type": "string", "enum": ["road", "facility"], "description": "Top-level IFC facility container" },
                "project_name": { "type": "string", "description": "IFC project name" },
                "units": { "type": "string", "description": "Linear unit override: m | us-ft | intl-ft" },
                "crs": { "type": "string", "description": "CRS label override (e.g. EPSG:26911)" },
                "live": { "type": "boolean", "description": "Route export to running PointCloudCraft window" }
            }
        }
    })]
}

pub(crate) fn try_handle_v14_mcp_tool(
    name: &str,
    args: &Value,
    port: u16,
) -> Option<Result<Value, String>> {
    if name != "pcc_export_ifc" {
        return None;
    }
    if args.get("live").and_then(|v| v.as_bool()) == Some(true) {
        return Some(
            send_control_request(port, "pcc.export_ifc", args.clone()).map_err(|e| e.to_string()),
        );
    }
    let Some(out_str) = args.get("out").and_then(|v| v.as_str()) else {
        return Some(Err("Invalid params: expected string 'out'".into()));
    };
    let parsed = ExportIfcArgs {
        out: PathBuf::from(out_str),
        cloud: args
            .get("cloud")
            .and_then(|v| v.as_str())
            .map(PathBuf::from),
        dxf: args.get("dxf").and_then(|v| v.as_str()).map(PathBuf::from),
        surface_xml: args
            .get("surface_xml")
            .and_then(|v| v.as_str())
            .map(PathBuf::from),
        alignment: args
            .get("alignment")
            .and_then(|v| v.as_str())
            .map(PathBuf::from),
        build_surface: args
            .get("build_surface")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
        cell_size: args
            .get("cell_size")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0),
        facility: args
            .get("facility")
            .and_then(|v| v.as_str())
            .unwrap_or("road")
            .to_string(),
        project_name: args
            .get("project_name")
            .and_then(|v| v.as_str())
            .unwrap_or("PointCloudCraft Export")
            .to_string(),
        units: args.get("units").and_then(|v| v.as_str()).map(String::from),
        crs: args.get("crs").and_then(|v| v.as_str()).map(String::from),
    };
    Some(match run_export_ifc_core(&parsed) {
        Ok((summary, receipt_path)) => Ok(json!({
            "ifc_schema": summary.schema,
            "path": summary.path.display().to_string(),
            "sha256": summary.sha256,
            "receipt_path": receipt_path.display().to_string(),
            "entity_count": summary.entity_count,
            "surface_vertices": summary.surface_vertices,
            "surface_faces": summary.surface_faces,
            "alignment_segments": summary.alignment_segments,
            "feature_count": summary.feature_count,
            "unit": summary.unit,
            "crs": summary.crs,
            "map_conversion_origin": summary.map_conversion_origin,
        })),
        Err(e) => Err(e.to_string()),
    })
}
