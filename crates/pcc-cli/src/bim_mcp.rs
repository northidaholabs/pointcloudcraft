//! MCP tool schemas and headless/live dispatchers for PointCloudCraft v1.4 OpenBIM features.

use crate::bim_audit_cmd::{run_ifc_audit_core, run_ifc_fix_core, IfcAuditArgs, IfcFixArgs};
use crate::bim_cmd::{run_export_ifc_core, ExportIfcArgs};
use crate::bim_mesh_cmd::{
    run_export_bcf_core, run_mesh_diff_core_with_export, ExportBcfArgs, MeshDiffRequest,
};
use crate::bim_sim_cmd::{run_export_sim_core, ExportSimArgs};
use pcc_core::{load_reference_mesh, send_control_request, BcfVersion};
use serde_json::{json, Value};
use std::path::PathBuf;

pub(crate) fn v14_mcp_tool_defs() -> Vec<Value> {
    vec![
        json!({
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
        }),
        json!({
            "name": "pcc_load_mesh",
            "description": "Load and inspect a 3D reference mesh (.obj, .glb, .gltf, or explicit-mesh .ifc) in pure Rust, reporting vertex/triangle/element counts, IFC GUIDs, world origin, and structured implicit-solid skip warnings. Pass live:true to load into the active PointCloudCraft viewport wireframe overlay.",
            "inputSchema": {
                "type": "object",
                "required": ["path"],
                "properties": {
                    "path": { "type": "string", "description": "Path to .obj, .glb, .gltf, or explicit-mesh .ifc file" },
                    "live": { "type": "boolean", "description": "Load reference mesh into running PointCloudCraft window" }
                }
            }
        }),
        json!({
            "name": "pcc_diff_mesh",
            "description": "Compute signed & unsigned 3D Cloud-to-Mesh deviation between a point cloud and a reference mesh (.obj/.glb/.gltf/.ifc) with per-element IFC GUID stats (P50/P95/RMSE/% out-of-tol), optional .bcfzip issue export, and receipt.json. Pass live:true to run inside the active PointCloudCraft window.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "cloud": { "type": "string", "description": "Headless point cloud path (.las/.laz/.e57/.xyz)" },
                    "mesh": { "type": "string", "description": "Reference mesh path (.obj/.glb/.gltf/.ifc)" },
                    "tolerance": { "type": "number", "description": "Tolerance band in meters (default 0.05)" },
                    "max_distance": { "type": "number", "description": "Maximum matching distance in meters (default 5.0)" },
                    "out_json": { "type": "string", "description": "Optional output JSON report path" },
                    "bcf_out": { "type": "string", "description": "Optional output .bcfzip issue archive path" },
                    "bcf_version": { "type": "string", "enum": ["2.1", "3.0"], "description": "BCF version (default 2.1)" },
                    "max_topics": { "type": "integer", "description": "Maximum BCF topics emitted (default 50)" },
                    "author": { "type": "string", "description": "Author name written into markup.bcf" },
                    "out_cloud": { "type": "string", "description": "Optional output point cloud path (.las/.laz/.ply/.xyz) with lossless mesh_diff_signed, mesh_diff_abs, and mesh_diff_element_idx scalar fields attached" },
                    "bake_rgb": { "type": "boolean", "description": "Explicit opt-in: bake diverging deviation colormap [-3*tol, +3*tol] into exported RGB channels (default false)" },
                    "live": { "type": "boolean", "description": "Route diff to running PointCloudCraft window" }
                }
            }
        }),
        json!({
            "name": "pcc_export_bcf",
            "description": "Export a buildingSMART BCF 2.1 or 3.0 (.bcfzip) issue archive with XML viewpoints, IFC GUID selections, PNG snapshots, and receipt.json from either a Cloud-to-Mesh diff or qa_flags.json. Pass live:true to export from the active PointCloudCraft window.",
            "inputSchema": {
                "type": "object",
                "required": ["out"],
                "properties": {
                    "out": { "type": "string", "description": "Destination .bcfzip archive path" },
                    "cloud": { "type": "string", "description": "Optional point cloud path for Cloud-to-Mesh BCF export" },
                    "mesh": { "type": "string", "description": "Optional reference mesh path for Cloud-to-Mesh BCF export" },
                    "qa_flags": { "type": "string", "description": "Optional qa_flags.json path" },
                    "version": { "type": "string", "enum": ["2.1", "3.0"], "description": "BCF version (default 2.1)" },
                    "tolerance": { "type": "number", "description": "Tolerance band in meters (default 0.05)" },
                    "max_distance": { "type": "number", "description": "Maximum matching distance in meters (default 5.0)" },
                    "max_topics": { "type": "integer", "description": "Maximum BCF topics emitted (default 50)" },
                    "author": { "type": "string", "description": "Author written into markup.bcf" },
                    "live": { "type": "boolean", "description": "Route export to running PointCloudCraft window" }
                }
            }
        }),
        json!({
            "name": "pcc_ifc_audit",
            "description": "Audit an IFC2X3/IFC4/IFC4X3_ADD2 STEP file for structural hygiene (duplicate/malformed GUIDs, CRS, units, orphans, empty Pset_*) and optional buildingSMART IDS 1.0 XML compliance, emitting pcc.ifc_audit.v1 JSON, optional HTML report, and optional BCF issue deck. Pass live:true to open in the active PointCloudCraft window.",
            "inputSchema": {
                "type": "object",
                "required": ["ifc"],
                "properties": {
                    "ifc": { "type": "string", "description": "Input .ifc file path" },
                    "ids": { "type": "string", "description": "Optional IDS 1.0 XML file path" },
                    "expected_unit": { "type": "string", "description": "Optional expected unit: m | mm | cm | us-ft | intl-ft" },
                    "out_json": { "type": "string", "description": "Optional JSON report output path" },
                    "out_html": { "type": "string", "description": "Optional HTML report output path" },
                    "bcf_out": { "type": "string", "description": "Optional .bcfzip issue deck output path" },
                    "bcf_version": { "type": "string", "enum": ["2.1", "3.0"], "description": "BCF version (default 2.1)" },
                    "max_issues": { "type": "integer", "description": "Maximum failing GUIDs per rule (default 50)" },
                    "live": { "type": "boolean", "description": "Route audit to running PointCloudCraft window" }
                }
            }
        }),
        json!({
            "name": "pcc_ifc_fix",
            "description": "Non-destructively repair IFC metadata (duplicate/malformed GlobalIds, IfcProjectedCRS + IfcMapConversion injection, JSON/CSV Pset_* fills). Refuses overwriting input, preserves geometry entities byte-identical, and emits pcc.ifc_fix_patch.v1 patch log + receipt.json.",
            "inputSchema": {
                "type": "object",
                "required": ["ifc", "out"],
                "properties": {
                    "ifc": { "type": "string", "description": "Input .ifc file path" },
                    "out": { "type": "string", "description": "Distinct output .ifc file path" },
                    "fix_guids": { "type": "boolean", "description": "Deterministically repair duplicate or malformed GlobalIds" },
                    "crs": { "type": "string", "description": "Optional CRS label to inject (e.g. EPSG:26911)" },
                    "origin": { "type": "string", "description": "Optional E,N,H origin for IfcMapConversion" },
                    "scale": { "type": "number", "description": "Optional scale factor (default 1.0)" },
                    "pset_json": { "type": "string", "description": "Optional JSON file of Pset fills" },
                    "pset_csv": { "type": "string", "description": "Optional CSV file of Pset fills" },
                    "patch_log": { "type": "string", "description": "Optional JSON patch log output path" }
                }
            }
        }),
        json!({
            "name": "pcc_export_sim",
            "description": "Export a survey-locked Sim & Robotics pack into out_dir: plain-text OpenUSD (scene.usda with UsdPhysics.CollisionAPI), binary glTF 2.0 (scene.glb preserving extras.ifc_guid), ROS 2 / Nav2 occupancy grid(s) (map.pgm + map.yaml or multi-floor slices), voxelized anchor_static.laz (excluding noise classes 7, 18), sim_manifest.json, and receipt.json. Pass live:true to export the active PointCloudCraft scene.",
            "inputSchema": {
                "type": "object",
                "required": ["out_dir"],
                "properties": {
                    "out_dir": { "type": "string", "description": "Destination output directory" },
                    "cloud": { "type": "string", "description": "Optional headless point cloud path" },
                    "mesh": { "type": "string", "description": "Optional 3D reference mesh path (.obj/.glb/.gltf/.ifc)" },
                    "surface_xml": { "type": "string", "description": "Optional LandXML 1.2 TIN surface path" },
                    "build_surface": { "type": "boolean", "description": "Build bare-earth TIN surface from cloud" },
                    "z_min": { "type": "number", "description": "Nav2 lower slice bound above ground (m, default 0.15)" },
                    "z_max": { "type": "number", "description": "Nav2 upper slice bound above ground (m, default 2.0)" },
                    "resolution": { "type": "number", "description": "Nav2 map resolution (m/px, default 0.05)" },
                    "floor_z": { "type": "string", "description": "Optional comma-separated multi-floor elevations" },
                    "anchor_voxel": { "type": "number", "description": "Anchor cloud voxel size (m, default 0.10)" },
                    "exclude_classes": { "type": "string", "description": "Comma-separated excluded ASPRS classes (default 7,18)" },
                    "scene_name": { "type": "string", "description": "OpenUSD scene name" },
                    "live": { "type": "boolean", "description": "Route export to running PointCloudCraft window" }
                }
            }
        }),
    ]
}

pub(crate) fn try_handle_v14_mcp_tool(
    name: &str,
    args: &Value,
    port: u16,
) -> Option<Result<Value, String>> {
    match name {
        "pcc_export_ifc" => Some(handle_export_ifc(args, port)),
        "pcc_load_mesh" => Some(handle_load_mesh(args, port)),
        "pcc_diff_mesh" => Some(handle_diff_mesh(args, port)),
        "pcc_export_bcf" => Some(handle_export_bcf(args, port)),
        "pcc_ifc_audit" => Some(handle_ifc_audit(args, port)),
        "pcc_ifc_fix" => Some(handle_ifc_fix(args)),
        "pcc_export_sim" => Some(handle_export_sim(args, port)),
        _ => None,
    }
}

fn handle_export_ifc(args: &Value, port: u16) -> Result<Value, String> {
    if args.get("live").and_then(|v| v.as_bool()) == Some(true) {
        return send_control_request(port, "pcc.export_ifc", args.clone())
            .map_err(|e| e.to_string());
    }
    let Some(out_str) = args.get("out").and_then(|v| v.as_str()) else {
        return Err("Invalid params: expected string 'out'".into());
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
    match run_export_ifc_core(&parsed) {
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
    }
}

fn handle_load_mesh(args: &Value, port: u16) -> Result<Value, String> {
    if args.get("live").and_then(|v| v.as_bool()) == Some(true) {
        return send_control_request(port, "pcc.load_mesh", args.clone())
            .map_err(|e| e.to_string());
    }
    let Some(path) = args.get("path").and_then(|v| v.as_str()) else {
        return Err("Invalid params: expected string 'path'".into());
    };
    let mesh = load_reference_mesh(path).map_err(|e| e.to_string())?;
    Ok(json!({
        "name": mesh.name,
        "format": mesh.source_format,
        "origin_world": mesh.origin_world.to_array(),
        "vertex_count": mesh.vertices.len(),
        "triangle_count": mesh.triangles.len(),
        "element_count": mesh.elements.len(),
        "warnings": mesh.warnings,
    }))
}

fn handle_diff_mesh(args: &Value, port: u16) -> Result<Value, String> {
    if args.get("live").and_then(|v| v.as_bool()) == Some(true) {
        return send_control_request(port, "pcc.diff_mesh", args.clone())
            .map_err(|e| e.to_string());
    }
    let Some(cloud) = args.get("cloud").and_then(|v| v.as_str()) else {
        return Err("Invalid params: expected string 'cloud' (or live:true)".into());
    };
    let Some(mesh) = args.get("mesh").and_then(|v| v.as_str()) else {
        return Err("Invalid params: expected string 'mesh' (or live:true)".into());
    };
    let tol = args
        .get("tolerance")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.05);
    let max_d = args
        .get("max_distance")
        .and_then(|v| v.as_f64())
        .unwrap_or(5.0);
    let bcf_out = args
        .get("bcf_out")
        .and_then(|v| v.as_str())
        .map(PathBuf::from);
    let out_json = args
        .get("out_json")
        .and_then(|v| v.as_str())
        .map(PathBuf::from);
    let ver = BcfVersion::parse_loose(
        args.get("bcf_version")
            .and_then(|v| v.as_str())
            .unwrap_or("2.1"),
    );
    let author = args
        .get("author")
        .and_then(|v| v.as_str())
        .unwrap_or("PointCloudCraft");
    let max_topics = args
        .get("max_topics")
        .and_then(|v| v.as_u64())
        .unwrap_or(50) as usize;

    let cloud_path = PathBuf::from(cloud);
    let mesh_path = PathBuf::from(mesh);
    let out_cloud = args
        .get("out_cloud")
        .and_then(|v| v.as_str())
        .map(PathBuf::from);
    let bake_rgb = args
        .get("bake_rgb")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if bake_rgb && out_cloud.is_none() {
        return Err("Invalid params: 'bake_rgb: true' requires 'out_cloud'".into());
    }
    let (res, bcf_summary, receipt_path) = run_mesh_diff_core_with_export(
        &MeshDiffRequest {
            cloud_path: &cloud_path,
            mesh_path: &mesh_path,
            tolerance: tol,
            max_dist: max_d,
            bcf_out: bcf_out.as_deref(),
            bcf_version: ver,
            out_json: out_json.as_deref(),
            author,
            max_topics,
        },
        out_cloud.as_deref(),
        bake_rgb,
    )
    .map_err(|e| e.to_string())?;
    Ok(json!({
        "summary": res.summary,
        "qa_flag_count": res.qa_flags.len(),
        "bcf": bcf_summary,
        "out_cloud": out_cloud.as_ref().map(|p| p.display().to_string()),
        "bake_rgb": bake_rgb,
        "scalar_fields": out_cloud.as_ref().map(|_| vec!["mesh_diff_signed", "mesh_diff_abs", "mesh_diff_element_idx"]),
        "receipt_path": receipt_path.display().to_string(),
    }))
}

fn handle_export_bcf(args: &Value, port: u16) -> Result<Value, String> {
    if args.get("live").and_then(|v| v.as_bool()) == Some(true) {
        return send_control_request(port, "pcc.export_bcf", args.clone())
            .map_err(|e| e.to_string());
    }
    let Some(out_str) = args.get("out").and_then(|v| v.as_str()) else {
        return Err("Invalid params: expected string 'out'".into());
    };
    let parsed = ExportBcfArgs {
        out: PathBuf::from(out_str),
        cloud: args
            .get("cloud")
            .and_then(|v| v.as_str())
            .map(PathBuf::from),
        mesh: args.get("mesh").and_then(|v| v.as_str()).map(PathBuf::from),
        qa_flags: args
            .get("qa_flags")
            .and_then(|v| v.as_str())
            .map(PathBuf::from),
        version: args
            .get("version")
            .and_then(|v| v.as_str())
            .unwrap_or("2.1")
            .to_string(),
        tolerance: args
            .get("tolerance")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.05),
        max_dist: args
            .get("max_distance")
            .and_then(|v| v.as_f64())
            .unwrap_or(5.0),
        max_topics: args
            .get("max_topics")
            .and_then(|v| v.as_u64())
            .unwrap_or(50) as usize,
        author: args
            .get("author")
            .and_then(|v| v.as_str())
            .unwrap_or("PointCloudCraft")
            .to_string(),
    };
    let (summary, receipt_path) = run_export_bcf_core(&parsed).map_err(|e| e.to_string())?;
    Ok(json!({
        "bcf": summary,
        "receipt_path": receipt_path.display().to_string(),
    }))
}

fn handle_ifc_audit(args: &Value, port: u16) -> Result<Value, String> {
    if args.get("live").and_then(|v| v.as_bool()) == Some(true) {
        return send_control_request(port, "pcc.ifc_audit", args.clone())
            .map_err(|e| e.to_string());
    }
    let Some(ifc) = args.get("ifc").and_then(|v| v.as_str()) else {
        return Err("Invalid params: expected string 'ifc'".into());
    };
    let parsed = IfcAuditArgs {
        ifc: PathBuf::from(ifc),
        ids: args.get("ids").and_then(|v| v.as_str()).map(PathBuf::from),
        expected_unit: args
            .get("expected_unit")
            .and_then(|v| v.as_str())
            .map(String::from),
        out_json: args
            .get("out_json")
            .and_then(|v| v.as_str())
            .map(PathBuf::from),
        out_html: args
            .get("out_html")
            .and_then(|v| v.as_str())
            .map(PathBuf::from),
        bcf_out: args
            .get("bcf_out")
            .and_then(|v| v.as_str())
            .map(PathBuf::from),
        bcf_version: args
            .get("bcf_version")
            .and_then(|v| v.as_str())
            .unwrap_or("2.1")
            .to_string(),
        max_issues: args
            .get("max_issues")
            .and_then(|v| v.as_u64())
            .unwrap_or(50) as usize,
    };
    let rep = run_ifc_audit_core(&parsed).map_err(|e| e.to_string())?;
    serde_json::to_value(rep).map_err(|e| e.to_string())
}

fn handle_ifc_fix(args: &Value) -> Result<Value, String> {
    let Some(ifc) = args.get("ifc").and_then(|v| v.as_str()) else {
        return Err("Invalid params: expected string 'ifc'".into());
    };
    let Some(out) = args.get("out").and_then(|v| v.as_str()) else {
        return Err("Invalid params: expected string 'out'".into());
    };
    let parsed = IfcFixArgs {
        ifc: PathBuf::from(ifc),
        out: PathBuf::from(out),
        fix_guids: args
            .get("fix_guids")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
        crs: args.get("crs").and_then(|v| v.as_str()).map(String::from),
        origin: args
            .get("origin")
            .and_then(|v| v.as_str())
            .map(String::from),
        scale: args.get("scale").and_then(|v| v.as_f64()).unwrap_or(1.0),
        pset_json: args
            .get("pset_json")
            .and_then(|v| v.as_str())
            .map(PathBuf::from),
        pset_csv: args
            .get("pset_csv")
            .and_then(|v| v.as_str())
            .map(PathBuf::from),
        patch_log: args
            .get("patch_log")
            .and_then(|v| v.as_str())
            .map(PathBuf::from),
    };
    let (log, receipt_path) = run_ifc_fix_core(&parsed).map_err(|e| e.to_string())?;
    Ok(json!({
        "patch_log": log,
        "receipt_path": receipt_path.display().to_string(),
    }))
}

fn handle_export_sim(args: &Value, port: u16) -> Result<Value, String> {
    if args.get("live").and_then(|v| v.as_bool()) == Some(true) {
        return send_control_request(port, "pcc.export_sim", args.clone())
            .map_err(|e| e.to_string());
    }
    let Some(out_dir) = args.get("out_dir").and_then(|v| v.as_str()) else {
        return Err("Invalid params: expected string 'out_dir'".into());
    };
    let parsed = ExportSimArgs {
        out_dir: PathBuf::from(out_dir),
        cloud: args
            .get("cloud")
            .and_then(|v| v.as_str())
            .map(PathBuf::from),
        mesh: args.get("mesh").and_then(|v| v.as_str()).map(PathBuf::from),
        surface_xml: args
            .get("surface_xml")
            .and_then(|v| v.as_str())
            .map(PathBuf::from),
        build_surface: args
            .get("build_surface")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
        z_min: args.get("z_min").and_then(|v| v.as_f64()).unwrap_or(0.15),
        z_max: args.get("z_max").and_then(|v| v.as_f64()).unwrap_or(2.0),
        resolution: args
            .get("resolution")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.05),
        floor_z: args
            .get("floor_z")
            .and_then(|v| v.as_str())
            .map(String::from),
        anchor_voxel: args
            .get("anchor_voxel")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.10),
        exclude_classes: args
            .get("exclude_classes")
            .and_then(|v| v.as_str())
            .unwrap_or("7,18")
            .to_string(),
        scene_name: args
            .get("scene_name")
            .and_then(|v| v.as_str())
            .unwrap_or("PointCloudCraftSim")
            .to_string(),
    };
    let summary = run_export_sim_core(&parsed).map_err(|e| e.to_string())?;
    serde_json::to_value(summary).map_err(|e| e.to_string())
}
