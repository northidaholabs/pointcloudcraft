#![recursion_limit = "256"]

mod bim_audit_cmd;
mod bim_cmd;
mod bim_mcp;
mod bim_mesh_cmd;
mod bim_sim_cmd;
mod bug_report;
mod clearance_raster_cmd;
mod cli;
mod commands;
mod corridor_cmd;
mod crop_cmd;
mod crop_mcp;
mod gcp_cmd;
mod ground_align_cmd;
mod scalar_mcp;
mod scene_cmd;
mod scene_mcp;
mod subsample_cmd;
mod subsample_mcp;
mod v12_mcp;
mod volume_diff_cmd;

use pcc_core::{audit_scan, control_port_from_env, send_control_request, PointCloud};
#[cfg(test)]
use pcc_core::{normalize_control_method, parse_ctl_params};
use serde_json::{json, Value};
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    cli::run(|| commands::run_mcp_stdio(handle_mcp_line))
}

use commands::mcp_tool_result;

/// Process a single JSON-RPC 2.0 line for MCP.
fn handle_mcp_line(line: &str) -> Option<Value> {
    if line.trim().is_empty() {
        return None;
    }
    let req: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(_) => {
            return Some(json!({
                "jsonrpc": "2.0",
                "id": null,
                "error": { "code": -32700, "message": "Parse error" }
            }));
        }
    };

    if !req.is_object() {
        return Some(json!({
            "jsonrpc": "2.0",
            "id": null,
            "error": { "code": -32600, "message": "Invalid Request" }
        }));
    }

    let id = req.get("id")?.clone();
    let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");

    let resp = match method {
        "initialize" => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {
                    "name": "pointcloudcraft",
                    "version": env!("CARGO_PKG_VERSION")
                },
                "capabilities": { "tools": {} }
            }
        }),
        "tools/list" => {
            let mut resp = json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "tools": [
                {
                    "name": "pcc_inspect_cloud",
                    "description": "Headlessly inspect a local point cloud (.las/.laz/.e57/.xyz/.txt/.csv/.asc/.pts, or synthetic demo corridor if path omitted) and return CRS, f64 bounds, point count, and ASPRS class counts.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string", "description": "Optional path to local .las/.laz/.e57/.xyz/.txt/.csv/.asc/.pts file" }
                        }
                    }
                },
                {
                    "name": "pcc_audit_scan",
                    "description": "Run a deterministic pre-drafting quality audit (1-unit grid density, P10 density and CRS warnings) on a local .las/.laz/.e57/.xyz/.txt/.csv/.asc/.pts file.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string", "description": "Optional path to local .las/.laz/.e57/.xyz/.txt/.csv/.asc/.pts file" }
                        }
                    }
                },
                {
                    "name": "pcc_live_state",
                    "description": "Read the live state of a running PointCloudCraft desktop window (cloud, CRS, lens, profile station, QA flags).",
                    "inputSchema": { "type": "object", "properties": {} }
                },
                {
                    "name": "pcc_live_audit",
                    "description": "Run a deterministic scan quality audit on the cloud currently loaded in the live PointCloudCraft window.",
                    "inputSchema": { "type": "object", "properties": {} }
                },
                {
                    "name": "pcc_live_open",
                    "description": "Open a local .las/.laz/.e57/.xyz/.txt/.csv/.asc/.pts file (or demo:true) in the live PointCloudCraft desktop window.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "demo": { "type": "boolean" }
                        }
                    }
                },
                {
                    "name": "pcc_append_clouds",
                    "description": "Append one or more .las/.laz/.ply/.tzf/.xyz/.txt/.csv/.asc/.pts point cloud tiles into the live composite cloud in shared f64 origin_world coordinates.",
                    "inputSchema": {
                        "type": "object",
                        "required": ["paths"],
                        "properties": {
                            "paths": { "type": "array", "items": { "type": "string" } }
                        }
                    }
                },
                {
                    "name": "pcc_live_view",
                    "description": "Control the live PointCloudCraft 3D viewport (lens, intensity_range: [min,max], intensity_colormap: grayscale|paint|ironbow, edl: bool, point_size: 1-8, auto_point_size: bool, orthographic: bool, ground_road_preset: bool, hide_noise: bool, sor_filter: bool, slice_enabled: bool, slice_z: [zmin,zmax], road_z_slab: bool, highlight_class, hidden_classes, hidden_overlay_layers, qa_status_filter, show_grid, camera: top|top_ortho|iso|front|fit, focus_qa, sync_3d, step_profile).",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "lens": { "type": "string" },
                            "intensity_range": { "type": "array", "items": { "type": "number" }, "description": "Intensity contrast stretch [min, max] with 0.0 <= min <= max - 0.02 and max <= 1.0" },
                            "intensity_colormap": { "type": "string", "enum": ["grayscale", "paint", "ironbow"], "description": "GPU intensity colormap ramp ('paint' defaults intensity_range to [0.20, 0.72] and edl to false unless overridden)" },
                            "edl": { "type": "boolean", "description": "Enable/disable Eye-Dome Lighting" },
                            "point_size": { "type": "number", "description": "Manual point size in logical pixels (1.0-8.0)" },
                            "auto_point_size": { "type": "boolean", "description": "Enable/disable zoom-adaptive point sizing" },
                            "orthographic": { "type": "boolean", "description": "Toggle true Orthographic projection (zero perspective tilt)" },
                            "ground_road_preset": { "type": "boolean", "description": "true: isolate ASPRS Ground (2) + Road (11); false: show all classes" },
                            "hide_noise": { "type": "boolean", "description": "true: hide ASPRS Low/High Noise classes (7, 18); false: restore them" },
                            "sor_filter": { "type": "boolean", "description": "true: run & hide Statistical Outlier Removal (k-NN spray/multipath filter); false: show all" },
                            "slice_enabled": { "type": "boolean", "description": "Enable/disable 3D clip box" },
                            "slice_z": { "type": "array", "items": { "type": "number" }, "description": "Z clip bounds [z_min, z_max] in local meters (resets X/Y to cloud bounds and clamps to Z bounds)" },
                            "road_z_slab": { "type": "boolean", "description": "true: ground-anchored road elevation Z-slab (-0.45 m .. +0.65 m); false: disable clip box" },
                            "highlight_class": { "description": "ASPRS class code (0-255), friendly name ('poles', 'ground', 'road', 'veg', 'building', 'water', 'wire', 'clear'), or null to clear spotlight" },
                            "hidden_classes": { "type": "array", "items": { "type": "integer" }, "description": "ASPRS class codes (0-31) to hide on GPU (empty array shows all classes)" },
                            "hidden_overlay_layers": { "type": "array", "items": { "type": "string" }, "description": "CAD/QA layer names to hide from 3D overlay, 3D pins, and QA queue" },
                            "qa_status_filter": { "type": "string", "description": "Filter Glass-Box QA queue & 3D pins by status: all | pending | accepted | rejected" },
                            "show_grid": { "type": "boolean", "description": "Toggle ground reference grid visibility" },
                            "camera": { "type": "string", "description": "top | top_ortho | iso | front | fit" },
                            "focus_qa": { "type": "string" },
                            "sync_3d": { "type": "boolean" },
                            "step_profile": { "type": "number" }
                        }
                    }
                },
                {
                    "name": "pcc_live_screenshot",
                    "description": "Capture a PNG screenshot of the live PointCloudCraft window to a local path for visual inspection.",
                    "inputSchema": {
                        "type": "object",
                        "required": ["out"],
                        "properties": {
                            "out": { "type": "string", "description": "Destination .png file path" }
                        }
                    }
                },
                {
                    "name": "pcc_extract",
                    "description": "Extract 3D CAD features ('corridor' = Roadway Extraction AI, 'canopy' = Canopy & Tree AI) on the loaded cloud. Strictly local-only by default (127.0.0.1:8787, never silently uploads NDA files); pass target:'cloud' only with explicit opt-in.",
                    "inputSchema": {
                        "type": "object",
                        "required": ["workflow"],
                        "properties": {
                            "workflow": { "type": "string", "description": "corridor | canopy" },
                            "target": { "type": "string", "description": "local (default) | cloud | auto" },
                            "force": { "type": "boolean", "description": "Override workflow-vs-scan domain mismatch pre-flight guard" }
                        }
                    }
                },
                {
                    "name": "pcc_run_narrow_ai",
                    "description": "Run a North Idaho Labs Narrow AI workflow ('corridor' = Roadway Extraction AI, 'canopy' = Canopy & Tree AI) on the cloud currently loaded in PointCloudCraft (target defaults strictly to local; pass target:'cloud' only for explicit opt-in).",
                    "inputSchema": {
                        "type": "object",
                        "required": ["workflow"],
                        "properties": {
                            "workflow": { "type": "string", "description": "corridor | canopy" },
                            "target": { "type": "string", "description": "local (default) | cloud | auto" },
                            "force": { "type": "boolean", "description": "Override workflow-vs-scan domain mismatch pre-flight guard" }
                        }
                    }
                },
                {
                    "name": "pcc_batch_submit",
                    "description": "Submit a FIFO batch queue of .las/.laz tiles and Narrow AI workflows ('corridor', 'canopy') to the live PointCloudCraft desktop window.",
                    "inputSchema": {
                        "type": "object",
                        "required": ["files", "workflows"],
                        "properties": {
                            "files": { "type": "array", "items": { "type": "string" } },
                            "workflows": { "type": "array", "items": { "type": "string" } },
                            "target": { "type": "string", "description": "local (default) | cloud | auto" }
                        }
                    }
                },
                {
                    "name": "pcc_batch_status",
                    "description": "Inspect the live FIFO Batch Queue status (queued/running/completed/failed items) in PointCloudCraft.",
                    "inputSchema": { "type": "object", "properties": {} }
                },
                {
                    "name": "pcc_load_overlay",
                    "description": "Overlay an extracted 3D DXF file, North Idaho Labs qa_flags.json, and/or ASPRS classification grid (*-asprs-grid.bin; auto-discovered beside dxf_path if omitted) onto the live viewport.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "dxf_path": { "type": "string", "description": "Path to 3D .dxf file" },
                            "qa_json_path": { "type": "string", "description": "Path to corridor.deliver qa_flags.json" },
                            "asprs_grid_path": { "type": "string", "description": "Optional path to PCCASPR1 *-asprs-grid.bin file" }
                        }
                    }
                },
                {
                    "name": "pcc_measure",
                    "description": "Measure exact f64 3D slope/horizontal distance, delta-Z, grade%, 2D polygon area, cloud-to-DXF offset, and 2D cross-section profile DXF overlay/measurement (pass p1+p2, points array, nearest_dxf_from + optional layer, profile_slice / profile_p1+profile_p2 / snap_dxf / clear_profile_measure, measure_mode, dxf_snap, clear:true, or {} to read active UI measurements).",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "p1": { "type": "array", "items": { "type": "number" } },
                            "p2": { "type": "array", "items": { "type": "number" } },
                            "points": { "type": "array", "items": { "type": "array", "items": { "type": "number" } } },
                            "nearest_dxf_from": { "type": "array", "items": { "type": "number" }, "description": "World [x, y, z] point to project onto nearest visible DXF line/point (ignores slice box)" },
                            "layer": { "type": "string", "description": "Optional DXF layer filter for nearest_dxf_from" },
                            "offset_mode": { "type": "string", "enum": ["xy", "3d"], "description": "Projection mode for nearest_dxf_from: 'xy' (default, exact plan offset) or '3d'" },
                            "snap_from_cloud": { "type": "boolean", "description": "Snap nearest_dxf_from to the nearest visible cloud return first (respects slice box if enabled)" },
                            "focus": { "type": "boolean", "description": "Focus viewport camera on measured midpoint (nearest_dxf_from)" },
                            "focus_distance": { "type": "number", "description": "Camera distance in meters when focus is true (default 5.0)" },
                            "measure_mode": { "type": "boolean" },
                            "dxf_snap": { "type": "boolean" },
                            "show_in_ui": { "type": "boolean", "description": "Show nearest_dxf_from segment in the live UI (default true)" },
                            "clear_first": { "type": "boolean", "description": "Clear existing measure points before adding nearest_dxf_from (default false)" },
                            "set_ui_points": { "type": "array", "items": { "type": "array", "items": { "type": "number" } } },
                            "clear": { "type": "boolean" },
                            "profile_slice": { "type": "boolean", "description": "Inspect/measure inside the active 2D cross-section profile DXF overlay" },
                            "profile_p1": { "type": "array", "minItems": 2, "maxItems": 2, "items": { "type": "number" }, "description": "First [cross, z] point in active 2D profile" },
                            "profile_p2": { "type": "array", "minItems": 2, "maxItems": 2, "items": { "type": "number" }, "description": "Second [cross, z] point in active 2D profile" },
                            "snap_dxf": { "type": "boolean", "description": "Snap profile_p1/profile_p2 to nearest DXF piercing/vertex marker within tight tolerance when DXF overlay is enabled (default true)" },
                            "clear_profile_measure": { "type": "boolean", "description": "Clear 2D profile measurement points" }
                        }
                    }
                },
                {
                    "name": "pcc_draft_polyline",
                    "description": "Add a manual 3D polyline to the live PointCloudCraft DXF draft layer, or undo/redo/clear drafted linework.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "layer": { "type": "string", "description": "R12 DXF layer name (e.g. CURB, EDGE_OF_PAVEMENT)" },
                            "vertices": { "type": "array", "items": { "type": "array", "items": { "type": "number" } } },
                            "closed": { "type": "boolean", "description": "Close polygon (requires >= 3 vertices; exports DXF R12 flag 70=9)" },
                            "undo": { "type": "boolean" },
                            "redo": { "type": "boolean" },
                            "clear": { "type": "boolean" }
                        }
                    }
                },
                {
                    "name": "pcc_profile_section",
                    "description": "Set an arbitrary-bearing 2D cross-section alignment (origin_xy, azimuth_deg, station, depth, half_width, or 2-point p1/p2 baseline defaulting station to midpoint; do not combine p1/p2 with azimuth_deg or origin_xy), reset:true to return to Station X, or {} to query. origin_xy, p1, and p2 are f64 world coordinates by default (coord_space:'world', subtracting cloud origin_world in f64); pass coord_space:'local' for local cloud coordinates.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "coord_space": { "type": "string", "enum": ["world", "local"], "description": "Coordinate space for origin_xy, p1, p2 (default 'world' in f64; subtracts origin_world)" },
                            "origin_xy": { "type": "array", "items": { "type": "number" }, "description": "Baseline origin [x, y] (f64 world by default, or local)" },
                            "azimuth_deg": { "type": "number" },
                            "station": { "type": "number" },
                            "depth": { "type": "number" },
                            "half_width": { "type": "number" },
                            "p1": { "type": "array", "items": { "type": "number" }, "description": "Baseline start [x, y] (f64 world by default, or local)" },
                            "p2": { "type": "array", "items": { "type": "number" }, "description": "Baseline end [x, y] (f64 world by default, or local)" },
                            "reset": { "type": "boolean" }
                        }
                    }
                },
                {
                    "name": "pcc_save_workspace",
                    "description": "Save the current PointCloudCraft workspace (camera, class visibility, grid, QA decisions, drafted polylines) to a .pcc.json file.",
                    "inputSchema": {
                        "type": "object",
                        "required": ["path"],
                        "properties": {
                            "path": { "type": "string", "description": "Destination .pcc.json file path" }
                        }
                    }
                },
                {
                    "name": "pcc_load_workspace",
                    "description": "Restore a saved PointCloudCraft .pcc.json workspace file into the live desktop window.",
                    "inputSchema": {
                        "type": "object",
                        "required": ["path"],
                        "properties": {
                            "path": { "type": "string", "description": "Path to .pcc.json workspace file" }
                        }
                    }
                },
                {
                    "name": "pcc_review_feature",
                    "description": "Punchcard Feature Review control: switch tab ('qa'|'features'), punch action ('accept'|'reject'|'next'|'prev'), jump to a specific feature ('focus_id'), list visible features ('list': true), add a human-verified 3D point ({layer, pos:[x,y,z]}), or pass {} to inspect per-layer punchcard progress.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "tab": { "type": "string", "description": "qa | features" },
                            "action": { "type": "string", "description": "accept | reject | next | prev" },
                            "focus_id": { "type": "string", "description": "Jump camera & halo directly to a specific feature_id" },
                            "list": { "type": "boolean", "description": "Include up to 200 visible review features in the response" },
                            "add_point": {
                                "type": "object",
                                "properties": {
                                    "layer": { "type": "string" },
                                    "pos": { "type": "array", "items": { "type": "number" } }
                                }
                            }
                        }
                    }
                },
                {
                    "name": "pcc_edit_feature",
                    "description": "Edit 3D survey polylines, point assets (POLE/SIGN/SIGNAL), and QA flags inline with full Undo/Redo: move_vertex, delete_vertex, split, join, reassign_layer, move_point, reclassify_point, move_qa_flag, reclassify_qa_flag, or move_qa_vertex.",
                    "inputSchema": {
                        "type": "object",
                        "required": ["action"],
                        "properties": {
                            "action": { "type": "string", "description": "move_vertex | delete_vertex | split | join | reassign_layer | move_point | reclassify_point | move_qa_flag | reclassify_qa_flag | move_qa_vertex" },
                            "target": { "type": "string", "description": "overlay | drafted (polylines) or overlay | added (points)" },
                            "poly_idx": { "type": "integer", "description": "Polyline index (for move_vertex, delete_vertex, split, reassign_layer)" },
                            "point_idx": { "type": "integer", "description": "Point asset index (for move_point, reclassify_point)" },
                            "flag_id": { "type": "string", "description": "QA flag ID such as QA-001 (for move_qa_flag, reclassify_qa_flag, move_qa_vertex)" },
                            "flag_idx": { "type": "integer", "description": "Alternative 0-based QA flag index" },
                            "vertex_idx": { "type": "integer", "description": "Vertex index (for move_vertex, delete_vertex, split, move_qa_vertex)" },
                            "pos": { "type": "array", "items": { "type": "number" }, "description": "New [x, y, z] f64 world coordinates (for move_vertex, move_point)" },
                            "pos_local": { "type": "array", "items": { "type": "number" }, "description": "New [x, y, z] local coordinates (for move_qa_flag, move_qa_vertex)" },
                            "pos_world": { "type": "array", "items": { "type": "number" }, "description": "New [x, y, z] f64 world coordinates (alternative for move_qa_flag, move_qa_vertex)" },
                            "poly_a": { "type": "integer", "description": "First polyline index (for join)" },
                            "poly_b": { "type": "integer", "description": "Second polyline index (for join)" },
                            "layer": { "type": "string", "description": "New R12-safe DXF layer name (for reassign_layer, reclassify_point, reclassify_qa_flag)" }
                        }
                    }
                },
                {
                    "name": "pcc_fence_edit",
                    "description": "Apply a 2D world-XY polygon fence edit to visible cloud points (respecting class_mask and slice box) with exact reversible Undo/Redo. hide_inside performs Hide Inside (→ Class 7 Noise) and hide_outside performs Crop Outside (→ Class 7 Noise; points remain in cloud & exports unless masked) rather than permanently deleting points.",
                    "inputSchema": {
                        "type": "object",
                        "required": ["action"],
                        "properties": {
                            "action": { "type": "string", "enum": ["reclassify", "hide_inside", "hide_outside", "undo"], "description": "Fence edit action" },
                            "polygon_xy": { "type": "array", "maxItems": pcc_core::MAX_FENCE_VERTICES, "items": { "type": "array", "items": { "type": "number" } }, "description": "2D world-XY polygon vertices [[x, y], ...] (3..=10000 finite vertices; omitted for undo)" },
                            "target_class": { "type": "integer", "minimum": 0, "maximum": 31, "description": "Target ASPRS classification (0..=31) for action 'reclassify'" }
                        }
                    }
                },
                {
                    "name": "pcc_adapt_local",
                    "description": "Fine-tune a local site adapter from the current cloud's reviewed QA pins (zero cloud upload) via POST /api/corridor/adapt.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "adapter_name": { "type": "string", "description": "Optional adapter name (defaults to sanitized cloud name)" },
                            "activate": { "type": "boolean", "description": "Activate promoted adapter as default (default true)" }
                        }
                    }
                },
                {
                    "name": "pcc_extract_native",
                    "description": "Run 1-click native ONNX corridor extraction (zero Docker, zero Python, 100% offline). Pass path (with live!=true) to extract headlessly without a GUI window, or omit path / pass live:true to extract on the live PointCloudCraft window and overlay results.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string", "description": "Optional local .las/.laz path (runs headless when provided and live!=true)" },
                            "out_dxf": { "type": "string", "description": "Optional output R12 3D .dxf file path or directory" },
                            "model_dir": { "type": "string", "description": "Optional local ONNX model directory containing model-manifest.json" },
                            "profile": { "type": "string", "description": "Sensor profile routing: auto (default) | mls | airborne" },
                            "live": { "type": "boolean", "description": "Force routing to live PointCloudCraft window even when path is provided" }
                        }
                    }
                },
                {
                    "name": "pcc_live_ui",
                    "description": "Control PointCloudCraft dialogs, panels, QA actions, class mask bits, window size, and benchmark toggles (frame_reuse, adaptive_lod, fast_orbit_lod, compute_raster, drag_res_scale, present_mode), or pass {} to query UI state.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "show_extract": { "type": "boolean" },
                            "show_mcp_connect": { "type": "boolean" },
                            "show_x9_scanner": { "type": "boolean" },
                            "extract_tab": { "type": "string", "description": "single | batch | history" },
                            "show_palette": { "type": "boolean" },
                            "show_guide": { "type": "boolean" },
                            "show_profile": { "type": "boolean" },
                            "review_tab": { "type": "string", "description": "qa | features" },
                            "qa_action": { "type": "object" },
                            "window_size": { "type": "array", "items": { "type": "number" } },
                            "reset_class_mask": { "type": "boolean" },
                            "solo_class_bits": { "type": "integer" },
                            "toggle_class_bits": { "type": "integer" },
                            "frame_reuse": { "type": "boolean", "description": "Enable or disable static-frame point render cache reuse" },
                            "adaptive_lod": { "type": "boolean", "description": "Enable or disable adaptive SSE level of detail" },
                            "fast_orbit_lod": { "type": "boolean", "description": "Enable or disable 16M-pt decimated preview while dragging" },
                            "compute_raster": { "type": "boolean", "description": "Enable or disable WGSL compute rasterizer" },
                            "drag_res_scale": { "type": "boolean", "description": "Enable or disable 1.0x HiDPI drag resolution scaling" },
                            "present_mode": { "type": "string", "enum": ["auto_vsync", "auto_no_vsync", "fifo", "mailbox", "immediate"], "description": "Save swapchain present mode for next launch" }
                        }
                    }
                },
                {
                    "name": "pcc_x9_status",
                    "description": "Query or refresh live Trimble X9 Bridge status, projects, registration verdicts, mission coverage, and next-station plan in PointCloudCraft.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "bridge_url": { "type": "string", "description": "Optional X9 bridge base URL (default http://127.0.0.1:8795/v1)" },
                            "token": { "type": "string", "description": "Optional bearer token" },
                            "project_id": { "type": "string", "description": "Optional project_id to focus" },
                            "refresh": { "type": "boolean", "description": "Probe live bridge before returning (default true)" }
                        }
                    }
                },
                {
                    "name": "pcc_x9_sync",
                    "description": "Download registered .tzf stations from the X9 Bridge, merge levelled 3D clouds into the live PointCloudCraft viewport, and place 3D station and next-station tripod markers.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "bridge_url": { "type": "string", "description": "Optional X9 bridge base URL" },
                            "token": { "type": "string", "description": "Optional bearer token" },
                            "project_id": { "type": "string", "description": "Optional project_id to sync" }
                        }
                    }
                },
                {
                    "name": "pcc_export_survey",
                    "description": "Export survey deliverables (dxf, laz, las, csv_pnezd, csv_penzd, geojson) + SHA-256 receipt.json from the live PointCloudCraft window.",
                    "inputSchema": commands::export_survey_mcp_schema()
                },
                {
                    "name": "pcc_load_gcp",
                    "description": "Import a GCP / check-shot CSV (.csv/.txt) into the live PointCloudCraft window, compute vertical residuals (bias, std_dz, RMSE_Z, NSSDA 95%), and display color-coded 3D pins.",
                    "inputSchema": gcp_cmd::mcp_input_schema()
                },
                {
                    "name": "pcc_build_surface",
                    "description": "Build a bare-earth favor-low-points TIN surface and marching-squares contours on the live PointCloudCraft window, with optional LandXML 1.2 (.xml) and 3D DXF (.dxf) export.",
                    "inputSchema": commands::build_surface_mcp_schema()
                },
                {
                    "name": "pcc_report_bug",
                    "description": "Build a redacted pcc.bug_report.v1 diagnostic bundle locally (air-gap default submit:false). Never attaches raw clouds, filenames, home paths, or tokens. Set submit:true only with explicit human approval to POST to cad.northidaholabs.com/api/corridor/bugs.",
                    "inputSchema": bug_report::mcp_input_schema()
                },
                {
                    "name": "pcc_set_units",
                    "description": "Override interpreted CRS label / source linear units (meters, us_ft, intl_ft, or 'auto'/null) and optional DXF export units ('same'/null to match source) without mutating raw source files. All fields are optional; omitted fields preserve their current values.",
                    "inputSchema": commands::set_units_input_schema()
                }
            ]
            }
            });
            if let Some(arr) = resp["result"]["tools"].as_array_mut() {
                arr.extend(v12_mcp::v12_mcp_tool_defs());
                arr.extend(bim_mcp::v14_mcp_tool_defs());
                arr.push(subsample_mcp::subsample_mcp_tool_def());
                arr.extend(crop_mcp::crop_mcp_tool_defs());
                arr.extend(scalar_mcp::scalar_mcp_tool_defs());
                arr.extend(scene_mcp::scene_mcp_tool_defs());
            }
            resp
        }
        "tools/call" => {
            let Some(params) = req.get("params").and_then(|p| p.as_object()) else {
                return Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32602, "message": "Invalid params: missing params object" }
                }));
            };
            let Some(name) = params.get("name").and_then(|n| n.as_str()) else {
                return Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32602, "message": "Invalid params: missing tool name" }
                }));
            };
            let args_val = match params.get("arguments") {
                None | Some(Value::Null) => json!({}),
                Some(v) if v.is_object() => v.clone(),
                Some(_) => {
                    return Some(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32602, "message": "Invalid params: 'arguments' must be an object" }
                    }));
                }
            };

            let port = control_port_from_env();
            match name {
                "pcc_inspect_cloud" | "pcc_audit_scan" => {
                    let path = match args_val.get("path") {
                        None | Some(Value::Null) => None,
                        Some(Value::String(s)) => Some(PathBuf::from(s)),
                        Some(_) => {
                            return Some(json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "error": { "code": -32602, "message": "Invalid params: 'path' must be a string" }
                            }));
                        }
                    };
                    let cloud_res = match path {
                        Some(p) => PointCloud::from_las_path(&p),
                        None => Ok(PointCloud::demo_corridor()),
                    };
                    let out = cloud_res.map_err(|e| e.to_string()).and_then(|c| {
                        if name == "pcc_audit_scan" {
                            serde_json::to_value(audit_scan(&c)).map_err(|e| e.to_string())
                        } else {
                            serde_json::to_value(c.summary()).map_err(|e| e.to_string())
                        }
                    });
                    mcp_tool_result(id, out)
                }
                "pcc_live_state" => mcp_tool_result(
                    id,
                    send_control_request(port, "pcc.state", json!({})).map_err(|e| e.to_string()),
                ),
                "pcc_live_audit" => mcp_tool_result(
                    id,
                    send_control_request(port, "pcc.audit", json!({})).map_err(|e| e.to_string()),
                ),
                "pcc_live_open" => mcp_tool_result(
                    id,
                    send_control_request(port, "pcc.open", args_val).map_err(|e| e.to_string()),
                ),
                "pcc_append_clouds" => mcp_tool_result(
                    id,
                    send_control_request(port, "pcc.append_clouds", args_val)
                        .map_err(|e| e.to_string()),
                ),
                "pcc_live_view" => mcp_tool_result(
                    id,
                    send_control_request(port, "pcc.view", args_val).map_err(|e| e.to_string()),
                ),
                "pcc_live_screenshot" => mcp_tool_result(
                    id,
                    send_control_request(port, "pcc.screenshot", args_val)
                        .map_err(|e| e.to_string()),
                ),
                "pcc_live_ui" => mcp_tool_result(
                    id,
                    send_control_request(port, "pcc.ui", args_val).map_err(|e| e.to_string()),
                ),
                "pcc_x9_status" => mcp_tool_result(
                    id,
                    send_control_request(port, "pcc.x9_status", args_val)
                        .map_err(|e| e.to_string()),
                ),
                "pcc_x9_sync" => mcp_tool_result(
                    id,
                    send_control_request(port, "pcc.x9_sync", args_val).map_err(|e| e.to_string()),
                ),
                "pcc_extract" => mcp_tool_result(
                    id,
                    send_control_request(port, "pcc.extract", args_val).map_err(|e| e.to_string()),
                ),
                "pcc_run_narrow_ai" => mcp_tool_result(
                    id,
                    send_control_request(port, "pcc.run_ai", args_val).map_err(|e| e.to_string()),
                ),
                "pcc_batch_submit" => mcp_tool_result(
                    id,
                    send_control_request(port, "pcc.batch_submit", args_val)
                        .map_err(|e| e.to_string()),
                ),
                "pcc_batch_status" => mcp_tool_result(
                    id,
                    send_control_request(port, "pcc.batch_status", json!({}))
                        .map_err(|e| e.to_string()),
                ),
                "pcc_load_overlay" => mcp_tool_result(
                    id,
                    send_control_request(port, "pcc.load_overlay", args_val)
                        .map_err(|e| e.to_string()),
                ),
                "pcc_measure" => mcp_tool_result(
                    id,
                    send_control_request(port, "pcc.measure", args_val).map_err(|e| e.to_string()),
                ),
                "pcc_draft_polyline" => mcp_tool_result(
                    id,
                    send_control_request(port, "pcc.draft", args_val).map_err(|e| e.to_string()),
                ),
                "pcc_profile_section" => mcp_tool_result(
                    id,
                    send_control_request(port, "pcc.profile_section", args_val)
                        .map_err(|e| e.to_string()),
                ),
                "pcc_save_workspace" => mcp_tool_result(
                    id,
                    send_control_request(port, "pcc.save_workspace", args_val)
                        .map_err(|e| e.to_string()),
                ),
                "pcc_load_workspace" => mcp_tool_result(
                    id,
                    send_control_request(port, "pcc.load_workspace", args_val)
                        .map_err(|e| e.to_string()),
                ),
                "pcc_review_feature" => mcp_tool_result(
                    id,
                    send_control_request(port, "pcc.review", args_val).map_err(|e| e.to_string()),
                ),
                "pcc_edit_feature" => mcp_tool_result(
                    id,
                    send_control_request(port, "pcc.edit", args_val).map_err(|e| e.to_string()),
                ),
                "pcc_fence_edit" => {
                    let too_many = args_val
                        .get("polygon_xy")
                        .and_then(|v| v.as_array())
                        .is_some_and(|a| a.len() > pcc_core::MAX_FENCE_VERTICES);
                    let res = if too_many {
                        Err(pcc_core::ERR_TOO_MANY_FENCE_VERTICES.to_string())
                    } else {
                        send_control_request(port, "pcc.fence_edit", args_val)
                            .map_err(|e| e.to_string())
                    };
                    mcp_tool_result(id, res)
                }
                "pcc_adapt_local" => mcp_tool_result(
                    id,
                    send_control_request(port, "pcc.adapt", args_val).map_err(|e| e.to_string()),
                ),
                "pcc_export_survey" => mcp_tool_result(
                    id,
                    send_control_request(port, "pcc.export_survey", args_val)
                        .map_err(|e| e.to_string()),
                ),
                "pcc_load_gcp" => mcp_tool_result(
                    id,
                    send_control_request(port, "pcc.load_gcp", args_val).map_err(|e| e.to_string()),
                ),
                "pcc_build_surface" => mcp_tool_result(
                    id,
                    send_control_request(port, "pcc.build_surface", args_val)
                        .map_err(|e| e.to_string()),
                ),
                "pcc_report_bug" => {
                    mcp_tool_result(id, bug_report::run_mcp_report_bug(&args_val, port))
                }
                "pcc_set_units" => mcp_tool_result(
                    id,
                    send_control_request(port, "pcc.set_units", args_val)
                        .map_err(|e| e.to_string()),
                ),
                "pcc_extract_native" => {
                    let parsed = match commands::parse_extract_native_mcp_args(&args_val) {
                        Ok(p) => p,
                        Err(msg) => {
                            return Some(json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "error": { "code": -32602, "message": msg }
                            }));
                        }
                    };
                    if let (Some(cloud_path), false) = (&parsed.path, parsed.live == Some(true)) {
                        mcp_tool_result(
                            id,
                            commands::run_headless_extract_native_mcp(
                                cloud_path,
                                parsed.out_dxf.as_deref(),
                                parsed.model_dir.as_deref(),
                                parsed.profile.as_deref(),
                            ),
                        )
                    } else {
                        let mut rpc_args = serde_json::Map::new();
                        if let Some(p) = parsed.path {
                            rpc_args.insert("cloud_path".into(), json!(p.display().to_string()));
                        }
                        if let Some(o) = parsed.out_dxf {
                            rpc_args.insert("out_dxf".into(), json!(o.display().to_string()));
                        }
                        if let Some(m) = parsed.model_dir {
                            rpc_args.insert("model_dir".into(), json!(m.display().to_string()));
                        }
                        if let Some(pr) = parsed.profile {
                            rpc_args.insert("profile".into(), json!(pr));
                        }
                        mcp_tool_result(
                            id,
                            send_control_request(
                                port,
                                "pcc.extract_native",
                                Value::Object(rpc_args),
                            )
                            .map_err(|e| e.to_string()),
                        )
                    }
                }
                other => {
                    match v12_mcp::try_handle_v12_mcp_tool(other, &args_val, port)
                        .or_else(|| bim_mcp::try_handle_v14_mcp_tool(other, &args_val, port))
                        .or_else(|| {
                            subsample_mcp::try_handle_subsample_mcp_tool(other, &args_val, port)
                        })
                        .or_else(|| crop_mcp::try_handle_crop_mcp_tool(other, &args_val, port))
                        .or_else(|| scalar_mcp::try_handle_scalar_mcp_tool(other, &args_val, port))
                        .or_else(|| scene_mcp::try_handle_scene_mcp_tool(other, &args_val, port))
                    {
                        Some(res) => mcp_tool_result(id, res),
                        None => json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "error": { "code": -32601, "message": format!("Unknown tool: {}", name) }
                        }),
                    }
                }
            }
        }
        _ => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": -32601, "message": format!("Method not found: {}", method) }
        }),
    };
    Some(resp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_notifications_produce_no_reply_and_bad_json_returns_32700() {
        assert!(
            handle_mcp_line(r#"{"jsonrpc":"2.0","method":"notifications/cancelled"}"#).is_none()
        );
        assert!(
            handle_mcp_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#).is_none()
        );

        let err = handle_mcp_line("{not valid json").unwrap();
        assert_eq!(err["error"]["code"], -32700);
        assert!(err["id"].is_null());

        let invalid = handle_mcp_line("[]").unwrap();
        assert_eq!(invalid["error"]["code"], -32600);
        assert!(invalid["id"].is_null());

        let list = handle_mcp_line(r#"{"jsonrpc":"2.0","id":7,"method":"tools/list"}"#).unwrap();
        assert_eq!(list["id"], 7);
        let tools = list["result"]["tools"].as_array().unwrap();
        assert!(tools.len() >= 14);
        assert!(tools.iter().any(|t| t["name"] == "pcc_extract"
            && t["description"]
                .as_str()
                .unwrap_or("")
                .contains("local-only by default")));
        assert!(tools.iter().any(|t| {
            t["name"] == "pcc_audit_scan"
                && t["description"]
                    .as_str()
                    .unwrap_or("")
                    .contains("1-unit grid density, P10 density and CRS warnings")
                && !t["description"]
                    .as_str()
                    .unwrap_or("")
                    .to_ascii_lowercase()
                    .contains("spec readiness")
        }));
        assert!(tools.iter().any(|t| t["name"] == "pcc_run_narrow_ai"
            && t["inputSchema"]["properties"]["force"]["type"] == "boolean"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_batch_submit"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_batch_status"));
        assert!(tools.iter().any(|t| {
            t["name"] == "pcc_measure"
                && t["inputSchema"]["properties"]["nearest_dxf_from"].is_object()
                && t["inputSchema"]["properties"]["offset_mode"].is_object()
                && t["inputSchema"]["properties"]["snap_from_cloud"].is_object()
                && t["inputSchema"]["properties"]["dxf_snap"].is_object()
        }));
        assert!(tools.iter().any(|t| t["name"] == "pcc_draft_polyline"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_save_workspace"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_load_workspace"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_review_feature"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_edit_feature"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_fence_edit"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_adapt_local"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_extract_native"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_x9_status"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_x9_sync"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_load_gcp"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_build_surface"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_report_bug"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_profile_section"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_set_units"));
        assert!(tools.iter().any(|t| {
            t["name"] == "pcc_live_view"
                && t["inputSchema"]["properties"]["intensity_range"].is_object()
                && t["inputSchema"]["properties"]["edl"].is_object()
                && t["inputSchema"]["properties"]["road_z_slab"].is_object()
                && t["inputSchema"]["properties"]["slice_z"].is_object()
        }));
        assert!(tools.iter().any(|t| {
            t["name"] == "pcc_load_overlay"
                && t["inputSchema"]["properties"]["asprs_grid_path"].is_object()
        }));
        assert!(tools.iter().any(|t| {
            t["name"] == "pcc_append_clouds" && t["inputSchema"]["properties"]["paths"].is_object()
        }));
        assert!(tools.iter().any(|t| t["name"] == "pcc_export_survey"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_fence_edit"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_classify_ground"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_align"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_volume"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_diff"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_alignment"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_template_step"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_clearance"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_export_raster"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_subsample"));
        assert_eq!(tools.len(), 58);
        assert!(tools.iter().any(|t| t["name"] == "pcc_scalar_list"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_scalar_display"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_scalar_filter"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_scalar_calc"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_scene_list"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_scene_select"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_scene_mutate"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_scene_merge"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_scene_transform"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_crop_box"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_segment"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_export_ifc"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_load_mesh"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_diff_mesh"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_export_bcf"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_ifc_audit"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_ifc_fix"));
        assert!(tools.iter().any(|t| t["name"] == "pcc_export_sim"));

        let bad_path = handle_mcp_line(
            r#"{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"pcc_inspect_cloud","arguments":{"path":123}}}"#,
        )
        .unwrap();
        assert_eq!(bad_path["error"]["code"], -32602);

        let no_params =
            handle_mcp_line(r#"{"jsonrpc":"2.0","id":9,"method":"tools/call"}"#).unwrap();
        assert_eq!(no_params["error"]["code"], -32602);

        let bad_args = handle_mcp_line(
            r#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"pcc_inspect_cloud","arguments":"x"}}"#,
        )
        .unwrap();
        assert_eq!(bad_args["error"]["code"], -32602);

        // Offline audit tool works cleanly on demo corridor.
        let audit = handle_mcp_line(
            r#"{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"pcc_audit_scan","arguments":{}}}"#,
        )
        .unwrap();
        assert!(audit["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("meets_uav_15_spec"));
    }

    #[test]
    fn ctl_shorthand_normalization_supports_screenshot_and_ui() {
        assert_eq!(normalize_control_method("screenshot"), "pcc.screenshot");
        assert_eq!(normalize_control_method("pcc.screenshot"), "pcc.screenshot");
        assert_eq!(normalize_control_method("ui"), "pcc.ui");
        assert_eq!(normalize_control_method("pcc.ui"), "pcc.ui");
        assert_eq!(normalize_control_method("adapt"), "pcc.adapt");
        assert_eq!(
            parse_ctl_params("pcc.adapt", "mile-1-site").unwrap(),
            json!({ "adapter_name": "mile-1-site" })
        );

        let shot = parse_ctl_params("pcc.screenshot", "/tmp/ux_walkthrough.png").unwrap();
        assert_eq!(
            shot.get("path")
                .or_else(|| shot.get("out"))
                .and_then(|v| v.as_str()),
            Some("/tmp/ux_walkthrough.png")
        );
        let shot_json =
            parse_ctl_params("pcc.screenshot", r#"{"path":"/tmp/ux_walkthrough.png"}"#).unwrap();
        assert_eq!(shot_json["path"], "/tmp/ux_walkthrough.png");

        assert_eq!(parse_ctl_params("pcc.ui", "{}").unwrap(), json!({}));
        let ui_params =
            parse_ctl_params("pcc.ui", r#"{"show_extract":true,"extract_tab":"batch"}"#).unwrap();
        assert_eq!(ui_params["show_extract"], true);
        assert_eq!(ui_params["extract_tab"], "batch");
    }

    #[test]
    fn resolve_extract_native_out_path_handles_directory_and_file() {
        let dir = std::env::temp_dir().join(format!("pcc_out_dir_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cloud = PathBuf::from("/data/boreas_200m.laz");

        // Passing an existing directory resolves to <dir>/<stem>.dxf instead of failing with IsADirectory.
        assert_eq!(
            commands::resolve_extract_native_out_path(&cloud, &dir),
            dir.join("boreas_200m.dxf")
        );

        // Explicit file path is preserved unchanged.
        let explicit = dir.join("custom_out.dxf");
        assert_eq!(
            commands::resolve_extract_native_out_path(&cloud, &explicit),
            explicit
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mcp_report_bug_writes_redacted_local_bundle_without_network() {
        let dir = std::env::temp_dir().join(format!("pcc_mcp_bug_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let req = json!({
            "jsonrpc": "2.0",
            "id": 42,
            "method": "tools/call",
            "params": {
                "name": "pcc_report_bug",
                "arguments": {
                    "title": "Crash reading /home/alice/secret.laz",
                    "description": "Failed with token nilc_secret123 during headless extract",
                    "component": "native_extract",
                    "severity": "high",
                    "command_or_tool": "pcc_extract_native",
                    "reporter_agent": "claude-code",
                    "out": dir.display().to_string(),
                    "submit": false
                }
            }
        });
        let resp = handle_mcp_line(&req.to_string()).unwrap();
        assert_eq!(resp["id"], 42);
        assert!(resp["result"]["isError"].is_null());
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let parsed: Value = serde_json::from_str(text).unwrap();
        assert_eq!(parsed["ok"], true);
        assert_eq!(parsed["submitted"], false);
        let local_path = PathBuf::from(parsed["local_path"].as_str().unwrap());
        assert!(local_path.is_file());
        let saved = std::fs::read_to_string(&local_path).unwrap();
        assert!(!saved.contains("/home/alice"));
        assert!(!saved.contains("secret.laz"));
        assert!(!saved.contains("nilc_secret123"));
        assert!(saved.contains("pcc.bug_report.v1"));
        assert!(saved.contains("\"raw_cloud_included\": false"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
