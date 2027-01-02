//! MCP tool definitions and dispatch for camera pose, saved viewpoints, flythrough playback,
//! and offline H.264 MP4 export.

use pcc_core::send_control_request;
use serde_json::{json, Value};

pub(crate) fn camera_mcp_tool_defs() -> Vec<Value> {
    vec![
        json!({
            "name": "pcc_get_camera",
            "description": "Read the live PointCloudCraft 3D camera pose (eye, target, up, vertical FOV, orthographic flag, world coordinates, playback state, and saved viewpoint count).",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        }),
        json!({
            "name": "pcc_set_camera",
            "description": "Set the live PointCloudCraft 3D camera from arbitrary eye, target, up, vertical FOV (fov_y_deg), and orthographic flag without resetting the session or undo history.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "eye": { "type": "array", "items": { "type": "number" }, "description": "Camera eye position [x, y, z]" },
                    "target": { "type": "array", "items": { "type": "number" }, "description": "Look-at target position [x, y, z]" },
                    "up": { "type": "array", "items": { "type": "number" }, "description": "Up vector [x, y, z] (non-zero, not collinear with view direction)" },
                    "fov_y_deg": { "type": "number", "description": "Vertical field of view in degrees (1.0 to 170.0)" },
                    "orthographic": { "type": "boolean", "description": "Enable or disable orthographic projection" },
                    "world_coords": { "type": "boolean", "description": "Interpret eye and target as f64 world coordinates (default false, local coordinates)" },
                    "distance": { "type": "number", "description": "Optional orbit distance when eye is omitted" },
                    "yaw": { "type": "number", "description": "Optional orbit yaw in radians when eye is omitted" },
                    "pitch": { "type": "number", "description": "Optional orbit pitch in radians when eye is omitted" }
                }
            }
        }),
        json!({
            "name": "pcc_list_viewpoints",
            "description": "List saved camera viewpoints stored in the active PointCloudCraft workspace along with their order, vertical FOV, and leg durations.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "world_coords": { "type": "boolean", "description": "Include f64 world_eye and world_target coordinates (default false)" }
                }
            }
        }),
        json!({
            "name": "pcc_add_viewpoint",
            "description": "Save a camera viewpoint station in the active workspace. Defaults to the current live camera pose if eye and target are omitted.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": { "type": "string", "description": "Display name for the viewpoint" },
                    "eye": { "type": "array", "items": { "type": "number" }, "description": "Optional camera eye position [x, y, z]" },
                    "target": { "type": "array", "items": { "type": "number" }, "description": "Optional look-at target position [x, y, z]" },
                    "up": { "type": "array", "items": { "type": "number" }, "description": "Optional up vector [x, y, z]" },
                    "fov_y_deg": { "type": "number", "description": "Optional vertical field of view in degrees (1.0 to 170.0)" },
                    "orthographic": { "type": "boolean", "description": "Optional orthographic projection flag" },
                    "duration_s": { "type": "number", "description": "Leg duration in seconds to the next viewpoint (default 3.0)" },
                    "index": { "type": "integer", "description": "Optional insertion index (appends if omitted)" },
                    "world_coords": { "type": "boolean", "description": "Interpret eye and target as f64 world coordinates (default false)" }
                }
            }
        }),
        json!({
            "name": "pcc_update_viewpoint",
            "description": "Update a saved camera viewpoint by id or index: rename, adjust leg duration, edit pose or capture the live camera, and reorder with move_to_index or move_delta.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": { "type": "string", "description": "Viewpoint id (e.g. vp-1)" },
                    "index": { "type": "integer", "description": "Zero-based viewpoint index (alternative to id)" },
                    "name": { "type": "string", "description": "New display name" },
                    "eye": { "type": "array", "items": { "type": "number" }, "description": "New eye position [x, y, z]" },
                    "target": { "type": "array", "items": { "type": "number" }, "description": "New look-at target [x, y, z]" },
                    "up": { "type": "array", "items": { "type": "number" }, "description": "New up vector [x, y, z]" },
                    "fov_y_deg": { "type": "number", "description": "New vertical field of view in degrees (1.0 to 170.0)" },
                    "orthographic": { "type": "boolean", "description": "New orthographic projection flag" },
                    "duration_s": { "type": "number", "description": "New leg duration in seconds" },
                    "capture_current_camera": { "type": "boolean", "description": "Overwrite pose with the live camera before applying explicit fields" },
                    "move_to_index": { "type": "integer", "description": "Move viewpoint to this zero-based position" },
                    "move_delta": { "type": "integer", "description": "Shift viewpoint position by relative offset" },
                    "world_coords": { "type": "boolean", "description": "Interpret eye and target as f64 world coordinates (default false)" }
                }
            }
        }),
        json!({
            "name": "pcc_delete_viewpoint",
            "description": "Destructive: permanently delete one saved camera viewpoint by id or index, or remove all saved viewpoints when clear_all is true.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": { "type": "string", "description": "Viewpoint id to delete" },
                    "index": { "type": "integer", "description": "Zero-based viewpoint index to delete" },
                    "clear_all": { "type": "boolean", "description": "If true, delete all saved viewpoints" }
                }
            }
        }),
        json!({
            "name": "pcc_play_camera_path",
            "description": "Play a smooth camera flythrough or station sequence in the live PointCloudCraft window without resetting the session or undo history. Uses saved viewpoints by default or inline stations/keyframes with durations or a schedule file. Waits and returns when done unless wait:false or loop:true.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["play", "stop", "status"], "description": "Playback action (default 'play' when stations, schedule_path, or saved viewpoints exist)" },
                    "stations": { "type": "array", "items": { "type": "object" }, "description": "Inline camera stations with eye, target, optional up, fov_y_deg, orthographic, t, or duration_s" },
                    "keyframes": { "type": "array", "items": { "type": "object" }, "description": "Alias for stations with explicit timestamps t" },
                    "durations": { "type": "array", "items": { "type": "number" }, "description": "Per-leg transition durations in seconds for inline stations" },
                    "viewpoint_ids": { "type": "array", "items": { "type": "string" }, "description": "Ordered subset of saved viewpoint ids to play" },
                    "use_viewpoints": { "type": "boolean", "description": "Explicitly play all saved viewpoints" },
                    "schedule_path": { "type": "string", "description": "Path to a JSON keyframe array or whitespace-delimited camera schedule file" },
                    "interpolation": { "type": "string", "enum": ["smooth", "linear", "step"], "description": "Interpolation mode (default 'smooth' Catmull-Rom spline)" },
                    "interpolate": { "type": "boolean", "description": "Legacy boolean toggle (true=linear, false=step)" },
                    "loop": { "type": "boolean", "description": "Loop playback continuously (default false; cannot be combined with wait:true)" },
                    "speed": { "type": "number", "description": "Playback speed multiplier > 0 (default 1.0)" },
                    "wait": { "type": "boolean", "description": "Block until playback finishes and return final telemetry (default true for finite playback)" },
                    "world_coords": { "type": "boolean", "description": "Interpret eye and target as f64 world coordinates (default false)" }
                }
            }
        }),
        json!({
            "name": "pcc_stop_camera_path",
            "description": "Stop any active camera flythrough playback in the live PointCloudCraft window and unblock any waiting pcc_play_camera_path call.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        }),
        json!({
            "name": "pcc_export_flythrough",
            "description": "Export a frame-exact offline H.264 .mp4 flythrough video from saved viewpoints, inline stations with durations, or a schedule file to out_path (requires ffmpeg on PATH or PCC_FFMPEG_BIN).",
            "inputSchema": {
                "type": "object",
                "required": ["out_path"],
                "properties": {
                    "out_path": { "type": "string", "description": "Destination .mp4 file path" },
                    "width": { "type": "integer", "description": "Even output width in pixels (default 1920)" },
                    "height": { "type": "integer", "description": "Even output height in pixels (default 1080)" },
                    "fps": { "type": "integer", "description": "Frames per second 1..120 (default 30)" },
                    "crf": { "type": "integer", "description": "H.264 CRF quality 0..51 (lower is higher quality, default 18)" },
                    "interpolation": { "type": "string", "enum": ["smooth", "linear", "step"], "description": "Interpolation mode (default 'smooth')" },
                    "loop": { "type": "boolean", "description": "Close the loop back to the first station (default false)" },
                    "stations": { "type": "array", "items": { "type": "object" }, "description": "Optional inline camera stations" },
                    "keyframes": { "type": "array", "items": { "type": "object" }, "description": "Alias for stations with timestamps" },
                    "durations": { "type": "array", "items": { "type": "number" }, "description": "Per-leg transition durations in seconds" },
                    "viewpoint_ids": { "type": "array", "items": { "type": "string" }, "description": "Ordered subset of saved viewpoint ids" },
                    "schedule_path": { "type": "string", "description": "Path to JSON or whitespace camera schedule file" },
                    "world_coords": { "type": "boolean", "description": "Interpret eye and target as f64 world coordinates (default false)" }
                }
            }
        }),
    ]
}

pub(crate) fn try_handle_camera_mcp_tool(
    name: &str,
    args_val: &Value,
    port: u16,
) -> Option<Result<Value, String>> {
    match name {
        "pcc_get_camera" => Some(
            send_control_request(port, "pcc.get_camera", args_val.clone())
                .map_err(|e| e.to_string()),
        ),
        "pcc_set_camera" => Some(
            send_control_request(port, "pcc.set_camera", args_val.clone())
                .map_err(|e| e.to_string()),
        ),
        "pcc_list_viewpoints" => Some(
            send_control_request(port, "pcc.list_viewpoints", args_val.clone())
                .map_err(|e| e.to_string()),
        ),
        "pcc_add_viewpoint" => Some(
            send_control_request(port, "pcc.add_viewpoint", args_val.clone())
                .map_err(|e| e.to_string()),
        ),
        "pcc_update_viewpoint" => Some(
            send_control_request(port, "pcc.update_viewpoint", args_val.clone())
                .map_err(|e| e.to_string()),
        ),
        "pcc_delete_viewpoint" => Some(
            send_control_request(port, "pcc.delete_viewpoint", args_val.clone())
                .map_err(|e| e.to_string()),
        ),
        "pcc_play_camera_path" => Some(
            send_control_request(port, "pcc.play_camera_path", args_val.clone())
                .map_err(|e| e.to_string()),
        ),
        "pcc_stop_camera_path" => Some(
            send_control_request(port, "pcc.stop_camera_path", args_val.clone())
                .map_err(|e| e.to_string()),
        ),
        "pcc_export_flythrough" => Some(
            send_control_request(port, "pcc.export_flythrough", args_val.clone())
                .map_err(|e| e.to_string()),
        ),
        _ => None,
    }
}
