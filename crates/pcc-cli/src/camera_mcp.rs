//! MCP tool definitions and dispatch for arbitrary camera positioning and sequence playback.

use pcc_core::send_control_request;
use serde_json::{json, Value};

pub(crate) fn camera_mcp_tool_defs() -> Vec<Value> {
    vec![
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
            "name": "pcc_play_camera_path",
            "description": "Play, stop, or inspect a camera station sequence in the live PointCloudCraft window using inline keyframes or a schedule file without resetting the session or undo history.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["play", "stop", "status"], "description": "Playback action (defaults to 'play' when keyframes or schedule_path is given, else 'status')" },
                    "keyframes": { "type": "array", "items": { "type": "object" }, "description": "Inline keyframes with t, eye, target, and optional up, fov_y_deg, orthographic, label" },
                    "schedule_path": { "type": "string", "description": "Path to a JSON keyframe array or whitespace-delimited camera schedule file" },
                    "interpolate": { "type": "boolean", "description": "Linearly interpolate between keyframes (default false, sample-and-hold)" },
                    "loop": { "type": "boolean", "description": "Loop sequence playback (default false)" },
                    "speed": { "type": "number", "description": "Playback speed multiplier > 0 (default 1.0)" },
                    "world_coords": { "type": "boolean", "description": "Interpret keyframe eye and target as f64 world coordinates (default false)" }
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
        "pcc_set_camera" => Some(
            send_control_request(port, "pcc.set_camera", args_val.clone())
                .map_err(|e| e.to_string()),
        ),
        "pcc_play_camera_path" => Some(
            send_control_request(port, "pcc.play_camera_path", args_val.clone())
                .map_err(|e| e.to_string()),
        ),
        _ => None,
    }
}
