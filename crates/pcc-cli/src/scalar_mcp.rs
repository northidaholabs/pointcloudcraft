//! MCP tool schemas and live-RPC dispatch for PointCloudCraft Scalar Fields (`pcc.scalar_*`).

use pcc_core::send_control_request;
use serde_json::{json, Value};

pub(crate) fn scalar_mcp_tool_defs() -> Vec<Value> {
    vec![
        json!({
            "name": "pcc_scalar_list",
            "description": "List typed scalar fields, validity counts, physical min/max/p2/p98 stats, scale/offset/unit, histogram, and active display settings for the active cloud in the live PointCloudCraft window.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "bins": { "type": "integer", "description": "Histogram bins (default 20, clamped 1..=256)" }
                }
            }
        }),
        json!({
            "name": "pcc_scalar_display",
            "description": "Select the active scalar field, colormap, clamp range, or toggle the Scalar display lens in the live PointCloudCraft window.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "field": { "type": "string", "description": "Scalar field name to display (defaults to active field)" },
                    "colormap": { "type": "string", "enum": ["viridis", "cividis", "turbo", "diverging", "grayscale"] },
                    "clamp_min": { "type": "number", "description": "Lower display clamp bound (finite number)" },
                    "clamp_max": { "type": "number", "description": "Upper display clamp bound (finite number)" },
                    "enable": { "type": "boolean", "description": "Enable or disable the Scalar color lens" }
                }
            }
        }),
        json!({
            "name": "pcc_scalar_filter",
            "description": "Filter points in the live PointCloudCraft window by physical scalar value range, either creating a new cloud or assigning an ASPRS class (0..=31) with Undo support.",
            "inputSchema": {
                "type": "object",
                "required": ["field", "min", "max"],
                "properties": {
                    "field": { "type": "string", "description": "Source scalar field name" },
                    "min": { "type": "number", "description": "Minimum physical value" },
                    "max": { "type": "number", "description": "Maximum physical value" },
                    "include_nodata": { "type": "boolean", "description": "Include invalid/nodata points (default false)" },
                    "assign_class": { "type": "integer", "minimum": 0, "maximum": 31, "description": "Optional ASPRS class (0..=31) to assign instead of creating a new cloud" }
                }
            }
        }),
        json!({
            "name": "pcc_scalar_calc",
            "description": "Compute a derived f64 scalar field (add, sub, scale, clamp, add_field, or sub_field) on the active cloud in the live PointCloudCraft window with Undo support.",
            "inputSchema": {
                "type": "object",
                "required": ["field", "op", "out_field"],
                "properties": {
                    "field": { "type": "string", "description": "Primary input scalar field name" },
                    "op": { "type": "string", "enum": ["add", "sub", "scale", "clamp", "add_field", "sub_field"] },
                    "out_field": { "type": "string", "description": "Name for the derived scalar field" },
                    "value": { "type": "number", "description": "Finite operand for add, sub, or scale" },
                    "min": { "type": "number", "description": "Lower bound for clamp" },
                    "max": { "type": "number", "description": "Upper bound for clamp" },
                    "other_field": { "type": "string", "description": "Second scalar field name for add_field or sub_field" }
                }
            }
        }),
    ]
}

pub(crate) fn try_handle_scalar_mcp_tool(
    name: &str,
    args: &Value,
    port: u16,
) -> Option<Result<Value, String>> {
    match name {
        "pcc_scalar_list" => Some(
            send_control_request(port, "pcc.scalar_list", args.clone()).map_err(|e| e.to_string()),
        ),
        "pcc_scalar_display" => Some(
            send_control_request(port, "pcc.scalar_display", args.clone())
                .map_err(|e| e.to_string()),
        ),
        "pcc_scalar_filter" => Some(
            send_control_request(port, "pcc.scalar_filter", args.clone())
                .map_err(|e| e.to_string()),
        ),
        "pcc_scalar_calc" => Some(
            send_control_request(port, "pcc.scalar_calc", args.clone()).map_err(|e| e.to_string()),
        ),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_mcp_defs_cover_all_four_tools_with_valid_schemas() {
        let defs = scalar_mcp_tool_defs();
        let names: Vec<&str> = defs
            .iter()
            .filter_map(|d| d.get("name").and_then(|v| v.as_str()))
            .collect();
        assert_eq!(
            names,
            vec![
                "pcc_scalar_list",
                "pcc_scalar_display",
                "pcc_scalar_filter",
                "pcc_scalar_calc",
            ]
        );
        for def in &defs {
            let desc = def
                .get("description")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            assert!(!desc.is_empty(), "empty description on {def}");
            assert_eq!(
                def.pointer("/inputSchema/type").and_then(|v| v.as_str()),
                Some("object")
            );
        }
    }

    #[test]
    fn try_handle_returns_none_for_unknown_tool() {
        assert!(try_handle_scalar_mcp_tool("pcc_unknown", &json!({}), 0).is_none());
    }
}
