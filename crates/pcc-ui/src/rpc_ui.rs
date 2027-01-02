use crate::panels::extract::ExtractTab;
use crate::workspace::ReviewTab;
use crate::PccApp;
use eframe::egui;
use pcc_core::{validate_screenshot_path, QaStatus};
use serde_json::{json, Value};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Extract and validate the destination PNG path from `pcc.screenshot` params,
/// accepting either canonical `"path"` or legacy `"out"`.
pub(crate) fn extract_screenshot_path(params: &Value) -> std::result::Result<PathBuf, String> {
    params
        .get("path")
        .or_else(|| params.get("out"))
        .and_then(|v| v.as_str())
        .ok_or_else(|| "Invalid params: expected string 'path' (or 'out')".to_string())
        .and_then(|s| validate_screenshot_path(s).map_err(|e| e.to_string()))
}

/// Encode an RGBA8 pixel buffer as PNG and write it atomically (`create_new(true)`)
/// to `path`, creating parent directories if needed. Returns the number of PNG bytes written.
pub(crate) fn write_rgba_png_file(
    path: &Path,
    width: u32,
    height: u32,
    rgba: Vec<u8>,
) -> std::result::Result<u64, String> {
    let buf = image::RgbaImage::from_raw(width, height, rgba)
        .ok_or_else(|| "Failed to construct RGBA buffer".to_string())?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create parent directories: {}", e))?;
        }
    }
    let mut png_bytes = Vec::new();
    image::DynamicImage::ImageRgba8(buf)
        .write_to(
            &mut std::io::Cursor::new(&mut png_bytes),
            image::ImageFormat::Png,
        )
        .map_err(|e| format!("Failed to encode PNG: {}", e))?;
    // Open with create_new(true) to eliminate TOCTOU overwrite races.
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("Failed to create PNG: {}", e))?;
    file.write_all(&png_bytes)
        .map_err(|e| format!("Failed to write PNG: {}", e))?;
    file.flush()
        .map_err(|e| format!("Failed to flush PNG: {}", e))?;
    Ok(png_bytes.len() as u64)
}

impl PccApp {
    pub(crate) fn handle_rpc_ui(
        &mut self,
        id: Value,
        params: &Value,
        ctx: Option<&egui::Context>,
    ) -> Option<Value> {
        let ok = |result: Value| {
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": result
            }))
        };
        let err = |code: i32, msg: &str| {
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": code, "message": msg }
            }))
        };

        // Phase 1: Validate all parameters atomically before mutating any state.
        let parse_opt_bool = |key: &str| -> std::result::Result<Option<bool>, String> {
            match params.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::Bool(b)) => Ok(Some(*b)),
                Some(_) => Err(format!("Invalid '{}': expected boolean", key)),
            }
        };
        let parse_opt_u32 = |key: &str| -> std::result::Result<Option<u32>, String> {
            match params.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(v) => match v.as_u64().and_then(|n| u32::try_from(n).ok()) {
                    Some(bits) => Ok(Some(bits)),
                    None => Err(format!("Invalid '{}': expected u32 integer", key)),
                },
            }
        };

        let parsed_show_extract = match parse_opt_bool("show_extract") {
            Ok(v) => v,
            Err(m) => return err(-32602, &m),
        };
        let parsed_show_mcp_connect = match parse_opt_bool("show_mcp_connect") {
            Ok(v) => v,
            Err(m) => return err(-32602, &m),
        };
        let parsed_show_x9_scanner = match parse_opt_bool("show_x9_scanner") {
            Ok(v) => v,
            Err(m) => return err(-32602, &m),
        };
        let parsed_extract_tab = match params.get("extract_tab") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                "single" => Some(ExtractTab::Single),
                "batch" => Some(ExtractTab::Batch),
                "history" => Some(ExtractTab::History),
                _ => {
                    return err(
                        -32602,
                        "Invalid extract_tab (expected single|batch|history)",
                    );
                }
            },
            Some(_) => return err(-32602, "Invalid extract_tab: expected string"),
        };
        let parsed_show_palette = match parse_opt_bool("show_palette") {
            Ok(v) => v,
            Err(m) => return err(-32602, &m),
        };
        let parsed_show_guide = match parse_opt_bool("show_guide") {
            Ok(v) => v,
            Err(m) => return err(-32602, &m),
        };
        let parsed_show_profile = match parse_opt_bool("show_profile") {
            Ok(v) => v,
            Err(m) => return err(-32602, &m),
        };
        let parsed_review_tab = match params.get("review_tab") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                "qa" | "qa_flags" => Some(ReviewTab::QaFlags),
                "features" | "all_features" | "all" => Some(ReviewTab::AllFeatures),
                _ => {
                    return err(
                        -32602,
                        "Invalid review_tab (expected qa|qa_flags|features|all_features)",
                    );
                }
            },
            Some(_) => return err(-32602, "Invalid review_tab: expected string"),
        };
        let parsed_qa_action = match params.get("qa_action") {
            None | Some(Value::Null) => None,
            Some(obj) => {
                let Some(flag_id) = obj.get("id").and_then(|v| v.as_str()) else {
                    return err(-32602, "Invalid qa_action: expected string 'id'");
                };
                let Some(status_str) = obj.get("status").and_then(|v| v.as_str()) else {
                    return err(-32602, "Invalid qa_action: expected string 'status'");
                };
                let status = match status_str.trim().to_ascii_lowercase().as_str() {
                    "accepted" => QaStatus::Accepted,
                    "rejected" => QaStatus::Rejected,
                    "pending" => QaStatus::Pending,
                    _ => {
                        return err(
                            -32602,
                            "Invalid qa_action.status (expected accepted|rejected|pending)",
                        );
                    }
                };
                let Some(idx) = self
                    .qa_queue
                    .flags
                    .iter()
                    .position(|f| f.id.eq_ignore_ascii_case(flag_id))
                else {
                    return err(-32602, "qa_action.id not found in QA queue");
                };
                Some((idx, status))
            }
        };
        let parsed_window_size = match params.get("window_size") {
            None | Some(Value::Null) => None,
            Some(Value::Array(arr)) if arr.len() == 2 => {
                let (Some(w), Some(h)) = (arr[0].as_f64(), arr[1].as_f64()) else {
                    return err(
                        -32602,
                        "Invalid window_size: expected [width, height] numbers",
                    );
                };
                if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
                    return err(
                        -32602,
                        "Invalid window_size: width and height must be positive finite numbers",
                    );
                }
                Some([w as f32, h as f32])
            }
            Some(_) => {
                return err(
                    -32602,
                    "Invalid window_size: expected [width, height] array",
                );
            }
        };
        let parsed_toggle_bits = match parse_opt_u32("toggle_class_bits") {
            Ok(v) => v,
            Err(m) => return err(-32602, &m),
        };
        let parsed_solo_bits = match parse_opt_u32("solo_class_bits") {
            Ok(v) => v,
            Err(m) => return err(-32602, &m),
        };
        let parsed_reset_mask = match parse_opt_bool("reset_class_mask") {
            Ok(v) => v,
            Err(m) => return err(-32602, &m),
        };
        let parsed_frame_reuse = match parse_opt_bool("frame_reuse") {
            Ok(v) => v,
            Err(m) => return err(-32602, &m),
        };
        let parsed_adaptive_lod = match parse_opt_bool("adaptive_lod") {
            Ok(v) => v,
            Err(m) => return err(-32602, &m),
        };
        let parsed_fast_orbit_lod = match parse_opt_bool("fast_orbit_lod") {
            Ok(v) => v,
            Err(m) => return err(-32602, &m),
        };
        let parsed_compute_raster = match parse_opt_bool("compute_raster") {
            Ok(v) => v,
            Err(m) => return err(-32602, &m),
        };
        let parsed_drag_res_scale = match parse_opt_bool("drag_res_scale") {
            Ok(v) => v,
            Err(m) => return err(-32602, &m),
        };
        let parsed_present_mode = match params.get("present_mode") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => {
                match crate::render_settings::PresentModeSetting::from_str_loose(s) {
                    Some(m) => Some(m),
                    None => {
                        return err(
                            -32602,
                            "Invalid present_mode (expected auto_vsync|auto_no_vsync|fifo|mailbox|immediate)",
                        );
                    }
                }
            }
            Some(_) => return err(-32602, "Invalid present_mode: expected string"),
        };

        // Phase 2: Apply all validated transitions atomically.
        let mut lines_dirty = false;
        if let Some(show) = parsed_show_extract {
            self.show_narrow_ai = show;
            if show {
                self.refresh_inventory();
            }
        }
        if let Some(show) = parsed_show_mcp_connect {
            self.show_mcp_connect = show;
        }
        if let Some(show) = parsed_show_x9_scanner {
            self.x9_scanner.show_window = show;
        }
        if let Some(tab) = parsed_extract_tab {
            self.extract_tab = tab;
        }
        if let Some(show) = parsed_show_palette {
            self.show_palette = show;
            if show {
                self.palette_query.clear();
            }
        }
        if let Some(show) = parsed_show_guide {
            self.show_guide = show;
        }
        if let Some(show) = parsed_show_profile {
            self.show_profile = show;
        }
        if let Some(tab) = parsed_review_tab {
            self.review_tab = tab;
            self.show_qa = true;
        }
        if let Some((idx, status)) = parsed_qa_action {
            self.push_undo_snapshot();
            self.qa_queue.active_index = idx;
            self.qa_queue.flags[idx].status = status;
            lines_dirty = true;
        }
        if parsed_reset_mask == Some(true) {
            self.class_mask = u32::MAX;
            self.sync_gcp_class_mask();
        }
        if let Some(bits) = parsed_solo_bits {
            self.class_mask = bits;
            self.sync_gcp_class_mask();
        }
        if let Some(bits) = parsed_toggle_bits {
            self.class_mask ^= bits;
            self.sync_gcp_class_mask();
        }
        if let Some(v) = parsed_frame_reuse {
            self.render_prefs.frame_reuse = v;
        }
        if let Some(v) = parsed_adaptive_lod {
            self.spatial.sse_lod_enabled = v;
            if v {
                self.schedule_spatial_index_build();
            }
        }
        if let Some(v) = parsed_fast_orbit_lod {
            self.fast_orbit_lod = v;
        }
        if let Some(v) = parsed_compute_raster {
            self.compute_raster = v;
        }
        if let Some(v) = parsed_drag_res_scale {
            self.drag_res_scale = v;
        }
        if let Some(mode) = parsed_present_mode {
            self.render_prefs.set_configured_present_mode(mode);
        }
        if let Some([w, h]) = parsed_window_size {
            self.window_size = [w, h];
            if let Some(egui_ctx) = ctx {
                egui_ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(egui::vec2(w, h)));
                egui_ctx.request_repaint();
            }
        }
        if lines_dirty {
            self.refresh_lines();
        }

        let (pending, accepted, rejected) = self.qa_queue.counts();
        let extract_tab_str = match self.extract_tab {
            ExtractTab::Single => "single",
            ExtractTab::Batch => "batch",
            ExtractTab::History => "history",
        };
        let review_tab_str = match self.review_tab {
            ReviewTab::QaFlags => "qa",
            ReviewTab::AllFeatures => "features",
        };
        ok(json!({
            "show_extract": self.show_narrow_ai,
            "show_mcp_connect": self.show_mcp_connect,
            "show_x9_scanner": self.x9_scanner.show_window,
            "extract_tab": extract_tab_str,
            "show_palette": self.show_palette,
            "show_guide": self.show_guide,
            "show_profile": self.show_profile,
            "review_tab": review_tab_str,
            "class_mask": self.class_mask,
            "qa_counts": { "pending": pending, "accepted": accepted, "rejected": rejected },
            "window_size": self.window_size,
            "frame_reuse": self.render_prefs.frame_reuse,
            "adaptive_lod": self.spatial.sse_lod_enabled,
            "fast_orbit_lod": self.fast_orbit_lod,
            "compute_raster": self.compute_raster,
            "drag_res_scale": self.drag_res_scale,
            "present_mode": self.render_prefs.active_present_mode.as_str(),
            "configured_present_mode": self.render_prefs.configured_present_mode.as_str(),
            "present_mode_restart_required": self.render_prefs.restart_required(),
        }))
    }

    pub(crate) fn poll_rpc_screenshot(&mut self, ctx: &egui::Context) {
        if self.rpc_screenshot_reply.is_none() {
            return;
        }
        let captured = ctx.input(|i| {
            i.events.iter().find_map(|ev| match ev {
                egui::Event::Screenshot { image, .. } => Some(Arc::clone(image)),
                _ => None,
            })
        });
        if let Some(img) = captured {
            if let Some((id, out_path, _, reply_tx)) = self.rpc_screenshot_reply.take() {
                let w = img.size[0] as u32;
                let h = img.size[1] as u32;
                let raw: Vec<u8> = img.pixels.iter().flat_map(|c| c.to_array()).collect();
                let resp = match write_rgba_png_file(&out_path, w, h, raw) {
                    Ok(bytes) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "path": out_path.display().to_string(),
                            "width": w,
                            "height": h,
                            "bytes": bytes
                        }
                    }),
                    Err(e) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32000, "message": e }
                    }),
                };
                drop(reply_tx.send(resp));
            }
        }
    }

    pub(crate) fn expire_stale_rpc_screenshot(&mut self, timeout: std::time::Duration) {
        let expired = self
            .rpc_screenshot_reply
            .as_ref()
            .is_some_and(|(_, _, started, _)| started.elapsed() >= timeout);
        if expired {
            if let Some((id, _, _, reply_tx)) = self.rpc_screenshot_reply.take() {
                drop(reply_tx.send(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32000, "message": "Screenshot capture timed out" }
                })));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;

    #[test]
    fn rpc_ui_toggles_panels_tabs_class_mask_qa_action_and_window_size() {
        let mut app = test_app(false);
        assert!(!app.show_narrow_ai);
        assert!(!app.show_palette);
        assert!(!app.show_guide);
        assert!(app.show_profile);
        assert_eq!(app.class_mask, u32::MAX);

        // Open Extract drawer on History tab, open Palette & Guide, hide Profile, resize window.
        let r1 = app
            .handle_control_rpc(
                json!(1),
                "pcc.ui",
                &json!({
                    "show_extract": true,
                    "show_mcp_connect": true,
                    "show_x9_scanner": true,
                    "extract_tab": "history",
                    "show_palette": true,
                    "show_guide": true,
                    "show_profile": false,
                    "review_tab": "features",
                    "window_size": [1280, 720]
                }),
            )
            .unwrap();
        assert_eq!(r1["result"]["show_extract"], true);
        assert_eq!(r1["result"]["show_mcp_connect"], true);
        assert_eq!(r1["result"]["show_x9_scanner"], true);
        assert_eq!(r1["result"]["extract_tab"], "history");
        assert_eq!(r1["result"]["show_palette"], true);
        assert_eq!(r1["result"]["show_guide"], true);
        assert_eq!(r1["result"]["show_profile"], false);
        assert_eq!(r1["result"]["review_tab"], "features");
        assert_eq!(r1["result"]["window_size"], json!([1280.0, 720.0]));
        assert!(app.show_narrow_ai);
        assert_eq!(app.extract_tab, ExtractTab::History);
        assert!(app.show_palette);
        assert!(app.show_guide);
        assert!(!app.show_profile);
        assert_eq!(app.review_tab, ReviewTab::AllFeatures);

        // pcc.state mirrors show_extract, show_palette, show_guide, show_profile.
        let st = app
            .handle_control_rpc(json!(2), "pcc.state", &json!({}))
            .unwrap();
        assert_eq!(st["result"]["show_extract"], true);
        assert_eq!(st["result"]["show_mcp_connect"], true);
        assert_eq!(st["result"]["show_x9_scanner"], true);
        assert_eq!(st["result"]["x9_connected"], false);
        assert_eq!(st["result"]["show_palette"], true);
        assert_eq!(st["result"]["show_guide"], true);
        assert_eq!(st["result"]["show_profile"], false);

        // Toggle & solo class bits, then reset.
        let bit2 = 1u32 << 2;
        let bit5 = 1u32 << 5;
        let r_toggle = app
            .handle_control_rpc(json!(3), "pcc.ui", &json!({ "toggle_class_bits": bit5 }))
            .unwrap();
        assert_eq!(r_toggle["result"]["class_mask"], u32::MAX ^ bit5);

        let r_solo = app
            .handle_control_rpc(json!(4), "pcc.ui", &json!({ "solo_class_bits": bit2 }))
            .unwrap();
        assert_eq!(r_solo["result"]["class_mask"], bit2);

        let r_reset = app
            .handle_control_rpc(
                json!(5),
                "pcc.ui",
                &json!({
                    "reset_class_mask": true,
                    "show_extract": false,
                    "show_palette": false,
                    "show_guide": false
                }),
            )
            .unwrap();
        assert_eq!(r_reset["result"]["class_mask"], u32::MAX);
        assert_eq!(r_reset["result"]["show_extract"], false);
        assert_eq!(r_reset["result"]["show_palette"], false);
        assert_eq!(r_reset["result"]["show_guide"], false);

        // qa_action accepts, rejects, and resets to pending with updated qa_counts.
        let flag_id = app.qa_queue.flags[0].id.clone();
        let r_acc = app
            .handle_control_rpc(
                json!(6),
                "pcc.ui",
                &json!({ "qa_action": { "id": flag_id, "status": "accepted" } }),
            )
            .unwrap();
        assert_eq!(r_acc["result"]["qa_counts"]["accepted"], 1);
        assert_eq!(app.qa_queue.flags[0].status, QaStatus::Accepted);

        let r_rej = app
            .handle_control_rpc(
                json!(7),
                "pcc.ui",
                &json!({ "qa_action": { "id": flag_id, "status": "rejected" } }),
            )
            .unwrap();
        assert_eq!(r_rej["result"]["qa_counts"]["accepted"], 0);
        assert_eq!(r_rej["result"]["qa_counts"]["rejected"], 1);

        let r_pend = app
            .handle_control_rpc(
                json!(8),
                "pcc.ui",
                &json!({ "qa_action": { "id": flag_id, "status": "pending" } }),
            )
            .unwrap();
        assert_eq!(r_pend["result"]["qa_counts"]["rejected"], 0);

        // Atomic validation: invalid qa_action id must not mutate show_guide.
        let r_bad = app
            .handle_control_rpc(
                json!(9),
                "pcc.ui",
                &json!({
                    "show_guide": true,
                    "qa_action": { "id": "QA-NOPE", "status": "accepted" }
                }),
            )
            .unwrap();
        assert_eq!(r_bad["error"]["code"], -32602);
        assert!(!app.show_guide);
    }

    #[test]
    fn write_rgba_png_file_creates_parent_dirs_and_writes_valid_png_header() {
        let dir =
            std::env::temp_dir().join(format!("pcc_png_helper_test_{}/nested", std::process::id()));
        let path = dir.join("shot.png");
        let _ = std::fs::remove_file(&path);

        // 2x2 RGBA8 test pattern
        let rgba = vec![
            255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
        ];
        let written = write_rgba_png_file(&path, 2, 2, rgba.clone()).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(written, bytes.len() as u64);
        assert!(bytes.len() > 8);
        assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");

        // Refuses to overwrite existing file (create_new invariant).
        assert!(write_rgba_png_file(&path, 2, 2, rgba).is_err());

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    #[test]
    fn extract_screenshot_path_accepts_both_path_and_out_keys() {
        let p1 = std::env::temp_dir().join(format!("pcc_shot_key_path_{}.png", std::process::id()));
        let p2 = std::env::temp_dir().join(format!("pcc_shot_key_out_{}.png", std::process::id()));
        let _ = std::fs::remove_file(&p1);
        let _ = std::fs::remove_file(&p2);

        assert_eq!(
            extract_screenshot_path(&json!({ "path": p1.to_string_lossy() })).unwrap(),
            p1
        );
        assert_eq!(
            extract_screenshot_path(&json!({ "out": p2.to_string_lossy() })).unwrap(),
            p2
        );
        assert!(extract_screenshot_path(&json!({})).is_err());
    }

    #[test]
    fn rpc_ui_toggles_frame_reuse_lod_and_present_mode_atomically() {
        let mut app = test_app(false);
        assert!(app.render_prefs.frame_reuse);
        assert!(app.spatial.sse_lod_enabled);
        let r = app
            .handle_control_rpc(
                json!(10),
                "pcc.ui",
                &json!({
                    "frame_reuse": false,
                    "adaptive_lod": false,
                    "fast_orbit_lod": true,
                    "compute_raster": true,
                    "drag_res_scale": false,
                    "present_mode": "immediate"
                }),
            )
            .expect("ui reply");
        assert_eq!(r["result"]["frame_reuse"], false);
        assert_eq!(r["result"]["adaptive_lod"], false);
        assert_eq!(r["result"]["fast_orbit_lod"], true);
        assert_eq!(r["result"]["compute_raster"], true);
        assert_eq!(r["result"]["drag_res_scale"], false);
        assert_eq!(r["result"]["configured_present_mode"], "immediate");
        assert_eq!(r["result"]["present_mode_restart_required"], true);

        let st = app
            .handle_control_rpc(json!(11), "pcc.state", &json!({}))
            .expect("state reply");
        assert_eq!(st["result"]["frame_reuse"], false);
        assert_eq!(st["result"]["adaptive_lod"], false);
        assert_eq!(st["result"]["configured_present_mode"], "immediate");

        let bad = app
            .handle_control_rpc(
                json!(12),
                "pcc.ui",
                &json!({ "frame_reuse": true, "present_mode": "invalid_mode" }),
            )
            .expect("bad reply");
        assert_eq!(bad["error"]["code"], -32602);
        assert!(!app.render_prefs.frame_reuse);
    }
}
