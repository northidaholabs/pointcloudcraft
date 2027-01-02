use crate::theme;
use crate::PccApp;
use eframe::egui;

/// Resolve the `pcc` CLI executable path next to the running binary, falling back to `"pcc"`.
pub(crate) fn resolve_pcc_exe_path() -> String {
    if let Ok(cur) = std::env::current_exe() {
        let is_pcc = cur
            .file_stem()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.eq_ignore_ascii_case("pcc"));
        if is_pcc {
            return cur.display().to_string();
        }
        if let Some(dir) = cur.parent() {
            let sibling_name = if cfg!(windows) { "pcc.exe" } else { "pcc" };
            let sibling = dir.join(sibling_name);
            if sibling.is_file() {
                return sibling.display().to_string();
            }
        }
    }
    "pcc".to_string()
}

pub(crate) fn claude_desktop_mcp_json(pcc_bin: &str) -> String {
    serde_json::to_string_pretty(&serde_json::json!({
        "mcpServers": {
            "pointcloudcraft": {
                "command": pcc_bin,
                "args": ["mcp"]
            }
        }
    }))
    .unwrap_or_default()
}

pub(crate) fn cursor_mcp_json(pcc_bin: &str) -> String {
    serde_json::to_string_pretty(&serde_json::json!({
        "mcpServers": {
            "pointcloudcraft": {
                "command": pcc_bin,
                "args": ["mcp"]
            }
        }
    }))
    .unwrap_or_default()
}

pub(crate) fn claude_code_cli_cmd(pcc_bin: &str) -> String {
    format!("claude mcp add pointcloudcraft -- {} mcp", pcc_bin)
}

impl PccApp {
    pub(crate) fn draw_mcp_connect_window(&mut self, ctx: &egui::Context) {
        if !self.show_mcp_connect {
            return;
        }
        let pcc_bin = resolve_pcc_exe_path();
        let claude_json = claude_desktop_mcp_json(&pcc_bin);
        let cursor_json = cursor_mcp_json(&pcc_bin);
        let claude_cli = claude_code_cli_cmd(&pcc_bin);

        egui::Window::new("Connect AI Agent (MCP)")
            .order(theme::DIALOG_ORDER)
            .collapsible(false)
            .resizable(false)
            .frame(theme::modal_frame())
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                    self.show_mcp_connect = false;
                }
                ui.set_min_width(540.0);

                ui.horizontal(|ui| {
                    theme::status_badge(
                        ui,
                        "23 Local MCP Tools · Zero Cloud Telemetry",
                        theme::ACCENT_CYAN,
                        theme::CYAN_TINT,
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("x").clicked() {
                            self.show_mcp_connect = false;
                        }
                    });
                });

                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new(
                        "Connect Claude Desktop, Cursor, or Claude Code directly to your live PointCloudCraft window over stdio MCP.",
                    )
                    .small()
                    .color(theme::TEXT_SECONDARY),
                );
                ui.add_space(8.0);

                // 1. Claude Code CLI
                theme::card_frame(Some(theme::BORDER_SUBTLE))
                    .inner_margin(egui::Margin::symmetric(10, 8))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new("Claude Code CLI")
                                    .strong()
                                    .color(theme::TEXT_PRIMARY),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui
                                        .add(theme::accent_button(
                                            "Copy Command",
                                            theme::EMERALD_SOLID,
                                            theme::TEXT_PRIMARY,
                                        ))
                                        .clicked()
                                    {
                                        ctx.copy_text(claude_cli.clone());
                                        self.status_msg =
                                            "Copied Claude Code MCP command to clipboard".into();
                                    }
                                },
                            );
                        });
                        ui.label(
                            egui::RichText::new(&claude_cli)
                                .small()
                                .monospace()
                                .color(theme::ACCENT_EMERALD),
                        );
                    });

                ui.add_space(6.0);

                // 2. Claude Desktop JSON
                theme::card_frame(Some(theme::BORDER_SUBTLE))
                    .inner_margin(egui::Margin::symmetric(10, 8))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new("Claude Desktop (claude_desktop_config.json)")
                                    .strong()
                                    .color(theme::TEXT_PRIMARY),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.add(theme::pill_button("Copy JSON", true)).clicked() {
                                        ctx.copy_text(claude_json.clone());
                                        self.status_msg =
                                            "Copied Claude Desktop MCP JSON to clipboard".into();
                                    }
                                },
                            );
                        });
                        ui.label(
                            egui::RichText::new(&claude_json)
                                .small()
                                .monospace()
                                .color(theme::TEXT_SECONDARY),
                        );
                    });

                ui.add_space(6.0);

                // 3. Cursor .cursor/mcp.json
                theme::card_frame(Some(theme::BORDER_SUBTLE))
                    .inner_margin(egui::Margin::symmetric(10, 8))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new("Cursor (.cursor/mcp.json)")
                                    .strong()
                                    .color(theme::TEXT_PRIMARY),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.add(theme::pill_button("Copy JSON", false)).clicked() {
                                        ctx.copy_text(cursor_json.clone());
                                        self.status_msg =
                                            "Copied Cursor .cursor/mcp.json to clipboard".into();
                                    }
                                },
                            );
                        });
                        ui.label(
                            egui::RichText::new(
                                "Paste into your project's .cursor/mcp.json or global Cursor MCP settings.",
                            )
                            .small()
                            .color(theme::TEXT_MUTED),
                        );
                    });

                ui.add_space(8.0);
                ui.separator();
                ui.label(
                    egui::RichText::new("23 MCP Tools Included:")
                        .small()
                        .strong()
                        .color(theme::TEXT_PRIMARY),
                );
                for line in [
                    "• Inspect & Audit: pcc_inspect_cloud, pcc_audit_scan, pcc_live_state, pcc_live_audit",
                    "• Viewport & UI: pcc_live_open, pcc_live_view, pcc_live_screenshot, pcc_live_ui, pcc_load_overlay",
                    "• Narrow AI & Batch: pcc_extract_native, pcc_extract, pcc_run_narrow_ai, pcc_batch_submit, pcc_batch_status, pcc_adapt_local",
                    "• X9 Scanner Bridge: pcc_x9_status, pcc_x9_sync",
                    "• Review, CAD & Workspace: pcc_review_feature, pcc_edit_feature, pcc_draft_polyline, pcc_measure, pcc_save_workspace, pcc_load_workspace",
                    "• Camera & Flythrough: pcc_get_camera, pcc_set_camera, pcc_list_viewpoints, pcc_add_viewpoint, pcc_update_viewpoint, pcc_delete_viewpoint, pcc_play_camera_path, pcc_stop_camera_path, pcc_export_flythrough",
                ] {
                    ui.label(
                        egui::RichText::new(line)
                            .small()
                            .color(theme::TEXT_SECONDARY),
                    );
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_connect_snippets_include_resolved_binary_and_mcp_arg() {
        let bin = "/usr/local/bin/pcc";
        let cd = claude_desktop_mcp_json(bin);
        assert!(cd.contains("\"pointcloudcraft\""));
        assert!(cd.contains(bin));
        assert!(cd.contains("\"mcp\""));

        let cur = cursor_mcp_json(bin);
        assert!(cur.contains("\"mcpServers\""));
        assert!(cur.contains(bin));

        let cli = claude_code_cli_cmd(bin);
        assert_eq!(
            cli,
            "claude mcp add pointcloudcraft -- /usr/local/bin/pcc mcp"
        );
    }
}
