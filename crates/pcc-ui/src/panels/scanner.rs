//! Live X9 Scanner 3D Field Cockpit modal window.
//!
//! Connects over HTTP REST to an external X9 Bridge (`bridge-v1.openapi.yaml`), displays
//! mission coverage, registration verdicts, next-station plans, and human-gated field controls.
//! Independent project, not affiliated with or endorsed by Trimble Inc.

use crate::theme;
use crate::PccApp;
use eframe::egui;

impl PccApp {
    pub(crate) fn draw_x9_scanner_window(&mut self, ctx: &egui::Context) {
        if !self.x9_scanner.show_window {
            return;
        }

        let mut close_requested = false;
        let mut do_refresh = false;
        let mut do_sync = false;
        let mut do_approve_next = false;
        let mut do_trigger_scan = false;
        let mut do_sign_off = false;
        let mut do_extract_native = false;

        egui::Window::new("X9 Scanner — Live 3D Field Cockpit")
            .order(theme::DIALOG_ORDER)
            .collapsible(false)
            .resizable(true)
            .default_width(580.0)
            .frame(theme::modal_frame())
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                    close_requested = true;
                }
                ui.set_min_width(540.0);

                // Header row: status badge + close button
                ui.horizontal(|ui| {
                    let (badge_text, fg, bg) = if self.x9_scanner.has_bg_work() {
                        ("Working…", theme::ACCENT_CYAN, theme::CYAN_TINT)
                    } else if self.x9_scanner.connected {
                        ("Bridge Connected", theme::ACCENT_EMERALD, theme::EMERALD_TINT)
                    } else {
                        ("Bridge Offline", theme::TEXT_MUTED, theme::CARD_SURFACE)
                    };
                    theme::status_badge(ui, badge_text, fg, bg);

                    if let Some(st) = &self.x9_scanner.status {
                        if let Some(batt) = st.scanner.battery_pct {
                            ui.label(
                                egui::RichText::new(format!("Battery {}%", batt))
                                    .small()
                                    .color(theme::TEXT_SECONDARY),
                            );
                        }
                        if st.scanner.busy {
                            theme::status_badge(
                                ui,
                                "Scanning",
                                theme::ACCENT_AMBER,
                                theme::AMBER_TINT,
                            );
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("x").clicked() {
                            close_requested = true;
                        }
                    });
                });

                ui.label(
                    egui::RichText::new(
                        "Independent project, not affiliated with or endorsed by Trimble Inc.",
                    )
                    .small()
                    .italics()
                    .color(theme::TEXT_MUTED),
                );
                ui.add_space(6.0);

                // Connection bar
                theme::card_frame(Some(theme::BORDER_SUBTLE))
                    .inner_margin(egui::Margin::symmetric(10, 8))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new("Bridge URL")
                                    .small()
                                    .color(theme::TEXT_SECONDARY),
                            );
                            ui.add(
                                egui::TextEdit::singleline(&mut self.x9_scanner.url_input)
                                    .desired_width(280.0)
                                    .hint_text("http://127.0.0.1:8795/v1"),
                            );
                            let busy = self.x9_scanner.refresh_rx.is_some();
                            if ui
                                .add_enabled(
                                    !busy,
                                    theme::accent_button(
                                        if busy { "Polling…" } else { "Connect / Refresh" },
                                        theme::ACCENT_CYAN,
                                        theme::INK_ON_CYAN,
                                    ),
                                )
                                .clicked()
                            {
                                do_refresh = true;
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new("Token (opt)")
                                    .small()
                                    .color(theme::TEXT_SECONDARY),
                            );
                            ui.add(
                                egui::TextEdit::singleline(&mut self.x9_scanner.token_input)
                                    .password(true)
                                    .desired_width(220.0)
                                    .hint_text("Bearer token"),
                            );
                            if !self.x9_scanner.projects.is_empty() {
                                let current_label = self
                                    .x9_scanner
                                    .selected_project_id
                                    .as_deref()
                                    .and_then(|pid| {
                                        self.x9_scanner
                                            .projects
                                            .iter()
                                            .find(|p| p.project_id == pid)
                                            .map(|p| p.name.as_str())
                                    })
                                    .unwrap_or("Select project");
                                egui::ComboBox::from_id_salt("x9_project_select")
                                    .selected_text(current_label)
                                    .show_ui(ui, |ui| {
                                        for proj in &self.x9_scanner.projects {
                                            let selected = self
                                                .x9_scanner
                                                .selected_project_id
                                                .as_deref()
                                                == Some(proj.project_id.as_str());
                                            if ui.selectable_label(selected, &proj.name).clicked() {
                                                self.x9_scanner.selected_project_id =
                                                    Some(proj.project_id.clone());
                                                do_refresh = true;
                                            }
                                        }
                                    });
                            }
                        });
                    });

                ui.add_space(6.0);

                // Mission & Coverage Gate card
                theme::card_frame(Some(theme::BORDER_SUBTLE))
                    .inner_margin(egui::Margin::symmetric(10, 8))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(
                            egui::RichText::new("Mission & Coverage Gate")
                                .strong()
                                .color(theme::TEXT_PRIMARY),
                        );
                        if let Some(m) = &self.x9_scanner.mission {
                            let cov = m.coverage_pct();
                            let reg_count = self
                                .x9_scanner
                                .registration
                                .as_ref()
                                .map(|r| r.stations.iter().filter(|s| s.placed).count())
                                .unwrap_or(0);
                            let max_err = self
                                .x9_scanner
                                .registration
                                .as_ref()
                                .and_then(|r| r.max_error_mm());
                            ui.label(
                                egui::RichText::new(format!(
                                    "Goal: {}  [{}]",
                                    if m.goal.is_empty() { "—" } else { &m.goal },
                                    m.state
                                ))
                                .small()
                                .color(theme::TEXT_SECONDARY),
                            );
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new(format!("Coverage: {:.0}%", cov))
                                        .small()
                                        .strong()
                                        .color(theme::ACCENT_EMERALD),
                                );
                                ui.label(
                                    egui::RichText::new(format!("· Registered: {} stn", reg_count))
                                        .small()
                                        .color(theme::TEXT_SECONDARY),
                                );
                                if let Some(err_mm) = max_err {
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "· Max Reg Err: {:.1} mm",
                                            err_mm
                                        ))
                                        .small()
                                        .color(theme::ACCENT_CYAN),
                                    );
                                }
                            });
                        } else {
                            ui.label(
                                egui::RichText::new(
                                    "Connect to an active X9 Bridge project to inspect mission coverage & registration error.",
                                )
                                .small()
                                .color(theme::TEXT_MUTED),
                            );
                        }
                    });

                ui.add_space(6.0);

                // Registered Stations list + Sync to 3D
                theme::card_frame(Some(theme::BORDER_SUBTLE))
                    .inner_margin(egui::Margin::symmetric(10, 8))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new("Registered Stations")
                                    .strong()
                                    .color(theme::TEXT_PRIMARY),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let syncing = self.x9_scanner.sync_rx.is_some();
                                    if ui
                                        .add_enabled(
                                            self.x9_scanner.connected && !syncing,
                                            theme::accent_button(
                                                if syncing {
                                                    "Syncing .tzf…"
                                                } else {
                                                    "Sync Stations to 3D"
                                                },
                                                theme::EMERALD_SOLID,
                                                theme::TEXT_PRIMARY,
                                            ),
                                        )
                                        .clicked()
                                    {
                                        do_sync = true;
                                    }
                                },
                            );
                        });
                        if let Some(reg) = &self.x9_scanner.registration {
                            if reg.stations.is_empty() {
                                ui.label(
                                    egui::RichText::new("No registered stations yet.")
                                        .small()
                                        .color(theme::TEXT_MUTED),
                                );
                            } else {
                                egui::ScrollArea::vertical()
                                    .max_height(110.0)
                                    .show(ui, |ui| {
                                        for st in &reg.stations {
                                            ui.horizontal(|ui| {
                                                let short_id = if st.scan_id.len() > 10 {
                                                    &st.scan_id[..10]
                                                } else {
                                                    &st.scan_id
                                                };
                                                ui.label(
                                                    egui::RichText::new(format!(
                                                        "Stn {} ({})",
                                                        st.station, short_id
                                                    ))
                                                    .small()
                                                    .monospace()
                                                    .color(theme::TEXT_PRIMARY),
                                                );
                                                let (vcol, vbg) = match st.verdict.as_str() {
                                                    "confirmed" | "frame" => {
                                                        (theme::ACCENT_EMERALD, theme::EMERALD_TINT)
                                                    }
                                                    "doubtful" | "ambiguous" => {
                                                        (theme::ACCENT_AMBER, theme::AMBER_TINT)
                                                    }
                                                    _ => (theme::TEXT_MUTED, theme::CARD_SURFACE),
                                                };
                                                theme::status_badge(ui, &st.verdict, vcol, vbg);
                                                if let Some(xyz) = &st.xyz_m {
                                                    if xyz.len() >= 3 {
                                                        ui.label(
                                                            egui::RichText::new(format!(
                                                                "({:.2}, {:.2}, {:.2} m)",
                                                                xyz[0], xyz[1], xyz[2]
                                                            ))
                                                            .small()
                                                            .color(theme::TEXT_MUTED),
                                                        );
                                                    }
                                                }
                                            });
                                        }
                                    });
                            }
                        } else {
                            ui.label(
                                egui::RichText::new("No registration data loaded.")
                                    .small()
                                    .color(theme::TEXT_MUTED),
                            );
                        }
                    });

                ui.add_space(6.0);

                // Human-gated Field Controls
                theme::card_frame(Some(theme::BORDER_SUBTLE))
                    .inner_margin(egui::Margin::symmetric(10, 8))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(
                            egui::RichText::new("Human-Gated Field Controls")
                                .strong()
                                .color(theme::TEXT_PRIMARY),
                        );
                        if let Some(plan) = &self.x9_scanner.next_plan {
                            if let Some(top) = plan.candidates.first() {
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Next Spot #1: {:.1} m walk · reveals {:.1} m² hidden · {:.1} m shared surface",
                                        top.walk_m, top.sees_hidden_m2, top.shared_surface_m
                                    ))
                                    .small()
                                    .color(theme::ACCENT_CYAN),
                                );
                            }
                        }
                        ui.checkbox(
                            &mut self.x9_scanner.confirm_trigger_scan,
                            "I confirm tripod area is clear and authorize firing the X9 scan",
                        );
                        ui.horizontal_wrapped(|ui| {
                            let busy = self.x9_scanner.action_rx.is_some();
                            let has_plan = self
                                .x9_scanner
                                .next_plan
                                .as_ref()
                                .is_some_and(|p| !p.candidates.is_empty());
                            if ui
                                .add_enabled(
                                    self.x9_scanner.connected && has_plan && !busy,
                                    theme::pill_button("Approve Next Station", true),
                                )
                                .clicked()
                            {
                                do_approve_next = true;
                            }
                            if ui
                                .add_enabled(
                                    self.x9_scanner.connected
                                        && self.x9_scanner.confirm_trigger_scan
                                        && !busy,
                                    theme::accent_button(
                                        "Trigger Approved Scan",
                                        theme::ACCENT_AMBER,
                                        theme::INK_ON_CYAN,
                                    ),
                                )
                                .clicked()
                            {
                                do_trigger_scan = true;
                            }
                            ui.checkbox(&mut self.x9_scanner.confirm_sign_off, "Confirm Sign-Off");
                            if ui
                                .add_enabled(
                                    self.x9_scanner.connected
                                        && self.x9_scanner.confirm_sign_off
                                        && !busy,
                                    theme::pill_button("Sign Off Mission", false),
                                )
                                .clicked()
                            {
                                do_sign_off = true;
                            }
                            if ui
                                .add(theme::pill_button("Extract 3D DXF (Native)", true))
                                .on_hover_text(
                                    "Hand off the synced 3D point cloud to native ONNX CAD extraction",
                                )
                                .clicked()
                            {
                                do_extract_native = true;
                            }
                        });
                    });

                ui.add_space(4.0);
                if let Some(err) = &self.x9_scanner.last_error {
                    ui.label(
                        egui::RichText::new(err)
                            .small()
                            .color(theme::ACCENT_AMBER),
                    );
                } else {
                    ui.label(
                        egui::RichText::new(&self.x9_scanner.status_message)
                            .small()
                            .color(theme::TEXT_SECONDARY),
                    );
                }
            });

        if close_requested {
            self.x9_scanner.show_window = false;
        }
        if do_refresh {
            self.start_x9_refresh();
        }
        if do_sync {
            self.start_x9_sync_to_3d();
        }
        if do_approve_next {
            self.start_x9_approve_next_station();
        }
        if do_trigger_scan {
            self.start_x9_trigger_scan(true);
        }
        if do_sign_off {
            self.start_x9_sign_off(true);
        }
        if do_extract_native {
            self.x9_scanner.show_window = false;
            self.show_narrow_ai = true;
            self.refresh_inventory();
            self.refresh_narrow_ai_health();
        }
    }
}
