use crate::theme;
use crate::PccApp;
use eframe::egui;
use pcc_core::{
    BatchItemState, NarrowAiTarget, NarrowAiWorkflow, ProcessedRunRecord, CLOUD_PACKS_URL,
    LOCAL_INSTALL_CMD, LOCAL_LICENSE_URL,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExtractTab {
    Single,
    Batch,
    History,
}

impl PccApp {
    pub(crate) fn draw_extract_window(&mut self, ctx: &egui::Context) {
        if !self.show_narrow_ai {
            return;
        }
        egui::Window::new("Extract AI Features — North Idaho Labs")
            .order(theme::DIALOG_ORDER)
            .collapsible(false)
            .resizable(false)
            .frame(theme::modal_frame())
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                    self.show_narrow_ai = false;
                }
                ui.set_min_width(if self.narrow_ai_local_ready {
                    400.0
                } else {
                    600.0
                });

                // Top status row: live local health badge + Refresh + Close
                ui.horizontal(|ui| {
                    if self.narrow_ai_local_ready {
                        theme::status_badge(
                            ui,
                            "Local Air-Gapped Engine Ready · Unlimited Runs",
                            theme::ACCENT_EMERALD,
                            theme::EMERALD_TINT,
                        );
                    } else if self.narrow_ai_health_rx.is_some() {
                        theme::status_badge(
                            ui,
                            &format!(
                                "Probing local engine ({})…",
                                self.narrow_ai_config.local_url
                            ),
                            theme::ACCENT_CYAN,
                            theme::CYAN_TINT,
                        );
                    } else {
                        theme::status_badge(
                            ui,
                            &format!(
                                "Local Engine Not Detected ({})",
                                self.narrow_ai_config.local_url
                            ),
                            theme::ACCENT_AMBER,
                            theme::AMBER_TINT,
                        );
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("x").clicked() {
                            self.show_narrow_ai = false;
                        }
                        if ui.small_button("Refresh").clicked() {
                            self.refresh_narrow_ai_health();
                        }
                    });
                });

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui
                        .add(theme::pill_button(
                            "Single Cloud",
                            self.extract_tab == ExtractTab::Single,
                        ))
                        .clicked()
                    {
                        self.extract_tab = ExtractTab::Single;
                    }
                    if ui
                        .add(theme::pill_button(
                            format!("Batch Queue ({})", self.batch_files.len()),
                            self.extract_tab == ExtractTab::Batch,
                        ))
                        .clicked()
                    {
                        self.extract_tab = ExtractTab::Batch;
                    }
                    if ui
                        .add(theme::pill_button(
                            format!("History ({})", self.inventory_runs.len()),
                            self.extract_tab == ExtractTab::History,
                        ))
                        .clicked()
                    {
                        self.extract_tab = ExtractTab::History;
                        self.refresh_inventory();
                    }
                });
                ui.separator();

                match self.extract_tab {
                    ExtractTab::Single => {
                        self.draw_native_extract_card(ui);
                        if self.narrow_ai_local_ready {
                            self.draw_local_extract_cards(ui);
                        } else {
                            self.draw_dual_onboarding_choices(ctx, ui);
                        }
                    }
                    ExtractTab::Batch => {
                        self.draw_batch_queue_tab(ui);
                    }
                    ExtractTab::History => {
                        self.draw_history_tab(ui);
                    }
                }

                if !self.narrow_ai_last_msg.is_empty() {
                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new(&self.narrow_ai_last_msg)
                            .small()
                            .color(theme::TEXT_SECONDARY),
                    );
                }

                ui.add_space(4.0);
                ui.separator();
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(
                            "Drafting aid for licensed QA review — not a sealed survey.",
                        )
                        .small()
                        .color(theme::TEXT_MUTED),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(theme::pill_button("Connect AI Agent (MCP)", false))
                            .clicked()
                        {
                            self.show_mcp_connect = true;
                        }
                    });
                });
            });
    }

    fn draw_local_extract_cards(&mut self, ui: &mut egui::Ui) {
        let busy = self.narrow_ai_rx.is_some();
        ui.label(
            egui::RichText::new(
                "Zero-copy local path handoff · files never leave this workstation.",
            )
            .small()
            .color(theme::ACCENT_EMERALD),
        );
        self.draw_active_adapter_badge(ui);
        ui.add_space(6.0);
        for wf in NarrowAiWorkflow::ALL {
            let out = theme::card_frame(Some(theme::BORDER_SUBTLE))
                .inner_margin(egui::Margin {
                    left: 13,
                    right: 11,
                    top: 10,
                    bottom: 10,
                })
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.label(
                                egui::RichText::new(wf.display_name())
                                    .strong()
                                    .color(theme::TEXT_PRIMARY),
                            );
                            ui.label(
                                egui::RichText::new(wf.subtitle())
                                    .small()
                                    .color(theme::TEXT_SECONDARY),
                            );
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add_enabled(
                                    !busy,
                                    theme::accent_button(
                                        "Run Locally",
                                        theme::EMERALD_SOLID,
                                        theme::TEXT_PRIMARY,
                                    ),
                                )
                                .clicked()
                            {
                                self.trigger_narrow_ai(wf, Some(NarrowAiTarget::Local));
                            }
                        });
                    });
                });
            theme::paint_card_stripe(ui, out.response.rect, theme::ACCENT_EMERALD);
            ui.add_space(6.0);
        }
    }

    fn draw_dual_onboarding_choices(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        let busy = self.narrow_ai_rx.is_some();
        let otp_busy = self.cloud_otp_rx.is_some();

        ui.columns(2, |cols| {
            // Option A — Instant Test Drive (3 Free Cloud Runs)
            theme::card_frame(Some(theme::BORDER_CYAN_SOFT)).show(&mut cols[0], |ui| {
                ui.label(
                    egui::RichText::new("OPTION A · INSTANT TEST DRIVE")
                        .small()
                        .strong()
                        .color(theme::ACCENT_CYAN),
                );
                ui.label(
                    egui::RichText::new("Try 3 Free Cloud Runs")
                        .strong()
                        .color(theme::TEXT_PRIMARY),
                );
                ui.label(
                    egui::RichText::new(
                        "No password · no credit card · up to 500 MiB · explicit cloud opt-in only.",
                    )
                    .small()
                    .color(theme::TEXT_SECONDARY),
                );
                ui.add_space(6.0);

                if self.narrow_ai_config.token.is_none() {
                    ui.label(
                        egui::RichText::new("Email (6-digit OTP code):")
                            .small()
                            .color(theme::TEXT_SECONDARY),
                    );
                    ui.add(
                        egui::TextEdit::singleline(&mut self.cloud_otp_email)
                            .desired_width(ui.available_width())
                            .hint_text("you@firm.com"),
                    );
                    ui.add_space(4.0);
                    if ui
                        .add_enabled(!otp_busy, theme::pill_button("Send 6-Digit Code", true))
                        .clicked()
                    {
                        self.request_cloud_otp_async();
                    }

                    if self.cloud_otp_code_sent || !self.cloud_otp_code.is_empty() {
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut self.cloud_otp_code)
                                    .desired_width(110.0)
                                    .hint_text("123456"),
                            );
                            if ui
                                .add_enabled(
                                    !otp_busy,
                                    theme::pill_button("Verify Code", true),
                                )
                                .clicked()
                            {
                                self.verify_cloud_otp_async();
                            }
                        });
                    }

                    if !self.cloud_otp_status.is_empty() {
                        ui.add_space(3.0);
                        ui.label(
                            egui::RichText::new(&self.cloud_otp_status)
                                .small()
                                .color(theme::ACCENT_CYAN_HOVER),
                        );
                    }

                    ui.add_space(6.0);
                    ui.label(
                        egui::RichText::new("Or paste nilc_... key:")
                            .small()
                            .color(theme::TEXT_MUTED),
                    );
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.cloud_api_key_input)
                                .password(true)
                                .desired_width(160.0)
                                .hint_text("nilc_..."),
                        );
                        if ui.small_button("Use Key").clicked() {
                            let trimmed = self.cloud_api_key_input.trim().to_string();
                            if !trimmed.is_empty() {
                                self.narrow_ai_config.token = Some(trimmed);
                                self.cloud_api_key_input.clear();
                                self.cloud_otp_status = "API key saved for this session".into();
                            }
                        }
                    });
                } else {
                    ui.horizontal(|ui| {
                        let badge = match self.cloud_credits_remaining {
                            Some(n) => format!("Cloud Ready · {} runs left", n),
                            None => "Cloud Sign-In Active".to_string(),
                        };
                        theme::status_badge(
                            ui,
                            &badge,
                            theme::ACCENT_EMERALD,
                            theme::EMERALD_TINT,
                        );
                        if ui.small_button("Sign Out").clicked() {
                            self.narrow_ai_config.token = None;
                            self.cloud_credits_remaining = None;
                            self.cloud_otp_code.clear();
                            self.cloud_otp_code_sent = false;
                            self.cloud_otp_status = "Signed out".into();
                        }
                    });
                    ui.add_space(6.0);
                    for wf in NarrowAiWorkflow::ALL {
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(wf.display_name())
                                    .small()
                                    .strong()
                                    .color(theme::TEXT_PRIMARY),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui
                                        .add_enabled(
                                            !busy,
                                            theme::pill_button("Run on Cloud", true),
                                        )
                                        .clicked()
                                    {
                                        self.trigger_narrow_ai(wf, Some(NarrowAiTarget::Cloud));
                                    }
                                },
                            );
                        });
                        ui.add_space(4.0);
                    }
                }
            });

            // Option B — Primary Commercial CTA ($1,499 One-Time Offline Engine)
            theme::card_frame(Some(theme::ACCENT_EMERALD)).show(&mut cols[1], |ui| {
                ui.label(
                    egui::RichText::new("OPTION B · RECOMMENDED FOR FIRMS")
                        .small()
                        .strong()
                        .color(theme::ACCENT_EMERALD),
                );
                ui.label(
                    egui::RichText::new("Own the Offline Engine ($1,499 one-time)")
                        .strong()
                        .color(theme::TEXT_PRIMARY),
                );
                ui.add_space(4.0);
                for bullet in [
                    "• Unlimited local runs on your own CPU/GPU",
                    "• 365 days of model & engine updates",
                    "• Downloaded weights keep working offline forever",
                    "• Zero annual seat tax · runs locally without cloud upload",
                ] {
                    ui.label(
                        egui::RichText::new(bullet)
                            .small()
                            .color(theme::TEXT_SECONDARY),
                    );
                }
                ui.add_space(8.0);
                if self.local_adapt.detected_launcher.is_some() {
                    let starting = self.local_adapt.starting_engine_since.is_some();
                    let label = if starting {
                        "Starting local engine..."
                    } else {
                        "Start Local Engine"
                    };
                    if ui
                        .add_enabled(
                            !starting,
                            theme::accent_button(
                                label,
                                theme::EMERALD_SOLID,
                                theme::TEXT_PRIMARY,
                            ),
                        )
                        .clicked()
                    {
                        self.start_local_engine();
                    }
                } else {
                    if ui
                        .add(theme::accent_button(
                            "Get Local License ($1,499)",
                            theme::EMERALD_SOLID,
                            theme::TEXT_PRIMARY,
                        ))
                        .clicked()
                    {
                        ctx.open_url(egui::OpenUrl::new_tab(LOCAL_LICENSE_URL));
                    }
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(LOCAL_INSTALL_CMD)
                                .small()
                                .monospace()
                                .color(theme::ACCENT_EMERALD),
                        );
                        if ui.small_button("Copy").clicked() {
                            ctx.copy_text(LOCAL_INSTALL_CMD.to_string());
                            self.narrow_ai_last_msg =
                                format!("Copied `{}` to clipboard", LOCAL_INSTALL_CMD);
                            self.status_msg = self.narrow_ai_last_msg.clone();
                        }
                    });
                }
            });
        });

        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            ui.label(
                egui::RichText::new(
                    "Need occasional cloud overflow? Non-expiring packs ($79 / 10 · $199 / 40) at",
                )
                .small()
                .color(theme::TEXT_MUTED),
            );
            ui.hyperlink_to("cad.northidaholabs.com", CLOUD_PACKS_URL);
        });
    }

    fn draw_batch_queue_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if ui
                .add_enabled(
                    self.pick_batch_files_rx.is_none(),
                    theme::pill_button("+ Add Files…", false),
                )
                .clicked()
            {
                self.open_batch_files_dialog_async();
            }
            if let Some(cur) = self.cloud.source_path.clone() {
                if ui.add(theme::pill_button("+ Current", false)).clicked()
                    && !self.batch_files.contains(&cur)
                {
                    self.batch_files.push(cur);
                }
            }
            if ui.add(theme::pill_button("Clear", false)).clicked() && self.batch_rx.is_none() {
                self.batch_files.clear();
                self.batch_items.clear();
            }
        });
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.batch_wf_corridor, "Roadway Extraction AI");
            ui.checkbox(&mut self.batch_wf_canopy, "Canopy & Tree AI");
        });
        if self.narrow_ai_config.token.is_none()
            && self.narrow_ai_config.target == NarrowAiTarget::Cloud
        {
            self.narrow_ai_config.target = NarrowAiTarget::Local;
        }
        let batch_target = if self.narrow_ai_config.target == NarrowAiTarget::Cloud
            && self.narrow_ai_config.token.is_some()
        {
            NarrowAiTarget::Cloud
        } else {
            NarrowAiTarget::Local
        };
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("Target:")
                    .small()
                    .color(theme::TEXT_MUTED),
            );
            ui.selectable_value(
                &mut self.narrow_ai_config.target,
                NarrowAiTarget::Local,
                "Local (Air-Gapped)",
            );
            ui.add_enabled_ui(self.narrow_ai_config.token.is_some(), |ui| {
                ui.selectable_value(
                    &mut self.narrow_ai_config.target,
                    NarrowAiTarget::Cloud,
                    "Cloud (Explicit Opt-In)",
                );
            });
        });
        if batch_target == NarrowAiTarget::Local {
            self.draw_active_adapter_badge(ui);
        }
        let mut selected_wfs = Vec::new();
        if self.batch_wf_corridor {
            selected_wfs.push(NarrowAiWorkflow::Corridor);
        }
        if self.batch_wf_canopy {
            selected_wfs.push(NarrowAiWorkflow::Canopy);
        }
        let total_jobs = self.batch_files.len() * selected_wfs.len();
        let start_label = if batch_target == NarrowAiTarget::Cloud {
            format!("Start Cloud Batch ({} jobs)", total_jobs)
        } else {
            format!("Start Local Batch ({} jobs)", total_jobs)
        };
        if ui
            .add_enabled(
                self.batch_rx.is_none() && total_jobs > 0,
                theme::pill_button(start_label, true),
            )
            .clicked()
        {
            let files = self.batch_files.clone();
            if let Err(e) = self.start_batch_queue(files, selected_wfs, Some(batch_target)) {
                self.narrow_ai_last_msg = e;
            }
        }
        ui.add_space(4.0);
        egui::ScrollArea::vertical()
            .max_height(180.0)
            .show(ui, |ui| {
                if self.batch_items.is_empty() {
                    for p in &self.batch_files {
                        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("tile.laz");
                        ui.label(
                            egui::RichText::new(format!("• {}", name))
                                .small()
                                .color(theme::TEXT_SECONDARY),
                        );
                    }
                } else {
                    for it in &self.batch_items {
                        let (tag, col) = match it.state {
                            BatchItemState::Queued => ("QUEUED", theme::TEXT_MUTED),
                            BatchItemState::Running => ("RUN", theme::ACCENT_CYAN),
                            BatchItemState::Completed => ("DONE", theme::ACCENT_EMERALD),
                            BatchItemState::Failed => ("ERR", theme::ACCENT_ROSE),
                            BatchItemState::Cancelled => ("STOP", theme::ACCENT_AMBER),
                        };
                        let name = it
                            .file
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("tile.laz");
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new(tag).small().strong().color(col));
                            ui.label(
                                egui::RichText::new(format!(
                                    "{} · {}",
                                    name,
                                    it.workflow.display_name()
                                ))
                                .small()
                                .color(theme::TEXT_PRIMARY),
                            );
                        });
                    }
                }
            });
    }

    fn draw_history_tab(&mut self, ui: &mut egui::Ui) {
        if self.inventory_runs.is_empty() {
            ui.add_space(8.0);
            ui.label(
                egui::RichText::new(
                    "No processed AI runs recorded yet. Run Roadway Extraction AI or Canopy & Tree AI to build your local history.",
                )
                .small()
                .color(theme::TEXT_MUTED),
            );
            return;
        }

        let current_cloud = self.cloud.source_path.clone();
        let mut selected_run: Option<ProcessedRunRecord> = None;

        egui::ScrollArea::vertical()
            .max_height(280.0)
            .show(ui, |ui| {
                for rec in &self.inventory_runs {
                    let cloud_exists = rec.cloud_path.is_file();
                    let is_open = current_cloud.as_deref() == Some(rec.cloud_path.as_path());
                    let fname = rec
                        .cloud_path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("scan.laz");
                    let has_dxf = rec.dxf_path.as_ref().is_some_and(|p| p.is_file());
                    let has_qa = rec.qa_json_path.as_ref().is_some_and(|p| p.is_file());
                    let has_asprs = rec.asprs_grid_path.as_ref().is_some_and(|p| p.is_file());

                    theme::card_frame(Some(theme::BORDER_SUBTLE))
                        .inner_margin(egui::Margin::symmetric(10, 8))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new(fname)
                                        .strong()
                                        .color(theme::TEXT_PRIMARY),
                                )
                                .on_hover_text(rec.cloud_path.display().to_string());
                                if !cloud_exists {
                                    ui.label(
                                        egui::RichText::new("(missing)")
                                            .small()
                                            .color(theme::ACCENT_ROSE),
                                    );
                                }
                                let (badge_fg, badge_bg) = if rec.is_local {
                                    (theme::ACCENT_EMERALD, theme::EMERALD_TINT)
                                } else {
                                    (theme::ACCENT_CYAN, theme::CYAN_TINT)
                                };
                                theme::status_badge(ui, &rec.workflow_label, badge_fg, badge_bg);

                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        let btn_label = if is_open { "Load" } else { "Open" };
                                        let can_act = cloud_exists && rec.has_existing_artifact();
                                        if ui
                                            .add_enabled(
                                                can_act,
                                                theme::accent_button(
                                                    btn_label,
                                                    theme::EMERALD_SOLID,
                                                    theme::TEXT_PRIMARY,
                                                ),
                                            )
                                            .clicked()
                                        {
                                            selected_run = Some(rec.clone());
                                        }
                                    },
                                );
                            });

                            if !rec.summary.is_empty() {
                                ui.label(
                                    egui::RichText::new(&rec.summary)
                                        .small()
                                        .color(theme::TEXT_SECONDARY),
                                );
                            }

                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 4.0;
                                if has_dxf {
                                    theme::status_badge(
                                        ui,
                                        "DXF",
                                        theme::ACCENT_CYAN,
                                        theme::CYAN_TINT,
                                    );
                                }
                                if has_qa {
                                    theme::status_badge(
                                        ui,
                                        "QA",
                                        theme::ACCENT_AMBER,
                                        theme::AMBER_TINT,
                                    );
                                }
                                if has_asprs {
                                    theme::status_badge(
                                        ui,
                                        "ASPRS",
                                        theme::ACCENT_EMERALD,
                                        theme::EMERALD_TINT,
                                    );
                                }
                            });
                        });
                    ui.add_space(5.0);
                }
            });

        if let Some(rec) = selected_run {
            self.open_inventory_run(rec);
        }
    }
}
