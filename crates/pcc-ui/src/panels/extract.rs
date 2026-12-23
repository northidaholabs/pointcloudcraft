use crate::PccApp;
use eframe::egui;
use pcc_core::{BatchItemState, NarrowAiTarget, NarrowAiWorkflow};
use std::sync::mpsc;

impl PccApp {
    pub(crate) fn draw_extract_window(&mut self, ctx: &egui::Context) {
        if self.show_narrow_ai {
            egui::Window::new("North Idaho Labs — Narrow AI Extraction")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::RIGHT_TOP, [-14.0, 72.0])
                .show(ctx, |ui| {
                    ui.set_min_width(340.0);
                    ui.horizontal(|ui| {
                        let (badge, col) = if self.narrow_ai_local_ready {
                            (
                                "Local Workstation GPU: Ready",
                                egui::Color32::from_rgb(76, 214, 130),
                            )
                        } else if self.narrow_ai_config.token.is_some() {
                            (
                                "Cloud GPU (PAYG): Ready",
                                egui::Color32::from_rgb(100, 185, 255),
                            )
                        } else {
                            (
                                "Local GPU Offline · Cloud Sign-In Required",
                                egui::Color32::from_rgb(245, 180, 70),
                            )
                        };
                        ui.label(egui::RichText::new(badge).small().strong().color(col));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("x").clicked() {
                                self.show_narrow_ai = false;
                            }
                            if ui.small_button("Refresh").clicked() {
                                self.refresh_narrow_ai_health();
                            }
                        });
                    });
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut self.narrow_ai_batch_tab, false, "Single Cloud");
                        ui.selectable_value(
                            &mut self.narrow_ai_batch_tab,
                            true,
                            format!("Batch Queue ({})", self.batch_files.len()),
                        );
                    });
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Engine:").small().weak());
                        ui.selectable_value(
                            &mut self.narrow_ai_config.target,
                            NarrowAiTarget::Auto,
                            "Auto",
                        );
                        ui.selectable_value(
                            &mut self.narrow_ai_config.target,
                            NarrowAiTarget::Local,
                            "Local GPU",
                        );
                        ui.selectable_value(
                            &mut self.narrow_ai_config.target,
                            NarrowAiTarget::Cloud,
                            "Cloud GPU",
                        );
                    });
                    ui.separator();

                    if !self.narrow_ai_batch_tab {
                        let busy = self.narrow_ai_rx.is_some();
                        for wf in NarrowAiWorkflow::ALL {
                            egui::Frame::NONE
                                .fill(egui::Color32::from_rgb(22, 27, 37))
                                .stroke(egui::Stroke::new(
                                    1.0_f32,
                                    egui::Color32::from_rgb(46, 56, 74),
                                ))
                                .corner_radius(7.0)
                                .inner_margin(egui::Margin::same(10))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.horizontal(|ui| {
                                        ui.vertical(|ui| {
                                            ui.strong(wf.display_name());
                                            ui.label(
                                                egui::RichText::new(wf.subtitle())
                                                    .small()
                                                    .color(egui::Color32::from_rgb(175, 188, 206)),
                                            );
                                        });
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                if ui
                                                    .add_enabled(
                                                        !busy,
                                                        egui::Button::new("Run").fill(
                                                            egui::Color32::from_rgb(34, 104, 196),
                                                        ),
                                                    )
                                                    .clicked()
                                                {
                                                    self.trigger_narrow_ai(wf, None);
                                                }
                                            },
                                        );
                                    });
                                });
                            ui.add_space(6.0);
                        }
                    } else {
                        ui.horizontal(|ui| {
                            if ui
                                .add_enabled(
                                    self.pick_batch_files_rx.is_none(),
                                    egui::Button::new("+ Add Files…"),
                                )
                                .clicked()
                            {
                                let (tx, rx) = mpsc::channel();
                                self.pick_batch_files_rx = Some(rx);
                                std::thread::spawn(move || {
                                    let picked = rfd::FileDialog::new()
                                        .add_filter(
                                            "Point Clouds (.laz, .las, .ply)",
                                            &["las", "laz", "ply", "LAS", "LAZ", "PLY"],
                                        )
                                        .pick_files();
                                    let _ = tx.send(picked);
                                });
                            }
                            if let Some(cur) = self.cloud.source_path.clone() {
                                if ui.button("+ Current").clicked()
                                    && !self.batch_files.contains(&cur)
                                {
                                    self.batch_files.push(cur);
                                }
                            }
                            if ui.button("Clear").clicked() && self.batch_rx.is_none() {
                                self.batch_files.clear();
                                self.batch_items.clear();
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.checkbox(&mut self.batch_wf_corridor, "Roadway Extraction AI");
                            ui.checkbox(&mut self.batch_wf_canopy, "Canopy & Tree AI");
                        });
                        let mut selected_wfs = Vec::new();
                        if self.batch_wf_corridor {
                            selected_wfs.push(NarrowAiWorkflow::Corridor);
                        }
                        if self.batch_wf_canopy {
                            selected_wfs.push(NarrowAiWorkflow::Canopy);
                        }
                        let total_jobs = self.batch_files.len() * selected_wfs.len();
                        if ui
                            .add_enabled(
                                self.batch_rx.is_none() && total_jobs > 0,
                                egui::Button::new(format!("Start Batch ({} jobs)", total_jobs))
                                    .fill(egui::Color32::from_rgb(34, 104, 196)),
                            )
                            .clicked()
                        {
                            let files = self.batch_files.clone();
                            if let Err(e) = self.start_batch_queue(files, selected_wfs, None) {
                                self.narrow_ai_last_msg = e;
                            }
                        }
                        ui.add_space(4.0);
                        egui::ScrollArea::vertical()
                            .max_height(180.0)
                            .show(ui, |ui| {
                                if self.batch_items.is_empty() {
                                    for p in &self.batch_files {
                                        let name = p
                                            .file_name()
                                            .and_then(|s| s.to_str())
                                            .unwrap_or("tile.laz");
                                        ui.label(
                                            egui::RichText::new(format!("• {}", name)).small(),
                                        );
                                    }
                                } else {
                                    for it in &self.batch_items {
                                        let (tag, col) = match it.state {
                                            BatchItemState::Queued => {
                                                ("QUEUED", egui::Color32::GRAY)
                                            }
                                            BatchItemState::Running => {
                                                ("RUN", egui::Color32::from_rgb(100, 190, 255))
                                            }
                                            BatchItemState::Completed => {
                                                ("DONE", egui::Color32::from_rgb(76, 214, 130))
                                            }
                                            BatchItemState::Failed => {
                                                ("ERR", egui::Color32::from_rgb(235, 92, 92))
                                            }
                                            BatchItemState::Cancelled => {
                                                ("STOP", egui::Color32::from_rgb(230, 180, 75))
                                            }
                                        };
                                        let name = it
                                            .file
                                            .file_name()
                                            .and_then(|s| s.to_str())
                                            .unwrap_or("tile.laz");
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                egui::RichText::new(tag)
                                                    .small()
                                                    .strong()
                                                    .color(col),
                                            );
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "{} · {}",
                                                    name,
                                                    it.workflow.display_name()
                                                ))
                                                .small(),
                                            );
                                        });
                                    }
                                }
                            });
                    }

                    if !self.narrow_ai_last_msg.is_empty() {
                        ui.label(
                            egui::RichText::new(&self.narrow_ai_last_msg)
                                .small()
                                .color(egui::Color32::from_rgb(200, 214, 232)),
                        );
                    }
                });
        }
    }
}
