use crate::palette::{filtered_palette_commands, resolve_palette_enter};
use crate::viewport::{
    asprs_class_name, cloud_is_unclassified_only, format_compact_count, DRAFT_LAYERS,
    DROP_POINT_LAYERS,
};
use crate::PccApp;
use eframe::egui;
use pcc_core::QaStatus;
use pcc_render::ColorMode;

impl PccApp {
    pub(crate) fn draw_top_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("pcc_top_bar").show(ctx, |ui| {
            ui.add_space(3.0);
            ui.horizontal(|ui| {
                ui.strong("PointCloudCraft");
                ui.separator();
                self.draw_workflow_stepper(ui);

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .button("Cmd+K")
                        .on_hover_text("Command Palette (Cmd/Ctrl+K)")
                        .clicked()
                    {
                        self.show_palette = !self.show_palette;
                    }
                    if ui
                        .toggle_value(&mut self.show_narrow_ai, "Extract AI Features")
                        .on_hover_text("Run Roadway Extraction AI or Canopy & Tree AI (local air-gapped or cloud test drive)")
                        .changed()
                        && self.show_narrow_ai
                    {
                        self.refresh_narrow_ai_health();
                    }
                    ui.toggle_value(&mut self.show_copilot, "AI Copilot")
                        .on_hover_text("Toggle local-first Foundation LLM Copilot (Cmd/Ctrl+I)");
                    ui.toggle_value(&mut self.show_guide, "?")
                        .on_hover_text("Toggle Quick Guide");
                    ui.toggle_value(&mut self.show_qa, "Right")
                        .on_hover_text("Toggle QA Review Panel (Q)");
                    ui.toggle_value(&mut self.show_profile, "Bottom")
                        .on_hover_text("Toggle 2D Cross-Section Profile Pane");
                    if ui
                        .toggle_value(&mut self.show_slicer, "Left")
                        .on_hover_text("Toggle 3D Clip-Box Slicer Panel")
                        .changed()
                    {
                        self.slice.enabled = self.show_slicer || self.profile_sync_3d;
                        self.refresh_lines();
                    }
                    ui.separator();
                    ui.label(
                        egui::RichText::new(format!(
                            "{} · {}",
                            self.cloud.crs.label, self.cloud.crs.units
                        ))
                        .small()
                        .color(egui::Color32::from_rgb(130, 200, 255)),
                    )
                    .on_hover_text("Detected CRS & Linear Units (f64 world space)");
                });
            });
            ui.add_space(3.0);
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Lens:").small().weak());
                ui.selectable_value(&mut self.color_mode, ColorMode::Rgb, "1 RGB");
                ui.selectable_value(&mut self.color_mode, ColorMode::Intensity, "2 Intensity");
                ui.selectable_value(&mut self.color_mode, ColorMode::Elevation, "3 Elevation");
                ui.selectable_value(&mut self.color_mode, ColorMode::AsprsClass, "4 ASPRS");

                ui.separator();
                ui.add(egui::Slider::new(&mut self.point_size, 1.0..=8.0).text("Point px"));
                ui.checkbox(&mut self.auto_point_size, "Auto")
                    .on_hover_text("Automatically scale point size with camera zoom distance");
                ui.checkbox(&mut self.edl_enabled, "EDL")
                    .on_hover_text("Eye-Dome Lighting: real-time depth contrast shading");
                ui.menu_button("Engine", |ui| {
                    ui.checkbox(&mut self.compute_raster, "Compute Rasterizer")
                        .on_hover_text("Pure-WGSL compute-shader software rasterizer (atomicMin + screen-space gather)");
                    ui.checkbox(&mut self.fast_orbit_lod, "Fast Orbit LOD (16M)")
                        .on_hover_text("Use 16M-pt decimated preview while dragging huge (>16M pt) clouds");
                    if ui
                        .checkbox(&mut self.show_grid, "Ground Grid")
                        .on_hover_text("Show or hide the 3D ground reference grid")
                        .changed()
                    {
                        self.refresh_lines();
                    }
                });
                let hidden_populated = self
                    .class_counts
                    .iter()
                    .enumerate()
                    .filter(|(c, &n)| n > 0 && (self.class_mask & (1u32 << (*c as u32))) == 0)
                    .count();
                let unclassified_only = cloud_is_unclassified_only(&self.class_counts);
                let classes_label = if hidden_populated > 0 {
                    format!("Classes ({} hidden)", hidden_populated)
                } else if unclassified_only {
                    "Classes (Unclassified)".to_string()
                } else {
                    "Classes".to_string()
                };
                ui.menu_button(classes_label, |ui| {
                    if unclassified_only {
                        let total: usize = self.class_counts.iter().sum();
                        ui.label(
                            egui::RichText::new(format!(
                                "All {} pts in this scan are Unclassified (no ground/tree/building labels yet).",
                                format_compact_count(total)
                            ))
                            .small()
                            .color(egui::Color32::from_rgb(245, 206, 110)),
                        );
                        if ui
                            .button("Classify with Narrow AI…")
                            .on_hover_text("Open Roadway Extraction AI / Canopy & Tree AI")
                            .clicked()
                        {
                            self.show_narrow_ai = true;
                            self.refresh_narrow_ai_health();
                            ui.close_menu();
                        }
                        ui.separator();
                    }
                    ui.horizontal(|ui| {
                        if ui.small_button("Show All").clicked() {
                            self.class_mask = u32::MAX;
                        }
                        if self.class_counts[2] > 0 && ui.small_button("Ground Only").clicked() {
                            self.class_mask = 1u32 << 2;
                        }
                    });
                    ui.separator();
                    let mut any_shown = false;
                    for (code, &count) in self.class_counts.iter().enumerate() {
                        if count == 0 {
                            continue;
                        }
                        any_shown = true;
                        let bit = 1u32 << (code as u32);
                        let mut vis = (self.class_mask & bit) != 0;
                        let label = format!(
                            "{} ({}) · {}",
                            asprs_class_name(code as u8),
                            code,
                            format_compact_count(count)
                        );
                        if ui.checkbox(&mut vis, label).changed() {
                            if vis {
                                self.class_mask |= bit;
                            } else {
                                self.class_mask &= !bit;
                            }
                        }
                    }
                    if !any_shown {
                        ui.label(egui::RichText::new("Loading points…").small().weak());
                    }
                });
                ui.separator();
                if ui
                    .toggle_value(&mut self.measure_mode, "Measure (M)")
                    .on_hover_text("Click 3D cloud points to measure exact f64 E/N/Z, distance, grade%, and area")
                    .changed()
                    && self.measure_mode
                {
                    self.draft_mode = false;
                    self.drop_point_mode = false;
                }
                if ui
                    .toggle_value(&mut self.draft_mode, "Draft (D)")
                    .on_hover_text("Click 3D cloud points to snap manual 3D polylines into the DXF export")
                    .changed()
                    && self.draft_mode
                {
                    self.measure_mode = false;
                    self.drop_point_mode = false;
                }
                if self.draft_mode {
                    egui::ComboBox::from_id_salt("pcc_draft_layer_combo")
                        .selected_text(&self.draft_layer)
                        .width(120.0)
                        .show_ui(ui, |ui| {
                            for &layer in DRAFT_LAYERS {
                                ui.selectable_value(&mut self.draft_layer, layer.to_string(), layer);
                            }
                        });
                    if ui
                        .add_enabled(self.draft_active.len() >= 2, egui::Button::new("Finish"))
                        .on_hover_text("Finish current polyline (Enter)")
                        .clicked()
                    {
                        self.finish_active_draft();
                    }
                }
                if ui
                    .toggle_value(&mut self.drop_point_mode, "+ Point (P)")
                    .on_hover_text("Click 3D cloud to drop a human-verified POLE / SIGN point into the DXF")
                    .changed()
                    && self.drop_point_mode
                {
                    self.measure_mode = false;
                    self.draft_mode = false;
                }
                if self.drop_point_mode {
                    egui::ComboBox::from_id_salt("pcc_drop_point_layer_combo")
                        .selected_text(&self.drop_point_layer)
                        .width(80.0)
                        .show_ui(ui, |ui| {
                            for &layer in DROP_POINT_LAYERS {
                                ui.selectable_value(
                                    &mut self.drop_point_layer,
                                    layer.to_string(),
                                    layer,
                                );
                            }
                        });
                }
                if ui
                    .add_enabled(!self.undo_stack.is_empty(), egui::Button::new("Undo"))
                    .on_hover_text("Undo last draft or QA decision (Cmd/Ctrl+Z)")
                    .clicked()
                {
                    self.undo();
                }
                if let Some(cls) = self.highlight_class {
                    ui.separator();
                    let cls_name = match cls {
                        2 => "Ground",
                        3 => "Low Veg",
                        4 => "Med Veg",
                        5 => "Veg",
                        6 => "Building",
                        9 => "Water",
                        11 => "Road",
                        14 => "Wire",
                        15 => "Pole",
                        _ => "Class",
                    };
                    if ui
                        .add(
                            egui::Button::new(
                                egui::RichText::new(format!("Spotlight: {} ({}) [x]", cls_name, cls))
                                    .small()
                                    .strong()
                                    .color(egui::Color32::from_rgb(255, 200, 120)),
                            )
                            .fill(egui::Color32::from_rgb(72, 42, 16)),
                        )
                        .on_hover_text("Click to clear ASPRS class spotlight")
                        .clicked()
                    {
                        self.highlight_class = None;
                    }
                }
            });
            if self.show_copilot {
                ui.add_space(3.0);
                ui.horizontal(|ui| {
                    let mode_badge = self.copilot_config.badge_label();
                    ui.label(
                        egui::RichText::new(mode_badge)
                            .small()
                            .strong()
                            .color(egui::Color32::from_rgb(110, 220, 165)),
                    );
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut self.copilot_prompt)
                            .desired_width(420.0)
                            .hint_text("Ask Copilot: \"show ASPRS and fly to QA-002\", \"top view\", \"what CRS is this?\""),
                    );
                    let run_clicked = ui
                        .add_enabled(self.copilot_rx.is_none(), egui::Button::new("Run"))
                        .clicked();
                    if (resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                        || run_clicked
                    {
                        self.submit_copilot_prompt();
                    }
                    if !self.copilot_reply.is_empty() {
                        ui.separator();
                        ui.label(
                            egui::RichText::new(&self.copilot_reply)
                                .small()
                                .color(egui::Color32::from_rgb(200, 214, 232)),
                        );
                    }
                    if !self.pending_copilot_qa.is_empty() {
                        let summary = if self.pending_copilot_qa.len() == 1 {
                            let (id, st) = &self.pending_copilot_qa[0];
                            let verb = if *st == QaStatus::Accepted { "Accept" } else { "Reject" };
                            format!("Confirm {} {}", verb, id)
                        } else {
                            format!("Confirm {} QA Decisions", self.pending_copilot_qa.len())
                        };
                        if ui
                            .add(
                                egui::Button::new(summary)
                                    .fill(egui::Color32::from_rgb(38, 108, 66)),
                            )
                            .clicked()
                        {
                            self.push_undo_snapshot();
                            let staged = std::mem::take(&mut self.pending_copilot_qa);
                            let mut applied = 0usize;
                            for (flag_id, status) in staged {
                                if let Some(idx) = self
                                    .qa_queue
                                    .flags
                                    .iter()
                                    .position(|f| f.id.eq_ignore_ascii_case(&flag_id))
                                {
                                    self.qa_queue.active_index = idx;
                                    self.qa_queue.set_active_status(status);
                                    applied += 1;
                                }
                            }
                            self.refresh_lines();
                            self.focus_active_qa();
                            self.status_msg = format!("Confirmed {} QA decision(s)", applied);
                        }
                        if ui.button("Cancel").clicked() {
                            self.pending_copilot_qa.clear();
                        }
                    }
                });
            }
            ui.add_space(2.0);
        });
    }

    pub(crate) fn draw_status_bar(&self, ctx: &egui::Context) {
        egui::TopBottomPanel::bottom("pcc_status_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(&self.status_msg).small());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(egui::RichText::new(format!("{:.0} FPS", self.fps_ema)).small());
                    ui.separator();
                    ui.label(
                        egui::RichText::new(format!("{} pts", self.cloud.points.len())).small(),
                    );
                    ui.separator();
                    ui.label(
                        egui::RichText::new(format!(
                            "f64 Origin: ({:.1}, {:.1}, {:.1})",
                            self.cloud.origin_world.x,
                            self.cloud.origin_world.y,
                            self.cloud.origin_world.z
                        ))
                        .small()
                        .weak(),
                    );
                });
            });
        });
    }

    pub(crate) fn draw_slicer_panel(&mut self, ctx: &egui::Context) {
        if self.show_slicer {
            egui::SidePanel::left("pcc_slicer")
                .default_width(245.0)
                .show(ctx, |ui| {
                    ui.heading("3D Clip-Box Slicer");
                    let mut changed = false;
                    changed |= ui
                        .checkbox(&mut self.slice.enabled, "Enable Clip Box")
                        .changed();
                    let min_b = self.cloud.bounds.min_local;
                    let max_b = self.cloud.bounds.max_local;
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.slice.min[0], min_b[0]..=max_b[0])
                                .text("X min"),
                        )
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.slice.max[0], min_b[0]..=max_b[0])
                                .text("X max"),
                        )
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.slice.min[1], min_b[1]..=max_b[1])
                                .text("Y min"),
                        )
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.slice.max[1], min_b[1]..=max_b[1])
                                .text("Y max"),
                        )
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.slice.min[2], min_b[2]..=max_b[2])
                                .text("Z min"),
                        )
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.slice.max[2], min_b[2]..=max_b[2])
                                .text("Z max"),
                        )
                        .changed();
                    if ui.button("Reset Bounds").clicked() {
                        self.slice.min = min_b;
                        self.slice.max = max_b;
                        changed = true;
                    }
                    if changed {
                        self.refresh_lines();
                    }
                });
        }
    }

    pub(crate) fn draw_command_palette(&mut self, ctx: &egui::Context) {
        if self.show_palette {
            egui::Window::new("Command Palette & AI Copilot (Cmd/Ctrl+K)")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_TOP, [0.0, 68.0])
                .show(ctx, |ui| {
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut self.palette_query)
                            .desired_width(380.0)
                            .hint_text("Type a command (e.g. slice, export dxf) or ask Copilot…"),
                    );
                    resp.request_focus();
                    let matches = filtered_palette_commands(&self.palette_query);
                    let mut chosen: Option<String> = None;
                    for cmd in &matches {
                        if ui.selectable_label(false, *cmd).clicked() {
                            chosen = Some((*cmd).to_string());
                        }
                    }
                    let trimmed = self.palette_query.trim().to_string();
                    if !trimmed.is_empty()
                        && matches.is_empty()
                        && ui
                            .selectable_label(true, format!("Ask AI Copilot: \"{}\"", trimmed))
                            .clicked()
                    {
                        if self.copilot_rx.is_some() {
                            self.status_msg = "Copilot is busy — wait for current response".into();
                        } else {
                            self.copilot_prompt = trimmed.clone();
                            self.show_copilot = true;
                            self.submit_copilot_prompt();
                            self.show_palette = false;
                        }
                    }
                    if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                        self.show_palette = false;
                    }
                    if ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                        if !matches.is_empty() {
                            chosen = Some(resolve_palette_enter(&self.palette_query));
                        } else if !trimmed.is_empty() {
                            if self.copilot_rx.is_some() {
                                self.status_msg =
                                    "Copilot is busy — wait for current response".into();
                            } else {
                                self.copilot_prompt = trimmed;
                                self.show_copilot = true;
                                self.submit_copilot_prompt();
                                self.show_palette = false;
                            }
                        }
                    }
                    if let Some(cmd) = chosen {
                        self.execute_command(&cmd);
                        self.show_palette = false;
                    }
                });
        }
    }
}
