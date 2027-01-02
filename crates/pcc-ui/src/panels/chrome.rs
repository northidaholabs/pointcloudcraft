use crate::palette::{filtered_palette_commands, resolve_palette_enter};
use crate::theme;
use crate::viewport::{
    asprs_class_name, cloud_is_unclassified_only, format_compact_count, format_grouped_count,
};
use crate::PccApp;
use eframe::egui;
use pcc_core::QaStatus;

impl PccApp {
    /// Anchor a road elevation Z-slab (`-0.45 m .. +0.65 m`) on estimated ground/road elevation
    /// rather than bbox center (which sits in the canopy on tall-tree corridors).
    pub(crate) fn apply_road_z_slab(&mut self) {
        let min_b = self.cloud.bounds.min_local;
        let max_b = self.cloud.bounds.max_local;
        let ground_z = {
            let pts = &self.cloud.points;
            let step = (pts.len() / 20_000).max(1);
            let tx = self.camera.target.x;
            let ty = self.camera.target.y;
            let mut near_ground = Vec::new();
            let mut all_ground = Vec::new();
            let mut all_z = Vec::new();
            for pt in pts.iter().step_by(step) {
                let z = pt.pos[2];
                all_z.push(z);
                if self.cloud.has_classifications {
                    let cls = pt.classification();
                    if cls == 2 || cls == 11 {
                        all_ground.push(z);
                        let dx = pt.pos[0] - tx;
                        let dy = pt.pos[1] - ty;
                        if dx * dx + dy * dy <= 25.0 * 25.0 {
                            near_ground.push(z);
                        }
                    }
                }
            }
            let pick = |vals: &mut Vec<f32>, pct: f32| -> Option<f32> {
                if vals.is_empty() {
                    return None;
                }
                let k = (((vals.len() - 1) as f32) * pct).round() as usize;
                let k = k.min(vals.len() - 1);
                let (_, v, _) = vals.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
                Some(*v)
            };
            pick(&mut near_ground, 0.5)
                .or_else(|| pick(&mut all_ground, 0.5))
                .or_else(|| pick(&mut all_z, 0.05))
                .unwrap_or_else(|| self.camera.target.z.clamp(min_b[2], max_b[2]))
        };
        let z = ground_z.clamp(min_b[2], max_b[2]);
        self.slice.min = [min_b[0], min_b[1], (z - 0.45).max(min_b[2])];
        self.slice.max = [max_b[0], max_b[1], (z + 0.65).min(max_b[2])];
        self.slice.enabled = true;
        self.profile_sync_3d = false;
    }

    pub(crate) fn draw_top_bar(&mut self, ctx: &egui::Context) {
        let top_frame = egui::Frame::NONE
            .fill(theme::PANEL_SURFACE)
            .stroke(egui::Stroke::new(1.0_f32, theme::BORDER_HAIRLINE))
            .inner_margin(egui::Margin::symmetric(12, 4));

        egui::TopBottomPanel::top("pcc_top_bar")
            .frame(top_frame)
            .show(ctx, |ui| {
                // Primary 38 px airy header row: cloud + CRS chip on left, workflow stepper,
                // quiet Local Engine dot + Electric-Cyan Extract AI pill + panel toggles on right.
                ui.allocate_ui_with_layout(
                    egui::vec2(ui.available_width(), 30.0),
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        ui.label(
                            egui::RichText::new("PointCloudCraft")
                                .strong()
                                .color(theme::TEXT_PRIMARY),
                        );
                        self.draw_file_menu(ui);

                        // Clickable cloud + CRS/units chip (opens non-mutating units override popover)
                        self.draw_units_chip(ui);

                        ui.add_space(4.0);
                        self.draw_tile_controls(ui);
                        self.draw_workflow_stepper(ui);

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 5.0;

                            // Clean panel toggles
                            if ui
                                .add(theme::pill_button("?", self.show_guide))
                                .on_hover_text("Toggle Quick Guide")
                                .clicked()
                            {
                                self.show_guide = !self.show_guide;
                            }
                            if ui
                                .add(theme::pill_button("Right", self.show_qa))
                                .on_hover_text("Toggle QA Review Panel (Q)")
                                .clicked()
                            {
                                self.show_qa = !self.show_qa;
                            }
                            if ui
                                .add(theme::pill_button("Bottom", self.show_profile))
                                .on_hover_text("Toggle 2D Cross-Section Profile Pane")
                                .clicked()
                            {
                                self.show_profile = !self.show_profile;
                            }
                            if ui
                                .add(theme::pill_button("Left", self.show_slicer))
                                .on_hover_text("Toggle 3D Clip-Box Slicer Panel")
                                .clicked()
                            {
                                self.show_slicer = !self.show_slicer;
                                self.slice.enabled = self.show_slicer || self.profile_sync_3d;
                                self.refresh_lines();
                            }
                            if ui
                                .add(theme::pill_button("X9 Scanner", self.x9_scanner.show_window))
                                .on_hover_text(
                                    "Open Live X9 Scanner 3D Field Cockpit (HTTP bridge + .tzf sync)",
                                )
                                .clicked()
                            {
                                self.x9_scanner.show_window = !self.x9_scanner.show_window;
                                if self.x9_scanner.show_window && !self.x9_scanner.connected {
                                    self.start_x9_refresh();
                                }
                            }
                            if ui
                                .add(theme::pill_button("Copilot", self.show_copilot))
                                .on_hover_text(
                                    "Toggle local-first Foundation LLM Copilot (Cmd/Ctrl+I)",
                                )
                                .clicked()
                            {
                                self.show_copilot = !self.show_copilot;
                            }

                            // Primary Electric-Cyan Extract AI pill
                            let extract_btn = egui::Button::new(
                                egui::RichText::new("Extract AI")
                                    .small()
                                    .strong()
                                    .color(theme::INK_ON_CYAN),
                            )
                            .fill(if self.show_narrow_ai {
                                theme::ACCENT_CYAN_HOVER
                            } else {
                                theme::ACCENT_CYAN
                            })
                            .stroke(egui::Stroke::new(1.0_f32, theme::ACCENT_CYAN_HOVER))
                            .corner_radius(theme::RADIUS_PILL);
                            if ui
                                .add(extract_btn)
                                .on_hover_text(
                                    "Run Roadway Extraction AI or Canopy & Tree AI (local air-gapped or cloud test drive)",
                                )
                                .clicked()
                            {
                                self.show_narrow_ai = !self.show_narrow_ai;
                                if self.show_narrow_ai {
                                    self.refresh_inventory();
                                    self.refresh_narrow_ai_health();
                                }
                            }

                            // Quiet Local Engine status indicator dot
                            let (dot_col, dot_tip) = if self.narrow_ai_local_ready {
                                (
                                    theme::ACCENT_EMERALD,
                                    "Local Air-Gapped Engine Ready · Unlimited Runs",
                                )
                            } else if self.narrow_ai_health_rx.is_some() {
                                (theme::ACCENT_CYAN, "Probing Local Engine…")
                            } else {
                                (
                                    theme::TEXT_MUTED,
                                    "Local Engine Offline · Click Extract AI to connect or test drive",
                                )
                            };
                            let (dot_rect, dot_resp) = ui.allocate_exact_size(
                                egui::vec2(14.0, 14.0),
                                egui::Sense::click(),
                            );
                            ui.painter().circle_filled(dot_rect.center(), 4.0, dot_col);
                            if dot_resp.on_hover_text(dot_tip).clicked() {
                                self.show_narrow_ai = true;
                                self.refresh_inventory();
                                self.refresh_narrow_ai_health();
                            }
                        });
                    },
                );

                // Whisper-quiet secondary precision strip: Point Size, EDL, Engine, Classes,
                // active drafting sub-controls, Undo, and Spotlight chip.
                ui.add_space(2.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 7.0;
                    ui.add(egui::Slider::new(&mut self.point_size, 1.0..=8.0).text("Pt px"));
                    ui.checkbox(&mut self.auto_point_size, "Auto")
                        .on_hover_text("Automatically scale point size with camera zoom distance");
                    ui.checkbox(&mut self.edl_enabled, "EDL")
                        .on_hover_text("Eye-Dome Lighting: real-time depth contrast shading");
                    self.draw_intensity_colormap_controls(ui);
                    self.draw_practitioner_strip_pills(ui);
                    self.draw_survey_tools_menu(ui);
                    ui.menu_button("Export", |ui| {
                        self.draw_export_menu(ui);
                    });
                    ui.menu_button("Engine", |ui| {
                        ui.checkbox(&mut self.compute_raster, "Compute Rasterizer")
                            .on_hover_text("Pure-WGSL compute-shader software rasterizer (atomicMin + screen-space gather)");
                        ui.checkbox(&mut self.fast_orbit_lod, "Fast Orbit LOD (16M)")
                            .on_hover_text("Use 16M-pt decimated preview while dragging huge (>16M pt) clouds");
                        ui.checkbox(&mut self.drag_res_scale, "HiDPI Drag Scale")
                            .on_hover_text("Render at 1.0x logical resolution while dragging on HiDPI displays, refining to full DPI when idle");
                        ui.checkbox(
                            &mut self.render_prefs.frame_reuse,
                            "Frame reuse (cache static frames)",
                        )
                        .on_hover_text("Reuse the cached point render when the camera and view settings have not changed");
                        if ui
                            .checkbox(&mut self.spatial.sse_lod_enabled, "Adaptive SSE LOD")
                            .on_hover_text("Per-chunk screen-space error LOD on spatial chunks (auto-active >2M pts)")
                            .changed()
                            && self.spatial.sse_lod_enabled
                        {
                            self.schedule_spatial_index_build();
                        }
                        if ui
                            .checkbox(&mut self.show_grid, "Ground Grid")
                            .on_hover_text("Show or hide the 3D ground reference grid")
                            .changed()
                        {
                            self.refresh_lines();
                        }
                    });
                    self.draw_settings_menu(ui);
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
                                .color(theme::ACCENT_AMBER),
                            );
                            if ui
                                .add(theme::pill_button("Classify Ground (CSF)…", true))
                                .on_hover_text("Pure-Rust Cloth Simulation Filter -> ASPRS Class 2 (Ground)")
                                .clicked()
                            {
                                self.survey.ground.show_window = true;
                                ui.close_menu();
                            }
                            if ui
                                .add(theme::pill_button("Classify with Narrow AI…", false))
                                .on_hover_text("Open Roadway Extraction AI / Canopy & Tree AI")
                                .clicked()
                            {
                                self.show_narrow_ai = true;
                                self.refresh_inventory();
                                self.refresh_narrow_ai_health();
                                ui.close_menu();
                            }
                            ui.separator();
                        }
                        ui.horizontal(|ui| {
                            if ui.small_button("Show All").clicked() {
                                self.class_mask = u32::MAX;
                                self.sync_gcp_class_mask();
                            }
                            if self.class_counts[2] > 0 && ui.small_button("Ground Only").clicked()
                            {
                                self.class_mask = 1u32 << 2;
                                self.sync_gcp_class_mask();
                            }
                            if (self.class_counts[2] > 0 || self.class_counts[11] > 0)
                                && ui.small_button("Ground+Road").clicked()
                            {
                                self.class_mask = crate::panels::quick_controls::GROUND_ROAD_MASK;
                            }
                            if (self.class_counts[7] > 0 || self.class_counts[18] > 0)
                                && ui.small_button("Hide Noise").clicked()
                            {
                                self.class_mask =
                                    crate::panels::quick_controls::set_noise_classes_hidden(
                                        self.class_mask,
                                        true,
                                    );
                            }
                        });
                        ui.separator();
                        let mut any_shown = false;
                        let mut mask_changed = false;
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
                                mask_changed = true;
                            }
                        }
                        if mask_changed {
                            self.sync_gcp_class_mask();
                        }
                        if !any_shown {
                            ui.label(
                                egui::RichText::new("Loading points…")
                                    .small()
                                    .color(theme::TEXT_MUTED),
                            );
                        }
                    });

                    ui.separator();

                    if self.draft_mode {
                        self.draw_draft_toolbar_controls(ui);
                    }

                    if ui
                        .add(theme::pill_button("+ Point (P)", self.drop_point_mode))
                        .on_hover_text(
                            "Click 3D cloud to drop a human-verified POLE / SIGN point into the DXF",
                        )
                        .clicked()
                    {
                        self.drop_point_mode = !self.drop_point_mode;
                        if self.drop_point_mode {
                            self.measure_mode = false;
                            self.draft_mode = false;
                            self.inline_edit.clear_active_tools();
                            self.deactivate_fence();
                        }
                    }
                    if self.drop_point_mode {
                        self.draw_drop_point_toolbar_controls(ui);
                    }

                    if ui
                        .add_enabled(
                            !self.undo_stack.is_empty(),
                            theme::pill_button("Undo", false),
                        )
                        .on_hover_text("Undo last draft or QA decision (Cmd/Ctrl+Z)")
                        .clicked()
                    {
                        self.undo();
                    }

                    ui.separator();
                    if ui
                        .add(theme::pill_button("GCP", self.gcp.show_window))
                        .on_hover_text(
                            "GCP Check-Shots & Vertical Residuals (PNEZD / PENZD CSV)",
                        )
                        .clicked()
                    {
                        self.gcp.show_window = !self.gcp.show_window;
                    }
                    if ui
                        .add(theme::pill_button("Surface", self.surface.show_window))
                        .on_hover_text(
                            "Build bare-earth TIN surface, marching-squares contours, and export LandXML 1.2 / 3D DXF",
                        )
                        .clicked()
                    {
                        self.surface.show_window = !self.surface.show_window;
                    }
                    if self.copc.is_active() {
                        let busy = self.copc.materialize_rx.is_some();
                        let label = if busy {
                            "Loading Region…"
                        } else {
                            "Load Region"
                        };
                        if ui
                            .add_enabled(!busy, theme::pill_button(label, true))
                            .on_hover_text(
                                "Materialize active Clip Box (or camera focus box) into a flat cloud for Fence, Surface, Profile & AI Extract",
                            )
                            .clicked()
                        {
                            self.start_copc_materialize_region();
                        }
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
                                    egui::RichText::new(format!(
                                        "Spotlight: {} ({}) [x]",
                                        cls_name, cls
                                    ))
                                    .small()
                                    .strong()
                                    .color(theme::ACCENT_AMBER),
                                )
                                .fill(theme::AMBER_TINT)
                                .stroke(egui::Stroke::new(1.0_f32, theme::ACCENT_AMBER))
                                .corner_radius(theme::RADIUS_PILL),
                            )
                            .on_hover_text("Click to clear ASPRS class spotlight")
                            .clicked()
                        {
                            self.highlight_class = None;
                        }
                    }
                });

                if self.show_copilot {
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        let mode_badge = self.copilot_config.badge_label();
                        theme::status_badge(
                            ui,
                            &mode_badge,
                            theme::ACCENT_EMERALD,
                            theme::EMERALD_TINT,
                        );
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut self.copilot_prompt)
                                .desired_width(420.0)
                                .hint_text("Ask Copilot: \"show ASPRS and fly to QA-002\", \"top view\", \"what CRS is this?\""),
                        );
                        let run_clicked = ui
                            .add_enabled(
                                self.copilot_rx.is_none(),
                                theme::pill_button("Run", true),
                            )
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
                                    .color(theme::TEXT_SECONDARY),
                            );
                        }
                        if !self.pending_copilot_qa.is_empty() {
                            let summary = if self.pending_copilot_qa.len() == 1 {
                                let (id, st) = &self.pending_copilot_qa[0];
                                let verb = if *st == QaStatus::Accepted {
                                    "Accept"
                                } else {
                                    "Reject"
                                };
                                format!("Confirm {} {}", verb, id)
                            } else {
                                format!("Confirm {} QA Decisions", self.pending_copilot_qa.len())
                            };
                            if ui
                                .add(theme::accent_button(
                                    summary,
                                    theme::EMERALD_SOLID,
                                    theme::TEXT_PRIMARY,
                                ))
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
            });
        self.draw_tiles_popover(ctx);
        self.draw_units_popover(ctx);
    }

    pub(crate) fn draw_status_bar(&self, ctx: &egui::Context) {
        let status_frame = egui::Frame::NONE
            .fill(theme::PANEL_SURFACE)
            .stroke(egui::Stroke::new(1.0_f32, theme::BORDER_HAIRLINE))
            .inner_margin(egui::Margin::symmetric(12, 4));
        egui::TopBottomPanel::bottom("pcc_status_bar")
            .frame(status_frame)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(&self.status_msg)
                            .small()
                            .color(theme::TEXT_SECONDARY),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(format!("{:.0} FPS", self.fps_ema))
                                .small()
                                .color(theme::ACCENT_CYAN),
                        );
                        ui.separator();
                        let count_label = self.copc.status_label().unwrap_or_else(|| {
                            format!("{} pts", format_grouped_count(self.cloud.points.len()))
                        });
                        ui.label(
                            egui::RichText::new(count_label)
                                .small()
                                .color(theme::TEXT_SECONDARY),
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
                            .color(theme::TEXT_MUTED),
                        );
                        if let Some(hash) =
                            self.cloud.input_sha256.as_deref().filter(|s| !s.is_empty())
                        {
                            ui.separator();
                            let short: String = hash.chars().take(8).collect();
                            ui.label(
                                egui::RichText::new(format!("SHA256: {short}"))
                                    .small()
                                    .color(theme::TEXT_MUTED),
                            )
                            .on_hover_text(format!("Input file SHA-256: {hash}"));
                        }
                    });
                });
            });
    }

    pub(crate) fn draw_slicer_panel(&mut self, ctx: &egui::Context) {
        if self.show_slicer {
            egui::SidePanel::left("pcc_slicer")
                .default_width(250.0)
                .frame(
                    egui::Frame::NONE
                        .fill(theme::PANEL_SURFACE)
                        .stroke(egui::Stroke::new(1.0_f32, theme::BORDER_HAIRLINE))
                        .inner_margin(egui::Margin::same(12)),
                )
                .show(ctx, |ui| {
                    ui.label(
                        egui::RichText::new("3D CLIP-BOX SLICER")
                            .small()
                            .strong()
                            .color(theme::ACCENT_CYAN),
                    );
                    ui.add_space(4.0);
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
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        if ui
                            .add(theme::pill_button("Road Z-Slab", false))
                            .on_hover_text(
                                "Clamp Z to estimated ground/road elevation (-0.45 m .. +0.65 m) to hide trees & overhead clutter",
                            )
                            .clicked()
                        {
                            self.apply_road_z_slab();
                            changed = true;
                        }
                        if ui.add(theme::pill_button("Reset Bounds", false)).clicked() {
                            self.slice.min = min_b;
                            self.slice.max = max_b;
                            changed = true;
                        }
                    });
                    if self.copc.is_active() {
                        ui.add_space(4.0);
                        let busy = self.copc.materialize_rx.is_some();
                        let lbl = if busy {
                            "Loading Region…"
                        } else {
                            "Load Sliced Region"
                        };
                        if ui
                            .add_enabled(!busy, theme::pill_button(lbl, true))
                            .on_hover_text(
                                "Decode and load points inside this Clip Box for Fence, Surface, Profile & AI Extract",
                            )
                            .clicked()
                        {
                            self.start_copc_materialize_region();
                        }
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
                .order(theme::DIALOG_ORDER)
                .collapsible(false)
                .resizable(false)
                .frame(theme::modal_frame())
                .anchor(egui::Align2::CENTER_TOP, [0.0, 88.0])
                .show(ctx, |ui| {
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut self.palette_query)
                            .desired_width(420.0)
                            .hint_text("Type a command (e.g. slice, export dxf) or ask Copilot…"),
                    );
                    resp.request_focus();
                    ui.add_space(4.0);
                    let matches = filtered_palette_commands(&self.palette_query);
                    let mut chosen: Option<String> = None;
                    egui::ScrollArea::vertical()
                        .id_salt("pcc_palette_scroll")
                        .max_height(320.0)
                        .show(ui, |ui| {
                            for cmd in &matches {
                                if ui.selectable_label(false, *cmd).clicked() {
                                    chosen = Some((*cmd).to_string());
                                }
                            }
                        });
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
