use crate::ai_bridge::format_external_activity_label;
use crate::palette::GuideStep;
use crate::theme;
use crate::workspace::{qa_flag_is_visible, ReviewTab};
use crate::PccApp;
use eframe::egui;
use pcc_core::{measure_distance, polygon_area_2d, BatchItemState, QaStatus, DXF_FORMAT_LABEL};
use pcc_render::ColorMode;
use std::time::{Duration, Instant};

impl PccApp {
    /// Top-center floating AI Activity Island + subtle breathing viewport border.
    /// Zero footprint when idle; never collides with Top-Left Guide, Top-Right Legend/Drawer,
    /// or Bottom-Center Dock Pill.
    pub(crate) fn draw_ai_activity_overlay(
        &mut self,
        ctx: &egui::Context,
        viewport_rect: egui::Rect,
    ) {
        const AGENT_TOAST_TTL: Duration = Duration::from_secs(3);
        let now = Instant::now();
        self.expire_stale_external_activity(now);
        if let Some((_, t)) = &self.agent_toast {
            if now.saturating_duration_since(*t) >= AGENT_TOAST_TTL {
                self.agent_toast = None;
            }
        }

        let active_in_flight: Option<(String, Instant, bool, Option<f32>, egui::Color32)> =
            if let Some(t) = self.copilot_started {
                Some((
                    format!("Copilot ({}) · Planning…", self.copilot_config.model),
                    t,
                    true,
                    None,
                    theme::ACCENT_CYAN,
                ))
            } else if let Some(t) = self.narrow_ai_started {
                let label = if self.narrow_ai_progress_text.is_empty() {
                    format!("{} · Running…", self.narrow_ai_active_label)
                } else {
                    self.narrow_ai_progress_text.clone()
                };
                Some((label, t, true, None, theme::ACCENT_EMERALD))
            } else if let Some(t) = self.batch_started {
                let done_cnt = self
                    .batch_items
                    .iter()
                    .filter(|i| {
                        matches!(
                            i.state,
                            BatchItemState::Completed
                                | BatchItemState::Failed
                                | BatchItemState::Cancelled
                        )
                    })
                    .count();
                let total = self.batch_items.len().max(1);
                let cur_wf = self
                    .batch_items
                    .iter()
                    .find(|i| i.state == BatchItemState::Running)
                    .map(|i| i.workflow.display_name())
                    .unwrap_or("Batch");
                Some((
                    format!("Batch {}/{} · {}", (done_cnt + 1).min(total), total, cur_wf),
                    t,
                    true,
                    Some(done_cnt as f32 / total as f32),
                    theme::ACCENT_EMERALD,
                ))
            } else if let Some(act) = &self.external_agent_activity {
                Some((
                    format_external_activity_label(act, &self.cloud.name),
                    act.started,
                    true,
                    None,
                    theme::ACCENT_CYAN,
                ))
            } else {
                None
            };

        let toast_label = if active_in_flight.is_none() {
            self.agent_toast.as_ref().map(|(l, _)| l.clone())
        } else {
            None
        };

        if active_in_flight.is_none() && toast_label.is_none() {
            return;
        }

        let glow_rgb = active_in_flight
            .as_ref()
            .map(|(_, _, _, _, c)| *c)
            .unwrap_or(theme::ACCENT_CYAN);

        // Subtle 2 px breathing cyan/emerald border around the 3D viewport perimeter.
        let phase = (ctx.input(|i| i.time) * 3.0).sin() as f32 * 0.5 + 0.5;
        let border_alpha = if active_in_flight.is_some() {
            (80.0 + phase * 110.0) as u8
        } else {
            120u8
        };
        let accent = theme::with_alpha(glow_rgb, border_alpha);
        ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("pcc_ai_border"),
        ))
        .rect_stroke(
            viewport_rect.shrink(1.0),
            0.0,
            egui::Stroke::new(2.0_f32, accent),
            egui::StrokeKind::Inside,
        );

        let top_center = egui::pos2(viewport_rect.center().x, viewport_rect.top() + 14.0);
        egui::Area::new(egui::Id::new("pcc_ai_activity_island"))
            .pivot(egui::Align2::CENTER_TOP)
            .fixed_pos(top_center)
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                theme::glass_pill_frame(Some(glow_rgb)).show(ui, |ui| {
                    ui.vertical(|ui| {
                        let row = ui.horizontal(|ui| {
                            if let Some((label, started, cancellable, _, col)) = &active_in_flight {
                                ui.add(egui::Spinner::new().size(13.0).color(*col));
                                let secs = now.saturating_duration_since(*started).as_secs_f32();
                                ui.label(
                                    egui::RichText::new(format!("{}  {:.1}s", label, secs))
                                        .small()
                                        .strong()
                                        .color(theme::TEXT_PRIMARY),
                                );
                                if *cancellable
                                    && ui
                                        .add(theme::accent_button(
                                            "Stop",
                                            theme::ROSE_SOLID,
                                            theme::TEXT_PRIMARY,
                                        ))
                                        .clicked()
                                {
                                    self.cancel_active_ai();
                                }
                            } else if let Some(label) = &toast_label {
                                ui.label(
                                    egui::RichText::new(format!("AI Agent -> {}", label))
                                        .small()
                                        .strong()
                                        .color(theme::ACCENT_CYAN_HOVER),
                                );
                            }
                        });
                        if let Some((_, _, _, progress_opt, col)) = &active_in_flight {
                            let frac = progress_opt.unwrap_or(0.25 + phase * 0.55);
                            let track_w = row.response.rect.width().clamp(140.0, 340.0);
                            ui.add_space(3.0);
                            theme::progress_track_width(ui, track_w, frac, *col, "");
                        }
                    });
                });
            });
    }

    pub(crate) fn draw_workflow_stepper(&mut self, ui: &mut egui::Ui) {
        let (pending, accepted, rejected) = self.qa_queue.counts();
        let qa_done = pending == 0 && (accepted + rejected) > 0;

        let step_pill = |ui: &mut egui::Ui, num: &str, label: &str, active: bool, done: bool| {
            let (bg, fg, stroke) = if done {
                (
                    theme::EMERALD_TINT,
                    theme::ACCENT_EMERALD,
                    theme::ACCENT_EMERALD,
                )
            } else if active {
                (
                    theme::ACCENT_CYAN,
                    theme::INK_ON_CYAN,
                    theme::ACCENT_CYAN_HOVER,
                )
            } else {
                (
                    theme::INTERACTIVE_HOVER,
                    theme::TEXT_SECONDARY,
                    theme::BORDER_HAIRLINE,
                )
            };
            let prefix = if done { "[OK]" } else { num };
            let btn = egui::Button::new(
                egui::RichText::new(format!("{} {}", prefix, label))
                    .small()
                    .strong()
                    .color(fg),
            )
            .fill(bg)
            .stroke(egui::Stroke::new(1.0_f32, stroke))
            .corner_radius(theme::RADIUS_PILL);
            ui.add(btn)
        };

        if step_pill(ui, "1", "Load", false, true)
            .on_hover_text("Open a local .las/.laz file (or drag & drop onto the 3D viewport)")
            .clicked()
        {
            self.execute_command("open");
        }
        ui.label(egui::RichText::new("›").color(theme::TEXT_MUTED));

        if step_pill(
            ui,
            "2",
            "Profile",
            self.show_profile && self.guide_step == GuideStep::Profile,
            self.profile_visited || self.profile_sync_3d,
        )
        .on_hover_text("Toggle the synced 2D cross-section profile pane (Pix4Dsurvey-style)")
        .clicked()
        {
            self.show_profile = !self.show_profile;
            self.profile_visited = true;
            self.guide_step = GuideStep::Profile;
        }
        ui.label(egui::RichText::new("›").color(theme::TEXT_MUTED));

        if step_pill(
            ui,
            "3",
            &format!("QA ({}/{})", accepted + rejected, self.qa_queue.flags.len()),
            self.show_qa && !qa_done,
            qa_done,
        )
        .on_hover_text(
            "Review flagged low-confidence features in 3D (A = Accept, R = Reject, Space = Next)",
        )
        .clicked()
        {
            self.show_qa = true;
            self.guide_step = GuideStep::ReviewQa;
            self.focus_active_qa();
        }
        ui.label(egui::RichText::new("›").color(theme::TEXT_MUTED));

        if step_pill(
            ui,
            "4",
            "Export 3D DXF",
            qa_done && !self.exported_once,
            self.exported_once,
        )
        .on_hover_text(format!(
            "Export layered {} 3D DXF in f64 world coordinates + SHA-256 receipt.json",
            DXF_FORMAT_LABEL
        ))
        .clicked()
        {
            self.guide_step = GuideStep::Export;
            self.export_dxf_dialog();
        }
    }

    pub(crate) fn draw_lens_legend(&self, ctx: &egui::Context, viewport_rect: egui::Rect) {
        let show = matches!(
            self.color_mode,
            ColorMode::AsprsClass | ColorMode::Elevation
        ) || (self.color_mode == ColorMode::Rgb && !self.cloud.has_rgb);
        if !show {
            return;
        }
        let pos = egui::pos2(viewport_rect.right() - 16.0, viewport_rect.top() + 14.0);
        egui::Area::new(egui::Id::new("pcc_lens_legend"))
            .pivot(egui::Align2::RIGHT_TOP)
            .fixed_pos(pos)
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                theme::glass_frame().show(ui, |ui| {
                    if self.color_mode == ColorMode::Rgb {
                        ui.label(
                            egui::RichText::new("RGB LENS")
                                .small()
                                .strong()
                                .color(theme::ACCENT_CYAN),
                        );
                        ui.label(
                            egui::RichText::new("No RGB channels in this scan — try Int or Elev.")
                                .small()
                                .color(egui::Color32::from_rgb(245, 190, 88)),
                        );
                    } else if self.color_mode == ColorMode::AsprsClass {
                        ui.label(
                            egui::RichText::new("ASPRS LENS")
                                .small()
                                .strong()
                                .color(theme::ACCENT_CYAN),
                        );
                        if !self.cloud.has_classifications {
                            ui.label(
                                egui::RichText::new(
                                    "Unclassified scan (all Class 0 — no ASPRS tags in file).",
                                )
                                .small()
                                .color(egui::Color32::from_rgb(245, 190, 88)),
                            );
                        } else {
                            let swatches = [
                                ("Ground (2)", theme::SWATCH_GROUND),
                                ("Low/Med Veg (3–4)", theme::SWATCH_LOW_MED_VEG),
                                ("High Veg (5)", theme::SWATCH_VEG),
                                ("Building (6)", theme::SWATCH_BUILDING),
                                ("Road (11)", theme::SWATCH_ROAD),
                                ("Wire (14)", theme::SWATCH_WIRE),
                                ("Pole (15)", theme::SWATCH_POLE),
                            ];
                            for (name, col) in swatches {
                                ui.horizontal(|ui| {
                                    let (r, _) = ui.allocate_exact_size(
                                        egui::vec2(10.0, 10.0),
                                        egui::Sense::hover(),
                                    );
                                    ui.painter().rect_filled(r, 3.0, col);
                                    ui.label(
                                        egui::RichText::new(name)
                                            .small()
                                            .color(theme::TEXT_PRIMARY),
                                    );
                                });
                            }
                        }
                    } else {
                        let z0 = self.cloud.origin_world.z + self.cloud.bounds.min_local[2] as f64;
                        let z1 = self.cloud.origin_world.z + self.cloud.bounds.max_local[2] as f64;
                        ui.label(
                            egui::RichText::new("ELEVATION LENS")
                                .small()
                                .strong()
                                .color(theme::ACCENT_CYAN),
                        );
                        ui.label(
                            egui::RichText::new(format!(
                                "{:.1} – {:.1} {}",
                                z0, z1, self.cloud.crs.units
                            ))
                            .small()
                            .color(theme::TEXT_SECONDARY),
                        );
                    }
                });
            });
    }

    pub(crate) fn draw_coach_card(&mut self, ctx: &egui::Context, viewport_rect: egui::Rect) {
        if !self.show_guide {
            return;
        }
        let pos = egui::pos2(viewport_rect.left() + 14.0, viewport_rect.top() + 14.0);
        egui::Area::new(egui::Id::new("pcc_guide_card"))
            .fixed_pos(pos)
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                theme::glass_frame()
                    .stroke(egui::Stroke::new(1.0_f32, theme::BORDER_CYAN_SOFT))
                    .show(ui, |ui| {
                        ui.set_max_width(300.0);
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new("QUICK GUIDE")
                                    .small()
                                    .strong()
                                    .color(theme::ACCENT_CYAN),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui
                                        .small_button("x")
                                        .on_hover_text("Hide guide (reopen with ?)")
                                        .clicked()
                                    {
                                        self.show_guide = false;
                                    }
                                },
                            );
                        });
                        ui.add_space(4.0);

                        match self.guide_step {
                            GuideStep::Inspect => {
                                ui.strong("1. Terrain Lenses (Keys 1–4)");
                                ui.label(
                                    egui::RichText::new(
                                        "Press 1–4 for RGB, Intensity, Elevation, or ASPRS. Right-click anywhere in 3D for the cursor Mini-Toolbar.",
                                    )
                                    .small()
                                    .color(theme::TEXT_SECONDARY),
                                );
                                ui.add_space(6.0);
                                ui.horizontal(|ui| {
                                    if ui
                                        .add(theme::pill_button("Try ASPRS Lens (4)", true))
                                        .clicked()
                                    {
                                        self.color_mode = ColorMode::AsprsClass;
                                        self.guide_step = GuideStep::Profile;
                                    }
                                    if ui.add(theme::pill_button("Next ›", false)).clicked() {
                                        self.guide_step = GuideStep::Profile;
                                    }
                                });
                            }
                            GuideStep::Profile => {
                                ui.strong("2. Synced 2D Cross-Section");
                                ui.label(
                                    egui::RichText::new(
                                        "Step down the corridor in the bottom Profile pane ([ / ]) to inspect curbs & road crown on a live meter grid.",
                                    )
                                    .small()
                                    .color(theme::TEXT_SECONDARY),
                                );
                                ui.add_space(6.0);
                                ui.horizontal(|ui| {
                                    if ui
                                        .add(theme::pill_button("Sync 3D Cyan Slice", true))
                                        .clicked()
                                    {
                                        self.show_profile = true;
                                        self.profile_sync_3d = true;
                                        self.sync_slice_to_profile();
                                        self.guide_step = GuideStep::ReviewQa;
                                    }
                                    if ui.add(theme::pill_button("Next ›", false)).clicked() {
                                        self.guide_step = GuideStep::ReviewQa;
                                    }
                                });
                            }
                            GuideStep::ReviewQa => {
                                ui.strong("3. Click Any 3D QA Pin");
                                ui.label(
                                    egui::RichText::new(
                                        "Amber pins mark low-confidence AI polylines directly on the cloud. Press A to Accept (promotes to solid layer) or R to Reject.",
                                    )
                                    .small()
                                    .color(theme::TEXT_SECONDARY),
                                );
                                ui.add_space(6.0);
                                ui.horizontal(|ui| {
                                    if ui.add(theme::pill_button("Fly to QA-001", true)).clicked() {
                                        self.show_qa = true;
                                        self.qa_queue.active_index = 0;
                                        self.focus_active_qa();
                                        self.guide_step = GuideStep::Export;
                                    }
                                    if ui.add(theme::pill_button("Next ›", false)).clicked() {
                                        self.guide_step = GuideStep::Export;
                                    }
                                });
                            }
                            GuideStep::Export => {
                                ui.strong("4. Export Clean 3D DXF + Receipt");
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Export layered {} 3D DXF in full f64 survey coordinates alongside a cryptographic receipt.json for Civil 3D, BricsCAD, or TBC.",
                                        DXF_FORMAT_LABEL
                                    ))
                                    .small()
                                    .color(theme::TEXT_SECONDARY),
                                );
                                ui.add_space(6.0);
                                ui.horizontal(|ui| {
                                    if ui.add(theme::pill_button("Export 3D DXF", true)).clicked() {
                                        self.export_dxf_dialog();
                                    }
                                    if ui.add(theme::pill_button("Got it", false)).clicked() {
                                        self.show_guide = false;
                                    }
                                });
                            }
                        }
                    });
            });
    }

    pub(crate) fn draw_measure_hud(&mut self, ctx: &egui::Context, viewport_rect: egui::Rect) {
        if self.measure_points.is_empty() && !self.measure_mode {
            return;
        }
        let pos = egui::pos2(viewport_rect.left() + 14.0, viewport_rect.bottom() - 62.0);
        let mut clear_clicked = false;
        egui::Area::new(egui::Id::new("pcc_measure_hud"))
            .pivot(egui::Align2::LEFT_BOTTOM)
            .fixed_pos(pos)
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                theme::glass_frame()
                    .stroke(egui::Stroke::new(1.0_f32, theme::ACCENT_AMBER))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(format!(
                                    "MEASURE ({} pts)",
                                    self.measure_points.len()
                                ))
                                .small()
                                .strong()
                                .color(theme::ACCENT_AMBER),
                            );
                            if !self.measure_points.is_empty() && ui.small_button("Clear").clicked()
                            {
                                clear_clicked = true;
                            }
                        });
                        if let Some(last) = self.measure_points.last() {
                            ui.label(
                                egui::RichText::new(format!(
                                    "E {:.3} · N {:.3} · Z {:.3} {} (Cls {})",
                                    last.world_xyz[0],
                                    last.world_xyz[1],
                                    last.world_xyz[2],
                                    self.cloud.crs.units,
                                    last.classification
                                ))
                                .small()
                                .monospace()
                                .color(theme::TEXT_PRIMARY),
                            );
                        } else {
                            ui.label(
                                egui::RichText::new("Click any point on the cloud to measure")
                                    .small()
                                    .color(theme::TEXT_MUTED),
                            );
                        }
                        if self.measure_points.len() >= 2 {
                            let n = self.measure_points.len();
                            let d = measure_distance(
                                self.measure_points[n - 2].world_xyz,
                                self.measure_points[n - 1].world_xyz,
                            );
                            let grade_str = match d.grade_pct {
                                Some(g) => format!("{:+.1}%", g),
                                None => "vert".to_string(),
                            };
                            ui.label(
                                egui::RichText::new(format!(
                                    "3D {:.3} · Horiz {:.3} · dZ {:+.3} {} · Grade {}",
                                    d.slope_dist,
                                    d.horiz_dist,
                                    d.delta_z,
                                    self.cloud.crs.units,
                                    grade_str
                                ))
                                .small()
                                .color(theme::ACCENT_CYAN),
                            );
                        }
                        if self.measure_points.len() >= 3 {
                            let wpts: Vec<[f64; 3]> =
                                self.measure_points.iter().map(|m| m.world_xyz).collect();
                            let area = polygon_area_2d(&wpts);
                            ui.label(
                                egui::RichText::new(format!(
                                    "2D Area: {:.2} sq {}",
                                    area, self.cloud.crs.units
                                ))
                                .small()
                                .color(theme::ACCENT_EMERALD),
                            );
                        }
                    });
            });
        if clear_clicked {
            self.measure_points.clear();
            self.refresh_lines();
        }
    }

    /// Floating Bottom-Center Dock Pill over the 3D viewport:
    /// Segmented Terrain Lens switcher (RGB · Int · Elev · ASPRS) + compact mode pills
    /// (Measure, Draft, Slice, Cmd+K) + quick camera presets (Top, Iso, Front, Fit).
    pub(crate) fn draw_viewport_hud_pill(
        &mut self,
        ctx: &egui::Context,
        viewport_rect: egui::Rect,
    ) {
        let center_bottom = egui::pos2(viewport_rect.center().x, viewport_rect.bottom() - 28.0);
        egui::Area::new(egui::Id::new("pcc_viewport_pill"))
            .pivot(egui::Align2::CENTER_CENTER)
            .fixed_pos(center_bottom)
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                theme::glass_pill_frame(None).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;

                        // Segmented Terrain Lens switcher (Keys 1-4)
                        let rgb_label = if self.cloud.has_rgb {
                            "RGB"
                        } else {
                            "RGB (n/a)"
                        };
                        let rgb_tip = if self.cloud.has_rgb {
                            "RGB Color Lens (1)"
                        } else {
                            "RGB Color Lens (1) — this scan has no RGB channels"
                        };
                        let asprs_label = if self.cloud.has_classifications {
                            "ASPRS"
                        } else {
                            "ASPRS (n/a)"
                        };
                        let asprs_tip = if self.cloud.has_classifications {
                            "ASPRS Classification Lens (4)"
                        } else {
                            "ASPRS Classification Lens (4) — unclassified scan (all Class 0)"
                        };
                        for (mode, label, tip) in [
                            (ColorMode::Rgb, rgb_label, rgb_tip),
                            (ColorMode::Intensity, "Int", "LiDAR Intensity Lens (2)"),
                            (ColorMode::Elevation, "Elev", "Elevation Heatmap Lens (3)"),
                            (ColorMode::AsprsClass, asprs_label, asprs_tip),
                        ] {
                            let active = self.color_mode == mode;
                            if ui
                                .add(theme::pill_button(label, active))
                                .on_hover_text(tip)
                                .clicked()
                            {
                                self.color_mode = mode;
                            }
                        }

                        ui.separator();

                        // Compact Spatial Mode Pills
                        if ui
                            .add(theme::pill_button("Measure", self.measure_mode))
                            .on_hover_text("Measure 3D distance, grade%, and area (M)")
                            .clicked()
                        {
                            self.measure_mode = !self.measure_mode;
                            if self.measure_mode {
                                self.draft_mode = false;
                                self.drop_point_mode = false;
                            }
                        }
                        if ui
                            .add(theme::pill_button("Draft", self.draft_mode))
                            .on_hover_text("Snap manual 3D polylines into the DXF export (D)")
                            .clicked()
                        {
                            self.draft_mode = !self.draft_mode;
                            if self.draft_mode {
                                self.measure_mode = false;
                                self.drop_point_mode = false;
                            }
                        }
                        let slice_active = self.show_slicer || self.slice.enabled;
                        if ui
                            .add(theme::pill_button("Slice", slice_active))
                            .on_hover_text("Toggle 3D Clip-Box Slicer")
                            .clicked()
                        {
                            self.show_slicer = !self.show_slicer;
                            self.slice.enabled = self.show_slicer || self.profile_sync_3d;
                            self.refresh_lines();
                        }
                        if ui
                            .add(theme::pill_button("Cmd+K", self.show_palette))
                            .on_hover_text("Command Palette & AI Copilot (Cmd/Ctrl+K)")
                            .clicked()
                        {
                            self.show_palette = !self.show_palette;
                            self.palette_query.clear();
                        }

                        ui.separator();

                        // Compact Camera Presets
                        if ui.small_button("Top").clicked() {
                            self.camera.set_top_view();
                        }
                        if ui.small_button("Iso").clicked() {
                            self.camera.set_iso_view();
                        }
                        if ui.small_button("Front").clicked() {
                            self.camera.set_front_view();
                        }
                        if ui
                            .small_button("Fit")
                            .on_hover_text("Fit Cloud (F)")
                            .clicked()
                        {
                            self.camera.fit_bounds(
                                self.cloud.bounds.min_local,
                                self.cloud.bounds.max_local,
                            );
                        }
                    });
                });
            });
    }

    pub(crate) fn draw_3d_qa_pins(&mut self, ui: &mut egui::Ui, rect: egui::Rect) {
        if !self.show_qa {
            return;
        }
        let painter = ui.painter_at(rect);
        let mut clicked_idx: Option<usize> = None;

        for (idx, flag) in self.qa_queue.flags.iter().enumerate() {
            if !qa_flag_is_visible(flag, &self.overlay_hidden_layers, self.qa_status_filter) {
                continue;
            }
            let Some([sx, sy]) =
                self.camera
                    .project_to_viewport(flag.pos_local, rect.width(), rect.height())
            else {
                continue;
            };
            let screen_pos = egui::pos2(rect.left() + sx, rect.top() + sy);
            if !rect.contains(screen_pos) {
                continue;
            }

            let is_active = idx == self.qa_queue.active_index;
            let color = match flag.status {
                QaStatus::Pending => theme::ACCENT_AMBER,
                QaStatus::Accepted => theme::ACCENT_EMERALD,
                QaStatus::Rejected => theme::ACCENT_ROSE,
            };

            if is_active {
                painter.circle_stroke(
                    screen_pos,
                    12.0,
                    egui::Stroke::new(2.0_f32, theme::ACCENT_CYAN_HOVER),
                );
            }
            painter.circle_filled(screen_pos, if is_active { 6.5 } else { 5.0 }, color);
            painter.circle_stroke(
                screen_pos,
                if is_active { 6.5 } else { 5.0 },
                egui::Stroke::new(1.5_f32, theme::VOID_CANVAS),
            );

            let hit_rect = if is_active || self.qa_queue.flags.len() <= 12 {
                let label = format!("{} · {}", flag.id, flag.layer);
                let galley = painter.layout_no_wrap(
                    label,
                    egui::FontId::proportional(11.5),
                    theme::TEXT_PRIMARY,
                );
                let tag_pos = egui::pos2(screen_pos.x + 11.0, screen_pos.y - galley.size().y * 0.5);
                let tag_rect = egui::Rect::from_min_size(
                    tag_pos - egui::vec2(6.0, 2.5),
                    galley.size() + egui::vec2(12.0, 5.0),
                );
                painter.rect_filled(
                    tag_rect,
                    6.0,
                    if is_active {
                        theme::GLASS_STRONG
                    } else {
                        theme::GLASS_SURFACE
                    },
                );
                painter.rect_stroke(
                    tag_rect,
                    6.0,
                    egui::Stroke::new(1.0_f32, color),
                    egui::StrokeKind::Inside,
                );
                painter.galley(tag_pos, galley, theme::TEXT_PRIMARY);
                tag_rect.union(egui::Rect::from_center_size(
                    screen_pos,
                    egui::vec2(24.0, 24.0),
                ))
            } else {
                egui::Rect::from_center_size(screen_pos, egui::vec2(16.0, 16.0))
            };
            let resp = ui.interact(
                hit_rect,
                egui::Id::new(("qa_pin", idx)),
                egui::Sense::click(),
            );
            if resp.clicked() {
                clicked_idx = Some(idx);
            }
        }

        if let Some(idx) = clicked_idx {
            self.qa_queue.active_index = idx;
            self.focus_active_qa();
        }

        // Draw a glowing cyan/white 3D halo around the active feature in `All Features` punchcard mode.
        if self.review_tab == ReviewTab::AllFeatures {
            if let Some(active_id) = &self.active_feature_id {
                if let Some(item) = self
                    .all_review_features()
                    .into_iter()
                    .find(|it| &it.id == active_id)
                {
                    if let Some([sx, sy]) = self.camera.project_to_viewport(
                        item.center_local,
                        rect.width(),
                        rect.height(),
                    ) {
                        let sp = egui::pos2(rect.left() + sx, rect.top() + sy);
                        if rect.contains(sp) {
                            painter.circle_stroke(
                                sp,
                                15.0,
                                egui::Stroke::new(2.5_f32, theme::TEXT_PRIMARY),
                            );
                            painter.circle_stroke(
                                sp,
                                19.0,
                                egui::Stroke::new(1.2_f32, theme::BORDER_CYAN_ACTIVE),
                            );
                        }
                    }
                }
            }
        }
    }
}
