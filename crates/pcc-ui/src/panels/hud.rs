use crate::ai_bridge::format_external_activity_label;
use crate::palette::GuideStep;
use crate::theme;
use crate::PccApp;
use eframe::egui;
use pcc_core::{measure_distance, polygon_area_2d, BatchItemState, DXF_FORMAT_LABEL};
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
            theme::HUD_OVERLAY_ORDER,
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
            .order(theme::HUD_OVERLAY_ORDER)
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
            "Export",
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
        ui.menu_button("v", |ui| self.draw_export_menu(ui))
            .response
            .on_hover_text("More survey exports: LAZ, LAS, PNEZD/PENZD CSV, GeoJSON");
    }

    pub(crate) fn draw_coach_card(&mut self, ctx: &egui::Context, viewport_rect: egui::Rect) {
        if !self.show_guide {
            return;
        }
        let pos = egui::pos2(viewport_rect.left() + 14.0, viewport_rect.top() + 14.0);
        egui::Area::new(egui::Id::new("pcc_guide_card"))
            .fixed_pos(pos)
            .order(theme::HUD_OVERLAY_ORDER)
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
                                        if self.cloud.has_classifications {
                                            self.color_mode = ColorMode::AsprsClass;
                                        } else {
                                            self.color_mode = ColorMode::Elevation;
                                            self.status_msg = "ASPRS lens unavailable on unclassified scan — switched to Elevation".into();
                                        }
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
                                        "Export layered {} 3D DXF, classified/cropped LAZ/LAS, PNEZD/PENZD CSV, or GeoJSON in full f64 survey coordinates alongside receipt.json.",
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
        let mut snap_nearest_clicked = false;
        let has_dxf = !self.measure_points.is_empty() && self.has_visible_dxf_geometry();
        let format_source = |m: &pcc_core::PointMeasurement| -> String {
            if let Some(layer) = &m.snap_layer {
                let kind = match m.snap_kind.as_deref() {
                    Some("dxf_vertex") => "vtx",
                    Some("dxf_segment") => "seg",
                    Some("dxf_point") => "pt",
                    _ => "dxf",
                };
                format!("DXF {} · {}", layer, kind)
            } else if m.snap_kind.as_deref() == Some("manual") {
                "Manual".to_string()
            } else {
                format!("Cloud · Cls {}", m.classification)
            }
        };
        egui::Area::new(egui::Id::new("pcc_measure_hud"))
            .pivot(egui::Align2::LEFT_BOTTOM)
            .fixed_pos(pos)
            .order(theme::HUD_OVERLAY_ORDER)
            .show(ctx, |ui| {
                theme::glass_frame()
                    .stroke(egui::Stroke::new(1.0_f32, theme::ACCENT_AMBER))
                    .show(ui, |ui| {
                        ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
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
                            ui.checkbox(&mut self.measure_dxf_snap, "DXF Snap");
                            let can_snap_nearest = has_dxf
                                && self
                                    .measure_points
                                    .last()
                                    .is_some_and(|m| m.snap_layer.is_none());
                            if can_snap_nearest
                                && ui
                                    .small_button("-> Nearest DXF")
                                    .on_hover_text("Measure offset from last cloud point to nearest visible DXF geometry")
                                    .clicked()
                            {
                                snap_nearest_clicked = true;
                            }
                            if !self.measure_points.is_empty() && ui.small_button("Clear").clicked()
                            {
                                clear_clicked = true;
                            }
                        });
                        let unit_suffix = crate::viewport::clean_units(&self.cloud.crs.units)
                            .map(|u| format!(" {}", u))
                            .unwrap_or_default();
                        if let Some(last) = self.measure_points.last() {
                            ui.label(
                                egui::RichText::new(format!(
                                    "E {:.3} · N {:.3} · Z {:.3}{}",
                                    last.world_xyz[0],
                                    last.world_xyz[1],
                                    last.world_xyz[2],
                                    unit_suffix,
                                ))
                                .small()
                                .monospace()
                                .color(theme::TEXT_PRIMARY),
                            );
                            ui.label(
                                egui::RichText::new(format!("[{}]", format_source(last)))
                                    .small()
                                    .monospace()
                                    .color(theme::TEXT_SECONDARY),
                            );
                        } else {
                            ui.label(
                                egui::RichText::new("Click any cloud point or DXF line to measure")
                                    .small()
                                    .color(theme::TEXT_MUTED),
                            );
                        }
                        if self.measure_points.len() >= 2 {
                            let n = self.measure_points.len();
                            let a = &self.measure_points[n - 2];
                            let b = &self.measure_points[n - 1];
                            if a.snap_layer.is_some() || b.snap_layer.is_some() {
                                let label_of = |m: &pcc_core::PointMeasurement| -> String {
                                    match &m.snap_layer {
                                        Some(l) => format!("DXF {}", l),
                                        None => "Cloud".to_string(),
                                    }
                                };
                                ui.label(
                                    egui::RichText::new(format!(
                                        "{} -> {}",
                                        label_of(a),
                                        label_of(b)
                                    ))
                                    .small()
                                    .strong()
                                    .color(theme::ACCENT_AMBER),
                                );
                            }
                            let d = measure_distance(a.world_xyz, b.world_xyz);
                            let grade_str = match d.grade_pct {
                                Some(g) => format!("{:+.1}%", g),
                                None => "vert".to_string(),
                            };
                            ui.label(
                                egui::RichText::new(format!(
                                    "3D {:.3} · Horiz {:.3} · dZ {:+.3}{} · Grade {}",
                                    d.slope_dist, d.horiz_dist, d.delta_z, unit_suffix, grade_str
                                ))
                                .small()
                                .color(theme::ACCENT_CYAN),
                            );
                        }
                        if self.measure_points.len() >= 3 {
                            let wpts: Vec<[f64; 3]> =
                                self.measure_points.iter().map(|m| m.world_xyz).collect();
                            let area = polygon_area_2d(&wpts);
                            let area_label =
                                match crate::viewport::clean_units(&self.cloud.crs.units) {
                                    Some(u) => format!("2D Area: {:.2} sq {}", area, u),
                                    None => format!("2D Area: {:.2} sq units", area),
                                };
                            ui.label(
                                egui::RichText::new(area_label)
                                    .small()
                                    .color(theme::ACCENT_EMERALD),
                            );
                        }
                        self.draw_measure_station_badge(ui);
                    });
            });
        if snap_nearest_clicked {
            if let Some(last) = self.measure_points.last() {
                let (vis_polys, vis_pts) = self.visible_dxf_geometry();
                if let Some((dxf_m, dist)) = pcc_core::nearest_dxf_point_to_world(
                    last.world_xyz,
                    &vis_polys,
                    &vis_pts,
                    self.cloud.origin_world,
                    None,
                ) {
                    let layer = dxf_m.snap_layer.clone().unwrap_or_default();
                    self.status_msg = format!(
                        "Offset to DXF {}: Horiz {:.3} · dZ {:+.3}",
                        layer, dist.horiz_dist, dist.delta_z
                    );
                    self.measure_points.push(dxf_m);
                    self.refresh_lines();
                }
            }
        }
        if clear_clicked {
            self.measure_points.clear();
            self.refresh_lines();
        }
    }

    pub(crate) fn draw_draft_hud(&mut self, ctx: &egui::Context, viewport_rect: egui::Rect) {
        if !self.draft_mode {
            return;
        }
        let pos = egui::pos2(viewport_rect.left() + 14.0, viewport_rect.bottom() - 62.0);
        let area_opt = (self.draft_closed && self.draft_active.len() >= 3)
            .then(|| polygon_area_2d(&self.draft_active));
        egui::Area::new(egui::Id::new("pcc_draft_hud"))
            .pivot(egui::Align2::LEFT_BOTTOM)
            .fixed_pos(pos)
            .order(theme::HUD_OVERLAY_ORDER)
            .show(ctx, |ui| {
                theme::glass_frame()
                    .stroke(egui::Stroke::new(1.0_f32, theme::ACCENT_CYAN))
                    .show(ui, |ui| {
                        self.draw_draft_hud_body(ui, area_opt);
                        self.draw_draft_station_badge(ui);
                    });
            });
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
            .order(theme::HUD_OVERLAY_ORDER)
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
                            let enabled = crate::viewport::color_mode_available(
                                mode,
                                self.cloud.has_rgb,
                                self.cloud.has_classifications,
                            );
                            if ui
                                .add_enabled(enabled, theme::pill_button(label, active))
                                .on_hover_text(tip)
                                .on_disabled_hover_text(tip)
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
                                self.inline_edit.clear_active_tools();
                                self.deactivate_fence();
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
                                self.inline_edit.clear_active_tools();
                                self.deactivate_fence();
                            } else {
                                self.draft_closed = false;
                            }
                        }
                        if ui
                            .add(theme::pill_button("Fence", self.fence.active))
                            .on_hover_text(
                                "2D polygon fence: reclassify or Hide Inside (→ Class 7 Noise) / Crop Outside (→ Class 7 Noise; points remain in cloud & exports unless masked) (X)",
                            )
                            .clicked()
                        {
                            self.toggle_fence_mode();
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
                        #[cfg(target_os = "macos")]
                        const PALETTE_KEY: &str = "Cmd+K";
                        #[cfg(not(target_os = "macos"))]
                        const PALETTE_KEY: &str = "Ctrl+K";
                        if ui
                            .add(theme::pill_button(PALETTE_KEY, self.show_palette))
                            .on_hover_text(format!("Command Palette & AI Copilot ({PALETTE_KEY})"))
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

    /// Sleek top-center banner when prior AI results exist on disk for the opened cloud.
    pub(crate) fn draw_prior_results_banner(
        &mut self,
        ctx: &egui::Context,
        viewport_rect: egui::Rect,
    ) {
        if self.pending_prior_artifacts.is_none()
            || self.narrow_ai_rx.is_some()
            || self.batch_rx.is_some()
            || self.copilot_rx.is_some()
            || self.external_agent_activity.is_some()
            || self.agent_toast.is_some()
        {
            return;
        }
        let top_center = egui::pos2(viewport_rect.center().x, viewport_rect.top() + 14.0);
        let mut load_clicked = false;
        let mut dismiss_clicked = false;
        egui::Area::new(egui::Id::new("pcc_prior_results_banner"))
            .pivot(egui::Align2::CENTER_TOP)
            .fixed_pos(top_center)
            .order(theme::HUD_OVERLAY_ORDER)
            .show(ctx, |ui| {
                theme::glass_pill_frame(Some(theme::ACCENT_EMERALD)).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        ui.label(
                            egui::RichText::new("Previous AI results found —")
                                .small()
                                .strong()
                                .color(theme::TEXT_PRIMARY),
                        );
                        if ui
                            .add(theme::accent_button(
                                "Load Results",
                                theme::EMERALD_SOLID,
                                theme::TEXT_PRIMARY,
                            ))
                            .clicked()
                        {
                            load_clicked = true;
                        }
                        if ui.add(theme::pill_button("Dismiss", false)).clicked() {
                            dismiss_clicked = true;
                        }
                    });
                });
            });
        if load_clicked {
            self.load_pending_prior_artifacts();
        } else if dismiss_clicked {
            self.pending_prior_artifacts = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pcc_core::PointMeasurement;

    fn collect_text_galleys(
        shapes: &[egui::epaint::ClippedShape],
        out: &mut Vec<(String, usize, egui::Rect)>,
    ) {
        for clipped in shapes {
            collect_shape_galleys(&clipped.shape, out);
        }
    }

    fn collect_shape_galleys(
        shape: &egui::epaint::Shape,
        out: &mut Vec<(String, usize, egui::Rect)>,
    ) {
        match shape {
            egui::epaint::Shape::Text(t) => {
                out.push((
                    t.galley.text().to_string(),
                    t.galley.rows.len(),
                    t.galley.rect.translate(t.pos.to_vec2()),
                ));
            }
            egui::epaint::Shape::Vec(v) => {
                for s in v {
                    collect_shape_galleys(s, out);
                }
            }
            _ => {}
        }
    }

    fn run_measure_hud_frames(
        app: &mut PccApp,
        ctx: &egui::Context,
        screen_size: [f32; 2],
        viewport_rect: egui::Rect,
        frames: usize,
    ) -> Vec<(String, usize, egui::Rect)> {
        let mut galleys = Vec::new();
        for _ in 0..frames {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::pos2(0.0, 0.0),
                    egui::vec2(screen_size[0], screen_size[1]),
                )),
                ..Default::default()
            };
            let out = ctx.run(input, |ctx| {
                app.draw_measure_hud(ctx, viewport_rect);
            });
            galleys.clear();
            collect_text_galleys(&out.shapes, &mut galleys);
        }
        galleys
    }

    #[test]
    fn measure_hud_dxf_snap_readout_renders_clean_two_lines_without_mid_token_wrap() {
        let mut app = crate::test_app(false);
        app.measure_mode = true;
        app.measure_dxf_snap = true;
        app.measure_points.clear();
        app.cloud.crs.units.clear();

        let ctx = egui::Context::default();
        theme::apply_spatial_studio_theme(&ctx);

        let vp_1600 = egui::Rect::from_min_size(egui::pos2(0.0, 40.0), egui::vec2(1260.0, 820.0));
        // Warm frame with 0 points so egui::Area caches the narrow empty-state width.
        let _ = run_measure_hud_frames(&mut app, &ctx, [1600.0, 900.0], vp_1600, 1);

        app.measure_points.push(PointMeasurement {
            world_xyz: [-60.862, 85.336, -1.784],
            local_xyz: [-60.862, 85.336, -1.784],
            classification: 11,
            intensity: 0.5,
            snap_kind: None,
            snap_layer: None,
        });
        app.measure_points.push(PointMeasurement {
            world_xyz: [-60.808, 85.336, -1.797],
            local_xyz: [-60.808, 85.336, -1.797],
            classification: 0,
            intensity: 0.0,
            snap_kind: Some("dxf_vertex".into()),
            snap_layer: Some("PAVEMENT_EDGE".into()),
        });

        let galleys = run_measure_hud_frames(&mut app, &ctx, [1600.0, 900.0], vp_1600, 2);
        let coord = galleys
            .iter()
            .find(|(text, _, _)| text == "E -60.808 · N 85.336 · Z -1.797")
            .unwrap_or_else(|| {
                panic!("expected clean coordinate line without [DXF tag; got {galleys:#?}")
            });
        assert_eq!(coord.1, 1, "coordinate line wrapped: {coord:?}");
        assert!(!coord.0.contains("[DXF"));

        let snap = galleys
            .iter()
            .find(|(text, _, _)| text == "[DXF PAVEMENT_EDGE · vtx]")
            .unwrap_or_else(|| panic!("expected clean DXF snap source line; got {galleys:#?}"));
        assert_eq!(snap.1, 1, "DXF snap source line wrapped: {snap:?}");
        assert!(
            snap.2.min.y >= coord.2.max.y - 1.0,
            "snap line ({:?}) should appear below coordinate line ({:?})",
            snap.2,
            coord.2
        );

        let dist = galleys
            .iter()
            .find(|(text, _, _)| text.contains("Horiz") && text.contains("Grade"))
            .unwrap_or_else(|| panic!("expected distance line; got {galleys:#?}"));
        assert_eq!(dist.1, 1, "distance line wrapped: {dist:?}");

        for (text, rows, rect) in &galleys {
            assert_eq!(*rows, 1, "HUD line wrapped unexpectedly: {text:?}");
            assert!(
                rect.max.x <= vp_1600.max.x,
                "HUD text {text:?} ({rect:?}) overflowed viewport {vp_1600:?}"
            );
        }

        // Also check compact 1280x720 with large UTM coordinates and explicit unit suffix.
        let vp_1280 = egui::Rect::from_min_size(egui::pos2(0.0, 40.0), egui::vec2(920.0, 640.0));
        app.cloud.crs.units = "m".into();
        if let Some(last) = app.measure_points.last_mut() {
            last.world_xyz = [512345.678, 5289012.345, 678.901];
        }
        let compact = run_measure_hud_frames(&mut app, &ctx, [1280.0, 720.0], vp_1280, 2);
        let utm_coord = compact
            .iter()
            .find(|(text, _, _)| text == "E 512345.678 · N 5289012.345 · Z 678.901 m")
            .unwrap_or_else(|| panic!("expected clean UTM coordinate line; got {compact:#?}"));
        assert_eq!(utm_coord.1, 1, "UTM coordinate line wrapped: {utm_coord:?}");
        assert!(utm_coord.2.max.x <= vp_1280.max.x);

        let utm_snap = compact
            .iter()
            .find(|(text, _, _)| text == "[DXF PAVEMENT_EDGE · vtx]")
            .unwrap_or_else(|| panic!("expected clean UTM DXF snap line; got {compact:#?}"));
        assert_eq!(utm_snap.1, 1, "UTM DXF snap line wrapped: {utm_snap:?}");
        assert!(utm_snap.2.max.x <= vp_1280.max.x);
    }
}
