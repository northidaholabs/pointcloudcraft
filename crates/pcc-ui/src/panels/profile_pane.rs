use crate::profile::{
    compute_profile_grid_steps, format_profile_grid_legend, format_profile_station_label,
    format_world_z_label, grid_start_aligned,
};
use crate::theme;
use crate::PccApp;
use eframe::egui;
use pcc_core::{PROFILE_DEPTH_MAX, PROFILE_DEPTH_MIN};

impl PccApp {
    pub(crate) fn draw_profile_panel(&mut self, ctx: &egui::Context) {
        if !self.show_profile {
            return;
        }
        let panel_frame = egui::Frame::NONE
            .fill(theme::PANEL_SURFACE)
            .stroke(egui::Stroke::new(1.0_f32, theme::BORDER_HAIRLINE))
            .inner_margin(egui::Margin::symmetric(12, 8));
        egui::TopBottomPanel::bottom("pcc_profile_panel")
            .resizable(true)
            .default_height(215.0)
            .min_height(140.0)
            .frame(panel_frame)
            .show(ctx, |ui| {
                let sample = self.get_or_update_profile(4_500);
                let c_min = sample.cross_min - 1.0;
                let c_max = (sample.cross_max + 1.0).max(c_min + 2.0);
                let z_min = if self.slice.enabled {
                    self.slice.min[2] - 0.5
                } else {
                    self.cloud.bounds.min_local[2] - 0.5
                };
                let z_max = if self.slice.enabled {
                    (self.slice.max[2] + 0.5).max(z_min + 2.0)
                } else {
                    (self.cloud.bounds.max_local[2] + 0.5).max(z_min + 2.0)
                };
                let (c_step, c_major, z_step, z_major) =
                    compute_profile_grid_steps(c_max - c_min, z_max - z_min);

                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("2D CROSS-SECTION PROFILE")
                            .small()
                            .strong()
                            .color(theme::TEXT_PRIMARY),
                    );
                    ui.label(
                        egui::RichText::new(format_profile_station_label(
                            self.profile_center_x,
                            self.profile_depth,
                            &self.cloud.crs.units,
                        ))
                        .small()
                        .color(theme::ACCENT_CYAN),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(format_profile_grid_legend(
                                c_step,
                                c_major,
                                z_step,
                                z_major,
                                &self.cloud.crs.units,
                            ))
                            .small()
                            .color(theme::TEXT_MUTED),
                        );
                    });
                });
                ui.separator();

                ui.columns(4, |cols| {
                    // Left 3 columns (75%): crisp 2D profile canvas with Major/Minor grid
                    let canvas_rect = egui::Rect::from_min_max(
                        cols[0].min_rect().min,
                        egui::pos2(
                            cols[2].max_rect().right(),
                            cols[0].available_rect_before_wrap().bottom(),
                        ),
                    );
                    let painter = cols[0].painter_at(canvas_rect);
                    painter.rect_filled(canvas_rect, 6.0, theme::VOID_CANVAS);

                    let to_screen = |c: f32, z: f32| -> egui::Pos2 {
                        let tx = (c - c_min) / (c_max - c_min).max(0.1);
                        let ty = 1.0 - (z - z_min) / (z_max - z_min).max(0.1);
                        egui::pos2(
                            canvas_rect.left() + tx * canvas_rect.width(),
                            canvas_rect.top() + ty * canvas_rect.height(),
                        )
                    };

                    // Draw Major and Minor grid lines using the exact intervals shown in the header,
                    // clamped to <= 200 lines per axis so huge bounds can never hang the UI.
                    let c_start = grid_start_aligned(c_min, c_step);
                    let c_end = c_max.ceil() as i32;
                    let mut ci = c_start;
                    let mut drawn = 0;
                    while ci <= c_end && drawn < 200 {
                        let p0 = to_screen(ci as f32, z_min);
                        let p1 = to_screen(ci as f32, z_max);
                        let col = if ci.rem_euclid(c_major) == 0 {
                            theme::BORDER_SUBTLE
                        } else {
                            theme::CARD_SURFACE
                        };
                        painter.line_segment([p0, p1], egui::Stroke::new(1.0_f32, col));
                        if ci.rem_euclid(c_major) == 0
                            && p0.x > canvas_rect.left() + 42.0
                            && p0.x < canvas_rect.right() - 18.0
                        {
                            painter.text(
                                egui::pos2(p0.x + 2.0, canvas_rect.bottom() - 12.0),
                                egui::Align2::LEFT_TOP,
                                format!("{}", ci),
                                egui::FontId::proportional(10.0),
                                theme::TEXT_MUTED,
                            );
                        }
                        ci = ci.saturating_add(c_step);
                        drawn += 1;
                    }
                    let z_start = grid_start_aligned(z_min, z_step);
                    let z_end = z_max.ceil() as i32;
                    let mut zi = z_start;
                    drawn = 0;
                    while zi <= z_end && drawn < 200 {
                        let p0 = to_screen(c_min, zi as f32);
                        let p1 = to_screen(c_max, zi as f32);
                        let col = if zi.rem_euclid(z_major) == 0 {
                            theme::BORDER_SUBTLE
                        } else {
                            theme::CARD_SURFACE
                        };
                        painter.line_segment([p0, p1], egui::Stroke::new(1.0_f32, col));
                        if zi.rem_euclid(z_major) == 0
                            && p0.y > canvas_rect.top() + 8.0
                            && p0.y < canvas_rect.bottom() - 14.0
                        {
                            painter.text(
                                egui::pos2(canvas_rect.left() + 4.0, p0.y - 6.0),
                                egui::Align2::LEFT_TOP,
                                format_world_z_label(
                                    self.cloud.origin_world.z,
                                    zi,
                                    &self.cloud.crs.units,
                                ),
                                egui::FontId::proportional(10.0),
                                theme::TEXT_MUTED,
                            );
                        }
                        zi = zi.saturating_add(z_step);
                        drawn += 1;
                    }

                    // Plot sampled cross-section points
                    for pt in &sample.points {
                        let sp = to_screen(pt.cross, pt.z);
                        if canvas_rect.contains(sp) {
                            painter.circle_filled(
                                sp,
                                1.6,
                                egui::Color32::from_rgb(pt.rgba[0], pt.rgba[1], pt.rgba[2]),
                            );
                        }
                    }

                    // Overlay clipped DXF breaklines/piercings and interactive curb dZ measure.
                    self.draw_profile_dxf_and_measure(
                        &cols[0],
                        &painter,
                        canvas_rect,
                        to_screen,
                        &sample,
                    );

                    // Border frame
                    painter.rect_stroke(
                        canvas_rect,
                        6.0,
                        egui::Stroke::new(1.0_f32, theme::BORDER_HAIRLINE),
                        egui::StrokeKind::Inside,
                    );

                    // Right column (25%): Pix4Dsurvey-style Profile Controls
                    let ctrl = &mut cols[3];
                    let min_x = self.cloud.bounds.min_local[0];
                    let max_x = self.cloud.bounds.max_local[0];
                    if ctrl
                        .add(
                            egui::Slider::new(&mut self.profile_center_x, min_x..=max_x)
                                .text("Station X"),
                        )
                        .changed()
                    {
                        self.sync_slice_to_profile();
                    }
                    if ctrl
                        .add(
                            egui::Slider::new(
                                &mut self.profile_depth,
                                PROFILE_DEPTH_MIN..=PROFILE_DEPTH_MAX,
                            )
                            .text("Depth"),
                        )
                        .changed()
                    {
                        self.sync_slice_to_profile();
                    }
                    ctrl.add(egui::Slider::new(&mut self.profile_step, 0.5..=25.0).text("Step"));
                    if ctrl
                        .checkbox(
                            &mut self.profile_sync_3d,
                            egui::RichText::new("Sync 3D Cyan Slice").color(theme::TEXT_PRIMARY),
                        )
                        .changed()
                    {
                        if self.profile_sync_3d {
                            self.sync_slice_to_profile();
                        } else {
                            self.slice.enabled = self.show_slicer;
                            self.refresh_lines();
                        }
                    }
                    ctrl.add_space(4.0);
                    ctrl.horizontal(|ui| {
                        if ui.button("< Prev [").clicked() {
                            self.step_profile(-self.profile_step);
                        }
                        if ui.button("Next ] >").clicked() {
                            self.step_profile(self.profile_step);
                        }
                    });
                    ctrl.horizontal(|ui| {
                        ui.checkbox(&mut self.profile_measure.show_dxf, "DXF Overlay")
                            .on_hover_text(
                                "Show clipped 3D DXF breaklines and center-plane piercing diamonds",
                            );
                        if self.profile_measure.show_dxf {
                            let (dr, _) =
                                ui.allocate_exact_size(egui::vec2(8.0, 12.0), egui::Sense::hover());
                            let c = dr.center();
                            ui.painter().add(egui::Shape::convex_polygon(
                                vec![
                                    egui::pos2(c.x, c.y - 3.5),
                                    egui::pos2(c.x + 3.5, c.y),
                                    egui::pos2(c.x, c.y + 3.5),
                                    egui::pos2(c.x - 3.5, c.y),
                                ],
                                theme::ACCENT_CYAN,
                                egui::Stroke::NONE,
                            ));
                            ui.label(
                                egui::RichText::new("pierce")
                                    .small()
                                    .color(theme::TEXT_MUTED),
                            );
                        }
                        if ui
                            .add_enabled(
                                !self.profile_measure.points.is_empty(),
                                egui::Button::new("Clear Meas").small(),
                            )
                            .clicked()
                        {
                            self.profile_measure.points.clear();
                        }
                    });
                });
            });
    }
}
