use crate::panels::review::format_qa_card_title;
use crate::profile::{
    compute_profile_grid_steps, format_profile_grid_legend, format_profile_header_label,
    format_world_z_label, grid_start_aligned,
};
use crate::theme;
use crate::workspace::{ReviewFeatureItem, ReviewTab};
use crate::PccApp;
use eframe::egui;
use pcc_core::{FeatureReviewStatus, QaQueue, QaStatus, PROFILE_DEPTH_MAX, PROFILE_DEPTH_MIN};

pub(crate) fn active_profile_marker(
    review_tab: ReviewTab,
    qa_queue: &QaQueue,
    all_features: &[ReviewFeatureItem],
    active_feature_id: Option<&str>,
    profile_center_x: f32,
    profile_depth: f32,
    use_x_as_cross_track: bool,
) -> Option<(f32, f32, String, egui::Color32)> {
    let x_tol = profile_depth * 0.75 + 0.5;
    match review_tab {
        ReviewTab::QaFlags => {
            let flag = qa_queue.active()?;
            let [fx, fy, fz] = flag.pos_local;
            if (fx - profile_center_x).abs() > x_tol {
                return None;
            }
            let cross = if use_x_as_cross_track { fx } else { fy };
            let col = match flag.status {
                QaStatus::Pending => theme::ACCENT_AMBER,
                QaStatus::Accepted => theme::ACCENT_EMERALD,
                QaStatus::Rejected => theme::ACCENT_ROSE,
            };
            Some((cross, fz, format_qa_card_title(&flag.id, &flag.layer), col))
        }
        ReviewTab::AllFeatures => {
            let aid = active_feature_id?;
            let item = all_features.iter().find(|it| it.id == aid)?;
            let [fx, fy, fz] = item.center_local;
            if (fx - profile_center_x).abs() > x_tol {
                return None;
            }
            let cross = if use_x_as_cross_track { fx } else { fy };
            let col = match item.status {
                FeatureReviewStatus::Unreviewed => theme::ACCENT_CYAN,
                FeatureReviewStatus::Verified => theme::ACCENT_EMERALD,
                FeatureReviewStatus::Rejected => theme::ACCENT_ROSE,
            };
            Some((cross, fz, item.label.clone(), col))
        }
    }
}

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
                        egui::RichText::new(format_profile_header_label(
                            self.profile_center_x,
                            self.profile_depth,
                            self.section.alignment.as_ref(),
                            &self.cloud.crs.units,
                        ))
                        .small()
                        .color(theme::ACCENT_CYAN),
                    );
                    self.draw_profile_station_badge(ui);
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
                        ui.add_space(8.0);
                        let can_reset =
                            self.section.alignment.is_some() || self.section.pick_active;
                        if ui
                            .add_enabled(can_reset, egui::Button::new("Reset Axis").small())
                            .clicked()
                        {
                            self.reset_profile_alignment();
                        }
                        let pick_label = if self.section.pick_active {
                            "Picking 2-Pt…"
                        } else {
                            "Pick 2-Pt Line"
                        };
                        if ui
                            .add(
                                egui::Button::new(pick_label)
                                    .small()
                                    .selected(self.section.pick_active),
                            )
                            .clicked()
                        {
                            self.section.pick_active = !self.section.pick_active;
                            self.section.pick_first_xyz = None;
                            if self.section.pick_active {
                                self.measure_mode = false;
                                self.draft_mode = false;
                                self.drop_point_mode = false;
                                self.inline_edit.clear_active_tools();
                                self.status_msg =
                                    "Pick 2-Pt Baseline: click first point in 3D viewport".into();
                            } else {
                                self.status_msg = "Cancelled 2-Pt baseline pick".into();
                            }
                        }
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

                    // Highlight active QA flag or selected feature inside the 2D profile canvas
                    let dx = (self.slice.max[0] - self.slice.min[0]).abs();
                    let dy = (self.slice.max[1] - self.slice.min[1]).abs();
                    let use_x =
                        self.slice.enabled && self.profile_sync_3d && dy < dx * 0.5 && dy <= 10.0;
                    let all_feats = if self.review_tab == ReviewTab::AllFeatures {
                        self.all_review_features()
                    } else {
                        Vec::new()
                    };
                    if let Some((mc, mz, label, col)) = active_profile_marker(
                        self.review_tab,
                        &self.qa_queue,
                        &all_feats,
                        self.active_feature_id.as_deref(),
                        self.profile_center_x,
                        self.profile_depth,
                        use_x,
                    ) {
                        let mp = to_screen(mc, mz);
                        if mp.x >= canvas_rect.left() && mp.x <= canvas_rect.right() {
                            painter.line_segment(
                                [
                                    egui::pos2(mp.x, canvas_rect.top()),
                                    egui::pos2(mp.x, canvas_rect.bottom()),
                                ],
                                egui::Stroke::new(1.5_f32, col.gamma_multiply(0.7)),
                            );
                            let clamped_y =
                                mp.y.clamp(canvas_rect.top() + 8.0, canvas_rect.bottom() - 8.0);
                            let center = egui::pos2(mp.x, clamped_y);
                            painter.circle_filled(center, 4.5, col);
                            painter.circle_stroke(
                                center,
                                8.5,
                                egui::Stroke::new(1.8_f32, theme::TEXT_PRIMARY),
                            );
                            let galley = painter.layout_no_wrap(
                                label,
                                egui::FontId::proportional(10.5),
                                theme::TEXT_PRIMARY,
                            );
                            let prefer_right =
                                mp.x + 12.0 + galley.size().x + 10.0 <= canvas_rect.right();
                            let tx = if prefer_right {
                                mp.x + 12.0
                            } else {
                                (mp.x - 12.0 - galley.size().x).max(canvas_rect.left() + 4.0)
                            };
                            let ty = (canvas_rect.top() + 8.0).min(
                                (clamped_y - galley.size().y * 0.5).max(canvas_rect.top() + 6.0),
                            );
                            let tag_pos = egui::pos2(tx, ty);
                            let tag_rect = egui::Rect::from_min_size(
                                tag_pos - egui::vec2(5.0, 2.0),
                                galley.size() + egui::vec2(10.0, 4.0),
                            );
                            painter.rect_filled(tag_rect, 4.0, theme::GLASS_STRONG);
                            painter.rect_stroke(
                                tag_rect,
                                4.0,
                                egui::Stroke::new(1.0_f32, col),
                                egui::StrokeKind::Inside,
                            );
                            painter.galley(tag_pos, galley, theme::TEXT_PRIMARY);
                        }
                    }

                    // Border frame
                    painter.rect_stroke(
                        canvas_rect,
                        6.0,
                        egui::Stroke::new(1.0_f32, theme::BORDER_HAIRLINE),
                        egui::StrokeKind::Inside,
                    );

                    // Right column (25%): Pix4Dsurvey-style Profile Controls
                    let ctrl = &mut cols[3];
                    ctrl.spacing_mut().item_spacing.y = 2.0;
                    if let Some(align) = self.section.alignment {
                        let (min_s, max_s) = align.station_bounds_for_aabb(
                            self.cloud.bounds.min_local,
                            self.cloud.bounds.max_local,
                        );
                        let mut station = align.station;
                        if ctrl
                            .add(egui::Slider::new(&mut station, min_s..=max_s).text("Station"))
                            .changed()
                        {
                            if let Some(ref mut a) = self.section.alignment {
                                a.station = station;
                            }
                            self.profile_visited = true;
                            self.refresh_lines();
                        }
                    } else {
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
                    }
                    let mut az_deg = self
                        .section
                        .alignment
                        .map(|a| a.azimuth_deg)
                        .unwrap_or(90.0);
                    if ctrl
                        .add(
                            egui::Slider::new(&mut az_deg, 0.0..=360.0)
                                .suffix("°")
                                .text("Azimuth"),
                        )
                        .changed()
                    {
                        self.set_profile_azimuth(az_deg);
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
                    ctrl.add_space(1.0);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workspace::FeatureRef;
    use pcc_core::{FeatureOrigin, QaFlag};

    #[test]
    fn active_profile_marker_tracks_qa_and_feature_within_station_depth() {
        let qa = QaQueue {
            flags: vec![QaFlag {
                id: "QA-001".into(),
                layer: "POLE".into(),
                reason: "Low-conf".into(),
                confidence: 0.5,
                pos_local: [10.0, 4.5, 1.2],
                polyline_local: Vec::new(),
                status: QaStatus::Pending,
            }],
            active_index: 0,
        };
        let hit = active_profile_marker(ReviewTab::QaFlags, &qa, &[], None, 10.5, 2.0, false)
            .expect("flag inside depth tolerance should produce marker");
        assert!((hit.0 - 4.5).abs() < 1e-4);
        assert!((hit.1 - 1.2).abs() < 1e-4);
        assert_eq!(hit.2, "QA-001 · POLE");

        // Outside station depth tolerance -> None.
        assert!(
            active_profile_marker(ReviewTab::QaFlags, &qa, &[], None, 25.0, 2.0, false).is_none()
        );

        let feats = vec![ReviewFeatureItem {
            id: "feat-pole-2".into(),
            layer: "POLE".into(),
            label: "POLE #2".into(),
            origin: FeatureOrigin::AiExtracted,
            status: FeatureReviewStatus::Verified,
            center_local: [-12.0, 7.25, 2.0],
            focus_dist: 12.0,
            source: FeatureRef::OverlayPoint(0),
            vertex_count: 1,
        }];
        let fhit = active_profile_marker(
            ReviewTab::AllFeatures,
            &qa,
            &feats,
            Some("feat-pole-2"),
            -12.0,
            2.0,
            false,
        )
        .expect("active feature at station should produce marker");
        assert!((fhit.0 - 7.25).abs() < 1e-4);
        assert_eq!(fhit.2, "POLE #2");
        assert_eq!(fhit.3, theme::ACCENT_EMERALD);

        // When cross-track axis is X, cross coord is item.center_local[0].
        let xhit = active_profile_marker(
            ReviewTab::AllFeatures,
            &qa,
            &feats,
            Some("feat-pole-2"),
            -12.0,
            2.0,
            true,
        )
        .unwrap();
        assert!((xhit.0 - (-12.0)).abs() < 1e-4);
    }
}
