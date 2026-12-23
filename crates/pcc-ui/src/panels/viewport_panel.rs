use crate::viewport::{
    effective_point_size, is_interactive_lod_active, visible_points_for_mask, ViewportCallback,
};
use crate::PccApp;
use eframe::egui;
use pcc_core::{
    feature_id_for_point, pick_nearest_point_to_ray, DxfPoint3d, FeatureReviewStatus,
    PointMeasurement, QaStatus,
};
use pcc_render::RenderParams;
use std::time::Instant;

impl PccApp {
    pub(crate) fn draw_viewport_panel(&mut self, ctx: &egui::Context, hovering_files: bool) {
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ctx, |ui| {
                let rect = ui.max_rect();
                let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());

                let mut camera_moved = false;
                if response.dragged_by(egui::PointerButton::Primary) {
                    let d = response.drag_delta();
                    if d.length_sq() > 1e-6 {
                        if ui.input(|i| i.modifiers.shift) {
                            self.camera.pan(d.x, d.y);
                        } else {
                            self.camera.orbit(d.x, d.y);
                        }
                        camera_moved = true;
                    }
                } else if response.dragged_by(egui::PointerButton::Middle)
                    || response.dragged_by(egui::PointerButton::Secondary)
                {
                    let d = response.drag_delta();
                    if d.length_sq() > 1e-6 {
                        self.camera.pan(d.x, d.y);
                        camera_moved = true;
                    }
                }

                // Virtual Surveyor-style Right-Click Contextual Mini-Toolbar at the cursor
                response.context_menu(|ui| {
                    ui.label(egui::RichText::new("Quick Actions").small().strong());
                    ui.separator();
                    if ui.button("Top View").clicked() {
                        self.camera.set_top_view();
                        ui.close_menu();
                    }
                    if ui.button("Iso View").clicked() {
                        self.camera.set_iso_view();
                        ui.close_menu();
                    }
                    if ui.button("Fit Cloud (F)").clicked() {
                        self.camera
                            .fit_bounds(self.cloud.bounds.min_local, self.cloud.bounds.max_local);
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui.button("Slice at View Center").clicked() {
                        self.show_profile = true;
                        self.profile_center_x = self.camera.target.x;
                        self.profile_sync_3d = true;
                        self.sync_slice_to_profile();
                        ui.close_menu();
                    }
                    if ui.button("Toggle 2D Profile").clicked() {
                        self.show_profile = !self.show_profile;
                        ui.close_menu();
                    }
                    if self.show_qa {
                        if ui.button("+ Accept Active QA (A)").clicked() {
                            self.qa_queue.set_active_status(QaStatus::Accepted);
                            self.refresh_lines();
                            self.focus_active_qa();
                            ui.close_menu();
                        }
                        if ui.button("x Reject Active QA (R)").clicked() {
                            self.qa_queue.set_active_status(QaStatus::Rejected);
                            self.refresh_lines();
                            self.focus_active_qa();
                            ui.close_menu();
                        }
                    }
                });

                if response.hovered() {
                    let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                    if scroll.abs() > 0.01 {
                        self.camera.zoom(scroll);
                        camera_moved = true;
                    }
                }

                let now = Instant::now();
                if self.fast_orbit_lod && camera_moved {
                    self.last_camera_interaction = Some(now);
                }
                let interactive_lod = self.fast_orbit_lod
                    && is_interactive_lod_active(self.last_camera_interaction, now);
                if !interactive_lod {
                    self.last_camera_interaction = None;
                }

                let ppp = ctx.pixels_per_point();
                let w = ((rect.width() * ppp).round() as u32).max(1);
                let h = ((rect.height() * ppp).round() as u32).max(1);
                let aspect = w as f32 / h as f32;

                let eff_px = effective_point_size(
                    self.point_size,
                    self.auto_point_size,
                    self.camera.distance,
                    self.cloud.bounds.min_local,
                    self.cloud.bounds.max_local,
                    self.cloud.points.len(),
                );
                if response.clicked_by(egui::PointerButton::Primary)
                    && (self.measure_mode || self.draft_mode || self.drop_point_mode)
                {
                    if let Some(pos) = response.interact_pointer_pos() {
                        let sx = pos.x - rect.left();
                        let sy = pos.y - rect.top();
                        let (orig, dir) =
                            self.camera.screen_ray(sx, sy, rect.width(), rect.height());
                        let slice_bounds = self
                            .slice
                            .enabled
                            .then_some((self.slice.min, self.slice.max));
                        if let Some((_, pt)) = pick_nearest_point_to_ray(
                            &self.cloud.points,
                            orig,
                            dir,
                            0.015,
                            self.class_mask,
                            slice_bounds,
                        ) {
                            let m = PointMeasurement::from_gpu_point(pt, self.cloud.origin_world);
                            if self.measure_mode {
                                self.status_msg = format!(
                                    "Picked E {:.3}, N {:.3}, Z {:.3} {} (ASPRS {})",
                                    m.world_xyz[0],
                                    m.world_xyz[1],
                                    m.world_xyz[2],
                                    self.cloud.crs.units,
                                    m.classification
                                );
                                self.measure_points.push(m);
                                self.refresh_lines();
                            } else if self.draft_mode {
                                self.draft_active.push(m.world_xyz);
                                self.status_msg = format!(
                                    "Draft {}: {} vertices (Enter or Finish to commit)",
                                    self.draft_layer,
                                    self.draft_active.len()
                                );
                                self.refresh_lines();
                            } else if self.drop_point_mode {
                                let layer = self.drop_point_layer.clone();
                                let id = feature_id_for_point(&layer, m.world_xyz);
                                self.push_undo_snapshot();
                                self.added_points.push(DxfPoint3d {
                                    layer: layer.clone(),
                                    pos: m.world_xyz,
                                });
                                self.feature_reviews
                                    .insert(id.clone(), FeatureReviewStatus::Verified);
                                self.active_feature_id = Some(id);
                                self.status_msg = format!(
                                    "Added human-verified {} at E {:.2}, N {:.2}, Z {:.2}",
                                    layer, m.world_xyz[0], m.world_xyz[1], m.world_xyz[2]
                                );
                                self.refresh_lines();
                            }
                        } else {
                            self.status_msg = "No visible point under cursor".into();
                        }
                    }
                }

                let params = RenderParams {
                    view_proj: self.camera.view_proj(aspect),
                    viewport_size: [w, h],
                    point_size: eff_px * ppp,
                    color_mode: self.color_mode,
                    highlight_class: self.highlight_class,
                    class_mask: self.class_mask,
                    interactive_lod,
                    edl_strength: if self.edl_enabled { 0.6 } else { 0.0 },
                    use_compute_raster: self.compute_raster,
                    z_min: self.cloud.bounds.min_local[2],
                    z_max: self.cloud.bounds.max_local[2],
                    slice: self.slice,
                };

                let callback = ViewportCallback {
                    params,
                    pending_upload: self.pending_gpu_upload.take(),
                    clear_gpu_points: std::mem::take(&mut self.pending_gpu_clear),
                    pending_chunks: std::mem::take(&mut self.pending_gpu_chunks),
                    pending_lod_rebuild: self.pending_gpu_lod_rebuild.take(),
                    pending_lines: self.pending_lines_upload.take(),
                };
                ui.painter()
                    .add(egui_wgpu::Callback::new_paint_callback(rect, callback));

                self.draw_3d_qa_pins(ui, rect);

                if hovering_files {
                    let painter = ui.painter_at(rect);
                    painter.rect_filled(
                        rect,
                        0.0,
                        egui::Color32::from_rgba_unmultiplied(15, 32, 60, 175),
                    );
                    painter.rect_stroke(
                        rect.shrink(12.0),
                        12.0,
                        egui::Stroke::new(2.5_f32, egui::Color32::from_rgb(90, 175, 255)),
                        egui::StrokeKind::Inside,
                    );
                    painter.text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        "Drop .las, .laz, or .ply point cloud to load instantly",
                        egui::FontId::proportional(20.0),
                        egui::Color32::WHITE,
                    );
                }

                self.draw_coach_card(ctx, rect);
                self.draw_lens_legend(ctx, rect);
                self.draw_ai_activity_overlay(ctx, rect);
                self.draw_measure_hud(ctx, rect);
                if self.loading.is_none()
                    && !self.cloud.points.is_empty()
                    && visible_points_for_mask(&self.class_counts, self.class_mask) == 0
                {
                    egui::Area::new(egui::Id::new("pcc_all_hidden_banner"))
                        .pivot(egui::Align2::CENTER_CENTER)
                        .fixed_pos(rect.center())
                        .order(egui::Order::Foreground)
                        .show(ctx, |ui| {
                            egui::Frame::NONE
                                .fill(egui::Color32::from_rgba_unmultiplied(18, 22, 32, 240))
                                .stroke(egui::Stroke::new(
                                    1.2_f32,
                                    egui::Color32::from_rgb(245, 185, 66),
                                ))
                                .corner_radius(10.0)
                                .inner_margin(egui::Margin::same(12))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            egui::RichText::new(
                                                "All points are hidden by the Classes filter",
                                            )
                                            .strong()
                                            .color(egui::Color32::from_rgb(255, 220, 140)),
                                        );
                                        if ui.button("Show All Classes").clicked() {
                                            self.class_mask = u32::MAX;
                                        }
                                    });
                                });
                        });
                }
                self.draw_viewport_hud_pill(ctx, rect);
            });
    }
}
