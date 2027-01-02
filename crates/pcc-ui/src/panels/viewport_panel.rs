use crate::theme;
use crate::viewport::{
    effective_point_size, effective_render_ppp, is_interactive_lod_active, visible_points_for_mask,
    ViewportCallback,
};
use crate::workspace::{qa_flag_is_visible, ReviewTab};
use crate::PccApp;
use eframe::egui;
use pcc_core::{
    feature_id_for_point, pick_nearest_dxf_to_ray_ex, DxfPoint3d, FeatureReviewStatus,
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

                let modal_open = self.show_narrow_ai
                    || self.show_mcp_connect
                    || self.x9_scanner.show_window
                    || self.show_palette;
                let mut camera_moved = false;
                let vertex_drag_consumed =
                    !modal_open && self.handle_vertex_drag_input(ui, rect, &response);
                let crop_drag_consumed = !modal_open
                    && !vertex_drag_consumed
                    && self.handle_crop_box_pointer(ui, rect, &response);
                if !vertex_drag_consumed
                    && !crop_drag_consumed
                    && response.dragged_by(egui::PointerButton::Primary)
                {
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
                    if ui.button("Top Ortho (O)").clicked() {
                        self.camera.set_top_ortho_view();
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
                if (self.fast_orbit_lod || self.drag_res_scale) && camera_moved {
                    self.last_camera_interaction = Some(now);
                }
                let is_dragging = is_interactive_lod_active(self.last_camera_interaction, now);
                if !is_dragging {
                    self.last_camera_interaction = None;
                }
                let interactive_lod = self.fast_orbit_lod && is_dragging;

                let ppp = ctx.pixels_per_point();
                let render_ppp = effective_render_ppp(ppp, self.drag_res_scale, is_dragging);
                let w = ((rect.width() * render_ppp).round() as u32).max(1);
                let h = ((rect.height() * render_ppp).round() as u32).max(1);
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
                    && (self.measure_mode
                        || self.draft_mode
                        || self.drop_point_mode
                        || self.inline_edit.pick_move_target.is_some()
                        || self.section.pick_active
                        || self.fence.active
                        || self.crop.segment_active
                        || (self.survey.align.pair.picking && self.survey.align.pair.show_window))
                {
                    if let Some(pos) = response.interact_pointer_pos() {
                        let sx = pos.x - rect.left();
                        let sy = pos.y - rect.top();
                        if self.crop.segment_active {
                            self.handle_segment_click(sx, sy);
                        } else {
                        let (orig, dir) =
                            self.camera.screen_ray(sx, sy, rect.width(), rect.height());
                        let slice_bounds = self
                            .slice
                            .enabled
                            .then_some((self.slice.min, self.slice.max));
                        let ortho_cloud_r = self
                            .camera
                            .orthographic
                            .then(|| (self.camera.ortho_half_height() * 0.025).clamp(0.05, 5.0));
                        let ortho_dxf_r = self
                            .camera
                            .orthographic
                            .then(|| (self.camera.ortho_half_height() * 0.015).clamp(0.05, 3.0));
                        if self.handle_pick_move_click(orig, dir) {
                            // Consumed by inline QA / point asset Pick-on-Cloud move.
                        } else if self.handle_pair_pick_click(
                            orig,
                            dir,
                            slice_bounds,
                            ortho_cloud_r,
                        ) {
                            // Consumed by on-screen point-pair picking.
                        } else if self.measure_mode {
                            let dxf_hit = if self.measure_dxf_snap {
                                let (polylines, points) = self.visible_dxf_geometry();
                                pick_nearest_dxf_to_ray_ex(
                                    &polylines,
                                    &points,
                                    self.cloud.origin_world,
                                    orig,
                                    dir,
                                    0.0085,
                                    slice_bounds,
                                    ortho_dxf_r,
                                )
                            } else {
                                None
                            };
                            let cloud_hit = self
                                .pick_cloud_point(orig, dir, 0.015, slice_bounds, ortho_cloud_r)
                                .map(|(_, pt)| {
                                let t = (glam::Vec3::from_array(pt.pos)
                                    - glam::Vec3::from_array(orig))
                                .dot(glam::Vec3::from_array(dir).normalize_or_zero());
                                (t, pt)
                            });

                            let chosen = pcc_core::choose_measure_hit(
                                dxf_hit,
                                cloud_hit,
                                self.cloud.origin_world,
                            );

                            if let Some(m) = chosen {
                                let unit_suffix =
                                    crate::viewport::clean_units(&self.cloud.crs.units)
                                        .map(|u| format!(" {}", u))
                                        .unwrap_or_default();
                                if let Some(layer) = &m.snap_layer {
                                    let kind = match m.snap_kind.as_deref() {
                                        Some("dxf_vertex") => "vertex",
                                        Some("dxf_segment") => "seg",
                                        Some("dxf_point") => "pt",
                                        _ => "dxf",
                                    };
                                    self.status_msg = format!(
                                        "Snapped DXF {} ({}) E {:.3}, N {:.3}, Z {:.3}{}",
                                        layer,
                                        kind,
                                        m.world_xyz[0],
                                        m.world_xyz[1],
                                        m.world_xyz[2],
                                        unit_suffix
                                    );
                                } else {
                                    self.status_msg = format!(
                                        "Picked Cloud E {:.3}, N {:.3}, Z {:.3}{} (ASPRS {})",
                                        m.world_xyz[0],
                                        m.world_xyz[1],
                                        m.world_xyz[2],
                                        unit_suffix,
                                        m.classification
                                    );
                                }
                                self.measure_points.push(m);
                                self.refresh_lines();
                            } else {
                                self.status_msg =
                                    "No visible point or DXF geometry under cursor".into();
                            }
                        } else if let Some((_, pt)) =
                            self.pick_cloud_point(orig, dir, 0.015, slice_bounds, ortho_cloud_r)
                        {
                            if self.section.pick_active {
                                match self.section.pick_first_xyz {
                                    None => {
                                        self.section.pick_first_xyz = Some(pt.pos);
                                        self.status_msg =
                                            "Pick 2-Pt Baseline: click second point to set bearing"
                                                .into();
                                    }
                                    Some(first) => {
                                        let p1 = [first[0], first[1]];
                                        let p2 = [pt.pos[0], pt.pos[1]];
                                        if let Err(e) = self.apply_two_point_pick(p1, p2) {
                                            self.status_msg =
                                                format!("Pick distinct second point: {}", e);
                                        }
                                    }
                                }
                            } else {
                                let m =
                                    PointMeasurement::from_gpu_point(pt, self.cloud.origin_world);
                                if self.draft_mode {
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
                                } else if self.fence.active {
                                    self.fence.push_vertex(m.world_xyz);
                                    self.status_msg = format!(
                                        "Fence: {} vertices (Enter to reclassify -> {}, Esc to clear)",
                                        self.fence.polygon_xy.len(),
                                        crate::panels::fence_tool::target_class_status_label(
                                            self.fence.target_class
                                        )
                                    );
                                    self.refresh_lines();
                                }
                            }
                        } else {
                            self.status_msg = "No visible point under cursor".into();
                        }
                        }
                    }
                }

                let view_proj = self.camera.view_proj(aspect);
                let pending_upload = if self.crop.active_visible {
                    self.pending_gpu_upload.take()
                } else {
                    None
                };
                let pending_spatial_upload = if self.crop.active_visible {
                    self.spatial.pending_gpu_upload.take()
                } else {
                    None
                };
                let clear_gpu_points =
                    std::mem::take(&mut self.pending_gpu_clear) || !self.crop.active_visible;
                let pending_chunks = std::mem::take(&mut self.pending_gpu_chunks);
                let pending_lod_rebuild = self.pending_gpu_lod_rebuild.take();
                let points_reuploading = pending_upload.is_some()
                    || pending_spatial_upload.is_some()
                    || clear_gpu_points
                    || !pending_chunks.is_empty()
                    || pending_lod_rebuild.is_some();
                let (pending_scalar_aux, clear_scalar_aux) =
                    self.prepare_scalar_aux_for_frame(points_reuploading);
                let (scalar_min, scalar_max, scalar_colormap) = self.scalar_render_uniforms();

                let params = RenderParams {
                    view_proj,
                    viewport_size: [w, h],
                    point_size: eff_px * render_ppp,
                    color_mode: self.color_mode,
                    highlight_class: self.highlight_class,
                    class_mask: self.class_mask,
                    interactive_lod,
                    edl_strength: if self.edl_enabled { 0.6 } else { 0.0 },
                    use_compute_raster: self.compute_raster,
                    z_min: self.cloud.bounds.min_local[2],
                    z_max: self.cloud.bounds.max_local[2],
                    intensity_min: self.intensity_range[0],
                    intensity_max: self.intensity_range[1],
                    intensity_colormap: self.practitioner_fx.intensity_colormap,
                    scalar_min,
                    scalar_max,
                    scalar_colormap,
                    hide_sor_outliers: self.practitioner_fx.hide_sor_outliers,
                    ortho_edl_scale: self.camera.ortho_edl_scale(),
                    slice: self.slice,
                    sse_lod_enabled: self.spatial.sse_lod_enabled,
                    sse_pixel_threshold: 1.2,
                };

                let callback = ViewportCallback {
                    params,
                    pending_upload,
                    pending_spatial_upload,
                    clear_copc: std::mem::take(&mut self.copc.pending_clear),
                    pending_copc_evicts: std::mem::take(&mut self.copc.pending_evicts),
                    pending_copc_upserts: std::mem::take(&mut self.copc.pending_upserts),
                    clear_gpu_points,
                    pending_chunks,
                    pending_lod_rebuild,
                    pending_scalar_aux,
                    clear_scalar_aux,
                    pending_lines: self.pending_lines_upload.take(),
                    frame_reuse: self.render_prefs.frame_reuse,
                };
                ui.painter()
                    .add(egui_wgpu::Callback::new_paint_callback(rect, callback));

                if !modal_open {
                    self.draw_3d_qa_pins(ui, rect);
                    self.draw_vertex_drag_handles(ui, rect);
                    if let Some(p1) = self.section.pick_first_xyz {
                        if let Some([sx, sy]) =
                            self.camera
                                .project_to_viewport(p1, rect.width(), rect.height())
                        {
                            let sp = egui::pos2(rect.left() + sx, rect.top() + sy);
                            if rect.contains(sp) {
                                let p = ui.painter_at(rect);
                                p.circle_filled(sp, 5.5, theme::ACCENT_CYAN);
                                p.circle_stroke(
                                    sp,
                                    10.0,
                                    egui::Stroke::new(1.5_f32, theme::ACCENT_CYAN),
                                );
                            }
                        }
                    }
                    self.draw_3d_gcp_pins(ui, rect);
                    self.draw_pair_pick_markers(ui, rect);
                    self.draw_clearance_pins(&ui.painter_at(rect), rect, view_proj);
                }

                if hovering_files {
                    let painter = ui.painter_at(rect);
                    painter.rect_filled(rect, 0.0, theme::GLASS_SURFACE);
                    painter.rect_stroke(
                        rect.shrink(12.0),
                        theme::RADIUS_WINDOW,
                        egui::Stroke::new(2.0_f32, theme::ACCENT_CYAN),
                        egui::StrokeKind::Inside,
                    );
                    painter.text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        "Drop a point cloud file here to load it",
                        egui::FontId::proportional(20.0),
                        theme::TEXT_PRIMARY,
                    );
                }

                self.draw_coach_card(ctx, rect);
                self.draw_lens_legend(ctx, rect);
                self.draw_ai_activity_overlay(ctx, rect);
                self.draw_prior_results_banner(ctx, rect);
                self.draw_measure_hud(ctx, rect);
                self.draw_draft_hud(ctx, rect);
                self.draw_fence_hud(ctx, rect);
                self.draw_segment_hud(ctx, rect);
                self.draw_crop_box_handles(ctx, rect);
                if self.loading.is_none()
                    && !self.cloud.points.is_empty()
                    && visible_points_for_mask(&self.class_counts, self.class_mask) == 0
                {
                    egui::Area::new(egui::Id::new("pcc_all_hidden_banner"))
                        .pivot(egui::Align2::CENTER_CENTER)
                        .fixed_pos(rect.center())
                        .order(theme::HUD_OVERLAY_ORDER)
                        .show(ctx, |ui| {
                            theme::glass_frame()
                                .stroke(egui::Stroke::new(1.2_f32, theme::ACCENT_AMBER))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            egui::RichText::new(
                                                "All points are hidden by the Classes filter",
                                            )
                                            .strong()
                                            .color(theme::ACCENT_AMBER),
                                        );
                                        if ui
                                            .add(theme::pill_button("Show All Classes", true))
                                            .clicked()
                                        {
                                            self.class_mask = u32::MAX;
                                            self.sync_gcp_class_mask();
                                        }
                                    });
                                });
                        });
                }
                self.draw_viewport_hud_pill(ctx, rect);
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
            self.inline_edit.clear_active_tools();
            self.focus_active_qa();
        }

        // Draw a glowing cyan/white 3D halo + label pill around the active feature in `All Features` punchcard mode.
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
                            let galley = painter.layout_no_wrap(
                                item.label.clone(),
                                egui::FontId::proportional(11.5),
                                theme::TEXT_PRIMARY,
                            );
                            let tag_pos = egui::pos2(sp.x + 22.0, sp.y - galley.size().y * 0.5);
                            let tag_rect = egui::Rect::from_min_size(
                                tag_pos - egui::vec2(6.0, 2.5),
                                galley.size() + egui::vec2(12.0, 5.0),
                            );
                            painter.rect_filled(tag_rect, 6.0, theme::GLASS_STRONG);
                            painter.rect_stroke(
                                tag_rect,
                                6.0,
                                egui::Stroke::new(1.2_f32, theme::ACCENT_CYAN),
                                egui::StrokeKind::Inside,
                            );
                            painter.galley(tag_pos, galley, theme::TEXT_PRIMARY);
                        }
                    }
                }
            }
        }
    }
}
