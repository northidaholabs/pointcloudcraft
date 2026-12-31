//! Segment HUD, crop box window, scene list, and 3D handle interaction.

use super::crop_segment::{crop_box_wire_lines, CropHandle};
use crate::theme;
use crate::PccApp;
use eframe::egui;
use pcc_core::{OrientedCropBox, SegmentKeep};
use pcc_render::LineVertexGpu;
use std::sync::Arc;

impl PccApp {
    pub(crate) fn append_crop_overlay_lines(
        &self,
        base: Arc<[LineVertexGpu]>,
    ) -> Arc<[LineVertexGpu]> {
        if !self.crop.crop_box_active {
            return base;
        }
        let Some(crop_box) = self.crop.crop_box else {
            return base;
        };
        let extra = crop_box_wire_lines(&crop_box, self.cloud.origin_world);
        if extra.is_empty() {
            return base;
        }
        let mut lines = base.as_ref().to_vec();
        lines.extend(extra);
        Arc::from(lines)
    }

    pub(crate) fn draw_crop_segment_windows(&mut self, ctx: &egui::Context) {
        self.draw_crop_box_window(ctx);
        self.draw_scene_clouds_window(ctx);
    }

    fn draw_crop_box_window(&mut self, ctx: &egui::Context) {
        if !self.crop.show_crop_window {
            return;
        }
        let mut open = self.crop.show_crop_window;
        let mut extract_inside = false;
        let mut extract_outside = false;
        let mut reset_box = false;
        egui::Window::new("Crop Box")
            .open(&mut open)
            .default_width(320.0)
            .show(ctx, |ui| {
                ui.label("Oriented box crop. Drag handles in the 3D view or type values below.");
                let origin = self.cloud.origin_world;
                let mut crop_box = self.crop.crop_box.unwrap_or(OrientedCropBox {
                    center_world: [origin.x, origin.y, origin.z],
                    size: [10.0, 10.0, 10.0],
                    rotation_deg: [0.0, 0.0, 0.0],
                });
                ui.horizontal(|ui| {
                    ui.label("Center X");
                    ui.add(egui::DragValue::new(&mut crop_box.center_world[0]).speed(0.05));
                    ui.label("Y");
                    ui.add(egui::DragValue::new(&mut crop_box.center_world[1]).speed(0.05));
                    ui.label("Z");
                    ui.add(egui::DragValue::new(&mut crop_box.center_world[2]).speed(0.05));
                });
                ui.horizontal(|ui| {
                    ui.label("Size X");
                    ui.add(
                        egui::DragValue::new(&mut crop_box.size[0])
                            .speed(0.05)
                            .range(0.01..=1.0e7),
                    );
                    ui.label("Y");
                    ui.add(
                        egui::DragValue::new(&mut crop_box.size[1])
                            .speed(0.05)
                            .range(0.01..=1.0e7),
                    );
                    ui.label("Z");
                    ui.add(
                        egui::DragValue::new(&mut crop_box.size[2])
                            .speed(0.05)
                            .range(0.01..=1.0e7),
                    );
                });
                ui.horizontal(|ui| {
                    ui.label("Yaw");
                    ui.add(
                        egui::DragValue::new(&mut crop_box.rotation_deg[0])
                            .speed(0.5)
                            .suffix(" deg"),
                    );
                    ui.label("Pitch");
                    ui.add(
                        egui::DragValue::new(&mut crop_box.rotation_deg[1])
                            .speed(0.5)
                            .suffix(" deg"),
                    );
                    ui.label("Roll");
                    ui.add(
                        egui::DragValue::new(&mut crop_box.rotation_deg[2])
                            .speed(0.5)
                            .suffix(" deg"),
                    );
                });
                ui.checkbox(&mut self.crop.cut, "Cut points from the source cloud");
                ui.horizontal(|ui| {
                    if ui.button("Extract Inside as New Cloud").clicked() {
                        extract_inside = true;
                    }
                    if ui.button("Extract Outside as New Cloud").clicked() {
                        extract_outside = true;
                    }
                });
                if ui.button("Reset Box to Cloud Bounds").clicked() {
                    reset_box = true;
                }
                if crop_box.validate().is_ok() {
                    self.crop.crop_box = Some(crop_box);
                }
            });
        self.crop.show_crop_window = open;
        if !open {
            self.crop.crop_box_active = false;
        }
        if reset_box {
            self.crop.crop_box = OrientedCropBox::from_local_aabb(
                self.cloud.origin_world,
                self.cloud.bounds.min_local,
                self.cloud.bounds.max_local,
            )
            .ok();
            self.refresh_lines();
        }
        if extract_inside {
            if let Err(msg) = self.extract_crop_box(SegmentKeep::Inside, self.crop.cut) {
                self.status_msg = format!("Crop error: {msg}");
            }
        } else if extract_outside {
            if let Err(msg) = self.extract_crop_box(SegmentKeep::Outside, self.crop.cut) {
                self.status_msg = format!("Crop error: {msg}");
            }
        }
    }

    fn draw_scene_clouds_window(&mut self, ctx: &egui::Context) {
        if !self.crop.show_scene_window {
            return;
        }
        let mut open = self.crop.show_scene_window;
        let mut activate: Option<u64> = None;
        egui::Window::new("Scene Clouds")
            .open(&mut open)
            .default_width(280.0)
            .show(ctx, |ui| {
                ui.label("Extracted clouds stay in the scene. Export uses the active cloud.");
                let active_label =
                    format!("* {} ({} pts)", self.cloud.name, self.cloud.points.len());
                let _ = ui.selectable_label(true, active_label);
                for ent in &self.crop.scene {
                    let label = format!("{} ({} pts)", ent.cloud.name, ent.cloud.points.len());
                    if ui.selectable_label(false, label).clicked() {
                        activate = Some(ent.id);
                    }
                }
            });
        self.crop.show_scene_window = open;
        if let Some(id) = activate {
            if let Err(msg) = self.activate_scene_cloud(id) {
                self.status_msg = msg;
            }
        }
    }

    pub(crate) fn draw_segment_hud(&mut self, ctx: &egui::Context, viewport_rect: egui::Rect) {
        if !self.crop.segment_active {
            return;
        }
        self.crop.last_viewport = [viewport_rect.width(), viewport_rect.height()];
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("pcc_segment_poly"),
        ));
        if self.crop.polygon_screen.len() >= 2 {
            let pts: Vec<egui::Pos2> = self
                .crop
                .polygon_screen
                .iter()
                .map(|p| egui::pos2(viewport_rect.left() + p[0], viewport_rect.top() + p[1]))
                .collect();
            for w in pts.windows(2) {
                painter.line_segment(
                    [w[0], w[1]],
                    egui::Stroke::new(1.6_f32, theme::ACCENT_AMBER),
                );
            }
            if pts.len() >= 3 {
                painter.line_segment(
                    [*pts.last().unwrap(), pts[0]],
                    egui::Stroke::new(1.2_f32, theme::ACCENT_AMBER),
                );
            }
        }
        let pos = egui::pos2(viewport_rect.center().x, viewport_rect.bottom() - 62.0);
        let ready = self.crop.polygon_screen.len() >= 3;
        let has_sel = self.crop.selection_count() > 0;
        let mut keep_in = false;
        let mut keep_out = false;
        let mut from_sel = false;
        let mut from_fence = false;
        let mut select_vis = false;
        let mut clear = false;
        let mut close = false;
        egui::Area::new(egui::Id::new("pcc_segment_hud"))
            .pivot(egui::Align2::CENTER_BOTTOM)
            .fixed_pos(pos)
            .order(theme::HUD_OVERLAY_ORDER)
            .show(ctx, |ui| {
                theme::glass_frame()
                    .stroke(egui::Stroke::new(1.2_f32, theme::ACCENT_AMBER))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(format!(
                                    "SEGMENT ({} pts)",
                                    self.crop.polygon_screen.len()
                                ))
                                .small()
                                .strong()
                                .color(theme::ACCENT_AMBER),
                            );
                            ui.checkbox(&mut self.crop.cut, "Cut");
                            if ui
                                .add_enabled(ready, theme::pill_button("Keep Inside", false))
                                .on_hover_text("Write points inside the screen polygon to a new cloud")
                                .clicked()
                            {
                                keep_in = true;
                            }
                            if ui
                                .add_enabled(ready, theme::pill_button("Keep Outside", false))
                                .on_hover_text("Write points outside the screen polygon to a new cloud")
                                .clicked()
                            {
                                keep_out = true;
                            }
                            if ui
                                .add_enabled(
                                    has_sel || !self.cloud.points.is_empty(),
                                    theme::pill_button("From Selection", false),
                                )
                                .on_hover_text("Segment the current selection, or visible points if nothing is selected")
                                .clicked()
                            {
                                from_sel = true;
                            }
                            if ui
                                .add_enabled(
                                    self.fence.polygon_xy.len() >= 3,
                                    theme::pill_button("From Fence", false),
                                )
                                .on_hover_text("Segment the current world XY fence polygon")
                                .clicked()
                            {
                                from_fence = true;
                            }
                            if ui.button("Select Visible").clicked() {
                                select_vis = true;
                            }
                            if ui.button("Clear").clicked() {
                                clear = true;
                            }
                            if ui.small_button("Close").clicked() {
                                close = true;
                            }
                        });
                    });
            });
        if keep_in {
            if let Err(msg) = self.segment_by_screen_polygon(SegmentKeep::Inside, self.crop.cut) {
                self.status_msg = format!("Segment error: {msg}");
            }
        } else if keep_out {
            if let Err(msg) = self.segment_by_screen_polygon(SegmentKeep::Outside, self.crop.cut) {
                self.status_msg = format!("Segment error: {msg}");
            }
        } else if from_sel {
            if let Err(msg) = self.segment_by_selection(SegmentKeep::Inside, self.crop.cut) {
                self.status_msg = format!("Segment error: {msg}");
            }
        } else if from_fence {
            let poly = self.fence.polygon_xy.clone();
            if let Err(msg) =
                self.segment_by_world_polygon(&poly, SegmentKeep::Inside, self.crop.cut)
            {
                self.status_msg = format!("Segment error: {msg}");
            }
        } else if select_vis {
            self.select_visible_points();
        } else if clear {
            self.crop.polygon_screen.clear();
            self.status_msg = "Cleared segment polygon".into();
        } else if close {
            self.toggle_segment_mode();
        }
    }

    pub(crate) fn draw_crop_box_handles(&mut self, ctx: &egui::Context, viewport_rect: egui::Rect) {
        if !self.crop.crop_box_active {
            return;
        }
        self.crop.last_viewport = [viewport_rect.width(), viewport_rect.height()];
        let Some(crop_box) = self.crop.crop_box else {
            return;
        };
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("pcc_crop_handles"),
        ));
        let handles = crop_handle_locals(&crop_box, self.cloud.origin_world);
        for (i, local) in handles.iter().enumerate() {
            if let Some(screen) = self.camera.project_to_viewport(
                *local,
                viewport_rect.width(),
                viewport_rect.height(),
            ) {
                let pos = egui::pos2(
                    viewport_rect.left() + screen[0],
                    viewport_rect.top() + screen[1],
                );
                let color = if i == 0 {
                    theme::ACCENT_CYAN
                } else {
                    theme::ACCENT_AMBER
                };
                painter.circle_filled(pos, 5.0, color);
            }
        }
    }

    pub(crate) fn handle_crop_box_pointer(
        &mut self,
        ui: &egui::Ui,
        rect: egui::Rect,
        response: &egui::Response,
    ) -> bool {
        if !self.crop.crop_box_active {
            return false;
        }
        let Some(mut crop_box) = self.crop.crop_box else {
            return false;
        };
        let Some(pointer) = response.interact_pointer_pos() else {
            if response.drag_stopped() {
                self.crop.drag_handle = None;
            }
            return self.crop.drag_handle.is_some();
        };
        let sx = pointer.x - rect.left();
        let sy = pointer.y - rect.top();
        if response.drag_started_by(egui::PointerButton::Primary) {
            self.crop.drag_handle = hit_crop_handle(
                &self.camera,
                &crop_box,
                self.cloud.origin_world,
                sx,
                sy,
                rect.width(),
                rect.height(),
            );
        }
        if let Some(handle) = self.crop.drag_handle {
            if response.dragged_by(egui::PointerButton::Primary) {
                let delta = response.drag_delta();
                apply_crop_handle_drag(
                    &mut crop_box,
                    handle,
                    delta.x,
                    delta.y,
                    self.camera.distance,
                    ui.input(|i| i.modifiers.shift),
                );
                if crop_box.validate().is_ok() {
                    self.crop.crop_box = Some(crop_box);
                    self.refresh_lines();
                }
                return true;
            }
        }
        if response.drag_stopped() {
            let consumed = self.crop.drag_handle.is_some();
            self.crop.drag_handle = None;
            return consumed;
        }
        false
    }

    pub(crate) fn handle_segment_click(&mut self, sx: f32, sy: f32) {
        self.crop.polygon_screen.push([sx, sy]);
        self.status_msg = format!(
            "Segment: {} vertices. Keep Inside or Keep Outside to write a new cloud.",
            self.crop.polygon_screen.len()
        );
    }
}

fn crop_handle_locals(crop_box: &OrientedCropBox, origin: glam::DVec3) -> Vec<[f32; 3]> {
    let c = crop_box.corners_local(origin);
    let mid = |a: [f32; 3], b: [f32; 3]| {
        [
            (a[0] + b[0]) * 0.5,
            (a[1] + b[1]) * 0.5,
            (a[2] + b[2]) * 0.5,
        ]
    };
    let center = [
        (c[0][0] + c[6][0]) * 0.5,
        (c[0][1] + c[6][1]) * 0.5,
        (c[0][2] + c[6][2]) * 0.5,
    ];
    vec![
        center,
        mid(c[0], c[7]),
        mid(c[1], c[6]),
        mid(c[0], c[5]),
        mid(c[3], c[6]),
        mid(c[0], c[3]),
        mid(c[4], c[7]),
    ]
}

fn hit_crop_handle(
    camera: &pcc_render::OrbitCamera,
    crop_box: &OrientedCropBox,
    origin: glam::DVec3,
    sx: f32,
    sy: f32,
    width: f32,
    height: f32,
) -> Option<CropHandle> {
    let handles = crop_handle_locals(crop_box, origin);
    let mut best: Option<(f32, CropHandle)> = None;
    for (i, local) in handles.iter().enumerate() {
        let Some(screen) = camera.project_to_viewport(*local, width, height) else {
            continue;
        };
        let dx = screen[0] - sx;
        let dy = screen[1] - sy;
        let d2 = dx * dx + dy * dy;
        if d2 <= 12.0 * 12.0 {
            let handle = if i == 0 {
                CropHandle::Center
            } else {
                CropHandle::Face(i - 1)
            };
            if best.is_none_or(|(bd, _)| d2 < bd) {
                best = Some((d2, handle));
            }
        }
    }
    best.map(|(_, h)| h)
}

fn apply_crop_handle_drag(
    crop_box: &mut OrientedCropBox,
    handle: CropHandle,
    dx: f32,
    dy: f32,
    camera_distance: f32,
    shift: bool,
) {
    let scale = (camera_distance * 0.0025).clamp(0.01, 5.0) as f64;
    match handle {
        CropHandle::Center => {
            crop_box.center_world[0] += dx as f64 * scale;
            crop_box.center_world[1] -= dy as f64 * scale;
            if shift {
                crop_box.center_world[2] += -dy as f64 * scale;
            }
        }
        CropHandle::Face(face) => {
            let grow = if face % 2 == 0 { -1.0 } else { 1.0 };
            let axis = face / 2;
            let delta = (dx as f64 - dy as f64) * scale * grow;
            crop_box.size[axis] = (crop_box.size[axis] + delta).max(0.05);
        }
    }
}
