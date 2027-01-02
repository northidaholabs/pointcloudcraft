//! Camera & Flythrough UI panel (saved viewpoints, real-time playback, and MP4 export trigger).

use crate::theme;
use crate::PccApp;
use eframe::egui;
use pcc_core::CameraInterpolation;
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::thread;

impl PccApp {
    pub(crate) fn draw_camera_path_window(&mut self, ctx: &egui::Context) {
        if !self.camera_path.show_window {
            return;
        }
        let mut open = self.camera_path.show_window;
        egui::Window::new("Camera & Flythrough")
            .order(theme::DIALOG_ORDER)
            .open(&mut open)
            .resizable(true)
            .default_width(480.0)
            .frame(theme::modal_frame())
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if ui
                        .add(theme::pill_button("+ Save Current View", true))
                        .clicked()
                    {
                        let next_num = self.camera_path.viewpoints.len() + 1;
                        let vp = self.capture_current_viewpoint(format!("View {next_num}"), 3.0);
                        self.camera_path.viewpoints.push(vp);
                        self.status_msg = format!(
                            "Saved viewpoint {} ({} total)",
                            next_num,
                            self.camera_path.viewpoints.len()
                        );
                    }
                    ui.label(
                        egui::RichText::new(format!(
                            "{} saved viewpoints",
                            self.camera_path.viewpoints.len()
                        ))
                        .small()
                        .color(theme::TEXT_SECONDARY),
                    );
                });
                ui.separator();

                let mut action_go: Option<usize> = None;
                let mut action_update: Option<usize> = None;
                let mut action_move: Option<(usize, isize)> = None;
                let mut action_delete: Option<usize> = None;
                let count = self.camera_path.viewpoints.len();
                egui::ScrollArea::vertical()
                    .max_height(210.0)
                    .show(ui, |ui| {
                        if count == 0 {
                            ui.label(
                                egui::RichText::new(
                                    "No saved viewpoints yet. Click + Save Current View to add one.",
                                )
                                .small()
                                .color(theme::TEXT_MUTED),
                            );
                        }
                        for idx in 0..count {
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new(format!("{}.", idx + 1))
                                        .small()
                                        .monospace(),
                                );
                                let vp = &mut self.camera_path.viewpoints[idx];
                                ui.add(
                                    egui::TextEdit::singleline(&mut vp.name).desired_width(120.0),
                                );
                                ui.add(
                                    egui::DragValue::new(&mut vp.duration_s)
                                        .range(0.1..=600.0)
                                        .speed(0.1)
                                        .suffix("s"),
                                );
                                if ui.small_button("Go").clicked() {
                                    action_go = Some(idx);
                                }
                                if ui
                                    .small_button("Set")
                                    .on_hover_text("Overwrite with current camera")
                                    .clicked()
                                {
                                    action_update = Some(idx);
                                }
                                if ui
                                    .add_enabled(idx > 0, egui::Button::new("Up").small())
                                    .clicked()
                                {
                                    action_move = Some((idx, -1));
                                }
                                if ui
                                    .add_enabled(idx + 1 < count, egui::Button::new("Dn").small())
                                    .clicked()
                                {
                                    action_move = Some((idx, 1));
                                }
                                if ui.small_button("Del").clicked() {
                                    action_delete = Some(idx);
                                }
                            });
                        }
                    });
                if let Some(i) = action_go {
                    if let Some(vp) = self.camera_path.viewpoints.get(i).cloned() {
                        self.camera_path.stop();
                        drop(self.camera.set_look_at(
                            vp.eye,
                            vp.target,
                            vp.up,
                            Some(vp.fov_y_deg),
                            Some(vp.orthographic),
                        ));
                    }
                }
                if let Some(i) = action_update {
                    let cur = self.capture_current_viewpoint(
                        self.camera_path.viewpoints[i].name.clone(),
                        self.camera_path.viewpoints[i].duration_s,
                    );
                    let vp = &mut self.camera_path.viewpoints[i];
                    vp.eye = cur.eye;
                    vp.target = cur.target;
                    vp.up = cur.up;
                    vp.fov_y_deg = cur.fov_y_deg;
                    vp.orthographic = cur.orthographic;
                }
                if let Some((i, delta)) = action_move {
                    let target = (i as isize + delta).clamp(0, (count - 1) as isize) as usize;
                    let item = self.camera_path.viewpoints.remove(i);
                    self.camera_path.viewpoints.insert(target, item);
                }
                if let Some(i) = action_delete {
                    self.camera_path.viewpoints.remove(i);
                }

                ui.separator();
                ui.label(egui::RichText::new("Flythrough Playback").small().strong());
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("cam_interp_mode")
                        .selected_text(self.camera_path.interpolation.display_name())
                        .show_ui(ui, |ui| {
                            for mode in [
                                CameraInterpolation::Smooth,
                                CameraInterpolation::Linear,
                                CameraInterpolation::Step,
                            ] {
                                ui.selectable_value(
                                    &mut self.camera_path.interpolation,
                                    mode,
                                    mode.display_name(),
                                );
                            }
                        });
                    ui.checkbox(&mut self.camera_path.loop_playback, "Loop");
                    let mut spd = if self.camera_path.speed > 0.0 {
                        self.camera_path.speed
                    } else {
                        1.0
                    };
                    if ui
                        .add(
                            egui::DragValue::new(&mut spd)
                                .range(0.1..=10.0)
                                .speed(0.1)
                                .suffix("x"),
                        )
                        .changed()
                    {
                        self.camera_path.speed = spd;
                    }
                    if self.camera_path.is_playing() {
                        if ui.add(theme::pill_button("Stop", true)).clicked() {
                            self.stop_camera_path_internal();
                        }
                    } else if ui
                        .add_enabled(
                            !self.camera_path.viewpoints.is_empty(),
                            theme::pill_button("Play Flythrough", true),
                        )
                        .clicked()
                    {
                        if let Err(err) = self.start_saved_viewpoints_flythrough(ctx) {
                            self.status_msg = format!("Flythrough error: {err}");
                        }
                    }
                });
                if self.camera_path.is_playing() || self.camera_path.elapsed_s > 0.0 {
                    let dur = self.camera_path.duration_s().max(1e-4);
                    let frac = (self.camera_path.elapsed_s / dur).clamp(0.0, 1.0) as f32;
                    ui.add(egui::ProgressBar::new(frac).text(format!(
                        "{:.1}s / {:.1}s",
                        self.camera_path.elapsed_s.min(dur),
                        dur
                    )));
                }

                ui.separator();
                ui.label(
                    egui::RichText::new("Export Flythrough Video (.mp4)")
                        .small()
                        .strong(),
                );
                ui.horizontal(|ui| {
                    for (label, w, h) in [
                        ("720p", 1280u32, 720u32),
                        ("1080p", 1920u32, 1080u32),
                        ("1440p", 2560u32, 1440u32),
                        ("4K", 3840u32, 2160u32),
                    ] {
                        let active = self.camera_path.export.width == w
                            && self.camera_path.export.height == h;
                        if ui.add(theme::pill_button(label, active)).clicked() {
                            self.camera_path.export.width = w;
                            self.camera_path.export.height = h;
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Size");
                    ui.add(
                        egui::DragValue::new(&mut self.camera_path.export.width)
                            .range(64..=7680)
                            .speed(2),
                    );
                    ui.label("x");
                    ui.add(
                        egui::DragValue::new(&mut self.camera_path.export.height)
                            .range(64..=4320)
                            .speed(2),
                    );
                    ui.label("FPS");
                    ui.add(
                        egui::DragValue::new(&mut self.camera_path.export.fps).range(1..=120),
                    );
                    ui.label("CRF");
                    ui.add(egui::DragValue::new(&mut self.camera_path.export.crf).range(0..=51));
                });
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.camera_path.export.out_path_text)
                            .desired_width(270.0),
                    );
                    if ui.button("Browse...").clicked()
                        && self.camera_path.export.browse_rx.is_none()
                    {
                        let (tx, rx) = mpsc::channel();
                        self.camera_path.export.browse_rx = Some(rx);
                        thread::spawn(move || {
                            let picked = rfd::FileDialog::new()
                                .set_file_name("flythrough.mp4")
                                .add_filter("MP4 Video", &["mp4"])
                                .save_file();
                            drop(tx.send(picked));
                        });
                    }
                    if self.camera_path.export.is_running() {
                        if ui.add(theme::pill_button("Cancel", true)).clicked() {
                            self.camera_path.export.request_cancel();
                        }
                    } else if ui
                        .add_enabled(
                            !self.camera_path.viewpoints.is_empty(),
                            theme::pill_button("Export MP4", true),
                        )
                        .clicked()
                    {
                        if let Err(err) = self.start_flythrough_export_from_ui(ctx) {
                            self.camera_path.export.status = format!("Export error: {err}");
                        }
                    }
                });
                if self.camera_path.export.is_running() {
                    let done = self.camera_path.export.frames_done.load(Ordering::Acquire);
                    let total = self.camera_path.export.frames_total.max(1);
                    ui.add(
                        egui::ProgressBar::new(done as f32 / total as f32)
                            .text(format!("Frame {done} / {total}")),
                    );
                }
                if !self.camera_path.export.status.is_empty() {
                    ui.label(
                        egui::RichText::new(&self.camera_path.export.status)
                            .small()
                            .color(theme::TEXT_SECONDARY),
                    );
                }
            });
        self.camera_path.show_window = open;
    }
}
