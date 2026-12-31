//! Overhead Vertical & Horizontal Clearance Analysis modal, 3D vectors, and screen-projected pins.

use crate::theme;
use crate::PccApp;
use eframe::egui;
use pcc_core::{
    analyze_clearance, clearance_to_qa_flags, write_clearance_csv, write_clearance_dxf,
    ClearanceMode, ClearanceParams, ClearanceReport, PointCloud, CLEARANCE_DISCLAIMER,
};
use pcc_render::LineVertexGpu;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;

pub(crate) struct ClearancePanelState {
    pub(crate) show_window: bool,
    pub(crate) params: ClearanceParams,
    pub(crate) show_overlay: bool,
    pub(crate) report: Option<ClearanceReport>,
    pub(crate) status: String,
    pub(crate) last_error: Option<String>,
    save_csv_rx: Option<Receiver<Option<PathBuf>>>,
    save_dxf_rx: Option<Receiver<Option<PathBuf>>>,
}

impl Default for ClearancePanelState {
    fn default() -> Self {
        Self {
            show_window: false,
            params: ClearanceParams::default(),
            show_overlay: true,
            report: None,
            status: String::new(),
            last_error: None,
            save_csv_rx: None,
            save_dxf_rx: None,
        }
    }
}

impl ClearancePanelState {
    pub(crate) fn has_bg_work(&self) -> bool {
        self.save_csv_rx.is_some() || self.save_dxf_rx.is_some()
    }

    pub(crate) fn reset_for_new_cloud(&mut self) {
        self.report = None;
        self.status.clear();
        self.last_error = None;
    }
}

pub(crate) fn append_clearance_overlay_lines(
    base: Arc<[LineVertexGpu]>,
    cloud: &PointCloud,
    report: Option<&ClearanceReport>,
    enabled: bool,
) -> Arc<[LineVertexGpu]> {
    if !enabled {
        return base;
    }
    let Some(rep) = report else {
        return base;
    };
    if rep.findings.is_empty() {
        return base;
    }
    let o = cloud.origin_world;
    let mut verts = Vec::with_capacity(base.len() + rep.findings.len() * 2);
    verts.extend_from_slice(&base);
    for f in rep.findings.iter().take(200) {
        let col = if f.violation {
            [0.98, 0.24, 0.30, 1.0]
        } else {
            [0.20, 0.88, 0.52, 0.85]
        };
        verts.push(LineVertexGpu {
            pos: [
                (f.from_world[0] - o.x) as f32,
                (f.from_world[1] - o.y) as f32,
                (f.from_world[2] - o.z) as f32,
            ],
            color: col,
        });
        verts.push(LineVertexGpu {
            pos: [
                (f.to_world[0] - o.x) as f32,
                (f.to_world[1] - o.y) as f32,
                (f.to_world[2] - o.z) as f32,
            ],
            color: col,
        });
    }
    Arc::from(verts)
}

impl PccApp {
    pub(crate) fn run_clearance_action(
        &mut self,
        params_override: Option<ClearanceParams>,
    ) -> Result<ClearanceReport, String> {
        let mut params = params_override.unwrap_or_else(|| self.survey.clearance.params.clone());
        params.class_mask &= self.class_mask;
        let slice_bounds = self
            .slice
            .enabled
            .then_some((self.slice.min, self.slice.max));
        let rep = analyze_clearance(
            &self.cloud,
            self.survey.corridor.alignment.as_ref(),
            &params,
            slice_bounds,
        )
        .map_err(|e| e.to_string())?;
        let min_txt = rep
            .min_clearance
            .map(|m| format!("{m:.2}"))
            .unwrap_or_else(|| "n/a".into());
        let msg = format!(
            "Checked {} bins · Min clearance {} {} · {} violation(s)",
            rep.total_bins_checked, min_txt, rep.units, rep.violation_count
        );
        self.survey.clearance.params = params;
        self.survey.clearance.status = msg.clone();
        self.survey.clearance.last_error = None;
        self.survey.clearance.report = Some(rep.clone());
        self.status_msg = msg;
        self.refresh_lines();
        Ok(rep)
    }

    pub(crate) fn draw_clearance_pins(
        &self,
        painter: &egui::Painter,
        rect: egui::Rect,
        view_proj: glam::Mat4,
    ) {
        if !self.survey.clearance.show_overlay {
            return;
        }
        let Some(rep) = &self.survey.clearance.report else {
            return;
        };
        let o = self.cloud.origin_world;
        // Show up to 12 lowest-clearance pins cleanly (violations first).
        for f in rep.findings.iter().take(12) {
            let local = glam::Vec3::new(
                (f.to_world[0] - o.x) as f32,
                (f.to_world[1] - o.y) as f32,
                (f.to_world[2] - o.z) as f32,
            );
            let clip = view_proj * local.extend(1.0);
            if clip.w <= 0.01 {
                continue;
            }
            let ndc = clip.truncate() / clip.w;
            if ndc.x.abs() > 1.05 || ndc.y.abs() > 1.05 || ndc.z < 0.0 || ndc.z > 1.0 {
                continue;
            }
            let sx = rect.left() + (ndc.x * 0.5 + 0.5) * rect.width();
            let sy = rect.top() + (0.5 - ndc.y * 0.5) * rect.height();
            let col = if f.violation {
                theme::ACCENT_ROSE
            } else {
                theme::ACCENT_EMERALD
            };
            painter.circle_filled(egui::pos2(sx, sy), 5.0, col);
            painter.text(
                egui::pos2(sx + 8.0, sy),
                egui::Align2::LEFT_CENTER,
                format!("{} {:.2}", f.id, f.clearance),
                egui::FontId::monospace(10.5),
                col,
            );
        }
    }

    pub(crate) fn poll_clearance_bg(&mut self) {
        if let Some(Ok(opt)) = self
            .survey
            .clearance
            .save_csv_rx
            .as_ref()
            .map(|r| r.try_recv())
        {
            self.survey.clearance.save_csv_rx = None;
            if let (Some(p), Some(rep)) = (opt, &self.survey.clearance.report) {
                match write_clearance_csv(rep, &p) {
                    Ok(()) => self.survey.clearance.status = format!("Saved CSV: {}", p.display()),
                    Err(e) => self.survey.clearance.last_error = Some(e.to_string()),
                }
            }
        }
        if let Some(Ok(opt)) = self
            .survey
            .clearance
            .save_dxf_rx
            .as_ref()
            .map(|r| r.try_recv())
        {
            self.survey.clearance.save_dxf_rx = None;
            if let (Some(p), Some(rep)) = (opt, &self.survey.clearance.report) {
                match write_clearance_dxf(rep, &self.cloud, &p) {
                    Ok(_) => {
                        self.survey.clearance.status =
                            format!("Saved DXF + receipt: {}", p.display())
                    }
                    Err(e) => self.survey.clearance.last_error = Some(e.to_string()),
                }
            }
        }
    }

    pub(crate) fn draw_clearance_window(&mut self, ctx: &egui::Context) {
        if !self.survey.clearance.show_window {
            return;
        }
        let mut open = self.survey.clearance.show_window;
        let mut trigger_run = false;
        let mut toggle_overlay = false;
        let mut push_qa = false;
        let mut export_csv = false;
        let mut export_dxf = false;
        let mut focus_world: Option<[f64; 3]> = None;

        egui::Window::new("Overhead & Corridor Clearance Analysis")
            .order(theme::DIALOG_ORDER)
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .frame(theme::modal_frame())
            .default_width(440.0)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Mode:");
                    ui.selectable_value(
                        &mut self.survey.clearance.params.mode,
                        ClearanceMode::Vertical,
                        "Vertical",
                    );
                    ui.selectable_value(
                        &mut self.survey.clearance.params.mode,
                        ClearanceMode::Horizontal,
                        "Horizontal",
                    );
                    if ui
                        .checkbox(&mut self.survey.clearance.show_overlay, "3D Vectors")
                        .changed()
                    {
                        toggle_overlay = true;
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Min clr:");
                    if ui.small_button("5.0 m").clicked() {
                        self.survey.clearance.params.threshold = 5.0;
                    }
                    if ui.small_button("16.5 ft").clicked() {
                        self.survey.clearance.params.threshold = 16.5;
                    }
                    ui.add(
                        egui::DragValue::new(&mut self.survey.clearance.params.threshold)
                            .range(0.1..=100.0)
                            .speed(0.1)
                            .fixed_decimals(2),
                    );
                    if ui
                        .add(theme::accent_button(
                            "Analyze",
                            theme::ACCENT_CYAN,
                            theme::INK_ON_CYAN,
                        ))
                        .clicked()
                    {
                        trigger_run = true;
                    }
                });

                if let Some(rep) = &self.survey.clearance.report {
                    ui.add_space(6.0);
                    egui::ScrollArea::vertical()
                        .id_salt("clr_scroll")
                        .max_height(180.0)
                        .show(ui, |ui| {
                            for f in rep.findings.iter().take(40) {
                                let col = if f.violation {
                                    theme::ACCENT_ROSE
                                } else {
                                    theme::ACCENT_EMERALD
                                };
                                let sta = f.station_fmt.as_deref().unwrap_or("grid");
                                let lbl = format!(
                                    "{} · {} · {:.2} {} {}",
                                    f.id,
                                    sta,
                                    f.clearance,
                                    rep.units,
                                    if f.violation { "[LOW]" } else { "[OK]" }
                                );
                                if ui
                                    .selectable_label(
                                        false,
                                        egui::RichText::new(lbl).small().monospace().color(col),
                                    )
                                    .clicked()
                                {
                                    focus_world = Some(f.to_world);
                                }
                            }
                        });
                    ui.horizontal(|ui| {
                        if rep.violation_count > 0
                            && ui
                                .add(theme::pill_button(
                                    format!("Push {} QA Flags", rep.violation_count),
                                    false,
                                ))
                                .clicked()
                        {
                            push_qa = true;
                        }
                        if ui.add(theme::pill_button("CSV…", false)).clicked() {
                            export_csv = true;
                        }
                        if ui.add(theme::pill_button("3D DXF…", false)).clicked() {
                            export_dxf = true;
                        }
                    });
                }

                if let Some(err) = &self.survey.clearance.last_error {
                    ui.add_space(4.0);
                    ui.label(egui::RichText::new(err).small().color(theme::ACCENT_ROSE));
                } else if !self.survey.clearance.status.is_empty() {
                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new(&self.survey.clearance.status)
                            .small()
                            .color(theme::TEXT_SECONDARY),
                    );
                }
                ui.label(
                    egui::RichText::new(CLEARANCE_DISCLAIMER)
                        .small()
                        .italics()
                        .color(theme::TEXT_MUTED),
                );
            });

        self.survey.clearance.show_window = open;
        if toggle_overlay {
            self.refresh_lines();
        }
        if trigger_run {
            if let Err(e) = self.run_clearance_action(None) {
                self.survey.clearance.last_error = Some(e);
            }
        }
        if let Some(w) = focus_world {
            let o = self.cloud.origin_world;
            self.camera.focus_on(
                [
                    (w[0] - o.x) as f32,
                    (w[1] - o.y) as f32,
                    (w[2] - o.z) as f32,
                ],
                14.0,
            );
        }
        if push_qa {
            if let Some(rep) = &self.survey.clearance.report {
                let flags = clearance_to_qa_flags(rep, self.cloud.origin_world);
                let n = flags.len();
                self.qa_queue.flags.extend(flags);
                self.show_qa = true;
                self.refresh_lines();
                self.status_msg = format!("Pushed {n} clearance violation QA flag(s)");
            }
        }
        if export_csv && self.survey.clearance.save_csv_rx.is_none() {
            let (tx, rx) = mpsc::channel();
            self.survey.clearance.save_csv_rx = Some(rx);
            std::thread::spawn(move || {
                let p = rfd::FileDialog::new()
                    .set_file_name("clearance_report.csv")
                    .add_filter("CSV", &["csv"])
                    .save_file();
                let _ = tx.send(p);
            });
        }
        if export_dxf && self.survey.clearance.save_dxf_rx.is_none() {
            let (tx, rx) = mpsc::channel();
            self.survey.clearance.save_dxf_rx = Some(rx);
            std::thread::spawn(move || {
                let p = rfd::FileDialog::new()
                    .set_file_name("clearance_vectors.dxf")
                    .add_filter("DXF", &["dxf"])
                    .save_file();
                let _ = tx.send(p);
            });
        }
    }
}
