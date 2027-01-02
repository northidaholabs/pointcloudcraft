//! Epoch / Surface Change Detection modal (C2C ΔZ / Δ3D and C2S vs LandXML/DTM).
//!
//! Uses non-destructive `original_rgba_backup` when painting diverging deviation colors onto
//! GPU vertices — original RGB colors are ALWAYS restored on Clear, Cloud Reload, or Export.

use crate::theme;
use crate::PccApp;
use eframe::egui;
use pcc_core::{
    attach_diff_scalar_field, compute_cloud_diff, compute_cloud_to_surface_diff,
    diverging_delta_rgba, parse_landxml_surface, write_diff_report_csv, write_diff_report_json,
    DiffMode, DiffParams, DiffResult, PointCloud, ScalarColormap,
};
use pcc_render::ColorMode;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;

#[derive(Default)]
pub(crate) struct DiffPanelState {
    pub(crate) show_window: bool,
    pub(crate) params: DiffParams,
    pub(crate) use_loaded_dtm: bool,
    pub(crate) ref_path: Option<PathBuf>,
    pub(crate) result: Option<DiffResult>,
    pub(crate) color_overlay_active: bool,
    /// Backup of original point RGBA bytes whenever diverging visualization is active.
    pub(crate) original_rgba_backup: Option<Vec<[u8; 4]>>,
    pub(crate) status: String,
    pub(crate) last_error: Option<String>,
    pick_ref_rx: Option<Receiver<Option<PathBuf>>>,
    save_csv_rx: Option<Receiver<Option<PathBuf>>>,
    save_json_rx: Option<Receiver<Option<PathBuf>>>,
}

impl DiffPanelState {
    pub(crate) fn has_bg_work(&self) -> bool {
        self.pick_ref_rx.is_some() || self.save_csv_rx.is_some() || self.save_json_rx.is_some()
    }

    pub(crate) fn reset_for_new_cloud(&mut self) {
        self.result = None;
        self.color_overlay_active = false;
        self.original_rgba_backup = None;
        self.status.clear();
        self.last_error = None;
    }
}

impl PccApp {
    /// Exit non-mutating deviation scalar display (and restore any legacy RGBA backup if set).
    pub(crate) fn restore_diff_rgba_if_active(&mut self) {
        if let Some(backup) = self.survey.diff.original_rgba_backup.take() {
            if backup.len() == self.cloud.points.len() {
                let pts = Arc::make_mut(&mut self.cloud.points);
                for (pt, rgba) in pts.iter_mut().zip(backup) {
                    pt.rgba = rgba;
                }
                self.pending_gpu_upload = Some(Arc::clone(&self.cloud.points));
            }
        }
        if self.color_mode == ColorMode::ScalarField {
            self.color_mode = if self.cloud.has_rgb {
                ColorMode::Rgb
            } else {
                ColorMode::Elevation
            };
        }
        self.survey.diff.color_overlay_active = false;
        self.survey.bim_mesh.color_by_deviation = false;
    }

    /// Return a `PointCloud` snapshot guaranteed to contain original (non-heatmap) RGBA colors
    /// so LAZ/LAS exports never bake in diverging deviation visualization colors.
    pub(crate) fn cloud_with_original_rgba(&self) -> PointCloud {
        let Some(backup) = &self.survey.diff.original_rgba_backup else {
            return self.cloud.clone();
        };
        if backup.len() != self.cloud.points.len() {
            return self.cloud.clone();
        }
        let mut c = self.cloud.clone();
        let pts = Arc::make_mut(&mut c.points);
        for (pt, &rgba) in pts.iter_mut().zip(backup.iter()) {
            pt.rgba = rgba;
        }
        c
    }

    pub(crate) fn apply_diff_colormap(&mut self) {
        if !self.cloud.scalar_fields.contains_key("diff_delta") {
            return;
        }
        let span = (self.survey.diff.params.tolerance * 3.0).max(1e-4);
        if let Err(err) = self.activate_scalar_field_display(
            "diff_delta",
            Some(ScalarColormap::Diverging),
            Some((-span, span)),
            true,
            false,
        ) {
            self.status_msg = format!("Failed to display diff scalar field: {err}");
            return;
        }
        self.survey.diff.color_overlay_active = true;
    }

    pub(crate) fn run_diff_action(
        &mut self,
        ref_path_override: Option<PathBuf>,
        params_override: Option<DiffParams>,
        apply_colors: bool,
    ) -> Result<DiffResult, String> {
        let mut params = params_override.unwrap_or_else(|| self.survey.diff.params.clone());
        params.class_mask &= self.class_mask;

        let res = if let Some(ref_p) = ref_path_override {
            let ext = ref_p
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if ext == "xml" {
                let surf = parse_landxml_surface(&ref_p).map_err(|e| e.to_string())?;
                compute_cloud_to_surface_diff(&self.cloud, &surf, &params)
            } else {
                let ref_cloud = PointCloud::from_las_path(&ref_p).map_err(|e| e.to_string())?;
                compute_cloud_diff(&self.cloud, &ref_cloud, &params)
            }
        } else if self.survey.diff.use_loaded_dtm {
            let Some(surf) = &self.surface.surface else {
                return Err("Build a DTM surface first or pick a reference file".into());
            };
            compute_cloud_to_surface_diff(&self.cloud, surf, &params)
        } else {
            let Some(ref_p) = self.survey.diff.ref_path.clone() else {
                return Err(
                    "Pick a reference .las/.laz epoch or LandXML .xml surface first".into(),
                );
            };
            let ext = ref_p
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if ext == "xml" {
                let surf = parse_landxml_surface(&ref_p).map_err(|e| e.to_string())?;
                compute_cloud_to_surface_diff(&self.cloud, &surf, &params)
            } else {
                let ref_cloud = PointCloud::from_las_path(&ref_p).map_err(|e| e.to_string())?;
                compute_cloud_diff(&self.cloud, &ref_cloud, &params)
            }
        }
        .map_err(|e| e.to_string())?;

        let msg = format!(
            "P50 {:+.4} · P95 {:.4} · RMSE {:.4} · {:.1}% within ±{:.3} ({} QA flags)",
            res.summary.p50,
            res.summary.p95_abs,
            res.summary.rmse,
            res.summary.within_tolerance_pct,
            res.summary.tolerance,
            res.qa_flags.len()
        );
        attach_diff_scalar_field(&mut self.cloud, &res).map_err(|e| e.to_string())?;
        self.survey.scalar.invalidate_gpu_aux();
        self.survey.diff.params = params;
        self.survey.diff.status = msg.clone();
        self.survey.diff.last_error = None;
        self.survey.diff.result = Some(res.clone());
        self.status_msg = msg;
        if apply_colors {
            self.apply_diff_colormap();
        }
        Ok(res)
    }

    pub(crate) fn poll_diff_bg(&mut self) {
        if let Some(Ok(opt)) = self.survey.diff.pick_ref_rx.as_ref().map(|r| r.try_recv()) {
            self.survey.diff.pick_ref_rx = None;
            if let Some(p) = opt {
                self.survey.diff.ref_path = Some(p);
            }
        }
        if let Some(Ok(opt)) = self.survey.diff.save_csv_rx.as_ref().map(|r| r.try_recv()) {
            self.survey.diff.save_csv_rx = None;
            if let (Some(p), Some(res)) = (opt, &self.survey.diff.result) {
                match write_diff_report_csv(res, &p) {
                    Ok(()) => self.survey.diff.status = format!("Saved Diff CSV: {}", p.display()),
                    Err(e) => self.survey.diff.last_error = Some(e.to_string()),
                }
            }
        }
        if let Some(Ok(opt)) = self.survey.diff.save_json_rx.as_ref().map(|r| r.try_recv()) {
            self.survey.diff.save_json_rx = None;
            if let (Some(p), Some(res)) = (opt, &self.survey.diff.result) {
                match write_diff_report_json(res, &self.cloud, &p) {
                    Ok(_) => {
                        self.survey.diff.status =
                            format!("Saved Diff JSON + receipt: {}", p.display())
                    }
                    Err(e) => self.survey.diff.last_error = Some(e.to_string()),
                }
            }
        }
    }

    pub(crate) fn draw_diff_window(&mut self, ctx: &egui::Context) {
        if !self.survey.diff.show_window {
            return;
        }
        let mut open = self.survey.diff.show_window;
        let mut trigger_run = false;
        let mut pick_ref = false;
        let mut toggle_color = false;
        let mut push_qa = false;
        let mut export_csv = false;
        let mut export_json = false;

        egui::Window::new("Surface / Epoch Change Detection (ΔZ / C2C)")
            .order(theme::DIALOG_ORDER)
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .frame(theme::modal_frame())
            .default_width(450.0)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Mode:");
                    ui.selectable_value(
                        &mut self.survey.diff.params.mode,
                        DiffMode::CloudToCloudDz,
                        "C2C ΔZ",
                    );
                    ui.selectable_value(
                        &mut self.survey.diff.params.mode,
                        DiffMode::CloudToCloud3d,
                        "C2C Δ3D",
                    );
                    ui.checkbox(&mut self.survey.diff.use_loaded_dtm, "Use Loaded DTM");
                });
                if !self.survey.diff.use_loaded_dtm {
                    ui.horizontal(|ui| {
                        if ui
                            .add(theme::pill_button("Pick Reference LAZ / XML…", false))
                            .clicked()
                        {
                            pick_ref = true;
                        }
                        if let Some(p) = &self.survey.diff.ref_path {
                            ui.label(
                                egui::RichText::new(
                                    p.file_name().and_then(|s| s.to_str()).unwrap_or("ref"),
                                )
                                .small()
                                .monospace(),
                            );
                        }
                    });
                }
                ui.horizontal(|ui| {
                    ui.label("Tol ±:");
                    if ui.small_button("2 cm").clicked() {
                        self.survey.diff.params.tolerance = 0.02;
                    }
                    if ui.small_button("5 cm").clicked() {
                        self.survey.diff.params.tolerance = 0.05;
                    }
                    ui.add(
                        egui::DragValue::new(&mut self.survey.diff.params.tolerance)
                            .range(0.001..=5.0)
                            .speed(0.005)
                            .fixed_decimals(3),
                    );
                    if ui
                        .add(theme::accent_button(
                            "Run Diff",
                            theme::ACCENT_CYAN,
                            theme::INK_ON_CYAN,
                        ))
                        .clicked()
                    {
                        trigger_run = true;
                    }
                });

                if let Some(res) = &self.survey.diff.result {
                    let s = &res.summary;
                    ui.add_space(6.0);
                    theme::card_frame(Some(theme::BORDER_SUBTLE))
                        .inner_margin(egui::Margin::symmetric(10, 8))
                        .show(ui, |ui| {
                            ui.label(
                                egui::RichText::new(format!(
                                    "P50: {:+.4} · P95|Δ|: {:.4} · RMSE: {:.4} · In tol: {:.1}%",
                                    s.p50, s.p95_abs, s.rmse, s.within_tolerance_pct
                                ))
                                .small()
                                .monospace()
                                .color(theme::TEXT_PRIMARY),
                            );
                            // Compact 21-bin diverging histogram
                            let (rect, _) = ui.allocate_exact_size(
                                egui::vec2(ui.available_width().max(260.0), 64.0),
                                egui::Sense::hover(),
                            );
                            let painter = ui.painter_at(rect);
                            let max_c =
                                (*s.histogram.counts.iter().max().unwrap_or(&1)).max(1) as f32;
                            let bw = rect.width() / s.histogram.counts.len().max(1) as f32;
                            for (i, &c) in s.histogram.counts.iter().enumerate() {
                                let mid =
                                    (s.histogram.bin_edges[i] + s.histogram.bin_edges[i + 1]) * 0.5;
                                let rgba = diverging_delta_rgba(mid as f32, s.tolerance as f32);
                                let h = (c as f32 / max_c) * (rect.height() - 4.0);
                                let bar = egui::Rect::from_min_max(
                                    egui::pos2(
                                        rect.left() + i as f32 * bw + 1.0,
                                        rect.bottom() - h,
                                    ),
                                    egui::pos2(
                                        rect.left() + (i + 1) as f32 * bw - 1.0,
                                        rect.bottom(),
                                    ),
                                );
                                painter.rect_filled(
                                    bar,
                                    1.0,
                                    egui::Color32::from_rgb(rgba[0], rgba[1], rgba[2]),
                                );
                            }
                        });
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        let c_label = if self.survey.diff.color_overlay_active {
                            "Restore RGB"
                        } else {
                            "Colorize ΔZ"
                        };
                        if ui
                            .add(theme::pill_button(
                                c_label,
                                self.survey.diff.color_overlay_active,
                            ))
                            .clicked()
                        {
                            toggle_color = true;
                        }
                        if !res.qa_flags.is_empty()
                            && ui
                                .add(theme::pill_button(
                                    format!("Push {} QA Flags", res.qa_flags.len()),
                                    false,
                                ))
                                .clicked()
                        {
                            push_qa = true;
                        }
                        if ui.add(theme::pill_button("CSV…", false)).clicked() {
                            export_csv = true;
                        }
                        if ui.add(theme::pill_button("JSON…", false)).clicked() {
                            export_json = true;
                        }
                    });
                    ui.checkbox(
                        &mut self.survey.scalar.bake_rgb_on_export,
                        "Bake active colormap into RGB on export",
                    );
                }

                if let Some(err) = &self.survey.diff.last_error {
                    ui.add_space(4.0);
                    ui.label(egui::RichText::new(err).small().color(theme::ACCENT_ROSE));
                } else if !self.survey.diff.status.is_empty() {
                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new(&self.survey.diff.status)
                            .small()
                            .color(theme::TEXT_SECONDARY),
                    );
                }
            });

        self.survey.diff.show_window = open;
        if trigger_run {
            if let Err(e) = self.run_diff_action(None, None, true) {
                self.survey.diff.last_error = Some(e);
            }
        }
        if toggle_color {
            if self.survey.diff.color_overlay_active {
                self.restore_diff_rgba_if_active();
            } else {
                self.apply_diff_colormap();
            }
        }
        if push_qa {
            if let Some(res) = &self.survey.diff.result {
                let flags = res.qa_flags.clone();
                let count = flags.len();
                self.qa_queue.flags.extend(flags);
                self.show_qa = true;
                self.refresh_lines();
                self.status_msg = format!("Pushed {count} out-of-tolerance diff QA flags");
            }
        }
        if pick_ref && self.survey.diff.pick_ref_rx.is_none() {
            let (tx, rx) = mpsc::channel();
            self.survey.diff.pick_ref_rx = Some(rx);
            std::thread::spawn(move || {
                let p = rfd::FileDialog::new()
                    .add_filter("Point Cloud or LandXML", &["las", "laz", "xml"])
                    .pick_file();
                if let Err(err) = tx.send(p) {
                    eprintln!("pcc dialog: receiver dropped: {err}");
                }
            });
        }
        if export_csv && self.survey.diff.save_csv_rx.is_none() {
            let (tx, rx) = mpsc::channel();
            self.survey.diff.save_csv_rx = Some(rx);
            std::thread::spawn(move || {
                let p = rfd::FileDialog::new()
                    .set_file_name("diff_report.csv")
                    .add_filter("CSV", &["csv"])
                    .save_file();
                if let Err(err) = tx.send(p) {
                    eprintln!("pcc dialog: receiver dropped: {err}");
                }
            });
        }
        if export_json && self.survey.diff.save_json_rx.is_none() {
            let (tx, rx) = mpsc::channel();
            self.survey.diff.save_json_rx = Some(rx);
            std::thread::spawn(move || {
                let p = rfd::FileDialog::new()
                    .set_file_name("diff_report.json")
                    .add_filter("JSON", &["json"])
                    .save_file();
                if let Err(err) = tx.send(p) {
                    eprintln!("pcc dialog: receiver dropped: {err}");
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diff_panel_attaches_diff_delta_without_mutating_rgba() {
        let mut app = crate::test_app(false);
        let orig_rgba: Vec<[u8; 4]> = app.cloud.points.iter().map(|p| p.rgba).collect();
        let ref_path =
            std::env::temp_dir().join(format!("pcc_diff_panel_ref_{}.las", std::process::id()));
        pcc_core::export_cloud_las_laz(&app.cloud, &ref_path, u32::MAX, None).expect("write ref");

        let res = app
            .run_diff_action(Some(ref_path.clone()), None, true)
            .expect("run diff");
        assert!(res.summary.matched_count > 0);
        assert_eq!(app.color_mode, ColorMode::ScalarField);
        assert_eq!(app.cloud.active_scalar_field.as_deref(), Some("diff_delta"));
        assert!(app.cloud.scalar_fields.contains_key("diff_delta"));
        assert!(app.survey.diff.original_rgba_backup.is_none());
        let after_rgba: Vec<[u8; 4]> = app.cloud.points.iter().map(|p| p.rgba).collect();
        assert_eq!(after_rgba, orig_rgba);

        app.restore_diff_rgba_if_active();
        assert_eq!(app.color_mode, ColorMode::Rgb);
        assert!(!app.survey.diff.color_overlay_active);
        let _ = std::fs::remove_file(&ref_path);
    }
}
