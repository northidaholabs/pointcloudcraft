//! Datum Shift (`Apply ΔZ Bias` from GCP Check-Shots), 3D Helmert control registration,
//! and background-threaded Point-to-Plane ICP fine alignment.

use crate::theme;
use crate::PccApp;
use eframe::egui;
use pcc_core::{
    align_cloud_helmert, align_icp_point_to_plane, apply_vertical_bias_to_cloud,
    parse_correspondences_csv, sha256_file, AlignmentReport, IcpParams, PointCloud,
};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};

pub(crate) struct AlignPanelState {
    pub(crate) show_window: bool,
    pub(crate) manual_dz: f64,
    pub(crate) allow_scale: bool,
    pub(crate) icp_params: IcpParams,
    pub(crate) helmert_csv: Option<PathBuf>,
    pub(crate) icp_ref_path: Option<PathBuf>,
    pub(crate) last_report: Option<AlignmentReport>,
    pub(crate) status: String,
    pub(crate) last_error: Option<String>,
    pub(crate) pair: crate::panels::pair_pick_panel::PairPickState,
    pick_helmert_rx: Option<Receiver<Option<PathBuf>>>,
    pick_ref_rx: Option<Receiver<Option<PathBuf>>>,
    icp_job_rx: Option<Receiver<Result<(PointCloud, AlignmentReport), String>>>,
}

impl Default for AlignPanelState {
    fn default() -> Self {
        Self {
            show_window: false,
            manual_dz: 0.0,
            allow_scale: false,
            icp_params: IcpParams::default(),
            helmert_csv: None,
            icp_ref_path: None,
            last_report: None,
            status: String::new(),
            last_error: None,
            pair: crate::panels::pair_pick_panel::PairPickState::default(),
            pick_helmert_rx: None,
            pick_ref_rx: None,
            icp_job_rx: None,
        }
    }
}

impl AlignPanelState {
    pub(crate) fn has_bg_work(&self) -> bool {
        self.pick_helmert_rx.is_some()
            || self.pick_ref_rx.is_some()
            || self.icp_job_rx.is_some()
            || self.pair.has_bg_work()
    }

    pub(crate) fn reset_for_new_cloud(&mut self) {
        self.last_report = None;
        self.status.clear();
        self.last_error = None;
        self.pair.reset_for_new_cloud();
    }
}

impl PccApp {
    /// Render the 1-click `Apply ΔZ Bias` button inside the GCP Check-Shots window.
    pub(crate) fn draw_gcp_align_actions(&mut self, ui: &mut egui::Ui) {
        let bias_opt = self
            .gcp
            .report
            .as_ref()
            .filter(|r| r.summary.matched > 0)
            .map(|r| -r.summary.mean_dz);
        if let Some(dz_corr) = bias_opt {
            if ui
                .add(theme::accent_button(
                    format!("Apply ΔZ Bias ({:+.4})", dz_corr),
                    theme::ACCENT_CYAN,
                    theme::INK_ON_CYAN,
                ))
                .on_hover_text(
                    "Shift cloud datum vertically by -mean_dz to remove GCP bias and record provenance in receipt.json",
                )
                .clicked()
            {
                if let Err(e) = self.apply_vertical_bias_action(dz_corr) {
                    self.gcp.last_error = Some(e);
                }
            }
        }
    }

    pub(crate) fn apply_vertical_bias_action(
        &mut self,
        dz_shift: f64,
    ) -> Result<AlignmentReport, String> {
        if self.loading.is_some() {
            return Err("Wait for point cloud load to finish before applying datum shift".into());
        }
        let gcp_pts = (!self.gcp.points.is_empty()).then_some(self.gcp.points.as_slice());
        let report = apply_vertical_bias_to_cloud(
            &mut self.cloud,
            dz_shift,
            gcp_pts,
            self.gcp.search_radius,
            self.class_mask,
            self.gcp.tolerance,
        )
        .map_err(|e| e.to_string())?;
        self.recompute_gcp_residuals();
        self.refresh_lines();
        let msg = match (
            report.provenance.before_rmse_z,
            report.provenance.after_rmse_z,
        ) {
            (Some(b), Some(a)) => format!(
                "Applied ΔZ {:+.4} · GCP RMSE_Z {:.4} → {:.4} (saved in receipt.json)",
                dz_shift, b, a
            ),
            _ => format!(
                "Applied ΔZ {:+.4} datum shift (saved in receipt.json)",
                dz_shift
            ),
        };
        self.survey.align.status = msg.clone();
        self.survey.align.last_error = None;
        self.survey.align.last_report = Some(report.clone());
        self.status_msg = msg;
        Ok(report)
    }

    pub(crate) fn apply_helmert_from_csv_action(
        &mut self,
        csv_path: &Path,
        allow_scale: bool,
    ) -> Result<AlignmentReport, String> {
        if self.loading.is_some() {
            return Err("Wait for point cloud load to finish before running Helmert".into());
        }
        let pairs = parse_correspondences_csv(csv_path).map_err(|e| e.to_string())?;
        let sha = sha256_file(csv_path).ok();
        let report = align_cloud_helmert(
            &mut self.cloud,
            &pairs,
            allow_scale,
            Some(csv_path.display().to_string()),
            sha,
        )
        .map_err(|e| e.to_string())?;
        self.invalidate_after_cloud_geometry_change();
        let msg = format!(
            "Applied {} ({} control pts) · RMSE {:.4} → {:.4}",
            report.provenance.method,
            report.provenance.control_count,
            report.provenance.before_rmse,
            report.provenance.after_rmse
        );
        self.survey.align.status = msg.clone();
        self.survey.align.last_error = None;
        self.survey.align.last_report = Some(report.clone());
        self.status_msg = msg;
        Ok(report)
    }

    pub(crate) fn apply_icp_align_sync(
        &mut self,
        ref_path: &Path,
        params: IcpParams,
    ) -> Result<AlignmentReport, String> {
        if self.loading.is_some() {
            return Err("Wait for point cloud load to finish before running ICP".into());
        }
        let reference = PointCloud::from_las_path(ref_path).map_err(|e| e.to_string())?;
        let report = align_icp_point_to_plane(
            &mut self.cloud,
            &reference,
            &params,
            Some(ref_path.display().to_string()),
        )
        .map_err(|e| e.to_string())?;
        self.invalidate_after_cloud_geometry_change();
        let msg = format!(
            "ICP converged={} ({} iters, {} inliers) · RMSE {:.4} → {:.4}",
            report.converged,
            report.iterations,
            report.inlier_count,
            report.provenance.before_rmse,
            report.provenance.after_rmse
        );
        self.survey.align.status = msg.clone();
        self.survey.align.last_error = None;
        self.survey.align.last_report = Some(report.clone());
        self.status_msg = msg;
        Ok(report)
    }

    fn start_icp_align_bg(&mut self, ref_path: PathBuf) {
        if self.survey.align.icp_job_rx.is_some() {
            return;
        }
        let mut cloud_clone = self.cloud.clone();
        let params = self.survey.align.icp_params.clone();
        let (tx, rx) = mpsc::channel();
        self.survey.align.icp_job_rx = Some(rx);
        self.survey.align.last_error = None;
        self.survey.align.status =
            format!("Running point-to-plane ICP against {}…", ref_path.display());
        std::thread::spawn(move || {
            let res = PointCloud::from_las_path(&ref_path)
                .map_err(|e| e.to_string())
                .and_then(|reference| {
                    let report = align_icp_point_to_plane(
                        &mut cloud_clone,
                        &reference,
                        &params,
                        Some(ref_path.display().to_string()),
                    )
                    .map_err(|e| e.to_string())?;
                    Ok((cloud_clone, report))
                });
            let _ = tx.send(res);
        });
    }

    pub(crate) fn poll_align_bg(&mut self) {
        if let Some(Ok(opt)) = self
            .survey
            .align
            .pick_helmert_rx
            .as_ref()
            .map(|r| r.try_recv())
        {
            self.survey.align.pick_helmert_rx = None;
            if let Some(p) = opt {
                self.survey.align.helmert_csv = Some(p);
            }
        }
        if let Some(Ok(opt)) = self.survey.align.pick_ref_rx.as_ref().map(|r| r.try_recv()) {
            self.survey.align.pick_ref_rx = None;
            if let Some(p) = opt {
                self.survey.align.icp_ref_path = Some(p);
            }
        }
        if let Some(Ok(res)) = self.survey.align.icp_job_rx.as_ref().map(|r| r.try_recv()) {
            self.survey.align.icp_job_rx = None;
            match res {
                Ok((aligned, report)) => {
                    self.cloud = aligned;
                    self.invalidate_after_cloud_geometry_change();
                    let msg = format!(
                        "ICP converged={} ({} iters, {} inliers) · RMSE {:.4} → {:.4}",
                        report.converged,
                        report.iterations,
                        report.inlier_count,
                        report.provenance.before_rmse,
                        report.provenance.after_rmse
                    );
                    self.survey.align.status = msg.clone();
                    self.survey.align.last_error = None;
                    self.survey.align.last_report = Some(report);
                    self.status_msg = msg;
                }
                Err(e) => {
                    self.survey.align.last_error = Some(e);
                }
            }
        }
    }

    pub(crate) fn draw_align_window(&mut self, ctx: &egui::Context) {
        if !self.survey.align.show_window {
            return;
        }
        let mut open = self.survey.align.show_window;
        let mut apply_manual_dz = false;
        let mut apply_gcp_bias = None;
        let mut pick_helmert = false;
        let mut run_helmert = false;
        let mut pick_ref = false;
        let mut run_icp = false;

        egui::Window::new("Datum & 3D Registration (Helmert / ICP)")
            .order(theme::DIALOG_ORDER)
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .frame(theme::modal_frame())
            .default_width(430.0)
            .show(ctx, |ui| {
                ui.label(egui::RichText::new("1. Vertical Datum Shift (ΔZ)").strong());
                ui.horizontal(|ui| {
                    ui.label("Manual ΔZ:");
                    ui.add(
                        egui::DragValue::new(&mut self.survey.align.manual_dz)
                            .speed(0.01)
                            .fixed_decimals(4),
                    );
                    if ui.add(theme::pill_button("Apply ΔZ", false)).clicked() {
                        apply_manual_dz = true;
                    }
                    if let Some(r) = &self.gcp.report {
                        if r.summary.matched > 0 {
                            let corr = -r.summary.mean_dz;
                            if ui
                                .add(theme::accent_button(
                                    format!("GCP Bias ({:+.4})", corr),
                                    theme::ACCENT_CYAN,
                                    theme::INK_ON_CYAN,
                                ))
                                .clicked()
                            {
                                apply_gcp_bias = Some(corr);
                            }
                        }
                    }
                });

                ui.separator();
                ui.label(
                    egui::RichText::new("2. 3D Helmert / Rigid Control Registration").strong(),
                );
                ui.horizontal(|ui| {
                    if ui
                        .add(theme::pill_button("Pick Control CSV…", false))
                        .clicked()
                    {
                        pick_helmert = true;
                    }
                    if let Some(p) = &self.survey.align.helmert_csv {
                        ui.label(
                            egui::RichText::new(
                                p.file_name()
                                    .and_then(|s| s.to_str())
                                    .unwrap_or("control.csv"),
                            )
                            .small()
                            .monospace(),
                        );
                    }
                });
                ui.horizontal(|ui| {
                    ui.checkbox(&mut self.survey.align.allow_scale, "7-param (allow scale)");
                    if ui
                        .add_enabled(
                            self.survey.align.helmert_csv.is_some(),
                            theme::pill_button("Run Helmert", true),
                        )
                        .clicked()
                    {
                        run_helmert = true;
                    }
                    if ui
                        .add(theme::pill_button("Pick pairs on screen...", false))
                        .clicked()
                    {
                        self.survey.align.pair.show_window = true;
                        self.survey.align.pair.picking = true;
                    }
                });

                ui.separator();
                ui.label(egui::RichText::new("3. Point-to-Plane ICP Fine Alignment").strong());
                ui.horizontal(|ui| {
                    if ui
                        .add(theme::pill_button("Pick Reference LAZ…", false))
                        .clicked()
                    {
                        pick_ref = true;
                    }
                    if let Some(p) = &self.survey.align.icp_ref_path {
                        ui.label(
                            egui::RichText::new(
                                p.file_name().and_then(|s| s.to_str()).unwrap_or("ref.laz"),
                            )
                            .small()
                            .monospace(),
                        );
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Voxel:");
                    ui.add(
                        egui::DragValue::new(&mut self.survey.align.icp_params.voxel_size)
                            .range(0.05..=5.0)
                            .speed(0.05),
                    );
                    ui.label("Max dist:");
                    ui.add(
                        egui::DragValue::new(
                            &mut self.survey.align.icp_params.max_correspondence_dist,
                        )
                        .range(0.1..=20.0)
                        .speed(0.1),
                    );
                    ui.label("Iters:");
                    ui.add(
                        egui::DragValue::new(&mut self.survey.align.icp_params.max_iterations)
                            .range(1..=100),
                    );
                    if ui
                        .add_enabled(
                            self.survey.align.icp_ref_path.is_some()
                                && self.survey.align.icp_job_rx.is_none(),
                            theme::pill_button("Run ICP", true),
                        )
                        .clicked()
                    {
                        run_icp = true;
                    }
                });

                if let Some(prov) = &self.cloud.registration {
                    ui.add_space(6.0);
                    theme::card_frame(Some(theme::BORDER_SUBTLE))
                        .inner_margin(egui::Margin::symmetric(8, 6))
                        .show(ui, |ui| {
                            ui.label(
                                egui::RichText::new(format!(
                                    "Active: {} · RMSE {:.4} → {:.4} · scale {:.6}",
                                    prov.method,
                                    prov.before_rmse,
                                    prov.after_rmse,
                                    prov.transform.scale
                                ))
                                .small()
                                .monospace()
                                .color(theme::ACCENT_EMERALD),
                            );
                        });
                }

                if let Some(err) = &self.survey.align.last_error {
                    ui.add_space(4.0);
                    ui.label(egui::RichText::new(err).small().color(theme::ACCENT_ROSE));
                } else if !self.survey.align.status.is_empty() {
                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new(&self.survey.align.status)
                            .small()
                            .color(theme::TEXT_SECONDARY),
                    );
                }
            });

        self.survey.align.show_window = open;
        if let Some(corr) = apply_gcp_bias {
            if let Err(e) = self.apply_vertical_bias_action(corr) {
                self.survey.align.last_error = Some(e);
            }
        } else if apply_manual_dz {
            let dz = self.survey.align.manual_dz;
            if let Err(e) = self.apply_vertical_bias_action(dz) {
                self.survey.align.last_error = Some(e);
            }
        }
        if pick_helmert && self.survey.align.pick_helmert_rx.is_none() {
            let (tx, rx) = mpsc::channel();
            self.survey.align.pick_helmert_rx = Some(rx);
            std::thread::spawn(move || {
                let p = rfd::FileDialog::new()
                    .add_filter("CSV Correspondences", &["csv", "txt"])
                    .pick_file();
                let _ = tx.send(p);
            });
        }
        if run_helmert {
            if let Some(p) = self.survey.align.helmert_csv.clone() {
                if let Err(e) =
                    self.apply_helmert_from_csv_action(&p, self.survey.align.allow_scale)
                {
                    self.survey.align.last_error = Some(e);
                }
            }
        }
        if pick_ref && self.survey.align.pick_ref_rx.is_none() {
            let (tx, rx) = mpsc::channel();
            self.survey.align.pick_ref_rx = Some(rx);
            std::thread::spawn(move || {
                let p = rfd::FileDialog::new()
                    .add_filter("Point Cloud", &["las", "laz"])
                    .pick_file();
                let _ = tx.send(p);
            });
        }
        if run_icp {
            if let Some(p) = self.survey.align.icp_ref_path.clone() {
                self.start_icp_align_bg(p);
            }
        }
    }
}
