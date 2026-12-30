//! Ground Control Point (GCP) / Check-Shot residual window, async CSV import & report export,
//! and color-coded 3D check-shot pins.

use crate::theme;
use crate::viewport::gcp_pin_color;
use crate::PccApp;
use eframe::egui;
use pcc_core::{
    evaluate_gcps_with_tolerance, parse_gcp_csv, sha256_file, validate_gcp_params,
    write_gcp_report_csv, write_gcp_report_json, GcpCoordOrder, GcpPoint, GcpReport,
    DEFAULT_GCP_SEARCH_RADIUS, DEFAULT_GCP_TOLERANCE, GCP_DISCLAIMER, MAX_GCP_SEARCH_RADIUS,
    MIN_GCP_SEARCH_RADIUS,
};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};

pub(crate) const GCP_LOADING_BLOCK_MSG: &str =
    "Wait for point cloud load to finish before loading GCP check-shots";

pub(crate) struct GcpPanelState {
    pub(crate) show_window: bool,
    pub(crate) order: GcpCoordOrder,
    pub(crate) search_radius: f64,
    pub(crate) tolerance: f64,
    pub(crate) source_path: Option<PathBuf>,
    pub(crate) source_sha256: Option<String>,
    pub(crate) points: Vec<GcpPoint>,
    pub(crate) report: Option<GcpReport>,
    pub(crate) selected_idx: Option<usize>,
    pub(crate) status_msg: String,
    pub(crate) last_error: Option<String>,
    pub(crate) pick_csv_rx: Option<Receiver<Option<PathBuf>>>,
    pub(crate) save_csv_rx: Option<Receiver<Option<PathBuf>>>,
    pub(crate) save_json_rx: Option<Receiver<Option<PathBuf>>>,
}

impl Default for GcpPanelState {
    fn default() -> Self {
        Self {
            show_window: false,
            order: GcpCoordOrder::Auto,
            search_radius: DEFAULT_GCP_SEARCH_RADIUS,
            tolerance: DEFAULT_GCP_TOLERANCE,
            source_path: None,
            source_sha256: None,
            points: Vec::new(),
            report: None,
            selected_idx: None,
            status_msg: "Load a PNEZD / PENZD / header CSV to check vertical residuals.".into(),
            last_error: None,
            pick_csv_rx: None,
            save_csv_rx: None,
            save_json_rx: None,
        }
    }
}

impl GcpPanelState {
    pub(crate) fn has_bg_work(&self) -> bool {
        self.pick_csv_rx.is_some() || self.save_csv_rx.is_some() || self.save_json_rx.is_some()
    }

    pub(crate) fn reset_for_new_cloud(&mut self) {
        self.source_path = None;
        self.source_sha256 = None;
        self.points.clear();
        self.report = None;
        self.selected_idx = None;
        self.last_error = None;
        self.status_msg = "Load a PNEZD / PENZD / header CSV to check vertical residuals.".into();
    }
}

impl PccApp {
    pub(crate) fn load_gcp_from_path(
        &mut self,
        path: &Path,
        order: GcpCoordOrder,
        search_radius: f64,
        tolerance: f64,
    ) -> std::result::Result<GcpReport, String> {
        if self.loading.is_some() {
            return Err(GCP_LOADING_BLOCK_MSG.into());
        }
        validate_gcp_params(search_radius, tolerance).map_err(|e| e.to_string())?;
        let points = parse_gcp_csv(path, order).map_err(|e| e.to_string())?;
        let source_sha256 = sha256_file(path).map_err(|e| e.to_string())?;
        let mut report = evaluate_gcps_with_tolerance(
            &self.cloud,
            &points,
            search_radius,
            self.class_mask,
            tolerance,
        );
        report.set_source(
            Some(path.display().to_string()),
            Some(source_sha256.clone()),
            order,
        );

        self.gcp.source_path = Some(path.to_path_buf());
        self.gcp.source_sha256 = Some(source_sha256);
        self.gcp.order = order;
        self.gcp.search_radius = search_radius;
        self.gcp.tolerance = tolerance;
        self.gcp.points = points;
        self.gcp.selected_idx = (!report.residuals.is_empty()).then_some(0);
        self.gcp.last_error = None;
        self.gcp.status_msg = format!(
            "Loaded {} check-shots ({} matched, RMSE_Z {:.4}, NSSDA 95% {:.4})",
            report.summary.count,
            report.summary.matched,
            report.summary.rmse_z,
            report.summary.nssda_95_z
        );
        self.status_msg = self.gcp.status_msg.clone();
        self.gcp.report = Some(report.clone());
        Ok(report)
    }

    pub(crate) fn recompute_gcp_residuals(&mut self) {
        if self.loading.is_some() {
            return;
        }
        if self.gcp.points.is_empty() {
            self.gcp.report = None;
            return;
        }
        if let Err(err) = validate_gcp_params(self.gcp.search_radius, self.gcp.tolerance) {
            self.gcp.last_error = Some(err.to_string());
            return;
        }
        let mut report = evaluate_gcps_with_tolerance(
            &self.cloud,
            &self.gcp.points,
            self.gcp.search_radius,
            self.class_mask,
            self.gcp.tolerance,
        );
        report.set_source(
            self.gcp
                .source_path
                .as_ref()
                .map(|p| p.display().to_string()),
            self.gcp.source_sha256.clone(),
            self.gcp.order,
        );
        self.gcp.last_error = None;
        self.gcp.status_msg = format!(
            "Recomputed: {}/{} matched, RMSE_Z {:.4}, NSSDA 95% {:.4}",
            report.summary.matched,
            report.summary.count,
            report.summary.rmse_z,
            report.summary.nssda_95_z
        );
        self.gcp.report = Some(report);
    }

    /// Re-evaluate `within_tolerance` from cached `dz` residuals without rescanning the cloud.
    pub(crate) fn reclassify_gcp_tolerance(&mut self) {
        if self.gcp.report.is_none() {
            return;
        }
        if let Err(err) = validate_gcp_params(DEFAULT_GCP_SEARCH_RADIUS, self.gcp.tolerance) {
            self.gcp.last_error = Some(err.to_string());
            return;
        }
        let tol = self.gcp.tolerance;
        let Some(report) = &mut self.gcp.report else {
            return;
        };
        let mut within_tol = 0usize;
        for res in &mut report.residuals {
            res.within_tolerance = res.dz.map(|d| d.abs() <= tol);
            if res.within_tolerance == Some(true) {
                within_tol += 1;
            }
        }
        report.tolerance = tol;
        report.summary.tolerance = tol;
        report.summary.within_tolerance = within_tol;
        self.gcp.last_error = None;
        self.gcp.status_msg = format!(
            "Tolerance {:.3}: {}/{} within tolerance (RMSE_Z {:.4})",
            tol, within_tol, report.summary.matched, report.summary.rmse_z
        );
    }

    pub(crate) fn sync_gcp_class_mask(&mut self) {
        if self.gcp.points.is_empty() {
            return;
        }
        if self
            .gcp
            .report
            .as_ref()
            .is_some_and(|r| r.summary.class_mask != self.class_mask)
        {
            self.recompute_gcp_residuals();
        }
    }

    pub(crate) fn focus_gcp_point(&mut self, idx: usize) {
        let Some(report) = &self.gcp.report else {
            return;
        };
        let Some(res) = report.residuals.get(idx) else {
            return;
        };
        let o = self.cloud.origin_world;
        let local = [
            (res.easting - o.x) as f32,
            (res.northing - o.y) as f32,
            (res.cloud_z.unwrap_or(res.gcp_z) - o.z) as f32,
        ];
        self.gcp.selected_idx = Some(idx);
        self.camera.focus_on(local, 12.0);
        self.profile_center_x = local[0];
        self.sync_slice_to_profile();
    }

    pub(crate) fn open_gcp_csv_dialog_async(&mut self) {
        if self.loading.is_some() {
            self.gcp.last_error = Some(GCP_LOADING_BLOCK_MSG.into());
            self.status_msg = GCP_LOADING_BLOCK_MSG.into();
            return;
        }
        if self.gcp.pick_csv_rx.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.gcp.pick_csv_rx = Some(rx);
        self.gcp.status_msg = "Choose GCP check-shot CSV file…".into();
        std::thread::spawn(move || {
            let picked = rfd::FileDialog::new()
                .add_filter(
                    "GCP Check-Shot CSV (.csv, .txt)",
                    &["csv", "txt", "CSV", "TXT"],
                )
                .pick_file();
            if tx.send(picked).is_err() {
                // UI closed before dialog returned.
            }
        });
    }

    pub(crate) fn export_gcp_csv_dialog_async(&mut self) {
        if self.gcp.report.is_none() || self.gcp.save_csv_rx.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.gcp.save_csv_rx = Some(rx);
        std::thread::spawn(move || {
            let picked = rfd::FileDialog::new()
                .set_file_name("gcp_residuals.csv")
                .add_filter("CSV Report", &["csv"])
                .save_file();
            if tx.send(picked).is_err() {
                // UI closed before save dialog returned.
            }
        });
    }

    pub(crate) fn export_gcp_json_dialog_async(&mut self) {
        if self.gcp.report.is_none() || self.gcp.save_json_rx.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.gcp.save_json_rx = Some(rx);
        std::thread::spawn(move || {
            let picked = rfd::FileDialog::new()
                .set_file_name("gcp_residuals.json")
                .add_filter("JSON Report", &["json"])
                .save_file();
            if tx.send(picked).is_err() {
                // UI closed before save dialog returned.
            }
        });
    }

    pub(crate) fn poll_gcp_dialogs(&mut self) {
        if let Some(res) = self.gcp.pick_csv_rx.as_ref().map(|rx| rx.try_recv()) {
            match res {
                Ok(opt_path) => {
                    self.gcp.pick_csv_rx = None;
                    if let Some(path) = opt_path {
                        let order = self.gcp.order;
                        let r = self.gcp.search_radius;
                        let t = self.gcp.tolerance;
                        if let Err(err) = self.load_gcp_from_path(&path, order, r, t) {
                            self.gcp.last_error = Some(err.clone());
                            self.status_msg = format!("GCP load failed: {}", err);
                        }
                    } else {
                        self.gcp.status_msg = "GCP CSV import cancelled".into();
                    }
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.gcp.pick_csv_rx = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
        if let Some(res) = self.gcp.save_csv_rx.as_ref().map(|rx| rx.try_recv()) {
            match res {
                Ok(opt_path) => {
                    self.gcp.save_csv_rx = None;
                    if let Some(path) = opt_path {
                        if let Some(report) = &self.gcp.report {
                            match write_gcp_report_csv(report, &path) {
                                Ok(saved) => {
                                    self.gcp.last_error = None;
                                    self.gcp.status_msg =
                                        format!("Exported CSV to {}", saved.display());
                                    self.status_msg = self.gcp.status_msg.clone();
                                }
                                Err(e) => {
                                    self.gcp.last_error = Some(e.to_string());
                                    self.status_msg = format!("GCP CSV export failed: {}", e);
                                }
                            }
                        }
                    }
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.gcp.save_csv_rx = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
        if let Some(res) = self.gcp.save_json_rx.as_ref().map(|rx| rx.try_recv()) {
            match res {
                Ok(opt_path) => {
                    self.gcp.save_json_rx = None;
                    if let Some(path) = opt_path {
                        if let Some(report) = &self.gcp.report {
                            match write_gcp_report_json(report, &path) {
                                Ok(saved) => {
                                    self.gcp.last_error = None;
                                    self.gcp.status_msg =
                                        format!("Exported JSON to {}", saved.display());
                                    self.status_msg = self.gcp.status_msg.clone();
                                }
                                Err(e) => {
                                    self.gcp.last_error = Some(e.to_string());
                                    self.status_msg = format!("GCP JSON export failed: {}", e);
                                }
                            }
                        }
                    }
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.gcp.save_json_rx = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
    }

    pub(crate) fn draw_3d_gcp_pins(&mut self, ui: &mut egui::Ui, rect: egui::Rect) {
        let Some(report) = &self.gcp.report else {
            return;
        };
        if report.residuals.is_empty() {
            return;
        }
        let painter = ui.painter_at(rect);
        let origin = self.cloud.origin_world;
        let tol = report.tolerance;
        let selected = self.gcp.selected_idx;
        let mut clicked: Option<usize> = None;

        for (idx, res) in report.residuals.iter().enumerate() {
            let local = [
                (res.easting - origin.x) as f32,
                (res.northing - origin.y) as f32,
                (res.cloud_z.unwrap_or(res.gcp_z) - origin.z) as f32,
            ];
            let Some([sx, sy]) =
                self.camera
                    .project_to_viewport(local, rect.width(), rect.height())
            else {
                continue;
            };
            let sp = egui::pos2(rect.left() + sx, rect.top() + sy);
            if !rect.contains(sp) {
                continue;
            }
            let color = gcp_pin_color(res.dz, tol);
            let is_sel = selected == Some(idx);

            // Vertical stem + diamond pin head so check-shots read distinctly from circular QA pins.
            let top = egui::pos2(sp.x, sp.y - if is_sel { 20.0 } else { 15.0 });
            painter.line_segment([sp, top], egui::Stroke::new(1.8_f32, color));
            let r = if is_sel { 6.0 } else { 4.5 };
            let diamond = vec![
                egui::pos2(top.x, top.y - r),
                egui::pos2(top.x + r, top.y),
                egui::pos2(top.x, top.y + r),
                egui::pos2(top.x - r, top.y),
            ];
            painter.add(egui::Shape::convex_polygon(
                diamond,
                color,
                egui::Stroke::new(1.2_f32, theme::VOID_CANVAS),
            ));
            if is_sel {
                painter.circle_stroke(
                    top,
                    10.0,
                    egui::Stroke::new(1.8_f32, theme::ACCENT_CYAN_HOVER),
                );
            }

            let hit_rect = if is_sel || report.residuals.len() <= 24 {
                let dz_txt = match res.dz {
                    Some(d) => format!("{} ({:+.3})", res.id, d),
                    None => format!("{} (no pts)", res.id),
                };
                let galley = painter.layout_no_wrap(
                    dz_txt,
                    egui::FontId::proportional(11.0),
                    theme::TEXT_PRIMARY,
                );
                let tag_pos = egui::pos2(top.x + 9.0, top.y - galley.size().y * 0.5);
                let tag_rect = egui::Rect::from_min_size(
                    tag_pos - egui::vec2(5.0, 2.0),
                    galley.size() + egui::vec2(10.0, 4.0),
                );
                painter.rect_filled(tag_rect, 5.0, theme::GLASS_STRONG);
                painter.rect_stroke(
                    tag_rect,
                    5.0,
                    egui::Stroke::new(1.0_f32, color),
                    egui::StrokeKind::Inside,
                );
                painter.galley(tag_pos, galley, theme::TEXT_PRIMARY);
                tag_rect.union(egui::Rect::from_center_size(top, egui::vec2(20.0, 20.0)))
            } else {
                egui::Rect::from_center_size(top, egui::vec2(16.0, 16.0))
            };

            let resp = ui.interact(
                hit_rect,
                egui::Id::new(("gcp_pin", idx)),
                egui::Sense::click(),
            );
            if resp.clicked() {
                clicked = Some(idx);
            }
        }

        if let Some(idx) = clicked {
            self.focus_gcp_point(idx);
        }
    }

    pub(crate) fn draw_gcp_window(&mut self, ctx: &egui::Context) {
        if !self.gcp.show_window {
            return;
        }
        let mut close_requested = false;
        let mut open_csv = false;
        let mut clear_gcp = false;
        let mut recompute = false;
        let mut reclassify_tol = false;
        let mut export_csv = false;
        let mut export_json = false;
        let mut focus_idx: Option<usize> = None;

        egui::Window::new("GCP Check-Shots & Vertical Residuals")
            .order(theme::DIALOG_ORDER)
            .collapsible(false)
            .resizable(true)
            .default_width(640.0)
            .frame(theme::modal_frame())
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                if !ctx.wants_keyboard_input() && ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                    close_requested = true;
                }
                ui.set_min_width(580.0);

                ui.horizontal(|ui| {
                    if let Some(report) = &self.gcp.report {
                        let s = &report.summary;
                        let (badge, fg, bg) = if s.matched == 0 {
                            ("No Matches", theme::TEXT_MUTED, theme::CARD_SURFACE)
                        } else if s.within_tolerance == s.matched {
                            (
                                "Within Tolerance",
                                theme::ACCENT_EMERALD,
                                theme::EMERALD_TINT,
                            )
                        } else if s.max_abs_dz <= s.tolerance * 2.0 {
                            ("Review Amber", theme::ACCENT_AMBER, theme::AMBER_TINT)
                        } else {
                            ("Exceeds 2× Tol", theme::ACCENT_ROSE, theme::ROSE_SOLID)
                        };
                        theme::status_badge(ui, badge, fg, bg);
                    } else {
                        theme::status_badge(
                            ui,
                            "No CSV Loaded",
                            theme::TEXT_MUTED,
                            theme::CARD_SURFACE,
                        );
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("x").clicked() {
                            close_requested = true;
                        }
                    });
                });

                ui.add_space(4.0);

                // Import & parameter controls
                theme::card_frame(Some(theme::BORDER_SUBTLE))
                    .inner_margin(egui::Margin::symmetric(10, 8))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .add(theme::accent_button(
                                    "Import CSV…",
                                    theme::ACCENT_CYAN,
                                    theme::INK_ON_CYAN,
                                ))
                                .clicked()
                            {
                                open_csv = true;
                            }
                            egui::ComboBox::from_id_salt("gcp_order_combo")
                                .selected_text(match self.gcp.order {
                                    GcpCoordOrder::Auto => "Order: Auto",
                                    GcpCoordOrder::Pnezd => "Order: PNEZD",
                                    GcpCoordOrder::Penzd => "Order: PENZD",
                                })
                                .width(120.0)
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut self.gcp.order,
                                        GcpCoordOrder::Auto,
                                        "Auto (Header / PNEZD)",
                                    );
                                    ui.selectable_value(
                                        &mut self.gcp.order,
                                        GcpCoordOrder::Pnezd,
                                        "PNEZD (ID,N,E,Z,D)",
                                    );
                                    ui.selectable_value(
                                        &mut self.gcp.order,
                                        GcpCoordOrder::Penzd,
                                        "PENZD (ID,E,N,Z,D)",
                                    );
                                });
                            if !self.gcp.points.is_empty()
                                && ui.add(theme::pill_button("Clear", false)).clicked()
                            {
                                clear_gcp = true;
                            }
                        });
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                egui::RichText::new("Search Radius")
                                    .small()
                                    .color(theme::TEXT_SECONDARY),
                            );
                            let radius_resp = ui.add(
                                egui::DragValue::new(&mut self.gcp.search_radius)
                                    .range(MIN_GCP_SEARCH_RADIUS..=MAX_GCP_SEARCH_RADIUS)
                                    .speed(0.05)
                                    .fixed_decimals(2),
                            );
                            if (radius_resp.drag_stopped() || radius_resp.lost_focus())
                                && self.gcp.report.as_ref().is_none_or(|r| {
                                    (r.search_radius - self.gcp.search_radius).abs() > 1e-12
                                })
                            {
                                recompute = true;
                            }
                            ui.separator();
                            ui.label(
                                egui::RichText::new("Tolerance")
                                    .small()
                                    .color(theme::TEXT_SECONDARY),
                            );
                            let tol_resp = ui.add(
                                egui::DragValue::new(&mut self.gcp.tolerance)
                                    .range(0.005..=5.0)
                                    .speed(0.005)
                                    .fixed_decimals(3),
                            );
                            if tol_resp.changed() {
                                reclassify_tol = true;
                            }
                            if !self.gcp.points.is_empty()
                                && ui.add(theme::pill_button("Recompute", false)).clicked()
                            {
                                recompute = true;
                            }
                        });
                    });

                ui.add_space(6.0);

                if let Some(report) = &self.gcp.report {
                    let s = &report.summary;
                    theme::card_frame(Some(theme::BORDER_SUBTLE))
                        .inner_margin(egui::Margin::symmetric(10, 8))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing.x = 14.0;
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Matched: {}/{}",
                                        s.matched, s.count
                                    ))
                                    .small()
                                    .strong()
                                    .color(theme::TEXT_PRIMARY),
                                );
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Bias (mean ΔZ): {:+.4}",
                                        s.mean_dz
                                    ))
                                    .small()
                                    .color(theme::ACCENT_CYAN),
                                );
                                ui.label(
                                    egui::RichText::new(format!("Std ΔZ: {:.4}", s.std_dz))
                                        .small()
                                        .color(theme::TEXT_SECONDARY),
                                );
                                ui.label(
                                    egui::RichText::new(format!("RMSE_Z: {:.4}", s.rmse_z))
                                        .small()
                                        .strong()
                                        .color(theme::TEXT_PRIMARY),
                                );
                                ui.label(
                                    egui::RichText::new(format!("NSSDA 95%: {:.4}", s.nssda_95_z))
                                        .small()
                                        .strong()
                                        .color(theme::ACCENT_EMERALD),
                                );
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Within tol: {}/{}",
                                        s.within_tolerance, s.matched
                                    ))
                                    .small()
                                    .color(theme::TEXT_SECONDARY),
                                );
                            });
                        });

                    ui.add_space(6.0);

                    egui::ScrollArea::vertical()
                        .id_salt("gcp_residuals_scroll")
                        .max_height(240.0)
                        .show(ui, |ui| {
                            egui::Grid::new("gcp_residuals_grid")
                                .striped(true)
                                .spacing([10.0, 4.0])
                                .show(ui, |ui| {
                                    for hdr in [
                                        "ID", "Easting", "Northing", "GCP Z", "Cloud Z", "ΔZ",
                                        "Pts",
                                    ] {
                                        ui.label(
                                            egui::RichText::new(hdr)
                                                .small()
                                                .strong()
                                                .color(theme::TEXT_SECONDARY),
                                        );
                                    }
                                    ui.end_row();
                                    for (idx, res) in report.residuals.iter().enumerate() {
                                        let is_sel = self.gcp.selected_idx == Some(idx);
                                        let col = gcp_pin_color(res.dz, report.tolerance);
                                        if ui.selectable_label(is_sel, &res.id).clicked() {
                                            focus_idx = Some(idx);
                                        }
                                        ui.label(
                                            egui::RichText::new(format!("{:.3}", res.easting))
                                                .small()
                                                .monospace(),
                                        );
                                        ui.label(
                                            egui::RichText::new(format!("{:.3}", res.northing))
                                                .small()
                                                .monospace(),
                                        );
                                        ui.label(
                                            egui::RichText::new(format!("{:.3}", res.gcp_z))
                                                .small()
                                                .monospace(),
                                        );
                                        ui.label(
                                            egui::RichText::new(
                                                res.cloud_z
                                                    .map(|z| format!("{:.3}", z))
                                                    .unwrap_or_else(|| "—".into()),
                                            )
                                            .small()
                                            .monospace(),
                                        );
                                        ui.label(
                                            egui::RichText::new(
                                                res.dz
                                                    .map(|d| format!("{:+.4}", d))
                                                    .unwrap_or_else(|| "—".into()),
                                            )
                                            .small()
                                            .strong()
                                            .monospace()
                                            .color(col),
                                        );
                                        ui.label(
                                            egui::RichText::new(format!("{}", res.sample_count))
                                                .small()
                                                .color(theme::TEXT_MUTED),
                                        );
                                        ui.end_row();
                                    }
                                });
                        });

                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        self.draw_gcp_align_actions(ui);
                        if ui
                            .add(theme::pill_button("Export Residual CSV…", false))
                            .clicked()
                        {
                            export_csv = true;
                        }
                        if ui
                            .add(theme::pill_button("Export Residual JSON…", false))
                            .clicked()
                        {
                            export_json = true;
                        }
                        ui.label(
                            egui::RichText::new("Click any row to fly camera to check-shot")
                                .small()
                                .color(theme::TEXT_MUTED),
                        );
                    });
                }

                ui.add_space(4.0);
                if let Some(err) = &self.gcp.last_error {
                    ui.label(egui::RichText::new(err).small().color(theme::ACCENT_ROSE));
                } else {
                    ui.label(
                        egui::RichText::new(&self.gcp.status_msg)
                            .small()
                            .color(theme::TEXT_SECONDARY),
                    );
                }
                ui.label(
                    egui::RichText::new(GCP_DISCLAIMER)
                        .small()
                        .italics()
                        .color(theme::TEXT_MUTED),
                );
            });

        if close_requested {
            self.gcp.show_window = false;
        }
        if open_csv {
            self.open_gcp_csv_dialog_async();
        }
        if clear_gcp {
            self.gcp.reset_for_new_cloud();
        }
        if recompute {
            self.recompute_gcp_residuals();
        } else if reclassify_tol {
            self.reclassify_gcp_tolerance();
        }
        if let Some(idx) = focus_idx {
            self.focus_gcp_point(idx);
        }
        if export_csv {
            self.export_gcp_csv_dialog_async();
        }
        if export_json {
            self.export_gcp_json_dialog_async();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;
    use serde_json::json;

    #[test]
    fn toggling_class_mask_recomputes_gcp_summary_and_records_mask_and_radius() {
        let mut app = test_app(false);
        let first_pt = app.cloud.points.first().copied().unwrap();
        let cls = first_pt.classification().min(31);
        let o = app.cloud.origin_world;
        let dir = std::env::temp_dir().join(format!("pcc_gcp_mask_sync_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let csv_path = dir.join("pts.csv");
        std::fs::write(
            &csv_path,
            format!(
                "id,easting,northing,z,desc\nP1,{:.6},{:.6},{:.6},Test\n",
                o.x + first_pt.pos[0] as f64,
                o.y + first_pt.pos[1] as f64,
                o.z + first_pt.pos[2] as f64,
            ),
        )
        .unwrap();

        let report = app
            .load_gcp_from_path(&csv_path, GcpCoordOrder::Auto, 0.75, 0.05)
            .unwrap();
        assert_eq!(report.summary.class_mask, u32::MAX);
        assert!((report.summary.search_radius - 0.75).abs() < 1e-9);
        assert_eq!(report.summary.matched, 1);

        // Hide the point's class via RPC (`pcc.ui`) and verify summary auto-updates.
        let bit = 1u32 << (cls as u32);
        let resp = app
            .handle_control_rpc(json!(1), "pcc.ui", &json!({ "toggle_class_bits": bit }))
            .unwrap();
        assert!(resp["error"].is_null(), "unexpected error: {resp}");
        let expected_mask = u32::MAX ^ bit;
        assert_eq!(app.class_mask, expected_mask);
        let updated = app.gcp.report.as_ref().unwrap();
        assert_eq!(updated.summary.class_mask, expected_mask);
        assert!((updated.summary.search_radius - 0.75).abs() < 1e-9);

        // Solo an empty/unused class (31) -> matched drops to 0 and records mask = 1<<31.
        let resp2 = app
            .handle_control_rpc(
                json!(2),
                "pcc.ui",
                &json!({ "solo_class_bits": 1u32 << 31 }),
            )
            .unwrap();
        assert!(resp2["error"].is_null(), "unexpected error: {resp2}");
        let hidden = app.gcp.report.as_ref().unwrap();
        assert_eq!(hidden.summary.class_mask, 1u32 << 31);
        assert_eq!(hidden.summary.matched, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reclassify_gcp_tolerance_updates_flags_without_rescanning_cloud() {
        let mut app = test_app(false);
        let first_pt = app.cloud.points.first().copied().unwrap();
        let o = app.cloud.origin_world;
        let dir = std::env::temp_dir().join(format!("pcc_gcp_tol_fast_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let csv_path = dir.join("pts.csv");
        // Offset GCP Z by 0.25 from the point so |dz| is nonzero and flips across tolerance changes.
        std::fs::write(
            &csv_path,
            format!(
                "id,easting,northing,z,desc\nP1,{:.6},{:.6},{:.6},Test\n",
                o.x + first_pt.pos[0] as f64,
                o.y + first_pt.pos[1] as f64,
                o.z + first_pt.pos[2] as f64 - 0.25,
            ),
        )
        .unwrap();

        let report = app
            .load_gcp_from_path(&csv_path, GcpCoordOrder::Auto, 0.5, 0.05)
            .unwrap();
        assert_eq!(report.summary.matched, 1);
        assert_eq!(report.summary.within_tolerance, 0);
        assert_eq!(report.residuals[0].within_tolerance, Some(false));
        assert_eq!(
            report.summary.source_file.as_deref(),
            Some(csv_path.to_string_lossy().as_ref())
        );
        assert_eq!(
            report.summary.source_sha256.as_ref().map(String::len),
            Some(64)
        );
        assert_eq!(report.summary.coord_order.as_deref(), Some("auto"));

        let orig_cloud_z = report.residuals[0].cloud_z;
        let orig_dz = report.residuals[0].dz;
        let orig_samples = report.residuals[0].sample_count;
        let orig_sha = report.summary.source_sha256.clone();

        // Clear the cloud to prove reclassify_gcp_tolerance never rescans cloud points.
        app.cloud.points = std::sync::Arc::new(Vec::new());
        app.gcp.tolerance = 1.0;
        app.reclassify_gcp_tolerance();

        let updated = app.gcp.report.as_ref().unwrap();
        assert_eq!(updated.summary.within_tolerance, 1);
        assert_eq!(updated.residuals[0].within_tolerance, Some(true));
        assert_eq!(updated.residuals[0].cloud_z, orig_cloud_z);
        assert_eq!(updated.residuals[0].dz, orig_dz);
        assert_eq!(updated.residuals[0].sample_count, orig_samples);
        assert!((updated.tolerance - 1.0).abs() < 1e-9);
        assert!((updated.summary.tolerance - 1.0).abs() < 1e-9);
        assert_eq!(updated.summary.source_sha256, orig_sha);

        // Tightening tolerance flips it back to false without touching cloud_z / sample_count.
        app.gcp.tolerance = 0.01;
        app.reclassify_gcp_tolerance();
        let tightened = app.gcp.report.as_ref().unwrap();
        assert_eq!(tightened.summary.within_tolerance, 0);
        assert_eq!(tightened.residuals[0].within_tolerance, Some(false));
        assert_eq!(tightened.residuals[0].cloud_z, orig_cloud_z);
        assert_eq!(tightened.residuals[0].sample_count, orig_samples);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
