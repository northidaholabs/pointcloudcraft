use crate::theme;
use crate::PccApp;
use eframe::egui;
use pcc_core::{
    build_bare_earth_surface, validate_surface_output_path, write_contours_dxf, write_landxml_1_2,
    BareEarthSurface, SurfaceParams, SURFACE_DISCLAIMER,
};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};

pub(crate) struct SurfaceState {
    pub(crate) show_window: bool,
    pub(crate) cell_size: f64,
    pub(crate) contour_interval: f64,
    pub(crate) major_every: usize,
    pub(crate) ground_only: bool,
    pub(crate) show_overlay: bool,
    pub(crate) surface: Option<BareEarthSurface>,
    pub(crate) status: String,
    pub(crate) save_landxml_rx: Option<Receiver<Option<PathBuf>>>,
    pub(crate) save_dxf_rx: Option<Receiver<Option<PathBuf>>>,
}

impl Default for SurfaceState {
    fn default() -> Self {
        Self {
            show_window: false,
            cell_size: 1.0,
            contour_interval: 0.5,
            major_every: 5,
            ground_only: false,
            show_overlay: false,
            surface: None,
            status: String::new(),
            save_landxml_rx: None,
            save_dxf_rx: None,
        }
    }
}

impl SurfaceState {
    pub(crate) fn reset_for_new_cloud(&mut self) {
        self.surface = None;
        self.show_overlay = false;
        self.status.clear();
        self.save_landxml_rx = None;
        self.save_dxf_rx = None;
    }

    pub(crate) fn has_bg_work(&self) -> bool {
        self.save_landxml_rx.is_some() || self.save_dxf_rx.is_some()
    }
}

impl PccApp {
    pub(crate) fn with_surface_contours(
        &self,
        base: std::sync::Arc<[pcc_render::LineVertexGpu]>,
    ) -> std::sync::Arc<[pcc_render::LineVertexGpu]> {
        crate::viewport::append_contour_overlay_lines(
            base,
            &self.cloud,
            self.surface.surface.as_ref(),
            self.surface.show_overlay,
        )
    }

    pub(crate) fn compute_surface(
        &self,
        params: &SurfaceParams,
        use_slice: bool,
    ) -> pcc_core::Result<BareEarthSurface> {
        let mut effective = params.clone();
        effective.class_mask &= self.class_mask;
        let slice_bounds =
            (use_slice && self.slice.enabled).then_some((self.slice.min, self.slice.max));
        build_bare_earth_surface(&self.cloud, &effective, slice_bounds)
    }

    pub(crate) fn commit_built_surface(&mut self, built: BareEarthSurface, show_overlay: bool) {
        let summary = built.summary();
        self.surface.surface = Some(built);
        self.surface.show_overlay = show_overlay;
        self.surface.status = format!(
            "TIN: {} nodes, {} faces · {} contours ({} major, {} minor) · Z {:.2}..{:.2}",
            summary.node_count,
            summary.face_count,
            summary.contour_count,
            summary.major_contour_count,
            summary.minor_contour_count,
            summary.z_min,
            summary.z_max
        );
        self.status_msg = format!(
            "Built bare-earth surface ({} faces, {} contours)",
            summary.face_count, summary.contour_count
        );
        self.refresh_lines();
    }

    pub(crate) fn build_surface_with_params(
        &mut self,
        params: &SurfaceParams,
        use_slice: bool,
        show_overlay: bool,
    ) -> pcc_core::Result<BareEarthSurface> {
        let built = self.compute_surface(params, use_slice)?;
        self.commit_built_surface(built.clone(), show_overlay);
        Ok(built)
    }

    pub(crate) fn poll_surface_dialogs(&mut self) {
        match self
            .surface
            .save_landxml_rx
            .as_ref()
            .map(|rx| rx.try_recv())
        {
            Some(Ok(opt_path)) => {
                self.surface.save_landxml_rx = None;
                if let Some(raw_path) = opt_path {
                    let res = (|| -> Result<PathBuf, String> {
                        let out = validate_surface_output_path(&raw_path.to_string_lossy(), "xml")
                            .map_err(|e| e.to_string())?;
                        let surf = self.surface.surface.as_ref().ok_or_else(|| {
                            "Build a surface before exporting LandXML".to_string()
                        })?;
                        write_landxml_1_2(surf, &self.cloud.crs, &out)
                            .map_err(|e| e.to_string())?;
                        Ok(out)
                    })();
                    match res {
                        Ok(out) => {
                            let msg = format!("Exported LandXML 1.2 to {}", out.display());
                            self.surface.status = msg.clone();
                            self.status_msg = msg;
                        }
                        Err(e) => {
                            let msg = format!("LandXML export failed: {}", e);
                            self.surface.status = msg.clone();
                            self.status_msg = msg;
                        }
                    }
                } else {
                    self.surface.status = "LandXML export cancelled".into();
                }
            }
            Some(Err(mpsc::TryRecvError::Disconnected)) => {
                self.surface.save_landxml_rx = None;
                self.surface.status = "LandXML save dialog closed unexpectedly".into();
            }
            _ => {}
        }

        match self.surface.save_dxf_rx.as_ref().map(|rx| rx.try_recv()) {
            Some(Ok(opt_path)) => {
                self.surface.save_dxf_rx = None;
                if let Some(raw_path) = opt_path {
                    let res = (|| -> Result<PathBuf, String> {
                        let out = validate_surface_output_path(&raw_path.to_string_lossy(), "dxf")
                            .map_err(|e| e.to_string())?;
                        let surf = self.surface.surface.as_ref().ok_or_else(|| {
                            "Build a surface before exporting contours DXF".to_string()
                        })?;
                        write_contours_dxf(surf, &out).map_err(|e| e.to_string())?;
                        Ok(out)
                    })();
                    match res {
                        Ok(out) => {
                            let msg = format!("Exported contours DXF to {}", out.display());
                            self.surface.status = msg.clone();
                            self.status_msg = msg;
                        }
                        Err(e) => {
                            let msg = format!("Contours DXF export failed: {}", e);
                            self.surface.status = msg.clone();
                            self.status_msg = msg;
                        }
                    }
                } else {
                    self.surface.status = "Contours DXF export cancelled".into();
                }
            }
            Some(Err(mpsc::TryRecvError::Disconnected)) => {
                self.surface.save_dxf_rx = None;
                self.surface.status = "Contours DXF save dialog closed unexpectedly".into();
            }
            _ => {}
        }
    }

    fn open_landxml_save_dialog(&mut self) {
        if self.surface.surface.is_none() {
            self.surface.status = "Build a surface before exporting LandXML".into();
            return;
        }
        if self.surface.save_landxml_rx.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.surface.save_landxml_rx = Some(rx);
        std::thread::spawn(move || {
            let out = rfd::FileDialog::new()
                .set_file_name("pcc_dtm_surface.xml")
                .add_filter("LandXML 1.2", &["xml"])
                .save_file();
            if tx.send(out).is_err() {
                // UI closed before dialog returned.
            }
        });
    }

    fn open_contours_dxf_save_dialog(&mut self) {
        if self.surface.surface.is_none() {
            self.surface.status = "Build a surface before exporting contours DXF".into();
            return;
        }
        if self.surface.save_dxf_rx.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.surface.save_dxf_rx = Some(rx);
        std::thread::spawn(move || {
            let out = rfd::FileDialog::new()
                .set_file_name("pcc_contours.dxf")
                .add_filter("AutoCAD 3D DXF", &["dxf"])
                .save_file();
            if tx.send(out).is_err() {
                // UI closed before dialog returned.
            }
        });
    }

    pub(crate) fn draw_surface_window(&mut self, ctx: &egui::Context) {
        self.poll_surface_dialogs();
        if !self.surface.show_window {
            return;
        }
        let mut open = self.surface.show_window;
        let mut trigger_build = false;
        let mut trigger_landxml = false;
        let mut trigger_dxf = false;
        let mut overlay_changed = false;

        egui::Window::new("DTM Surface & Contours (LandXML 1.2)")
            .order(theme::DIALOG_ORDER)
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .frame(theme::modal_frame())
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                if ui.input(|i| i.key_pressed(egui::Key::Escape)) && !ctx.wants_keyboard_input() {
                    self.surface.show_window = false;
                }
                ui.set_min_width(420.0);

                ui.label(
                    egui::RichText::new(
                        "Build a bare-earth favor-low-points TIN grid and triangle-exact contours in full f64 world coordinates.",
                    )
                    .small()
                    .color(theme::TEXT_SECONDARY),
                );
                ui.add_space(6.0);

                egui::Grid::new("pcc_surface_params_grid")
                    .num_columns(2)
                    .spacing([12.0, 6.0])
                    .show(ui, |ui| {
                        ui.label("Cell size:");
                        ui.add(
                            egui::DragValue::new(&mut self.surface.cell_size)
                                .range(0.05..=500.0)
                                .speed(0.1)
                                .fixed_decimals(2),
                        );
                        ui.end_row();

                        ui.label("Contour interval:");
                        ui.add(
                            egui::DragValue::new(&mut self.surface.contour_interval)
                                .range(0.01..=500.0)
                                .speed(0.05)
                                .fixed_decimals(2),
                        );
                        ui.end_row();

                        ui.label("Major every N:");
                        ui.add(egui::DragValue::new(&mut self.surface.major_every).range(1..=20));
                        ui.end_row();
                    });

                ui.add_space(4.0);
                ui.checkbox(
                    &mut self.surface.ground_only,
                    "Ground points only (ASPRS class 2)",
                );
                if ui
                    .checkbox(&mut self.surface.show_overlay, "Show 3D contour overlay")
                    .changed()
                {
                    overlay_changed = true;
                }

                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui
                        .add(theme::accent_button(
                            "Build Surface",
                            theme::ACCENT_CYAN,
                            theme::INK_ON_CYAN,
                        ))
                        .clicked()
                    {
                        trigger_build = true;
                    }
                    let has_surface = self.surface.surface.is_some();
                    if ui
                        .add_enabled(has_surface, theme::pill_button("Export LandXML (.xml)", false))
                        .clicked()
                    {
                        trigger_landxml = true;
                    }
                    if ui
                        .add_enabled(has_surface, theme::pill_button("Export Contours (.dxf)", false))
                        .clicked()
                    {
                        trigger_dxf = true;
                    }
                });

                if !self.surface.status.is_empty() {
                    ui.add_space(6.0);
                    ui.label(
                        egui::RichText::new(&self.surface.status)
                            .small()
                            .color(theme::TEXT_SECONDARY),
                    );
                }

                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new(SURFACE_DISCLAIMER)
                        .small()
                        .color(theme::TEXT_MUTED),
                );
            });

        self.surface.show_window = open && self.surface.show_window;
        if overlay_changed {
            self.refresh_lines();
        }
        if trigger_build {
            let params = SurfaceParams {
                cell_size: self.surface.cell_size,
                low_percentile: 0.10,
                ground_classes: if self.surface.ground_only {
                    vec![2]
                } else {
                    Vec::new()
                },
                class_mask: self.class_mask,
                contour_interval: self.surface.contour_interval,
                major_every: self.surface.major_every,
            };
            if let Err(e) = self.build_surface_with_params(&params, true, true) {
                let msg = format!("Surface build failed: {}", e);
                self.surface.status = msg.clone();
                self.status_msg = msg;
            }
        }
        if trigger_landxml {
            self.open_landxml_save_dialog();
        }
        if trigger_dxf {
            self.open_contours_dxf_save_dialog();
        }
    }
}
