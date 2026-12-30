//! Pure-Rust GeoTIFF 1.1 raster export modal (`DSM`, `DTM`, `CHM`, `Hillshade`, `Ortho RGB/Intensity`).

use crate::theme;
use crate::PccApp;
use eframe::egui;
use pcc_core::{export_geotiff_raster, RasterParams, RasterProduct, RasterSummary};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};

#[derive(Default)]
pub(crate) struct RasterPanelState {
    pub(crate) show_window: bool,
    pub(crate) params: RasterParams,
    pub(crate) use_slice: bool,
    pub(crate) status: String,
    pub(crate) last_error: Option<String>,
    save_tif_rx: Option<Receiver<Option<PathBuf>>>,
    export_job_rx: Option<Receiver<Result<RasterSummary, String>>>,
}

impl RasterPanelState {
    pub(crate) fn has_bg_work(&self) -> bool {
        self.save_tif_rx.is_some() || self.export_job_rx.is_some()
    }
}

impl PccApp {
    pub(crate) fn poll_raster_bg(&mut self) {
        if let Some(Ok(opt)) = self
            .survey
            .raster
            .save_tif_rx
            .as_ref()
            .map(|r| r.try_recv())
        {
            self.survey.raster.save_tif_rx = None;
            if let Some(out_path) = opt {
                let cloud = self.cloud_with_original_rgba();
                let mut params = self.survey.raster.params.clone();
                params.class_mask &= self.class_mask;
                let slice = (self.survey.raster.use_slice && self.slice.enabled)
                    .then_some((self.slice.min, self.slice.max));
                let (tx, rx) = mpsc::channel();
                self.survey.raster.export_job_rx = Some(rx);
                self.survey.raster.status =
                    format!("Exporting {} GeoTIFF…", params.product.as_str());
                std::thread::spawn(move || {
                    let res = export_geotiff_raster(&cloud, &params, slice, &out_path)
                        .map_err(|e| e.to_string());
                    let _ = tx.send(res);
                });
            }
        }
        if let Some(Ok(res)) = self
            .survey
            .raster
            .export_job_rx
            .as_ref()
            .map(|r| r.try_recv())
        {
            self.survey.raster.export_job_rx = None;
            match res {
                Ok(sum) => {
                    let msg = format!(
                        "Exported {} ({}x{} px) + .tfw + receipt: {}",
                        sum.product, sum.width, sum.height, sum.tif_path
                    );
                    self.survey.raster.status = msg.clone();
                    self.survey.raster.last_error = None;
                    self.status_msg = msg;
                }
                Err(e) => {
                    self.survey.raster.last_error = Some(e);
                }
            }
        }
    }

    pub(crate) fn draw_raster_window(&mut self, ctx: &egui::Context) {
        if !self.survey.raster.show_window {
            return;
        }
        let mut open = self.survey.raster.show_window;
        let mut trigger_save = false;

        egui::Window::new("Export GeoTIFF Raster (.tif + .tfw)")
            .order(theme::DIALOG_ORDER)
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .frame(theme::modal_frame())
            .default_width(390.0)
            .show(ctx, |ui| {
                ui.label(
                    egui::RichText::new("Pure-Rust GeoTIFF 1.1 with GeoKeys, EPSG, NODATA (-9999), Deflate compression, ESRI .tfw worldfile, and receipt.json.")
                        .small()
                        .color(theme::TEXT_SECONDARY),
                );
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    for (prod, lbl) in [
                        (RasterProduct::Dsm, "DSM"),
                        (RasterProduct::Dtm, "DTM"),
                        (RasterProduct::Chm, "CHM"),
                        (RasterProduct::Hillshade, "Hillshade"),
                        (RasterProduct::OrthoRgb, "Ortho RGB"),
                        (RasterProduct::OrthoIntensity, "Intensity"),
                    ] {
                        ui.selectable_value(&mut self.survey.raster.params.product, prod, lbl);
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Cell size:");
                    ui.add(egui::DragValue::new(&mut self.survey.raster.params.cell_size).range(0.05..=20.0).speed(0.05));
                    ui.checkbox(&mut self.survey.raster.params.deflate, "Deflate");
                    ui.checkbox(&mut self.survey.raster.params.fill_dtm_gaps, "Fill gaps");
                });
                ui.checkbox(&mut self.survey.raster.use_slice, "Restrict to active 3D slice box");

                ui.add_space(6.0);
                let busy = self.survey.raster.has_bg_work();
                if ui
                    .add_enabled(
                        !busy,
                        theme::accent_button("Save GeoTIFF (.tif + .tfw)…", theme::ACCENT_CYAN, theme::INK_ON_CYAN),
                    )
                    .clicked()
                {
                    trigger_save = true;
                }
                if let Some(err) = &self.survey.raster.last_error {
                    ui.add_space(4.0);
                    ui.label(egui::RichText::new(err).small().color(theme::ACCENT_ROSE));
                } else if !self.survey.raster.status.is_empty() {
                    ui.add_space(4.0);
                    ui.label(egui::RichText::new(&self.survey.raster.status).small().color(theme::ACCENT_EMERALD));
                }
            });

        self.survey.raster.show_window = open;
        if trigger_save && self.survey.raster.save_tif_rx.is_none() {
            let fname = format!("pcc_{}.tif", self.survey.raster.params.product.as_str());
            let (tx, rx) = mpsc::channel();
            self.survey.raster.save_tif_rx = Some(rx);
            std::thread::spawn(move || {
                let p = rfd::FileDialog::new()
                    .set_file_name(&fname)
                    .add_filter("GeoTIFF Raster", &["tif", "tiff"])
                    .save_file();
                let _ = tx.send(p);
            });
        }
    }
}
