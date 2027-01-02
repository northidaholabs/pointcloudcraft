//! Earthwork volumetrics modal (Cut / Fill / Net, 2D & 3D areas, live heat-map overlay, CSV/JSON/DXF export).

use crate::theme;
use crate::PccApp;
use eframe::egui;
use pcc_core::{
    compute_earthwork_volume, parse_landxml_surface, write_volume_boundary_dxf,
    write_volume_report_csv, write_volume_report_json, PointCloud, VolumeBaseMode, VolumeParams,
    VolumeResult,
};
use pcc_render::LineVertexGpu;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum UiVolumeBaseMode {
    #[default]
    BestFitPlane,
    FixedDatum,
    LoadedDtm,
    ReferenceFile,
}

pub(crate) struct VolumePanelState {
    pub(crate) show_window: bool,
    pub(crate) params: VolumeParams,
    pub(crate) base_mode: UiVolumeBaseMode,
    pub(crate) fixed_datum_z: f64,
    pub(crate) selected_poly_idx: usize,
    pub(crate) show_heatmap: bool,
    pub(crate) ref_path: Option<PathBuf>,
    pub(crate) result: Option<VolumeResult>,
    pub(crate) status: String,
    pub(crate) last_error: Option<String>,
    pick_ref_rx: Option<Receiver<Option<PathBuf>>>,
    save_csv_rx: Option<Receiver<Option<PathBuf>>>,
    save_json_rx: Option<Receiver<Option<PathBuf>>>,
    save_dxf_rx: Option<Receiver<Option<PathBuf>>>,
}

impl Default for VolumePanelState {
    fn default() -> Self {
        Self {
            show_window: false,
            params: VolumeParams::default(),
            base_mode: UiVolumeBaseMode::BestFitPlane,
            fixed_datum_z: 0.0,
            selected_poly_idx: 0,
            show_heatmap: true,
            ref_path: None,
            result: None,
            status: String::new(),
            last_error: None,
            pick_ref_rx: None,
            save_csv_rx: None,
            save_json_rx: None,
            save_dxf_rx: None,
        }
    }
}

impl VolumePanelState {
    pub(crate) fn has_bg_work(&self) -> bool {
        self.pick_ref_rx.is_some()
            || self.save_csv_rx.is_some()
            || self.save_json_rx.is_some()
            || self.save_dxf_rx.is_some()
    }

    pub(crate) fn reset_for_new_cloud(&mut self) {
        self.result = None;
        self.status.clear();
        self.last_error = None;
    }
}

pub(crate) fn append_volume_heatmap_lines(
    base: Arc<[LineVertexGpu]>,
    cloud: &PointCloud,
    result: Option<&VolumeResult>,
    enabled: bool,
) -> Arc<[LineVertexGpu]> {
    if !enabled {
        return base;
    }
    let Some(res) = result else {
        return base;
    };
    if res.cells.is_empty() {
        return base;
    }
    let o = cloud.origin_world;
    let max_abs = res
        .cells
        .iter()
        .map(|c| c.dz.abs())
        .fold(0.05_f64, f64::max);
    let stride = (res.cells.len() / 2_500).max(1);
    let mut verts = Vec::with_capacity(
        base.len() + (res.cells.len() / stride + 1) * 2 + res.polygon_xy.len() * 2,
    );
    verts.extend_from_slice(&base);

    // Closed boundary ring in crisp amber-gold
    let z_ring = (res.cells[0].base_z - o.z) as f32 + 0.05;
    for i in 0..res.polygon_xy.len() {
        let a = res.polygon_xy[i];
        let b = res.polygon_xy[(i + 1) % res.polygon_xy.len()];
        let col = [1.0, 0.78, 0.16, 1.0];
        verts.push(LineVertexGpu {
            pos: [(a[0] - o.x) as f32, (a[1] - o.y) as f32, z_ring],
            color: col,
        });
        verts.push(LineVertexGpu {
            pos: [(b[0] - o.x) as f32, (b[1] - o.y) as f32, z_ring],
            color: col,
        });
    }

    // Vertical cut (blue) / fill (red-orange) prisms at cell centers
    for c in res.cells.iter().step_by(stride) {
        let lx = (c.world_x - o.x) as f32;
        let ly = (c.world_y - o.y) as f32;
        let z0 = (c.base_z - o.z) as f32;
        let z1 = (c.surface_z - o.z) as f32;
        let frac = (c.dz.abs() / max_abs).clamp(0.15, 1.0) as f32;
        let col = if c.dz >= 0.0 {
            [0.95, 0.36 * (1.0 - frac * 0.5), 0.18, 0.9]
        } else {
            [0.14, 0.58 * (1.0 - frac * 0.4), 0.96, 0.9]
        };
        verts.push(LineVertexGpu {
            pos: [lx, ly, z0],
            color: col,
        });
        verts.push(LineVertexGpu {
            pos: [lx, ly, z1],
            color: col,
        });
    }
    Arc::from(verts)
}

impl PccApp {
    pub(crate) fn active_volume_polygon(&self) -> Result<Vec<[f64; 2]>, String> {
        if self.fence.polygon_xy.len() >= 3 {
            return Ok(self.fence.polygon_xy.clone());
        }
        let closed: Vec<_> = self
            .drafted_polylines
            .iter()
            .filter(|p| p.closed && p.vertices.len() >= 3)
            .collect();
        if let Some(pl) = closed
            .get(self.survey.volume.selected_poly_idx)
            .or_else(|| closed.first())
        {
            return Ok(pl.vertices.iter().map(|v| [v[0], v[1]]).collect());
        }
        Err("Draw a closed Draft polygon (C) or Fence polygon (X) with >= 3 vertices first".into())
    }

    pub(crate) fn run_volume_action(
        &mut self,
        polygon_override: Option<Vec<[f64; 2]>>,
        fixed_datum_override: Option<f64>,
        ref_path_override: Option<PathBuf>,
    ) -> Result<VolumeResult, String> {
        let poly = match polygon_override {
            Some(p) => p,
            None => self.active_volume_polygon()?,
        };
        let mut params = self.survey.volume.params.clone();
        params.class_mask &= self.class_mask;

        let res = if let Some(z) = fixed_datum_override {
            compute_earthwork_volume(&self.cloud, &poly, &params, VolumeBaseMode::FixedDatum(z))
        } else if let Some(ref_p) = ref_path_override {
            let ext = ref_p
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if ext == "xml" {
                let surf = parse_landxml_surface(&ref_p).map_err(|e| e.to_string())?;
                compute_earthwork_volume(
                    &self.cloud,
                    &poly,
                    &params,
                    VolumeBaseMode::ReferenceSurface(&surf),
                )
            } else {
                let ref_cloud = PointCloud::from_las_path(&ref_p).map_err(|e| e.to_string())?;
                compute_earthwork_volume(
                    &self.cloud,
                    &poly,
                    &params,
                    VolumeBaseMode::ReferenceCloud(&ref_cloud),
                )
            }
        } else {
            match self.survey.volume.base_mode {
                UiVolumeBaseMode::FixedDatum => compute_earthwork_volume(
                    &self.cloud,
                    &poly,
                    &params,
                    VolumeBaseMode::FixedDatum(self.survey.volume.fixed_datum_z),
                ),
                UiVolumeBaseMode::BestFitPlane => compute_earthwork_volume(
                    &self.cloud,
                    &poly,
                    &params,
                    VolumeBaseMode::BestFitPlane,
                ),
                UiVolumeBaseMode::LoadedDtm => {
                    let Some(surf) = &self.surface.surface else {
                        return Err(
                            "Build a DTM surface first or pick a different base mode".into()
                        );
                    };
                    compute_earthwork_volume(
                        &self.cloud,
                        &poly,
                        &params,
                        VolumeBaseMode::ReferenceSurface(surf),
                    )
                }
                UiVolumeBaseMode::ReferenceFile => {
                    let Some(ref_p) = self.survey.volume.ref_path.clone() else {
                        return Err(
                            "Pick a reference LandXML (.xml) or point cloud (.laz) first".into(),
                        );
                    };
                    let ext = ref_p
                        .extension()
                        .and_then(|e| e.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    if ext == "xml" {
                        let surf = parse_landxml_surface(&ref_p).map_err(|e| e.to_string())?;
                        compute_earthwork_volume(
                            &self.cloud,
                            &poly,
                            &params,
                            VolumeBaseMode::ReferenceSurface(&surf),
                        )
                    } else {
                        let ref_cloud =
                            PointCloud::from_las_path(&ref_p).map_err(|e| e.to_string())?;
                        compute_earthwork_volume(
                            &self.cloud,
                            &poly,
                            &params,
                            VolumeBaseMode::ReferenceCloud(&ref_cloud),
                        )
                    }
                }
            }
        }
        .map_err(|e| e.to_string())?;

        let msg = format!(
            "Cut {:.2} m³ · Fill {:.2} m³ · Net {:+.2} m³ ({:.1}% covered)",
            res.cut_m3, res.fill_m3, res.net_m3, res.coverage_pct
        );
        self.survey.volume.status = msg.clone();
        self.survey.volume.last_error = None;
        self.survey.volume.result = Some(res.clone());
        self.status_msg = msg;
        self.refresh_lines();
        Ok(res)
    }

    pub(crate) fn poll_volume_bg(&mut self) {
        if let Some(Ok(opt)) = self
            .survey
            .volume
            .pick_ref_rx
            .as_ref()
            .map(|r| r.try_recv())
        {
            self.survey.volume.pick_ref_rx = None;
            if let Some(p) = opt {
                self.survey.volume.ref_path = Some(p);
            }
        }
        if let Some(Ok(opt)) = self
            .survey
            .volume
            .save_csv_rx
            .as_ref()
            .map(|r| r.try_recv())
        {
            self.survey.volume.save_csv_rx = None;
            if let (Some(p), Some(res)) = (opt, &self.survey.volume.result) {
                match write_volume_report_csv(res, &p) {
                    Ok(()) => self.survey.volume.status = format!("Saved CSV: {}", p.display()),
                    Err(e) => self.survey.volume.last_error = Some(e.to_string()),
                }
            }
        }
        if let Some(Ok(opt)) = self
            .survey
            .volume
            .save_json_rx
            .as_ref()
            .map(|r| r.try_recv())
        {
            self.survey.volume.save_json_rx = None;
            if let (Some(p), Some(res)) = (opt, &self.survey.volume.result) {
                match write_volume_report_json(res, &self.cloud, &p) {
                    Ok(_) => {
                        self.survey.volume.status = format!("Saved JSON + receipt: {}", p.display())
                    }
                    Err(e) => self.survey.volume.last_error = Some(e.to_string()),
                }
            }
        }
        if let Some(Ok(opt)) = self
            .survey
            .volume
            .save_dxf_rx
            .as_ref()
            .map(|r| r.try_recv())
        {
            self.survey.volume.save_dxf_rx = None;
            if let (Some(p), Some(res)) = (opt, &self.survey.volume.result) {
                match write_volume_boundary_dxf(res, &p) {
                    Ok(()) => {
                        self.survey.volume.status = format!("Saved DXF boundary: {}", p.display())
                    }
                    Err(e) => self.survey.volume.last_error = Some(e.to_string()),
                }
            }
        }
    }

    pub(crate) fn draw_volume_window(&mut self, ctx: &egui::Context) {
        if !self.survey.volume.show_window {
            return;
        }
        let mut open = self.survey.volume.show_window;
        let mut trigger_run = false;
        let mut toggle_heatmap = false;
        let mut pick_ref = false;
        let mut export_csv = false;
        let mut export_json = false;
        let mut export_dxf = false;

        egui::Window::new("Earthwork Volumes (Cut / Fill / Stockpiles)")
            .order(theme::DIALOG_ORDER)
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .frame(theme::modal_frame())
            .default_width(420.0)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Base:");
                    ui.selectable_value(
                        &mut self.survey.volume.base_mode,
                        UiVolumeBaseMode::BestFitPlane,
                        "Best-Fit",
                    );
                    ui.selectable_value(
                        &mut self.survey.volume.base_mode,
                        UiVolumeBaseMode::FixedDatum,
                        "Datum Z",
                    );
                    ui.selectable_value(
                        &mut self.survey.volume.base_mode,
                        UiVolumeBaseMode::LoadedDtm,
                        "DTM",
                    );
                    ui.selectable_value(
                        &mut self.survey.volume.base_mode,
                        UiVolumeBaseMode::ReferenceFile,
                        "File",
                    );
                });
                if self.survey.volume.base_mode == UiVolumeBaseMode::FixedDatum {
                    ui.horizontal(|ui| {
                        ui.label("Datum Z:");
                        ui.add(
                            egui::DragValue::new(&mut self.survey.volume.fixed_datum_z)
                                .speed(0.1)
                                .fixed_decimals(3),
                        );
                    });
                } else if self.survey.volume.base_mode == UiVolumeBaseMode::ReferenceFile {
                    ui.horizontal(|ui| {
                        if ui
                            .add(theme::pill_button("Pick LandXML / LAZ…", false))
                            .clicked()
                        {
                            pick_ref = true;
                        }
                        if let Some(p) = &self.survey.volume.ref_path {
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
                    ui.label("Cell size:");
                    ui.add(
                        egui::DragValue::new(&mut self.survey.volume.params.cell_size)
                            .range(0.05..=20.0)
                            .speed(0.05),
                    );
                    if ui
                        .checkbox(&mut self.survey.volume.show_heatmap, "Heat-map overlay")
                        .changed()
                    {
                        toggle_heatmap = true;
                    }
                    if ui
                        .add(theme::accent_button(
                            "Compute Volume",
                            theme::ACCENT_CYAN,
                            theme::INK_ON_CYAN,
                        ))
                        .clicked()
                    {
                        trigger_run = true;
                    }
                });

                if let Some(res) = &self.survey.volume.result {
                    ui.add_space(6.0);
                    theme::card_frame(Some(theme::BORDER_SUBTLE))
                        .inner_margin(egui::Margin::symmetric(10, 8))
                        .show(ui, |ui| {
                            ui.label(
                                egui::RichText::new(format!(
                                    "Cut:  {:.2} m³  ({:.2} yd³ · {:.1} ft³)",
                                    res.cut_m3, res.cut_yd3, res.cut_ft3
                                ))
                                .small()
                                .monospace()
                                .color(theme::ACCENT_CYAN),
                            );
                            ui.label(
                                egui::RichText::new(format!(
                                    "Fill: {:.2} m³  ({:.2} yd³ · {:.1} ft³)",
                                    res.fill_m3, res.fill_yd3, res.fill_ft3
                                ))
                                .small()
                                .monospace()
                                .color(theme::ACCENT_AMBER),
                            );
                            ui.label(
                                egui::RichText::new(format!(
                                    "Net:  {:+.2} m³  ({:+.2} yd³ · {:+.1} ft³)",
                                    res.net_m3, res.net_yd3, res.net_ft3
                                ))
                                .small()
                                .strong()
                                .monospace()
                                .color(theme::ACCENT_EMERALD),
                            );
                            ui.label(
                                egui::RichText::new(format!(
                                    "2D Area: {:.2} · 3D Area: {:.2} · Coverage: {:.1}%",
                                    res.plan_area_2d, res.surface_area_3d, res.coverage_pct
                                ))
                                .small()
                                .color(theme::TEXT_SECONDARY),
                            );
                        });
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        if ui.add(theme::pill_button("Export CSV…", false)).clicked() {
                            export_csv = true;
                        }
                        if ui.add(theme::pill_button("Export JSON…", false)).clicked() {
                            export_json = true;
                        }
                        if ui.add(theme::pill_button("Export DXF…", false)).clicked() {
                            export_dxf = true;
                        }
                    });
                }

                if let Some(err) = &self.survey.volume.last_error {
                    ui.add_space(4.0);
                    ui.label(egui::RichText::new(err).small().color(theme::ACCENT_ROSE));
                } else if !self.survey.volume.status.is_empty() {
                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new(&self.survey.volume.status)
                            .small()
                            .color(theme::TEXT_SECONDARY),
                    );
                }
            });

        self.survey.volume.show_window = open;
        if toggle_heatmap {
            self.refresh_lines();
        }
        if trigger_run {
            if let Err(e) = self.run_volume_action(None, None, None) {
                self.survey.volume.last_error = Some(e);
            }
        }
        if pick_ref && self.survey.volume.pick_ref_rx.is_none() {
            let (tx, rx) = mpsc::channel();
            self.survey.volume.pick_ref_rx = Some(rx);
            std::thread::spawn(move || {
                let p = rfd::FileDialog::new()
                    .add_filter("LandXML or Cloud", &["xml", "las", "laz"])
                    .pick_file();
                if let Err(err) = tx.send(p) {
                    eprintln!("pcc dialog: receiver dropped: {err}");
                }
            });
        }
        if export_csv && self.survey.volume.save_csv_rx.is_none() {
            let (tx, rx) = mpsc::channel();
            self.survey.volume.save_csv_rx = Some(rx);
            std::thread::spawn(move || {
                let p = rfd::FileDialog::new()
                    .set_file_name("volume_report.csv")
                    .add_filter("CSV", &["csv"])
                    .save_file();
                if let Err(err) = tx.send(p) {
                    eprintln!("pcc dialog: receiver dropped: {err}");
                }
            });
        }
        if export_json && self.survey.volume.save_json_rx.is_none() {
            let (tx, rx) = mpsc::channel();
            self.survey.volume.save_json_rx = Some(rx);
            std::thread::spawn(move || {
                let p = rfd::FileDialog::new()
                    .set_file_name("volume_report.json")
                    .add_filter("JSON", &["json"])
                    .save_file();
                if let Err(err) = tx.send(p) {
                    eprintln!("pcc dialog: receiver dropped: {err}");
                }
            });
        }
        if export_dxf && self.survey.volume.save_dxf_rx.is_none() {
            let (tx, rx) = mpsc::channel();
            self.survey.volume.save_dxf_rx = Some(rx);
            std::thread::spawn(move || {
                let p = rfd::FileDialog::new()
                    .set_file_name("volume_boundary.dxf")
                    .add_filter("DXF", &["dxf"])
                    .save_file();
                if let Err(err) = tx.send(p) {
                    eprintln!("pcc dialog: receiver dropped: {err}");
                }
            });
        }
    }
}
