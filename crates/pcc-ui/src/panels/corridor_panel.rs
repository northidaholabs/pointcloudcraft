//! Corridor Alignment (`0+00`), live curved stationing, and semi-auto Curb Template Stepping.

use crate::theme;
use crate::PccApp;
use eframe::egui;
use pcc_core::{
    format_station, format_station_offset, parse_landxml_alignment, write_cross_sections_dxf,
    write_station_offset_csv, CorridorAlignment, CurbTemplate, DxfDocument, PointCloud,
    TemplateStepSession,
};
use pcc_render::LineVertexGpu;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;

pub(crate) struct CorridorPanelState {
    pub(crate) show_window: bool,
    pub(crate) alignment: Option<CorridorAlignment>,
    pub(crate) active_station: f64,
    pub(crate) step_dist: f64,
    pub(crate) edge_offset: f64,
    pub(crate) section_half_width: f64,
    pub(crate) slice_depth: f64,
    pub(crate) stepping_armed: bool,
    pub(crate) session: Option<TemplateStepSession>,
    pub(crate) show_overlay: bool,
    pub(crate) status: String,
    pub(crate) last_error: Option<String>,
    pick_align_rx: Option<Receiver<Option<PathBuf>>>,
    save_csv_rx: Option<Receiver<Option<PathBuf>>>,
    save_xs_dxf_rx: Option<Receiver<Option<PathBuf>>>,
}

impl Default for CorridorPanelState {
    fn default() -> Self {
        Self {
            show_window: false,
            alignment: None,
            active_station: 0.0,
            step_dist: 5.0,
            edge_offset: 4.0,
            section_half_width: 12.0,
            slice_depth: 1.5,
            stepping_armed: false,
            session: None,
            show_overlay: true,
            status: String::new(),
            last_error: None,
            pick_align_rx: None,
            save_csv_rx: None,
            save_xs_dxf_rx: None,
        }
    }
}

impl CorridorPanelState {
    pub(crate) fn has_bg_work(&self) -> bool {
        self.pick_align_rx.is_some() || self.save_csv_rx.is_some() || self.save_xs_dxf_rx.is_some()
    }

    pub(crate) fn reset_for_new_cloud(&mut self) {
        self.alignment = None;
        self.session = None;
        self.stepping_armed = false;
        self.status.clear();
        self.last_error = None;
    }
}

pub(crate) fn append_corridor_overlay_lines(
    base: Arc<[LineVertexGpu]>,
    cloud: &PointCloud,
    alignment: Option<&CorridorAlignment>,
    session: Option<&TemplateStepSession>,
    active_station: f64,
    enabled: bool,
) -> Arc<[LineVertexGpu]> {
    if !enabled {
        return base;
    }
    let Some(al) = alignment else {
        return base;
    };
    let o = cloud.origin_world;
    let z_lift = 0.25_f32;
    let mut verts = Vec::with_capacity(base.len() + al.vertices_world.len() * 2 + 64);
    verts.extend_from_slice(&base);

    // Curved centerline in crisp cyan
    let cl_col = [0.16, 0.86, 0.98, 1.0];
    for w in al.vertices_world.windows(2) {
        verts.push(LineVertexGpu {
            pos: [
                (w[0][0] - o.x) as f32,
                (w[0][1] - o.y) as f32,
                (w[0][2] - o.z) as f32 + z_lift,
            ],
            color: cl_col,
        });
        verts.push(LineVertexGpu {
            pos: [
                (w[1][0] - o.x) as f32,
                (w[1][1] - o.y) as f32,
                (w[1][2] - o.z) as f32 + z_lift,
            ],
            color: cl_col,
        });
    }

    // Perpendicular tick marks every 20 units
    let mut sta = (al.start_station / 20.0).ceil() * 20.0;
    while sta <= al.end_station() {
        let f = al.sample_at_station(sta);
        let p0 = [
            (f.world_xy[0] - f.right_unit[0] * 1.5 - o.x) as f32,
            (f.world_xy[1] - f.right_unit[1] * 1.5 - o.y) as f32,
            (f.z - o.z) as f32 + z_lift,
        ];
        let p1 = [
            (f.world_xy[0] + f.right_unit[0] * 1.5 - o.x) as f32,
            (f.world_xy[1] + f.right_unit[1] * 1.5 - o.y) as f32,
            (f.z - o.z) as f32 + z_lift,
        ];
        verts.push(LineVertexGpu {
            pos: p0,
            color: cl_col,
        });
        verts.push(LineVertexGpu {
            pos: p1,
            color: cl_col,
        });
        sta += 20.0;
    }

    // Active station perpendicular slice indicator in bright amber
    let af = al.sample_at_station(active_station);
    let act_col = [1.0, 0.78, 0.16, 1.0];
    verts.push(LineVertexGpu {
        pos: [
            (af.world_xy[0] - af.right_unit[0] * 8.0 - o.x) as f32,
            (af.world_xy[1] - af.right_unit[1] * 8.0 - o.y) as f32,
            (af.z - o.z) as f32 + z_lift + 0.05,
        ],
        color: act_col,
    });
    verts.push(LineVertexGpu {
        pos: [
            (af.world_xy[0] + af.right_unit[0] * 8.0 - o.x) as f32,
            (af.world_xy[1] + af.right_unit[1] * 8.0 - o.y) as f32,
            (af.z - o.z) as f32 + z_lift + 0.05,
        ],
        color: act_col,
    });

    // Live template-stepped 3D breaklines in emerald
    if let Some(sess) = session {
        let bl_col = [0.22, 0.92, 0.56, 1.0];
        for pl in sess.to_dxf_polylines() {
            for w in pl.vertices.windows(2) {
                verts.push(LineVertexGpu {
                    pos: [
                        (w[0][0] - o.x) as f32,
                        (w[0][1] - o.y) as f32,
                        (w[0][2] - o.z) as f32 + 0.06,
                    ],
                    color: bl_col,
                });
                verts.push(LineVertexGpu {
                    pos: [
                        (w[1][0] - o.x) as f32,
                        (w[1][1] - o.y) as f32,
                        (w[1][2] - o.z) as f32 + 0.06,
                    ],
                    color: bl_col,
                });
            }
        }
    }
    Arc::from(verts)
}

impl PccApp {
    /// Format a `f64` world XY point as `STA XX+XX.X, Y.Y RT/LT` when a corridor alignment is loaded.
    pub(crate) fn format_world_station_offset(&self, world_xy: [f64; 2]) -> Option<String> {
        let al = self.survey.corridor.alignment.as_ref()?;
        let proj = al.project_world_xy(world_xy[0], world_xy[1])?;
        Some(format_station_offset(
            proj.station,
            proj.offset,
            &self.cloud.crs.units,
        ))
    }

    pub(crate) fn sync_profile_to_corridor_station(&mut self, station: f64) {
        let Some(al) = self.survey.corridor.alignment.clone() else {
            return;
        };
        let clamped = station.clamp(al.start_station, al.end_station());
        self.survey.corridor.active_station = clamped;
        if let Ok(sec) = al.to_section_alignment(
            clamped,
            self.cloud.origin_world,
            self.survey.corridor.slice_depth as f32,
            Some(self.survey.corridor.section_half_width as f32),
        ) {
            self.section.alignment = Some(sec);
            self.profile_cache = None;
            self.refresh_lines();
        }
    }

    /// Try stepping along the loaded `CorridorAlignment` when `[` / `]` are pressed.
    pub(crate) fn try_step_corridor_station(&mut self, delta: f64) -> bool {
        if self.survey.corridor.alignment.is_none() {
            return false;
        }
        let target = self.survey.corridor.active_station + delta;
        self.sync_profile_to_corridor_station(target);
        self.status_msg = format!(
            "Corridor {}",
            format_station(self.survey.corridor.active_station)
        );
        true
    }

    /// Try advancing 1 template step on `Space` when template stepping is armed.
    pub(crate) fn try_space_template_step(&mut self) -> bool {
        if !self.survey.corridor.stepping_armed || self.survey.corridor.alignment.is_none() {
            return false;
        }
        if let Err(e) = self.step_curb_template_action(false) {
            self.survey.corridor.last_error = Some(e);
        }
        true
    }

    pub(crate) fn draw_measure_station_badge(&self, ui: &mut egui::Ui) {
        if let Some(last) = self.measure_points.last() {
            if let Some(sta) =
                self.format_world_station_offset([last.world_xyz[0], last.world_xyz[1]])
            {
                ui.label(
                    egui::RichText::new(sta)
                        .small()
                        .monospace()
                        .color(theme::ACCENT_CYAN),
                );
            }
        }
    }

    pub(crate) fn draw_draft_station_badge(&self, ui: &mut egui::Ui) {
        if let Some(last) = self.draft_active.last() {
            if let Some(sta) = self.format_world_station_offset([last[0], last[1]]) {
                ui.label(
                    egui::RichText::new(sta)
                        .small()
                        .monospace()
                        .color(theme::ACCENT_CYAN),
                );
            }
        }
    }

    pub(crate) fn draw_qa_station_label(&self, ui: &mut egui::Ui, pos_local: [f32; 3]) {
        let o = self.cloud.origin_world;
        if let Some(sta) =
            self.format_world_station_offset([o.x + pos_local[0] as f64, o.y + pos_local[1] as f64])
        {
            ui.label(
                egui::RichText::new(sta)
                    .small()
                    .monospace()
                    .color(theme::ACCENT_CYAN),
            );
        }
    }

    pub(crate) fn gcp_row_label(&self, id: &str, easting: f64, northing: f64) -> String {
        self.format_world_station_offset([easting, northing])
            .map(|s| format!("{id} · {s}"))
            .unwrap_or_else(|| id.to_string())
    }

    pub(crate) fn draw_profile_station_badge(&self, ui: &mut egui::Ui) {
        if let Some(al) = &self.survey.corridor.alignment {
            ui.label(
                egui::RichText::new(format!(
                    "CL '{}' · STA {}",
                    al.name,
                    format_station(self.survey.corridor.active_station)
                ))
                .small()
                .monospace()
                .color(theme::ACCENT_AMBER),
            );
        }
    }

    pub(crate) fn load_alignment_from_path(
        &mut self,
        path: &std::path::Path,
        layer_hint: Option<&str>,
    ) -> Result<CorridorAlignment, String> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let al = if ext == "xml" {
            parse_landxml_alignment(path).map_err(|e| e.to_string())?
        } else {
            let doc = DxfDocument::from_dxf_path(path).map_err(|e| e.to_string())?;
            CorridorAlignment::from_dxf_document(&doc, layer_hint).map_err(|e| e.to_string())?
        };
        let start = al.start_station;
        let msg = format!(
            "Loaded alignment '{}' · {}..{} ({:.1} len)",
            al.name,
            format_station(al.start_station),
            format_station(al.end_station()),
            al.total_length
        );
        self.survey.corridor.alignment = Some(al.clone());
        self.survey.corridor.active_station = start;
        self.survey.corridor.session = None;
        self.survey.corridor.status = msg.clone();
        self.survey.corridor.last_error = None;
        self.sync_profile_to_corridor_station(start);
        self.status_msg = msg;
        Ok(al)
    }

    pub(crate) fn step_curb_template_action(&mut self, auto: bool) -> Result<usize, String> {
        let Some(al) = self.survey.corridor.alignment.clone() else {
            return Err("Load a corridor alignment first".into());
        };
        if self.survey.corridor.session.is_none() {
            let tmpl = CurbTemplate::standard_curb_and_gutter(self.survey.corridor.edge_offset);
            let sess = TemplateStepSession::new(tmpl, self.survey.corridor.active_station)
                .map_err(|e| e.to_string())?;
            self.survey.corridor.session = Some(sess);
        }
        let step_d = self.survey.corridor.step_dist;
        let mask = self.class_mask;
        let sess = self.survey.corridor.session.as_mut().unwrap();
        let count = if auto {
            sess.auto_step(&self.cloud, &al, step_d, al.end_station(), mask)
                .map_err(|e| e.to_string())?
        } else {
            sess.step_once(&self.cloud, &al, step_d, mask)
                .map_err(|e| e.to_string())?;
            1
        };
        let new_sta = sess.current_station;
        let paused = sess.paused_reason.clone();
        let total = sess.samples.len();
        self.sync_profile_to_corridor_station(new_sta);
        self.survey.corridor.status = match paused {
            Some(r) => format!("Paused ({total} stations): {r}"),
            None => format!(
                "Stepped +{count} ({total} total) -> STA {}",
                format_station(new_sta)
            ),
        };
        self.survey.corridor.last_error = None;
        self.refresh_lines();
        Ok(count)
    }

    pub(crate) fn commit_template_breaklines_to_draft(&mut self) {
        let Some(sess) = &self.survey.corridor.session else {
            return;
        };
        let polylines = sess.to_dxf_polylines();
        if polylines.is_empty() {
            return;
        }
        self.push_undo_snapshot();
        let n = polylines.len();
        self.drafted_polylines.extend(polylines);
        self.refresh_lines();
        let msg = format!("Committed {n} 3D breakline(s) from template stepping to Draft");
        self.survey.corridor.status = msg.clone();
        self.status_msg = msg;
    }

    pub(crate) fn poll_corridor_bg(&mut self) {
        if let Some(Ok(opt)) = self
            .survey
            .corridor
            .pick_align_rx
            .as_ref()
            .map(|r| r.try_recv())
        {
            self.survey.corridor.pick_align_rx = None;
            if let Some(p) = opt {
                if let Err(e) = self.load_alignment_from_path(&p, None) {
                    self.survey.corridor.last_error = Some(e);
                }
            }
        }
        if let Some(Ok(opt)) = self
            .survey
            .corridor
            .save_csv_rx
            .as_ref()
            .map(|r| r.try_recv())
        {
            self.survey.corridor.save_csv_rx = None;
            if let (Some(p), Some(sess), Some(al)) = (
                opt,
                &self.survey.corridor.session,
                &self.survey.corridor.alignment,
            ) {
                match write_station_offset_csv(sess, al, &self.cloud, &p) {
                    Ok(_) => {
                        self.survey.corridor.status =
                            format!("Exported Sta/Off CSV: {}", p.display())
                    }
                    Err(e) => self.survey.corridor.last_error = Some(e.to_string()),
                }
            }
        }
        if let Some(Ok(opt)) = self
            .survey
            .corridor
            .save_xs_dxf_rx
            .as_ref()
            .map(|r| r.try_recv())
        {
            self.survey.corridor.save_xs_dxf_rx = None;
            if let (Some(p), Some(al)) = (opt, &self.survey.corridor.alignment) {
                let mut stations = Vec::new();
                let mut s = al.start_station;
                while s <= al.end_station() + 1e-6 && stations.len() < 100 {
                    stations.push(s);
                    s += self.survey.corridor.step_dist.max(1.0);
                }
                match write_cross_sections_dxf(
                    &self.cloud,
                    al,
                    self.survey.corridor.session.as_ref(),
                    &stations,
                    self.survey.corridor.section_half_width,
                    self.survey.corridor.slice_depth,
                    &p,
                ) {
                    Ok(_) => {
                        self.survey.corridor.status =
                            format!("Exported {} XS DXF: {}", stations.len(), p.display())
                    }
                    Err(e) => self.survey.corridor.last_error = Some(e.to_string()),
                }
            }
        }
    }

    pub(crate) fn draw_corridor_window(&mut self, ctx: &egui::Context) {
        if !self.survey.corridor.show_window {
            return;
        }
        let mut open = self.survey.corridor.show_window;
        let mut pick_align = false;
        let mut use_overlay = false;
        let mut step_one = false;
        let mut auto_step = false;
        let mut commit_draft = false;
        let mut export_csv = false;
        let mut export_xs = false;
        let mut seek_sta: Option<f64> = None;

        egui::Window::new("Corridor Alignment & Curb Stepping")
            .order(theme::DIALOG_ORDER)
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .frame(theme::modal_frame())
            .default_width(440.0)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if ui.add(theme::pill_button("Import DXF / LandXML…", false)).clicked() {
                        pick_align = true;
                    }
                    if self.overlay_dxf.is_some()
                        && ui.add(theme::pill_button("Use Loaded DXF", false)).clicked()
                    {
                        use_overlay = true;
                    }
                    ui.checkbox(&mut self.survey.corridor.show_overlay, "Show CL");
                });

                if let Some(al) = &self.survey.corridor.alignment {
                    let mut sta = self.survey.corridor.active_station;
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new(format!("CL '{}' · STA {}", al.name, format_station(sta))).small().monospace().color(theme::ACCENT_CYAN));
                        if ui.add(egui::Slider::new(&mut sta, al.start_station..=al.end_station()).show_value(false)).changed() {
                            seek_sta = Some(sta);
                        }
                    });
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.label("Step:");
                        ui.add(egui::DragValue::new(&mut self.survey.corridor.step_dist).range(0.5..=50.0).speed(0.5));
                        ui.label("Curb off:");
                        ui.add(egui::DragValue::new(&mut self.survey.corridor.edge_offset).range(-30.0..=30.0).speed(0.1));
                        ui.checkbox(&mut self.survey.corridor.stepping_armed, "Arm Space");
                    });
                    ui.horizontal(|ui| {
                        if ui.add(theme::accent_button("Step (+Δ)", theme::ACCENT_CYAN, theme::INK_ON_CYAN)).clicked() {
                            step_one = true;
                        }
                        if ui.add(theme::pill_button("Auto-Step", true)).clicked() {
                            auto_step = true;
                        }
                        if self.survey.corridor.session.as_ref().is_some_and(|s| !s.samples.is_empty())
                            && ui.add(theme::pill_button("Commit Draft", false)).clicked()
                        {
                            commit_draft = true;
                        }
                    });
                    if self.survey.corridor.session.as_ref().is_some_and(|s| !s.samples.is_empty()) {
                        ui.horizontal(|ui| {
                            if ui.add(theme::pill_button("Export Sta/Off CSV…", false)).clicked() { export_csv = true; }
                            if ui.add(theme::pill_button("Export XS DXF…", false)).clicked() { export_xs = true; }
                        });
                    }
                    if let Some(reason) = self.survey.corridor.session.as_ref().and_then(|s| s.paused_reason.as_ref()) {
                        ui.add_space(4.0);
                        ui.label(egui::RichText::new(format!("PAUSED: {reason}")).small().color(theme::ACCENT_AMBER));
                    }
                } else {
                    ui.label(egui::RichText::new("Import a DXF centerline or LandXML 1.2 <Alignment> to enable curved stationing (STA XX+XX.X, RT/LT) and curb template stepping.").small().color(theme::TEXT_MUTED));
                }

                if let Some(err) = &self.survey.corridor.last_error {
                    ui.add_space(4.0);
                    ui.label(egui::RichText::new(err).small().color(theme::ACCENT_ROSE));
                } else if !self.survey.corridor.status.is_empty() {
                    ui.add_space(4.0);
                    ui.label(egui::RichText::new(&self.survey.corridor.status).small().color(theme::TEXT_SECONDARY));
                }
            });

        self.survey.corridor.show_window = open;
        if let Some(s) = seek_sta {
            self.sync_profile_to_corridor_station(s);
        }
        if pick_align && self.survey.corridor.pick_align_rx.is_none() {
            let (tx, rx) = mpsc::channel();
            self.survey.corridor.pick_align_rx = Some(rx);
            std::thread::spawn(move || {
                let p = rfd::FileDialog::new()
                    .add_filter("DXF or LandXML", &["dxf", "xml"])
                    .pick_file();
                if let Err(err) = tx.send(p) {
                    eprintln!("pcc dialog: receiver dropped: {err}");
                }
            });
        }
        if use_overlay {
            if let Some(ov) = &self.overlay_dxf {
                match CorridorAlignment::from_dxf_document(ov, None) {
                    Ok(al) => {
                        let start = al.start_station;
                        self.survey.corridor.alignment = Some(al);
                        self.survey.corridor.active_station = start;
                        self.survey.corridor.session = None;
                        self.sync_profile_to_corridor_station(start);
                    }
                    Err(e) => self.survey.corridor.last_error = Some(e.to_string()),
                }
            }
        }
        if step_one {
            if let Err(e) = self.step_curb_template_action(false) {
                self.survey.corridor.last_error = Some(e);
            }
        }
        if auto_step {
            if let Err(e) = self.step_curb_template_action(true) {
                self.survey.corridor.last_error = Some(e);
            }
        }
        if commit_draft {
            self.commit_template_breaklines_to_draft();
        }
        if export_csv && self.survey.corridor.save_csv_rx.is_none() {
            let (tx, rx) = mpsc::channel();
            self.survey.corridor.save_csv_rx = Some(rx);
            std::thread::spawn(move || {
                let p = rfd::FileDialog::new()
                    .set_file_name("corridor_sta_off.csv")
                    .add_filter("CSV", &["csv"])
                    .save_file();
                if let Err(err) = tx.send(p) {
                    eprintln!("pcc dialog: receiver dropped: {err}");
                }
            });
        }
        if export_xs && self.survey.corridor.save_xs_dxf_rx.is_none() {
            let (tx, rx) = mpsc::channel();
            self.survey.corridor.save_xs_dxf_rx = Some(rx);
            std::thread::spawn(move || {
                let p = rfd::FileDialog::new()
                    .set_file_name("cross_sections.dxf")
                    .add_filter("DXF", &["dxf"])
                    .save_file();
                if let Err(err) = tx.send(p) {
                    eprintln!("pcc dialog: receiver dropped: {err}");
                }
            });
        }
    }
}
