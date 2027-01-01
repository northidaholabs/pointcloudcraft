//! Desktop modal and live JSON-RPC handler (`pcc.export_sim`) for the Sim & Robotics Export Pack.

use crate::theme;
use crate::PccApp;
use eframe::egui;
use pcc_core::{export_sim_robotics_pack, SimExportOptions, SimExportSummary};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::time::Instant;

pub(crate) struct BimSimState {
    pub(crate) show_window: bool,
    pub(crate) out_dir: Option<PathBuf>,
    pub(crate) z_min: f64,
    pub(crate) z_max: f64,
    pub(crate) resolution: f64,
    pub(crate) anchor_voxel_size: f64,
    pub(crate) floor_z_text: String,
    pub(crate) status: String,
    pub(crate) last_error: Option<String>,
    pub(crate) last_summary: Option<SimExportSummary>,
    pick_dir_rx: Option<Receiver<Option<PathBuf>>>,
}

impl Default for BimSimState {
    fn default() -> Self {
        Self {
            show_window: false,
            out_dir: None,
            z_min: 0.15,
            z_max: 2.0,
            resolution: 0.05,
            anchor_voxel_size: 0.10,
            floor_z_text: String::new(),
            status: String::new(),
            last_error: None,
            last_summary: None,
            pick_dir_rx: None,
        }
    }
}

impl BimSimState {
    pub(crate) fn has_bg_work(&self) -> bool {
        self.pick_dir_rx.is_some()
    }
}

impl PccApp {
    pub(crate) fn poll_bim_sim_bg(&mut self) {
        if let Some(rx) = &self.survey.bim_sim.pick_dir_rx {
            if let Ok(opt) = rx.try_recv() {
                self.survey.bim_sim.pick_dir_rx = None;
                if let Some(dir) = opt {
                    self.survey.bim_sim.out_dir = Some(dir);
                }
            }
        }
    }

    pub(crate) fn run_active_sim_export(
        &mut self,
        out_dir: &Path,
        opts: SimExportOptions,
    ) -> Result<SimExportSummary, String> {
        let summary = export_sim_robotics_pack(
            out_dir,
            &self.cloud,
            self.surface.surface.as_ref(),
            self.survey.bim_mesh.mesh.as_ref(),
            &opts,
        )
        .map_err(|e| e.to_string())?;
        self.survey.bim_sim.out_dir = Some(out_dir.to_path_buf());
        self.survey.bim_sim.status = format!(
            "Exported pack: scene.usda, scene.glb, {} Nav2 map(s), {} anchor pts",
            summary.nav2_maps.len(),
            summary.anchor_point_count
        );
        self.survey.bim_sim.last_error = None;
        self.survey.bim_sim.last_summary = Some(summary.clone());
        Ok(summary)
    }

    pub(crate) fn draw_bim_sim_window(&mut self, ctx: &egui::Context) {
        if !self.survey.bim_sim.show_window {
            return;
        }
        let mut open = self.survey.bim_sim.show_window;
        let frame = egui::Frame::window(&ctx.style())
            .fill(theme::PANEL_SURFACE)
            .stroke(egui::Stroke::new(1.0_f32, theme::BORDER_SUBTLE));
        egui::Window::new("Sim / Robotics Export Pack")
            .open(&mut open)
            .fade_in(false)
            .frame(frame)
            .default_pos([64.0, 120.0])
            .resizable(true)
            .default_width(430.0)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if ui.button("Choose Output Folder…").clicked() {
                        let (tx, rx) = mpsc::channel();
                        self.survey.bim_sim.pick_dir_rx = Some(rx);
                        std::thread::spawn(move || {
                            let _ = tx.send(rfd::FileDialog::new().pick_folder());
                        });
                    }
                    if let Some(d) = &self.survey.bim_sim.out_dir {
                        ui.label(egui::RichText::new(d.display().to_string()).small());
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Z min (m):");
                    ui.add(egui::DragValue::new(&mut self.survey.bim_sim.z_min).speed(0.05));
                    ui.label("Z max (m):");
                    ui.add(egui::DragValue::new(&mut self.survey.bim_sim.z_max).speed(0.05));
                    ui.label("Res (m):");
                    ui.add(
                        egui::DragValue::new(&mut self.survey.bim_sim.resolution)
                            .speed(0.01)
                            .range(0.01..=5.0),
                    );
                });
                ui.horizontal(|ui| {
                    ui.label("Anchor voxel (m):");
                    ui.add(
                        egui::DragValue::new(&mut self.survey.bim_sim.anchor_voxel_size)
                            .speed(0.02)
                            .range(0.01..=5.0),
                    );
                    ui.label("Floor Z list:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.survey.bim_sim.floor_z_text)
                            .desired_width(90.0)
                            .hint_text("optional"),
                    );
                });
                let ready = self.survey.bim_sim.out_dir.is_some();
                if ui
                    .add_enabled(ready, egui::Button::new("Export .usda + .glb + Nav2 Pack"))
                    .clicked()
                {
                    let dir = self.survey.bim_sim.out_dir.clone().unwrap();
                    let floor_z: Vec<f64> = self
                        .survey
                        .bim_sim
                        .floor_z_text
                        .split(',')
                        .filter_map(|s| s.trim().parse::<f64>().ok())
                        .collect();
                    let opts = SimExportOptions {
                        scene_name: self.cloud.name.clone(),
                        z_min: self.survey.bim_sim.z_min,
                        z_max: self.survey.bim_sim.z_max,
                        resolution: self.survey.bim_sim.resolution,
                        floor_z,
                        anchor_voxel_size: self.survey.bim_sim.anchor_voxel_size,
                        exclude_classes: vec![7, 18],
                    };
                    if let Err(e) = self.run_active_sim_export(&dir, opts) {
                        self.survey.bim_sim.last_error = Some(e);
                    }
                }
                if !self.survey.bim_sim.status.is_empty() {
                    ui.label(
                        egui::RichText::new(&self.survey.bim_sim.status)
                            .small()
                            .color(theme::ACCENT_CYAN),
                    );
                }
                if let Some(err) = &self.survey.bim_sim.last_error {
                    ui.label(egui::RichText::new(err).small().color(theme::ACCENT_ROSE));
                }
            });
        self.survey.bim_sim.show_window = open;
    }

    pub(crate) fn handle_rpc_export_sim(&mut self, id: Value, params: &Value) -> Option<Value> {
        let Some(out_dir) = params.get("out_dir").and_then(|v| v.as_str()) else {
            return crate::rpc_tiles::rpc_err(
                &id,
                -32602,
                "Invalid params: expected string 'out_dir'",
            );
        };
        let floor_z: Vec<f64> = params
            .get("floor_z")
            .and_then(|v| v.as_str())
            .map(|s| {
                s.split(',')
                    .filter_map(|t| t.trim().parse::<f64>().ok())
                    .collect()
            })
            .unwrap_or_default();
        let opts = SimExportOptions {
            scene_name: params
                .get("scene_name")
                .and_then(|v| v.as_str())
                .unwrap_or(&self.cloud.name)
                .to_string(),
            z_min: params
                .get("z_min")
                .and_then(|v| v.as_f64())
                .unwrap_or(self.survey.bim_sim.z_min),
            z_max: params
                .get("z_max")
                .and_then(|v| v.as_f64())
                .unwrap_or(self.survey.bim_sim.z_max),
            resolution: params
                .get("resolution")
                .and_then(|v| v.as_f64())
                .unwrap_or(self.survey.bim_sim.resolution),
            floor_z,
            anchor_voxel_size: params
                .get("anchor_voxel")
                .and_then(|v| v.as_f64())
                .unwrap_or(self.survey.bim_sim.anchor_voxel_size),
            exclude_classes: vec![7, 18],
        };
        match self.run_active_sim_export(Path::new(out_dir), opts) {
            Ok(summary) => {
                self.survey.bim_sim.show_window = true;
                self.survey.bim_mesh.show_window = false;
                self.survey.bim_audit.show_window = false;
                self.agent_toast = Some((
                    format!(
                        "Exported Sim pack ({} Nav2 map(s), {} anchor pts)",
                        summary.nav2_maps.len(),
                        summary.anchor_point_count
                    ),
                    Instant::now(),
                ));
                crate::rpc_tiles::rpc_ok(&id, json!(summary))
            }
            Err(e) => crate::rpc_tiles::rpc_err(&id, -32000, &e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rpc_export_sim_writes_pack_and_validates_args() {
        let mut app = crate::test_app(false);
        app.survey.bim_mesh.show_window = true;
        app.survey.bim_audit.show_window = true;
        let bad = app.handle_rpc_export_sim(json!(1), &json!({})).unwrap();
        assert_eq!(bad["error"]["code"], -32602);
        let dir = std::env::temp_dir().join(format!("pcc_ui_sim_rpc_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let resp = app
            .handle_rpc_export_sim(
                json!(2),
                &json!({ "out_dir": dir.to_str().unwrap(), "resolution": 0.5, "anchor_voxel": 0.5 }),
            )
            .unwrap();
        assert!(resp["error"].is_null(), "{}", resp);
        assert!(app.survey.bim_sim.show_window);
        assert!(!app.survey.bim_mesh.show_window);
        assert!(!app.survey.bim_audit.show_window);
        assert!(dir.join("scene.usda").is_file());
        assert!(dir.join("scene.glb").is_file());
        assert!(dir.join("map.pgm").is_file());
        assert!(dir.join("map.yaml").is_file());
        assert!(dir.join("anchor_static.laz").is_file());
        assert!(dir.join("sim_manifest.json").is_file());
        assert!(dir.join("receipt.json").is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
