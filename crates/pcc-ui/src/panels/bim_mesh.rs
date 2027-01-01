//! BIM Reference Mesh overlay, Cloud-to-Mesh Deviation UI, BCF 2.1/3.0 export,
//! and live JSON-RPC handlers (`pcc.load_mesh`, `pcc.diff_mesh`, `pcc.export_bcf`).

use crate::theme;
use crate::PccApp;
use eframe::egui;
use pcc_core::{
    attach_mesh_diff_scalar_fields, bcf_topics_from_mesh_diff, bcf_topics_from_qa_queue,
    compute_cloud_to_mesh_diff, export_bcfzip, load_reference_mesh, receipt_path_for_export,
    write_file_atomic, BcfVersion, MeshDiffParams, MeshDiffResult, ReferenceMesh, ScalarColormap,
};
use pcc_render::{build_reference_mesh_wireframe, ColorMode, LineVertexGpu};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::time::Instant;

const MAX_OVERLAY_EDGES: usize = 50_000;

pub(crate) struct BimMeshState {
    pub(crate) show_window: bool,
    pub(crate) mesh: Option<ReferenceMesh>,
    pub(crate) mesh_path: Option<PathBuf>,
    pub(crate) diff_result: Option<MeshDiffResult>,
    pub(crate) show_mesh_overlay: bool,
    pub(crate) color_by_deviation: bool,
    pub(crate) tolerance: f64,
    pub(crate) max_distance: f64,
    pub(crate) bcf_version: BcfVersion,
    pub(crate) status: String,
    pub(crate) last_error: Option<String>,
    pick_mesh_rx: Option<Receiver<Option<PathBuf>>>,
    save_bcf_rx: Option<Receiver<Option<PathBuf>>>,
}

impl Default for BimMeshState {
    fn default() -> Self {
        Self {
            show_window: false,
            mesh: None,
            mesh_path: None,
            diff_result: None,
            show_mesh_overlay: true,
            color_by_deviation: false,
            tolerance: 0.05,
            max_distance: 5.0,
            bcf_version: BcfVersion::V2_1,
            status: String::new(),
            last_error: None,
            pick_mesh_rx: None,
            save_bcf_rx: None,
        }
    }
}

impl BimMeshState {
    pub(crate) fn has_bg_work(&self) -> bool {
        self.pick_mesh_rx.is_some() || self.save_bcf_rx.is_some()
    }

    pub(crate) fn reset_for_new_cloud(&mut self) {
        self.diff_result = None;
        self.color_by_deviation = false;
        self.status.clear();
        self.last_error = None;
    }
}

pub(crate) fn append_bim_mesh_overlay_lines(
    base: Arc<[LineVertexGpu]>,
    cloud: &pcc_core::PointCloud,
    mesh: Option<&ReferenceMesh>,
    show: bool,
) -> Arc<[LineVertexGpu]> {
    if !show {
        return base;
    }
    let Some(m) = mesh else {
        return base;
    };
    let wire = build_reference_mesh_wireframe(
        m,
        cloud.origin_world,
        [0.28, 0.85, 0.98, 0.68],
        MAX_OVERLAY_EDGES,
    );
    if wire.is_empty() {
        return base;
    }
    let mut combined = Vec::with_capacity(base.len() + wire.len());
    combined.extend_from_slice(&base);
    combined.extend_from_slice(&wire);
    Arc::from(combined)
}

impl PccApp {
    pub(crate) fn open_reference_mesh_dialog(&mut self) {
        if self.survey.bim_mesh.pick_mesh_rx.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.survey.bim_mesh.pick_mesh_rx = Some(rx);
        self.status_msg = "Choose reference mesh (.obj/.glb/.gltf/.ifc)…".into();
        std::thread::spawn(move || {
            let picked = rfd::FileDialog::new()
                .add_filter("3D Reference Mesh / IFC", &["obj", "glb", "gltf", "ifc"])
                .pick_file();
            let _ = tx.send(picked);
        });
    }

    pub(crate) fn export_bcf_dialog(&mut self) {
        if self.survey.bim_mesh.save_bcf_rx.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.survey.bim_mesh.save_bcf_rx = Some(rx);
        self.status_msg = "Choose export .bcfzip destination…".into();
        std::thread::spawn(move || {
            let out = rfd::FileDialog::new()
                .set_file_name("pointcloudcraft_issues.bcfzip")
                .add_filter("BCF Issues Archive", &["bcfzip"])
                .save_file();
            let _ = tx.send(out);
        });
    }

    pub(crate) fn poll_bim_mesh_bg(&mut self) {
        if let Some(rx) = &self.survey.bim_mesh.pick_mesh_rx {
            match rx.try_recv() {
                Ok(path_opt) => {
                    self.survey.bim_mesh.pick_mesh_rx = None;
                    if let Some(p) = path_opt {
                        match self.load_reference_mesh_into_scene(&p) {
                            Ok(msg) => {
                                self.survey.bim_mesh.show_window = true;
                                self.survey.bim_mesh.status = msg.clone();
                                self.survey.bim_mesh.last_error = None;
                                self.status_msg = msg;
                            }
                            Err(e) => {
                                self.survey.bim_mesh.last_error = Some(e.clone());
                                self.status_msg = format!("Mesh load failed: {}", e);
                            }
                        }
                    }
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.survey.bim_mesh.pick_mesh_rx = None;
                }
            }
        }
        if let Some(rx) = &self.survey.bim_mesh.save_bcf_rx {
            match rx.try_recv() {
                Ok(path_opt) => {
                    self.survey.bim_mesh.save_bcf_rx = None;
                    if let Some(p) = path_opt {
                        let out = if p.extension().is_none() {
                            p.with_extension("bcfzip")
                        } else {
                            p
                        };
                        let ver = self.survey.bim_mesh.bcf_version;
                        match self.run_active_bcf_export(&out, ver, "PointCloudCraft", 50) {
                            Ok((summary, _)) => {
                                let msg = format!(
                                    "Exported BCF {} ({} topics) to {}",
                                    summary.version,
                                    summary.topic_count,
                                    summary.path.display()
                                );
                                self.survey.bim_mesh.status = msg.clone();
                                self.survey.bim_mesh.last_error = None;
                                self.status_msg = msg;
                            }
                            Err(e) => {
                                self.survey.bim_mesh.last_error = Some(e.clone());
                                self.status_msg = format!("BCF export failed: {}", e);
                            }
                        }
                    }
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.survey.bim_mesh.save_bcf_rx = None;
                }
            }
        }
    }

    fn load_reference_mesh_into_scene(&mut self, path: &Path) -> Result<String, String> {
        let mesh = load_reference_mesh(path).map_err(|e| e.to_string())?;
        let msg = format!(
            "Loaded {} ({} tris, {} elems, {} warnings)",
            mesh.name,
            mesh.triangles.len(),
            mesh.elements.len(),
            mesh.warnings.len()
        );
        self.survey.bim_mesh.mesh = Some(mesh);
        self.survey.bim_mesh.mesh_path = Some(path.to_path_buf());
        self.survey.bim_mesh.diff_result = None;
        self.survey.bim_mesh.show_mesh_overlay = true;
        self.refresh_lines();
        Ok(msg)
    }

    fn run_active_mesh_diff(
        &mut self,
        tolerance: f64,
        max_distance: f64,
        apply_colormap: bool,
    ) -> Result<(), String> {
        let mesh = self
            .survey
            .bim_mesh
            .mesh
            .clone()
            .ok_or_else(|| "Load a reference mesh (.obj/.glb/.gltf/.ifc) first".to_string())?;
        let params = MeshDiffParams {
            tolerance,
            max_distance,
            ..Default::default()
        };
        let res =
            compute_cloud_to_mesh_diff(&self.cloud, &mesh, &params).map_err(|e| e.to_string())?;
        attach_mesh_diff_scalar_fields(&mut self.cloud, &res).map_err(|e| e.to_string())?;
        self.survey.scalar.invalidate_gpu_aux();
        self.survey.bim_mesh.tolerance = tolerance;
        self.survey.bim_mesh.max_distance = max_distance;
        self.survey.bim_mesh.status = format!(
            "Matched {} pts | RMSE {:.4} m | {:.1}% within ±{:.3} m | {} elems",
            res.summary.matched_count,
            res.summary.rmse,
            res.summary.within_tolerance_pct,
            res.summary.tolerance,
            res.summary.element_stats.len()
        );
        self.survey.bim_mesh.last_error = None;
        self.survey.bim_mesh.diff_result = Some(res);
        if apply_colormap {
            self.apply_mesh_diff_colormap();
        }
        Ok(())
    }

    fn apply_mesh_diff_colormap(&mut self) {
        let Some(res) = &self.survey.bim_mesh.diff_result else {
            return;
        };
        if !self.cloud.scalar_fields.contains_key("mesh_diff_signed") {
            return;
        }
        let span = (res.summary.tolerance * 3.0).max(1e-4);
        let _ = self.activate_scalar_field_display(
            "mesh_diff_signed",
            Some(ScalarColormap::Diverging),
            Some((-span, span)),
            true,
            false,
        );
        self.survey.bim_mesh.color_by_deviation = true;
        self.survey.diff.color_overlay_active = true;
    }

    fn run_active_bcf_export(
        &self,
        out_path: &Path,
        version: BcfVersion,
        author: &str,
        max_topics: usize,
    ) -> Result<(pcc_core::BcfExportSummary, PathBuf), String> {
        let topics = if let Some(diff) = &self.survey.bim_mesh.diff_result {
            bcf_topics_from_mesh_diff(diff, self.cloud.input_sha256.as_deref(), author, max_topics)
        } else {
            bcf_topics_from_qa_queue(
                &self.qa_queue,
                self.cloud.origin_world,
                self.cloud.input_sha256.as_deref(),
                author,
            )
        };
        let summary = export_bcfzip(out_path, &topics, version).map_err(|e| e.to_string())?;
        let receipt_path = receipt_path_for_export(&summary.path);
        let receipt = json!({
            "schema": "pcc.bcf_receipt.v1",
            "cloud_name": self.cloud.name,
            "cloud_sha256": self.cloud.input_sha256,
            "bcf": summary,
        });
        write_file_atomic(
            &receipt_path,
            &serde_json::to_vec_pretty(&receipt).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        Ok((summary, receipt_path))
    }

    pub(crate) fn draw_bim_mesh_window(&mut self, ctx: &egui::Context) {
        if !self.survey.bim_mesh.show_window {
            return;
        }
        let mut open = self.survey.bim_mesh.show_window;
        let frame = egui::Frame::window(&ctx.style())
            .fill(theme::PANEL_SURFACE)
            .stroke(egui::Stroke::new(1.0_f32, theme::BORDER_SUBTLE));
        egui::Window::new("BIM Reference Mesh & Deviation")
            .open(&mut open)
            .fade_in(false)
            .frame(frame)
            .default_pos([480.0, 96.0])
            .resizable(true)
            .default_width(430.0)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if ui.button("Load Reference Mesh / IFC…").clicked() {
                        self.open_reference_mesh_dialog();
                    }
                    let mut show = self.survey.bim_mesh.show_mesh_overlay;
                    if ui.checkbox(&mut show, "Show Wireframe").changed() {
                        self.survey.bim_mesh.show_mesh_overlay = show;
                        self.refresh_lines();
                    }
                });
                if let Some(m) = &self.survey.bim_mesh.mesh {
                    ui.label(
                        egui::RichText::new(format!(
                            "{} ({}) — {} tris, {} elements",
                            m.name,
                            m.source_format.to_ascii_uppercase(),
                            m.triangles.len(),
                            m.elements.len()
                        ))
                        .small(),
                    );
                    for w in &m.warnings {
                        ui.label(
                            egui::RichText::new(&w.message)
                                .small()
                                .color(theme::ACCENT_AMBER),
                        );
                    }
                }
                ui.separator();
                ui.horizontal(|ui| {
                    ui.label("Tolerance (m):");
                    ui.add(
                        egui::DragValue::new(&mut self.survey.bim_mesh.tolerance)
                            .speed(0.005)
                            .range(0.001..=5.0),
                    );
                    ui.label("Max dist (m):");
                    ui.add(
                        egui::DragValue::new(&mut self.survey.bim_mesh.max_distance)
                            .speed(0.1)
                            .range(0.05..=100.0),
                    );
                });
                ui.horizontal(|ui| {
                    let has_mesh = self.survey.bim_mesh.mesh.is_some();
                    if ui
                        .add_enabled(has_mesh, egui::Button::new("Run Cloud-to-Mesh Deviation"))
                        .clicked()
                    {
                        let tol = self.survey.bim_mesh.tolerance;
                        let md = self.survey.bim_mesh.max_distance;
                        if let Err(e) = self.run_active_mesh_diff(tol, md, true) {
                            self.survey.bim_mesh.last_error = Some(e);
                        }
                    }
                    if self.survey.bim_mesh.color_by_deviation && ui.button("Restore RGB").clicked()
                    {
                        self.restore_diff_rgba_if_active();
                        self.survey.bim_mesh.color_by_deviation = false;
                    }
                    if ui.button("Export BCF (.bcfzip)…").clicked() {
                        self.export_bcf_dialog();
                    }
                });
                ui.checkbox(
                    &mut self.survey.scalar.bake_rgb_on_export,
                    "Bake active colormap into RGB on export",
                );
                if !self.survey.bim_mesh.status.is_empty() {
                    ui.label(
                        egui::RichText::new(&self.survey.bim_mesh.status)
                            .small()
                            .color(theme::ACCENT_CYAN),
                    );
                }
                if let Some(err) = &self.survey.bim_mesh.last_error {
                    ui.label(egui::RichText::new(err).small().color(theme::ACCENT_ROSE));
                }
                if let Some(res) = &self.survey.bim_mesh.diff_result {
                    ui.separator();
                    ui.label(egui::RichText::new("Top Elements by Max |Deviation|").strong());
                    for es in res.summary.element_stats.iter().take(8) {
                        ui.label(
                            egui::RichText::new(format!(
                                "{} [{}] worst {:+.3}m | P95 {:.3}m | {:.1}% out",
                                es.name,
                                es.guid.as_deref().unwrap_or("no-guid"),
                                es.worst_signed_m,
                                es.p95_abs,
                                es.out_of_tolerance_pct
                            ))
                            .small(),
                        );
                    }
                }
            });
        self.survey.bim_mesh.show_window = open;
    }

    pub(crate) fn handle_rpc_load_mesh(&mut self, id: Value, params: &Value) -> Option<Value> {
        let Some(path) = params.get("path").and_then(|v| v.as_str()) else {
            return crate::rpc_tiles::rpc_err(
                &id,
                -32602,
                "Invalid params: expected string 'path'",
            );
        };
        match self.load_reference_mesh_into_scene(Path::new(path)) {
            Ok(_) => {
                let m = self.survey.bim_mesh.mesh.as_ref().unwrap();
                self.survey.bim_mesh.show_window = true;
                self.survey.bim_audit.show_window = false;
                self.survey.bim_sim.show_window = false;
                self.agent_toast = Some((
                    format!("Loaded mesh {} ({} tris)", m.name, m.triangles.len()),
                    Instant::now(),
                ));
                crate::rpc_tiles::rpc_ok(
                    &id,
                    json!({
                        "name": m.name,
                        "format": m.source_format,
                        "origin_world": m.origin_world.to_array(),
                        "vertex_count": m.vertices.len(),
                        "triangle_count": m.triangles.len(),
                        "element_count": m.elements.len(),
                        "warnings": m.warnings,
                    }),
                )
            }
            Err(e) => crate::rpc_tiles::rpc_err(&id, -32000, &e),
        }
    }

    pub(crate) fn handle_rpc_diff_mesh(&mut self, id: Value, params: &Value) -> Option<Value> {
        if let Some(mesh_path) = params.get("mesh").and_then(|v| v.as_str()) {
            if let Err(e) = self.load_reference_mesh_into_scene(Path::new(mesh_path)) {
                return crate::rpc_tiles::rpc_err(&id, -32000, &e);
            }
        }
        let tol = params
            .get("tolerance")
            .and_then(|v| v.as_f64())
            .unwrap_or(self.survey.bim_mesh.tolerance);
        let md = params
            .get("max_distance")
            .and_then(|v| v.as_f64())
            .unwrap_or(self.survey.bim_mesh.max_distance);
        let color = params
            .get("apply_colormap")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        if let Err(e) = self.run_active_mesh_diff(tol, md, color) {
            return crate::rpc_tiles::rpc_err(&id, -32000, &e);
        }
        self.survey.bim_mesh.show_window = true;
        self.survey.bim_audit.show_window = false;
        self.survey.bim_sim.show_window = false;
        let res = self.survey.bim_mesh.diff_result.as_ref().unwrap();
        let bcf = if let Some(bp) = params.get("bcf_out").and_then(|v| v.as_str()) {
            let ver = BcfVersion::parse_loose(
                params
                    .get("bcf_version")
                    .and_then(|v| v.as_str())
                    .unwrap_or("2.1"),
            );
            match self.run_active_bcf_export(Path::new(bp), ver, "PointCloudCraft", 50) {
                Ok((s, _)) => Some(s),
                Err(e) => return crate::rpc_tiles::rpc_err(&id, -32000, &e),
            }
        } else {
            None
        };
        crate::rpc_tiles::rpc_ok(
            &id,
            json!({
                "summary": res.summary,
                "qa_flag_count": res.qa_flags.len(),
                "bcf": bcf,
                "scalar_fields": ["mesh_diff_signed", "mesh_diff_abs", "mesh_diff_element_idx"],
                "active_scalar_field": self.cloud.active_scalar_field,
                "color_mode": match self.color_mode {
                    ColorMode::ScalarField => "scalar",
                    ColorMode::Rgb => "rgb",
                    ColorMode::Intensity => "intensity",
                    ColorMode::Elevation => "elevation",
                    ColorMode::AsprsClass => "asprs",
                },
            }),
        )
    }

    pub(crate) fn handle_rpc_export_bcf(&mut self, id: Value, params: &Value) -> Option<Value> {
        let Some(out_str) = params.get("out").and_then(|v| v.as_str()) else {
            return crate::rpc_tiles::rpc_err(&id, -32602, "Invalid params: expected string 'out'");
        };
        let ver = BcfVersion::parse_loose(
            params
                .get("version")
                .and_then(|v| v.as_str())
                .unwrap_or("2.1"),
        );
        let author = params
            .get("author")
            .and_then(|v| v.as_str())
            .unwrap_or("PointCloudCraft");
        let max_topics = params
            .get("max_topics")
            .and_then(|v| v.as_u64())
            .unwrap_or(50) as usize;
        match self.run_active_bcf_export(Path::new(out_str), ver, author, max_topics) {
            Ok((summary, receipt_path)) => crate::rpc_tiles::rpc_ok(
                &id,
                json!({
                    "bcf": summary,
                    "receipt_path": receipt_path.display().to_string(),
                }),
            ),
            Err(e) => crate::rpc_tiles::rpc_err(&id, -32000, &e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rpc_load_diff_mesh_and_export_bcf_roundtrip() {
        let mut app = crate::test_app(false);
        let dir = std::env::temp_dir().join(format!("pcc_ui_bim_mesh_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let b = &app.cloud.bounds;
        let obj_path = dir.join("ref_plane.obj");
        let ox = app.cloud.origin_world.x;
        let oy = app.cloud.origin_world.y;
        let oz = app.cloud.origin_world.z;
        let obj_world = format!(
            "o DemoRoad\nv {} {} {}\nv {} {} {}\nv {} {} {}\nv {} {} {}\nf 1 2 3 4\n",
            ox + b.min_local[0] as f64 - 5.0,
            oy + b.min_local[1] as f64 - 5.0,
            oz + b.min_local[2] as f64 + 0.2,
            ox + b.max_local[0] as f64 + 5.0,
            oy + b.min_local[1] as f64 - 5.0,
            oz + b.min_local[2] as f64 + 0.2,
            ox + b.max_local[0] as f64 + 5.0,
            oy + b.max_local[1] as f64 + 5.0,
            oz + b.min_local[2] as f64 + 0.2,
            ox + b.min_local[0] as f64 - 5.0,
            oy + b.max_local[1] as f64 + 5.0,
            oz + b.min_local[2] as f64 + 0.2,
        );
        std::fs::write(&obj_path, obj_world).unwrap();

        let load_resp = app
            .handle_rpc_load_mesh(json!(1), &json!({ "path": obj_path.to_str().unwrap() }))
            .unwrap();
        assert!(load_resp["error"].is_null(), "{}", load_resp);
        assert_eq!(load_resp["result"]["triangle_count"], 2);

        let orig_rgba: Vec<[u8; 4]> = app.cloud.points.iter().map(|p| p.rgba).collect();
        let bcf_path = dir.join("out.bcfzip");
        let diff_resp = app
            .handle_rpc_diff_mesh(
                json!(2),
                &json!({
                    "tolerance": 0.05,
                    "max_distance": 50.0,
                    "bcf_out": bcf_path.to_str().unwrap(),
                    "bcf_version": "3.0"
                }),
            )
            .unwrap();
        assert!(diff_resp["error"].is_null(), "{}", diff_resp);
        assert!(
            diff_resp["result"]["summary"]["matched_count"]
                .as_u64()
                .unwrap()
                > 0
        );
        assert_eq!(app.color_mode, ColorMode::ScalarField);
        assert_eq!(
            app.cloud.active_scalar_field.as_deref(),
            Some("mesh_diff_signed")
        );
        assert!(app.cloud.scalar_fields.contains_key("mesh_diff_signed"));
        assert!(app.cloud.scalar_fields.contains_key("mesh_diff_abs"));
        assert!(app
            .cloud
            .scalar_fields
            .contains_key("mesh_diff_element_idx"));
        let after_rgba: Vec<[u8; 4]> = app.cloud.points.iter().map(|p| p.rgba).collect();
        assert_eq!(
            after_rgba, orig_rgba,
            "mesh diff must not mutate live cloud RGB"
        );
        assert_eq!(diff_resp["result"]["color_mode"], "scalar");
        assert!(bcf_path.exists());

        let bcf2 = dir.join("out2.bcfzip");
        let exp_resp = app
            .handle_rpc_export_bcf(
                json!(3),
                &json!({ "out": bcf2.to_str().unwrap(), "version": "2.1" }),
            )
            .unwrap();
        assert!(exp_resp["error"].is_null(), "{}", exp_resp);
        assert!(bcf2.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
