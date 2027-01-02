//! Desktop modal and live JSON-RPC handler (`pcc.ifc_audit`) for IFC / IDS 1.0 pre-flight auditing.

use crate::theme;
use crate::PccApp;
use eframe::egui;
use pcc_core::{
    audit_ifc_file, bcf_topics_from_ifc_audit, export_bcfzip, render_ifc_audit_html,
    write_file_atomic, BcfVersion, IfcAuditOptions, IfcAuditReport,
};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::time::Instant;

#[derive(Default)]
pub(crate) struct BimAuditState {
    pub(crate) show_window: bool,
    pub(crate) ifc_path: Option<PathBuf>,
    pub(crate) ids_path: Option<PathBuf>,
    pub(crate) expected_unit: String,
    pub(crate) report: Option<IfcAuditReport>,
    pub(crate) status: String,
    pub(crate) last_error: Option<String>,
    pick_ifc_rx: Option<Receiver<Option<PathBuf>>>,
    pick_ids_rx: Option<Receiver<Option<PathBuf>>>,
    save_html_rx: Option<Receiver<Option<PathBuf>>>,
    save_bcf_rx: Option<Receiver<Option<PathBuf>>>,
}

impl BimAuditState {
    pub(crate) fn has_bg_work(&self) -> bool {
        self.pick_ifc_rx.is_some()
            || self.pick_ids_rx.is_some()
            || self.save_html_rx.is_some()
            || self.save_bcf_rx.is_some()
    }
}

impl PccApp {
    pub(crate) fn poll_bim_audit_bg(&mut self) {
        if let Some(rx) = &self.survey.bim_audit.pick_ifc_rx {
            if let Ok(opt) = rx.try_recv() {
                self.survey.bim_audit.pick_ifc_rx = None;
                if let Some(p) = opt {
                    self.survey.bim_audit.ifc_path = Some(p);
                }
            }
        }
        if let Some(rx) = &self.survey.bim_audit.pick_ids_rx {
            if let Ok(opt) = rx.try_recv() {
                self.survey.bim_audit.pick_ids_rx = None;
                if let Some(p) = opt {
                    self.survey.bim_audit.ids_path = Some(p);
                }
            }
        }
        if let Some(rx) = &self.survey.bim_audit.save_html_rx {
            if let Ok(opt) = rx.try_recv() {
                self.survey.bim_audit.save_html_rx = None;
                if let (Some(p), Some(rep)) = (opt, &self.survey.bim_audit.report) {
                    match write_file_atomic(&p, render_ifc_audit_html(rep).as_bytes()) {
                        Ok(()) => {
                            self.survey.bim_audit.status =
                                format!("Saved HTML report to {}", p.display());
                        }
                        Err(e) => self.survey.bim_audit.last_error = Some(e.to_string()),
                    }
                }
            }
        }
        if let Some(rx) = &self.survey.bim_audit.save_bcf_rx {
            if let Ok(opt) = rx.try_recv() {
                self.survey.bim_audit.save_bcf_rx = None;
                if let (Some(p), Some(rep)) = (opt, &self.survey.bim_audit.report) {
                    let topics = bcf_topics_from_ifc_audit(rep, "PointCloudCraft", 50);
                    match export_bcfzip(&p, &topics, BcfVersion::V2_1) {
                        Ok(s) => {
                            self.survey.bim_audit.status =
                                format!("Exported {} BCF topics to {}", s.topic_count, p.display());
                        }
                        Err(e) => self.survey.bim_audit.last_error = Some(e.to_string()),
                    }
                }
            }
        }
    }

    pub(crate) fn run_ifc_audit_into_state(
        &mut self,
        ifc_path: &Path,
        ids_path: Option<&Path>,
        expected_unit: Option<String>,
    ) -> Result<IfcAuditReport, String> {
        let rep = audit_ifc_file(
            ifc_path,
            &IfcAuditOptions {
                ids_path: ids_path.map(Path::to_path_buf),
                expected_unit: expected_unit.filter(|s| !s.trim().is_empty()),
                max_issues_per_rule: 50,
            },
        )
        .map_err(|e| e.to_string())?;
        self.survey.bim_audit.ifc_path = Some(ifc_path.to_path_buf());
        self.survey.bim_audit.ids_path = ids_path.map(Path::to_path_buf);
        self.survey.bim_audit.status = format!(
            "{} — {} | {} entities, {} products, {} failures",
            rep.ifc_schema,
            if rep.passed { "PASS" } else { "FAIL" },
            rep.entity_count,
            rep.product_count,
            rep.total_failures
        );
        self.survey.bim_audit.last_error = None;
        self.survey.bim_audit.report = Some(rep.clone());
        Ok(rep)
    }

    pub(crate) fn draw_bim_audit_window(&mut self, ctx: &egui::Context) {
        if !self.survey.bim_audit.show_window {
            return;
        }
        let mut open = self.survey.bim_audit.show_window;
        let frame = egui::Frame::window(&ctx.style())
            .fill(theme::PANEL_SURFACE)
            .stroke(egui::Stroke::new(1.0_f32, theme::BORDER_SUBTLE));
        egui::Window::new("IFC / IDS 1.0 Pre-Flight Audit")
            .open(&mut open)
            .fade_in(false)
            .frame(frame)
            .default_pos([260.0, 140.0])
            .resizable(true)
            .default_width(460.0)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if ui.button("Select IFC…").clicked() {
                        let (tx, rx) = mpsc::channel();
                        self.survey.bim_audit.pick_ifc_rx = Some(rx);
                        std::thread::spawn(move || {
                            if let Err(err) = tx.send(
                                rfd::FileDialog::new()
                                    .add_filter("IFC STEP", &["ifc"])
                                    .pick_file(),
                            ) {
                                eprintln!("pcc dialog: receiver dropped: {err}");
                            }
                        });
                    }
                    if ui.button("Select IDS 1.0…").clicked() {
                        let (tx, rx) = mpsc::channel();
                        self.survey.bim_audit.pick_ids_rx = Some(rx);
                        std::thread::spawn(move || {
                            if let Err(err) = tx.send(
                                rfd::FileDialog::new()
                                    .add_filter("buildingSMART IDS", &["ids", "xml"])
                                    .pick_file(),
                            ) {
                                eprintln!("pcc dialog: receiver dropped: {err}");
                            }
                        });
                    }
                    ui.label("Unit:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.survey.bim_audit.expected_unit)
                            .desired_width(60.0)
                            .hint_text("m|us-ft"),
                    );
                });
                if let Some(p) = &self.survey.bim_audit.ifc_path {
                    ui.label(egui::RichText::new(format!("IFC: {}", p.display())).small());
                }
                if let Some(p) = &self.survey.bim_audit.ids_path {
                    ui.label(egui::RichText::new(format!("IDS: {}", p.display())).small());
                }
                ui.horizontal(|ui| {
                    let ready = self.survey.bim_audit.ifc_path.is_some();
                    if ui
                        .add_enabled(ready, egui::Button::new("Run Audit"))
                        .clicked()
                    {
                        if let Some(ifc) = self.survey.bim_audit.ifc_path.clone() {
                            let ids = self.survey.bim_audit.ids_path.clone();
                            let unit = Some(self.survey.bim_audit.expected_unit.clone());
                            if let Err(e) =
                                self.run_ifc_audit_into_state(&ifc, ids.as_deref(), unit)
                            {
                                self.survey.bim_audit.last_error = Some(e);
                            }
                        }
                    }
                    let has_rep = self.survey.bim_audit.report.is_some();
                    if ui
                        .add_enabled(has_rep, egui::Button::new("Export HTML…"))
                        .clicked()
                    {
                        let (tx, rx) = mpsc::channel();
                        self.survey.bim_audit.save_html_rx = Some(rx);
                        std::thread::spawn(move || {
                            if let Err(err) = tx.send(
                                rfd::FileDialog::new()
                                    .set_file_name("ifc_audit_report.html")
                                    .add_filter("HTML", &["html"])
                                    .save_file(),
                            ) {
                                eprintln!("pcc dialog: receiver dropped: {err}");
                            }
                        });
                    }
                    if ui
                        .add_enabled(has_rep, egui::Button::new("Export BCF…"))
                        .clicked()
                    {
                        let (tx, rx) = mpsc::channel();
                        self.survey.bim_audit.save_bcf_rx = Some(rx);
                        std::thread::spawn(move || {
                            if let Err(err) = tx.send(
                                rfd::FileDialog::new()
                                    .set_file_name("ifc_audit_issues.bcfzip")
                                    .add_filter("BCF", &["bcfzip"])
                                    .save_file(),
                            ) {
                                eprintln!("pcc dialog: receiver dropped: {err}");
                            }
                        });
                    }
                });
                if !self.survey.bim_audit.status.is_empty() {
                    let col = if self
                        .survey
                        .bim_audit
                        .report
                        .as_ref()
                        .is_some_and(|r| r.passed)
                    {
                        theme::ACCENT_CYAN
                    } else {
                        theme::ACCENT_AMBER
                    };
                    ui.label(
                        egui::RichText::new(&self.survey.bim_audit.status)
                            .small()
                            .color(col),
                    );
                }
                if let Some(err) = &self.survey.bim_audit.last_error {
                    ui.label(egui::RichText::new(err).small().color(theme::ACCENT_ROSE));
                }
                if let Some(rep) = &self.survey.bim_audit.report {
                    ui.separator();
                    ui.label(egui::RichText::new("Structural Hygiene").strong());
                    if rep.hygiene_findings.is_empty() {
                        ui.label(egui::RichText::new("No hygiene violations").small());
                    } else {
                        for h in &rep.hygiene_findings {
                            ui.label(
                                egui::RichText::new(format!(
                                    "[{}] {} ({}): {}",
                                    h.severity, h.rule, h.count, h.message
                                ))
                                .small(),
                            );
                        }
                    }
                    if !rep.ids_results.is_empty() {
                        ui.separator();
                        ui.label(egui::RichText::new("IDS 1.0 Specifications").strong());
                        for s in &rep.ids_results {
                            ui.label(
                                egui::RichText::new(format!(
                                    "{}: {}/{} passed ({} failed)",
                                    s.name, s.passed_count, s.applicable_count, s.failed_count
                                ))
                                .small(),
                            );
                        }
                    }
                }
            });
        self.survey.bim_audit.show_window = open;
    }

    pub(crate) fn handle_rpc_ifc_audit(&mut self, id: Value, params: &Value) -> Option<Value> {
        let Some(ifc_str) = params.get("ifc").and_then(|v| v.as_str()) else {
            return crate::rpc_tiles::rpc_err(&id, -32602, "Invalid params: expected string 'ifc'");
        };
        let ids_path = params.get("ids").and_then(|v| v.as_str()).map(Path::new);
        let expected_unit = params
            .get("expected_unit")
            .and_then(|v| v.as_str())
            .map(String::from);
        match self.run_ifc_audit_into_state(Path::new(ifc_str), ids_path, expected_unit) {
            Ok(rep) => {
                self.survey.bim_audit.show_window = true;
                self.survey.bim_mesh.show_window = false;
                self.survey.bim_sim.show_window = false;
                self.agent_toast = Some((
                    format!(
                        "IFC audit {}: {} failures",
                        if rep.passed { "PASS" } else { "FAIL" },
                        rep.total_failures
                    ),
                    Instant::now(),
                ));
                crate::rpc_tiles::rpc_ok(&id, json!(rep))
            }
            Err(e) => crate::rpc_tiles::rpc_err(&id, -32000, &e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rpc_ifc_audit_validates_args_and_reports_hygiene_and_ids() {
        let mut app = crate::test_app(false);
        let bad = app.handle_rpc_ifc_audit(json!(1), &json!({})).unwrap();
        assert_eq!(bad["error"]["code"], -32602);

        let dir = std::env::temp_dir().join(format!("pcc_ui_ifc_audit_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ifc = dir.join("model.ifc");
        std::fs::write(
            &ifc,
            "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4X3_ADD2'));\nENDSEC;\nDATA;\n\
             #1=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);\n\
             #2=IFCUNITASSIGNMENT((#1));\n\
             #10=IFCSITE('0000000000000000000001',$,'Site',$,$,$,$,$,.ELEMENT.,$,$,$,$,$);\n\
             #11=IFCSLAB('1111111111111111111111',$,'DeckA',$,$,$,$,$,.FLOOR.);\n\
             #12=IFCSLAB('1111111111111111111111',$,'DeckB',$,$,$,$,$,.FLOOR.);\n\
             ENDSEC;\nEND-ISO-10303-21;\n",
        )
        .unwrap();
        let resp = app
            .handle_rpc_ifc_audit(
                json!(2),
                &json!({ "ifc": ifc.to_str().unwrap(), "expected_unit": "us-ft" }),
            )
            .unwrap();
        assert!(resp["error"].is_null(), "{}", resp);
        assert_eq!(resp["result"]["schema"], "pcc.ifc_audit.v1");
        assert_eq!(resp["result"]["passed"], false);
        assert!(resp["result"]["total_failures"].as_u64().unwrap() >= 3);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
