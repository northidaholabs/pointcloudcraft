//! Desktop dialog and JSON-RPC handler (`pcc.export_ifc`) for `IFC4X3_ADD2` export.

use crate::PccApp;
use pcc_core::{
    export_ifc43, parse_linear_unit, receipt_path_for_export, write_file_atomic, IfcExportOptions,
    IfcFacilityKind,
};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::time::Instant;

#[derive(Default)]
pub(crate) struct BimExportState {
    pub(crate) save_ifc_rx: Option<Receiver<Option<PathBuf>>>,
}

impl BimExportState {
    pub(crate) fn has_bg_work(&self) -> bool {
        self.save_ifc_rx.is_some()
    }
}

impl PccApp {
    pub(crate) fn export_ifc_dialog(&mut self) {
        if self.loading.is_some() {
            self.status_msg = "Wait for point cloud load to finish before exporting".into();
            return;
        }
        if self.survey.bim_export.save_ifc_rx.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.survey.bim_export.save_ifc_rx = Some(rx);
        self.status_msg = "Choose export .ifc destination…".into();
        std::thread::spawn(move || {
            let out = rfd::FileDialog::new()
                .set_file_name("pointcloudcraft_export.ifc")
                .add_filter("IFC 4.3 STEP", &["ifc"])
                .save_file();
            if tx.send(out).is_err() {
                // UI closed before save dialog returned.
            }
        });
    }

    pub(crate) fn poll_bim_export_bg(&mut self) {
        let Some(rx) = &self.survey.bim_export.save_ifc_rx else {
            return;
        };
        let path_opt = match rx.try_recv() {
            Ok(v) => v,
            Err(mpsc::TryRecvError::Empty) => return,
            Err(mpsc::TryRecvError::Disconnected) => {
                self.survey.bim_export.save_ifc_rx = None;
                return;
            }
        };
        self.survey.bim_export.save_ifc_rx = None;
        let Some(out_path) = path_opt else {
            return;
        };
        let final_path = if out_path.extension().is_none() {
            out_path.with_extension("ifc")
        } else {
            out_path
        };
        match self.run_active_ifc_export(&final_path, IfcFacilityKind::Road, None, None, None) {
            Ok(summary) => {
                self.status_msg = format!(
                    "Exported IFC 4.3 ({} entities, {} features) to {}",
                    summary.entity_count,
                    summary.feature_count,
                    summary.path.display()
                );
            }
            Err(err) => {
                self.status_msg = format!("IFC export failed: {}", err);
            }
        }
    }

    fn run_active_ifc_export(
        &self,
        out_path: &Path,
        facility_kind: IfcFacilityKind,
        project_name: Option<String>,
        export_unit_override: Option<pcc_core::LinearUnit>,
        crs_override: Option<String>,
    ) -> Result<pcc_core::IfcExportSummary, String> {
        let dxf_doc = Self::build_export_dxf_document(
            &self.cloud,
            &self.qa_queue,
            self.overlay_dxf.as_ref(),
            &self.drafted_polylines,
            &self.added_points,
            &self.feature_reviews,
        )
        .ok();
        let opts = IfcExportOptions {
            project_name: project_name.unwrap_or_else(|| self.cloud.name.clone()),
            facility_kind,
            source_unit: self.units.effective_source_unit(),
            export_unit: export_unit_override.or(self.units.export_unit),
            crs_override: crs_override.or_else(|| self.units.crs_label_override.clone()),
            receipt_sha256: self.cloud.input_sha256.clone(),
        };
        let summary = export_ifc43(
            out_path,
            Some(&self.cloud),
            self.surface.surface.as_ref(),
            self.survey.corridor.alignment.as_ref(),
            dxf_doc.as_ref(),
            Some(&self.qa_queue),
            &opts,
        )
        .map_err(|e| e.to_string())?;
        let receipt_path = receipt_path_for_export(&summary.path);
        let receipt = json!({
            "schema": "pcc.ifc_receipt.v1",
            "ifc_schema": summary.schema,
            "output_file": summary.path.display().to_string(),
            "output_sha256": summary.sha256,
            "entity_count": summary.entity_count,
            "surface_vertices": summary.surface_vertices,
            "surface_faces": summary.surface_faces,
            "alignment_segments": summary.alignment_segments,
            "feature_count": summary.feature_count,
            "unit": summary.unit,
            "crs": summary.crs,
            "map_conversion_origin": summary.map_conversion_origin,
            "registration": self.cloud.registration,
        });
        let receipt_bytes = serde_json::to_vec_pretty(&receipt).map_err(|e| e.to_string())?;
        write_file_atomic(&receipt_path, &receipt_bytes).map_err(|e| e.to_string())?;
        Ok(summary)
    }

    pub(crate) fn handle_rpc_export_ifc(&mut self, id: Value, params: &Value) -> Option<Value> {
        let Some(out_str) = params.get("out").and_then(|v| v.as_str()) else {
            return crate::rpc_tiles::rpc_err(&id, -32602, "Invalid params: expected string 'out'");
        };
        let facility_kind = match params.get("facility").and_then(|v| v.as_str()) {
            None => IfcFacilityKind::Road,
            Some(raw) => match IfcFacilityKind::from_str_loose(raw) {
                Some(k) => k,
                None => {
                    return crate::rpc_tiles::rpc_err(
                        &id,
                        -32602,
                        "Invalid 'facility': expected road|facility",
                    );
                }
            },
        };
        let export_unit = match params.get("units").and_then(|v| v.as_str()) {
            None => None,
            Some(raw) => match parse_linear_unit(raw) {
                Ok(u) => Some(u),
                Err(e) => {
                    return crate::rpc_tiles::rpc_err(&id, -32602, &e.to_string());
                }
            },
        };
        let project_name = params
            .get("project_name")
            .and_then(|v| v.as_str())
            .map(String::from);
        let crs_override = params.get("crs").and_then(|v| v.as_str()).map(String::from);
        match self.run_active_ifc_export(
            Path::new(out_str),
            facility_kind,
            project_name,
            export_unit,
            crs_override,
        ) {
            Ok(summary) => {
                let receipt_path = receipt_path_for_export(&summary.path);
                self.agent_toast = Some((
                    format!("Exported IFC 4.3 ({} entities)", summary.entity_count),
                    Instant::now(),
                ));
                crate::rpc_tiles::rpc_ok(
                    &id,
                    json!({
                        "ifc_schema": summary.schema,
                        "path": summary.path.display().to_string(),
                        "sha256": summary.sha256,
                        "receipt_path": receipt_path.display().to_string(),
                        "entity_count": summary.entity_count,
                        "surface_vertices": summary.surface_vertices,
                        "surface_faces": summary.surface_faces,
                        "alignment_segments": summary.alignment_segments,
                        "feature_count": summary.feature_count,
                        "unit": summary.unit,
                        "crs": summary.crs,
                        "map_conversion_origin": summary.map_conversion_origin,
                    }),
                )
            }
            Err(e) => crate::rpc_tiles::rpc_err(&id, -32000, &e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rpc_export_ifc_writes_valid_step_and_receipt_and_validates_args() {
        let mut app = crate::test_app(false);
        let bad = app
            .handle_rpc_export_ifc(json!(1), &json!({}))
            .expect("sync error response");
        assert_eq!(bad["error"]["code"], -32602);

        let dir = std::env::temp_dir().join(format!("pcc_ui_ifc_rpc_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let out_ifc = dir.join("rpc_demo.ifc");

        let resp = app
            .handle_rpc_export_ifc(
                json!(2),
                &json!({
                    "out": out_ifc.to_str().unwrap(),
                    "units": "us-ft",
                    "crs": "EPSG:26911",
                    "facility": "road",
                }),
            )
            .expect("sync ok response");
        assert!(resp["error"].is_null(), "unexpected error: {}", resp);
        let res = &resp["result"];
        assert_eq!(res["ifc_schema"], "IFC4X3_ADD2");
        assert_eq!(res["unit"], "us-ft");
        assert!(res["feature_count"].as_u64().unwrap_or(0) > 0);

        let step = std::fs::read_to_string(&out_ifc).unwrap();
        assert!(step.contains("FILE_SCHEMA(('IFC4X3_ADD2'))"));
        assert!(step.contains("IFCMAPCONVERSION("));
        assert!(step.contains("US SURVEY FOOT"));

        let rec_path = PathBuf::from(res["receipt_path"].as_str().unwrap());
        let rec: Value = serde_json::from_slice(&std::fs::read(&rec_path).unwrap()).unwrap();
        assert_eq!(rec["schema"], "pcc.ifc_receipt.v1");
        assert_eq!(rec["output_sha256"], res["sha256"]);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
