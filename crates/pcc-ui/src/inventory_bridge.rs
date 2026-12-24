use crate::PccApp;
use pcc_core::{
    discover_sibling_artifacts, input_sha256_mismatches, ExtractionArtifacts, ProcessedInventory,
    ProcessedRunRecord,
};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

impl PccApp {
    pub(crate) fn record_extraction_in_inventory(
        &mut self,
        artifacts: &ExtractionArtifacts,
        final_receipt_path: Option<PathBuf>,
        input_sha256: Option<String>,
        summary: String,
    ) {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let rec = ProcessedRunRecord {
            timestamp_unix: ts,
            workflow: artifacts.workflow.job_type().to_string(),
            workflow_label: artifacts.workflow.display_name().to_string(),
            is_local: artifacts.is_local,
            job_id: artifacts.job_id.clone(),
            cloud_path: artifacts.source_path.clone(),
            input_sha256,
            dxf_path: artifacts.dxf_path.clone(),
            qa_json_path: artifacts.qa_json_path.clone(),
            asprs_grid_path: artifacts.asprs_grid_path.clone(),
            receipt_path: final_receipt_path.or_else(|| artifacts.receipt_path.clone()),
            summary,
        };
        if let Some(inv_path) = self.inventory_path.as_deref() {
            if let Err(e) = ProcessedInventory::record_and_save(inv_path, rec) {
                let note = format!(" (inventory warning: {})", e);
                self.narrow_ai_last_msg.push_str(&note);
                self.status_msg.push_str(&note);
            }
        }
        self.refresh_inventory();
    }

    pub(crate) fn refresh_inventory(&mut self) {
        if let Some(path) = self.inventory_path.as_deref() {
            if let Ok(inv) = ProcessedInventory::load(path) {
                self.inventory_runs = inv.runs;
            }
        }
    }

    pub(crate) fn check_prior_artifacts_for_open_cloud(&mut self) {
        self.pending_prior_artifacts = None;
        let Some(src) = self.cloud.source_path.clone() else {
            return;
        };
        if let Some((queued_path, expected_sha, queued_art)) =
            self.queued_artifacts_for_cloud.take()
        {
            if queued_path == src {
                if input_sha256_mismatches(
                    expected_sha.as_deref(),
                    self.cloud.input_sha256.as_deref(),
                ) {
                    let msg = format!(
                        "Refused to overlay prior results for {}: input SHA-256 mismatch",
                        src.display()
                    );
                    self.narrow_ai_last_msg = msg.clone();
                    self.status_msg = msg;
                    return;
                }
                self.apply_extraction_artifacts(queued_art);
                return;
            }
        }
        let inv = self
            .inventory_path
            .as_deref()
            .and_then(|p| ProcessedInventory::load(p).ok());
        self.pending_prior_artifacts =
            discover_sibling_artifacts(&src, self.cloud.input_sha256.as_deref(), inv.as_ref());
    }

    pub(crate) fn load_pending_prior_artifacts(&mut self) {
        if let Some(artifacts) = self.pending_prior_artifacts.take() {
            self.apply_extraction_artifacts(artifacts);
        }
    }

    pub(crate) fn open_inventory_run(&mut self, rec: ProcessedRunRecord) {
        let artifacts = rec.to_extraction_artifacts();
        self.show_narrow_ai = false;
        if self.cloud.source_path.as_deref() == Some(rec.cloud_path.as_path()) {
            if input_sha256_mismatches(
                rec.input_sha256.as_deref(),
                self.cloud.input_sha256.as_deref(),
            ) {
                self.queued_artifacts_for_cloud = None;
                let msg = format!(
                    "Refused to overlay prior results for {}: input SHA-256 mismatch",
                    rec.cloud_path.display()
                );
                self.narrow_ai_last_msg = msg.clone();
                self.status_msg = msg;
                return;
            }
            self.apply_extraction_artifacts(artifacts);
        } else {
            self.queued_artifacts_for_cloud =
                Some((rec.cloud_path.clone(), rec.input_sha256.clone(), artifacts));
            self.load_cloud_path(rec.cloud_path);
        }
    }
}
