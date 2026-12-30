//! Shared container for v1.2 Survey, Earthwork, Corridor & Inspection engineering windows.
//!
//! Kept as a single `survey` field on `PccApp` so `crates/pcc-ui/src/main.rs` stays well
//! under the 600-line non-test ratchet across all v1.2 stacked PRs.

use crate::panels::align_panel::AlignPanelState;
use crate::panels::ground_panel::GroundPanelState;
use crate::PccApp;
use eframe::egui;

#[derive(Default)]
pub(crate) struct SurveyEngineeringState {
    pub(crate) ground: GroundPanelState,
    pub(crate) align: AlignPanelState,
}

impl SurveyEngineeringState {
    pub(crate) fn has_bg_work(&self) -> bool {
        self.align.has_bg_work()
    }

    pub(crate) fn reset_for_new_cloud(&mut self) {
        self.ground.status.clear();
        self.align.reset_for_new_cloud();
    }
}

impl PccApp {
    pub(crate) fn poll_survey_engineering(&mut self) {
        self.poll_align_bg();
    }

    pub(crate) fn draw_survey_engineering_windows(&mut self, ctx: &egui::Context) {
        self.draw_ground_classify_window(ctx);
        self.draw_align_window(ctx);
    }

    pub(crate) fn invalidate_after_cloud_geometry_change(&mut self) {
        self.invalidate_spatial_index();
        self.profile_cache = None;
        self.profile_queued_key = None;
        self.pending_gpu_upload = Some(std::sync::Arc::clone(&self.cloud.points));
        self.pending_gpu_lod_rebuild = None;
        self.schedule_spatial_index_build();
        self.recompute_gcp_residuals();
        self.refresh_lines();
    }
}
