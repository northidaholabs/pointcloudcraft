//! Shared container for v1.2 Survey, Earthwork, Corridor & Inspection engineering windows.
//!
//! Kept as a single `survey` field on `PccApp` so `crates/pcc-ui/src/main.rs` stays well
//! under the 600-line non-test ratchet across all v1.2 stacked PRs.

use crate::panels::align_panel::AlignPanelState;
use crate::panels::bim_audit::BimAuditState;
use crate::panels::bim_export::BimExportState;
use crate::panels::bim_mesh::{append_bim_mesh_overlay_lines, BimMeshState};
use crate::panels::bim_sim::BimSimState;
use crate::panels::clearance_panel::{append_clearance_overlay_lines, ClearancePanelState};
use crate::panels::corridor_panel::{append_corridor_overlay_lines, CorridorPanelState};
use crate::panels::diff_panel::DiffPanelState;
use crate::panels::ground_panel::GroundPanelState;
use crate::panels::raster_panel::RasterPanelState;
use crate::panels::scalar_field_panel::ScalarFieldPanelState;
use crate::panels::subsample_panel::SubsamplePanelState;
use crate::panels::volume_panel::{append_volume_heatmap_lines, VolumePanelState};
use crate::PccApp;
use eframe::egui;
use pcc_render::LineVertexGpu;
use std::sync::Arc;

#[derive(Default)]
pub(crate) struct SurveyEngineeringState {
    pub(crate) ground: GroundPanelState,
    pub(crate) align: AlignPanelState,
    pub(crate) volume: VolumePanelState,
    pub(crate) diff: DiffPanelState,
    pub(crate) corridor: CorridorPanelState,
    pub(crate) clearance: ClearancePanelState,
    pub(crate) raster: RasterPanelState,
    pub(crate) subsample: SubsamplePanelState,
    pub(crate) bim_audit: BimAuditState,
    pub(crate) bim_export: BimExportState,
    pub(crate) bim_mesh: BimMeshState,
    pub(crate) bim_sim: BimSimState,
    pub(crate) scalar: ScalarFieldPanelState,
}

impl SurveyEngineeringState {
    pub(crate) fn has_bg_work(&self) -> bool {
        self.align.has_bg_work()
            || self.volume.has_bg_work()
            || self.diff.has_bg_work()
            || self.corridor.has_bg_work()
            || self.clearance.has_bg_work()
            || self.raster.has_bg_work()
            || self.bim_audit.has_bg_work()
            || self.bim_export.has_bg_work()
            || self.bim_mesh.has_bg_work()
            || self.bim_sim.has_bg_work()
    }

    pub(crate) fn reset_for_new_cloud(&mut self) {
        self.ground.status.clear();
        self.align.reset_for_new_cloud();
        self.volume.reset_for_new_cloud();
        self.diff.reset_for_new_cloud();
        self.corridor.reset_for_new_cloud();
        self.clearance.reset_for_new_cloud();
        self.bim_mesh.reset_for_new_cloud();
        self.scalar.reset_for_new_cloud();
    }

    pub(crate) fn refresh_pair_pick_after_cloud_change(&mut self) {
        if self.align.pair.show_window {
            self.align.pair.reference_local = None;
        }
    }
}

impl PccApp {
    pub(crate) fn poll_survey_engineering(&mut self) {
        self.poll_align_bg();
        self.poll_pair_pick_bg();
        self.poll_volume_bg();
        self.poll_diff_bg();
        self.poll_corridor_bg();
        self.poll_clearance_bg();
        self.poll_raster_bg();
        self.poll_bim_audit_bg();
        self.poll_bim_export_bg();
        self.poll_bim_mesh_bg();
        self.poll_bim_sim_bg();
    }

    pub(crate) fn draw_survey_engineering_windows(&mut self, ctx: &egui::Context) {
        self.draw_ascii_mapping_dialog(ctx);
        self.draw_ground_classify_window(ctx);
        self.draw_align_window(ctx);
        self.draw_pair_pick_window(ctx);
        self.draw_volume_window(ctx);
        self.draw_diff_window(ctx);
        self.draw_corridor_window(ctx);
        self.draw_clearance_window(ctx);
        self.draw_raster_window(ctx);
        self.draw_subsample_window(ctx);
        self.draw_crop_segment_windows(ctx);
        self.draw_bim_audit_window(ctx);
        self.draw_bim_mesh_window(ctx);
        self.draw_bim_sim_window(ctx);
        self.draw_scalar_field_window(ctx);
        self.draw_camera_path_window(ctx);
    }

    pub(crate) fn with_survey_overlays(&self, base: Arc<[LineVertexGpu]>) -> Arc<[LineVertexGpu]> {
        let with_vol = append_volume_heatmap_lines(
            base,
            &self.cloud,
            self.survey.volume.result.as_ref(),
            self.survey.volume.show_heatmap,
        );
        let with_corr = append_corridor_overlay_lines(
            with_vol,
            &self.cloud,
            self.survey.corridor.alignment.as_ref(),
            self.survey.corridor.session.as_ref(),
            self.survey.corridor.active_station,
            self.survey.corridor.show_overlay,
        );
        let with_clr = append_clearance_overlay_lines(
            with_corr,
            &self.cloud,
            self.survey.clearance.report.as_ref(),
            self.survey.clearance.show_overlay,
        );
        append_bim_mesh_overlay_lines(
            with_clr,
            &self.cloud,
            self.survey.bim_mesh.mesh.as_ref(),
            self.survey.bim_mesh.show_mesh_overlay,
        )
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
        if self.survey.align.pair.show_window {
            self.rebuild_pair_pick_reference_local();
            self.refresh_pair_pick_gpu();
        }
    }
}
