//! Compact GUI modal & action helper for Pure-Rust Cloth Simulation Filter (CSF) bare-earth
//! ground classification (`ASPRS Class 2` vs non-ground, undoable via `FenceUndoData`).

use crate::panels::fence_tool::{FenceUndoData, FenceUndoEntry};
use crate::theme;
use crate::viewport::compute_class_counts;
use crate::workspace::MAX_UNDO_HISTORY;
use crate::PccApp;
use eframe::egui;
use pcc_core::{
    capture_fence_class_snapshot, classify_ground_csf_in_place, classify_ground_csf_no_deltas,
    CsfParams, GroundClassifyResult,
};

#[derive(Default)]
pub(crate) struct GroundPanelState {
    pub(crate) show_window: bool,
    pub(crate) params: CsfParams,
    pub(crate) respect_slice: bool,
    pub(crate) status: String,
    pub(crate) last_error: Option<String>,
}

impl PccApp {
    /// Run CSF bare-earth ground classification in place with full `UndoSnapshot` support.
    ///
    /// Uses compact 1 B/pt `FullClassSnapshot` for clouds > 200k points (respecting the 64 MB
    /// undo budget) and exact `FenceDelta`s for smaller clouds.
    pub(crate) fn run_ground_classify_csf(
        &mut self,
        params: CsfParams,
        respect_slice: bool,
    ) -> Result<GroundClassifyResult, String> {
        if self.loading.is_some() {
            return Err("Wait for point cloud load to finish before classifying ground".into());
        }
        if self.cloud.points.is_empty() {
            return Err("Point cloud is empty".into());
        }
        let slice_bounds =
            (respect_slice && self.slice.enabled).then_some((self.slice.min, self.slice.max));

        let use_snapshot = self.cloud.points.len() > 200_000;
        let result = if use_snapshot {
            let snap = capture_fence_class_snapshot(&self.cloud.points);
            let res = classify_ground_csf_no_deltas(&mut self.cloud, &params, slice_bounds)
                .map_err(|e| e.to_string())?;
            let entry = FenceUndoEntry {
                data: FenceUndoData::FullClassSnapshot(snap),
                changed_noise_mask_bit: None,
            };
            let snapshot = self.capture_undo_snapshot(Some(entry));
            self.undo_stack.push(snapshot);
            if self.undo_stack.len() > MAX_UNDO_HISTORY {
                self.undo_stack.remove(0);
            }
            self.redo_stack.clear();
            res
        } else {
            let mut res = classify_ground_csf_in_place(&mut self.cloud, &params, slice_bounds)
                .map_err(|e| e.to_string())?;
            let deltas = std::mem::take(&mut res.deltas);
            let entry = FenceUndoEntry {
                data: FenceUndoData::Deltas(deltas),
                changed_noise_mask_bit: None,
            };
            let snapshot = self.capture_undo_snapshot(Some(entry));
            self.undo_stack.push(snapshot);
            if self.undo_stack.len() > MAX_UNDO_HISTORY {
                self.undo_stack.remove(0);
            }
            self.redo_stack.clear();
            res
        };

        self.class_counts = compute_class_counts(&self.cloud.points);
        self.invalidate_after_cloud_geometry_change();
        let msg = format!(
            "CSF classified {} Ground (2) / {} Non-Ground in {} iters ({}×{} cloth)",
            result.ground_count,
            result.non_ground_count,
            result.iterations_run,
            result.cloth_dims[0],
            result.cloth_dims[1]
        );
        self.survey.ground.status = msg.clone();
        self.survey.ground.last_error = None;
        self.status_msg = msg;
        Ok(result)
    }

    pub(crate) fn draw_ground_classify_window(&mut self, ctx: &egui::Context) {
        if !self.survey.ground.show_window {
            return;
        }
        let mut open = self.survey.ground.show_window;
        let mut run_clicked = false;
        let mut undo_clicked = false;
        let mut isolate_ground = false;

        egui::Window::new("Bare-Earth Ground Classifier (CSF)")
            .order(theme::DIALOG_ORDER)
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .frame(theme::modal_frame())
            .default_width(390.0)
            .show(ctx, |ui| {
                ui.label(
                    egui::RichText::new(
                        "Pure-Rust Cloth Simulation Filter (Zhang et al. 2016) — classifies raw scans into ASPRS Ground (2) vs Non-Ground without reordering points.",
                    )
                    .small()
                    .color(theme::TEXT_SECONDARY),
                );
                ui.add_space(6.0);

                egui::Grid::new("csf_params_grid")
                    .num_columns(2)
                    .spacing([12.0, 6.0])
                    .show(ui, |ui| {
                        ui.label("Cloth resolution");
                        ui.add(
                            egui::DragValue::new(&mut self.survey.ground.params.cloth_resolution)
                                .range(0.1..=25.0)
                                .speed(0.1)
                                .fixed_decimals(2),
                        );
                        ui.end_row();

                        ui.label("Rigidness");
                        ui.horizontal(|ui| {
                            for (val, label) in [(1u8, "1 Steep"), (2, "2 Relief"), (3, "3 Flat")] {
                                ui.selectable_value(
                                    &mut self.survey.ground.params.rigidness,
                                    val,
                                    label,
                                );
                            }
                        });
                        ui.end_row();

                        ui.label("Class threshold");
                        ui.add(
                            egui::DragValue::new(&mut self.survey.ground.params.class_threshold)
                                .range(0.05..=10.0)
                                .speed(0.05)
                                .fixed_decimals(2),
                        );
                        ui.end_row();

                        ui.label("Max iterations");
                        ui.add(
                            egui::DragValue::new(&mut self.survey.ground.params.max_iterations)
                                .range(20..=2000)
                                .speed(10.0),
                        );
                        ui.end_row();

                        ui.label("Non-ground class");
                        ui.add(
                            egui::DragValue::new(&mut self.survey.ground.params.non_ground_class)
                                .range(0..=31),
                        );
                        ui.end_row();
                    });

                ui.checkbox(
                    &mut self.survey.ground.params.slope_smooth,
                    "Slope smoothing post-pass",
                );
                ui.checkbox(
                    &mut self.survey.ground.params.preserve_existing_non_ground,
                    "Preserve existing non-ground classes (> 2)",
                );
                ui.checkbox(
                    &mut self.survey.ground.respect_slice,
                    "Restrict to active 3D slice box",
                );

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui
                        .add(theme::accent_button(
                            "Run CSF",
                            theme::ACCENT_CYAN,
                            theme::INK_ON_CYAN,
                        ))
                        .clicked()
                    {
                        run_clicked = true;
                    }
                    if ui
                        .add_enabled(!self.undo_stack.is_empty(), theme::pill_button("Undo", false))
                        .clicked()
                    {
                        undo_clicked = true;
                    }
                    if self.class_counts[2] > 0
                        && ui
                            .add(theme::pill_button("Isolate Ground (2)", false))
                            .clicked()
                    {
                        isolate_ground = true;
                    }
                });

                if let Some(err) = &self.survey.ground.last_error {
                    ui.add_space(4.0);
                    ui.label(egui::RichText::new(err).small().color(theme::ACCENT_ROSE));
                } else if !self.survey.ground.status.is_empty() {
                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new(&self.survey.ground.status)
                            .small()
                            .color(theme::ACCENT_EMERALD),
                    );
                }
            });

        self.survey.ground.show_window = open;
        if run_clicked {
            let params = self.survey.ground.params.clone();
            let respect = self.survey.ground.respect_slice;
            if let Err(e) = self.run_ground_classify_csf(params, respect) {
                self.survey.ground.last_error = Some(e);
            }
        }
        if undo_clicked {
            self.undo();
            self.class_counts = compute_class_counts(&self.cloud.points);
            self.invalidate_after_cloud_geometry_change();
        }
        if isolate_ground {
            self.class_mask = 1u32 << 2;
            self.sync_gcp_class_mask();
        }
    }
}
