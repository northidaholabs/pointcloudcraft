//! Survey modal for writing a subsampled cloud while leaving the source unchanged.

use crate::theme;
use crate::viewport::compute_class_counts;
use crate::workspace::MAX_UNDO_HISTORY;
use crate::PccApp;
use eframe::egui;
use pcc_core::{
    subsample_loaded_cloud_to_path, PointCloud, SubsampleMethod, DEFAULT_SUBSAMPLE_SEED,
};
use std::path::PathBuf;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SubsampleUiMethod {
    RandomCount,
    RandomPercent,
    Spatial,
    Voxel,
}

pub(crate) struct SubsamplePanelState {
    pub(crate) show_window: bool,
    pub(crate) method: SubsampleUiMethod,
    pub(crate) count: usize,
    pub(crate) percent: f64,
    pub(crate) min_distance: f64,
    pub(crate) voxel_size: f64,
    pub(crate) seed: u64,
    pub(crate) out_path: String,
    pub(crate) status: String,
    pub(crate) last_error: Option<String>,
}

impl Default for SubsamplePanelState {
    fn default() -> Self {
        Self {
            show_window: false,
            method: SubsampleUiMethod::RandomCount,
            count: 100_000,
            percent: 10.0,
            min_distance: 0.10,
            voxel_size: 0.25,
            seed: DEFAULT_SUBSAMPLE_SEED,
            out_path: String::new(),
            status: String::new(),
            last_error: None,
        }
    }
}

impl SubsamplePanelState {
    pub(crate) fn method_params(&self) -> Result<SubsampleMethod, String> {
        let method = match self.method {
            SubsampleUiMethod::RandomCount => SubsampleMethod::RandomCount {
                count: self.count,
                seed: self.seed,
            },
            SubsampleUiMethod::RandomPercent => SubsampleMethod::RandomPercent {
                percent: self.percent,
                seed: self.seed,
            },
            SubsampleUiMethod::Spatial => SubsampleMethod::Spatial {
                min_distance: self.min_distance,
            },
            SubsampleUiMethod::Voxel => SubsampleMethod::Voxel {
                voxel_size: self.voxel_size,
            },
        };
        method.validate().map_err(|e| e.to_string())
    }
}

impl PccApp {
    pub(crate) fn apply_subsample(
        &mut self,
        method: SubsampleMethod,
        out_path: Option<PathBuf>,
    ) -> Result<pcc_core::SubsampleStats, String> {
        if self.loading.is_some() {
            return Err("Wait for point cloud load to finish before subsampling".into());
        }
        if self.cloud.points.is_empty() && self.copc.source.is_none() {
            return Err("Point cloud is empty".into());
        }
        let previous = self.cloud.clone();
        let (next, file_res) = subsample_loaded_cloud_to_path(
            &self.cloud_for_subsample(),
            out_path.as_deref(),
            method,
        )
        .map_err(|e| e.to_string())?;
        let mut snapshot = self.capture_undo_snapshot(None);
        snapshot.cloud_restore = Some(previous);
        self.undo_stack.push(snapshot);
        if self.undo_stack.len() > MAX_UNDO_HISTORY {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
        self.copc.reset();
        self.cloud = next;
        self.class_counts = compute_class_counts(&self.cloud.points);
        self.invalidate_after_cloud_geometry_change();
        let msg = if file_res.out_path.as_os_str().is_empty() {
            format!(
                "Subsampled {} to {} points. Source cloud unchanged.",
                file_res.stats.input_count, file_res.stats.output_count
            )
        } else {
            format!(
                "Wrote {} points to {}. Source cloud unchanged.",
                file_res.stats.output_count,
                file_res.out_path.display()
            )
        };
        self.survey.subsample.status = msg.clone();
        self.survey.subsample.last_error = None;
        self.status_msg = msg;
        Ok(file_res.stats)
    }

    fn cloud_for_subsample(&self) -> PointCloud {
        let mut cloud = self.cloud.clone();
        if self.tiles.records.len() > 1 {
            // Composite tiles are already merged in memory; do not stream only the first file.
            cloud.source_path = None;
            return cloud;
        }
        if let Some(src) = self.copc.source.as_ref() {
            cloud.source_path = Some(src.path.clone());
        }
        cloud
    }

    pub(crate) fn restore_subsample_undo(&mut self, cloud: Option<PointCloud>) {
        if let Some(cloud) = cloud {
            self.copc.reset();
            self.cloud = cloud;
            self.class_counts = compute_class_counts(&self.cloud.points);
            self.invalidate_after_cloud_geometry_change();
        }
    }

    pub(crate) fn draw_subsample_window(&mut self, ctx: &egui::Context) {
        if !self.survey.subsample.show_window {
            return;
        }
        let mut open = self.survey.subsample.show_window;
        let mut run_clicked = false;
        egui::Window::new("Subsample Cloud")
            .order(theme::DIALOG_ORDER)
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .frame(theme::modal_frame())
            .default_width(420.0)
            .show(ctx, |ui| {
                ui.label(
                    egui::RichText::new(
                        "Write a new thinned cloud and leave the source unchanged. Random keeps a target count or percent. Spatial keeps points at least the given spacing apart. Voxel keeps one return per voxel.",
                    )
                    .small()
                    .color(theme::TEXT_SECONDARY),
                );
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.selectable_value(
                        &mut self.survey.subsample.method,
                        SubsampleUiMethod::RandomCount,
                        "Random count",
                    );
                    ui.selectable_value(
                        &mut self.survey.subsample.method,
                        SubsampleUiMethod::RandomPercent,
                        "Random percent",
                    );
                    ui.selectable_value(
                        &mut self.survey.subsample.method,
                        SubsampleUiMethod::Spatial,
                        "Spatial",
                    );
                    ui.selectable_value(
                        &mut self.survey.subsample.method,
                        SubsampleUiMethod::Voxel,
                        "Voxel",
                    );
                });
                ui.add_space(6.0);
                egui::Grid::new("subsample_params_grid")
                    .num_columns(2)
                    .spacing([12.0, 6.0])
                    .show(ui, |ui| {
                        match self.survey.subsample.method {
                            SubsampleUiMethod::RandomCount => {
                                ui.label("Target count");
                                ui.add(egui::DragValue::new(&mut self.survey.subsample.count).range(1..=50_000_000));
                                ui.end_row();
                                ui.label("Seed");
                                ui.add(egui::DragValue::new(&mut self.survey.subsample.seed));
                                ui.end_row();
                            }
                            SubsampleUiMethod::RandomPercent => {
                                ui.label("Percent");
                                ui.add(
                                    egui::DragValue::new(&mut self.survey.subsample.percent)
                                        .range(0.01..=100.0)
                                        .speed(0.1)
                                        .fixed_decimals(2),
                                );
                                ui.end_row();
                                ui.label("Seed");
                                ui.add(egui::DragValue::new(&mut self.survey.subsample.seed));
                                ui.end_row();
                            }
                            SubsampleUiMethod::Spatial => {
                                ui.label("Minimum spacing");
                                ui.add(
                                    egui::DragValue::new(&mut self.survey.subsample.min_distance)
                                        .range(0.001..=1000.0)
                                        .speed(0.01)
                                        .fixed_decimals(3),
                                );
                                ui.end_row();
                            }
                            SubsampleUiMethod::Voxel => {
                                ui.label("Voxel size");
                                ui.add(
                                    egui::DragValue::new(&mut self.survey.subsample.voxel_size)
                                        .range(0.001..=1000.0)
                                        .speed(0.01)
                                        .fixed_decimals(3),
                                );
                                ui.end_row();
                            }
                        }
                        ui.label("Output path");
                        ui.text_edit_singleline(&mut self.survey.subsample.out_path);
                        ui.end_row();
                    });
                ui.add_space(8.0);
                if ui.button("Write subsampled cloud").clicked() {
                    run_clicked = true;
                }
                if !self.survey.subsample.status.is_empty() {
                    ui.label(&self.survey.subsample.status);
                }
                if let Some(err) = &self.survey.subsample.last_error {
                    ui.label(egui::RichText::new(err).small().color(theme::ACCENT_ROSE));
                }
            });
        self.survey.subsample.show_window = open;
        if run_clicked {
            match self.survey.subsample.method_params() {
                Ok(method) => {
                    let out = {
                        let raw = self.survey.subsample.out_path.trim();
                        if raw.is_empty() {
                            default_subsample_out(&self.cloud)
                        } else {
                            Some(PathBuf::from(raw))
                        }
                    };
                    if let Err(e) = self.apply_subsample(method, out) {
                        self.survey.subsample.last_error = Some(e.clone());
                        self.status_msg = e;
                    }
                }
                Err(e) => {
                    self.survey.subsample.last_error = Some(e.clone());
                    self.status_msg = e;
                }
            }
        }
    }
}

fn default_subsample_out(cloud: &PointCloud) -> Option<PathBuf> {
    let src = cloud.source_path.as_ref()?;
    let stem = src.file_stem()?.to_str()?;
    let parent = src.parent().unwrap_or_else(|| std::path::Path::new("."));
    Some(parent.join(format!("{stem}_subsampled.laz")))
}
