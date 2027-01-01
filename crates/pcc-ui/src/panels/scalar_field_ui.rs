//! Desktop `egui` panel for inspecting and editing lossless `ScalarField`s.

use crate::panels::scalar_field_panel::{default_clamp_for_field, ScalarCalcUiOp};
use crate::theme;
use crate::PccApp;
use eframe::egui;
use pcc_core::{ScalarColormap, ScalarOp};
use pcc_render::ColorMode;

impl PccApp {
    pub(crate) fn draw_scalar_field_window(&mut self, ctx: &egui::Context) {
        if !self.survey.scalar.show_window {
            return;
        }
        self.sync_scalar_state_for_active_field(false);
        let mut open = self.survey.scalar.show_window;
        let field_names: Vec<String> = self.cloud.scalar_fields.keys().cloned().collect();
        let active_name = self.cloud.active_scalar_field.clone();

        let mut pick_field: Option<String> = None;
        let mut delete_field: Option<String> = None;
        let mut trigger_filter = false;
        let mut trigger_calc = false;
        let mut reset_p2_p98 = false;
        let mut reset_full = false;
        let mut reset_sym = false;

        egui::Window::new("Scalar Fields")
            .order(theme::DIALOG_ORDER)
            .open(&mut open)
            .collapsible(true)
            .resizable(true)
            .frame(theme::modal_frame())
            .default_width(420.0)
            .show(ctx, |ui| {
                if field_names.is_empty() {
                    ui.label(
                        egui::RichText::new(
                            "No scalar fields attached. Load LAS Extra Bytes / PLY / ASCII scalars or run Surface / BIM Deviation.",
                        )
                        .small()
                        .color(theme::TEXT_SECONDARY),
                    );
                    return;
                }

                ui.horizontal(|ui| {
                    ui.label("Field:");
                    let selected_label = active_name
                        .as_deref()
                        .and_then(|k| self.cloud.scalar_fields.get(k))
                        .map(|sf| {
                            format!(
                                "{} ({}, {}/{})",
                                sf.name,
                                sf.values.type_name(),
                                sf.valid_count,
                                sf.values.len()
                            )
                        })
                        .unwrap_or_else(|| "Select…".into());
                    egui::ComboBox::from_id_salt("pcc_scalar_field_picker")
                        .selected_text(selected_label)
                        .width(240.0)
                        .show_ui(ui, |ui| {
                            for name in &field_names {
                                let Some(sf) = self.cloud.scalar_fields.get(name) else {
                                    continue;
                                };
                                let unit_s = sf
                                    .unit
                                    .as_deref()
                                    .map(|u| format!(" [{u}]"))
                                    .unwrap_or_default();
                                let lbl = format!(
                                    "{} ({}, {}/{}){}",
                                    sf.name,
                                    sf.values.type_name(),
                                    sf.valid_count,
                                    sf.values.len(),
                                    unit_s
                                );
                                if ui
                                    .selectable_label(active_name.as_deref() == Some(name), lbl)
                                    .clicked()
                                {
                                    pick_field = Some(name.clone());
                                }
                            }
                        });
                    if let Some(cur) = &active_name {
                        if ui.small_button("Delete").clicked() {
                            delete_field = Some(cur.clone());
                        }
                    }
                });

                let lens_on = self.color_mode == ColorMode::ScalarField;
                ui.horizontal(|ui| {
                    let toggle_lbl = if lens_on {
                        "Scalar Lens: ON"
                    } else {
                        "Enable Scalar Lens"
                    };
                    if ui.add(theme::pill_button(toggle_lbl, lens_on)).clicked() {
                        if lens_on {
                            self.color_mode = if self.cloud.has_rgb {
                                ColorMode::Rgb
                            } else {
                                ColorMode::Elevation
                            };
                        } else {
                            self.color_mode = ColorMode::ScalarField;
                        }
                    }
                    egui::ComboBox::from_id_salt("pcc_scalar_cmap_picker")
                        .selected_text(self.survey.scalar.colormap.as_str())
                        .width(120.0)
                        .show_ui(ui, |ui| {
                            for cm in [
                                ScalarColormap::Viridis,
                                ScalarColormap::Cividis,
                                ScalarColormap::Turbo,
                                ScalarColormap::Diverging,
                                ScalarColormap::Grayscale,
                            ] {
                                ui.selectable_value(
                                    &mut self.survey.scalar.colormap,
                                    cm,
                                    cm.as_str(),
                                );
                            }
                        });
                });

                if let Some(sf) = active_name
                    .as_deref()
                    .and_then(|k| self.cloud.scalar_fields.get(k))
                {
                    let hist = sf.histogram(24);
                    let (rect, _) = ui.allocate_exact_size(
                        egui::vec2(ui.available_width().max(240.0), 68.0),
                        egui::Sense::hover(),
                    );
                    let painter = ui.painter_at(rect);
                    painter.rect_filled(rect, 3.0, theme::VOID_CANVAS);
                    let max_c = (*hist.counts.iter().max().unwrap_or(&1)).max(1) as f32;
                    let bw = rect.width() / hist.counts.len().max(1) as f32;
                    let lo = self.survey.scalar.clamp_min;
                    let hi = self.survey.scalar.clamp_max;
                    let span = (hi - lo).max(1e-12);
                    for (i, &c) in hist.counts.iter().enumerate() {
                        let mid = (hist.bin_edges[i] + hist.bin_edges[i + 1]) * 0.5;
                        let t = ((mid - lo) / span).clamp(0.0, 1.0) as f32;
                        let rgba = self.survey.scalar.colormap.sample_rgba(t);
                        let h = (c as f32 / max_c) * (rect.height() - 6.0);
                        let bar = egui::Rect::from_min_max(
                            egui::pos2(rect.left() + i as f32 * bw + 1.0, rect.bottom() - h),
                            egui::pos2(rect.left() + (i + 1) as f32 * bw - 1.0, rect.bottom()),
                        );
                        painter.rect_filled(
                            bar,
                            1.0,
                            egui::Color32::from_rgb(rgba[0], rgba[1], rgba[2]),
                        );
                    }
                    let hspan = (sf.max - sf.min).max(1e-12);
                    for bound in [lo, hi] {
                        let fx = ((bound - sf.min) / hspan).clamp(0.0, 1.0) as f32;
                        let x = rect.left() + fx * rect.width();
                        painter.line_segment(
                            [egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom())],
                            egui::Stroke::new(1.5_f32, theme::ACCENT_CYAN),
                        );
                    }

                    ui.horizontal(|ui| {
                        ui.label("Min:");
                        ui.add(
                            egui::DragValue::new(&mut self.survey.scalar.clamp_min)
                                .speed(((sf.max - sf.min).abs() * 0.005).max(1e-4)),
                        );
                        ui.label("Max:");
                        ui.add(
                            egui::DragValue::new(&mut self.survey.scalar.clamp_max)
                                .speed(((sf.max - sf.min).abs() * 0.005).max(1e-4)),
                        );
                        if self.survey.scalar.clamp_max < self.survey.scalar.clamp_min {
                            self.survey.scalar.clamp_max = self.survey.scalar.clamp_min;
                        }
                        if ui.small_button("P2–P98").clicked() {
                            reset_p2_p98 = true;
                        }
                        if ui.small_button("Full").clicked() {
                            reset_full = true;
                        }
                        if ui.small_button("Sym ±").clicked() {
                            reset_sym = true;
                        }
                    });
                    ui.label(
                        egui::RichText::new(format!(
                            "Stats: min {:.4} · max {:.4} · P2 {:.4} · P98 {:.4} · invalid {}",
                            sf.min, sf.max, sf.p2, sf.p98, hist.invalid_count
                        ))
                        .small()
                        .monospace()
                        .color(theme::TEXT_SECONDARY),
                    );
                }

                ui.checkbox(
                    &mut self.survey.scalar.bake_rgb_on_export,
                    "Bake active colormap into RGB on export",
                );

                ui.separator();
                ui.collapsing("Filter by Range", |ui| {
                    ui.horizontal(|ui| {
                        ui.label("Min:");
                        ui.add(egui::DragValue::new(&mut self.survey.scalar.filter_min).speed(0.01));
                        ui.label("Max:");
                        ui.add(egui::DragValue::new(&mut self.survey.scalar.filter_max).speed(0.01));
                        ui.checkbox(&mut self.survey.scalar.filter_include_nodata, "No-data");
                    });
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut self.survey.scalar.filter_assign_class, "Assign ASPRS");
                        if self.survey.scalar.filter_assign_class {
                            ui.add(
                                egui::DragValue::new(&mut self.survey.scalar.filter_target_class)
                                    .range(0..=31),
                            );
                        }
                        if ui.button("Apply Filter").clicked() {
                            trigger_filter = true;
                        }
                    });
                });

                ui.collapsing("Scalar Arithmetic", |ui| {
                    ui.horizontal(|ui| {
                        egui::ComboBox::from_id_salt("pcc_scalar_calc_op")
                            .selected_text(self.survey.scalar.calc_op.label())
                            .show_ui(ui, |ui| {
                                for op in [
                                    ScalarCalcUiOp::Add,
                                    ScalarCalcUiOp::Sub,
                                    ScalarCalcUiOp::Scale,
                                    ScalarCalcUiOp::Clamp,
                                    ScalarCalcUiOp::AddField,
                                    ScalarCalcUiOp::SubField,
                                ] {
                                    ui.selectable_value(
                                        &mut self.survey.scalar.calc_op,
                                        op,
                                        op.label(),
                                    );
                                }
                            });
                    });
                    match self.survey.scalar.calc_op {
                        ScalarCalcUiOp::Add | ScalarCalcUiOp::Sub | ScalarCalcUiOp::Scale => {
                            ui.horizontal(|ui| {
                                ui.label("Value:");
                                ui.add(
                                    egui::DragValue::new(&mut self.survey.scalar.calc_value)
                                        .speed(0.05),
                                );
                            });
                        }
                        ScalarCalcUiOp::Clamp => {
                            ui.horizontal(|ui| {
                                ui.label("Min:");
                                ui.add(
                                    egui::DragValue::new(&mut self.survey.scalar.calc_clamp_min)
                                        .speed(0.05),
                                );
                                ui.label("Max:");
                                ui.add(
                                    egui::DragValue::new(&mut self.survey.scalar.calc_clamp_max)
                                        .speed(0.05),
                                );
                            });
                        }
                        ScalarCalcUiOp::AddField | ScalarCalcUiOp::SubField => {
                            ui.horizontal(|ui| {
                                ui.label("Other:");
                                egui::ComboBox::from_id_salt("pcc_scalar_other_field")
                                    .selected_text(&self.survey.scalar.calc_other_field)
                                    .show_ui(ui, |ui| {
                                        for name in &field_names {
                                            ui.selectable_value(
                                                &mut self.survey.scalar.calc_other_field,
                                                name.clone(),
                                                name,
                                            );
                                        }
                                    });
                            });
                        }
                    }
                    ui.horizontal(|ui| {
                        ui.label("Output:");
                        ui.text_edit_singleline(&mut self.survey.scalar.calc_out_field);
                        if ui.button("Compute").clicked() {
                            trigger_calc = true;
                        }
                    });
                });

                if let Some(err) = &self.survey.scalar.last_error {
                    ui.label(egui::RichText::new(err).small().color(theme::ACCENT_ROSE));
                } else if !self.survey.scalar.status.is_empty() {
                    ui.label(
                        egui::RichText::new(&self.survey.scalar.status)
                            .small()
                            .color(theme::TEXT_SECONDARY),
                    );
                }
            });

        self.survey.scalar.show_window = open;
        if let Some(name) = pick_field {
            if let Err(e) = self.activate_scalar_field_display(&name, None, None, true, true) {
                self.survey.scalar.last_error = Some(e);
            }
        }
        if let Some(name) = delete_field {
            if let Err(e) = self.delete_scalar_field(&name) {
                self.survey.scalar.last_error = Some(e);
            }
        }
        if reset_p2_p98 || reset_full || reset_sym {
            if let Some(sf) = active_name
                .as_deref()
                .and_then(|k| self.cloud.scalar_fields.get(k))
            {
                if reset_p2_p98 {
                    let (lo, hi) = default_clamp_for_field(sf.min, sf.max, sf.p2, sf.p98);
                    self.survey.scalar.clamp_min = lo;
                    self.survey.scalar.clamp_max = hi;
                } else if reset_full {
                    self.survey.scalar.clamp_min = sf.min;
                    self.survey.scalar.clamp_max = sf.max;
                } else {
                    let a = sf.min.abs().max(sf.max.abs()).max(1e-6);
                    self.survey.scalar.clamp_min = -a;
                    self.survey.scalar.clamp_max = a;
                }
            }
        }
        if trigger_filter {
            if let Some(field) = self.cloud.active_scalar_field.clone() {
                let assign = self
                    .survey
                    .scalar
                    .filter_assign_class
                    .then_some(self.survey.scalar.filter_target_class);
                if let Err(e) = self.run_scalar_filter(
                    &field,
                    self.survey.scalar.filter_min,
                    self.survey.scalar.filter_max,
                    self.survey.scalar.filter_include_nodata,
                    assign,
                ) {
                    self.survey.scalar.last_error = Some(e);
                }
            }
        }
        if trigger_calc {
            if let Some(field) = self.cloud.active_scalar_field.clone() {
                let op = match self.survey.scalar.calc_op {
                    ScalarCalcUiOp::Add => ScalarOp::AddScalar(self.survey.scalar.calc_value),
                    ScalarCalcUiOp::Sub => ScalarOp::SubScalar(self.survey.scalar.calc_value),
                    ScalarCalcUiOp::Scale => ScalarOp::Scale(self.survey.scalar.calc_value),
                    ScalarCalcUiOp::Clamp => ScalarOp::Clamp {
                        min: self.survey.scalar.calc_clamp_min,
                        max: self.survey.scalar.calc_clamp_max,
                    },
                    ScalarCalcUiOp::AddField => {
                        ScalarOp::AddField(self.survey.scalar.calc_other_field.clone())
                    }
                    ScalarCalcUiOp::SubField => {
                        ScalarOp::SubField(self.survey.scalar.calc_other_field.clone())
                    }
                };
                let out_name = self.survey.scalar.calc_out_field.clone();
                if let Err(e) = self.run_scalar_calc(&field, op, &out_name) {
                    self.survey.scalar.last_error = Some(e);
                }
            }
        }
    }
}
