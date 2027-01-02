use crate::theme;
use crate::viewport::format_top_bar_cloud_badge;
use crate::PccApp;
use eframe::egui;
use pcc_core::{
    convert_scale_factor, parse_linear_unit, validate_crs_label, CrsInfo, LinearUnit,
    ERR_INVALID_CRS_LABEL, ERR_INVALID_EXPORT_UNITS, ERR_INVALID_SOURCE_UNITS,
    ERR_UNKNOWN_SOURCE_UNITS_FOR_EXPORT, SET_UNITS_PARAM_CRS_LABEL, SET_UNITS_PARAM_EXPORT,
    SET_UNITS_PARAM_SOURCE,
};
use serde_json::{json, Value};
use std::time::Instant;

/// Non-mutating CRS and linear-unit override state.
///
/// The original cloud header [`CrsInfo`] is preserved in `base_crs` so clearing an override
/// always restores the exact header metadata without touching raw point data or files on disk.
#[derive(Debug, Clone)]
pub(crate) struct UnitsState {
    pub(crate) show_popover: bool,
    pub(crate) unit_override: Option<LinearUnit>,
    pub(crate) export_unit: Option<LinearUnit>,
    pub(crate) crs_label_override: Option<String>,
    pub(crate) crs_label_draft: String,
    pub(crate) label_error: Option<String>,
    pub(crate) base_crs: CrsInfo,
}

impl UnitsState {
    pub(crate) fn new(base_crs: &CrsInfo) -> Self {
        Self {
            show_popover: false,
            unit_override: None,
            export_unit: None,
            crs_label_override: None,
            crs_label_draft: String::new(),
            label_error: None,
            base_crs: base_crs.clone(),
        }
    }

    pub(crate) fn reset_for_cloud(&mut self, base_crs: CrsInfo) {
        *self = Self::new(&base_crs);
    }

    pub(crate) fn effective_source_unit(&self) -> Option<LinearUnit> {
        self.unit_override
            .or_else(|| LinearUnit::from_crs_units_opt(&self.base_crs.units))
    }

    pub(crate) fn has_override(&self) -> bool {
        self.unit_override.is_some()
            || self.export_unit.is_some()
            || self.crs_label_override.is_some()
    }

    pub(crate) fn effective_crs(&self) -> CrsInfo {
        let mut crs = self.base_crs.clone();
        if let Some(u) = self.unit_override {
            let base_unit = LinearUnit::from_crs_units_opt(&self.base_crs.units);
            let unit_differs = base_unit != Some(u);
            crs.units = u.short_unit().to_string();
            if unit_differs {
                // Never pair a base WKT (e.g. metric) with overridden coordinate units (e.g. us-ft).
                crs.wkt = None;
            }
            if let Some(lbl) = &self.crs_label_override {
                crs.label = lbl.clone();
            } else if unit_differs {
                crs.label = format!(
                    "{} (units overridden: {} → {})",
                    self.base_crs.label,
                    self.base_crs.units,
                    u.short_unit()
                );
            }
        } else if let Some(lbl) = &self.crs_label_override {
            crs.label = lbl.clone();
        }
        crs
    }

    pub(crate) fn export_scale_factor(&self) -> Option<f64> {
        match (self.effective_source_unit(), self.export_unit) {
            (Some(src), Some(dst)) => Some(convert_scale_factor(src, dst)),
            (_, None) => Some(1.0),
            (None, Some(_)) => None,
        }
    }
}

/// Compact, non-redundant top-bar CRS/units badge string.
///
/// Keeps `UnitsState::effective_crs()` unchanged for receipts, popover, and RPC while preventing
/// the verbose `(units overridden: ...)` suffix from widening the top-bar chip at 1280×720.
pub(crate) fn format_units_chip_badge(
    point_count: usize,
    base_crs: &CrsInfo,
    effective_crs: &CrsInfo,
    unit_override: Option<LinearUnit>,
    export_unit: Option<LinearUnit>,
    crs_label_override: Option<&str>,
) -> String {
    let raw_label = crs_label_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| base_crs.label.trim());
    let has_override = unit_override.is_some()
        || export_unit.is_some()
        || crs_label_override.is_some_and(|s| !s.trim().is_empty());
    let compact_label = if has_override && raw_label.eq_ignore_ascii_case("Local / Unknown CRS") {
        "Local CRS"
    } else {
        raw_label
    };
    let mut badge = format_top_bar_cloud_badge(point_count, compact_label, &effective_crs.units);
    if let Some(exp) = export_unit {
        badge.push_str(&format!(" -> {}", exp.short_unit()));
    }
    badge
}

impl PccApp {
    pub(crate) fn reset_units_for_new_cloud(&mut self, base_crs: CrsInfo) {
        self.units.reset_for_cloud(base_crs);
    }

    pub(crate) fn apply_unit_settings(
        &mut self,
        unit_override: Option<LinearUnit>,
        export_unit: Option<LinearUnit>,
        crs_label_override: Option<String>,
    ) {
        self.units.unit_override = unit_override;
        self.units.export_unit = export_unit;
        self.units.crs_label_draft = crs_label_override.clone().unwrap_or_default();
        self.units.crs_label_override = crs_label_override;
        self.units.label_error = None;
        self.cloud.crs = self.units.effective_crs();
    }

    pub(crate) fn validate_workspace_crs_label(
        label: Option<&str>,
    ) -> Result<Option<String>, String> {
        Ok(label
            .map(validate_crs_label)
            .transpose()
            .map_err(|e| format!("Invalid workspace CRS label: {}", e))?
            .filter(|s| !s.is_empty()))
    }

    pub(crate) fn save_workspace_to_path(&self, path: &std::path::Path) -> Result<(), String> {
        Self::validate_workspace_path(path)?;
        let ws = crate::workspace::WorkspaceState {
            version: 1,
            source_path: self.cloud.source_path.clone(),
            camera_target: self.camera.target.to_array(),
            camera_distance: self.camera.distance,
            camera_yaw: self.camera.yaw,
            camera_pitch: self.camera.pitch,
            class_mask: self.class_mask,
            show_grid: self.show_grid,
            overlay_hidden_layers: self.overlay_hidden_layers.clone(),
            qa_queue: self.qa_queue.clone(),
            drafted_polylines: self.drafted_polylines.clone(),
            added_points: self.added_points.clone(),
            feature_reviews: self.feature_reviews.clone(),
            custom_layers: self.custom_layers.clone(),
            unit_override: self.units.unit_override,
            export_unit: self.units.export_unit,
            crs_label_override: self.units.crs_label_override.clone(),
            viewpoints: self.camera_path.viewpoints.clone(),
        };
        let body = serde_json::to_string_pretty(&ws).map_err(|e| e.to_string())?;
        pcc_core::write_file_atomic(path, body.as_bytes())
            .map_err(|e| format!("Failed to write workspace: {}", e))
    }

    pub(crate) fn insert_units_state(&self, state: &mut Value) {
        if let Some(m) = state.as_object_mut() {
            m.insert(
                "unit_override".into(),
                json!(self.units.unit_override.map(LinearUnit::canonical_token)),
            );
            m.insert(
                "export_unit".into(),
                json!(self.units.export_unit.map(LinearUnit::canonical_token)),
            );
            m.insert(
                "crs_label_override".into(),
                json!(self.units.crs_label_override),
            );
        }
    }

    pub(crate) fn draw_units_chip(&mut self, ui: &mut egui::Ui) {
        let is_unknown = self.units.effective_source_unit().is_none();
        let has_override = self.units.has_override();
        let stroke_col = if self.units.show_popover {
            theme::BORDER_CYAN_ACTIVE
        } else if is_unknown || has_override {
            theme::ACCENT_AMBER
        } else {
            theme::BORDER_HAIRLINE
        };
        let badge_col = if is_unknown || has_override {
            theme::ACCENT_AMBER
        } else {
            theme::TEXT_SECONDARY
        };
        let badge_text = format_units_chip_badge(
            self.cloud.points.len(),
            &self.units.base_crs,
            &self.cloud.crs,
            self.units.unit_override,
            self.units.export_unit,
            self.units.crs_label_override.as_deref(),
        );
        let override_text = match self.units.unit_override {
            Some(u) => u.label(),
            None => "None (auto)",
        };
        let export_text = match self.units.export_unit {
            Some(u) => u.label(),
            None => "Same as source",
        };
        let hover_text = format!(
            "{}\nHeader units: {}\nOverride units: {}\nExport units: {}\n\nClick to override CRS label / source linear units or choose DXF export units (raw files are never modified)",
            self.cloud.crs.label, self.units.base_crs.units, override_text, export_text
        );
        let resp = egui::Frame::NONE
            .fill(if self.units.show_popover {
                theme::INTERACTIVE_ACTIVE
            } else {
                theme::CARD_SURFACE
            })
            .stroke(egui::Stroke::new(1.0_f32, stroke_col))
            .corner_radius(theme::RADIUS_PILL)
            .inner_margin(egui::Margin::symmetric(9, 2))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    ui.add_sized(
                        [
                            130.0_f32.min(self.cloud.name.len() as f32 * 7.5 + 8.0),
                            16.0,
                        ],
                        egui::Label::new(
                            egui::RichText::new(&self.cloud.name)
                                .small()
                                .strong()
                                .color(theme::TEXT_PRIMARY),
                        )
                        .truncate(),
                    )
                    .on_hover_text(&self.cloud.name);
                    ui.add_sized(
                        [220.0_f32.min(badge_text.len() as f32 * 6.5 + 8.0), 16.0],
                        egui::Label::new(egui::RichText::new(&badge_text).small().color(badge_col))
                            .truncate(),
                    )
                    .on_hover_text(&hover_text);
                });
            })
            .response
            .interact(egui::Sense::click());
        if resp.on_hover_text(hover_text).clicked() {
            self.units.show_popover = !self.units.show_popover;
            if self.units.show_popover {
                self.units.crs_label_draft =
                    self.units.crs_label_override.clone().unwrap_or_default();
                self.units.label_error = None;
            }
        }
    }

    pub(crate) fn draw_units_popover(&mut self, ctx: &egui::Context) {
        if !self.units.show_popover {
            return;
        }
        let mut open = self.units.show_popover;
        egui::Window::new("CRS & Linear Units")
            .id(egui::Id::new("pcc_units_popover"))
            .open(&mut open)
            .order(theme::DIALOG_ORDER)
            .collapsible(false)
            .resizable(false)
            .default_width(340.0)
            .anchor(egui::Align2::LEFT_TOP, [12.0, 74.0])
            .frame(theme::modal_frame())
            .show(ctx, |ui| {
                ui.label(
                    egui::RichText::new("Overrides interpretation only — raw source files are never modified.")
                        .small()
                        .color(theme::TEXT_SECONDARY),
                );
                ui.add_space(6.0);

                ui.label(
                    egui::RichText::new(format!(
                        "Header CRS: {} ({})",
                        self.units.base_crs.label, self.units.base_crs.units
                    ))
                    .small()
                    .color(theme::TEXT_MUTED),
                );
                ui.add_space(6.0);

                let src_selected = match self.units.unit_override {
                    None => format!("Auto (header: {})", self.units.base_crs.units),
                    Some(u) => format!("{} (override)", u.label()),
                };
                let mut next_src = self.units.unit_override;
                let mut src_changed = false;
                ui.horizontal(|ui| {
                    ui.label("Source Units:");
                    egui::ComboBox::from_id_salt("pcc_source_units_combo")
                        .selected_text(src_selected)
                        .width(195.0)
                        .show_ui(ui, |ui| {
                            let header_lbl =
                                format!("Auto (header: {})", self.units.base_crs.units);
                            if ui
                                .selectable_value(&mut next_src, None, header_lbl)
                                .changed()
                            {
                                src_changed = true;
                            }
                            for u in LinearUnit::ALL {
                                if ui
                                    .selectable_value(&mut next_src, Some(u), u.label())
                                    .changed()
                                {
                                    src_changed = true;
                                }
                            }
                        });
                });
                if src_changed {
                    self.apply_unit_settings(
                        next_src,
                        self.units.export_unit,
                        self.units.crs_label_override.clone(),
                    );
                    self.status_msg = format!(
                        "Source units set to {} (raw file unchanged)",
                        self.cloud.crs.units
                    );
                }

                ui.add_space(4.0);
                let exp_selected = match self.units.export_unit {
                    None => "Same as source".to_string(),
                    Some(u) => u.label().to_string(),
                };
                let mut next_exp = self.units.export_unit;
                let mut exp_changed = false;
                ui.horizontal(|ui| {
                    ui.label("DXF Export Units:");
                    egui::ComboBox::from_id_salt("pcc_export_units_combo")
                        .selected_text(exp_selected)
                        .width(175.0)
                        .show_ui(ui, |ui| {
                            if ui
                                .selectable_value(&mut next_exp, None, "Same as source")
                                .changed()
                            {
                                exp_changed = true;
                            }
                            for u in LinearUnit::ALL {
                                if ui
                                    .selectable_value(&mut next_exp, Some(u), u.label())
                                    .changed()
                                {
                                    exp_changed = true;
                                }
                            }
                        });
                });
                if exp_changed {
                    self.units.export_unit = next_exp;
                    self.status_msg = match next_exp {
                        Some(u) => format!("DXF export units set to {}", u.label()),
                        None => "DXF export units set to match source".into(),
                    };
                }

                if let Some(exp) = self.units.export_unit {
                    match self.units.effective_source_unit() {
                        Some(src) if src != exp => {
                            let f = convert_scale_factor(src, exp);
                            ui.label(
                                egui::RichText::new(format!(
                                    "Export scale: {} -> {} (×{:.10})",
                                    src.short_unit(),
                                    exp.short_unit(),
                                    f
                                ))
                                .small()
                                .color(theme::ACCENT_CYAN),
                            );
                        }
                        Some(_) => {
                            ui.label(
                                egui::RichText::new("Export scale: 1.0 (no conversion)")
                                    .small()
                                    .color(theme::TEXT_MUTED),
                            );
                        }
                        None => {
                            ui.label(
                                egui::RichText::new(
                                    "Set a Source Units override above before converting DXF export units.",
                                )
                                .small()
                                .color(theme::ACCENT_AMBER),
                            );
                        }
                    }
                }

                ui.add_space(6.0);
                ui.label(egui::RichText::new("CRS Label Override (optional):").small());
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut self.units.crs_label_draft)
                        .desired_width(310.0)
                        .hint_text(&self.units.base_crs.label),
                );
                if let Some(err_msg) = &self.units.label_error {
                    ui.label(
                        egui::RichText::new(err_msg)
                            .small()
                            .color(theme::ACCENT_ROSE),
                    );
                }
                ui.horizontal(|ui| {
                    let apply_clicked = ui.add(theme::pill_button("Apply Label", true)).clicked();
                    let enter_pressed =
                        resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                    if apply_clicked || enter_pressed {
                        match validate_crs_label(&self.units.crs_label_draft) {
                            Ok(clean) => {
                                let opt = (!clean.is_empty()).then_some(clean);
                                self.apply_unit_settings(
                                    self.units.unit_override,
                                    self.units.export_unit,
                                    opt,
                                );
                                self.status_msg =
                                    format!("CRS label set to {}", self.cloud.crs.label);
                            }
                            Err(e) => {
                                self.units.label_error = Some(e.to_string());
                            }
                        }
                    }
                    if ui
                        .add(theme::pill_button("Reset All", false))
                        .on_hover_text("Revert CRS label, source units, and export units to header defaults")
                        .clicked()
                    {
                        self.apply_unit_settings(None, None, None);
                        self.status_msg = "Reverted CRS & linear units to header defaults".into();
                    }
                });
            });
        self.units.show_popover = open;
    }

    pub(crate) fn handle_rpc_set_units(&mut self, id: Value, params: &Value) -> Option<Value> {
        let ok = |result: Value| {
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": result
            }))
        };
        let err = |code: i32, msg: &str| {
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": code, "message": msg }
            }))
        };

        // Phase 1: Validate ALL parameters atomically before mutating state.
        // All fields are optional with symmetric keep-current semantics when omitted.
        let new_source_override: Option<LinearUnit> = match params.get(SET_UNITS_PARAM_SOURCE) {
            None => self.units.unit_override,
            Some(Value::Null) => None,
            Some(Value::String(s)) => {
                let t = s.trim();
                if t.eq_ignore_ascii_case("auto") || t.eq_ignore_ascii_case("header") {
                    None
                } else {
                    match parse_linear_unit(t) {
                        Ok(u) => Some(u),
                        Err(_) => return err(-32602, ERR_INVALID_SOURCE_UNITS),
                    }
                }
            }
            Some(_) => return err(-32602, ERR_INVALID_SOURCE_UNITS),
        };

        let new_export_unit: Option<LinearUnit> = match params.get(SET_UNITS_PARAM_EXPORT) {
            None => self.units.export_unit,
            Some(Value::Null) => None,
            Some(Value::String(s)) => {
                let t = s.trim();
                if t.eq_ignore_ascii_case("same") || t.eq_ignore_ascii_case("source") {
                    None
                } else {
                    match parse_linear_unit(t) {
                        Ok(u) => Some(u),
                        Err(_) => return err(-32602, ERR_INVALID_EXPORT_UNITS),
                    }
                }
            }
            Some(_) => return err(-32602, ERR_INVALID_EXPORT_UNITS),
        };

        let new_crs_label: Option<String> = match params.get(SET_UNITS_PARAM_CRS_LABEL) {
            None => self.units.crs_label_override.clone(),
            Some(Value::Null) => None,
            Some(Value::String(s)) => match validate_crs_label(s) {
                Ok(clean) if clean.is_empty() => None,
                Ok(clean) => Some(clean),
                Err(_) => return err(-32602, ERR_INVALID_CRS_LABEL),
            },
            Some(_) => return err(-32602, ERR_INVALID_CRS_LABEL),
        };

        let effective_src = new_source_override
            .or_else(|| LinearUnit::from_crs_units_opt(&self.units.base_crs.units));
        if new_export_unit.is_some() && effective_src.is_none() {
            return err(-32602, ERR_UNKNOWN_SOURCE_UNITS_FOR_EXPORT);
        }

        // Phase 2: Commit validated unit settings without mutating cloud points or source files.
        self.apply_unit_settings(new_source_override, new_export_unit, new_crs_label);
        let export_scale = self.units.export_scale_factor();
        let src_token = self
            .units
            .effective_source_unit()
            .map(LinearUnit::canonical_token);
        let exp_token = self.units.export_unit.map(LinearUnit::canonical_token);

        self.status_msg = format!(
            "Updated CRS/units: {} ({}){}",
            self.cloud.crs.label,
            self.cloud.crs.units,
            self.units
                .export_unit
                .map(|u| format!(" · export {}", u.short_unit()))
                .unwrap_or_default()
        );
        self.agent_toast = Some((format!("Units: {}", self.cloud.crs.units), Instant::now()));

        ok(json!({
            "updated": true,
            "source_units": src_token,
            "source_units_overridden": self.units.unit_override.is_some(),
            "export_units": exp_token,
            "crs_label": self.cloud.crs.label,
            "crs_label_overridden": self.units.crs_label_override.is_some(),
            "export_scale_factor": export_scale,
            "crs": self.cloud.crs,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;
    use crate::workspace::WorkspaceState;
    use pcc_core::{PointCloud, QaStatus, US_FT_TO_M};

    #[test]
    fn rpc_set_units_updates_state_clears_and_never_mutates_points() {
        let mut app = test_app(false);
        let orig_pt0 = app.cloud.points[0].pos;
        let orig_header_label = app.cloud.crs.label.clone();
        let orig_header_units = app.cloud.crs.units.clone();

        let resp = app
            .handle_control_rpc(
                json!(1),
                "pcc.set_units",
                &json!({
                    "source_units": "us_ft",
                    "export_units": "meters",
                    "crs_label": "NAD83 / Idaho West (ftUS)"
                }),
            )
            .unwrap();
        assert!(resp.get("error").is_none(), "unexpected error: {resp}");
        assert_eq!(resp["result"]["updated"], true);
        assert_eq!(resp["result"]["source_units"], "us_ft");
        assert_eq!(resp["result"]["source_units_overridden"], true);
        assert_eq!(resp["result"]["export_units"], "meters");
        assert_eq!(resp["result"]["crs_label"], "NAD83 / Idaho West (ftUS)");
        assert_eq!(app.cloud.crs.units, "us-ft");
        assert_eq!(app.cloud.crs.label, "NAD83 / Idaho West (ftUS)");
        assert!(
            (resp["result"]["export_scale_factor"].as_f64().unwrap() - US_FT_TO_M).abs() < 1e-12
        );
        // Raw point coordinates must remain completely untouched.
        assert_eq!(app.cloud.points[0].pos, orig_pt0);

        // pcc.state surfaces active overrides.
        let state = app
            .handle_control_rpc(json!(2), "pcc.state", &json!({}))
            .unwrap();
        assert_eq!(state["result"]["unit_override"], "us_ft");
        assert_eq!(state["result"]["export_unit"], "meters");
        assert_eq!(
            state["result"]["crs_label_override"],
            "NAD83 / Idaho West (ftUS)"
        );

        // Reset back to header values with auto/same/null.
        let reset = app
            .handle_control_rpc(
                json!(3),
                "pcc.set_units",
                &json!({
                    "source_units": "auto",
                    "export_units": "same",
                    "crs_label": null
                }),
            )
            .unwrap();
        assert_eq!(reset["result"]["source_units_overridden"], false);
        assert!(reset["result"]["export_units"].is_null());
        assert_eq!(app.cloud.crs.label, orig_header_label);
        assert_eq!(app.cloud.crs.units, orig_header_units);
    }

    #[test]
    fn rpc_set_units_rejects_invalid_inputs_atomically_with_shared_errors() {
        let mut app = test_app(false);
        app.handle_control_rpc(
            json!(1),
            "pcc.set_units",
            &json!({
                "source_units": "intl_ft",
                "export_units": "meters",
                "crs_label": "Keep Me"
            }),
        )
        .unwrap();

        let cases = [
            (
                json!({ "source_units": "furlongs" }),
                ERR_INVALID_SOURCE_UNITS,
            ),
            (json!({ "source_units": 42 }), ERR_INVALID_SOURCE_UNITS),
            (json!({ "export_units": "km" }), ERR_INVALID_EXPORT_UNITS),
            (json!({ "export_units": 99 }), ERR_INVALID_EXPORT_UNITS),
            (
                json!({ "source_units": "meters", "export_units": "km" }),
                ERR_INVALID_EXPORT_UNITS,
            ),
            (json!({ "crs_label": "bad\nlabel" }), ERR_INVALID_CRS_LABEL),
        ];

        for (params, expected_msg) in cases {
            let resp = app
                .handle_control_rpc(json!(9), "pcc.set_units", &params)
                .unwrap();
            assert_eq!(resp["error"]["code"], -32602);
            assert_eq!(resp["error"]["message"], expected_msg);
            // Existing state must stay unchanged on atomic rejection.
            assert_eq!(app.units.unit_override, Some(LinearUnit::InternationalFeet));
            assert_eq!(app.units.export_unit, Some(LinearUnit::Meters));
            assert_eq!(app.units.crs_label_override.as_deref(), Some("Keep Me"));
        }
    }

    #[test]
    fn rpc_set_units_partial_update_preserves_unspecified_fields() {
        let mut app = test_app(false);
        let orig_header_label = app.cloud.crs.label.clone();

        app.handle_control_rpc(
            json!(1),
            "pcc.set_units",
            &json!({
                "source_units": "us_ft",
                "export_units": "meters",
                "crs_label": "Initial Label"
            }),
        )
        .unwrap();

        // Updating crs_label alone must preserve unit_override and export_unit.
        let r1 = app
            .handle_control_rpc(
                json!(2),
                "pcc.set_units",
                &json!({ "crs_label": "EPSG:2243" }),
            )
            .unwrap();
        assert!(r1.get("error").is_none(), "unexpected error: {r1}");
        assert_eq!(r1["result"]["source_units"], "us_ft");
        assert_eq!(r1["result"]["source_units_overridden"], true);
        assert_eq!(r1["result"]["export_units"], "meters");
        assert_eq!(r1["result"]["crs_label"], "EPSG:2243");
        assert!((r1["result"]["export_scale_factor"].as_f64().unwrap() - US_FT_TO_M).abs() < 1e-12);

        // Updating export_units alone preserves source_units and crs_label.
        let r2 = app
            .handle_control_rpc(
                json!(3),
                "pcc.set_units",
                &json!({ "export_units": "intl_ft" }),
            )
            .unwrap();
        assert!(r2.get("error").is_none(), "unexpected error: {r2}");
        assert_eq!(app.units.unit_override, Some(LinearUnit::UsSurveyFeet));
        assert_eq!(app.units.export_unit, Some(LinearUnit::InternationalFeet));
        assert_eq!(app.units.crs_label_override.as_deref(), Some("EPSG:2243"));

        // Empty object is a valid no-op keeping all current overrides.
        let r3 = app
            .handle_control_rpc(json!(4), "pcc.set_units", &json!({}))
            .unwrap();
        assert!(r3.get("error").is_none(), "unexpected error: {r3}");
        assert_eq!(app.units.unit_override, Some(LinearUnit::UsSurveyFeet));
        assert_eq!(app.units.export_unit, Some(LinearUnit::InternationalFeet));
        assert_eq!(app.units.crs_label_override.as_deref(), Some("EPSG:2243"));

        // Clearing crs_label alone drops the label override while preserving unit overrides
        // (and still annotates the active m -> us-ft unit override in the effective label).
        let r4 = app
            .handle_control_rpc(json!(5), "pcc.set_units", &json!({ "crs_label": null }))
            .unwrap();
        assert!(r4.get("error").is_none(), "unexpected error: {r4}");
        assert_eq!(app.units.unit_override, Some(LinearUnit::UsSurveyFeet));
        assert_eq!(app.units.export_unit, Some(LinearUnit::InternationalFeet));
        assert_eq!(app.units.crs_label_override, None);
        assert_eq!(
            app.cloud.crs.label,
            format!("{orig_header_label} (units overridden: m → us-ft)")
        );
    }

    #[test]
    fn workspace_persists_units_is_backward_compatible_and_resets_on_new_cloud() {
        let dir = std::env::temp_dir().join(format!("pcc_units_ws_test_{}", std::process::id()));
        drop(std::fs::remove_dir_all(&dir));
        std::fs::create_dir_all(&dir).unwrap();
        let ws_path = dir.join("session.pcc.json");

        let mut app = test_app(false);
        app.apply_unit_settings(
            Some(LinearUnit::UsSurveyFeet),
            Some(LinearUnit::Meters),
            Some("Override CRS".into()),
        );
        app.save_workspace_to_path(&ws_path).unwrap();

        let mut restored = test_app(false);
        restored.load_workspace_from_path(&ws_path).unwrap();
        assert_eq!(restored.units.unit_override, Some(LinearUnit::UsSurveyFeet));
        assert_eq!(restored.units.export_unit, Some(LinearUnit::Meters));
        assert_eq!(
            restored.units.crs_label_override.as_deref(),
            Some("Override CRS")
        );
        assert_eq!(restored.cloud.crs.units, "us-ft");
        assert_eq!(restored.cloud.crs.label, "Override CRS");

        // Backward compatibility: legacy JSON missing unit_override/export_unit/crs_label_override.
        let mut legacy_val: Value =
            serde_json::from_str(&std::fs::read_to_string(&ws_path).unwrap()).unwrap();
        if let Some(obj) = legacy_val.as_object_mut() {
            obj.remove("unit_override");
            obj.remove("export_unit");
            obj.remove("crs_label_override");
        }
        let legacy: WorkspaceState = serde_json::from_value(legacy_val).unwrap();
        assert_eq!(legacy.unit_override, None);
        assert_eq!(legacy.export_unit, None);
        assert_eq!(legacy.crs_label_override, None);

        // Loading a new cloud resets overrides and closes popover cleanly.
        restored.units.show_popover = true;
        let mut new_cloud = PointCloud::demo_corridor();
        new_cloud.crs = CrsInfo {
            label: "EPSG:32611".into(),
            units: "m".into(),
            wkt: None,
        };
        restored.apply_load_result(Ok(new_cloud), 5);
        assert!(!restored.units.show_popover);
        assert_eq!(restored.units.unit_override, None);
        assert_eq!(restored.units.export_unit, None);
        assert_eq!(restored.units.crs_label_override, None);
        assert_eq!(restored.cloud.crs.label, "EPSG:32611");
        assert_eq!(restored.cloud.crs.units, "m");

        drop(std::fs::remove_dir_all(&dir));
    }

    #[test]
    fn unit_converted_export_dxf_scales_output_without_mutating_source_and_rejects_empty() {
        let dir =
            std::env::temp_dir().join(format!("pcc_units_export_test_{}", std::process::id()));
        drop(std::fs::remove_dir_all(&dir));
        std::fs::create_dir_all(&dir).unwrap();

        let mut app = test_app(false);
        app.cloud.crs = CrsInfo {
            label: "NAD83 / Idaho West".into(),
            units: "us-ft".into(),
            wkt: Some("PROJCS[\"NAD83 / Idaho West (ftUS)\"]".into()),
        };
        app.units.reset_for_cloud(app.cloud.crs.clone());
        let orig_origin = app.cloud.origin_world;
        let orig_bounds = app.cloud.bounds.clone();
        app.drafted_polylines.push(pcc_core::DxfPolyline3d {
            layer: "CURB".into(),
            vertices: vec![[1000.0, 2000.0, 100.0], [1010.0, 2000.0, 100.5]],
            closed: false,
        });
        app.apply_unit_settings(
            Some(LinearUnit::UsSurveyFeet),
            Some(LinearUnit::Meters),
            None,
        );

        let out_no_ext = dir.join("converted_export");
        app.start_background_export(out_no_ext.clone());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while app.export_rx.is_some() && std::time::Instant::now() < deadline {
            app.poll_background_export();
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(app.export_rx.is_none());
        let out_dxf = dir.join("converted_export.dxf");
        assert!(out_dxf.is_file(), "status: {}", app.status_msg);

        // Source drafted polyline and cloud CRS/WKT stay in US Survey Feet.
        assert_eq!(app.drafted_polylines[0].vertices[0][0], 1000.0);
        assert!(app.cloud.crs.wkt.is_some());

        // Exported DXF vertices are scaled to Meters.
        let loaded = pcc_core::DxfDocument::from_dxf_path(&out_dxf).unwrap();
        let curb = loaded
            .polylines
            .iter()
            .find(|p| p.layer == "CURB")
            .expect("CURB polyline");
        assert!((curb.vertices[0][0] - 1000.0 * US_FT_TO_M).abs() < 1e-4);
        assert!((curb.vertices[1][2] - 100.5 * US_FT_TO_M).abs() < 1e-4);

        // Receipt clears stale foot-based WKT, annotates label conversion, and scales origin/bounds.
        let receipt_path = out_dxf.with_extension("receipt.json");
        let receipt = pcc_core::Receipt::verify_file_for_dxf(&receipt_path, &out_dxf).unwrap();
        assert_eq!(receipt.crs.units, "m");
        assert_eq!(receipt.crs.wkt, None);
        assert_eq!(
            receipt.crs.label,
            "NAD83 / Idaho West (converted from us-ft to m)"
        );
        let r_bounds = receipt.bounds.expect("receipt bounds");
        for i in 0..3 {
            assert!(
                (receipt.origin_world[i] - orig_origin[i] * US_FT_TO_M).abs() < 1e-9,
                "origin_world[{i}] mismatch"
            );
            assert!(
                (r_bounds.min_world[i] - orig_bounds.min_world[i] * US_FT_TO_M).abs() < 1e-9,
                "min_world[{i}] mismatch"
            );
            assert!(
                (r_bounds.max_world[i] - orig_bounds.max_world[i] * US_FT_TO_M).abs() < 1e-9,
                "max_world[{i}] mismatch"
            );
            assert!(
                (r_bounds.min_local[i] - (orig_bounds.min_local[i] as f64 * US_FT_TO_M) as f32)
                    .abs()
                    < 1e-5,
                "min_local[{i}] mismatch"
            );
            assert!(
                (r_bounds.max_local[i] - (orig_bounds.max_local[i] as f64 * US_FT_TO_M) as f32)
                    .abs()
                    < 1e-5,
                "max_local[{i}] mismatch"
            );
        }
        // Check scaled receipt world bounds match scaled DXF cloud-point span.
        let dx_dxf = curb.vertices[1][0] - curb.vertices[0][0];
        assert!((dx_dxf - 10.0 * US_FT_TO_M).abs() < 1e-4);

        // Empty deliverable rejected cleanly without creating a file.
        let mut empty_app = test_app(false);
        let mut empty_cloud = PointCloud::demo_corridor();
        empty_cloud.is_demo = false;
        empty_app.cloud = empty_cloud;
        empty_app.qa_queue.set_active_status(QaStatus::Rejected);
        empty_app.qa_queue.flags.clear();
        let empty_out = dir.join("empty.dxf");
        empty_app.start_background_export(empty_out.clone());
        let deadline2 = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while empty_app.export_rx.is_some() && std::time::Instant::now() < deadline2 {
            empty_app.poll_background_export();
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(
            empty_app
                .status_msg
                .contains(pcc_core::ERR_EMPTY_DXF_EXPORT),
            "unexpected status: {}",
            empty_app.status_msg
        );
        assert!(!empty_out.exists());

        drop(std::fs::remove_dir_all(&dir));
    }

    #[test]
    fn unit_override_clears_misleading_wkt_on_export_without_conversion() {
        let dir = std::env::temp_dir().join(format!(
            "pcc_units_wkt_override_test_{}",
            std::process::id()
        ));
        drop(std::fs::remove_dir_all(&dir));
        std::fs::create_dir_all(&dir).unwrap();

        let mut app = test_app(false);
        let orig_wkt = "PROJCS[\"WGS 84 / UTM zone 11N\",UNIT[\"metre\",1]]";
        app.cloud.crs = CrsInfo {
            label: "EPSG:32611".into(),
            units: "m".into(),
            wkt: Some(orig_wkt.into()),
        };
        app.units.reset_for_cloud(app.cloud.crs.clone());
        app.drafted_polylines.push(pcc_core::DxfPolyline3d {
            layer: "CURB".into(),
            vertices: vec![[100.0, 200.0, 10.0], [110.0, 200.0, 10.0]],
            closed: false,
        });

        // Override metric cloud to US Survey Feet with NO export conversion.
        app.apply_unit_settings(Some(LinearUnit::UsSurveyFeet), None, None);
        assert_eq!(app.cloud.crs.units, "us-ft");
        assert!(app.cloud.crs.wkt.is_none());
        assert!(
            app.cloud.crs.label.contains("units overridden"),
            "expected override note in label, got {}",
            app.cloud.crs.label
        );
        assert_eq!(app.units.base_crs.wkt.as_deref(), Some(orig_wkt));

        let out_dxf = dir.join("metric_override_no_conv.dxf");
        app.start_background_export(out_dxf.clone());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while app.export_rx.is_some() && std::time::Instant::now() < deadline {
            app.poll_background_export();
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(out_dxf.is_file(), "status: {}", app.status_msg);
        let receipt_path = out_dxf.with_extension("receipt.json");
        let receipt = pcc_core::Receipt::verify_file_for_dxf(&receipt_path, &out_dxf).unwrap();
        assert_eq!(receipt.crs.units, "us-ft");
        assert!(
            receipt.crs.wkt.is_none(),
            "stale metric WKT must be cleared when source_units overridden to us_ft"
        );
        assert!(receipt.crs.label.contains("m → us-ft"));

        // Clearing override restores original header label, units, and WKT.
        app.apply_unit_settings(None, None, None);
        assert_eq!(app.cloud.crs.units, "m");
        assert_eq!(app.cloud.crs.label, "EPSG:32611");
        assert_eq!(app.cloud.crs.wkt.as_deref(), Some(orig_wkt));

        drop(std::fs::remove_dir_all(&dir));
    }

    #[test]
    fn rpc_set_units_rejects_export_conversion_when_source_units_unknown() {
        let mut app = test_app(false);
        app.cloud.crs = CrsInfo {
            label: "Local Unregistered".into(),
            units: "unknown".into(),
            wkt: None,
        };
        app.units.reset_for_cloud(app.cloud.crs.clone());

        // Requesting export_units while effective source units are unknown must fail atomically.
        let r_err = app
            .handle_control_rpc(
                json!(1),
                "pcc.set_units",
                &json!({ "export_units": "meters" }),
            )
            .unwrap();
        assert_eq!(r_err["error"]["code"], -32602);
        assert_eq!(
            r_err["error"]["message"],
            ERR_UNKNOWN_SOURCE_UNITS_FOR_EXPORT
        );
        assert_eq!(app.units.export_unit, None);

        // Label-only update with no export_units succeeds even on unknown units.
        let r_lbl = app
            .handle_control_rpc(
                json!(2),
                "pcc.set_units",
                &json!({ "crs_label": "Site Local Grid" }),
            )
            .unwrap();
        assert!(r_lbl.get("error").is_none(), "unexpected error: {r_lbl}");
        assert_eq!(app.cloud.crs.label, "Site Local Grid");

        // Providing source_units + export_units together succeeds.
        let r_ok = app
            .handle_control_rpc(
                json!(3),
                "pcc.set_units",
                &json!({ "source_units": "us_ft", "export_units": "meters" }),
            )
            .unwrap();
        assert!(r_ok.get("error").is_none(), "unexpected error: {r_ok}");
        assert!(
            (r_ok["result"]["export_scale_factor"].as_f64().unwrap() - US_FT_TO_M).abs() < 1e-12
        );

        // Reverting source_units to 'auto' (unknown) while export_units stays active fails atomically.
        let r_revert = app
            .handle_control_rpc(
                json!(4),
                "pcc.set_units",
                &json!({ "source_units": "auto" }),
            )
            .unwrap();
        assert_eq!(r_revert["error"]["code"], -32602);
        assert_eq!(
            r_revert["error"]["message"],
            ERR_UNKNOWN_SOURCE_UNITS_FOR_EXPORT
        );
        assert_eq!(app.units.unit_override, Some(LinearUnit::UsSurveyFeet));
        assert_eq!(app.units.export_unit, Some(LinearUnit::Meters));

        // Empty units string behaves identically to "unknown".
        app.cloud.crs.units = String::new();
        app.units.reset_for_cloud(app.cloud.crs.clone());
        let r_empty = app
            .handle_control_rpc(
                json!(5),
                "pcc.set_units",
                &json!({ "export_units": "intl_ft" }),
            )
            .unwrap();
        assert_eq!(r_empty["error"]["code"], -32602);
        assert_eq!(
            r_empty["error"]["message"],
            ERR_UNKNOWN_SOURCE_UNITS_FOR_EXPORT
        );
    }

    #[test]
    fn rpc_set_units_reads_exact_shared_param_keys() {
        let mut app = test_app(false);
        for &key in &pcc_core::SET_UNITS_PARAM_KEYS {
            let mut obj = serde_json::Map::new();
            obj.insert(key.to_string(), json!(12345));
            let resp = app
                .handle_control_rpc(json!(1), "pcc.set_units", &Value::Object(obj))
                .unwrap();
            assert_eq!(
                resp["error"]["code"], -32602,
                "handler must validate shared param key '{key}'"
            );
        }
    }

    #[test]
    fn format_units_chip_badge_is_compact_and_non_redundant() {
        // Regression for 18_v1_tier2_surface_gcp.png overlap:
        // Previously rendered "Local / Unknown CRS (units overridden: unknown → m) m → us-ft".
        let unknown_base = CrsInfo {
            label: "Local / Unknown CRS".into(),
            units: "unknown".into(),
            wkt: None,
        };
        let mut st = UnitsState::new(&unknown_base);
        st.unit_override = Some(LinearUnit::Meters);
        st.export_unit = Some(LinearUnit::UsSurveyFeet);
        let eff = st.effective_crs();
        assert!(
            eff.label.contains("(units overridden:"),
            "effective_crs() must remain unchanged for receipts/popover/RPC"
        );

        let badge = format_units_chip_badge(
            120_000,
            &unknown_base,
            &eff,
            st.unit_override,
            st.export_unit,
            st.crs_label_override.as_deref(),
        );
        assert!(
            !badge.contains("(units overridden:"),
            "badge must not include verbose override suffix: {badge}"
        );
        assert!(
            !badge.contains("m m"),
            "badge must not duplicate unit token: {badge}"
        );
        assert!(
            badge.contains("m -> us-ft"),
            "badge should show effective source -> export units once: {badge}"
        );
        assert_eq!(badge, "120.0k pts · Local CRS m -> us-ft");
        assert!(
            badge.chars().count() <= 48,
            "badge too wide ({} chars): {badge}",
            badge.chars().count()
        );

        // Label override takes precedence and deduplicates matching trailing unit suffix.
        let custom_badge = format_units_chip_badge(
            120_000,
            &unknown_base,
            &eff,
            st.unit_override,
            None,
            Some("Site Grid (m)"),
        );
        assert_eq!(custom_badge, "120.0k pts · Site Grid (m)");
        assert!(!custom_badge.contains("(units overridden:"));

        // Label override with export unit shows export arrow without duplicating source unit.
        let custom_export = format_units_chip_badge(
            120_000,
            &unknown_base,
            &eff,
            st.unit_override,
            Some(LinearUnit::UsSurveyFeet),
            Some("Site Grid (m)"),
        );
        assert_eq!(custom_export, "120.0k pts · Site Grid (m) -> us-ft");

        // Non-overridden baseline preserves original label and units.
        let baseline_unknown =
            format_units_chip_badge(50_000, &unknown_base, &unknown_base, None, None, None);
        assert_eq!(baseline_unknown, "50.0k pts · Local / Unknown CRS");

        let metric_base = CrsInfo {
            label: "EPSG:32611".into(),
            units: "m".into(),
            wkt: None,
        };
        let baseline_metric =
            format_units_chip_badge(50_000, &metric_base, &metric_base, None, None, None);
        assert_eq!(baseline_metric, "50.0k pts · EPSG:32611 m");

        let metric_suffix_base = CrsInfo {
            label: "EPSG:32611 (m)".into(),
            units: "m".into(),
            wkt: None,
        };
        let baseline_metric_suffix = format_units_chip_badge(
            50_000,
            &metric_suffix_base,
            &metric_suffix_base,
            None,
            None,
            None,
        );
        assert_eq!(baseline_metric_suffix, "50.0k pts · EPSG:32611 (m)");
    }
}
