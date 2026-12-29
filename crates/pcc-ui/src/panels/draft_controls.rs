use crate::theme;
use crate::viewport::{clean_units, DRAFT_LAYERS, DROP_POINT_LAYERS};
use crate::PccApp;
use eframe::egui;
use pcc_core::{polygon_area_2d, validate_layer_name, DxfDocument};

pub(crate) fn draft_min_vertices(closed: bool) -> usize {
    if closed {
        3
    } else {
        2
    }
}

pub(crate) fn merged_layer_options(defaults: &[&str], custom: &[String]) -> Vec<String> {
    let mut out: Vec<String> = defaults.iter().map(|s| (*s).to_string()).collect();
    for layer in custom {
        if !out.iter().any(|existing| existing == layer) {
            out.push(layer.clone());
        }
    }
    out
}

pub(crate) fn validate_custom_layers(layers: &[String]) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    for layer in layers {
        validate_layer_name(layer)
            .map_err(|e| format!("Invalid custom layer {:?}: {}", layer, e))?;
        if !out.iter().any(|existing: &String| existing == layer) {
            out.push(layer.clone());
        }
    }
    Ok(out)
}

pub(crate) fn format_draft_area_readout(area_sq_units: f64, crs_units: &str) -> String {
    match clean_units(crs_units) {
        Some(u) => format!("2D Area: {:.2} sq {}", area_sq_units, u),
        None => format!("2D Area: {:.2} sq units", area_sq_units),
    }
}

impl PccApp {
    pub(crate) fn add_custom_layer(
        &mut self,
        raw: &str,
        assign_to_drop_point: bool,
    ) -> Result<String, String> {
        let trimmed = raw.trim();
        validate_layer_name(trimmed).map_err(|_| {
            "Invalid R12 layer name: use 1-31 ASCII letters, digits, '_', '-', or '$' (no spaces)"
                .to_string()
        })?;
        let name = trimmed.to_string();
        let is_default = DRAFT_LAYERS.contains(&trimmed) || DROP_POINT_LAYERS.contains(&trimmed);
        if !is_default && !self.custom_layers.iter().any(|l| l == trimmed) {
            self.custom_layers.push(name.clone());
        }
        if assign_to_drop_point {
            self.drop_point_layer = name.clone();
        } else {
            self.draft_layer = name.clone();
        }
        self.custom_layer_input.clear();
        self.status_msg = format!("Selected custom layer {}", name);
        Ok(name)
    }

    pub(crate) fn finish_active_draft(&mut self) -> bool {
        let min_verts = draft_min_vertices(self.draft_closed);
        if self.draft_active.len() < min_verts {
            if self.draft_closed {
                self.status_msg = format!(
                    "Closed polygon requires at least 3 vertices (currently {})",
                    self.draft_active.len()
                );
            }
            return false;
        }
        let mut check_doc = DxfDocument::default();
        if let Err(e) = check_doc.add_polyline(
            self.draft_layer.clone(),
            self.draft_active.clone(),
            self.draft_closed,
        ) {
            self.status_msg = format!("Draft error: {}", e);
            return false;
        }
        let area_note = if self.draft_closed {
            let area = polygon_area_2d(&self.draft_active);
            format!(
                " · {}",
                format_draft_area_readout(area, &self.cloud.crs.units)
            )
        } else {
            String::new()
        };
        let kind = if self.draft_closed {
            "closed polygon"
        } else {
            "polyline"
        };
        self.push_undo_snapshot();
        self.drafted_polylines.extend(check_doc.polylines);
        let n_verts = self.draft_active.len();
        self.draft_active.clear();
        self.refresh_lines();
        self.status_msg = format!(
            "Finished {} {} ({} vertices{}; {} total drafted)",
            self.draft_layer,
            kind,
            n_verts,
            area_note,
            self.drafted_polylines.len()
        );
        true
    }

    pub(crate) fn draw_custom_layer_adder(
        &mut self,
        ui: &mut egui::Ui,
        assign_to_drop_point: bool,
    ) {
        let trimmed = self.custom_layer_input.trim().to_string();
        let validation = if trimmed.is_empty() {
            None
        } else {
            Some(validate_layer_name(&trimmed))
        };
        let is_valid = matches!(validation, Some(Ok(())));
        let resp = ui
            .add(
                egui::TextEdit::singleline(&mut self.custom_layer_input)
                    .desired_width(104.0)
                    .hint_text("Custom layer…"),
            )
            .on_hover_text("R12 layer: 1-31 chars [A-Za-z0-9_-$], no spaces");

        let add_clicked = ui
            .add_enabled(
                is_valid,
                egui::Button::new(egui::RichText::new("+ Add").small()),
            )
            .on_hover_text("Validate and save custom R12 layer code")
            .on_disabled_hover_text("Enter a valid R12 layer name (1-31 chars: A-Z, 0-9, _, -, $)")
            .clicked();
        let enter_pressed =
            resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) && is_valid;

        if add_clicked || enter_pressed {
            if let Err(msg) = self.add_custom_layer(&trimmed, assign_to_drop_point) {
                self.status_msg = msg;
            }
        } else if let Some(Err(_)) = validation {
            ui.label(
                egui::RichText::new("Invalid R12 (1-31, A-Z/0-9/_-$)")
                    .small()
                    .color(theme::ACCENT_ROSE),
            );
        } else if is_valid {
            ui.label(
                egui::RichText::new("OK")
                    .small()
                    .color(theme::ACCENT_EMERALD),
            )
            .on_hover_text("Valid R12 DXF layer name");
        }
    }

    pub(crate) fn draw_draft_toolbar_controls(&mut self, ui: &mut egui::Ui) {
        let options = merged_layer_options(DRAFT_LAYERS, &self.custom_layers);
        egui::ComboBox::from_id_salt("pcc_draft_layer_combo")
            .selected_text(&self.draft_layer)
            .width(120.0)
            .show_ui(ui, |ui| {
                for layer in &options {
                    ui.selectable_value(&mut self.draft_layer, layer.clone(), layer);
                }
            });
        self.draw_custom_layer_adder(ui, false);
        if ui
            .add(theme::pill_button("Close Polygon (C)", self.draft_closed))
            .on_hover_text("Toggle closed polygon drafting (C); requires >= 3 vertices")
            .clicked()
        {
            self.draft_closed = !self.draft_closed;
            self.refresh_lines();
            self.status_msg = if self.draft_closed {
                "Closed polygon mode ON (requires >= 3 vertices)".into()
            } else {
                "Open polyline mode ON (requires >= 2 vertices)".into()
            };
        }
        let min_verts = draft_min_vertices(self.draft_closed);
        let finish_label = if self.draft_closed {
            "Finish Polygon"
        } else {
            "Finish"
        };
        let finish_tip = if self.draft_closed {
            "Finish closed polygon (Enter; requires >= 3 vertices)"
        } else {
            "Finish current polyline (Enter)"
        };
        if ui
            .add_enabled(
                self.draft_active.len() >= min_verts,
                theme::accent_button(finish_label, theme::EMERALD_SOLID, theme::TEXT_PRIMARY),
            )
            .on_hover_text(finish_tip)
            .clicked()
        {
            self.finish_active_draft();
        }
    }

    pub(crate) fn draw_drop_point_toolbar_controls(&mut self, ui: &mut egui::Ui) {
        let options = merged_layer_options(DROP_POINT_LAYERS, &self.custom_layers);
        egui::ComboBox::from_id_salt("pcc_drop_point_layer_combo")
            .selected_text(&self.drop_point_layer)
            .width(96.0)
            .show_ui(ui, |ui| {
                for layer in &options {
                    ui.selectable_value(&mut self.drop_point_layer, layer.clone(), layer);
                }
            });
        self.draw_custom_layer_adder(ui, true);
    }

    pub(crate) fn draw_draft_hud_body(&self, ui: &mut egui::Ui, area_opt: Option<f64>) {
        let title = if self.draft_closed {
            "CLOSED POLYGON"
        } else {
            "DRAFT POLYLINE"
        };
        ui.label(
            egui::RichText::new(format!(
                "{} · {} ({} pts)",
                title,
                self.draft_layer,
                self.draft_active.len()
            ))
            .small()
            .strong()
            .color(theme::ACCENT_CYAN),
        );
        if let Some(area) = area_opt {
            let txt = format_draft_area_readout(area, &self.cloud.crs.units);
            ui.label(
                egui::RichText::new(txt)
                    .small()
                    .color(theme::ACCENT_EMERALD),
            );
        } else {
            let hint = if self.draft_closed {
                format!(
                    "Click {}+ pts for live area · C Open · Enter Finish",
                    draft_min_vertices(true)
                )
            } else {
                "Click to add pts · C Close Polygon · Enter Finish".into()
            };
            ui.label(egui::RichText::new(hint).small().color(theme::TEXT_MUTED));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;

    #[test]
    fn add_custom_layer_validates_dedups_and_assigns_target() {
        let mut app = test_app(false);
        assert!(app.add_custom_layer("BAD LAYER", false).is_err());
        assert!(app.add_custom_layer(&"L".repeat(32), false).is_err());
        assert!(app.add_custom_layer("BAD.NAME", true).is_err());
        assert!(app.add_custom_layer("   ", false).is_err());
        assert!(app.custom_layers.is_empty());

        let added = app.add_custom_layer("BUILDING_PAD", false).unwrap();
        assert_eq!(added, "BUILDING_PAD");
        assert_eq!(app.draft_layer, "BUILDING_PAD");
        assert_eq!(app.custom_layers, vec!["BUILDING_PAD".to_string()]);

        // Re-adding the same custom layer selects it without duplicating.
        app.add_custom_layer("BUILDING_PAD", true).unwrap();
        assert_eq!(app.drop_point_layer, "BUILDING_PAD");
        assert_eq!(app.custom_layers.len(), 1);

        // Adding a built-in default selects it without adding a duplicate to custom_layers.
        app.add_custom_layer("CURB", false).unwrap();
        assert_eq!(app.draft_layer, "CURB");
        assert_eq!(app.custom_layers.len(), 1);

        let merged = merged_layer_options(DRAFT_LAYERS, &app.custom_layers);
        assert!(merged.contains(&"BUILDING_PAD".to_string()));
        assert!(merged.contains(&"CURB".to_string()));
    }

    #[test]
    fn closed_draft_requires_three_vertices_and_sets_closed_flag() {
        let mut app = test_app(false);
        app.draft_mode = true;
        app.draft_closed = true;
        app.draft_layer = "BUILDING_PAD".into();
        app.draft_active = vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]];

        assert!(!app.finish_active_draft());
        assert!(app.drafted_polylines.is_empty());
        assert!(app.status_msg.contains("3 vertices"));

        app.draft_active.push([10.0, 5.0, 0.0]);
        assert!(app.finish_active_draft());
        assert_eq!(app.drafted_polylines.len(), 1);
        assert!(app.drafted_polylines[0].closed);
        assert_eq!(app.drafted_polylines[0].layer, "BUILDING_PAD");
        assert!(app.draft_active.is_empty());
        assert!(app.status_msg.contains("25.00"));
    }

    #[test]
    fn open_draft_allows_two_vertices_and_sets_open_flag() {
        let mut app = test_app(false);
        app.draft_mode = true;
        app.draft_closed = false;
        app.draft_active = vec![[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]];
        assert!(app.finish_active_draft());
        assert_eq!(app.drafted_polylines.len(), 1);
        assert!(!app.drafted_polylines[0].closed);
    }

    #[test]
    fn format_draft_area_readout_uses_clean_units() {
        assert_eq!(format_draft_area_readout(42.5, "m"), "2D Area: 42.50 sq m");
        assert_eq!(
            format_draft_area_readout(100.0, "us-ft"),
            "2D Area: 100.00 sq us-ft"
        );
        assert_eq!(
            format_draft_area_readout(12.345, "unknown"),
            "2D Area: 12.35 sq units"
        );
    }

    #[test]
    fn c_hotkey_toggles_draft_closed_only_in_draft_mode() {
        let mut app = test_app(false);
        app.draft_mode = false;
        app.draft_closed = false;
        app.handle_unmodified_key(egui::Key::C, egui::Modifiers::NONE);
        assert!(!app.draft_closed);

        app.draft_mode = true;
        app.handle_unmodified_key(egui::Key::C, egui::Modifiers::COMMAND);
        assert!(!app.draft_closed);

        app.handle_unmodified_key(egui::Key::C, egui::Modifiers::NONE);
        assert!(app.draft_closed);

        app.handle_unmodified_key(egui::Key::C, egui::Modifiers::NONE);
        assert!(!app.draft_closed);
    }
}
