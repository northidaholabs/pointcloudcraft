use crate::theme;
use crate::viewport::{clean_units, DRAFT_LAYERS, DROP_POINT_LAYERS};
use crate::PccApp;
use eframe::egui;
use pcc_core::{polygon_area_2d, validate_layer_name, DxfDocument, DxfPolyline3d};
use serde_json::Value;
use std::collections::HashSet;

pub(crate) const MAX_CUSTOM_LAYERS: usize = 256;
const CLOSING_VERTEX_EPS: f64 = 1e-9;

pub(crate) fn draft_min_vertices(closed: bool) -> usize {
    if closed {
        3
    } else {
        2
    }
}

/// Remove trailing vertices that duplicate the opening vertex in XY within `1e-9`
/// (ignoring Z differences). Returns `true` if at least one repeated closing vertex was stripped.
pub(crate) fn strip_closing_vertex(verts: &mut Vec<[f64; 3]>) -> bool {
    let mut stripped = false;
    while verts.len() >= 2 {
        let (Some(first), Some(last)) = (verts.first().copied(), verts.last().copied()) else {
            break;
        };
        let xy_dist = (last[0] - first[0]).hypot(last[1] - first[1]);
        if xy_dist <= CLOSING_VERTEX_EPS {
            verts.pop();
            stripped = true;
        } else {
            break;
        }
    }
    stripped
}

/// Parse and validate a `pcc.draft` polyline JSON-RPC payload, returning the
/// validated DXF polyline and optional 2D shoelace area (for closed polygons).
pub(crate) fn parse_draft_polyline_rpc(
    params: &Value,
) -> Result<(String, DxfPolyline3d, Option<f64>), String> {
    let layer = params
        .get("layer")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "Invalid params: expected string 'layer' or undo/redo/clear".to_string())?;
    let verts_arr = params
        .get("vertices")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "Invalid params: expected array 'vertices' of [x, y, z]".to_string())?;
    if verts_arr.len() < 2 {
        return Err("Invalid params: polyline requires at least 2 vertices".to_string());
    }
    let closed = match params.get("closed") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err("Invalid closed: expected boolean".to_string()),
    };
    if closed && verts_arr.len() < 3 {
        return Err(pcc_core::CLOSED_POLYGON_MIN_VERTS_ERR.to_string());
    }
    let mut vertices = Vec::with_capacity(verts_arr.len());
    for v in verts_arr {
        let a = v
            .as_array()
            .ok_or_else(|| "Invalid vertex: expected [x, y, z]".to_string())?;
        if a.len() != 3 {
            return Err("Invalid vertex: expected 3 coordinates [x, y, z]".to_string());
        }
        let (Some(x), Some(y), Some(z)) = (a[0].as_f64(), a[1].as_f64(), a[2].as_f64()) else {
            return Err("Invalid vertex: coordinates must be numbers".to_string());
        };
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return Err("Invalid vertex: coordinates must be finite".to_string());
        }
        vertices.push([x, y, z]);
    }
    let stripped = if closed {
        strip_closing_vertex(&mut vertices)
    } else {
        false
    };
    if closed && vertices.len() < 3 {
        let msg = if stripped {
            format!(
                "{} after removing repeated closing vertex",
                pcc_core::CLOSED_POLYGON_MIN_VERTS_ERR
            )
        } else {
            pcc_core::CLOSED_POLYGON_MIN_VERTS_ERR.to_string()
        };
        return Err(msg);
    }
    let area_2d = closed.then(|| polygon_area_2d(&vertices));
    let mut check = DxfDocument::default();
    check
        .add_polyline(layer, vertices, closed)
        .map_err(|e| e.to_string())?;
    let poly = check
        .polylines
        .into_iter()
        .next()
        .ok_or_else(|| "Failed to construct polyline".to_string())?;
    Ok((layer.to_string(), poly, area_2d))
}

pub(crate) fn merged_layer_options(defaults: &[&str], custom: &[String]) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::with_capacity(defaults.len() + custom.len());
    let mut out: Vec<String> = Vec::with_capacity(defaults.len() + custom.len());
    for layer in defaults {
        let norm = layer.to_ascii_uppercase();
        if seen.insert(norm) {
            out.push((*layer).to_string());
        }
    }
    for layer in custom {
        let norm = layer.to_ascii_uppercase();
        if seen.insert(norm.clone()) {
            out.push(norm);
        }
    }
    out
}

pub(crate) fn validate_custom_layers(layers: &[String]) -> Result<Vec<String>, String> {
    if layers.len() > MAX_CUSTOM_LAYERS {
        return Err(format!(
            "Too many custom layers ({}; maximum allowed is {})",
            layers.len(),
            MAX_CUSTOM_LAYERS
        ));
    }
    let mut seen: HashSet<String> = HashSet::with_capacity(layers.len());
    let mut out: Vec<String> = Vec::with_capacity(layers.len());
    for layer in layers {
        validate_layer_name(layer)
            .map_err(|e| format!("Invalid custom layer {:?}: {}", layer, e))?;
        let norm = layer.to_ascii_uppercase();
        if seen.insert(norm.clone()) {
            out.push(norm);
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
        let name = trimmed.to_ascii_uppercase();
        let target_defaults = if assign_to_drop_point {
            DROP_POINT_LAYERS
        } else {
            DRAFT_LAYERS
        };
        let default_match = target_defaults
            .iter()
            .copied()
            .find(|d| d.eq_ignore_ascii_case(&name));
        let selected = if let Some(def) = default_match {
            def.to_string()
        } else {
            if !self
                .custom_layers
                .iter()
                .any(|l| l.eq_ignore_ascii_case(&name))
            {
                if self.custom_layers.len() >= MAX_CUSTOM_LAYERS {
                    return Err(format!(
                        "Maximum of {} custom layers reached",
                        MAX_CUSTOM_LAYERS
                    ));
                }
                self.custom_layers.push(name.clone());
            }
            name
        };
        if assign_to_drop_point {
            self.drop_point_layer = selected.clone();
        } else {
            self.draft_layer = selected.clone();
        }
        self.custom_layer_input.clear();
        self.status_msg = format!("Selected custom layer {}", selected);
        Ok(selected)
    }

    pub(crate) fn finish_active_draft(&mut self) -> bool {
        let mut verts = self.draft_active.clone();
        let stripped = if self.draft_closed {
            strip_closing_vertex(&mut verts)
        } else {
            false
        };
        let min_verts = draft_min_vertices(self.draft_closed);
        if verts.len() < min_verts {
            if self.draft_closed {
                self.status_msg = if stripped {
                    format!(
                        "Closed polygon requires at least 3 vertices after removing repeated closing vertex (currently {})",
                        verts.len()
                    )
                } else {
                    format!(
                        "Closed polygon requires at least 3 vertices (currently {})",
                        verts.len()
                    )
                };
            }
            return false;
        }
        let mut check_doc = DxfDocument::default();
        if let Err(e) =
            check_doc.add_polyline(self.draft_layer.clone(), verts.clone(), self.draft_closed)
        {
            self.status_msg = format!("Draft error: {}", e);
            return false;
        }
        let area_note = if self.draft_closed {
            let area = polygon_area_2d(&verts);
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
        let n_verts = verts.len();
        self.draft_active.clear();
        self.draft_closed = false;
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
            .checkbox(&mut self.draft_closed, "Close (C)")
            .on_hover_text("Toggle closed polygon drafting (C); requires >= 3 vertices")
            .changed()
        {
            self.refresh_lines();
            self.status_msg = if self.draft_closed {
                "Closed polygon mode ON (requires >= 3 vertices)".into()
            } else {
                "Open polyline mode ON (requires >= 2 vertices)".into()
            };
        }
        if self.draft_closed {
            if self.draft_active.len() >= draft_min_vertices(true)
                && ui
                    .add(theme::accent_button(
                        "Close Polygon",
                        theme::EMERALD_SOLID,
                        theme::TEXT_PRIMARY,
                    ))
                    .on_hover_text("Finish closed polygon (Enter; requires >= 3 vertices)")
                    .clicked()
            {
                self.finish_active_draft();
            }
        } else if ui
            .add_enabled(
                self.draft_active.len() >= draft_min_vertices(false),
                theme::accent_button("Finish", theme::EMERALD_SOLID, theme::TEXT_PRIMARY),
            )
            .on_hover_text("Finish current polyline (Enter)")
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

        // Adding a lowercase built-in default selects uppercase canonical name without adding custom entry.
        let curb = app.add_custom_layer("curb", false).unwrap();
        assert_eq!(curb, "CURB");
        assert_eq!(app.draft_layer, "CURB");
        assert!(app.custom_layers.is_empty());

        // Case-insensitive custom layer dedup normalizes to ASCII uppercase.
        let added = app.add_custom_layer("building_pad", false).unwrap();
        assert_eq!(added, "BUILDING_PAD");
        assert_eq!(app.draft_layer, "BUILDING_PAD");
        assert_eq!(app.custom_layers, vec!["BUILDING_PAD".to_string()]);

        // Re-adding the same custom layer in uppercase selects it without duplicating.
        app.add_custom_layer("BUILDING_PAD", true).unwrap();
        assert_eq!(app.drop_point_layer, "BUILDING_PAD");
        assert_eq!(app.custom_layers.len(), 1);

        // merged_layer_options and validate_custom_layers also normalize and dedup case-insensitively.
        let merged = merged_layer_options(
            DRAFT_LAYERS,
            &["curb".into(), "building_pad".into(), "BUILDING_PAD".into()],
        );
        assert_eq!(
            merged
                .iter()
                .filter(|l| l.eq_ignore_ascii_case("CURB"))
                .count(),
            1
        );
        assert_eq!(
            merged
                .iter()
                .filter(|l| l.eq_ignore_ascii_case("BUILDING_PAD"))
                .count(),
            1
        );
        assert!(merged.contains(&"BUILDING_PAD".to_string()));
        let validated =
            validate_custom_layers(&["building_pad".into(), "BUILDING_PAD".into()]).unwrap();
        assert_eq!(validated, vec!["BUILDING_PAD".to_string()]);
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
        assert!(app.draft_closed);
        assert!(app.status_msg.contains("3 vertices"));

        app.draft_active.push([10.0, 5.0, 0.0]);
        assert!(app.finish_active_draft());
        assert_eq!(app.drafted_polylines.len(), 1);
        assert!(app.drafted_polylines[0].closed);
        assert!(!app.draft_closed);
        assert_eq!(app.drafted_polylines[0].layer, "BUILDING_PAD");
        assert!(app.draft_active.is_empty());
        assert!(app.status_msg.contains("25.00"));
    }

    #[test]
    fn finish_active_draft_closed_strips_repeated_closing_vertex_and_rejects_degenerate() {
        let mut app = test_app(false);
        app.draft_mode = true;
        app.draft_closed = true;
        app.draft_layer = "BUILDING_PAD".into();
        // [[A], [B], [A]] collapses to 2 vertices and must be rejected without clearing draft state.
        app.draft_active = vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [5e-10, 0.0, 0.0]];
        assert!(!app.finish_active_draft());
        assert!(app.drafted_polylines.is_empty());
        assert_eq!(app.draft_active.len(), 3);
        assert!(app.draft_closed);
        assert!(app.status_msg.contains("3 vertices"));

        // [[A], [B], [C], [A]] strips the repeated closing vertex and commits 3 vertices.
        app.draft_active = vec![
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [10.0, 5.0, 0.0],
            [0.0, 0.0, 0.0],
        ];
        assert!(app.finish_active_draft());
        assert_eq!(app.drafted_polylines.len(), 1);
        assert!(app.drafted_polylines[0].closed);
        assert_eq!(app.drafted_polylines[0].vertices.len(), 3);
        assert!(app.draft_active.is_empty());
        assert!(!app.draft_closed);
        assert!(app.status_msg.contains("25.00"));
    }

    #[test]
    fn finish_active_draft_resets_draft_closed_after_commit() {
        let mut app = test_app(false);
        app.draft_mode = true;
        app.draft_closed = true;
        app.draft_active = vec![[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [4.0, 3.0, 0.0]];
        assert!(app.finish_active_draft());
        assert!(!app.draft_closed);

        // Next 2-vertex draft starts cleanly open unless toggled again.
        app.draft_active = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        assert!(app.finish_active_draft());
        assert_eq!(app.drafted_polylines.len(), 2);
        assert!(!app.drafted_polylines[1].closed);
    }

    #[test]
    fn validate_custom_layers_rejects_oversized_list() {
        let at_cap: Vec<String> = (0..MAX_CUSTOM_LAYERS)
            .map(|i| format!("LAYER_{}", i))
            .collect();
        let validated = validate_custom_layers(&at_cap).unwrap();
        assert_eq!(validated.len(), MAX_CUSTOM_LAYERS);

        let mut over_cap = at_cap.clone();
        over_cap.push("LAYER_OVER".into());
        let err = validate_custom_layers(&over_cap).unwrap_err();
        assert!(err.contains(&MAX_CUSTOM_LAYERS.to_string()));

        // Duplicate entries above the cap are also rejected before dedup.
        let dup_over_cap: Vec<String> = (0..=MAX_CUSTOM_LAYERS).map(|_| "DUP".into()).collect();
        assert!(validate_custom_layers(&dup_over_cap).is_err());

        // Interactive add_custom_layer enforces the same cap while allowing re-selecting existing entries.
        let mut app = test_app(false);
        app.custom_layers = at_cap;
        assert!(app.add_custom_layer("LAYER_OVER", false).is_err());
        assert_eq!(app.custom_layers.len(), MAX_CUSTOM_LAYERS);
        assert_eq!(app.add_custom_layer("layer_0", false).unwrap(), "LAYER_0");
        assert_eq!(app.custom_layers.len(), MAX_CUSTOM_LAYERS);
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

    #[test]
    fn add_custom_layer_checks_only_target_default_list() {
        let mut app = test_app(false);
        let added = app.add_custom_layer("pole", false).unwrap();
        assert_eq!(added, "POLE");
        assert!(app.custom_layers.contains(&"POLE".to_string()));
        assert!(
            merged_layer_options(DRAFT_LAYERS, &app.custom_layers).contains(&"POLE".to_string())
        );
    }

    #[test]
    fn strip_closing_vertex_compares_xy_only_ignoring_z() {
        let mut verts = vec![
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [10.0, 5.0, 0.0],
            [0.0, 0.0, 0.3],
        ];
        assert!(strip_closing_vertex(&mut verts));
        assert_eq!(verts.len(), 3);
    }
}
