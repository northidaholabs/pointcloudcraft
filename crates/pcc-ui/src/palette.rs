use crate::panels::extract::ExtractTab;
use crate::viewport::compute_class_counts;
use crate::workspace::ReviewTab;
use crate::PccApp;
use eframe::egui;
use pcc_core::{FeatureReviewStatus, PointCloud, QaQueue, QaStatus};
use pcc_render::{ColorMode, SliceBox};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GuideStep {
    Inspect,
    Profile,
    ReviewQa,
    Export,
}

/// Delay after camera orbit/strafe/zoom stops before automatically refining from
pub(crate) const PALETTE_COMMANDS: &[&str] = &[
    "open",
    "demo",
    "color:rgb",
    "color:intensity",
    "color:elevation",
    "color:asprs",
    "color:scalar",
    "measure",
    "draft",
    "draft:close",
    "fence",
    "undo",
    "redo",
    "grid",
    "profile",
    "slice",
    "segment",
    "crop box",
    "scene clouds",
    "scalar fields",
    "qa",
    "extract",
    "gcp",
    "classify ground",
    "align",
    "Align by Point Pairs",
    "pair pick",
    "point pairs",
    "point pairs picking",
    "volume",
    "diff",
    "corridor",
    "clearance",
    "geotiff",
    "subsample",
    "X9 Scanner",
    "Connect AI Agent (MCP)",
    "Processed History (Recent AI Runs)",
    "guide",
    "view:top",
    "view:top-ortho",
    "view:ortho",
    "view:iso",
    "view:front",
    "classes:ground-road",
    "classes:hide-noise",
    "filter:sor",
    "fit",
    "export dxf",
    "export:ifc",
    "export:bcf",
    "bim:mesh",
    "bim:audit",
    "export:sim",
    "camera:flythrough",
    "open dxf",
    "save workspace",
    "load workspace",
    "copc:materialize",
];

/// Return filtered palette commands in the exact order shown in the UI and executed by Enter:
/// prefix matches first, then substring matches.
pub(crate) fn filtered_palette_commands(query: &str) -> Vec<&'static str> {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() {
        return PALETTE_COMMANDS.to_vec();
    }
    let mut out: Vec<&'static str> = PALETTE_COMMANDS
        .iter()
        .copied()
        .filter(|cmd| cmd.to_ascii_lowercase().starts_with(&q))
        .collect();
    for &cmd in PALETTE_COMMANDS {
        let lower = cmd.to_ascii_lowercase();
        if !lower.starts_with(&q) && lower.contains(&q) {
            out.push(cmd);
        }
    }
    out
}

pub(crate) fn resolve_palette_enter(query: &str) -> String {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() {
        return String::new();
    }
    filtered_palette_commands(&q)
        .first()
        .map(|s| (*s).to_string())
        .unwrap_or(q)
}

impl PccApp {
    /// Dispatch frame-level shortcuts while respecting command palette focus and
    /// `ctx.wants_keyboard_input()` so typing inside a `TextEdit` never triggers hotkeys.
    pub(crate) fn dispatch_global_shortcuts(
        &mut self,
        wants_keyboard_input: bool,
        do_undo: bool,
        do_redo: bool,
        pressed_keys: &[egui::Key],
        modifiers: egui::Modifiers,
    ) {
        if self.show_palette || wants_keyboard_input {
            return;
        }
        if do_undo {
            self.undo();
        } else if do_redo {
            self.redo();
        }
        for &k in pressed_keys {
            self.handle_unmodified_key(k, modifiers);
        }
    }

    /// Pure single-key shortcut handler (only fires when no modifier keys are held,
    /// so reflexive Cmd/Ctrl+A or Cmd/Ctrl+R can NEVER silently record QA decisions).
    pub(crate) fn handle_unmodified_key(&mut self, key: egui::Key, modifiers: egui::Modifiers) {
        if !modifiers.is_none() {
            return;
        }
        let mut qa_changed = false;
        match key {
            egui::Key::Num1 => {
                if self.cloud.has_rgb {
                    self.color_mode = ColorMode::Rgb;
                } else {
                    self.status_msg = "RGB lens unavailable: scan has no RGB channels".into();
                }
            }
            egui::Key::Num2 => self.color_mode = ColorMode::Intensity,
            egui::Key::Num3 => self.color_mode = ColorMode::Elevation,
            egui::Key::Num4 => {
                if self.cloud.has_classifications {
                    self.color_mode = ColorMode::AsprsClass;
                } else {
                    self.status_msg =
                        "ASPRS lens unavailable: scan has no ASPRS classifications".into();
                }
            }
            egui::Key::Num5 => {
                if !self.cloud.scalar_fields.is_empty() {
                    self.sync_scalar_state_for_active_field(false);
                    self.color_mode = ColorMode::ScalarField;
                } else {
                    self.status_msg =
                        "Scalar lens unavailable: active cloud has no scalar fields".into();
                }
            }
            egui::Key::OpenBracket => {
                if !self.try_step_corridor_station(-self.survey.corridor.step_dist) {
                    self.step_profile(-self.profile_step);
                }
            }
            egui::Key::CloseBracket => {
                if !self.try_step_corridor_station(self.survey.corridor.step_dist) {
                    self.step_profile(self.profile_step);
                }
            }
            egui::Key::F => {
                self.camera
                    .fit_bounds(self.cloud.bounds.min_local, self.cloud.bounds.max_local);
            }
            egui::Key::O => {
                let on = self.camera.toggle_orthographic();
                self.status_msg = if on {
                    "Orthographic projection ON (zero perspective tilt)".into()
                } else {
                    "Perspective projection ON".into()
                };
            }
            egui::Key::M => {
                self.measure_mode = !self.measure_mode;
                if self.measure_mode {
                    self.draft_mode = false;
                    self.drop_point_mode = false;
                    self.inline_edit.clear_active_tools();
                    self.section.pick_active = false;
                    self.section.pick_first_xyz = None;
                    self.deactivate_fence();
                    self.status_msg =
                        "Measure mode ON · Left-click cloud points for exact f64 E/N/Z & distance"
                            .into();
                } else {
                    self.status_msg = "Measure mode OFF".into();
                }
            }
            egui::Key::D => {
                self.draft_mode = !self.draft_mode;
                if self.draft_mode {
                    self.measure_mode = false;
                    self.drop_point_mode = false;
                    self.inline_edit.clear_active_tools();
                    self.section.pick_active = false;
                    self.section.pick_first_xyz = None;
                    self.deactivate_fence();
                    self.status_msg = format!(
                        "Draft mode ON ({}) · Left-click points, C Close Polygon, Enter to finish",
                        self.draft_layer
                    );
                } else {
                    self.draft_closed = false;
                    self.status_msg = "Draft mode OFF".into();
                }
            }
            egui::Key::C if self.draft_mode => {
                self.draft_closed = !self.draft_closed;
                self.refresh_lines();
                self.status_msg = if self.draft_closed {
                    "Closed polygon mode ON (requires >= 3 vertices)".into()
                } else {
                    "Open polyline mode ON (requires >= 2 vertices)".into()
                };
            }
            egui::Key::P => {
                self.drop_point_mode = !self.drop_point_mode;
                if self.drop_point_mode {
                    self.measure_mode = false;
                    self.draft_mode = false;
                    self.inline_edit.clear_active_tools();
                    self.section.pick_active = false;
                    self.section.pick_first_xyz = None;
                    self.deactivate_fence();
                    self.status_msg = format!(
                        "Drop Point mode ON ({}) · Left-click cloud to add human-verified point",
                        self.drop_point_layer
                    );
                } else {
                    self.status_msg = "Drop Point mode OFF".into();
                }
            }
            egui::Key::X => self.toggle_fence_mode(),
            egui::Key::Enter if self.draft_mode => {
                self.finish_active_draft();
            }
            egui::Key::Enter if self.fence.active && self.fence.polygon_xy.len() >= 3 => {
                let poly = self.fence.polygon_xy.clone();
                let action = pcc_core::FenceAction::Reclassify(self.fence.target_class);
                match self.execute_fence_action(&poly, action) {
                    Ok(_) => {
                        self.fence.clear_polygon();
                        self.refresh_lines();
                    }
                    Err(msg) => self.status_msg = format!("Fence error: {}", msg),
                }
            }
            egui::Key::Escape => {
                if self.section.pick_active {
                    self.section.pick_active = false;
                    self.section.pick_first_xyz = None;
                    self.status_msg = "Cancelled 2-Pt baseline pick".into();
                } else if self.inline_edit.clear_active_tools() {
                    self.status_msg = "Cancelled inline edit tool".into();
                } else if self.crop.segment_active && !self.crop.polygon_screen.is_empty() {
                    self.crop.polygon_screen.clear();
                    self.status_msg = "Cleared segment polygon".into();
                } else if self.crop.segment_active {
                    self.toggle_segment_mode();
                } else if self.crop.crop_box_active {
                    self.toggle_crop_box_mode();
                } else if self.fence.active && !self.fence.polygon_xy.is_empty() {
                    self.fence.clear_polygon();
                    self.refresh_lines();
                    self.status_msg = "Cleared fence polygon".into();
                } else if self.fence.active {
                    self.fence.reset();
                    self.refresh_lines();
                    self.status_msg = "Fence mode OFF".into();
                } else if self.draft_mode && !self.draft_active.is_empty() {
                    self.draft_active.clear();
                    self.refresh_lines();
                    self.status_msg = "Cleared active draft vertices".into();
                } else if self.measure_mode && !self.measure_points.is_empty() {
                    self.measure_points.clear();
                    self.refresh_lines();
                    self.status_msg = "Cleared measurement points".into();
                }
            }
            egui::Key::Q => self.show_qa = !self.show_qa,
            egui::Key::E
                if self.show_qa
                    && self.review_tab == ReviewTab::QaFlags
                    && !self.qa_queue.flags.is_empty() =>
            {
                self.inline_edit.modify_open = !self.inline_edit.modify_open;
                if !self.inline_edit.modify_open {
                    self.inline_edit.clear_active_tools();
                }
            }
            egui::Key::A if self.show_qa => match self.review_tab {
                ReviewTab::QaFlags => {
                    qa_changed = self.set_active_qa_status_with_undo(QaStatus::Accepted);
                }
                ReviewTab::AllFeatures => {
                    self.punch_active_feature(FeatureReviewStatus::Verified);
                }
            },
            egui::Key::R if self.show_qa => match self.review_tab {
                ReviewTab::QaFlags => {
                    qa_changed = self.set_active_qa_status_with_undo(QaStatus::Rejected);
                }
                ReviewTab::AllFeatures => {
                    self.punch_active_feature(FeatureReviewStatus::Rejected);
                }
            },
            egui::Key::Space if self.try_space_template_step() => {}
            egui::Key::Space if self.show_qa => {
                self.step_visible_review(1);
            }
            egui::Key::Backspace if self.show_qa => {
                self.step_visible_review(-1);
            }
            _ => {}
        }
        if qa_changed {
            self.refresh_lines();
            self.focus_active_qa();
        }
    }

    pub(crate) fn execute_command(&mut self, cmd: &str) {
        let c = cmd.trim().to_ascii_lowercase();
        if c == "open" {
            self.open_file_dialog_async();
        } else if c == "open dxf" {
            self.open_dxf_overlay_dialog_async();
        } else if c == "save workspace" {
            self.save_workspace_dialog_async();
        } else if c == "load workspace" {
            self.load_workspace_dialog_async();
        } else if c == "demo" {
            self.tiles.reset();
            let demo = PointCloud::demo_corridor();
            self.camera
                .fit_bounds(demo.bounds.min_local, demo.bounds.max_local);
            self.profile_center_x = 0.0;
            self.profile_measure.clear_for_new_cloud();
            self.profile_sync_3d = false;
            self.section.clear();
            self.slice = SliceBox {
                enabled: self.show_slicer,
                min: demo.bounds.min_local,
                max: demo.bounds.max_local,
            };
            self.pending_gpu_upload = Some(Arc::clone(&demo.points));
            self.qa_queue = QaQueue::demo_corridor_flags();
            self.inline_edit.clear_active_tools();
            self.class_mask = u32::MAX;
            self.overlay_dxf = None;
            self.overlay_hidden_layers.clear();
            self.draft_active.clear();
            self.drafted_polylines.clear();
            self.added_points.clear();
            self.feature_reviews.clear();
            self.active_feature_id = None;
            self.measure_points.clear();
            self.undo_stack.clear();
            self.redo_stack.clear();
            self.camera.orthographic = false;
            self.highlight_class = None;
            self.intensity_range = [0.0, 1.0];
            self.edl_enabled = true;
            self.practitioner_fx = Default::default();
            self.class_counts = compute_class_counts(&demo.points);
            self.undo_stack.clear();
            self.redo_stack.clear();
            self.fence.reset();
            self.cloud = demo;
            self.refresh_lines();
            self.status_msg = "Loaded built-in demo road corridor".into();
        } else if c == "color:rgb" {
            if self.cloud.has_rgb {
                self.color_mode = ColorMode::Rgb;
            } else {
                self.status_msg = "RGB lens unavailable: scan has no RGB channels".into();
            }
        } else if c == "color:intensity" {
            self.color_mode = ColorMode::Intensity;
        } else if c == "color:elevation" {
            self.color_mode = ColorMode::Elevation;
        } else if c == "color:asprs" {
            if self.cloud.has_classifications {
                self.color_mode = ColorMode::AsprsClass;
            } else {
                self.status_msg =
                    "ASPRS lens unavailable: scan has no ASPRS classifications".into();
            }
        } else if c == "color:scalar" {
            if !self.cloud.scalar_fields.is_empty() {
                self.sync_scalar_state_for_active_field(false);
                self.color_mode = ColorMode::ScalarField;
            } else {
                self.status_msg =
                    "Scalar lens unavailable: active cloud has no scalar fields".into();
            }
        } else if c == "scalar fields" {
            self.survey.scalar.show_window = true;
        } else if c == "measure" {
            self.measure_mode = !self.measure_mode;
            if self.measure_mode {
                self.draft_mode = false;
                self.drop_point_mode = false;
                self.inline_edit.clear_active_tools();
                self.deactivate_fence();
            }
        } else if c == "draft" {
            self.draft_mode = !self.draft_mode;
            if self.draft_mode {
                self.measure_mode = false;
                self.drop_point_mode = false;
                self.inline_edit.clear_active_tools();
                self.deactivate_fence();
            } else {
                self.draft_closed = false;
            }
        } else if c == "draft:close" {
            self.draft_mode = true;
            self.measure_mode = false;
            self.drop_point_mode = false;
            self.inline_edit.clear_active_tools();
            self.deactivate_fence();
            self.draft_closed = true;
            self.refresh_lines();
            self.status_msg = "Closed polygon mode ON (requires >= 3 vertices)".into();
        } else if c == "fence" {
            self.toggle_fence_mode();
        } else if c == "segment" {
            self.toggle_segment_mode();
        } else if c == "crop box" || c == "crop" {
            self.toggle_crop_box_mode();
        } else if c == "scene clouds" {
            self.crop.show_scene_window = true;
        } else if c == "undo" {
            self.undo();
        } else if c == "redo" {
            self.redo();
        } else if c == "grid" {
            self.show_grid = !self.show_grid;
            self.refresh_lines();
        } else if c == "slice" {
            self.show_slicer = !self.show_slicer;
            self.slice.enabled = self.show_slicer || self.profile_sync_3d;
            self.refresh_lines();
        } else if c == "profile" {
            self.show_profile = !self.show_profile;
        } else if c == "qa" {
            self.show_qa = !self.show_qa;
        } else if c == "extract" {
            self.show_narrow_ai = true;
            self.refresh_inventory();
            self.refresh_narrow_ai_health();
        } else if c == "gcp" {
            self.gcp.show_window = !self.gcp.show_window;
        } else if c == "classify ground" || c == "csf" {
            self.survey.ground.show_window = true;
        } else if c == "align" || c == "icp" || c == "helmert" {
            self.survey.align.show_window = true;
        } else if c == "align by point pairs"
            || c == "pair pick"
            || c == "point pairs"
            || c == "point pairs picking"
        {
            self.survey.align.pair.show_window = true;
            self.survey.align.pair.picking = true;
        } else if c == "volume" || c == "cutfill" || c == "stockpile" {
            self.survey.volume.show_window = true;
        } else if c == "diff" || c == "deviation" {
            self.survey.diff.show_window = true;
        } else if c == "corridor" || c == "alignment" || c == "curb" {
            self.survey.corridor.show_window = true;
        } else if c == "clearance" {
            self.survey.clearance.show_window = true;
        } else if c == "geotiff" || c == "raster" {
            self.survey.raster.show_window = true;
        } else if c == "subsample" {
            self.survey.subsample.show_window = true;
        } else if c == "copc:materialize" {
            self.start_copc_materialize_region();
        } else if c == "x9 scanner" || c == "x9" || c == "scanner" {
            self.x9_scanner.show_window = true;
            if !self.x9_scanner.connected {
                self.start_x9_refresh();
            }
        } else if c == "connect ai agent (mcp)" || c == "mcp" {
            self.show_mcp_connect = true;
        } else if c == "processed history (recent ai runs)" || c == "history" {
            self.show_narrow_ai = true;
            self.extract_tab = ExtractTab::History;
            self.refresh_inventory();
            self.refresh_narrow_ai_health();
        } else if c == "guide" {
            self.show_guide = !self.show_guide;
        } else if c == "view:top" {
            self.camera.set_top_view();
        } else if c == "view:top-ortho" {
            self.camera.set_top_ortho_view();
        } else if c == "view:ortho" {
            self.camera.toggle_orthographic();
        } else if c == "classes:ground-road" {
            self.class_mask =
                crate::panels::quick_controls::toggle_ground_road_mask(self.class_mask);
        } else if c == "classes:hide-noise" {
            let hidden = crate::panels::quick_controls::are_noise_classes_hidden(self.class_mask);
            self.class_mask =
                crate::panels::quick_controls::set_noise_classes_hidden(self.class_mask, !hidden);
        } else if c == "filter:sor" {
            self.toggle_sor_filter();
        } else if c == "view:front" {
            self.camera.set_front_view();
        } else if c == "view:iso" {
            self.camera.set_iso_view();
        } else if c == "reset view" || c == "fit" {
            self.camera
                .fit_bounds(self.cloud.bounds.min_local, self.cloud.bounds.max_local);
        } else if c == "export dxf" {
            self.export_dxf_dialog();
        } else if c == "export:ifc" || c == "export ifc" {
            self.export_ifc_dialog();
        } else if c == "export:bcf" || c == "export bcf" {
            self.export_bcf_dialog();
        } else if c == "bim:mesh" || c == "reference mesh" {
            self.survey.bim_mesh.show_window = true;
        } else if c == "bim:audit" || c == "ifc audit" {
            self.survey.bim_audit.show_window = true;
        } else if c == "export:sim" || c == "sim export" {
            self.survey.bim_sim.show_window = true;
        } else if c == "camera:flythrough" || c == "camera" || c == "flythrough" {
            self.camera_path.show_window = true;
        } else if !c.is_empty() {
            self.status_msg = format!("Unknown command: '{}'", c);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;

    #[test]
    fn palette_enter_matches_first_displayed_command() {
        for q in ["s", "exp", "color:elev"] {
            let shown = filtered_palette_commands(q);
            assert!(!shown.is_empty());
            assert_eq!(resolve_palette_enter(q), shown[0]);
        }
        assert_eq!(resolve_palette_enter("s"), "slice");
        assert_eq!(resolve_palette_enter("exp"), "export dxf");
        assert_eq!(resolve_palette_enter("nonexistent"), "nonexistent");
    }

    #[test]
    fn palette_slice_command_preserves_profile_sync_3d() {
        let mut app = test_app(false);
        app.profile_sync_3d = true;
        app.sync_slice_to_profile();
        assert!(app.slice.enabled);

        app.execute_command("slice");
        assert!(app.slice.enabled);
        app.execute_command("slice");
        assert!(app.slice.enabled);
    }

    #[test]
    fn modifier_shortcuts_never_trigger_qa_decisions() {
        let mut app = test_app(false);
        assert_eq!(app.qa_queue.counts(), (3, 0, 0));

        // Reflexive Cmd+R or Ctrl+A must NOT reject or accept QA flags.
        app.handle_unmodified_key(egui::Key::R, egui::Modifiers::COMMAND);
        app.handle_unmodified_key(egui::Key::A, egui::Modifiers::CTRL);
        assert_eq!(app.qa_queue.counts(), (3, 0, 0));

        // Plain unmodified A accepts QA-001.
        app.handle_unmodified_key(egui::Key::A, egui::Modifiers::NONE);
        assert_eq!(app.qa_queue.counts(), (2, 1, 0));
    }

    #[test]
    fn demo_command_clears_overlay_undo_ortho_and_practitioner_fx() {
        let mut app = test_app(false);
        app.overlay_dxf = Some(pcc_core::DxfDocument::default());
        app.overlay_hidden_layers.insert("CURB".into());
        app.drafted_polylines.push(pcc_core::DxfPolyline3d {
            layer: "CURB".into(),
            vertices: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            closed: false,
        });
        app.push_undo_snapshot();
        app.camera.orthographic = true;
        app.highlight_class = Some(15);
        app.intensity_range = [0.2, 0.72];
        app.edl_enabled = false;
        app.practitioner_fx.intensity_colormap = pcc_render::IntensityColormap::Ironbow;
        app.practitioner_fx.hide_sor_outliers = true;

        app.execute_command("demo");
        assert!(app.overlay_dxf.is_none());
        assert!(app.overlay_hidden_layers.is_empty());
        assert!(app.drafted_polylines.is_empty());
        assert!(app.undo_stack.is_empty());
        assert!(app.redo_stack.is_empty());
        assert!(!app.camera.orthographic);
        assert!(app.highlight_class.is_none());
        assert_eq!(app.intensity_range, [0.0, 1.0]);
        assert!(app.edl_enabled);
        assert_eq!(
            app.practitioner_fx.intensity_colormap,
            pcc_render::IntensityColormap::Grayscale
        );
        assert!(!app.practitioner_fx.hide_sor_outliers);
    }

    #[test]
    fn palette_exposes_and_dispatches_workspace_and_dxf_commands() {
        use crate::file_actions::WorkspaceDialogKind;
        use std::cell::RefCell;
        use std::rc::Rc;

        type RecordedCalls = Rc<RefCell<Vec<(WorkspaceDialogKind, Option<String>)>>>;

        for cmd in ["save workspace", "load workspace", "open dxf"] {
            assert!(PALETTE_COMMANDS.contains(&cmd), "missing {cmd}");
            assert_eq!(resolve_palette_enter(cmd), cmd);
        }

        let mut app = test_app(false);
        let calls: RecordedCalls = Rc::new(RefCell::new(Vec::new()));
        let senders = Rc::new(RefCell::new(Vec::new()));
        let calls_hook = Rc::clone(&calls);
        let senders_hook = Rc::clone(&senders);
        app.file_dialogs.dialog_opener = Some(Box::new(move |kind, default_name| {
            calls_hook.borrow_mut().push((kind, default_name));
            let (tx, rx) = std::sync::mpsc::channel();
            senders_hook.borrow_mut().push(tx);
            rx
        }));

        // 1. "save workspace" with its receiver empty (other two empty).
        app.status_msg.clear();
        app.execute_command("save workspace");
        assert!(app.file_dialogs.save_workspace_rx.is_some());
        assert!(app.file_dialogs.load_workspace_rx.is_none());
        assert!(app.file_dialogs.open_dxf_rx.is_none());
        assert_eq!(app.status_msg, "Choose workspace .pcc.json destination…");
        assert_eq!(calls.borrow().len(), 1);
        assert_eq!(calls.borrow()[0].0, WorkspaceDialogKind::SaveWorkspace);
        assert!(calls.borrow()[0]
            .1
            .as_deref()
            .is_some_and(|s| s.ends_with(".pcc.json")));
        app.file_dialogs.save_workspace_rx = None;

        // 2. "load workspace" with its receiver empty.
        app.status_msg.clear();
        app.execute_command("load workspace");
        assert!(app.file_dialogs.save_workspace_rx.is_none());
        assert!(app.file_dialogs.load_workspace_rx.is_some());
        assert!(app.file_dialogs.open_dxf_rx.is_none());
        assert_eq!(app.status_msg, "Opening workspace picker…");
        assert_eq!(calls.borrow().len(), 2);
        assert_eq!(
            calls.borrow()[1],
            (WorkspaceDialogKind::LoadWorkspace, None)
        );
        app.file_dialogs.load_workspace_rx = None;

        // 3. "open dxf" with its receiver empty.
        app.status_msg.clear();
        app.execute_command("open dxf");
        assert!(app.file_dialogs.save_workspace_rx.is_none());
        assert!(app.file_dialogs.load_workspace_rx.is_none());
        assert!(app.file_dialogs.open_dxf_rx.is_some());
        assert_eq!(app.status_msg, "Opening DXF overlay picker…");
        assert_eq!(calls.borrow().len(), 3);
        assert_eq!(calls.borrow()[2], (WorkspaceDialogKind::OpenDxf, None));

        app.file_dialogs.open_dxf_rx = None;
        app.file_dialogs.dialog_opener = None;
    }

    #[test]
    fn shortcuts_suppressed_while_text_edit_wants_keyboard_input() {
        let mut app = test_app(false);
        app.draft_mode = true;
        app.draft_closed = false;
        app.draft_active = vec![[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 5.0, 0.0]];

        // Simulate typing "CURB_C" / pressing D, P, or Enter while custom layer TextEdit has focus.
        app.dispatch_global_shortcuts(
            true,
            false,
            false,
            &[egui::Key::C, egui::Key::D, egui::Key::P, egui::Key::Enter],
            egui::Modifiers::NONE,
        );
        assert!(app.draft_mode);
        assert!(!app.drop_point_mode);
        assert!(!app.draft_closed);
        assert_eq!(app.draft_active.len(), 3);
        assert!(app.drafted_polylines.is_empty());

        // When keyboard focus leaves the TextEdit, C toggles draft_closed and Enter finishes the polygon.
        app.dispatch_global_shortcuts(false, false, false, &[egui::Key::C], egui::Modifiers::NONE);
        assert!(app.draft_closed);
        app.dispatch_global_shortcuts(
            false,
            false,
            false,
            &[egui::Key::Enter],
            egui::Modifiers::NONE,
        );
        assert!(app.draft_active.is_empty());
        assert_eq!(app.drafted_polylines.len(), 1);
        assert!(app.drafted_polylines[0].closed);
    }

    #[test]
    fn palette_draft_close_is_idempotent() {
        let mut app = test_app(false);
        app.draft_mode = false;
        app.draft_closed = false;

        app.execute_command("draft:close");
        assert!(app.draft_mode);
        assert!(app.draft_closed);

        app.execute_command("draft:close");
        assert!(app.draft_mode);
        assert!(app.draft_closed);
    }

    #[test]
    fn exiting_draft_mode_resets_draft_closed() {
        let mut app = test_app(false);
        app.draft_mode = true;
        app.draft_closed = false;

        app.handle_unmodified_key(egui::Key::C, egui::Modifiers::NONE);
        assert!(app.draft_closed);
        app.handle_unmodified_key(egui::Key::D, egui::Modifiers::NONE);
        assert!(!app.draft_mode);
        assert!(!app.draft_closed);
        app.handle_unmodified_key(egui::Key::D, egui::Modifiers::NONE);
        assert!(app.draft_mode);
        assert!(!app.draft_closed);

        app.draft_closed = true;
        app.execute_command("draft");
        assert!(!app.draft_mode);
        assert!(!app.draft_closed);
    }

    #[test]
    fn palette_align_by_point_pairs_label_and_aliases_open_picker() {
        for cmd in [
            "Align by Point Pairs",
            "pair pick",
            "point pairs",
            "point pairs picking",
        ] {
            assert!(
                PALETTE_COMMANDS
                    .iter()
                    .any(|listed| listed.eq_ignore_ascii_case(cmd)),
                "missing {cmd}"
            );
        }
        let mut app = test_app(false);
        app.execute_command("Align by Point Pairs");
        assert!(app.survey.align.pair.show_window);
        assert!(app.survey.align.pair.picking);
        app.survey.align.pair.show_window = false;
        app.execute_command("point pairs picking");
        assert!(app.survey.align.pair.show_window);
    }
}
