//! Compact `Survey` tools dropdown in the secondary precision strip.

use crate::theme;
use crate::PccApp;
use eframe::egui;

impl PccApp {
    pub(crate) fn draw_survey_tools_menu(&mut self, ui: &mut egui::Ui) {
        let active = self.survey.ground.show_window
            || self.survey.align.show_window
            || self.survey.align.pair.show_window
            || self.survey.volume.show_window
            || self.survey.diff.show_window
            || self.survey.corridor.show_window
            || self.survey.clearance.show_window
            || self.survey.raster.show_window
            || self.survey.subsample.show_window
            || self.survey.scalar.show_window
            || self.camera_path.show_window;
        ui.menu_button(
            egui::RichText::new("Survey").small().color(if active {
                theme::ACCENT_CYAN
            } else {
                theme::TEXT_PRIMARY
            }),
            |ui| {
                if ui
                    .button("Bare-Earth Ground (CSF)…")
                    .on_hover_text(
                        "Pure-Rust Cloth Simulation Filter: classify raw scans into ASPRS Ground (2) vs Non-Ground (undoable)",
                    )
                    .clicked()
                {
                    self.survey.ground.show_window = true;
                    ui.close_menu();
                }
                if ui
                    .button("Datum & 3D Align / ICP…")
                    .on_hover_text(
                        "Apply GCP vertical bias (ΔZ), 3D Helmert control registration, or point-to-plane ICP alignment",
                    )
                    .clicked()
                {
                    self.survey.align.show_window = true;
                    ui.close_menu();
                }
                if ui
                    .button("Align by Point Pairs...")
                    .on_hover_text(
                        "Pick matching points on a reference cloud and an aligned cloud, then apply Helmert registration",
                    )
                    .clicked()
                {
                    self.survey.align.pair.show_window = true;
                    self.survey.align.pair.picking = true;
                    ui.close_menu();
                }
                if ui
                    .button("Earthwork Volumes…")
                    .on_hover_text(
                        "Cut / Fill / Net stockpile & pad volumes (m³/yd³/ft³) with live heat-map overlay",
                    )
                    .clicked()
                {
                    self.survey.volume.show_window = true;
                    ui.close_menu();
                }
                if ui
                    .button("Surface / Epoch Diff (ΔZ / C2C)…")
                    .on_hover_text(
                        "Compare epochs or as-built vs LandXML/DTM with diverging colormap, histogram & QA flags",
                    )
                    .clicked()
                {
                    self.survey.diff.show_window = true;
                    ui.close_menu();
                }
                if ui
                    .button("Corridor Alignment & Curb Stepping…")
                    .on_hover_text(
                        "Import DXF/LandXML centerline for curved stationing (STA XX+XX.X) & semi-auto curb template stepping",
                    )
                    .clicked()
                {
                    self.survey.corridor.show_window = true;
                    ui.close_menu();
                }
                if ui
                    .button("Clearance Analysis…")
                    .on_hover_text(
                        "Minimum vertical (bridge/wire/canopy) & horizontal (pole-to-curb) clearance pins, QA flags & 3D DXF",
                    )
                    .clicked()
                {
                    self.survey.clearance.show_window = true;
                    ui.close_menu();
                }
                if ui
                    .button("Subsample Cloud…")
                    .on_hover_text(
                        "Write a new thinned cloud with random, spatial, or voxel subsampling. The source stays unchanged.",
                    )
                    .clicked()
                {
                    self.survey.subsample.show_window = true;
                    ui.close_menu();
                }
                if ui
                    .button("GeoTIFF Raster (.tif + .tfw)…")
                    .on_hover_text("Export DSM, DTM, CHM, Hillshade, Ortho RGB, or Intensity GeoTIFF")
                    .clicked()
                {
                    self.survey.raster.show_window = true;
                    ui.close_menu();
                }
                if ui
                    .button("BIM Reference Mesh / Deviation…")
                    .on_hover_text(
                        "Load .obj/.glb/.gltf or explicit-mesh .ifc, run Cloud-to-Mesh deviation, and export BCF 2.1/3.0 (.bcfzip)",
                    )
                    .clicked()
                {
                    self.survey.bim_mesh.show_window = true;
                    ui.close_menu();
                }
                if ui
                    .button("IFC / IDS Pre-Flight Audit…")
                    .on_hover_text(
                        "Fast pure-Rust IFC2X3/IFC4/IFC4X3 hygiene & buildingSMART IDS 1.0 audit with HTML/BCF export",
                    )
                    .clicked()
                {
                    self.survey.bim_audit.show_window = true;
                    ui.close_menu();
                }
                if ui
                    .button("Sim / Robotics Export Pack…")
                    .on_hover_text(
                        "Export OpenUSD (.usda + UsdPhysics.CollisionAPI), .glb, ROS 2 Nav2 map(s), and anchor_static.laz",
                    )
                    .clicked()
                {
                    self.survey.bim_sim.show_window = true;
                    ui.close_menu();
                }
                ui.separator();
                if ui
                    .button("GCP Check-Shots…")
                    .on_hover_text("Import PNEZD/PENZD check-shots and inspect RMSE_Z / NSSDA 95%")
                    .clicked()
                {
                    self.gcp.show_window = true;
                    ui.close_menu();
                }
                if ui
                    .button("Segment to New Cloud…")
                    .on_hover_text(
                        "Draw a screen polygon or use the current selection, then keep inside or outside as a new cloud",
                    )
                    .clicked()
                {
                    if !self.crop.segment_active {
                        self.toggle_segment_mode();
                    }
                    ui.close_menu();
                }
                if ui
                    .button("Crop Box…")
                    .on_hover_text(
                        "Oriented 3D box with drag handles and numeric center, size, and rotation",
                    )
                    .clicked()
                {
                    if !self.crop.crop_box_active {
                        self.toggle_crop_box_mode();
                    } else {
                        self.crop.show_crop_window = true;
                    }
                    ui.close_menu();
                }
                if ui
                    .button("Scene Tree…")
                    .on_hover_text(
                        "Manage multiple clouds: visibility, rename, clone, delete, merge, and 4x4 affine transforms",
                    )
                    .clicked()
                {
                    self.crop.show_scene_window = true;
                    ui.close_menu();
                }
                if ui
                    .button("Scalar Fields…")
                    .on_hover_text(
                        "Inspect lossless typed scalar fields, live histogram, colormap/clamp sliders, arithmetic, and range filtering",
                    )
                    .clicked()
                {
                    self.survey.scalar.show_window = true;
                    ui.close_menu();
                }
                if ui
                    .button("TIN Surface & Contours…")
                    .on_hover_text("Build bare-earth TIN DTM and export LandXML 1.2 / contours DXF")
                    .clicked()
                {
                    self.surface.show_window = true;
                    ui.close_menu();
                }
                if ui
                    .button("Camera & Flythrough…")
                    .on_hover_text(
                        "Save camera viewpoints, play smooth flythroughs, and export H.264 MP4 video",
                    )
                    .clicked()
                {
                    self.camera_path.show_window = true;
                    ui.close_menu();
                }
            },
        );
    }
}
