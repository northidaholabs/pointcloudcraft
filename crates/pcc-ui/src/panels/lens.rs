use crate::theme;
use crate::viewport::{solo_class_bits, toggle_class_bits};
use crate::PccApp;
use eframe::egui;
use pcc_render::ColorMode;

impl PccApp {
    pub(crate) fn draw_lens_legend(&mut self, ctx: &egui::Context, viewport_rect: egui::Rect) {
        let show = matches!(
            self.color_mode,
            ColorMode::AsprsClass | ColorMode::Elevation
        ) || (self.color_mode == ColorMode::Rgb && !self.cloud.has_rgb);
        if !show {
            return;
        }
        let pos = egui::pos2(viewport_rect.right() - 16.0, viewport_rect.top() + 14.0);
        egui::Area::new(egui::Id::new("pcc_lens_legend"))
            .pivot(egui::Align2::RIGHT_TOP)
            .fixed_pos(pos)
            .order(theme::HUD_OVERLAY_ORDER)
            .show(ctx, |ui| {
                theme::glass_frame().show(ui, |ui| {
                    if self.color_mode == ColorMode::Rgb {
                        ui.label(
                            egui::RichText::new("RGB LENS")
                                .small()
                                .strong()
                                .color(theme::ACCENT_CYAN),
                        );
                        ui.label(
                            egui::RichText::new("No RGB channels in this scan — try Int or Elev.")
                                .small()
                                .color(egui::Color32::from_rgb(245, 190, 88)),
                        );
                    } else if self.color_mode == ColorMode::AsprsClass {
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new("ASPRS LENS")
                                    .small()
                                    .strong()
                                    .color(theme::ACCENT_CYAN),
                            );
                            if self.cloud.has_classifications
                                && self.class_mask != u32::MAX
                                && ui
                                    .small_button("All")
                                    .on_hover_text("Show all ASPRS classes")
                                    .clicked()
                            {
                                self.class_mask = u32::MAX;
                                self.sync_gcp_class_mask();
                            }
                        });
                        if !self.cloud.has_classifications {
                            ui.label(
                                egui::RichText::new(
                                    "Unclassified scan (all Class 0 — no ASPRS tags in file).",
                                )
                                .small()
                                .color(theme::ACCENT_AMBER),
                            );
                        } else {
                            let swatches: [(&str, u32, egui::Color32); 7] = [
                                ("Ground (2)", 1u32 << 2, theme::SWATCH_GROUND),
                                (
                                    "Low/Med Veg (3–4)",
                                    (1u32 << 3) | (1u32 << 4),
                                    theme::SWATCH_LOW_MED_VEG,
                                ),
                                ("High Veg (5)", 1u32 << 5, theme::SWATCH_VEG),
                                ("Building (6)", 1u32 << 6, theme::SWATCH_BUILDING),
                                ("Road (11)", 1u32 << 11, theme::SWATCH_ROAD),
                                ("Wire (14)", 1u32 << 14, theme::SWATCH_WIRE),
                                ("Pole (15)", 1u32 << 15, theme::SWATCH_POLE),
                            ];
                            for (name, bits, col) in swatches {
                                let visible = (self.class_mask & bits) != 0;
                                let swatch_col = if visible { col } else { theme::BORDER_HAIRLINE };
                                let mut text =
                                    egui::RichText::new(name).small().color(if visible {
                                        theme::TEXT_PRIMARY
                                    } else {
                                        theme::TEXT_MUTED
                                    });
                                if !visible {
                                    text = text.strikethrough();
                                }
                                let resp = ui
                                    .horizontal(|ui| {
                                        let (r, sw) = ui.allocate_exact_size(
                                            egui::vec2(10.0, 10.0),
                                            egui::Sense::click(),
                                        );
                                        ui.painter().rect_filled(r, 3.0, swatch_col);
                                        let lbl = ui.add(
                                            egui::Label::new(text).sense(egui::Sense::click()),
                                        );
                                        sw.union(lbl)
                                    })
                                    .inner
                                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                                    .on_hover_text("Click to toggle · Shift/Right-click to solo");
                                if resp.secondary_clicked()
                                    || (resp.clicked() && ctx.input(|i| i.modifiers.shift))
                                {
                                    self.class_mask = solo_class_bits(self.class_mask, bits);
                                    self.sync_gcp_class_mask();
                                } else if resp.clicked() {
                                    self.class_mask = toggle_class_bits(self.class_mask, bits);
                                    self.sync_gcp_class_mask();
                                }
                            }
                        }
                    } else {
                        let z0 = self.cloud.origin_world.z + self.cloud.bounds.min_local[2] as f64;
                        let z1 = self.cloud.origin_world.z + self.cloud.bounds.max_local[2] as f64;
                        ui.label(
                            egui::RichText::new("ELEVATION LENS")
                                .small()
                                .strong()
                                .color(theme::ACCENT_CYAN),
                        );
                        let range_label = match crate::viewport::clean_units(&self.cloud.crs.units)
                        {
                            Some(u) => format!("{:.1} – {:.1} {}", z0, z1, u),
                            None => format!("{:.1} – {:.1}", z0, z1),
                        };
                        ui.label(
                            egui::RichText::new(range_label)
                                .small()
                                .color(theme::TEXT_SECONDARY),
                        );
                    }
                });
            });
    }
}
