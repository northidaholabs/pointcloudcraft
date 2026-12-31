use crate::theme;
use crate::viewport::format_compact_count;
use crate::PccApp;
use eframe::egui;

impl PccApp {
    /// Compact top-bar controls to append additional tiles and inspect loaded tile metadata.
    pub(crate) fn draw_tile_controls(&mut self, ui: &mut egui::Ui) {
        let busy = self.loading.is_some() || self.tiles.append_rx.is_some();
        if ui
            .add_enabled(!busy, theme::pill_button("+ Tiles", false))
            .on_hover_text(
                "Append one or more .las/.laz/.ply/.tzf/.e57/.xyz/.txt/.csv/.asc/.pts tiles into shared f64 origin",
            )
            .clicked()
        {
            self.open_append_tiles_dialog_async();
        }
        if !self.tiles.records.is_empty() {
            let label = format!("Tiles ({})", self.tiles.records.len());
            if ui
                .add(theme::pill_button(&label, self.tiles.show_popover))
                .on_hover_text("Show loaded tile names, point counts, and local bounds")
                .clicked()
            {
                self.tiles.show_popover = !self.tiles.show_popover;
            }
        }
    }

    /// Floating popover summarizing all tiles merged into the active composite cloud.
    pub(crate) fn draw_tiles_popover(&mut self, ctx: &egui::Context) {
        if !self.tiles.show_popover {
            return;
        }
        let mut open = self.tiles.show_popover;
        egui::Window::new("Loaded Tiles")
            .open(&mut open)
            .order(theme::DIALOG_ORDER)
            .collapsible(false)
            .resizable(true)
            .default_width(340.0)
            .frame(theme::modal_frame())
            .anchor(egui::Align2::LEFT_TOP, [14.0, 82.0])
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(format!("COMPOSITE TILES ({})", self.tiles.records.len()))
                            .small()
                            .strong()
                            .color(theme::ACCENT_CYAN),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let busy = self.loading.is_some() || self.tiles.append_rx.is_some();
                        if ui
                            .add_enabled(!busy, egui::Button::new("+ Append Tile(s)").small())
                            .clicked()
                        {
                            self.open_append_tiles_dialog_async();
                        }
                    });
                });
                ui.separator();
                egui::ScrollArea::vertical()
                    .id_salt("pcc_tiles_popover_scroll")
                    .max_height(260.0)
                    .show(ui, |ui| {
                        for tile in &self.tiles.records {
                            let (bmin, bmax) = tile.bounds_local;
                            egui::Frame::NONE
                                .fill(theme::CARD_SURFACE)
                                .stroke(egui::Stroke::new(1.0_f32, theme::BORDER_HAIRLINE))
                                .corner_radius(theme::RADIUS_SM)
                                .inner_margin(egui::Margin::symmetric(8, 6))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            egui::RichText::new(&tile.name)
                                                .small()
                                                .strong()
                                                .color(theme::TEXT_PRIMARY),
                                        );
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                ui.label(
                                                    egui::RichText::new(format!(
                                                        "{} pts",
                                                        format_compact_count(tile.point_range.len())
                                                    ))
                                                    .small()
                                                    .color(theme::ACCENT_CYAN),
                                                );
                                            },
                                        );
                                    });
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "Local X [{:.1}, {:.1}]  Y [{:.1}, {:.1}]  Z [{:.1}, {:.1}]",
                                            bmin[0], bmax[0], bmin[1], bmax[1], bmin[2], bmax[2]
                                        ))
                                        .small()
                                        .color(theme::TEXT_MUTED),
                                    );
                                    if let Some(sha) = &tile.input_sha256 {
                                        let short: String = sha.chars().take(12).collect();
                                        ui.label(
                                            egui::RichText::new(format!("SHA-256: {}…", short))
                                                .small()
                                                .color(theme::TEXT_SECONDARY),
                                        );
                                    }
                                });
                            ui.add_space(4.0);
                        }
                    });
            });
        self.tiles.show_popover = open;
    }
}
