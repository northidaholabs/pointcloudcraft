//! Pair-picking window, pair table, and file dialogs.

use super::pair_pick_panel::PairPickTarget;
use crate::theme;
use crate::PccApp;
use eframe::egui;
use std::sync::mpsc;

impl PccApp {
    pub(crate) fn draw_pair_pick_window(&mut self, ctx: &egui::Context) {
        if !self.survey.align.pair.show_window {
            return;
        }
        let mut open = self.survey.align.pair.show_window;
        let mut load_ref = false;
        let mut load_aligned = false;
        let mut use_current_ref = false;
        let mut load_csv = false;
        let mut save_csv = false;
        let mut save_matrix = false;
        let mut apply = false;
        let mut delete_aligned = None;
        let mut delete_reference = None;
        let mut select_aligned = None;
        let mut select_reference = None;
        let mut edit_aligned = None;
        let mut edit_reference = None;
        let mut refresh_preview = false;
        let mut refresh_gpu = false;
        let mut clear_pairs = false;

        let aligned_name = self.cloud.name.clone();
        let reference_name = self
            .survey
            .align
            .pair
            .reference
            .as_ref()
            .map(|c| c.name.clone())
            .unwrap_or_else(|| "none".into());
        let aligned_picks = self.survey.align.pair.aligned_picks.clone();
        let reference_picks = self.survey.align.pair.reference_picks.clone();
        let selected_aligned = self.survey.align.pair.selected_aligned;
        let selected_reference = self.survey.align.pair.selected_reference;
        let preview = self.survey.align.pair.preview.clone();
        let last_error = self.survey.align.pair.last_error.clone();
        let status = self.survey.align.pair.status.clone();
        let complete = self.survey.align.pair.complete_pair_count();

        egui::Window::new("Align by Point Pairs")
            .order(theme::DIALOG_ORDER)
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .frame(theme::modal_frame())
            .default_width(540.0)
            .show(ctx, |ui| {
                ui.label(
                    "Choose the aligned cloud (moves) and the reference cloud (stays). Click matching points in the 3D view. Clicks snap to the nearest real point.",
                );
                ui.horizontal(|ui| {
                    ui.label("Aligned:");
                    ui.label(egui::RichText::new(&aligned_name).small().monospace());
                    if ui
                        .add(theme::pill_button("Load aligned cloud...", false))
                        .clicked()
                    {
                        load_aligned = true;
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Reference:");
                    ui.label(egui::RichText::new(&reference_name).small().monospace());
                    if ui
                        .add(theme::pill_button("Load reference cloud...", false))
                        .clicked()
                    {
                        load_ref = true;
                    }
                    if ui
                        .add(theme::pill_button("Use current cloud as reference", false))
                        .clicked()
                    {
                        use_current_ref = true;
                    }
                });
                ui.horizontal(|ui| {
                    if ui
                        .checkbox(&mut self.survey.align.pair.show_aligned, "Show aligned cloud")
                        .changed()
                    {
                        refresh_gpu = true;
                    }
                    if ui
                        .checkbox(
                            &mut self.survey.align.pair.show_reference,
                            "Show reference cloud",
                        )
                        .changed()
                    {
                        refresh_gpu = true;
                    }
                    ui.checkbox(&mut self.survey.align.pair.picking, "Pick points");
                });
                ui.horizontal(|ui| {
                    ui.label("Pick on:");
                    ui.radio_value(
                        &mut self.survey.align.pair.pick_target,
                        PairPickTarget::Auto,
                        "Auto",
                    );
                    ui.radio_value(
                        &mut self.survey.align.pair.pick_target,
                        PairPickTarget::Aligned,
                        "Aligned",
                    );
                    ui.radio_value(
                        &mut self.survey.align.pair.pick_target,
                        PairPickTarget::Reference,
                        "Reference",
                    );
                });
                ui.horizontal(|ui| {
                    if ui
                        .checkbox(&mut self.survey.align.pair.allow_scale, "Allow scale")
                        .changed()
                    {
                        refresh_preview = true;
                    }
                    if ui
                        .checkbox(
                            &mut self.survey.align.pair.lock_z_rotation,
                            "Lock Z rotation",
                        )
                        .changed()
                    {
                        refresh_preview = true;
                    }
                    ui.checkbox(
                        &mut self.survey.align.pair.refine_icp,
                        "Refine with ICP after apply",
                    );
                });
                ui.label("Select a point, then click the cloud or edit XYZ to replace it.");

                ui.separator();
                ui.columns(2, |cols| {
                    cols[0].label(egui::RichText::new("Aligned points").strong());
                    for (i, p) in aligned_picks.iter().enumerate() {
                        cols[0].horizontal(|ui| {
                            let selected = selected_aligned == Some(i);
                            if ui
                                .selectable_label(
                                    selected,
                                    format!("A{}  {:.3} {:.3} {:.3}", i + 1, p[0], p[1], p[2]),
                                )
                                .clicked()
                            {
                                select_aligned = Some(i);
                            }
                            if ui.small_button("Delete").clicked() {
                                delete_aligned = Some(i);
                            }
                        });
                    }
                    cols[1].label(egui::RichText::new("Reference points").strong());
                    for (i, p) in reference_picks.iter().enumerate() {
                        cols[1].horizontal(|ui| {
                            let selected = selected_reference == Some(i);
                            if ui
                                .selectable_label(
                                    selected,
                                    format!("R{}  {:.3} {:.3} {:.3}", i + 1, p[0], p[1], p[2]),
                                )
                                .clicked()
                            {
                                select_reference = Some(i);
                            }
                            if ui.small_button("Delete").clicked() {
                                delete_reference = Some(i);
                            }
                        });
                    }
                });

                if let Some(idx) = selected_aligned {
                    if let Some(p) = aligned_picks.get(idx).copied() {
                        let mut xyz = p;
                        ui.horizontal(|ui| {
                            ui.label(format!("Edit A{}", idx + 1));
                            ui.add(egui::DragValue::new(&mut xyz[0]).speed(0.01).prefix("X "));
                            ui.add(egui::DragValue::new(&mut xyz[1]).speed(0.01).prefix("Y "));
                            ui.add(egui::DragValue::new(&mut xyz[2]).speed(0.01).prefix("Z "));
                        });
                        if xyz != p {
                            edit_aligned = Some((idx, xyz));
                        }
                    }
                }
                if let Some(idx) = selected_reference {
                    if let Some(p) = reference_picks.get(idx).copied() {
                        let mut xyz = p;
                        ui.horizontal(|ui| {
                            ui.label(format!("Edit R{}", idx + 1));
                            ui.add(egui::DragValue::new(&mut xyz[0]).speed(0.01).prefix("X "));
                            ui.add(egui::DragValue::new(&mut xyz[1]).speed(0.01).prefix("Y "));
                            ui.add(egui::DragValue::new(&mut xyz[2]).speed(0.01).prefix("Z "));
                        });
                        if xyz != p {
                            edit_reference = Some((idx, xyz));
                        }
                    }
                }

                if let Some(preview) = &preview {
                    ui.add_space(6.0);
                    ui.label(
                        egui::RichText::new(format!(
                            "Live RMS {:.4}  (before {:.4})  scale {:.6}",
                            preview.after_rmse, preview.before_rmse, preview.transform.scale
                        ))
                        .monospace()
                        .color(theme::ACCENT_EMERALD),
                    );
                    for res in &preview.residuals {
                        ui.label(
                            egui::RichText::new(format!("{}  residual {:.4}", res.id, res.dist_3d))
                                .small()
                                .monospace(),
                        );
                    }
                } else {
                    ui.label("Pick at least 3 complete pairs to see live residuals and RMS.");
                }

                ui.separator();
                ui.horizontal(|ui| {
                    if ui
                        .add(theme::pill_button("Load pairs CSV...", false))
                        .clicked()
                    {
                        load_csv = true;
                    }
                    if ui
                        .add_enabled(
                            complete > 0,
                            theme::pill_button("Save pairs CSV...", false),
                        )
                        .clicked()
                    {
                        save_csv = true;
                    }
                    if ui
                        .add(theme::pill_button("Export 4x4 matrix...", false))
                        .clicked()
                    {
                        save_matrix = true;
                    }
                });
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(complete >= 3, theme::pill_button("Apply alignment", true))
                        .clicked()
                    {
                        apply = true;
                    }
                    if ui.add(theme::pill_button("Clear pairs", false)).clicked() {
                        clear_pairs = true;
                    }
                });
                if let Some(err) = &last_error {
                    ui.label(egui::RichText::new(err).small().color(theme::ACCENT_ROSE));
                } else if !status.is_empty() {
                    ui.label(
                        egui::RichText::new(&status)
                            .small()
                            .color(theme::TEXT_SECONDARY),
                    );
                }
            });

        let was_open = self.survey.align.pair.show_window;
        self.survey.align.pair.show_window = open;
        if was_open && !open {
            self.survey.align.pair.picking = false;
            self.pending_gpu_upload = Some(std::sync::Arc::clone(&self.cloud.points));
        } else if open && !was_open {
            self.survey.align.pair.picking = true;
            self.refresh_pair_pick_gpu();
        }
        if let Some(i) = select_aligned {
            self.survey.align.pair.selected_aligned = Some(i);
        }
        if let Some(i) = select_reference {
            self.survey.align.pair.selected_reference = Some(i);
        }
        if let Some((i, xyz)) = edit_aligned {
            if i < self.survey.align.pair.aligned_picks.len() {
                self.survey.align.pair.aligned_picks[i] = xyz;
                refresh_preview = true;
            }
        }
        if let Some((i, xyz)) = edit_reference {
            if i < self.survey.align.pair.reference_picks.len() {
                self.survey.align.pair.reference_picks[i] = xyz;
                refresh_preview = true;
            }
        }
        if refresh_preview {
            self.refresh_pair_pick_preview();
        }
        if refresh_gpu {
            self.refresh_pair_pick_gpu();
        }
        if let Some(i) = delete_aligned {
            if i < self.survey.align.pair.aligned_picks.len() {
                self.survey.align.pair.aligned_picks.remove(i);
                self.survey.align.pair.selected_aligned = None;
                self.refresh_pair_pick_preview();
            }
        }
        if let Some(i) = delete_reference {
            if i < self.survey.align.pair.reference_picks.len() {
                self.survey.align.pair.reference_picks.remove(i);
                self.survey.align.pair.selected_reference = None;
                self.refresh_pair_pick_preview();
            }
        }
        if clear_pairs {
            self.survey.align.pair.aligned_picks.clear();
            self.survey.align.pair.reference_picks.clear();
            self.survey.align.pair.preview = None;
        }
        if use_current_ref {
            self.use_current_cloud_as_pair_reference();
        }
        if apply {
            if let Err(e) = self.apply_pair_pick_alignment() {
                self.survey.align.pair.last_error = Some(e);
            }
        }
        self.spawn_pair_pick_dialogs(load_ref, load_aligned, load_csv, save_csv, save_matrix);
    }

    fn spawn_pair_pick_dialogs(
        &mut self,
        load_ref: bool,
        load_aligned: bool,
        load_csv: bool,
        save_csv: bool,
        save_matrix: bool,
    ) {
        if load_ref && self.survey.align.pair.load_ref_rx.is_none() {
            let (tx, rx) = mpsc::channel();
            self.survey.align.pair.load_ref_rx = Some(rx);
            std::thread::spawn(move || {
                let p = rfd::FileDialog::new()
                    .add_filter("Point Cloud", &["las", "laz", "ply", "e57", "tzf"])
                    .pick_file();
                if let Err(err) = tx.send(p) {
                    eprintln!("pcc dialog: receiver dropped: {err}");
                }
            });
        }
        if load_aligned && self.survey.align.pair.load_aligned_rx.is_none() {
            let (tx, rx) = mpsc::channel();
            self.survey.align.pair.load_aligned_rx = Some(rx);
            std::thread::spawn(move || {
                let p = rfd::FileDialog::new()
                    .add_filter("Point Cloud", &["las", "laz", "ply", "e57", "tzf"])
                    .pick_file();
                if let Err(err) = tx.send(p) {
                    eprintln!("pcc dialog: receiver dropped: {err}");
                }
            });
        }
        if load_csv && self.survey.align.pair.load_csv_rx.is_none() {
            let (tx, rx) = mpsc::channel();
            self.survey.align.pair.load_csv_rx = Some(rx);
            std::thread::spawn(move || {
                let p = rfd::FileDialog::new()
                    .add_filter("CSV Correspondences", &["csv", "txt"])
                    .pick_file();
                if let Err(err) = tx.send(p) {
                    eprintln!("pcc dialog: receiver dropped: {err}");
                }
            });
        }
        if save_csv && self.survey.align.pair.save_csv_rx.is_none() {
            let (tx, rx) = mpsc::channel();
            self.survey.align.pair.save_csv_rx = Some(rx);
            std::thread::spawn(move || {
                let p = rfd::FileDialog::new()
                    .add_filter("CSV Correspondences", &["csv"])
                    .set_file_name("point_pairs.csv")
                    .save_file();
                if let Err(err) = tx.send(p) {
                    eprintln!("pcc dialog: receiver dropped: {err}");
                }
            });
        }
        if save_matrix && self.survey.align.pair.save_matrix_rx.is_none() {
            let (tx, rx) = mpsc::channel();
            self.survey.align.pair.save_matrix_rx = Some(rx);
            std::thread::spawn(move || {
                let p = rfd::FileDialog::new()
                    .add_filter("4x4 matrix", &["txt"])
                    .set_file_name("alignment_4x4.txt")
                    .save_file();
                if let Err(err) = tx.send(p) {
                    eprintln!("pcc dialog: receiver dropped: {err}");
                }
            });
        }
    }
}
