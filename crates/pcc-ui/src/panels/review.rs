use crate::theme;
use crate::workspace::{
    qa_flag_is_visible, FeatureRef, PolylineEditTarget, QaStatusFilter, ReviewFeatureItem,
    ReviewTab,
};
use crate::PccApp;
use eframe::egui;
use pcc_core::{
    delete_polyline_vertex, join_polylines, split_polyline_at_vertex, FeatureOrigin,
    FeatureReviewStatus, QaQueue, QaStatus,
};
use std::collections::BTreeMap;

pub(crate) const STANDARD_SURVEY_LAYERS: &[&str] = &[
    "CURB",
    "PAVEMENT_EDGE",
    "MARKING",
    "CENTERLINE",
    "BREAKLINE",
    "SHOULDER",
    "FENCE",
];

pub(crate) fn format_qa_card_title(flag_id: &str, layer: &str) -> String {
    let id = flag_id.trim();
    if id.is_empty() {
        layer.to_string()
    } else {
        format!("{} · {}", id, layer)
    }
}

pub(crate) const VERIFY_ACTION_LABEL: &str = "+ Verify (A)";
pub(crate) const QA_SHORTCUT_HINT: &str =
    "[A] Verify · [R] Reject · [E] Modify · [Space] Next · [Bksp] Prev · [P] +Point";

pub(crate) fn qa_actions_enabled(visible_flag_count: usize) -> bool {
    visible_flag_count > 0
}

impl PccApp {
    pub(crate) fn draw_review_panel(&mut self, ctx: &egui::Context) {
        if !self.show_qa {
            return;
        }
        let panel_frame = egui::Frame::NONE
            .fill(theme::PANEL_SURFACE)
            .stroke(egui::Stroke::new(1.0_f32, theme::BORDER_HAIRLINE))
            .inner_margin(egui::Margin::same(12));

        egui::SidePanel::right("pcc_qa_panel")
            .default_width(296.0)
            .frame(panel_frame)
            .show(ctx, |ui| {
                let (pending, accepted, rejected) = self.qa_queue.counts();
                let total = self.qa_queue.flags.len().max(1);
                let progress = (accepted + rejected) as f32 / total as f32;

                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("PUNCHCARD REVIEW")
                            .small()
                            .strong()
                            .color(theme::ACCENT_CYAN),
                    );
                });
                ui.add_space(4.0);

                let all_feat_count = self.all_review_features().len();
                ui.horizontal(|ui| {
                    if ui
                        .add(theme::pill_button(
                            format!("QA Flags ({})", self.qa_queue.flags.len()),
                            self.review_tab == ReviewTab::QaFlags,
                        ))
                        .clicked()
                    {
                        self.review_tab = ReviewTab::QaFlags;
                        self.inline_edit.clear_active_tools();
                    }
                    if ui
                        .add(theme::pill_button(
                            format!("All Features ({})", all_feat_count),
                            self.review_tab == ReviewTab::AllFeatures,
                        ))
                        .clicked()
                    {
                        self.review_tab = ReviewTab::AllFeatures;
                        self.inline_edit.clear_active_tools();
                    }
                });
                ui.add_space(4.0);

                // Build unified layer counts from CAD overlay (polylines + points) + added + QA flags so
                // layer checkboxes filter 3D lines, 3D pole/sign beacons, AND QA pins/cards together.
                let mut layer_counts: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new();
                if let Some(ov) = &self.overlay_dxf {
                    for pl in &ov.polylines {
                        layer_counts.entry(pl.layer.clone()).or_default().0 += 1;
                    }
                    for pt in &ov.points {
                        layer_counts.entry(pt.layer.clone()).or_default().1 += 1;
                    }
                }
                for pt in &self.added_points {
                    layer_counts.entry(pt.layer.clone()).or_default().1 += 1;
                }
                for pl in &self.drafted_polylines {
                    layer_counts.entry(pl.layer.clone()).or_default().0 += 1;
                }
                for f in &self.qa_queue.flags {
                    layer_counts.entry(f.layer.clone()).or_default().2 += 1;
                }
                if !layer_counts.is_empty() {
                    let total_pl: usize = layer_counts.values().map(|(p, _, _)| *p).sum();
                    let total_pts: usize = layer_counts.values().map(|(_, pt, _)| *pt).sum();
                    let mut clear_dxf = false;
                    let mut clear_qa = false;
                    let mut layers_changed = false;
                    egui::CollapsingHeader::new(format!(
                        "Layers ({} · {} lines · {} pts)",
                        layer_counts.len(),
                        total_pl,
                        total_pts
                    ))
                    .default_open(true)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            if ui.small_button("All").clicked() {
                                self.overlay_hidden_layers.clear();
                                layers_changed = true;
                            }
                            if ui.small_button("None").clicked() {
                                self.overlay_hidden_layers =
                                    layer_counts.keys().cloned().collect();
                                layers_changed = true;
                            }
                            if self.overlay_dxf.is_some() && ui.small_button("Clear DXF").clicked()
                            {
                                clear_dxf = true;
                            }
                            if !self.qa_queue.flags.is_empty()
                                && ui.small_button("Clear QA").clicked()
                            {
                                clear_qa = true;
                            }
                        });
                        let layers_max_h = (ui.available_height() * 0.25).clamp(56.0, 120.0);
                        egui::ScrollArea::vertical()
                            .id_salt("pcc_layers_scroll")
                            .max_height(layers_max_h)
                            .min_scrolled_height(0.0)
                            .auto_shrink([false, true])
                            .show(ui, |ui| {
                                for (layer, (pl_cnt, pt_cnt, qa_cnt)) in &layer_counts {
                                    let mut visible = !self.overlay_hidden_layers.contains(layer);
                                    let mut parts = Vec::new();
                                    if *pl_cnt > 0 {
                                        parts.push(format!("{} lines", pl_cnt));
                                    }
                                    if *pt_cnt > 0 {
                                        parts.push(format!("{} pts", pt_cnt));
                                    }
                                    if *qa_cnt > 0 {
                                        parts.push(format!("{} QA", qa_cnt));
                                    }
                                    let label = format!("{} ({})", layer, parts.join(" · "));
                                    if ui.checkbox(&mut visible, label).changed() {
                                        if visible {
                                            self.overlay_hidden_layers.remove(layer);
                                        } else {
                                            self.overlay_hidden_layers.insert(layer.clone());
                                        }
                                        layers_changed = true;
                                    }
                                }
                            });
                    });
                    if clear_dxf {
                        self.overlay_dxf = None;
                        self.overlay_hidden_layers.clear();
                        self.undo_stack.clear();
                        self.redo_stack.clear();
                        self.active_feature_id = None;
                        self.inline_edit.clear_active_tools();
                        self.status_msg = "Cleared CAD DXF overlay".into();
                        self.refresh_lines();
                    }
                    if clear_qa {
                        self.qa_queue = QaQueue::default();
                        self.undo_stack.clear();
                        self.redo_stack.clear();
                        self.inline_edit.clear_active_tools();
                        self.status_msg = "Cleared Glass-Box QA queue".into();
                        self.refresh_lines();
                    }
                    if !clear_dxf && !clear_qa && layers_changed {
                        self.refresh_lines();
                    }
                    ui.separator();
                }

                let mut filter_changed = false;
                ui.horizontal(|ui| {
                    filter_changed |= ui
                        .selectable_value(&mut self.qa_status_filter, QaStatusFilter::All, "All")
                        .changed();
                    filter_changed |= ui
                        .selectable_value(
                            &mut self.qa_status_filter,
                            QaStatusFilter::Pending,
                            "Unrev",
                        )
                        .changed();
                    filter_changed |= ui
                        .selectable_value(
                            &mut self.qa_status_filter,
                            QaStatusFilter::Accepted,
                            "Ok",
                        )
                        .changed();
                    filter_changed |= ui
                        .selectable_value(
                            &mut self.qa_status_filter,
                            QaStatusFilter::Rejected,
                            "Rej",
                        )
                        .changed();
                });
                if filter_changed {
                    self.refresh_lines();
                }
                ui.add_space(4.0);

                if self.review_tab == ReviewTab::QaFlags {
                    let bar_accent = if pending == 0 && (accepted + rejected) > 0 {
                        theme::ACCENT_EMERALD
                    } else {
                        theme::ACCENT_CYAN
                    };
                    theme::progress_track(
                        ui,
                        progress,
                        bar_accent,
                        &format!(
                            "{}/{} QA reviewed · {} pending",
                            accepted + rejected,
                            self.qa_queue.flags.len(),
                            pending
                        ),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new(QA_SHORTCUT_HINT)
                            .small()
                            .color(theme::TEXT_MUTED),
                    );
                    ui.separator();

                    let mut clicked_idx = None;
                    let visible_qa_count = self
                        .qa_queue
                        .flags
                        .iter()
                        .filter(|f| {
                            qa_flag_is_visible(
                                f,
                                &self.overlay_hidden_layers,
                                self.qa_status_filter,
                            )
                        })
                        .count();
                    let can_act = qa_actions_enabled(visible_qa_count);
                    let has_modify_bar = can_act && self.qa_queue.active().is_some();
                    let (scroll_h, modify_scroll_h) =
                        crate::panels::inline_edit::qa_flags_layout_heights(
                            ui.available_height(),
                            has_modify_bar,
                            self.inline_edit.modify_open,
                        );
                    let want_scroll = std::mem::take(&mut self.scroll_to_active_review);
                    egui::ScrollArea::vertical()
                        .id_salt("pcc_qa_scroll")
                        .max_height(scroll_h)
                        .min_scrolled_height(0.0)
                        .scroll_bar_visibility(
                            egui::scroll_area::ScrollBarVisibility::AlwaysVisible,
                        )
                        .show(ui, |ui| {
                            if self.qa_queue.flags.is_empty() {
                                ui.label(
                                    egui::RichText::new("No QA flags to review.")
                                        .small()
                                        .color(theme::TEXT_MUTED),
                                );
                            }
                            for (idx, flag) in self.qa_queue.flags.iter().enumerate() {
                                if !qa_flag_is_visible(
                                    flag,
                                    &self.overlay_hidden_layers,
                                    self.qa_status_filter,
                                ) {
                                    continue;
                                }
                                let selected = idx == self.qa_queue.active_index;
                                let (badge, color) = match flag.status {
                                    QaStatus::Pending => ("PENDING", theme::ACCENT_AMBER),
                                    QaStatus::Accepted => ("VERIFIED", theme::ACCENT_EMERALD),
                                    QaStatus::Rejected => ("REJECTED", theme::ACCENT_ROSE),
                                };
                                let frame = theme::card_frame(if selected {
                                    Some(theme::BORDER_CYAN_ACTIVE)
                                } else {
                                    None
                                })
                                .fill(if selected {
                                    theme::INTERACTIVE_ACTIVE
                                } else {
                                    theme::CARD_SURFACE
                                })
                                .inner_margin(egui::Margin {
                                    left: 13,
                                    right: 11,
                                    top: 10,
                                    bottom: 10,
                                });
                                let out = frame.show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.horizontal(|ui| {
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                ui.label(
                                                    egui::RichText::new(format!(
                                                        "{:.0}%",
                                                        flag.confidence * 100.0
                                                    ))
                                                    .small()
                                                    .color(theme::TEXT_MUTED),
                                                );
                                                ui.with_layout(
                                                    egui::Layout::left_to_right(
                                                        egui::Align::Center,
                                                    ),
                                                    |ui| {
                                                        ui.label(
                                                            egui::RichText::new(badge)
                                                                .small()
                                                                .strong()
                                                                .color(color),
                                                        );
                                                        ui.add(
                                                            egui::Label::new(
                                                                egui::RichText::new(
                                                                    format_qa_card_title(
                                                                        &flag.id,
                                                                        &flag.layer,
                                                                    ),
                                                                )
                                                                .strong()
                                                                .color(theme::TEXT_PRIMARY),
                                                            )
                                                            .truncate(),
                                                        );
                                                    },
                                                );
                                            },
                                        );
                                    });
                                    ui.add_space(2.0);
                                    ui.label(
                                        egui::RichText::new(&flag.reason)
                                            .small()
                                            .color(theme::TEXT_SECONDARY),
                                    );
                                    self.draw_qa_station_label(ui, flag.pos_local);
                                });
                                theme::paint_card_stripe(ui, out.response.rect, color);
                                let resp = out.response.interact(egui::Sense::click());
                                if selected && want_scroll {
                                    resp.scroll_to_me(Some(egui::Align::Center));
                                }
                                if resp.clicked() {
                                    clicked_idx = Some(idx);
                                }
                                ui.add_space(6.0);
                            }
                        });
                    if let Some(idx) = clicked_idx {
                        self.qa_queue.active_index = idx;
                        self.inline_edit.clear_active_tools();
                        self.focus_active_qa();
                    }

                    ui.separator();
                    ui.horizontal(|ui| {
                        if ui
                            .add_enabled(
                                can_act,
                                theme::accent_button(
                                    VERIFY_ACTION_LABEL,
                                    theme::EMERALD_SOLID,
                                    theme::TEXT_PRIMARY,
                                ),
                            )
                            .clicked()
                            && self.set_active_qa_status_with_undo(QaStatus::Accepted)
                        {
                            self.refresh_lines();
                            self.focus_active_qa();
                        }
                        if ui
                            .add_enabled(
                                can_act,
                                theme::accent_button(
                                    "x Reject (R)",
                                    theme::ROSE_SOLID,
                                    theme::TEXT_PRIMARY,
                                ),
                            )
                            .clicked()
                            && self.set_active_qa_status_with_undo(QaStatus::Rejected)
                        {
                            self.refresh_lines();
                            self.focus_active_qa();
                        }
                    });
                    if can_act {
                        self.draw_qa_inline_modify_bar(ui, modify_scroll_h);
                    }
                    self.draw_local_adapt_section(ui);
                } else {
                    // All Features Punchcard Tab
                    let summary = self.layer_punchcard_summary();
                    let vis_features = self.visible_review_features();
                    let (tot_all, tot_ver, tot_rej) = summary
                        .values()
                        .fold((0usize, 0usize, 0usize), |(t, v, r), s| {
                            (t + s.total, v + s.verified, r + s.rejected)
                        });
                    let feat_prog = (tot_ver + tot_rej) as f32 / tot_all.max(1) as f32;
                    theme::progress_track(
                        ui,
                        feat_prog,
                        if tot_all > 0 && tot_ver + tot_rej == tot_all {
                            theme::ACCENT_EMERALD
                        } else {
                            theme::ACCENT_CYAN
                        },
                        &format!(
                            "{}/{} punched ({} ok · {} rej)",
                            tot_ver + tot_rej,
                            tot_all,
                            tot_ver,
                            tot_rej
                        ),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new(
                            "[A] Verify · [R] Reject · [Space] Next · [Bksp] Prev · [P] +Point",
                        )
                        .small()
                        .color(theme::TEXT_MUTED),
                    );
                    ui.separator();

                    let mut clicked_feat: Option<ReviewFeatureItem> = None;
                    let pre_selected_source = self
                        .active_feature_id
                        .as_deref()
                        .and_then(|id| vis_features.iter().find(|it| it.id == id))
                        .map(|it| it.source);
                    let (scroll_h, edit_scroll_h) =
                        crate::panels::inline_edit::all_features_layout_heights(
                            ui.available_height(),
                            pre_selected_source,
                        );
                    let want_scroll = std::mem::take(&mut self.scroll_to_active_review);
                    let cap = vis_features.len().min(400);
                    egui::ScrollArea::vertical()
                        .id_salt("pcc_features_scroll")
                        .max_height(scroll_h)
                        .min_scrolled_height(0.0)
                        .scroll_bar_visibility(
                            egui::scroll_area::ScrollBarVisibility::AlwaysVisible,
                        )
                        .show(ui, |ui| {
                            for item in &vis_features[..cap] {
                                let selected =
                                    self.active_feature_id.as_deref() == Some(item.id.as_str());
                                let (badge, color) = match item.status {
                                    FeatureReviewStatus::Unreviewed => {
                                        ("UNREV", theme::ACCENT_AMBER)
                                    }
                                    FeatureReviewStatus::Verified => {
                                        ("VERIFIED", theme::ACCENT_EMERALD)
                                    }
                                    FeatureReviewStatus::Rejected => ("REJECTED", theme::ACCENT_ROSE),
                                };
                                let frame = theme::card_frame(if selected {
                                    Some(theme::BORDER_CYAN_ACTIVE)
                                } else {
                                    None
                                })
                                .fill(if selected {
                                    theme::INTERACTIVE_ACTIVE
                                } else {
                                    theme::CARD_SURFACE
                                })
                                .inner_margin(egui::Margin {
                                    left: 13,
                                    right: 10,
                                    top: 7,
                                    bottom: 7,
                                });
                                let out = frame.show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            egui::RichText::new(badge)
                                                .small()
                                                .strong()
                                                .color(color),
                                        );
                                        ui.label(
                                            egui::RichText::new(&item.label)
                                                .strong()
                                                .color(theme::TEXT_PRIMARY),
                                        );
                                        if item.origin == FeatureOrigin::AddedByHuman {
                                            ui.label(
                                                egui::RichText::new("HUMAN")
                                                    .small()
                                                    .strong()
                                                    .color(theme::ACCENT_CYAN),
                                            );
                                        }
                                    });
                                });
                                theme::paint_card_stripe(ui, out.response.rect, color);
                                let resp = out.response.interact(egui::Sense::click());
                                if selected && want_scroll {
                                    resp.scroll_to_me(Some(egui::Align::Center));
                                }
                                if resp.clicked() {
                                    clicked_feat = Some(item.clone());
                                }
                                ui.add_space(5.0);
                            }
                            if vis_features.len() > cap {
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Showing first {} of {} — uncheck large layers (e.g. CURB) to narrow",
                                        cap,
                                        vis_features.len()
                                    ))
                                    .small()
                                    .color(theme::TEXT_MUTED),
                                );
                            }
                        });
                    if let Some(item) = clicked_feat {
                        self.inline_edit.clear_active_tools();
                        self.focus_review_feature(&item);
                    }
                    if let Some(sel) = self
                        .active_feature_id
                        .as_deref()
                        .and_then(|id| vis_features.iter().find(|it| it.id == id))
                        .cloned()
                    {
                        let mut draw_edit = |ui: &mut egui::Ui| {
                        let poly_target = match sel.source {
                            FeatureRef::OverlayPolyline(idx) => {
                                Some((PolylineEditTarget::Overlay, idx))
                            }
                            FeatureRef::DraftedPolyline(idx) => {
                                Some((PolylineEditTarget::Drafted, idx))
                            }
                            FeatureRef::OverlayPoint(_) | FeatureRef::AddedPoint(_) => {
                                self.draw_point_asset_inline_edit(ui, &sel);
                                None
                            }
                        };
                        if let Some((target, poly_idx)) = poly_target {
                            ui.separator();
                            self.draw_polyline_layer_picker(
                                ui,
                                &sel,
                                target,
                                poly_idx,
                                &layer_counts,
                            );
                            let join_partner =
                                self.find_nearest_join_partner(target, poly_idx);
                            ui.horizontal(|ui| {
                                if ui
                                    .small_button("Del Vtx")
                                    .on_hover_text(
                                        "Delete midpoint vertex (removes polyline if <2 vertices)",
                                    )
                                    .clicked()
                                {
                                    let v_idx = sel.vertex_count / 2;
                                    let old_id = sel.id.clone();
                                    match self.apply_polyline_edit(target, |doc| {
                                        delete_polyline_vertex(doc, poly_idx, v_idx)
                                    }) {
                                        Ok(removed) => {
                                            let new_ids: Vec<String> = if removed {
                                                Vec::new()
                                            } else {
                                                self.polyline_id_at(target, poly_idx)
                                                    .into_iter()
                                                    .collect()
                                            };
                                            self.reconcile_polyline_edit_metadata(
                                                &[old_id],
                                                &new_ids,
                                            );
                                            self.refresh_lines();
                                            self.status_msg = if removed {
                                                "Removed degenerate polyline".into()
                                            } else {
                                                format!("Deleted vertex {}", v_idx)
                                            };
                                        }
                                        Err(e) => {
                                            self.status_msg = format!("Edit error: {}", e);
                                        }
                                    }
                                }
                                if ui
                                    .add_enabled(
                                        sel.vertex_count >= 3,
                                        egui::Button::new("Split").small(),
                                    )
                                    .on_hover_text("Split polyline at midpoint vertex")
                                    .clicked()
                                {
                                    let v_idx = sel.vertex_count / 2;
                                    let old_id = sel.id.clone();
                                    match self.apply_polyline_edit(target, |doc| {
                                        split_polyline_at_vertex(doc, poly_idx, v_idx)
                                    }) {
                                        Ok((first_idx, second_idx)) => {
                                            let new_ids: Vec<String> = [
                                                self.polyline_id_at(target, first_idx),
                                                self.polyline_id_at(target, second_idx),
                                            ]
                                            .into_iter()
                                            .flatten()
                                            .collect();
                                            self.reconcile_polyline_edit_metadata(
                                                &[old_id],
                                                &new_ids,
                                            );
                                            self.refresh_lines();
                                            self.status_msg =
                                                format!("Split polyline at vertex {}", v_idx);
                                        }
                                        Err(e) => {
                                            self.status_msg = format!("Edit error: {}", e);
                                        }
                                    }
                                }
                                if ui
                                    .add_enabled(
                                        join_partner.is_some(),
                                        egui::Button::new("Join").small(),
                                    )
                                    .on_hover_text("Join with nearest polyline on same layer")
                                    .clicked()
                                {
                                    if let Some(partner_idx) = join_partner {
                                        let old_ids: Vec<String> = [
                                            Some(sel.id.clone()),
                                            self.polyline_id_at(target, partner_idx),
                                        ]
                                        .into_iter()
                                        .flatten()
                                        .collect();
                                        match self.apply_polyline_edit(target, |doc| {
                                            join_polylines(doc, poly_idx, partner_idx)
                                        }) {
                                            Ok(merged_idx) => {
                                                let new_ids: Vec<String> = self
                                                    .polyline_id_at(target, merged_idx)
                                                    .into_iter()
                                                    .collect();
                                                self.reconcile_polyline_edit_metadata(
                                                    &old_ids,
                                                    &new_ids,
                                                );
                                                self.refresh_lines();
                                                self.status_msg =
                                                    "Joined nearest same-layer polyline".into();
                                            }
                                            Err(e) => {
                                                self.status_msg = format!("Edit error: {}", e);
                                            }
                                        }
                                    }
                                }
                                if ui
                                    .add(theme::pill_button(
                                        "Drag Vtx",
                                        self.inline_edit.vertex_drag_mode,
                                    ))
                                    .on_hover_text("Toggle draggable 3D vertex handles")
                                    .clicked()
                                {
                                    self.inline_edit.vertex_drag_mode =
                                        !self.inline_edit.vertex_drag_mode;
                                    if self.inline_edit.vertex_drag_mode {
                                        self.inline_edit.pick_move_target = None;
                                    }
                                }
                            });
                        }
                        };
                        if let Some(edit_h) = edit_scroll_h {
                            egui::ScrollArea::vertical()
                                .id_salt("pcc_feat_edit_scroll")
                                .max_height(edit_h)
                                .min_scrolled_height(0.0)
                                .auto_shrink([false, true])
                                .show(ui, draw_edit);
                        } else {
                            draw_edit(ui);
                        }
                    }
                    ui.separator();
                    let can_act = qa_actions_enabled(vis_features.len());
                    ui.horizontal(|ui| {
                        if ui
                            .add_enabled(
                                can_act,
                                theme::accent_button(
                                    VERIFY_ACTION_LABEL,
                                    theme::EMERALD_SOLID,
                                    theme::TEXT_PRIMARY,
                                ),
                            )
                            .clicked()
                        {
                            self.punch_active_feature(FeatureReviewStatus::Verified);
                        }
                        if ui
                            .add_enabled(
                                can_act,
                                theme::accent_button(
                                    "x Reject (R)",
                                    theme::ROSE_SOLID,
                                    theme::TEXT_PRIMARY,
                                ),
                            )
                            .clicked()
                        {
                            self.punch_active_feature(FeatureReviewStatus::Rejected);
                        }
                        if ui
                            .add_enabled(can_act, egui::Button::new("<").small())
                            .on_hover_text("Previous (Backspace)")
                            .clicked()
                        {
                            self.step_visible_review(-1);
                        }
                        if ui
                            .add_enabled(can_act, egui::Button::new(">").small())
                            .on_hover_text("Next (Space)")
                            .clicked()
                        {
                            self.step_visible_review(1);
                        }
                    });
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;
    use pcc_core::DxfPoint3d;
    use std::collections::BTreeMap;

    fn button_disabled_states(app: &mut PccApp) -> BTreeMap<String, bool> {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(1280.0, 720.0),
            )),
            ..Default::default()
        };
        let out = ctx.run(input, |ctx| {
            app.draw_review_panel(ctx);
        });
        let update = out
            .platform_output
            .accesskit_update
            .expect("accesskit_update should be emitted when accesskit is enabled");
        let mut states = BTreeMap::new();
        for (_id, node) in update.nodes {
            if node.role() == egui::accesskit::Role::Button {
                if let Some(label) = node.label() {
                    states.insert(label.to_string(), node.is_disabled());
                }
            }
        }
        states
    }

    #[test]
    fn qa_card_title_includes_flag_id_when_present() {
        assert_eq!(format_qa_card_title("QA-005", "POLE"), "QA-005 · POLE");
        assert_eq!(format_qa_card_title("", "POLE"), "POLE");
        assert_eq!(format_qa_card_title("   ", "SIGN"), "SIGN");
    }

    #[test]
    fn qa_actions_disabled_when_empty_and_labels_use_verify() {
        assert!(!qa_actions_enabled(0));
        assert!(qa_actions_enabled(1));
        assert!(qa_actions_enabled(5));
        assert_eq!(VERIFY_ACTION_LABEL, "+ Verify (A)");
        assert!(QA_SHORTCUT_HINT.contains("[A] Verify"));
    }

    #[test]
    fn all_features_action_buttons_disabled_when_empty_or_filtered_out() {
        let mut app = test_app(false);
        app.show_qa = true;
        app.review_tab = ReviewTab::AllFeatures;

        // Case 1: empty (0 features).
        let empty = button_disabled_states(&mut app);
        for label in [VERIFY_ACTION_LABEL, "x Reject (R)", "<", ">"] {
            assert_eq!(
                empty.get(label).copied(),
                Some(true),
                "expected button {label:?} to exist and be disabled when empty; got {empty:?}"
            );
        }

        // Case 2: populated (1 visible feature).
        app.added_points.push(DxfPoint3d {
            layer: "POLE".into(),
            pos: [1.0, 2.0, 3.0],
        });
        let populated = button_disabled_states(&mut app);
        for label in [VERIFY_ACTION_LABEL, "x Reject (R)", "<", ">"] {
            assert_eq!(
                populated.get(label).copied(),
                Some(false),
                "expected button {label:?} to exist and be enabled with 1 visible feature; got {populated:?}"
            );
        }

        // Case 3: filtered to 0 visible features.
        app.overlay_hidden_layers.insert("POLE".into());
        let filtered = button_disabled_states(&mut app);
        for label in [VERIFY_ACTION_LABEL, "x Reject (R)", "<", ">"] {
            assert_eq!(
                filtered.get(label).copied(),
                Some(true),
                "expected button {label:?} to exist and be disabled when filtered empty; got {filtered:?}"
            );
        }
    }

    fn realistic_six_layer_overlay() -> pcc_core::DxfDocument {
        let mut polylines = Vec::new();
        for (li, layer) in ["CURB", "PAVEMENT_EDGE", "MARKING"].iter().enumerate() {
            for i in 0..8 {
                let y = (li * 10 + i) as f64;
                polylines.push(pcc_core::DxfPolyline3d {
                    layer: (*layer).into(),
                    vertices: vec![[0.0, y, 0.0], [10.0, y, 0.0], [20.0, y, 0.0]],
                    closed: false,
                });
            }
        }
        let mut points = Vec::new();
        for (li, layer) in ["POLE", "SIGN", "SIGNAL"].iter().enumerate() {
            for i in 0..4 {
                points.push(DxfPoint3d {
                    layer: (*layer).into(),
                    pos: [i as f64 * 5.0, li as f64 * 4.0, 1.0],
                });
            }
        }
        pcc_core::DxfDocument {
            polylines,
            points,
            header_comment: None,
        }
    }

    fn right_panel_button_bounds(
        app: &mut PccApp,
        size: [f32; 2],
    ) -> (f32, BTreeMap<String, egui::accesskit::Rect>) {
        let ctx = egui::Context::default();
        crate::theme::apply_spatial_studio_theme(&ctx);
        ctx.enable_accesskit();
        let mut qa_panel_top = 0.0;
        let mut qa_panel_bottom = size[1];
        let mut qa_panel_left = size[0] - 320.0;
        let mut last_update = None;
        for _ in 0..2 {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::pos2(0.0, 0.0),
                    egui::vec2(size[0], size[1]),
                )),
                ..Default::default()
            };
            let out = ctx.run(input, |ctx| {
                app.draw_top_bar(ctx);
                app.draw_status_bar(ctx);
                app.draw_profile_panel(ctx);
                app.draw_slicer_panel(ctx);
                let avail = ctx.available_rect();
                qa_panel_top = avail.top();
                qa_panel_bottom = avail.bottom();
                app.draw_review_panel(ctx);
                qa_panel_left = ctx.available_rect().right();
            });
            last_update = out.platform_output.accesskit_update;
        }
        let update =
            last_update.expect("accesskit_update should be emitted when accesskit is enabled");
        let mut bounds_map = BTreeMap::new();
        for (_id, node) in update.nodes {
            if node.role() == egui::accesskit::Role::Button {
                if let (Some(label), Some(bounds)) = (node.label(), node.bounds()) {
                    if bounds.x0 as f32 >= qa_panel_left && bounds.y0 as f32 >= qa_panel_top {
                        bounds_map.insert(label.to_string(), bounds);
                    }
                }
            }
        }
        (qa_panel_bottom, bounds_map)
    }

    #[test]
    fn all_features_point_edit_and_actions_stay_inside_right_panel_with_profile_at_1600x900() {
        let mut app = test_app(false);
        app.show_qa = true;
        app.show_profile = true;
        app.review_tab = ReviewTab::AllFeatures;
        app.overlay_dxf = Some(realistic_six_layer_overlay());
        let pole_id = app
            .all_review_features()
            .into_iter()
            .find(|f| f.layer == "POLE")
            .expect("POLE feature should exist")
            .id;
        app.active_feature_id = Some(pole_id);

        let (qa_panel_bottom, buttons) = right_panel_button_bounds(&mut app, [1600.0, 900.0]);
        for label in [
            VERIFY_ACTION_LABEL,
            "x Reject (R)",
            "<",
            ">",
            "POLE",
            "SIGN",
            "SIGNAL",
            "Pick on Cloud",
            "0.05m",
            "0.10m",
            "0.25m",
            "-X",
            "+X",
            "-Y",
            "+Y",
            "-Z",
            "+Z",
        ] {
            let rect = buttons.get(label).unwrap_or_else(|| {
                panic!(
                    "expected button {label:?} in right panel; got {:?}",
                    buttons.keys().collect::<Vec<_>>()
                )
            });
            assert!(
                rect.y1 as f32 <= qa_panel_bottom,
                "button {label:?} bottom ({}) clipped below right panel bottom ({qa_panel_bottom})",
                rect.y1
            );
        }
    }

    #[test]
    fn all_features_polyline_edit_and_compact_1280x720_keep_verify_reject_visible() {
        let mut app = test_app(false);
        app.show_qa = true;
        app.show_profile = true;
        app.review_tab = ReviewTab::AllFeatures;
        app.overlay_dxf = Some(realistic_six_layer_overlay());

        let curb_id = app
            .all_review_features()
            .into_iter()
            .find(|f| f.layer == "CURB")
            .expect("CURB feature should exist")
            .id;
        app.active_feature_id = Some(curb_id);
        let (qa_panel_bottom, buttons) = right_panel_button_bounds(&mut app, [1600.0, 900.0]);
        for label in [
            "Del Vtx",
            "Split",
            "Join",
            "Drag Vtx",
            VERIFY_ACTION_LABEL,
            "x Reject (R)",
            "<",
            ">",
        ] {
            let rect = buttons.get(label).unwrap_or_else(|| {
                panic!(
                    "expected button {label:?} in right panel; got {:?}",
                    buttons.keys().collect::<Vec<_>>()
                )
            });
            assert!(
                rect.y1 as f32 <= qa_panel_bottom,
                "button {label:?} bottom ({}) clipped below right panel bottom ({qa_panel_bottom}) at 1600x900",
                rect.y1
            );
        }

        let pole_id = app
            .all_review_features()
            .into_iter()
            .find(|f| f.layer == "POLE")
            .expect("POLE feature should exist")
            .id;
        app.active_feature_id = Some(pole_id);
        let (compact_bottom, compact_buttons) =
            right_panel_button_bounds(&mut app, [1280.0, 720.0]);
        for label in [VERIFY_ACTION_LABEL, "x Reject (R)", "<", ">"] {
            let rect = compact_buttons.get(label).unwrap_or_else(|| {
                panic!(
                    "expected button {label:?} in compact right panel; got {:?}",
                    compact_buttons.keys().collect::<Vec<_>>()
                )
            });
            assert!(
                rect.y1 as f32 <= compact_bottom,
                "button {label:?} bottom ({}) clipped below compact right panel bottom ({compact_bottom}) at 1280x720",
                rect.y1
            );
        }
    }

    #[test]
    fn qa_flags_modify_and_drag_vtx_stay_inside_right_panel_with_profile_at_1280x720() {
        let mut app = test_app(false);
        assert!(app.show_qa);
        assert!(app.show_profile);
        assert_eq!(app.review_tab, ReviewTab::QaFlags);
        assert!(
            app.qa_queue
                .active()
                .map(|f| f.polyline_local.len() >= 2)
                .unwrap_or(false),
            "expected active QA flag to have >= 2 polyline vertices so Drag Vtx renders"
        );

        let (qa_panel_bottom, buttons) = right_panel_button_bounds(&mut app, [1280.0, 720.0]);
        for label in [
            VERIFY_ACTION_LABEL,
            "x Reject (R)",
            "Modify (E)",
            "Drag Vtx",
        ] {
            let rect = buttons.get(label).unwrap_or_else(|| {
                panic!(
                    "expected button {label:?} in right panel at 1280x720; got {:?}",
                    buttons.keys().collect::<Vec<_>>()
                )
            });
            assert!(
                rect.y1 as f32 <= qa_panel_bottom,
                "button {label:?} bottom ({}) clipped below right panel bottom ({qa_panel_bottom}) at 1280x720",
                rect.y1
            );
        }

        app.inline_edit.modify_open = true;
        let (compact_open_bottom, compact_open_buttons) =
            right_panel_button_bounds(&mut app, [1280.0, 720.0]);
        for label in [
            VERIFY_ACTION_LABEL,
            "x Reject (R)",
            "Modify (E)",
            "Drag Vtx",
        ] {
            let rect = compact_open_buttons.get(label).unwrap_or_else(|| {
                panic!(
                    "expected button {label:?} with modify_open at 1280x720; got {:?}",
                    compact_open_buttons.keys().collect::<Vec<_>>()
                )
            });
            assert!(
                rect.y1 as f32 <= compact_open_bottom,
                "button {label:?} bottom ({}) clipped below right panel bottom ({compact_open_bottom}) with modify_open at 1280x720",
                rect.y1
            );
        }

        let (wide_bottom, wide_buttons) = right_panel_button_bounds(&mut app, [1600.0, 900.0]);
        for label in [
            VERIFY_ACTION_LABEL,
            "x Reject (R)",
            "Modify (E)",
            "Drag Vtx",
            "POLE",
            "SIGN",
            "SIGNAL",
            "Pick on Cloud",
            "0.05m",
            "0.10m",
            "0.25m",
            "-X",
            "+X",
            "-Y",
            "+Y",
            "-Z",
            "+Z",
        ] {
            let rect = wide_buttons.get(label).unwrap_or_else(|| {
                panic!(
                    "expected button {label:?} with modify_open at 1600x900; got {:?}",
                    wide_buttons.keys().collect::<Vec<_>>()
                )
            });
            assert!(
                rect.y1 as f32 <= wide_bottom,
                "button {label:?} bottom ({}) clipped below right panel bottom ({wide_bottom}) with modify_open at 1600x900",
                rect.y1
            );
        }
    }
}
