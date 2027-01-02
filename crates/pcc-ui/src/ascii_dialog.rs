use crate::PccApp;
use eframe::egui;
use pcc_core::ascii_parse::apply_last_mapping_if_compatible;
use pcc_core::{
    load_last_ascii_mapping, peek_ascii_cloud, save_last_ascii_mapping, AsciiColumnRole,
    AsciiDelimiter, AsciiMapping, AsciiPeek,
};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::Instant;

pub(crate) struct AsciiImportDialog {
    pub(crate) path: PathBuf,
    pub(crate) peek: AsciiPeek,
    pub(crate) mapping: AsciiMapping,
    pub(crate) error: Option<String>,
}

impl PccApp {
    pub(crate) fn open_ascii_mapping_dialog(&mut self, path: PathBuf) {
        if let Some(prev) = self.loading.take() {
            prev.cancel.store(true, Ordering::Relaxed);
        }
        match peek_ascii_cloud(&path) {
            Ok(peek) => {
                let mapping = apply_last_mapping_if_compatible(
                    &peek.mapping,
                    load_last_ascii_mapping().as_ref(),
                );
                let label = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("cloud.xyz");
                self.status_msg = format!("Map ASCII columns for {label}");
                self.file_dialogs.ascii_dialog = Some(AsciiImportDialog {
                    path,
                    peek,
                    mapping,
                    error: None,
                });
            }
            Err(err) => {
                self.status_msg = format!("Load error: {err}");
            }
        }
    }

    pub(crate) fn start_ascii_load_with_mapping(&mut self, path: PathBuf, mapping: AsciiMapping) {
        if let Err(err) = mapping.validate() {
            self.status_msg = format!("Load error: {err}");
            return;
        }
        let _ = save_last_ascii_mapping(&mapping);
        if let Some(prev) = self.loading.take() {
            prev.cancel.store(true, Ordering::Relaxed);
        }
        self.copc.reset();
        self.tiles.reset();
        let label = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("cloud.xyz")
            .to_string();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let (tx, rx) = mpsc::channel();
        self.status_msg = format!("Streaming {label}...");
        self.loading = Some(crate::loaders::InFlightLoad {
            started: Instant::now(),
            cancel,
            rx,
            expected_points: 0,
            streamed_points: Vec::new(),
            preview_staging: Vec::new(),
            received_header: false,
            lens_picked: false,
            copc_node_count: None,
        });
        std::thread::spawn(move || {
            pcc_core::stream_from_ascii_path_with_mapping(&path, &mapping, &cancel_worker, &tx);
        });
    }

    pub(crate) fn draw_ascii_mapping_dialog(&mut self, ctx: &egui::Context) {
        let Some(dialog) = self.file_dialogs.ascii_dialog.as_mut() else {
            return;
        };
        let mut open = true;
        let mut apply = false;
        let mut cancel = false;
        let mut refresh_preview = false;
        egui::Window::new("ASCII Column Mapping")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_width(640.0)
            .show(ctx, |ui| {
                ui.label("Assign each column before loading. PointCloudCraft keeps only XYZ, RGB, intensity and classification, so other columns are skipped.");
                ui.horizontal(|ui| {
                    ui.label("Delimiter");
                    egui::ComboBox::from_id_salt("ascii_delim")
                        .selected_text(dialog.mapping.delimiter.label())
                        .show_ui(ui, |ui| {
                            for delim in AsciiDelimiter::ALL {
                                if ui
                                    .selectable_value(
                                        &mut dialog.mapping.delimiter,
                                        delim,
                                        delim.label(),
                                    )
                                    .changed()
                                {
                                    refresh_preview = true;
                                }
                            }
                        });
                    ui.checkbox(&mut dialog.mapping.has_header, "First row is a header");
                    ui.checkbox(&mut dialog.mapping.decimal_comma, "Comma decimals");
                });
                ui.horizontal(|ui| {
                    ui.label("Skip lines");
                    let mut skip = dialog.mapping.skip_lines as i32;
                    if ui
                        .add(egui::DragValue::new(&mut skip).range(0..=10_000))
                        .changed()
                    {
                        dialog.mapping.skip_lines = skip.max(0) as usize;
                    }
                });
                if dialog.mapping.delimiter == AsciiDelimiter::Comma {
                    dialog.mapping.decimal_comma = false;
                    ui.label("Comma decimals need a semicolon, tab, or space delimiter.");
                }
                ui.separator();
                egui::Grid::new("ascii_preview_grid")
                    .striped(true)
                    .show(ui, |ui| {
                        for (idx, role) in dialog.mapping.columns.iter_mut().enumerate() {
                            let header = dialog
                                .peek
                                .header_names
                                .get(idx)
                                .cloned()
                                .unwrap_or_else(|| format!("Column {}", idx + 1));
                            ui.label(header);
                            egui::ComboBox::from_id_salt(format!("ascii_col_{idx}"))
                                .selected_text(role.label())
                                .show_ui(ui, |ui| {
                                    for option in AsciiColumnRole::ALL {
                                        ui.selectable_value(role, option, option.label());
                                    }
                                });
                            ui.end_row();
                        }
                        for row in dialog.peek.preview_rows.iter().take(6) {
                            for cell in row.iter().take(dialog.mapping.columns.len()) {
                                ui.label(cell);
                            }
                            ui.end_row();
                        }
                    });
                if let Some(err) = &dialog.error {
                    ui.colored_label(egui::Color32::from_rgb(220, 80, 80), err);
                }
                ui.horizontal(|ui| {
                    if ui.button("Load").clicked() {
                        apply = true;
                    }
                    if ui.button("Cancel").clicked() {
                        cancel = true;
                    }
                });
            });
        if refresh_preview {
            if let Some(dialog) = self.file_dialogs.ascii_dialog.as_mut() {
                match pcc_core::ascii_io::peek_ascii_cloud_with_delimiter(
                    &dialog.path,
                    Some(dialog.mapping.delimiter),
                ) {
                    Ok(peek) => {
                        dialog.mapping.decimal_comma = peek.mapping.decimal_comma
                            && dialog.mapping.delimiter != AsciiDelimiter::Comma;
                        dialog.mapping.has_header = peek.mapping.has_header;
                        dialog.mapping.skip_lines = peek.mapping.skip_lines;
                        if peek.column_count != dialog.mapping.columns.len() {
                            dialog.mapping.columns = peek.mapping.columns.clone();
                        }
                        dialog.peek = peek;
                        dialog.error = None;
                    }
                    Err(err) => dialog.error = Some(err.to_string()),
                }
            }
        }
        if apply {
            if let Some(dialog) = self.file_dialogs.ascii_dialog.take() {
                if let Err(err) = dialog.mapping.validate() {
                    let mut dialog = dialog;
                    dialog.error = Some(err.to_string());
                    self.file_dialogs.ascii_dialog = Some(dialog);
                } else {
                    self.start_ascii_load_with_mapping(dialog.path, dialog.mapping);
                }
            }
        } else if cancel || !open {
            self.file_dialogs.ascii_dialog = None;
            self.status_msg = "ASCII open cancelled".into();
        }
    }
}
