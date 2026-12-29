use crate::PccApp;
use pcc_core::{
    export_cloud_las_laz, export_geojson, export_scope_for_cloud, export_survey_csv,
    feature_id_for_point, feature_id_for_polyline, receipt_path_for_export, receipt_tile_inputs,
    validate_export_path, write_export_receipt_with_meta, CsvCoordOrder, DxfDocument, DxfPoint3d,
    DxfPolyline3d, ExportReceiptMeta, FeatureReviewStatus, PointCloud, QaQueue, Receipt,
    ReceiptTileInput, SurveyExportFormat,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc;

/// Validate a DXF export destination path: append missing `.dxf`, reject control characters,
/// mismatched extensions, and symlink targets.
pub(crate) fn validate_dxf_export_path(path: &Path) -> std::result::Result<PathBuf, String> {
    let raw = path.to_string_lossy();
    if raw.trim().is_empty() || raw.chars().any(|c| c.is_control()) {
        return Err("Invalid DXF export path".into());
    }
    let normalized = match path.extension().and_then(|e| e.to_str()) {
        None => path.with_extension("dxf"),
        Some(ext) if ext.eq_ignore_ascii_case("dxf") => path.to_path_buf(),
        Some(ext) => {
            return Err(format!(
                "Export path extension '.{}' does not match required '.dxf'",
                ext
            ));
        }
    };
    if let Ok(meta) = std::fs::symlink_metadata(&normalized) {
        if meta.file_type().is_symlink() {
            return Err("Refusing to export DXF through a symlink".into());
        }
        if meta.is_dir() {
            return Err("Export destination path is a directory".into());
        }
    }
    Ok(normalized)
}

impl PccApp {
    pub(crate) fn export_dxf_dialog(&mut self) {
        self.export_survey_dialog(SurveyExportFormat::Dxf);
    }

    pub(crate) fn export_survey_dialog(&mut self, fmt: SurveyExportFormat) {
        if self.loading.is_some() {
            self.status_msg = "Wait for point cloud load to finish before exporting".into();
            return;
        }
        if self.export_rx.is_some() {
            self.status_msg = "Wait for current export to finish".into();
            return;
        }
        if self.save_file_rx.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.save_file_rx = Some(rx);
        self.status_msg = format!("Choose export .{} destination…", fmt.extension());
        let default_name = fmt.default_filename().to_string();
        let filter_name = fmt.filter_name().to_string();
        let ext = fmt.extension().to_string();
        std::thread::spawn(move || {
            let out_path = rfd::FileDialog::new()
                .set_file_name(&default_name)
                .add_filter(&filter_name, &[ext.as_str()])
                .save_file()
                .map(|p| (fmt, p));
            if tx.send(out_path).is_err() {
                // UI closed before save dialog returned.
            }
        });
    }

    pub(crate) fn draw_export_menu(&mut self, ui: &mut eframe::egui::Ui) {
        for fmt in [
            SurveyExportFormat::Dxf,
            SurveyExportFormat::Laz,
            SurveyExportFormat::Las,
            SurveyExportFormat::CsvPnezd,
            SurveyExportFormat::CsvPenzd,
            SurveyExportFormat::GeoJson,
        ] {
            if ui.button(fmt.label()).clicked() {
                self.export_survey_dialog(fmt);
                ui.close_menu();
            }
        }
    }

    pub(crate) fn build_export_dxf_document(
        cloud: &PointCloud,
        qa: &QaQueue,
        overlay: Option<&DxfDocument>,
        drafted: &[DxfPolyline3d],
        added_pts: &[DxfPoint3d],
        reviews: &BTreeMap<String, FeatureReviewStatus>,
    ) -> Result<DxfDocument, String> {
        let mut doc = DxfDocument::from_cloud_and_qa(cloud, qa)
            .map_err(|e| format!("DXF build failed: {}", e))?;
        if let Some(ov) = overlay {
            for pl in &ov.polylines {
                let id = feature_id_for_polyline(&pl.layer, &pl.vertices);
                if reviews.get(&id).copied() != Some(FeatureReviewStatus::Rejected) {
                    doc.polylines.push(pl.clone());
                }
            }
            for pt in &ov.points {
                let id = feature_id_for_point(&pt.layer, pt.pos);
                if reviews.get(&id).copied() != Some(FeatureReviewStatus::Rejected) {
                    doc.points.push(pt.clone());
                }
            }
        }
        for pl in drafted {
            let id = feature_id_for_polyline(&pl.layer, &pl.vertices);
            if reviews.get(&id).copied() != Some(FeatureReviewStatus::Rejected) {
                doc.polylines.push(pl.clone());
            }
        }
        for pt in added_pts {
            let id = feature_id_for_point(&pt.layer, pt.pos);
            if reviews.get(&id).copied() != Some(FeatureReviewStatus::Rejected) {
                doc.points.push(pt.clone());
            }
        }
        Ok(doc)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_survey_export(
        fmt: SurveyExportFormat,
        out_path: &Path,
        cloud: &PointCloud,
        qa: &QaQueue,
        overlay: Option<&DxfDocument>,
        drafted: &[DxfPolyline3d],
        added_pts: &[DxfPoint3d],
        reviews: &BTreeMap<String, FeatureReviewStatus>,
        class_mask: u32,
        slice_bounds: Option<([f32; 3], [f32; 3])>,
        include_polyline_vertices: bool,
        input_tiles: &[ReceiptTileInput],
        gcp_summary: Option<&pcc_core::GcpSummary>,
    ) -> Result<(usize, PathBuf, Receipt), String> {
        let mut receipt_meta = ExportReceiptMeta {
            format: Some(fmt),
            input_tiles: input_tiles.to_vec(),
            gcp_summary: gcp_summary.cloned(),
            ..Default::default()
        };
        let count = match fmt {
            SurveyExportFormat::Dxf => {
                let doc = Self::build_export_dxf_document(
                    cloud, qa, overlay, drafted, added_pts, reviews,
                )?;
                doc.write_dxf(out_path)
                    .map_err(|e| format!("DXF export failed: {}", e))?;
                receipt_meta.export_scope = Some(if overlay.is_some() {
                    "overlay_dxf".into()
                } else {
                    "cloud_derived".into()
                });
                doc.polylines.len() + doc.points.len()
            }
            SurveyExportFormat::Laz | SurveyExportFormat::Las => {
                let exported = export_cloud_las_laz(cloud, out_path, class_mask, slice_bounds)
                    .map_err(|e| format!("LAS/LAZ export failed: {}", e))?;
                receipt_meta.exported_point_count = Some(exported);
                receipt_meta.export_scope =
                    Some(export_scope_for_cloud(class_mask, slice_bounds).into());
                receipt_meta.class_mask = (class_mask != u32::MAX).then_some(class_mask);
                exported
            }
            SurveyExportFormat::CsvPnezd | SurveyExportFormat::CsvPenzd => {
                let doc = Self::build_export_dxf_document(
                    cloud, qa, overlay, drafted, added_pts, reviews,
                )?;
                let order = if fmt == SurveyExportFormat::CsvPnezd {
                    CsvCoordOrder::Pnezd
                } else {
                    CsvCoordOrder::Penzd
                };
                receipt_meta.export_scope = Some(if overlay.is_some() {
                    "overlay_dxf".into()
                } else {
                    "cloud_derived".into()
                });
                export_survey_csv(&doc, out_path, order, include_polyline_vertices)
                    .map_err(|e| format!("CSV export failed: {}", e))?
            }
            SurveyExportFormat::GeoJson => {
                let doc = Self::build_export_dxf_document(
                    cloud, qa, overlay, drafted, added_pts, reviews,
                )?;
                receipt_meta.export_scope = Some(if overlay.is_some() {
                    "overlay_dxf".into()
                } else {
                    "cloud_derived".into()
                });
                export_geojson(&doc, &cloud.crs, out_path)
                    .map_err(|e| format!("GeoJSON export failed: {}", e))?
            }
        };
        let receipt_path = receipt_path_for_export(out_path);
        let receipt =
            write_export_receipt_with_meta(cloud, out_path, qa, &receipt_path, &receipt_meta)
                .map_err(|e| {
                    format!(
                        "Exported {}, but failed to write receipt.json: {}",
                        fmt.as_str(),
                        e
                    )
                })?;
        Ok((count, receipt_path, receipt))
    }

    #[allow(dead_code)]
    pub(crate) fn start_background_export(&mut self, out_path: PathBuf) {
        let out_path = match validate_dxf_export_path(&out_path) {
            Ok(p) => p,
            Err(msg) => {
                self.status_msg = format!("Export error: {}", msg);
                return;
            }
        };
        self.start_background_survey_export(SurveyExportFormat::Dxf, out_path, false, true, false);
    }

    /// Append `fmt.extension()` when a save-dialog path has no extension, then always
    /// enforce `validate_export_path` (rejects mismatches, control chars, and symlinks).
    pub(crate) fn prepare_dialog_export_path(
        fmt: SurveyExportFormat,
        out_path: PathBuf,
    ) -> Result<PathBuf, String> {
        let is_blank = out_path.to_string_lossy().trim().is_empty();
        let candidate =
            if !is_blank && out_path.file_name().is_some() && out_path.extension().is_none() {
                let mut s = out_path.into_os_string();
                s.push(".");
                s.push(fmt.extension());
                PathBuf::from(s)
            } else {
                out_path
            };
        validate_export_path(&candidate, fmt).map_err(|e| format!("Export path rejected: {}", e))
    }

    pub(crate) fn start_background_survey_export(
        &mut self,
        fmt: SurveyExportFormat,
        out_path: PathBuf,
        apply_slice: bool,
        apply_class_mask: bool,
        include_polyline_vertices: bool,
    ) {
        let out_path = match Self::prepare_dialog_export_path(fmt, out_path) {
            Ok(p) => p,
            Err(err) => {
                self.status_msg = err;
                return;
            }
        };
        let cloud = self.cloud.clone();
        let qa = self.qa_queue.clone();
        let overlay = self.overlay_dxf.clone();
        let drafted = self.drafted_polylines.clone();
        let added_pts = self.added_points.clone();
        let reviews = self.feature_reviews.clone();
        let input_tiles = if self.tiles.records.len() > 1 {
            receipt_tile_inputs(&self.tiles.records)
        } else {
            Vec::new()
        };
        let gcp_summary = self.gcp.report.as_ref().map(|r| r.summary.clone());
        let class_mask = if apply_class_mask {
            self.class_mask
        } else {
            u32::MAX
        };
        let slice_bounds =
            (apply_slice && self.slice.enabled).then_some((self.slice.min, self.slice.max));
        let (tx, rx) = mpsc::channel();
        self.status_msg = format!(
            "Exporting {} ({}) on background worker…",
            out_path.display(),
            fmt.as_str()
        );
        self.export_rx = Some(rx);

        std::thread::spawn(move || {
            let res = Self::execute_survey_export(
                fmt,
                &out_path,
                &cloud,
                &qa,
                overlay.as_ref(),
                &drafted,
                &added_pts,
                &reviews,
                class_mask,
                slice_bounds,
                include_polyline_vertices,
                &input_tiles,
                gcp_summary.as_ref(),
            )
            .map(|(count, receipt_path, _)| {
                let unit = match fmt {
                    SurveyExportFormat::Laz | SurveyExportFormat::Las => "pts",
                    SurveyExportFormat::CsvPnezd | SurveyExportFormat::CsvPenzd => "rows",
                    SurveyExportFormat::GeoJson => "features",
                    SurveyExportFormat::Dxf => "entities",
                };
                format!(
                    "Exported {} ({} {}) + {}",
                    out_path.display(),
                    count,
                    unit,
                    receipt_path
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                )
            });
            if tx.send(res).is_err() {
                // UI closed before background export finished.
            }
        });
    }
}
