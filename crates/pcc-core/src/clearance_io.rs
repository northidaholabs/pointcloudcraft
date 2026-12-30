//! Atomic CSV, 3D DXF clearance vectors, and `receipt.json` exporters.

use crate::clearance::ClearanceReport;
use crate::{
    atomic_write_bytes, receipt_path_for_export, write_export_receipt_with_meta, DxfDocument,
    ExportReceiptMeta, PointCloud, QaQueue, Receipt, Result,
};
use std::path::Path;

pub fn write_clearance_csv(report: &ClearanceReport, path: &Path) -> Result<()> {
    let mut out = String::from(
        "id,mode,station,station_fmt,offset,clearance,threshold,violation,class,from_x,from_y,from_z,to_x,to_y,to_z\n",
    );
    for f in &report.findings {
        out.push_str(&format!(
            "{},{},{},{},{},{:.4},{:.4},{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}\n",
            f.id,
            report.mode,
            f.station.map(|v| format!("{v:.3}")).unwrap_or_default(),
            f.station_fmt.as_deref().unwrap_or(""),
            f.offset.map(|v| format!("{v:.3}")).unwrap_or_default(),
            f.clearance,
            f.threshold,
            f.violation,
            f.obstruction_class,
            f.from_world[0],
            f.from_world[1],
            f.from_world[2],
            f.to_world[0],
            f.to_world[1],
            f.to_world[2],
        ));
    }
    atomic_write_bytes(path, out.as_bytes())
}

pub fn write_clearance_dxf(
    report: &ClearanceReport,
    cloud: &PointCloud,
    path: &Path,
) -> Result<Receipt> {
    let mut doc = DxfDocument {
        header_comment: Some(format!(
            "PointCloudCraft Clearance Analysis ({}) | Min: {:?} | Violations: {} | {}",
            report.mode, report.min_clearance, report.violation_count, report.disclaimer
        )),
        ..DxfDocument::default()
    };
    for f in &report.findings {
        let layer = if f.violation {
            "CLEARANCE_VIOLATION"
        } else {
            "CLEARANCE_OK"
        };
        doc.add_polyline(layer, vec![f.from_world, f.to_world], false)?;
        doc.add_point(layer, f.to_world)?;
    }
    doc.write_dxf(path)?;
    let rec_path = receipt_path_for_export(path);
    let meta = ExportReceiptMeta {
        export_scope: Some(format!("clearance_{}_dxf", report.mode)),
        exported_point_count: Some(report.findings.len()),
        ..Default::default()
    };
    write_export_receipt_with_meta(cloud, path, &QaQueue::default(), &rec_path, &meta)
}
