//! Atomic CSV, JSON, and `receipt.json` provenance exporters for Change Detection (ΔZ / C2C).

use crate::diff::DiffResult;
use crate::{
    atomic_write_bytes, receipt_path_for_export, write_export_receipt_with_meta, ExportReceiptMeta,
    PointCloud, QaQueue, Receipt, Result,
};
use std::path::Path;

pub fn write_diff_report_csv(res: &DiffResult, path: &Path) -> Result<()> {
    let s = &res.summary;
    let mut out = String::from("metric,value\n");
    out.push_str(&format!("mode,{}\n", s.mode));
    out.push_str(&format!("evaluated_count,{}\n", s.evaluated_count));
    out.push_str(&format!("matched_count,{}\n", s.matched_count));
    out.push_str(&format!("mean,{:.6}\n", s.mean));
    out.push_str(&format!("std_dev,{:.6}\n", s.std_dev));
    out.push_str(&format!("rmse,{:.6}\n", s.rmse));
    out.push_str(&format!("min,{:.6}\n", s.min));
    out.push_str(&format!("max,{:.6}\n", s.max));
    out.push_str(&format!("p50,{:.6}\n", s.p50));
    out.push_str(&format!("p95_abs,{:.6}\n", s.p95_abs));
    out.push_str(&format!("tolerance,{:.6}\n", s.tolerance));
    out.push_str(&format!(
        "within_tolerance_pct,{:.2}\n",
        s.within_tolerance_pct
    ));
    out.push_str("\nbin_lo,bin_hi,count\n");
    for (i, &c) in s.histogram.counts.iter().enumerate() {
        out.push_str(&format!(
            "{:.6},{:.6},{c}\n",
            s.histogram.bin_edges[i],
            s.histogram.bin_edges[i + 1]
        ));
    }
    if !res.qa_flags.is_empty() {
        out.push_str("\nqa_id,layer,local_x,local_y,local_z,reason\n");
        for f in &res.qa_flags {
            out.push_str(&format!(
                "{},{},{:.3},{:.3},{:.3},\"{}\"\n",
                f.id, f.layer, f.pos_local[0], f.pos_local[1], f.pos_local[2], f.reason
            ));
        }
    }
    atomic_write_bytes(path, out.as_bytes())
}

pub fn write_diff_report_json(
    res: &DiffResult,
    cloud: &PointCloud,
    path: &Path,
) -> Result<Receipt> {
    let bytes = serde_json::to_vec_pretty(&res.summary)?;
    atomic_write_bytes(path, &bytes)?;
    let rec_path = receipt_path_for_export(path);
    let meta = ExportReceiptMeta {
        export_scope: Some(format!("diff_{}", res.summary.mode)),
        exported_point_count: Some(res.summary.matched_count),
        ..Default::default()
    };
    write_export_receipt_with_meta(cloud, path, &QaQueue::default(), &rec_path, &meta)
}
