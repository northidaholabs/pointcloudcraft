//! Atomic CSV and JSON report writers for GCP check-shot residual reports.

use crate::gcp::{
    validate_gcp_output_path, GcpReport, GCP_ERR_CSV_EXT, GCP_ERR_EMPTY_REPORT, GCP_ERR_JSON_EXT,
};
use crate::{PccError, Result};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(1);

fn csv_escape(field: &str) -> String {
    if field.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", field.replace('"', "\"\""))
    } else {
        field.to_string()
    }
}

fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("gcp_report");
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{}.tmp.{}.{}", file_name, std::process::id(), seq));

    let write_res = (|| -> std::io::Result<()> {
        let mut f = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&tmp_path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp_path, path)?;
        Ok(())
    })();

    if let Err(err) = write_res {
        if tmp_path.exists() {
            drop(std::fs::remove_file(&tmp_path));
        }
        return Err(PccError::Io(err));
    }
    Ok(())
}

/// Write a `GcpReport` to CSV atomically (temp-file + rename). Appends `.csv` if missing.
pub fn write_gcp_report_csv(report: &GcpReport, out_path: &Path) -> Result<PathBuf> {
    let resolved = validate_gcp_output_path(out_path, "csv", GCP_ERR_CSV_EXT)?;
    if report.residuals.is_empty() {
        return Err(PccError::InvalidData(GCP_ERR_EMPTY_REPORT.into()));
    }
    let mut buf =
        String::from("id,easting,northing,gcp_z,cloud_z,dz,sample_count,within_tolerance,desc\n");
    for r in &report.residuals {
        let cz = r.cloud_z.map(|v| format!("{:.6}", v)).unwrap_or_default();
        let dz = r.dz.map(|v| format!("{:.6}", v)).unwrap_or_default();
        let wt = r
            .within_tolerance
            .map(|b| if b { "true" } else { "false" })
            .unwrap_or_default();
        buf.push_str(&format!(
            "{},{:.6},{:.6},{:.6},{},{},{},{},{}\n",
            csv_escape(&r.id),
            r.easting,
            r.northing,
            r.gcp_z,
            cz,
            dz,
            r.sample_count,
            wt,
            csv_escape(&r.desc)
        ));
    }
    atomic_write_bytes(&resolved, buf.as_bytes())?;
    Ok(resolved)
}

/// Write a `GcpReport` to pretty JSON atomically (temp-file + rename). Appends `.json` if missing.
pub fn write_gcp_report_json(report: &GcpReport, out_path: &Path) -> Result<PathBuf> {
    let resolved = validate_gcp_output_path(out_path, "json", GCP_ERR_JSON_EXT)?;
    if report.residuals.is_empty() {
        return Err(PccError::InvalidData(GCP_ERR_EMPTY_REPORT.into()));
    }
    let bytes = serde_json::to_vec_pretty(report)?;
    atomic_write_bytes(&resolved, &bytes)?;
    Ok(resolved)
}
