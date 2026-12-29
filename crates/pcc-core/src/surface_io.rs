use crate::surface::{
    BareEarthSurface, SURFACE_DISCLAIMER, SURFACE_ERR_EMPTY_SURFACE, SURFACE_ERR_INVALID_OUT_PATH,
};
use crate::{CrsInfo, PccError, Result};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Validate a user/RPC/CLI surface output path:
/// - rejects empty/whitespace strings and control characters
/// - appends `.<expected_ext>` when no extension is provided
/// - rejects mismatched extensions (case-insensitive)
/// - rejects symlinks and directories via `symlink_metadata`
pub fn validate_surface_output_path(raw: &str, expected_ext: &str) -> Result<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.chars().any(|c| c.is_control()) {
        return Err(PccError::InvalidData(format!(
            "{}: path is empty or contains control characters",
            SURFACE_ERR_INVALID_OUT_PATH
        )));
    }
    let ext_clean = expected_ext.trim().trim_start_matches('.');
    if ext_clean.is_empty() {
        return Err(PccError::InvalidData(format!(
            "{}: invalid expected extension",
            SURFACE_ERR_INVALID_OUT_PATH
        )));
    }
    let mut path = PathBuf::from(trimmed);
    let Some(base_name) = path.file_name().map(|s| s.to_os_string()) else {
        return Err(PccError::InvalidData(format!(
            "{}: missing file name",
            SURFACE_ERR_INVALID_OUT_PATH
        )));
    };
    match path.extension().and_then(|e| e.to_str()) {
        None => {
            let mut file_name = base_name;
            file_name.push(".");
            file_name.push(ext_clean);
            path.set_file_name(file_name);
        }
        Some(existing) if existing.eq_ignore_ascii_case(ext_clean) => {}
        Some(existing) => {
            return Err(PccError::InvalidData(format!(
                "{}: expected .{} extension, got .{}",
                SURFACE_ERR_INVALID_OUT_PATH, ext_clean, existing
            )));
        }
    }

    check_not_symlink_or_dir(&path)?;
    Ok(path)
}

fn check_not_symlink_or_dir(path: &Path) -> Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(PccError::InvalidData(format!(
                    "{}: refusing symlink target {}",
                    SURFACE_ERR_INVALID_OUT_PATH,
                    path.display()
                )));
            }
            if meta.is_dir() {
                return Err(PccError::InvalidData(format!(
                    "{}: path is a directory {}",
                    SURFACE_ERR_INVALID_OUT_PATH,
                    path.display()
                )));
            }
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(PccError::Io(e)),
    }
}

fn unique_temp_path(out_path: &Path) -> PathBuf {
    let dir = out_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let stem = out_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("pcc_surface");
    let seq = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    dir.join(format!(".{}.{}.{}.tmp", stem, std::process::id(), seq))
}

/// Atomically write `bytes` to `out_path` via a unique same-directory temp file + `sync_all` + rename.
/// Never truncates or leaves a partial deliverable at `out_path` on error.
pub fn atomic_write_bytes(out_path: &Path, bytes: &[u8]) -> Result<()> {
    check_not_symlink_or_dir(out_path)?;
    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let tmp_path = unique_temp_path(out_path);
    let write_res = (|| -> Result<()> {
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        f.write_all(bytes)?;
        f.flush()?;
        f.sync_all()?;
        drop(f);
        check_not_symlink_or_dir(out_path)?;
        std::fs::rename(&tmp_path, out_path)?;
        Ok(())
    })();
    if write_res.is_err() {
        drop(std::fs::remove_file(&tmp_path));
    }
    write_res
}

fn xml_escape(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_control() && !matches!(ch, '\t' | '\n' | '\r') {
            continue;
        }
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

fn xml_comment_escape(raw: &str) -> String {
    let sanitized: String = raw
        .chars()
        .filter(|c| !c.is_control() || matches!(c, '\t' | '\n' | '\r'))
        .collect();
    sanitized.replace("--", "- -")
}

/// Map `CrsInfo.units` to a mandatory valid LandXML 1.2 `<Units>` element plus an optional
/// XML warning comment when units are ambiguous (bare `"ft"`) or unrecognized/empty.
///
/// Bare `"ft"` follows GeoTIFF GeoKey 9002 / `pcc_core::audit` as International Foot (`foot`).
/// Unknown/empty units default to Metric (`meter`) with an explicit warning comment so the
/// emitted LandXML 1.2 always contains a valid `<Units>` element.
fn landxml_units_element(units: &str) -> (&'static str, Option<String>) {
    const METRIC_XML: &str = "  <Units>\n    <Metric areaUnit=\"squareMeter\" linearUnit=\"meter\" volumeUnit=\"cubicMeter\" temperatureUnit=\"celsius\" pressureUnit=\"milliBars\"/>\n  </Units>\n";
    const US_FT_XML: &str = "  <Units>\n    <Imperial areaUnit=\"squareFoot\" linearUnit=\"USSurveyFoot\" volumeUnit=\"cubicYard\" temperatureUnit=\"fahrenheit\" pressureUnit=\"inHG\"/>\n  </Units>\n";
    const INTL_FT_XML: &str = "  <Units>\n    <Imperial areaUnit=\"squareFoot\" linearUnit=\"foot\" volumeUnit=\"cubicYard\" temperatureUnit=\"fahrenheit\" pressureUnit=\"inHG\"/>\n  </Units>\n";

    let trimmed = units.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "m" | "meter" | "meters" | "metre" | "metres" => (METRIC_XML, None),
        "us-ft" | "us_ft" | "ft_us" | "foot_us" | "us survey foot" | "us_survey_foot"
        | "survey foot" | "usft" => (US_FT_XML, None),
        "intl-ft" | "intl_ft" | "foot" | "feet" | "international foot" | "international_foot"
        | "international_feet" | "foot_international" => (INTL_FT_XML, None),
        "ft" => (
            INTL_FT_XML,
            Some(
                "  <!-- NOTE: bare linear unit 'ft' mapped to International Foot (foot, GeoKey 9002); verify if US Survey Foot (USSurveyFoot) is required. -->\n"
                    .to_string(),
            ),
        ),
        _ => (
            METRIC_XML,
            Some(format!(
                "  <!-- WARNING: source CRS linear units '{}' unrecognized; defaulted to Metric (meter) — verify before importing into CAD. -->\n",
                xml_comment_escape(trimmed)
            )),
        ),
    }
}

/// Convert Unix epoch seconds to UTC `(YYYY-MM-DD, HH:MM:SS)` without external crates.
/// Uses Howard Hinnant's civil-from-days algorithm for the proleptic Gregorian calendar.
fn format_utc_datetime(secs: u64) -> (String, String) {
    let days = (secs / 86_400) as i64;
    let tod = secs % 86_400;
    let hour = tod / 3_600;
    let min = (tod % 3_600) / 60;
    let sec = tod % 60;

    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);

    (
        format!("{:04}-{:02}-{:02}", year, m, d),
        format!("{:02}:{:02}:{:02}", hour, min, sec),
    )
}

fn utc_timestamp_now() -> (String, String) {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format_utc_datetime(secs)
}

/// Write a LandXML 1.2 TIN surface file atomically via temp file + rename.
///
/// **Coordinate order:** Per the LandXML 1.2 `<P id>` specification, each vertex is serialized
/// as **`Northing Easting Elevation` (`Y X Z`)** with 1-indexed `<P id>` and `<F>i j k</F>` IDs.
pub fn write_landxml_1_2(surface: &BareEarthSurface, crs: &CrsInfo, out_path: &Path) -> Result<()> {
    if surface.nodes.is_empty() || surface.faces.is_empty() {
        return Err(PccError::InvalidData(SURFACE_ERR_EMPTY_SURFACE.into()));
    }
    let node_count = surface.nodes.len();
    for node in &surface.nodes {
        if !node[0].is_finite() || !node[1].is_finite() || !node[2].is_finite() {
            return Err(PccError::InvalidData(
                "Surface node coordinates must be finite".into(),
            ));
        }
    }
    for face in &surface.faces {
        if face[0] >= node_count || face[1] >= node_count || face[2] >= node_count {
            return Err(PccError::InvalidData(
                "Surface face index out of bounds".into(),
            ));
        }
    }

    let mut xml = String::with_capacity(node_count * 48 + surface.faces.len() * 24 + 512);
    xml.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    let (date_str, time_str) = utc_timestamp_now();
    xml.push_str(&format!(
        "<LandXML xmlns=\"http://www.landxml.org/schema/LandXML-1.2\" version=\"1.2\" date=\"{}\" time=\"{}\" language=\"English\" readOnly=\"false\">\n",
        date_str, time_str
    ));
    let (units_el, units_comment) = landxml_units_element(&crs.units);
    if let Some(comment) = units_comment {
        xml.push_str(&comment);
    }
    xml.push_str(units_el);
    let crs_label = crs.label.trim();
    if !crs_label.is_empty() || crs.wkt.as_deref().is_some_and(|w| !w.trim().is_empty()) {
        xml.push_str("  <CoordinateSystem");
        if !crs_label.is_empty() {
            xml.push_str(&format!(" desc=\"{}\"", xml_escape(crs_label)));
        }
        if let Some(wkt) = crs.wkt.as_deref().map(str::trim).filter(|w| !w.is_empty()) {
            xml.push_str(&format!(" ogcWktCode=\"{}\"", xml_escape(wkt)));
        }
        xml.push_str("/>\n");
    }
    xml.push_str(&format!(
        "  <Application name=\"PointCloudCraft\" manufacturer=\"North Idaho Labs\" desc=\"{}\" version=\"{}\"/>\n",
        xml_escape(SURFACE_DISCLAIMER),
        xml_escape(env!("CARGO_PKG_VERSION"))
    ));
    xml.push_str("  <Surfaces>\n");
    xml.push_str("    <Surface name=\"PCC_DTM\">\n");
    xml.push_str("      <Definition surfType=\"TIN\">\n");
    xml.push_str("        <Pnts>\n");
    // LandXML 1.2 <P id> coordinate order: Northing (Y) Easting (X) Elevation (Z).
    for (idx, n) in surface.nodes.iter().enumerate() {
        xml.push_str(&format!(
            "          <P id=\"{}\">{:.6} {:.6} {:.6}</P>\n",
            idx + 1,
            n[1],
            n[0],
            n[2]
        ));
    }
    xml.push_str("        </Pnts>\n");
    xml.push_str("        <Faces>\n");
    for f in &surface.faces {
        xml.push_str(&format!(
            "          <F>{} {} {}</F>\n",
            f[0] + 1,
            f[1] + 1,
            f[2] + 1
        ));
    }
    xml.push_str("        </Faces>\n");
    xml.push_str("      </Definition>\n");
    xml.push_str("    </Surface>\n");
    xml.push_str("  </Surfaces>\n");
    xml.push_str("</LandXML>\n");

    atomic_write_bytes(out_path, xml.as_bytes())
}

/// Open `path` with write access (without truncating) and flush to disk.
/// Windows `FlushFileBuffers` (`File::sync_all`) requires `GENERIC_WRITE`
/// and fails with `ERROR_ACCESS_DENIED` (os error 5) on a read-only `File::open` handle.
fn sync_file_writable(path: &Path) -> Result<()> {
    let f = OpenOptions::new().write(true).open(path)?;
    f.sync_all()?;
    Ok(())
}

/// Write extracted 3D contour polylines to an R12 DXF atomically via temp file + rename.
pub fn write_contours_dxf(surface: &BareEarthSurface, out_path: &Path) -> Result<()> {
    let doc = surface.to_contours_dxf()?;
    check_not_symlink_or_dir(out_path)?;
    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let tmp_path = unique_temp_path(out_path);
    let write_res = (|| -> Result<()> {
        doc.write_dxf(&tmp_path)?;
        sync_file_writable(&tmp_path)?;
        check_not_symlink_or_dir(out_path)?;
        std::fs::rename(&tmp_path, out_path)?;
        Ok(())
    })();
    if write_res.is_err() {
        drop(std::fs::remove_file(&tmp_path));
    }
    write_res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_utc_datetime_handles_epoch_leap_day_and_2026() {
        assert_eq!(
            format_utc_datetime(0),
            ("1970-01-01".into(), "00:00:00".into())
        );
        assert_eq!(
            format_utc_datetime(1_709_251_199),
            ("2024-02-29".into(), "23:59:59".into())
        );
        assert_eq!(
            format_utc_datetime(1_767_225_600),
            ("2026-01-01".into(), "00:00:00".into())
        );
    }

    #[test]
    fn sync_file_writable_requires_write_access_and_preserves_bytes() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!(
            "pcc_sync_writable_test_{}_{}.tmp",
            std::process::id(),
            TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let payload = b"contour-test-payload";
        std::fs::write(&path, payload).expect("write test payload");

        let orig_perms = std::fs::metadata(&path).expect("metadata").permissions();
        let mut perms = orig_perms.clone();
        perms.set_readonly(true);
        std::fs::set_permissions(&path, perms).expect("set readonly");

        let ro_res = sync_file_writable(&path);
        let ro_enforced = OpenOptions::new().write(true).open(&path).is_err();

        std::fs::set_permissions(&path, orig_perms).expect("restore writable");

        if ro_enforced {
            assert!(
                matches!(&ro_res, Err(PccError::Io(e)) if e.kind() == std::io::ErrorKind::PermissionDenied),
                "expected PermissionDenied when syncing read-only file via write handle, got {ro_res:?}"
            );
        }

        sync_file_writable(&path).expect("sync writable file");
        let after = std::fs::read(&path).expect("read back payload");
        assert_eq!(after.as_slice(), payload);

        let _ = std::fs::remove_file(&path);
    }
}
