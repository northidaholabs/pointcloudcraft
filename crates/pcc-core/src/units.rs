//! Explicit linear-unit representation, exact survey conversions, non-mutating DXF scaling,
//! and shared symlink-safe export path validation / atomic file writes.

use crate::dxf::DxfDocument;
use crate::{PccError, Result};
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Exact US Survey Foot to International Meter factor (`1200 / 3937`).
pub const US_FT_TO_M: f64 = 1200.0 / 3937.0;
/// Exact International Foot to International Meter factor (`0.3048`).
pub const INTL_FT_TO_M: f64 = 0.3048;

/// Maximum allowed length for a user-supplied CRS label override.
pub const MAX_CRS_LABEL_LEN: usize = 128;

// --- Linear units & exact survey conversion ---

// Shared error constants referenced by RPC handlers, CLI, and E2E tests.
pub const ERR_INVALID_LINEAR_UNIT_PREFIX: &str = "Invalid linear unit";
pub const ERR_INVALID_SOURCE_UNITS: &str =
    "Invalid 'source_units': expected meters|m|us_ft|us_survey_feet|ft_us|intl_ft|ft|international_feet, 'auto', or null";
pub const ERR_INVALID_EXPORT_UNITS: &str =
    "Invalid 'export_units': expected meters|m|us_ft|us_survey_feet|ft_us|intl_ft|ft|international_feet, 'same', or null";
pub const ERR_INVALID_CRS_LABEL: &str =
    "Invalid 'crs_label': must be a string without control characters (max 128 chars)";
pub const ERR_NON_FINITE_SCALE: &str = "Scale factor must be finite and positive";
pub const ERR_UNKNOWN_SOURCE_UNITS_FOR_EXPORT: &str =
    "Cannot convert DXF export units while source linear units are 'unknown' — set a Source Units override first";
pub const ERR_EMPTY_DXF_EXPORT: &str =
    "Cannot export empty DXF deliverable (no polylines or points)";

/// Canonical JSON-RPC / MCP parameter keys shared between `pcc_set_units` schema and `pcc.set_units` handler.
pub const SET_UNITS_PARAM_SOURCE: &str = "source_units";
pub const SET_UNITS_PARAM_EXPORT: &str = "export_units";
pub const SET_UNITS_PARAM_CRS_LABEL: &str = "crs_label";
pub const SET_UNITS_PARAM_KEYS: [&str; 3] = [
    SET_UNITS_PARAM_SOURCE,
    SET_UNITS_PARAM_EXPORT,
    SET_UNITS_PARAM_CRS_LABEL,
];

/// Known non-DXF file extensions rejected to prevent misleading export filenames.
const REJECTED_EXPORT_EXTENSIONS: &[&str] = &[
    "csv", "laz", "las", "tzf", "ply", "e57", "pts", "ptx", "xyz", "json", "geojson", "gpkg",
    "shp", "xml", "yaml", "yml", "toml", "txt", "md", "png", "jpg", "jpeg", "pdf", "svg", "bin",
    "dwg", "obj", "glb", "gltf", "stl", "zip", "tar", "gz", "exe", "sh", "py", "rs",
];

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Canonical linear coordinate units supported for CRS override and unit-converted DXF export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinearUnit {
    Meters,
    UsSurveyFeet,
    InternationalFeet,
}

impl LinearUnit {
    pub const ALL: [LinearUnit; 3] = [
        LinearUnit::Meters,
        LinearUnit::UsSurveyFeet,
        LinearUnit::InternationalFeet,
    ];

    /// Human-readable display label for UI dropdowns and receipts.
    pub fn label(self) -> &'static str {
        match self {
            LinearUnit::Meters => "Meters",
            LinearUnit::UsSurveyFeet => "US Survey Feet",
            LinearUnit::InternationalFeet => "International Feet",
        }
    }

    /// Short CRS unit badge matching existing `CrsInfo::units` conventions (`m`, `us-ft`, `ft`).
    pub fn short_unit(self) -> &'static str {
        match self {
            LinearUnit::Meters => "m",
            LinearUnit::UsSurveyFeet => "us-ft",
            LinearUnit::InternationalFeet => "ft",
        }
    }

    /// Canonical snake_case token suitable for JSON/RPC serialization.
    pub fn canonical_token(self) -> &'static str {
        match self {
            LinearUnit::Meters => "meters",
            LinearUnit::UsSurveyFeet => "us_ft",
            LinearUnit::InternationalFeet => "intl_ft",
        }
    }

    /// Exact conversion factor from 1 of `self` to International Meters.
    pub fn meters_per_unit(self) -> f64 {
        match self {
            LinearUnit::Meters => 1.0,
            LinearUnit::UsSurveyFeet => US_FT_TO_M,
            LinearUnit::InternationalFeet => INTL_FT_TO_M,
        }
    }

    /// Parse a `CrsInfo::units` string if it maps to a known [`LinearUnit`],
    /// returning `None` for `"unknown"`, empty, or unrecognized strings.
    pub fn from_crs_units_opt(s: &str) -> Option<Self> {
        parse_linear_unit(s).ok()
    }
}

/// Parse a canonical linear-unit token (trimmed, case-insensitive).
pub fn parse_linear_unit(s: &str) -> Result<LinearUnit> {
    if s.chars().any(|c| c.is_control()) {
        return Err(PccError::InvalidData(format!(
            "{ERR_INVALID_LINEAR_UNIT_PREFIX}: contains control characters"
        )));
    }
    match s.trim().to_ascii_lowercase().as_str() {
        "m" | "meter" | "meters" | "metre" | "metres" => Ok(LinearUnit::Meters),
        "us_ft" | "us-ft" | "us_survey_feet" | "us_survey_foot" | "us-survey-feet"
        | "us-survey-foot" | "ft_us" | "ft-us" | "ftus" => Ok(LinearUnit::UsSurveyFeet),
        "intl_ft" | "intl-ft" | "ft" | "foot" | "feet" | "int_ft" | "int-ft"
        | "international_feet" | "international_foot" | "international-feet"
        | "international-foot" => Ok(LinearUnit::InternationalFeet),
        other => Err(PccError::InvalidData(format!(
            "{ERR_INVALID_LINEAR_UNIT_PREFIX}: '{other}' (expected m|meters|us_ft|us_survey_feet|ft_us|intl_ft|ft|international_feet)"
        ))),
    }
}

/// Multiplicative scale factor converting coordinates from `from` units into `to` units.
pub fn convert_scale_factor(from: LinearUnit, to: LinearUnit) -> f64 {
    if from == to {
        1.0
    } else {
        from.meters_per_unit() / to.meters_per_unit()
    }
}

/// Validate a CRS label override (rejects control characters and excessive length).
pub fn validate_crs_label(label: &str) -> Result<String> {
    if label.chars().any(|c| c.is_control()) {
        return Err(PccError::InvalidData(ERR_INVALID_CRS_LABEL.into()));
    }
    let trimmed = label.trim();
    if trimmed.chars().count() > MAX_CRS_LABEL_LEN {
        return Err(PccError::InvalidData(ERR_INVALID_CRS_LABEL.into()));
    }
    Ok(trimmed.to_string())
}

// --- Non-mutating DXF scaling ---

/// Return a new [`DxfDocument`] with all polyline vertices and point coordinates scaled in `f64`.
/// Rejects non-finite or non-positive scale factors and non-finite coordinates without mutating `doc`.
pub fn try_scale_dxf_document(doc: &DxfDocument, factor: f64) -> Result<DxfDocument> {
    if !factor.is_finite() || factor <= 0.0 {
        return Err(PccError::InvalidData(format!(
            "{ERR_NON_FINITE_SCALE}: {factor}"
        )));
    }
    let scale_pt = |p: [f64; 3]| -> Result<[f64; 3]> {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err(PccError::InvalidData(
                "Cannot scale DXF entity with non-finite coordinates".into(),
            ));
        }
        let out = [p[0] * factor, p[1] * factor, p[2] * factor];
        if !out[0].is_finite() || !out[1].is_finite() || !out[2].is_finite() {
            return Err(PccError::InvalidData(
                "Scaling DXF coordinates produced non-finite value".into(),
            ));
        }
        Ok(out)
    };

    let mut polylines = Vec::with_capacity(doc.polylines.len());
    for pl in &doc.polylines {
        let mut verts = Vec::with_capacity(pl.vertices.len());
        for &v in &pl.vertices {
            verts.push(scale_pt(v)?);
        }
        polylines.push(crate::dxf::DxfPolyline3d {
            layer: pl.layer.clone(),
            vertices: verts,
            closed: pl.closed,
        });
    }

    let mut points = Vec::with_capacity(doc.points.len());
    for pt in &doc.points {
        points.push(crate::dxf::DxfPoint3d {
            layer: pt.layer.clone(),
            pos: scale_pt(pt.pos)?,
        });
    }

    Ok(DxfDocument {
        polylines,
        points,
        header_comment: doc.header_comment.clone(),
    })
}

// --- Shared export path validation & atomic file writes ---
// Intentionally kept in `units.rs` alongside unit-converted DXF export so `dxf.rs`, `qa.rs`,
// and `units_popover.rs` share one symlink-safe atomic writer without introducing module churn.

fn append_dxf_extension(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".dxf");
    PathBuf::from(os)
}

/// Validate an output DXF path from CLI, RPC, or GUI save dialogs:
/// - rejects empty paths and control characters
/// - keeps `.dxf` (case-insensitive)
/// - rejects misleading known non-DXF extensions (e.g. `.csv`, `.laz`, `.json`)
/// - appends `.dxf` when no extension or an unknown suffix (e.g. `job.rev2`) is present
/// - rejects existing symlinks or directories via `symlink_metadata`
pub fn validate_export_dxf_path(path: &Path) -> Result<PathBuf> {
    let raw = path.to_string_lossy();
    if raw.trim().is_empty() {
        return Err(PccError::InvalidData(
            "Export DXF path cannot be empty".into(),
        ));
    }
    if raw.chars().any(|c| c.is_control()) {
        return Err(PccError::InvalidData(
            "Export DXF path contains invalid control characters".into(),
        ));
    }
    let check_meta = |p: &Path| -> Result<()> {
        if let Ok(meta) = std::fs::symlink_metadata(p) {
            if meta.file_type().is_symlink() {
                return Err(PccError::InvalidData(format!(
                    "Refusing to write DXF through symlink: {}",
                    p.display()
                )));
            }
            if meta.is_dir() {
                return Err(PccError::InvalidData(format!(
                    "Export DXF path is a directory: {}",
                    p.display()
                )));
            }
        }
        Ok(())
    };
    check_meta(path)?;
    let resolved = match path.extension() {
        None => append_dxf_extension(path),
        Some(ext) if ext.eq_ignore_ascii_case("dxf") => path.to_path_buf(),
        Some(ext) => {
            if let Some(ext_str) = ext.to_str() {
                if REJECTED_EXPORT_EXTENSIONS.contains(&ext_str.to_ascii_lowercase().as_str()) {
                    return Err(PccError::InvalidData(format!(
                        "Export DXF path must end with .dxf (got .{ext_str})"
                    )));
                }
            }
            append_dxf_extension(path)
        }
    };
    if resolved != path {
        check_meta(&resolved)?;
    }
    Ok(resolved)
}

/// Write `bytes` to `path` atomically using a sibling temp file + `sync_all` + `rename`.
/// Never truncates an existing deliverable on error and refuses symlinks via `symlink_metadata`.
pub fn write_file_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let raw = path.to_string_lossy();
    if raw.trim().is_empty() || raw.chars().any(|c| c.is_control()) {
        return Err(PccError::InvalidData(
            "Output file path is empty or contains control characters".into(),
        ));
    }
    if let Ok(meta) = std::fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err(PccError::InvalidData(format!(
                "Refusing to write through symlink: {}",
                path.display()
            )));
        }
        if meta.is_dir() {
            return Err(PccError::InvalidData(format!(
                "Output path is a directory: {}",
                path.display()
            )));
        }
    }

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;

    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("pcc_out");
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{file_name}.{}.{seq}.tmp", std::process::id()));

    let write_res = (|| -> Result<()> {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        if let Ok(meta) = std::fs::symlink_metadata(path) {
            if meta.file_type().is_symlink() {
                return Err(PccError::InvalidData(format!(
                    "Refusing to replace symlink: {}",
                    path.display()
                )));
            }
        }
        std::fs::rename(&tmp_path, path)?;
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
    fn round_trip_precision_at_two_million_feet_under_1e9() {
        let base = 2_000_000.0_f64;
        for u1 in LinearUnit::ALL {
            for u2 in LinearUnit::ALL {
                let fwd = base * convert_scale_factor(u1, u2);
                let back = fwd * convert_scale_factor(u2, u1);
                let err = (back - base).abs();
                assert!(
                    err < 1e-9,
                    "round-trip {:?} -> {:?} -> {:?} at {base}: err={err:.3e}",
                    u1,
                    u2,
                    u1
                );
            }
        }
        // 3-way cycle: Meters -> US Survey Feet -> International Feet -> Meters
        let v1 = base * convert_scale_factor(LinearUnit::Meters, LinearUnit::UsSurveyFeet);
        let v2 = v1 * convert_scale_factor(LinearUnit::UsSurveyFeet, LinearUnit::InternationalFeet);
        let v3 = v2 * convert_scale_factor(LinearUnit::InternationalFeet, LinearUnit::Meters);
        assert!(
            (v3 - base).abs() < 1e-9,
            "3-way round-trip error too large: {:.3e}",
            (v3 - base).abs()
        );
        // US Survey Feet vs International Feet exact 2 ppm delta at 2,000,000 ft (~4.0 ft!)
        let us_to_intl =
            base * convert_scale_factor(LinearUnit::UsSurveyFeet, LinearUnit::InternationalFeet);
        assert!(((us_to_intl - base) - 4.0).abs() < 1e-5);
    }

    #[test]
    fn parse_linear_unit_accepts_canonical_tokens_and_rejects_invalid() {
        for tok in ["m", "M", "meter", "Meters", "metre", "metres"] {
            assert_eq!(parse_linear_unit(tok).unwrap(), LinearUnit::Meters);
        }
        for tok in [
            "us_ft",
            "US-FT",
            "us_survey_feet",
            "us-survey-foot",
            "ft_us",
            "FT-US",
            "ftus",
        ] {
            assert_eq!(parse_linear_unit(tok).unwrap(), LinearUnit::UsSurveyFeet);
        }
        for tok in [
            "intl_ft",
            "INTL-FT",
            "ft",
            "foot",
            "Feet",
            "int_ft",
            "international_feet",
            "International-Foot",
        ] {
            assert_eq!(
                parse_linear_unit(tok).unwrap(),
                LinearUnit::InternationalFeet
            );
        }
        for bad in ["", "   ", "unknown", "km", "yards", "cm", "m\n"] {
            assert!(
                parse_linear_unit(bad).is_err(),
                "expected invalid unit rejection for {bad:?}"
            );
        }
    }

    #[test]
    fn scale_dxf_document_scales_without_mutating_source_and_rejects_bad_factors() {
        let mut doc = DxfDocument {
            header_comment: Some("Test header".into()),
            ..Default::default()
        };
        doc.add_polyline(
            "CURB",
            vec![[100.0, 200.0, 10.0], [110.0, 200.0, 10.5]],
            true,
        )
        .unwrap();
        doc.add_point("POLE", [50.0, 60.0, 5.0]).unwrap();

        let factor = convert_scale_factor(LinearUnit::UsSurveyFeet, LinearUnit::Meters);
        let scaled = try_scale_dxf_document(&doc, factor).unwrap();

        // Source document remains untouched.
        assert_eq!(doc.polylines[0].vertices[0], [100.0, 200.0, 10.0]);
        assert_eq!(doc.points[0].pos, [50.0, 60.0, 5.0]);

        // Scaled document preserves layer, closed flag, header comment, and exact f64 coords.
        assert_eq!(scaled.header_comment.as_deref(), Some("Test header"));
        assert!(scaled.polylines[0].closed);
        assert_eq!(scaled.polylines[0].layer, "CURB");
        assert!((scaled.polylines[0].vertices[0][0] - 100.0 * US_FT_TO_M).abs() < 1e-12);
        assert!((scaled.polylines[0].vertices[1][2] - 10.5 * US_FT_TO_M).abs() < 1e-12);
        assert!((scaled.points[0].pos[1] - 60.0 * US_FT_TO_M).abs() < 1e-12);

        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let res = try_scale_dxf_document(&doc, bad);
            assert!(
                res.is_err(),
                "expected Err for invalid scale factor {bad}, never an unscaled doc"
            );
            let err = res.unwrap_err();
            assert!(err.to_string().contains(ERR_NON_FINITE_SCALE));
        }

        // Non-finite coordinate overflow rejected cleanly.
        let mut huge = DxfDocument::default();
        huge.add_point("POLE", [f64::MAX / 2.0, 0.0, 0.0]).unwrap();
        assert!(try_scale_dxf_document(&huge, 10.0).is_err());
    }

    #[test]
    fn validate_export_dxf_path_appends_ext_and_rejects_bad_paths_and_symlinks() {
        let dir = std::env::temp_dir().join(format!("pcc_units_path_test_{}", std::process::id()));
        drop(std::fs::remove_dir_all(&dir));
        std::fs::create_dir_all(&dir).unwrap();

        let no_ext = dir.join("survey_out");
        assert_eq!(
            validate_export_dxf_path(&no_ext).unwrap(),
            dir.join("survey_out.dxf")
        );
        let dotted = dir.join("job.rev2");
        assert_eq!(
            validate_export_dxf_path(&dotted).unwrap(),
            dir.join("job.rev2.dxf")
        );
        let multi_dot = dir.join("job.2026.12");
        assert_eq!(
            validate_export_dxf_path(&multi_dot).unwrap(),
            dir.join("job.2026.12.dxf")
        );
        let upper = dir.join("survey_out.DXF");
        assert_eq!(validate_export_dxf_path(&upper).unwrap(), upper);

        assert!(validate_export_dxf_path(Path::new("")).is_err());
        assert!(validate_export_dxf_path(&dir.join("bad\nname.dxf")).is_err());
        for bad_ext in ["wrong.csv", "wrong.CSV", "scan.laz", "meta.json", "cad.dwg"] {
            assert!(
                validate_export_dxf_path(&dir.join(bad_ext)).is_err(),
                "expected rejection for misleading extension {bad_ext}"
            );
        }
        assert!(validate_export_dxf_path(&dir).is_err());

        #[cfg(unix)]
        {
            let real = dir.join("real.dxf");
            std::fs::write(&real, b"real").unwrap();
            let link = dir.join("link.dxf");
            std::os::unix::fs::symlink(&real, &link).unwrap();
            assert!(validate_export_dxf_path(&link).is_err());
        }

        drop(std::fs::remove_dir_all(&dir));
    }

    #[test]
    fn write_file_atomic_replaces_cleanly_and_refuses_symlinks() {
        let dir =
            std::env::temp_dir().join(format!("pcc_units_atomic_test_{}", std::process::id()));
        drop(std::fs::remove_dir_all(&dir));
        std::fs::create_dir_all(&dir).unwrap();

        let target = dir.join("out.dxf");
        write_file_atomic(&target, b"first").unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"first");
        write_file_atomic(&target, b"second").unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"second");

        // Ensure no leftover .tmp files remain.
        let leftover_tmps = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .count();
        assert_eq!(leftover_tmps, 0);

        #[cfg(unix)]
        {
            let link = dir.join("link.dxf");
            std::os::unix::fs::symlink(&target, &link).unwrap();
            assert!(write_file_atomic(&link, b"hack").is_err());
            assert_eq!(std::fs::read(&target).unwrap(), b"second");
        }

        drop(std::fs::remove_dir_all(&dir));
    }

    #[test]
    fn validate_crs_label_enforces_control_chars_and_length() {
        assert_eq!(
            validate_crs_label("  NAD83 / Idaho West  ").unwrap(),
            "NAD83 / Idaho West"
        );
        assert!(validate_crs_label("bad\nlabel").is_err());
        assert!(validate_crs_label(&"A".repeat(MAX_CRS_LABEL_LEN + 1)).is_err());
    }
}
