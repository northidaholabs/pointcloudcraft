//! Ground Control Point (GCP) / check-shot CSV import, vertical residual statistics
//! (`dz`, bias, `std_dz`, `RMSE_Z`, `NSSDA 95%`), and atomic CSV/JSON report export.
//!
//! All check-shot comparisons are performed in full `f64` world coordinates relative to
//! `PointCloud::origin_world`. Outputs are drafting/triage aids for licensed PLS review —
//! never a sealed survey or certified audit.

use crate::{PccError, PointCloud, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub const MIN_GCP_SEARCH_RADIUS: f64 = 0.05;
pub const MAX_GCP_SEARCH_RADIUS: f64 = 25.0;
pub const DEFAULT_GCP_SEARCH_RADIUS: f64 = 0.5;
pub const DEFAULT_GCP_TOLERANCE: f64 = 0.05;
pub const NSSDA_Z_95_FACTOR: f64 = 1.96;

pub const GCP_DISCLAIMER: &str =
    "Check-shot residual report is a QA triage aid for licensed PLS review — not a sealed survey.";

pub const GCP_ERR_EMPTY_PATH: &str = "GCP path cannot be empty";
pub const GCP_ERR_CONTROL_CHARS: &str = "GCP path contains invalid control characters";
pub const GCP_ERR_SYMLINK: &str = "Refusing to access GCP file through a symlink";
pub const GCP_ERR_INPUT_EXT: &str = "GCP input file must have a .csv or .txt extension";
pub const GCP_ERR_CSV_EXT: &str = "GCP report CSV output path must have a .csv extension";
pub const GCP_ERR_JSON_EXT: &str = "GCP report JSON output path must have a .json extension";
pub const GCP_ERR_EMPTY_FILE: &str = "GCP CSV contains no valid check-shot points";
pub const GCP_ERR_EMPTY_REPORT: &str = "Cannot export empty GCP report (0 check-shots)";
pub const GCP_ERR_INVALID_ORDER: &str = "Invalid GCP coordinate order (expected auto|pnezd|penzd)";
pub const GCP_ERR_INVALID_RADIUS: &str =
    "Invalid GCP search_radius: expected a finite number between 0.05 and 25.0";
pub const GCP_ERR_INVALID_TOLERANCE: &str =
    "Invalid GCP tolerance: expected a finite positive number";

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Column order hint for parsing check-shot CSV files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum GcpCoordOrder {
    /// Detect columns from header row (`id,easting,northing,z,...`); default headerless to `PNEZD`.
    #[default]
    Auto,
    /// `PointID, Northing (Y), Easting (X), Elevation (Z), Description`
    Pnezd,
    /// `PointID, Easting (X), Northing (Y), Elevation (Z), Description`
    Penzd,
}

impl GcpCoordOrder {
    pub fn parse_loose(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "pnezd" => Ok(Self::Pnezd),
            "penzd" => Ok(Self::Penzd),
            _ => Err(PccError::InvalidData(GCP_ERR_INVALID_ORDER.into())),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Pnezd => "pnezd",
            Self::Penzd => "penzd",
        }
    }
}

/// A single imported survey check-shot / ground control point in full `f64` world coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GcpPoint {
    pub id: String,
    pub easting: f64,
    pub northing: f64,
    pub z: f64,
    pub desc: String,
}

/// Vertical residual comparison for one check-shot against nearby visible point-cloud returns.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GcpResidual {
    pub id: String,
    pub easting: f64,
    pub northing: f64,
    pub gcp_z: f64,
    pub desc: String,
    pub cloud_z: Option<f64>,
    /// Signed vertical residual: `cloud_z - gcp_z`.
    pub dz: Option<f64>,
    pub sample_count: usize,
    pub within_tolerance: Option<bool>,
}

/// Aggregate vertical accuracy statistics (never contains NaN or Infinity).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GcpSummary {
    pub count: usize,
    pub matched: usize,
    pub mean_dz: f64,
    pub std_dz: f64,
    pub rmse_z: f64,
    pub nssda_95_z: f64,
    pub max_abs_dz: f64,
    pub tolerance: f64,
    pub within_tolerance: usize,
    #[serde(default)]
    pub class_mask: u32,
    #[serde(default)]
    pub search_radius: f64,
}

impl GcpSummary {
    pub fn empty(count: usize, tolerance: f64) -> Self {
        let safe_tol = if tolerance.is_finite() && tolerance > 0.0 {
            tolerance
        } else {
            DEFAULT_GCP_TOLERANCE
        };
        Self {
            count,
            matched: 0,
            mean_dz: 0.0,
            std_dz: 0.0,
            rmse_z: 0.0,
            nssda_95_z: 0.0,
            max_abs_dz: 0.0,
            tolerance: safe_tol,
            within_tolerance: 0,
            class_mask: u32::MAX,
            search_radius: DEFAULT_GCP_SEARCH_RADIUS,
        }
    }
}

/// Complete GCP check-shot residual report suitable for UI display, export, and receipt metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GcpReport {
    pub source_csv: Option<String>,
    pub order: GcpCoordOrder,
    pub search_radius: f64,
    pub tolerance: f64,
    pub summary: GcpSummary,
    pub residuals: Vec<GcpResidual>,
    pub disclaimer: String,
}

/// Validate `search_radius` is within `MIN_GCP_SEARCH_RADIUS..=MAX_GCP_SEARCH_RADIUS` and
/// `tolerance` is a finite positive number.
pub fn validate_gcp_params(search_radius: f64, tolerance: f64) -> Result<()> {
    if !search_radius.is_finite()
        || !(MIN_GCP_SEARCH_RADIUS..=MAX_GCP_SEARCH_RADIUS).contains(&search_radius)
    {
        return Err(PccError::InvalidData(GCP_ERR_INVALID_RADIUS.into()));
    }
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(PccError::InvalidData(GCP_ERR_INVALID_TOLERANCE.into()));
    }
    Ok(())
}

fn check_common_path_safety(path: &Path) -> Result<()> {
    let raw = path.to_string_lossy();
    if raw.trim().is_empty() {
        return Err(PccError::InvalidData(GCP_ERR_EMPTY_PATH.into()));
    }
    if raw.chars().any(|c| c.is_control()) {
        return Err(PccError::InvalidData(GCP_ERR_CONTROL_CHARS.into()));
    }
    if let Ok(meta) = std::fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err(PccError::InvalidData(GCP_ERR_SYMLINK.into()));
        }
    }
    Ok(())
}

/// Validate an incoming GCP CSV/TXT path (non-empty, no control chars, no symlinks, `.csv`/`.txt`).
pub fn validate_gcp_input_path(path: &Path) -> Result<()> {
    check_common_path_safety(path)?;
    let ext_ok = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("csv") || e.eq_ignore_ascii_case("txt"));
    if !ext_ok {
        return Err(PccError::InvalidData(GCP_ERR_INPUT_EXT.into()));
    }
    Ok(())
}

/// Validate an export destination path, appending `expected_ext` if missing and rejecting
/// mismatched extensions, symlinks, control characters, and empty paths.
pub fn validate_gcp_output_path(
    path: &Path,
    expected_ext: &str,
    ext_err_msg: &str,
) -> Result<PathBuf> {
    check_common_path_safety(path)?;
    let normalized = match path.extension().and_then(|e| e.to_str()) {
        None => path.with_extension(expected_ext),
        Some(ext) if ext.eq_ignore_ascii_case(expected_ext) => path.to_path_buf(),
        Some(_) => return Err(PccError::InvalidData(ext_err_msg.into())),
    };
    if normalized != path {
        check_common_path_safety(&normalized)?;
    }
    Ok(normalized)
}

#[derive(Debug, Clone, Copy)]
struct ColumnMap {
    id: usize,
    easting: usize,
    northing: usize,
    z: usize,
    desc: Option<usize>,
}

fn detect_delimiter(line: &str) -> Option<char> {
    let mut in_quotes = false;
    let (mut comma, mut tab, mut semi) = (false, false, false);
    for ch in line.chars() {
        if ch == '"' {
            in_quotes = !in_quotes;
        } else if !in_quotes {
            match ch {
                ',' => comma = true,
                '\t' => tab = true,
                ';' => semi = true,
                _ => {}
            }
        }
    }
    comma
        .then_some(',')
        .or_else(|| tab.then_some('\t'))
        .or_else(|| semi.then_some(';'))
}

fn split_delimited_line(
    line: &str,
    delim: Option<char>,
) -> std::result::Result<Vec<String>, String> {
    let (mut fields, mut cur) = (Vec::new(), String::new());
    let mut chars = line.chars().peekable();
    let (mut in_quotes, mut in_ws) = (false, false);
    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    if let Some(q) = chars.next() {
                        cur.push(q);
                    }
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(ch);
            }
        } else if ch == '"'
            && ((delim.is_some() && cur.trim().is_empty()) || (delim.is_none() && !in_ws))
        {
            cur.clear();
            in_quotes = true;
            in_ws = true;
        } else if let Some(d) = delim {
            if ch == d {
                fields.push(cur.trim().to_string());
                cur.clear();
            } else {
                cur.push(ch);
            }
        } else if ch.is_whitespace() {
            if in_ws {
                fields.push(std::mem::take(&mut cur));
                in_ws = false;
            }
        } else {
            cur.push(ch);
            in_ws = true;
        }
    }
    if in_quotes {
        return Err("Unterminated quoted field in GCP CSV".into());
    }
    if delim.is_some() {
        fields.push(cur.trim().to_string());
    } else if in_ws {
        fields.push(cur);
    }
    Ok(fields)
}

fn header_matches_order(detected: ColumnMap, expected: ColumnMap) -> bool {
    detected.id == expected.id
        && detected.easting == expected.easting
        && detected.northing == expected.northing
        && detected.z == expected.z
}

fn parse_header_columns(fields: &[String]) -> Option<ColumnMap> {
    let (mut id, mut easting, mut northing, mut z, mut desc) = (None, None, None, None, None);

    for (idx, raw) in fields.iter().enumerate() {
        let key = raw
            .trim()
            .trim_matches('"')
            .to_ascii_lowercase()
            .replace([' ', '-'], "_");
        match key.as_str() {
            "id" | "pt" | "point" | "point_id" | "pointid" | "name" | "p" | "station"
                if id.is_none() =>
            {
                id = Some(idx);
            }
            "e" | "east" | "easting" | "x" | "lon" | "utm_e" if easting.is_none() => {
                easting = Some(idx);
            }
            "n" | "north" | "northing" | "y" | "lat" | "utm_n" if northing.is_none() => {
                northing = Some(idx);
            }
            "z" | "elev" | "elevation" | "height" | "ortho_z" | "ellip_z" | "h" if z.is_none() => {
                z = Some(idx);
            }
            "d" | "desc" | "description" | "code" | "note" | "notes" | "comment"
                if desc.is_none() =>
            {
                desc = Some(idx);
            }
            _ => {}
        }
    }

    match (id, easting, northing, z) {
        (Some(id), Some(easting), Some(northing), Some(z)) => Some(ColumnMap {
            id,
            easting,
            northing,
            z,
            desc,
        }),
        _ => None,
    }
}

fn line_looks_like_header(fields: &[String]) -> bool {
    if fields.len() < 4 {
        return false;
    }
    let numeric_count = fields
        .iter()
        .skip(1)
        .take(3)
        .filter(|s| s.parse::<f64>().is_ok())
        .count();
    numeric_count == 0
}

fn parse_finite_coord(raw: &str, label: &str, line_no: usize) -> Result<f64> {
    let val = raw.trim().parse::<f64>().map_err(|_| {
        PccError::InvalidData(format!(
            "GCP line {}: invalid {} value '{}'",
            line_no, label, raw
        ))
    })?;
    if !val.is_finite() {
        return Err(PccError::InvalidData(format!(
            "GCP line {}: non-finite {} value '{}'",
            line_no, label, raw
        )));
    }
    Ok(val)
}

/// Parse a check-shot / GCP CSV file into `GcpPoint` records in full `f64` world coordinates.
/// Supports `PNEZD`, `PENZD`, and header auto-detection (`id,easting,northing,z,...`).
pub fn parse_gcp_csv(path: &Path, order_hint: GcpCoordOrder) -> Result<Vec<GcpPoint>> {
    validate_gcp_input_path(path)?;
    let raw = std::fs::read_to_string(path)?;
    parse_gcp_csv_str(&raw, order_hint)
}

/// Parse GCP CSV text directly (useful for deterministic unit tests and in-memory checks).
pub fn parse_gcp_csv_str(text: &str, order_hint: GcpCoordOrder) -> Result<Vec<GcpPoint>> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let pnezd_map = ColumnMap {
        id: 0,
        northing: 1,
        easting: 2,
        z: 3,
        desc: Some(4),
    };
    let penzd_map = ColumnMap {
        id: 0,
        easting: 1,
        northing: 2,
        z: 3,
        desc: Some(4),
    };

    let mut delim: Option<Option<char>> = None;
    let mut col_map: Option<ColumnMap> = None;
    let mut points = Vec::new();

    for (idx, line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let d = *delim.get_or_insert_with(|| detect_delimiter(trimmed));
        let fields = split_delimited_line(trimmed, d)
            .map_err(|msg| PccError::InvalidData(format!("GCP line {}: {}", line_no, msg)))?;

        if col_map.is_none() {
            if let Some(detected) = parse_header_columns(&fields) {
                let conflict = match order_hint {
                    GcpCoordOrder::Auto => false,
                    GcpCoordOrder::Pnezd => !header_matches_order(detected, pnezd_map),
                    GcpCoordOrder::Penzd => !header_matches_order(detected, penzd_map),
                };
                if conflict {
                    return Err(PccError::InvalidData(format!(
                        "GCP header columns ({}) conflict with explicit order '{}' — use order=auto or match the header",
                        trimmed,
                        order_hint.as_str()
                    )));
                }
                col_map = Some(detected);
                continue;
            }
            if line_looks_like_header(&fields) {
                return Err(PccError::InvalidData(format!(
                    "GCP line {}: unrecognized header columns ({})",
                    line_no, trimmed
                )));
            }
            col_map = Some(match order_hint {
                GcpCoordOrder::Auto | GcpCoordOrder::Pnezd => pnezd_map,
                GcpCoordOrder::Penzd => penzd_map,
            });
        }

        let map = match col_map {
            Some(m) => m,
            None => pnezd_map,
        };
        let max_req = map.id.max(map.easting).max(map.northing).max(map.z);
        if fields.len() <= max_req {
            return Err(PccError::InvalidData(format!(
                "GCP line {}: expected at least {} columns, got {}",
                line_no,
                max_req + 1,
                fields.len()
            )));
        }

        let id = fields[map.id].trim().to_string();
        if id.is_empty() {
            return Err(PccError::InvalidData(format!(
                "GCP line {}: empty point ID",
                line_no
            )));
        }
        let easting = parse_finite_coord(&fields[map.easting], "easting", line_no)?;
        let northing = parse_finite_coord(&fields[map.northing], "northing", line_no)?;
        let z = parse_finite_coord(&fields[map.z], "z", line_no)?;
        let desc = map
            .desc
            .and_then(|di| fields.get(di))
            .map(|s| s.trim().to_string())
            .unwrap_or_default();

        points.push(GcpPoint {
            id,
            easting,
            northing,
            z,
            desc,
        });
    }

    if points.is_empty() {
        return Err(PccError::InvalidData(GCP_ERR_EMPTY_FILE.into()));
    }
    Ok(points)
}

fn median_f64(vals: &mut [f64]) -> Option<f64> {
    let n = vals.len();
    if n == 0 {
        return None;
    }
    let mid = n / 2;
    let (_, upper, left) = vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    if n % 2 == 1 {
        Some(*upper)
    } else {
        let lower_max = left.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        Some(0.5 * (lower_max + *upper))
    }
}

/// Evaluate GCP check-shots against visible cloud points using the default tolerance (`0.05`).
pub fn evaluate_gcps(
    cloud: &PointCloud,
    gcps: &[GcpPoint],
    search_radius: f64,
    class_mask: u32,
) -> GcpReport {
    evaluate_gcps_with_tolerance(
        cloud,
        gcps,
        search_radius,
        class_mask,
        DEFAULT_GCP_TOLERANCE,
    )
}

/// Evaluate GCP check-shots against visible cloud points within `search_radius` (XY),
/// computing median cloud Z, signed `dz = cloud_z - gcp_z`, and NSSDA 95% vertical statistics.
pub fn evaluate_gcps_with_tolerance(
    cloud: &PointCloud,
    gcps: &[GcpPoint],
    search_radius: f64,
    class_mask: u32,
    tolerance: f64,
) -> GcpReport {
    let safe_radius = if validate_gcp_params(search_radius, DEFAULT_GCP_TOLERANCE).is_ok() {
        search_radius
    } else {
        DEFAULT_GCP_SEARCH_RADIUS
    };
    let safe_tol = if tolerance.is_finite() && tolerance > 0.0 {
        tolerance
    } else {
        DEFAULT_GCP_TOLERANCE
    };

    if gcps.is_empty() {
        return GcpReport {
            source_csv: None,
            order: GcpCoordOrder::Auto,
            search_radius: safe_radius,
            tolerance: safe_tol,
            summary: GcpSummary {
                class_mask,
                search_radius: safe_radius,
                ..GcpSummary::empty(0, safe_tol)
            },
            residuals: Vec::new(),
            disclaimer: GCP_DISCLAIMER.into(),
        };
    }

    let r2 = safe_radius * safe_radius;
    let origin = cloud.origin_world;
    let mut z_buckets: Vec<Vec<f64>> = vec![Vec::new(); gcps.len()];

    // Bucket GCP indices on a spatial grid keyed by cell size `safe_radius` so a single pass
    // over a multi-million-point cloud stays O(N).
    let cell_size = safe_radius.max(1e-3);
    let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    let mut min_gx = f64::INFINITY;
    let mut max_gx = f64::NEG_INFINITY;
    let mut min_gy = f64::INFINITY;
    let mut max_gy = f64::NEG_INFINITY;
    for (idx, g) in gcps.iter().enumerate() {
        if !g.easting.is_finite() || !g.northing.is_finite() || !g.z.is_finite() {
            continue;
        }
        let lx = g.easting - origin.x;
        let ly = g.northing - origin.y;
        min_gx = min_gx.min(lx - safe_radius);
        max_gx = max_gx.max(lx + safe_radius);
        min_gy = min_gy.min(ly - safe_radius);
        max_gy = max_gy.max(ly + safe_radius);
        let cx = (lx / cell_size).floor() as i64;
        let cy = (ly / cell_size).floor() as i64;
        grid.entry((cx, cy)).or_default().push(idx);
    }

    if !grid.is_empty() {
        for pt in cloud.points.iter() {
            let bit = 1u32 << (pt.classification().min(31) as u32);
            if (class_mask & bit) == 0 {
                continue;
            }
            let lx = pt.pos[0] as f64;
            let ly = pt.pos[1] as f64;
            if lx < min_gx || lx > max_gx || ly < min_gy || ly > max_gy {
                continue;
            }
            let cx = (lx / cell_size).floor() as i64;
            let cy = (ly / cell_size).floor() as i64;
            let wx = origin.x + lx;
            let wy = origin.y + ly;
            let wz = origin.z + pt.pos[2] as f64;
            if !wz.is_finite() {
                continue;
            }
            for nx in (cx - 1)..=(cx + 1) {
                for ny in (cy - 1)..=(cy + 1) {
                    if let Some(indices) = grid.get(&(nx, ny)) {
                        for &g_idx in indices {
                            let g = &gcps[g_idx];
                            let dx = wx - g.easting;
                            let dy = wy - g.northing;
                            if dx * dx + dy * dy <= r2 {
                                z_buckets[g_idx].push(wz);
                            }
                        }
                    }
                }
            }
        }
    }

    let mut residuals = Vec::with_capacity(gcps.len());
    let mut matched_dzs = Vec::new();
    let mut within_tol = 0usize;
    let mut max_abs_dz = 0.0f64;

    for (g, mut zs) in gcps.iter().zip(z_buckets) {
        let sample_count = zs.len();
        let cloud_z = median_f64(&mut zs);
        let dz = cloud_z.and_then(|cz| {
            let d = cz - g.z;
            d.is_finite().then_some(d)
        });
        let within = dz.map(|d| d.abs() <= safe_tol);
        if let Some(d) = dz {
            matched_dzs.push(d);
            let ad = d.abs();
            if ad > max_abs_dz {
                max_abs_dz = ad;
            }
            if ad <= safe_tol {
                within_tol += 1;
            }
        }
        residuals.push(GcpResidual {
            id: g.id.clone(),
            easting: g.easting,
            northing: g.northing,
            gcp_z: g.z,
            desc: g.desc.clone(),
            cloud_z,
            dz,
            sample_count,
            within_tolerance: within,
        });
    }

    let summary = if matched_dzs.is_empty() {
        GcpSummary {
            class_mask,
            search_radius: safe_radius,
            ..GcpSummary::empty(gcps.len(), safe_tol)
        }
    } else {
        let n = matched_dzs.len() as f64;
        let mean_dz = matched_dzs.iter().sum::<f64>() / n;
        let std_dz = if matched_dzs.len() >= 2 {
            let sum_sq = matched_dzs
                .iter()
                .map(|d| {
                    let diff = d - mean_dz;
                    diff * diff
                })
                .sum::<f64>();
            (sum_sq / (n - 1.0)).sqrt()
        } else {
            0.0
        };
        let rmse_z = (matched_dzs.iter().map(|d| d * d).sum::<f64>() / n).sqrt();
        let nssda_95_z = NSSDA_Z_95_FACTOR * rmse_z;
        let fin = |v: f64| if v.is_finite() { v } else { 0.0 };
        GcpSummary {
            count: gcps.len(),
            matched: matched_dzs.len(),
            mean_dz: fin(mean_dz),
            std_dz: fin(std_dz),
            rmse_z: fin(rmse_z),
            nssda_95_z: fin(nssda_95_z),
            max_abs_dz: fin(max_abs_dz),
            tolerance: safe_tol,
            within_tolerance: within_tol,
            class_mask,
            search_radius: safe_radius,
        }
    };

    GcpReport {
        source_csv: None,
        order: GcpCoordOrder::Auto,
        search_radius: safe_radius,
        tolerance: safe_tol,
        summary,
        residuals,
        disclaimer: GCP_DISCLAIMER.into(),
    }
}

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CloudBounds, CloudPointGpu, CrsInfo};
    use glam::DVec3;
    use std::sync::Arc;

    fn make_flat_cloud(origin: DVec3, z_offset_world: f64, class_code: u8) -> PointCloud {
        let mut pts = Vec::new();
        for ix in 0..10 {
            for iy in 0..10 {
                let lx = ix as f32 * 0.5;
                let ly = iy as f32 * 0.5;
                let lz = z_offset_world as f32;
                pts.push(CloudPointGpu::new(
                    [lx, ly, lz],
                    0.5,
                    [200, 200, 200, 255],
                    class_code,
                ));
            }
        }
        PointCloud {
            source_path: None,
            input_sha256: None,
            name: "test-flat".into(),
            is_demo: false,
            origin_world: origin,
            bounds: CloudBounds {
                min_world: [origin.x, origin.y, origin.z + z_offset_world],
                max_world: [origin.x + 4.5, origin.y + 4.5, origin.z + z_offset_world],
                min_local: [0.0, 0.0, z_offset_world as f32],
                max_local: [4.5, 4.5, z_offset_world as f32],
            },
            crs: CrsInfo::default(),
            has_rgb: true,
            has_classifications: true,
            points: Arc::new(pts),
        }
    }

    #[test]
    fn parse_pnezd_penzd_and_header_auto_detect() {
        let pnezd = "GCP1,4500100.25,500200.50,612.345,Nail\nGCP2,4500110.0,500210.0,613.0\n";
        let pts = parse_gcp_csv_str(pnezd, GcpCoordOrder::Pnezd).unwrap();
        assert_eq!(pts.len(), 2);
        assert_eq!(pts[0].id, "GCP1");
        assert!((pts[0].northing - 4_500_100.25).abs() < 1e-9);
        assert!((pts[0].easting - 500_200.50).abs() < 1e-9);
        assert!((pts[0].z - 612.345).abs() < 1e-9);
        assert_eq!(pts[0].desc, "Nail");
        assert_eq!(pts[1].desc, "");

        let penzd = "GCP1,500200.50,4500100.25,612.345,\"Corner, North\"\n";
        let pts = parse_gcp_csv_str(penzd, GcpCoordOrder::Penzd).unwrap();
        assert!((pts[0].easting - 500_200.50).abs() < 1e-9);
        assert!((pts[0].northing - 4_500_100.25).abs() < 1e-9);
        assert_eq!(pts[0].desc, "Corner, North");

        let header_auto =
            "\u{feff}id,easting,northing,z,desc\n# comment\n\nCS-1,500001.0,4500002.0,100.5,Curb\n";
        let pts = parse_gcp_csv_str(header_auto, GcpCoordOrder::Auto).unwrap();
        assert_eq!(pts.len(), 1);
        assert_eq!(pts[0].id, "CS-1");
        assert!((pts[0].easting - 500_001.0).abs() < 1e-9);
        assert!((pts[0].northing - 4_500_002.0).abs() < 1e-9);
        assert!((pts[0].z - 100.5).abs() < 1e-9);
        assert_eq!(pts[0].desc, "Curb");
    }

    #[test]
    fn parse_rejects_empty_non_finite_and_bad_paths() {
        assert!(parse_gcp_csv_str("   \n# only comments\n", GcpCoordOrder::Auto).is_err());
        assert!(parse_gcp_csv_str("P1,NaN,500000.0,100.0\n", GcpCoordOrder::Pnezd).is_err());
        assert!(parse_gcp_csv_str("P1,4500000.0,inf,100.0\n", GcpCoordOrder::Pnezd).is_err());
        assert!(parse_gcp_csv_str("P1,1.0,2.0\n", GcpCoordOrder::Pnezd).is_err());

        assert!(validate_gcp_input_path(Path::new("")).is_err());
        assert!(validate_gcp_input_path(Path::new("/tmp/bad\nname.csv")).is_err());
        assert!(validate_gcp_input_path(Path::new("/tmp/gcps.json")).is_err());
        assert!(
            validate_gcp_output_path(Path::new("/tmp/out.txt"), "csv", GCP_ERR_CSV_EXT).is_err()
        );
        assert_eq!(
            validate_gcp_output_path(Path::new("/tmp/out_report"), "csv", GCP_ERR_CSV_EXT).unwrap(),
            PathBuf::from("/tmp/out_report.csv")
        );

        #[cfg(unix)]
        {
            let dir = std::env::temp_dir().join(format!("pcc_gcp_sym_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let target = dir.join("real.csv");
            let link = dir.join("link.csv");
            std::fs::write(&target, "P1,0,0,0\n").unwrap();
            std::os::unix::fs::symlink(&target, &link).unwrap();
            assert_eq!(
                validate_gcp_input_path(&link).unwrap_err().to_string(),
                format!("Invalid spatial data: {}", GCP_ERR_SYMLINK)
            );
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn known_plus_5cm_offset_yields_exact_vertical_stats_and_nssda() {
        let origin = DVec3::new(500_000.0, 4_500_000.0, 600.0);
        let cloud = make_flat_cloud(origin, 0.05, 2);
        let gcps = vec![
            GcpPoint {
                id: "C1".into(),
                easting: origin.x + 1.0,
                northing: origin.y + 1.0,
                z: origin.z,
                desc: "Control 1".into(),
            },
            GcpPoint {
                id: "C2".into(),
                easting: origin.x + 2.5,
                northing: origin.y + 2.5,
                z: origin.z,
                desc: "Control 2".into(),
            },
        ];

        let report = evaluate_gcps(&cloud, &gcps, 0.6, u32::MAX);
        assert_eq!(report.summary.count, 2);
        assert_eq!(report.summary.matched, 2);
        assert!((report.summary.mean_dz - 0.05).abs() < 1e-4);
        assert!(report.summary.std_dz.abs() < 1e-4);
        assert!((report.summary.rmse_z - 0.05).abs() < 1e-4);
        assert!((report.summary.nssda_95_z - 0.098).abs() < 1e-3);
        assert!((report.summary.max_abs_dz - 0.05).abs() < 1e-4);
        // f32(0.05) rounds up by ~7.45e-10, so strict 0.05 tolerance excludes it; 0.0501 includes both.
        let tol_report = evaluate_gcps_with_tolerance(&cloud, &gcps, 0.6, u32::MAX, 0.0501);
        assert_eq!(tol_report.summary.within_tolerance, 2);
        let strict_fail = evaluate_gcps_with_tolerance(&cloud, &gcps, 0.6, u32::MAX, 0.0499);
        assert_eq!(strict_fail.summary.within_tolerance, 0);

        // Class mask excluding class 2 yields 0 matched with zero NaN/Inf.
        let masked = evaluate_gcps(&cloud, &gcps, 0.6, 1u32 << 5);
        assert_eq!(masked.summary.matched, 0);
        assert!(masked.summary.mean_dz.is_finite());
        assert!(masked.summary.std_dz.is_finite());
        assert!(masked.summary.rmse_z.is_finite());
        assert!(masked.summary.nssda_95_z.is_finite());
        assert_eq!(masked.summary.mean_dz, 0.0);
        assert_eq!(masked.summary.rmse_z, 0.0);
    }

    #[test]
    fn empty_and_out_of_bounds_gcps_have_no_nan_and_export_atomically() {
        let origin = DVec3::new(100.0, 200.0, 50.0);
        let cloud = make_flat_cloud(origin, 0.0, 2);

        let empty = evaluate_gcps(&cloud, &[], 0.5, u32::MAX);
        assert_eq!(empty.summary.count, 0);
        assert_eq!(empty.summary.matched, 0);
        assert_eq!(empty.summary.nssda_95_z, 0.0);
        assert!(write_gcp_report_csv(&empty, Path::new("/tmp/pcc_empty_gcp.csv")).is_err());
        assert!(write_gcp_report_json(&empty, Path::new("/tmp/pcc_empty_gcp.json")).is_err());

        let far = vec![GcpPoint {
            id: "FAR".into(),
            easting: origin.x + 1000.0,
            northing: origin.y + 1000.0,
            z: origin.z,
            desc: "Outside".into(),
        }];
        let oob = evaluate_gcps(&cloud, &far, 0.5, u32::MAX);
        assert_eq!(oob.summary.count, 1);
        assert_eq!(oob.summary.matched, 0);
        assert!(oob.summary.std_dz.is_finite());
        assert!(oob.residuals[0].dz.is_none());

        let dir = std::env::temp_dir().join(format!("pcc_gcp_export_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let csv_out = write_gcp_report_csv(&oob, &dir.join("res_csv")).unwrap();
        let json_out = write_gcp_report_json(&oob, &dir.join("res_json")).unwrap();
        assert_eq!(csv_out.extension().and_then(|s| s.to_str()), Some("csv"));
        assert_eq!(json_out.extension().and_then(|s| s.to_str()), Some("json"));
        let csv_txt = std::fs::read_to_string(&csv_out).unwrap();
        assert!(csv_txt.starts_with("id,easting,northing,gcp_z,cloud_z,dz,sample_count,"));
        let json_val: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&json_out).unwrap()).unwrap();
        assert_eq!(json_val["summary"]["matched"], 0);
        assert_eq!(json_val["summary"]["class_mask"], u32::MAX);
        assert!((json_val["summary"]["search_radius"].as_f64().unwrap() - 0.5).abs() < 1e-9);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn validate_gcp_params_rejects_huge_radius() {
        assert!(validate_gcp_params(MIN_GCP_SEARCH_RADIUS, DEFAULT_GCP_TOLERANCE).is_ok());
        assert!(validate_gcp_params(MAX_GCP_SEARCH_RADIUS, DEFAULT_GCP_TOLERANCE).is_ok());
        assert!(validate_gcp_params(DEFAULT_GCP_SEARCH_RADIUS, DEFAULT_GCP_TOLERANCE).is_ok());
        for bad in [
            0.0,
            -1.0,
            MIN_GCP_SEARCH_RADIUS - 0.001,
            MAX_GCP_SEARCH_RADIUS + 0.001,
            1000.0,
            f64::NAN,
            f64::INFINITY,
        ] {
            let err = validate_gcp_params(bad, DEFAULT_GCP_TOLERANCE)
                .unwrap_err()
                .to_string();
            assert!(err.contains(GCP_ERR_INVALID_RADIUS), "bad={bad}: {err}");
        }
        // evaluate_gcps clamps/falls back invalid huge radius to DEFAULT_GCP_SEARCH_RADIUS.
        let origin = DVec3::new(0.0, 0.0, 0.0);
        let cloud = make_flat_cloud(origin, 0.0, 2);
        let r = evaluate_gcps(&cloud, &[], 10_000.0, 1u32 << 2);
        assert!((r.search_radius - DEFAULT_GCP_SEARCH_RADIUS).abs() < 1e-9);
        assert!((r.summary.search_radius - DEFAULT_GCP_SEARCH_RADIUS).abs() < 1e-9);
        assert_eq!(r.summary.class_mask, 1u32 << 2);
    }

    #[test]
    fn parse_header_conflicts_with_explicit_order() {
        let penzd_hdr = "id,easting,northing,z,desc\nCS1,500001.0,4500002.0,100.5,Curb\n";
        let err = parse_gcp_csv_str(penzd_hdr, GcpCoordOrder::Pnezd)
            .unwrap_err()
            .to_string();
        assert!(err.contains("conflict"), "unexpected error: {err}");
        assert!(parse_gcp_csv_str(penzd_hdr, GcpCoordOrder::Penzd).is_ok());
        assert!(parse_gcp_csv_str(penzd_hdr, GcpCoordOrder::Auto).is_ok());

        let pnezd_hdr = "id,northing,easting,z,desc\nCS1,4500002.0,500001.0,100.5,Curb\n";
        let err2 = parse_gcp_csv_str(pnezd_hdr, GcpCoordOrder::Penzd)
            .unwrap_err()
            .to_string();
        assert!(err2.contains("conflict"), "unexpected error: {err2}");
        assert!(parse_gcp_csv_str(pnezd_hdr, GcpCoordOrder::Pnezd).is_ok());
    }

    #[test]
    fn parse_whitespace_delimited_txt_pnezd() {
        let txt = "# Survey export\n1 4500100.25 500200.5 612.3 IP\n2   4500110.0   500210.0   613.25   \"Corner, Nail\"\n";
        let pts = parse_gcp_csv_str(txt, GcpCoordOrder::Pnezd).unwrap();
        assert_eq!(pts.len(), 2);
        assert_eq!(pts[0].id, "1");
        assert!((pts[0].northing - 4_500_100.25).abs() < 1e-9);
        assert!((pts[0].easting - 500_200.5).abs() < 1e-9);
        assert!((pts[0].z - 612.3).abs() < 1e-9);
        assert_eq!(pts[0].desc, "IP");
        assert_eq!(pts[1].id, "2");
        assert_eq!(pts[1].desc, "Corner, Nail");

        let auto_hdr = "id easting northing z desc\n3 500220.0 4500120.0 614.0 Hub\n";
        let pts = parse_gcp_csv_str(auto_hdr, GcpCoordOrder::Auto).unwrap();
        assert_eq!(pts.len(), 1);
        assert!((pts[0].easting - 500_220.0).abs() < 1e-9);
        assert!((pts[0].northing - 4_500_120.0).abs() < 1e-9);
    }

    #[test]
    fn std_dz_uses_sample_denominator() {
        let origin = DVec3::new(1000.0, 2000.0, 100.0);
        let cloud = make_flat_cloud(origin, 0.0, 2);
        let gcps = vec![
            GcpPoint {
                id: "A".into(),
                easting: origin.x + 1.0,
                northing: origin.y + 1.0,
                z: origin.z, // dz = 0.0
                desc: "Zero".into(),
            },
            GcpPoint {
                id: "B".into(),
                easting: origin.x + 2.0,
                northing: origin.y + 2.0,
                z: origin.z - 0.1, // dz = +0.1
                desc: "Plus10cm".into(),
            },
        ];
        let report = evaluate_gcps(&cloud, &gcps, 0.5, 1u32 << 2);
        assert_eq!(report.summary.matched, 2);
        assert!((report.summary.mean_dz - 0.05).abs() < 1e-9);
        let expected_sample_std = ((0.05_f64 * 0.05 + 0.05 * 0.05) / 1.0_f64).sqrt();
        assert!(
            (report.summary.std_dz - expected_sample_std).abs() < 1e-6,
            "expected sample std ~0.07071, got {}",
            report.summary.std_dz
        );
        assert_eq!(report.summary.class_mask, 1u32 << 2);
        assert!((report.summary.search_radius - 0.5).abs() < 1e-9);

        // Single matched point must yield std_dz == 0.0 (never NaN).
        let single = evaluate_gcps(&cloud, &gcps[..1], 0.5, u32::MAX);
        assert_eq!(single.summary.matched, 1);
        assert_eq!(single.summary.std_dz, 0.0);
        assert!(single.summary.std_dz.is_finite());
    }
}
