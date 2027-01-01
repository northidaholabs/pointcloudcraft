//! Streamed ASCII / XYZ text point cloud reader with f64 origin shift.

use crate::ascii_parse::{
    comma_delimiter_looks_like_decimal_comma, detect_decimal_comma, detect_delimiter,
    guess_ascii_columns, is_ascii_cloud_path, is_comment_or_empty, line_looks_numeric,
    looks_like_pts_count_line, parse_ascii_f64, split_ascii_line, AsciiDelimiter, AsciiMapping,
    AsciiPeek,
};
use crate::qa::sha256_file_cancellable;
use crate::{
    next_cloud_id, CloudBounds, CloudPointGpu, CrsInfo, LoadStreamEvent, PccError, PointCloud,
    Result,
};
use glam::DVec3;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;

pub use crate::ascii_parse::{
    is_ascii_cloud_path as ascii_path, AsciiColumnRole, AsciiDelimiter as Delimiter,
    AsciiMapping as Mapping, AsciiPeek as Peek,
};

const STREAM_CHUNK_POINTS: usize = 250_000;
const MAX_ASCII_POINTS: u64 = 100_000_000;
const CANCEL_CHECK_INTERVAL: usize = 16_384;
const PREVIEW_ROWS: usize = 8;
const DEFAULT_RGBA: [u8; 4] = [180, 185, 195, 255];

pub const ASCII_DEFAULT_CRS_LABEL: &str = "Local / Unknown CRS";

/// Load an ASCII cloud using auto-guessed columns.
pub fn load_ascii_path(path: &Path, cancel: &AtomicBool) -> Result<PointCloud> {
    let peek = peek_ascii_cloud(path)?;
    load_ascii_path_with_mapping(path, &peek.mapping, cancel)
}

/// Stream an ASCII cloud using auto-guessed columns.
pub fn stream_from_ascii_path(path: &Path, cancel: &AtomicBool, tx: &Sender<LoadStreamEvent>) {
    match peek_ascii_cloud(path) {
        Ok(peek) => stream_from_ascii_path_with_mapping(path, &peek.mapping, cancel, tx),
        Err(err) => {
            let _ = tx.send(LoadStreamEvent::Error(err));
        }
    }
}

/// Inspect the first lines of an ASCII cloud and auto-guess delimiter and columns.
pub fn peek_ascii_cloud(path: &Path) -> Result<AsciiPeek> {
    peek_ascii_cloud_with_delimiter(path, None)
}

/// Peek using an optional delimiter override from the mapping dialog.
pub fn peek_ascii_cloud_with_delimiter(
    path: &Path,
    delimiter_override: Option<AsciiDelimiter>,
) -> Result<AsciiPeek> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut skip_lines = 0usize;
    let mut pts_declared_count = None;
    let mut header_names = Vec::new();
    let mut preview_rows = Vec::new();
    let mut delimiter = AsciiDelimiter::Whitespace;
    let mut decimal_comma = false;
    let mut saw_data = false;
    let mut has_header = false;
    let mut column_count = 0usize;
    let is_pts = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("pts"));

    for (idx, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        if is_comment_or_empty(&line) {
            if !saw_data && header_names.is_empty() {
                skip_lines = idx + 1;
            }
            continue;
        }
        if !saw_data && header_names.is_empty() && pts_declared_count.is_none() {
            delimiter = delimiter_override.unwrap_or_else(|| detect_delimiter(&line));
            let tokens = split_ascii_line(&line, delimiter);
            if is_pts {
                if let Some(count) = looks_like_pts_count_line(&tokens) {
                    pts_declared_count = Some(count);
                    skip_lines = idx + 1;
                    continue;
                }
            }
            decimal_comma = detect_decimal_comma(&line, delimiter);
            if delimiter == AsciiDelimiter::Comma && comma_delimiter_looks_like_decimal_comma(&line)
            {
                return Err(PccError::InvalidData(
                    crate::ascii_parse::ERR_COMMA_DECIMAL_WITH_COMMA_DELIMITER.into(),
                ));
            }
            if !decimal_comma && !line_looks_numeric(&tokens, false) {
                has_header = true;
                header_names = tokens;
                column_count = header_names.len();
                skip_lines = idx + 1;
                continue;
            }
            column_count = tokens.len();
            preview_rows.push(tokens);
            saw_data = true;
            skip_lines = idx;
            continue;
        }
        if is_comment_or_empty(&line) {
            continue;
        }
        if !decimal_comma {
            decimal_comma = detect_decimal_comma(&line, delimiter);
        }
        let tokens = split_ascii_line(&line, delimiter);
        if tokens.len() > column_count {
            column_count = tokens.len();
        }
        preview_rows.push(tokens);
        if preview_rows.len() >= PREVIEW_ROWS {
            break;
        }
    }

    if preview_rows.is_empty() {
        return Err(PccError::InvalidData(
            "ASCII file contains no numeric point rows".into(),
        ));
    }
    if column_count < 3 {
        return Err(PccError::InvalidData(
            "ASCII file must contain at least X, Y, and Z columns".into(),
        ));
    }
    let columns = guess_ascii_columns(&header_names, &preview_rows, column_count);
    let mapping = AsciiMapping {
        delimiter,
        skip_lines,
        has_header,
        decimal_comma,
        columns,
    };
    mapping.validate()?;
    Ok(AsciiPeek {
        mapping,
        header_names,
        preview_rows,
        column_count,
        pts_declared_count,
    })
}

pub fn load_ascii_path_with_mapping(
    path: &Path,
    mapping: &AsciiMapping,
    cancel: &AtomicBool,
) -> Result<PointCloud> {
    let (cloud, _) = load_ascii_path_with_mapping_and_warnings(path, mapping, cancel)?;
    Ok(cloud)
}

/// Load an ASCII cloud with explicit column mapping and surface any scalar-import warnings
/// (dropping misaligned or unreadable scalar columns rather than failing a valid XYZ load).
pub fn load_ascii_path_with_mapping_and_warnings(
    path: &Path,
    mapping: &AsciiMapping,
    cancel: &AtomicBool,
) -> Result<(PointCloud, Vec<String>)> {
    mapping.validate()?;
    let (tx, rx) = std::sync::mpsc::channel();
    stream_from_ascii_path_with_mapping(path, mapping, cancel, &tx);
    drop(tx);
    let mut header = None;
    let mut points = Vec::new();
    let mut finished = None;
    while let Ok(ev) = rx.recv() {
        match ev {
            LoadStreamEvent::Header {
                source_path,
                name,
                origin_world,
                bounds,
                crs,
                ..
            } => {
                header = Some((source_path, name, origin_world, bounds, crs));
            }
            LoadStreamEvent::Chunk { points: chunk, .. } => points.extend(chunk),
            LoadStreamEvent::Finished {
                input_sha256,
                bounds,
                has_rgb,
                has_classifications,
            } => {
                finished = Some((input_sha256, bounds, has_rgb, has_classifications));
            }
            LoadStreamEvent::Error(err) => return Err(err),
        }
    }
    let Some((source_path, name, origin_world, _, crs)) = header else {
        return Err(PccError::InvalidData(
            "ASCII load produced no header".into(),
        ));
    };
    let Some((input_sha256, bounds, has_rgb, has_classifications)) = finished else {
        return Err(PccError::InvalidData(
            "ASCII load produced no points".into(),
        ));
    };
    let mut warnings = Vec::new();
    let scalar_fields = if mapping.has_header {
        match crate::load_ascii_scalar_fields_with_mapping(&source_path, Some(mapping), true) {
            Ok((fields, sf_warnings)) => {
                warnings.extend(sf_warnings);
                if fields.values().all(|f| f.values.len() == points.len()) {
                    fields
                } else {
                    warnings.push(format!(
                        "ascii_scalar_fields_dropped: row count mismatch vs {} loaded points",
                        points.len()
                    ));
                    Default::default()
                }
            }
            Err(err) => {
                warnings.push(format!("ascii_scalar_fields_dropped: {err}"));
                Default::default()
            }
        }
    } else {
        Default::default()
    };
    let cloud = PointCloud {
        id: next_cloud_id(),
        source_path: Some(source_path),
        input_sha256: Some(input_sha256),
        name,
        is_demo: false,
        origin_world,
        bounds,
        crs,
        has_rgb,
        has_classifications,
        points: Arc::new(points),
        registration: None,
        scalar_fields,
        active_scalar_field: None,
        opaque_extra_bytes: None,
        las_roundtrip: None,
    };
    Ok((cloud, warnings))
}

pub fn stream_from_ascii_path_with_mapping(
    path: &Path,
    mapping: &AsciiMapping,
    cancel: &AtomicBool,
    tx: &Sender<LoadStreamEvent>,
) {
    let result = stream_ascii_inner(path, mapping, cancel, tx);
    if let Err(err) = result {
        if !cancel.load(Ordering::Relaxed) {
            let _ = tx.send(LoadStreamEvent::Error(err));
        }
    }
}

struct ScanStats {
    count: u64,
    min_w: [f64; 3],
    max_w: [f64; 3],
    max_intensity: f64,
    max_rgb: f64,
    any_rgb: bool,
    any_class: bool,
}

impl ScanStats {
    fn new() -> Self {
        Self {
            count: 0,
            min_w: [f64::INFINITY; 3],
            max_w: [f64::NEG_INFINITY; 3],
            max_intensity: 0.0,
            max_rgb: 0.0,
            any_rgb: false,
            any_class: false,
        }
    }
}

pub(crate) struct ParsedRow {
    xyz: [f64; 3],
    rgb: Option<[f64; 3]>,
    intensity: Option<f64>,
    classification: Option<u8>,
}

fn stream_ascii_inner(
    path: &Path,
    mapping: &AsciiMapping,
    cancel: &AtomicBool,
    tx: &Sender<LoadStreamEvent>,
) -> Result<()> {
    mapping.validate()?;
    if mapping.decimal_comma && mapping.delimiter == AsciiDelimiter::Comma {
        return Err(PccError::InvalidData(
            crate::ascii_parse::ERR_COMMA_DECIMAL_WITH_COMMA_DELIMITER.into(),
        ));
    }
    let meta_before = std::fs::metadata(path)?;
    if !meta_before.is_file() {
        return Err(PccError::InvalidData(format!(
            "Path is not a regular file: {}",
            path.display()
        )));
    }
    let file_len = meta_before.len();
    let mtime_before = meta_before.modified().ok();
    if cancel.load(Ordering::Relaxed) {
        return Err(PccError::Cancelled("ASCII load cancelled".into()));
    }

    let stats = scan_ascii_bounds(path, mapping, cancel)?;
    if stats.count == 0 {
        return Err(PccError::InvalidData(
            "ASCII file contains 0 valid points".into(),
        ));
    }
    if stats.count > MAX_ASCII_POINTS {
        return Err(PccError::InvalidData(format!(
            "ASCII file has too many points: {}",
            stats.count
        )));
    }
    let origin = DVec3::new(
        (stats.min_w[0] + stats.max_w[0]) * 0.5,
        (stats.min_w[1] + stats.max_w[1]) * 0.5,
        stats.min_w[2],
    );
    let bounds = bounds_from_minmax(stats.min_w, stats.max_w, origin);
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("cloud.xyz")
        .to_string();
    let crs = CrsInfo {
        label: ASCII_DEFAULT_CRS_LABEL.to_string(),
        units: "unknown".to_string(),
        wkt: None,
    };
    tx.send(LoadStreamEvent::Header {
        source_path: path.to_path_buf(),
        name,
        expected_points: stats.count,
        origin_world: origin,
        bounds: bounds.clone(),
        crs,
        copc_node_count: None,
    })
    .map_err(|_| PccError::Cancelled("ASCII stream receiver closed".into()))?;

    let rgb_scale = color_scale(stats.max_rgb);
    let intensity_scale = intensity_to_u16_scale(stats.max_intensity);
    let mut chunk = Vec::with_capacity(STREAM_CHUNK_POINTS);
    let mut line_no = 0usize;
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(64 * 1024, file);
    for line_res in reader.lines() {
        line_no += 1;
        if line_no <= mapping.skip_lines {
            continue;
        }
        if line_no.is_multiple_of(CANCEL_CHECK_INTERVAL) && cancel.load(Ordering::Relaxed) {
            return Err(PccError::Cancelled("ASCII load cancelled".into()));
        }
        let line = line_res?;
        if is_comment_or_empty(&line) {
            continue;
        }
        let row = parse_mapped_row(&line, mapping, line_no)?;
        chunk.push(pack_row(&row, origin, rgb_scale, intensity_scale));
        if chunk.len() >= STREAM_CHUNK_POINTS {
            let points = std::mem::replace(&mut chunk, Vec::with_capacity(STREAM_CHUNK_POINTS));
            tx.send(LoadStreamEvent::Chunk {
                points,
                has_rgb: stats.any_rgb,
                has_classifications: stats.any_class,
            })
            .map_err(|_| PccError::Cancelled("ASCII stream receiver closed".into()))?;
        }
    }
    if !chunk.is_empty() {
        tx.send(LoadStreamEvent::Chunk {
            points: chunk,
            has_rgb: stats.any_rgb,
            has_classifications: stats.any_class,
        })
        .map_err(|_| PccError::Cancelled("ASCII stream receiver closed".into()))?;
    }

    let input_sha256 = sha256_file_cancellable(path, cancel)?;
    let meta_after = std::fs::metadata(path)?;
    if meta_after.len() != file_len || meta_after.modified().ok() != mtime_before {
        return Err(PccError::InvalidData(
            "Source ASCII file changed on disk during load".into(),
        ));
    }
    tx.send(LoadStreamEvent::Finished {
        input_sha256,
        bounds,
        has_rgb: stats.any_rgb,
        has_classifications: stats.any_class,
    })
    .map_err(|_| PccError::Cancelled("ASCII stream receiver closed".into()))?;
    Ok(())
}

fn scan_ascii_bounds(
    path: &Path,
    mapping: &AsciiMapping,
    cancel: &AtomicBool,
) -> Result<ScanStats> {
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(64 * 1024, file);
    let mut stats = ScanStats::new();
    let mut line_no = 0usize;
    for line_res in reader.lines() {
        line_no += 1;
        if line_no <= mapping.skip_lines {
            continue;
        }
        if line_no.is_multiple_of(CANCEL_CHECK_INTERVAL) && cancel.load(Ordering::Relaxed) {
            return Err(PccError::Cancelled("ASCII load cancelled".into()));
        }
        let line = line_res?;
        if is_comment_or_empty(&line) {
            continue;
        }
        let row = parse_mapped_row(&line, mapping, line_no)?;
        stats.count += 1;
        for i in 0..3 {
            stats.min_w[i] = stats.min_w[i].min(row.xyz[i]);
            stats.max_w[i] = stats.max_w[i].max(row.xyz[i]);
        }
        if let Some(rgb) = row.rgb {
            stats.any_rgb = true;
            stats.max_rgb = stats.max_rgb.max(rgb[0]).max(rgb[1]).max(rgb[2]);
        }
        if let Some(intensity) = row.intensity {
            stats.max_intensity = stats.max_intensity.max(intensity);
        }
        if row.classification.is_some_and(|c| c >= 2) {
            stats.any_class = true;
        }
    }
    Ok(stats)
}

pub(crate) fn parse_mapped_row(
    line: &str,
    mapping: &AsciiMapping,
    line_no: usize,
) -> Result<ParsedRow> {
    let tokens = split_ascii_line(line, mapping.delimiter);
    let needed = mapping
        .columns
        .iter()
        .enumerate()
        .filter(|(_, role)| **role != crate::ascii_parse::AsciiColumnRole::Ignore)
        .map(|(i, _)| i)
        .max()
        .unwrap_or(2);
    if tokens.len() <= needed {
        return Err(PccError::InvalidData(format!(
            "Malformed ASCII line {line_no}: too few columns"
        )));
    }
    let mut xyz = [0.0; 3];
    let mut rgb = [None; 3];
    let mut intensity = None;
    let mut classification = None;
    for (idx, role) in mapping.columns.iter().enumerate() {
        if *role == crate::ascii_parse::AsciiColumnRole::Ignore {
            continue;
        }
        let Some(token) = tokens.get(idx) else {
            return Err(PccError::InvalidData(format!(
                "Malformed ASCII line {line_no}: missing column {}",
                idx + 1
            )));
        };
        let value = parse_ascii_f64(token, mapping.decimal_comma).map_err(|err| {
            PccError::InvalidData(format!("Malformed ASCII line {line_no}: {err}"))
        })?;
        match role {
            crate::ascii_parse::AsciiColumnRole::X => xyz[0] = value,
            crate::ascii_parse::AsciiColumnRole::Y => xyz[1] = value,
            crate::ascii_parse::AsciiColumnRole::Z => xyz[2] = value,
            crate::ascii_parse::AsciiColumnRole::Red => rgb[0] = Some(value),
            crate::ascii_parse::AsciiColumnRole::Green => rgb[1] = Some(value),
            crate::ascii_parse::AsciiColumnRole::Blue => rgb[2] = Some(value),
            crate::ascii_parse::AsciiColumnRole::Intensity => intensity = Some(value),
            crate::ascii_parse::AsciiColumnRole::Classification => {
                classification = Some(value.round().clamp(0.0, 255.0) as u8);
            }
            crate::ascii_parse::AsciiColumnRole::Ignore => {}
        }
    }
    if !xyz.iter().all(|v| v.is_finite()) {
        return Err(PccError::InvalidData(format!(
            "Non-finite ASCII coordinate at line {line_no}"
        )));
    }
    let rgb = match rgb {
        [Some(r), Some(g), Some(b)] => Some([r, g, b]),
        _ => None,
    };
    Ok(ParsedRow {
        xyz,
        rgb,
        intensity,
        classification,
    })
}

fn color_scale(max_rgb: f64) -> f64 {
    if max_rgb <= 1.0 {
        255.0
    } else if max_rgb <= 255.0 {
        1.0
    } else {
        1.0 / 257.0
    }
}

fn intensity_to_u16_scale(max_intensity: f64) -> f64 {
    if max_intensity <= 0.0 {
        1.0
    } else if max_intensity <= 1.0 {
        65535.0
    } else if max_intensity <= 255.0 {
        257.0
    } else if max_intensity <= 65535.0 {
        1.0
    } else {
        65535.0 / max_intensity
    }
}

fn pack_row(row: &ParsedRow, origin: DVec3, rgb_scale: f64, intensity_scale: f64) -> CloudPointGpu {
    let rgba = match row.rgb {
        Some([r, g, b]) => [
            (r * rgb_scale).round().clamp(0.0, 255.0) as u8,
            (g * rgb_scale).round().clamp(0.0, 255.0) as u8,
            (b * rgb_scale).round().clamp(0.0, 255.0) as u8,
            255,
        ],
        None => DEFAULT_RGBA,
    };
    let intensity = row
        .intensity
        .map(|v| (v * intensity_scale).round().clamp(0.0, 65535.0) as u16)
        .unwrap_or(0);
    let classification = row.classification.unwrap_or(1);
    CloudPointGpu::from_raw_intensity(
        [
            (row.xyz[0] - origin.x) as f32,
            (row.xyz[1] - origin.y) as f32,
            (row.xyz[2] - origin.z) as f32,
        ],
        intensity,
        rgba,
        classification,
    )
}

fn bounds_from_minmax(min_w: [f64; 3], max_w: [f64; 3], origin: DVec3) -> CloudBounds {
    CloudBounds {
        min_world: min_w,
        max_world: max_w,
        min_local: [
            (min_w[0] - origin.x) as f32,
            (min_w[1] - origin.y) as f32,
            (min_w[2] - origin.z) as f32,
        ],
        max_local: [
            (max_w[0] - origin.x) as f32,
            (max_w[1] - origin.y) as f32,
            (max_w[2] - origin.z) as f32,
        ],
    }
}

fn last_mapping_path() -> Option<PathBuf> {
    if let Ok(override_path) = std::env::var("PCC_ASCII_MAPPING_PATH") {
        let trimmed = override_path.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
            let trimmed = local_app_data.trim();
            if !trimmed.is_empty() {
                return Some(
                    PathBuf::from(trimmed)
                        .join("pointcloudcraft")
                        .join("ascii_mapping.json"),
                );
            }
        }
        None
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return Some(
                    PathBuf::from(trimmed)
                        .join("Library")
                        .join("Application Support")
                        .join("pointcloudcraft")
                        .join("ascii_mapping.json"),
                );
            }
        }
        None
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            let trimmed = xdg.trim();
            if !trimmed.is_empty() {
                return Some(
                    PathBuf::from(trimmed)
                        .join("pointcloudcraft")
                        .join("ascii_mapping.json"),
                );
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return Some(
                    PathBuf::from(trimmed)
                        .join(".local")
                        .join("share")
                        .join("pointcloudcraft")
                        .join("ascii_mapping.json"),
                );
            }
        }
        None
    }
}

pub fn load_last_ascii_mapping() -> Option<AsciiMapping> {
    let path = last_mapping_path()?;
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

pub fn save_last_ascii_mapping(mapping: &AsciiMapping) -> Result<()> {
    let Some(path) = last_mapping_path() else {
        return Ok(());
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(mapping)?;
    std::fs::write(path, json)?;
    Ok(())
}

/// Re-export path helper so UI and tests can share one extension check.
pub fn ascii_cloud_path(path: &Path) -> bool {
    is_ascii_cloud_path(path)
}
