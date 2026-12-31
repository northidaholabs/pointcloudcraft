use crate::{CloudBounds, CloudPointGpu, PccError, PointCloud, Result};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub const ERR_APPEND_EMPTY_PATHS: &str =
    "Invalid params: 'paths' must be a non-empty array of file paths";
pub const ERR_APPEND_EMPTY_CLOUD: &str = "Cannot append empty point cloud";
pub const ERR_APPEND_EMPTY_PATH: &str = "Invalid tile path: path cannot be empty";
pub const ERR_APPEND_CONTROL_CHAR: &str = "Invalid tile path: control characters are not allowed";
pub const ERR_APPEND_SYMLINK: &str = "Refusing to append point cloud through a symlink";
pub const ERR_APPEND_NOT_FILE: &str = "Tile path is not a regular file";
pub const ERR_APPEND_UNSUPPORTED_EXT: &str =
    "Unsupported tile extension (expected .las, .laz, .ply, .tzf, .xyz, .txt, .csv, .asc, or .pts)";
pub const ERR_APPEND_NON_FINITE: &str =
    "Cannot append point cloud with non-finite coordinates or origin";
pub const ERR_APPEND_CRS_MISMATCH: &str = "Cannot append point cloud: CRS or linear units mismatch";
pub const ERR_DUPLICATE_TILE: &str = "Cannot append duplicate point cloud tile";

/// Metadata for a single source tile merged into a composite [`PointCloud`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TileRecord {
    pub id: usize,
    pub name: String,
    pub source_path: Option<PathBuf>,
    pub input_sha256: Option<String>,
    pub point_range: Range<usize>,
    pub bounds_local: ([f32; 3], [f32; 3]),
    pub visible: bool,
}

/// Serializable per-tile input provenance recorded in `receipt.json` when exporting
/// deliverables from a multi-tile composite cloud.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReceiptTileInput {
    pub name: String,
    pub input_sha256: Option<String>,
    pub point_count: usize,
}

/// Convert tracked [`TileRecord`] entries into receipt provenance entries.
pub fn receipt_tile_inputs(tiles: &[TileRecord]) -> Vec<ReceiptTileInput> {
    tiles
        .iter()
        .map(|t| ReceiptTileInput {
            name: t.name.clone(),
            input_sha256: t.input_sha256.clone(),
            point_count: t.point_range.len(),
        })
        .collect()
}

/// Return true when `path` has a supported point-cloud tile extension (case-insensitive).
pub fn supported_tile_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            ext.eq_ignore_ascii_case("las")
                || ext.eq_ignore_ascii_case("laz")
                || ext.eq_ignore_ascii_case("ply")
                || ext.eq_ignore_ascii_case("tzf")
                || crate::ascii_parse::is_ascii_cloud_path(path)
        })
}

/// Validate every external path before any file is decoded or composite state mutated.
pub fn validate_append_cloud_paths(paths: &[String]) -> Result<Vec<PathBuf>> {
    if paths.is_empty() {
        return Err(PccError::InvalidData(ERR_APPEND_EMPTY_PATHS.into()));
    }
    let mut validated = Vec::with_capacity(paths.len());
    for raw in paths {
        if raw.trim().is_empty() {
            return Err(PccError::InvalidData(ERR_APPEND_EMPTY_PATH.into()));
        }
        if raw.chars().any(|c| c.is_control()) {
            return Err(PccError::InvalidData(ERR_APPEND_CONTROL_CHAR.into()));
        }
        let path = PathBuf::from(raw);
        if !supported_tile_extension(&path) {
            return Err(PccError::InvalidData(ERR_APPEND_UNSUPPORTED_EXT.into()));
        }
        let meta = std::fs::symlink_metadata(&path).map_err(|e| {
            PccError::InvalidData(format!("Tile file missing or unreadable ({}): {}", raw, e))
        })?;
        if meta.file_type().is_symlink() {
            return Err(PccError::InvalidData(ERR_APPEND_SYMLINK.into()));
        }
        if !meta.is_file() {
            return Err(PccError::InvalidData(ERR_APPEND_NOT_FILE.into()));
        }
        validated.push(path);
    }
    Ok(validated)
}

/// Ensure the base cloud is represented as tile 0 when transitioning from a single cloud
/// to a tracked multi-tile composite.
pub fn ensure_first_tile_record(base: &PointCloud, tiles: &mut Vec<TileRecord>) {
    if tiles.is_empty() && !base.points.is_empty() {
        tiles.push(TileRecord {
            id: 0,
            name: base.name.clone(),
            source_path: base.source_path.clone(),
            input_sha256: base.input_sha256.clone(),
            point_range: 0..base.points.len(),
            bounds_local: (base.bounds.min_local, base.bounds.max_local),
            visible: true,
        });
    }
}

fn bounds_vec_finite(v: [f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

fn normalized_units(units: &str) -> String {
    units.trim().to_ascii_lowercase()
}

fn is_unknown_units(normalized: &str) -> bool {
    normalized.is_empty() || normalized == "unknown"
}

fn parse_epsg_code_after_tag(s: &str) -> Option<u32> {
    let trimmed = s.trim_start_matches(|c: char| {
        c.is_ascii_whitespace() || matches!(c, ':' | ',' | '"' | '\'')
    });
    let digit_len = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digit_len == 0 {
        return None;
    }
    trimmed
        .get(..digit_len)?
        .parse::<u32>()
        .ok()
        .filter(|&v| v > 0)
}

fn is_word_boundary(bytes: &[u8], pos: usize) -> bool {
    if pos == 0 {
        return true;
    }
    bytes
        .get(pos - 1)
        .is_none_or(|b| !b.is_ascii_alphanumeric() && *b != b'_')
}

fn extract_epsg_from_label(label: &str) -> Option<u32> {
    let lower = label.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut offset = 0;
    while let Some(rel) = lower.get(offset..).and_then(|s| s.find("epsg")) {
        let idx = offset + rel;
        let after = idx + 4;
        if is_word_boundary(bytes, idx) {
            if let Some(rest) = label.get(after..) {
                if let Some(next_char) = rest.chars().next() {
                    if matches!(next_char, ':' | ' ' | '\t' | ',' | '"' | '\'') {
                        if let Some(code) = parse_epsg_code_after_tag(rest) {
                            return Some(code);
                        }
                    }
                }
            }
        }
        offset = after;
    }
    None
}

fn extract_epsg_from_wkt(wkt: &str) -> Option<u32> {
    let bytes = wkt.as_bytes();
    let mut depth = 0usize;
    let mut in_quotes = false;
    let mut i = 0usize;
    let mut found: Option<u32> = None;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            in_quotes = !in_quotes;
            i += 1;
            continue;
        }
        if in_quotes {
            i += 1;
            continue;
        }
        if b == b'[' {
            depth += 1;
            i += 1;
            continue;
        }
        if b == b']' {
            depth = depth.saturating_sub(1);
            i += 1;
            continue;
        }
        if depth <= 1 && is_word_boundary(bytes, i) {
            let tail = wkt.get(i..).unwrap_or("");
            let prefix_len = if tail
                .get(..10)
                .is_some_and(|s| s.eq_ignore_ascii_case("authority["))
            {
                Some(10)
            } else if tail.get(..3).is_some_and(|s| s.eq_ignore_ascii_case("id[")) {
                Some(3)
            } else {
                None
            };
            if let Some(plen) = prefix_len {
                let inner_start = i + plen;
                if let Some(rel_end) = wkt.get(inner_start..).and_then(|s| s.find(']')) {
                    let inner = wkt.get(inner_start..inner_start + rel_end).unwrap_or("");
                    if let Some(code) = extract_epsg_from_label(inner) {
                        found = Some(code);
                    }
                }
                i += plen - 1;
                continue;
            }
        }
        i += 1;
    }

    found.or_else(|| {
        if !wkt.contains('[') {
            extract_epsg_from_label(wkt)
        } else {
            None
        }
    })
}

fn extract_crs_epsg(crs: &crate::CrsInfo) -> Option<u32> {
    extract_epsg_from_label(&crs.label)
        .or_else(|| crs.wkt.as_deref().and_then(extract_epsg_from_wkt))
}

pub(crate) fn validate_crs_compatible(
    base: &crate::CrsInfo,
    incoming: &crate::CrsInfo,
) -> Result<()> {
    let base_u = normalized_units(&base.units);
    let inc_u = normalized_units(&incoming.units);
    if !(is_unknown_units(&base_u) && is_unknown_units(&inc_u)) && base_u != inc_u {
        return Err(PccError::InvalidData(format!(
            "{} (base units '{}', incoming units '{}')",
            ERR_APPEND_CRS_MISMATCH,
            base.units.trim(),
            incoming.units.trim()
        )));
    }
    if let (Some(base_epsg), Some(inc_epsg)) = (extract_crs_epsg(base), extract_crs_epsg(incoming))
    {
        if base_epsg != inc_epsg {
            return Err(PccError::InvalidData(format!(
                "{} (base EPSG:{}, incoming EPSG:{})",
                ERR_APPEND_CRS_MISMATCH, base_epsg, inc_epsg
            )));
        }
    }
    Ok(())
}

fn canonical_path_for_compare(p: &Path) -> PathBuf {
    std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf())
}

fn check_duplicate_tile(
    base: &PointCloud,
    tiles: &[TileRecord],
    incoming: &PointCloud,
) -> Result<()> {
    let inc_sha = incoming
        .input_sha256
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let inc_path = incoming
        .source_path
        .as_deref()
        .map(canonical_path_for_compare);

    let matches_entry =
        |existing_sha: Option<&str>, existing_path: Option<&Path>| -> Option<String> {
            if let Some(sha) = inc_sha {
                if let Some(ex) = existing_sha.map(str::trim).filter(|s| !s.is_empty()) {
                    if ex.eq_ignore_ascii_case(sha) {
                        return Some(format!("{}: sha256 {}", ERR_DUPLICATE_TILE, sha));
                    }
                }
            }
            if let (Some(ip), Some(ep)) = (inc_path.as_deref(), existing_path) {
                if canonical_path_for_compare(ep) == ip {
                    return Some(format!("{}: path {}", ERR_DUPLICATE_TILE, ip.display()));
                }
            }
            None
        };

    if tiles.is_empty() {
        if let Some(msg) = matches_entry(base.input_sha256.as_deref(), base.source_path.as_deref())
        {
            return Err(PccError::InvalidData(msg));
        }
    } else {
        for t in tiles {
            if let Some(msg) = matches_entry(t.input_sha256.as_deref(), t.source_path.as_deref()) {
                return Err(PccError::InvalidData(msg));
            }
        }
    }
    Ok(())
}

/// Append `incoming` into `base`'s shared `f64` `origin_world` frame.
///
/// Every incoming point is reconstructed in `f64` as
/// `(incoming.origin_world + local_f64) - base.origin_world` before packing to `f32`,
/// keeping State Plane tiles sub-millimeter accurate across offsets.
/// When `base` is empty (no points/tiles) or synthetic demo (`base.is_demo && !incoming.is_demo`),
/// `base` is replaced cleanly with `incoming` instead of mixing real points into demo geometry.
/// Rejects empty, non-finite, CRS/unit-mismatched, or duplicate tiles without mutating `base` or `tiles`.
pub fn append_cloud_to_composite(
    base: &mut PointCloud,
    tiles: &mut Vec<TileRecord>,
    incoming: PointCloud,
) -> Result<TileRecord> {
    if incoming.points.is_empty() {
        return Err(PccError::InvalidData(ERR_APPEND_EMPTY_CLOUD.into()));
    }
    let replacing =
        (base.points.is_empty() && tiles.is_empty()) || (base.is_demo && !incoming.is_demo);
    if !incoming.origin_world.is_finite() || (!replacing && !base.origin_world.is_finite()) {
        return Err(PccError::InvalidData(ERR_APPEND_NON_FINITE.into()));
    }
    if !replacing && !base.is_demo {
        validate_crs_compatible(&base.crs, &incoming.crs)?;
    }
    if !replacing {
        check_duplicate_tile(base, tiles, &incoming)?;
    }

    if replacing {
        let mut tile_min = [f32::INFINITY; 3];
        let mut tile_max = [f32::NEG_INFINITY; 3];
        for p in incoming.points.iter() {
            if !p.pos[0].is_finite() || !p.pos[1].is_finite() || !p.pos[2].is_finite() {
                return Err(PccError::InvalidData(ERR_APPEND_NON_FINITE.into()));
            }
            for k in 0..3 {
                tile_min[k] = tile_min[k].min(p.pos[k]);
                tile_max[k] = tile_max[k].max(p.pos[k]);
            }
        }
        let n = incoming.points.len();
        let record = TileRecord {
            id: 0,
            name: incoming.name.clone(),
            source_path: incoming.source_path.clone(),
            input_sha256: incoming.input_sha256.clone(),
            point_range: 0..n,
            bounds_local: (tile_min, tile_max),
            visible: true,
        };
        *base = incoming;
        tiles.clear();
        tiles.push(record.clone());
        return Ok(record);
    }

    // Build and validate all re-centered points before mutating `base` or `tiles`.
    let mut recentered = Vec::with_capacity(incoming.points.len());
    let mut tile_min_local = [f32::INFINITY; 3];
    let mut tile_max_local = [f32::NEG_INFINITY; 3];
    let mut tile_min_world = [f64::INFINITY; 3];
    let mut tile_max_world = [f64::NEG_INFINITY; 3];

    for p in incoming.points.iter() {
        let local_f64 = DVec3::new(p.pos[0] as f64, p.pos[1] as f64, p.pos[2] as f64);
        if !local_f64.is_finite() {
            return Err(PccError::InvalidData(ERR_APPEND_NON_FINITE.into()));
        }
        let world_f64 = incoming.origin_world + local_f64;
        let shifted = world_f64 - base.origin_world;
        if !world_f64.is_finite() || !shifted.is_finite() {
            return Err(PccError::InvalidData(ERR_APPEND_NON_FINITE.into()));
        }
        let pos = [shifted.x as f32, shifted.y as f32, shifted.z as f32];
        if !pos[0].is_finite() || !pos[1].is_finite() || !pos[2].is_finite() {
            return Err(PccError::InvalidData(ERR_APPEND_NON_FINITE.into()));
        }
        for k in 0..3 {
            tile_min_local[k] = tile_min_local[k].min(pos[k]);
            tile_max_local[k] = tile_max_local[k].max(pos[k]);
            tile_min_world[k] = tile_min_world[k].min(world_f64[k]);
            tile_max_world[k] = tile_max_world[k].max(world_f64[k]);
        }
        recentered.push(CloudPointGpu {
            pos,
            rgba: p.rgba,
            packed_ic: p.packed_ic,
        });
    }

    let (inc_min_world, inc_max_world) = if bounds_vec_finite(incoming.bounds.min_world)
        && bounds_vec_finite(incoming.bounds.max_world)
    {
        (incoming.bounds.min_world, incoming.bounds.max_world)
    } else {
        (tile_min_world, tile_max_world)
    };

    ensure_first_tile_record(base, tiles);

    let start = base.points.len();
    let end = start + recentered.len();
    Arc::make_mut(&mut base.points).extend_from_slice(&recentered);

    let mut min_local = base.bounds.min_local;
    let mut max_local = base.bounds.max_local;
    let mut min_world = base.bounds.min_world;
    let mut max_world = base.bounds.max_world;
    for k in 0..3 {
        min_local[k] = min_local[k].min(tile_min_local[k]);
        max_local[k] = max_local[k].max(tile_max_local[k]);
        min_world[k] = min_world[k].min(inc_min_world[k]);
        max_world[k] = max_world[k].max(inc_max_world[k]);
    }
    base.bounds = CloudBounds {
        min_world,
        max_world,
        min_local,
        max_local,
    };
    base.has_rgb |= incoming.has_rgb;
    base.has_classifications |= incoming.has_classifications;
    base.is_demo = base.is_demo && incoming.is_demo;
    base.id = crate::next_cloud_id();

    let next_id = tiles.iter().map(|t| t.id).max().map_or(0, |m| m + 1);
    let record = TileRecord {
        id: next_id,
        name: incoming.name,
        source_path: incoming.source_path,
        input_sha256: incoming.input_sha256,
        point_range: start..end,
        bounds_local: (tile_min_local, tile_max_local),
        visible: true,
    };
    tiles.push(record.clone());
    Ok(record)
}

/// Atomically write `bytes` to `path` via a sibling temp file + rename so existing
/// deliverables are never truncated on error. Refuses symlink targets.
pub fn write_bytes_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    if let Ok(meta) = std::fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err(PccError::InvalidData(format!(
                "Refusing to overwrite symlink target: {}",
                path.display()
            )));
        }
        if meta.is_dir() {
            return Err(PccError::InvalidData(format!(
                "Destination path is a directory: {}",
                path.display()
            )));
        }
    }

    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    if !parent.as_os_str().is_empty() {
        std::fs::create_dir_all(parent)?;
    }

    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("pcc_out");
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{}.{}.{}.tmp", file_name, std::process::id(), seq));

    let write_res = (|| -> std::io::Result<()> {
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        f.write_all(bytes)?;
        f.flush()?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp_path, path)
    })();

    if let Err(e) = write_res {
        drop(std::fs::remove_file(&tmp_path));
        return Err(PccError::Io(e));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CrsInfo;

    fn make_tile(
        name: &str,
        origin: DVec3,
        local_pts: &[[f32; 3]],
        sha: Option<&str>,
        has_rgb: bool,
        has_cls: bool,
    ) -> PointCloud {
        let mut min_l = [f32::INFINITY; 3];
        let mut max_l = [f32::NEG_INFINITY; 3];
        let mut min_w = [f64::INFINITY; 3];
        let mut max_w = [f64::NEG_INFINITY; 3];
        let mut points = Vec::with_capacity(local_pts.len());
        for &pos in local_pts {
            for k in 0..3 {
                min_l[k] = min_l[k].min(pos[k]);
                max_l[k] = max_l[k].max(pos[k]);
                let w = origin[k] + pos[k] as f64;
                min_w[k] = min_w[k].min(w);
                max_w[k] = max_w[k].max(w);
            }
            let cls = if has_cls { 2 } else { 0 };
            let rgba = if has_rgb {
                [10, 200, 30, 255]
            } else {
                [128, 128, 128, 255]
            };
            points.push(CloudPointGpu::from_raw_intensity(pos, 1234, rgba, cls));
        }
        PointCloud {
            id: crate::next_cloud_id(),
            source_path: Some(PathBuf::from(format!("/tmp/{}.laz", name))),
            input_sha256: sha.map(str::to_string),
            name: name.to_string(),
            is_demo: false,
            origin_world: origin,
            bounds: CloudBounds {
                min_world: min_w,
                max_world: max_w,
                min_local: min_l,
                max_local: max_l,
            },
            crs: CrsInfo {
                label: "EPSG:26911".into(),
                units: "m".into(),
                wkt: None,
            },
            has_rgb,
            has_classifications: has_cls,
            points: Arc::new(points),
            registration: None,
            scalar_fields: Default::default(),
            active_scalar_field: None,
            opaque_extra_bytes: None,
            las_roundtrip: None,
        }
    }

    #[test]
    fn state_plane_tiles_merge_with_sub_millimeter_alignment() {
        let origin_a = DVec3::new(500_000.0, 4_500_000.0, 650.0);
        let origin_b = DVec3::new(500_200.0, 4_500_000.0, 650.5);

        let mut base = make_tile(
            "tile_a",
            origin_a,
            &[[0.0, 0.0, 0.0], [10.0, 5.0, 1.25]],
            Some("sha_a"),
            false,
            false,
        );
        let incoming = make_tile(
            "tile_b",
            origin_b,
            &[[0.0, 0.0, 0.0], [-20.0, 15.0, -0.5]],
            Some("sha_b"),
            true,
            true,
        );

        let prev_id = base.id;
        let mut tiles = Vec::new();
        let rec = append_cloud_to_composite(&mut base, &mut tiles, incoming).unwrap();
        assert_ne!(
            base.id, prev_id,
            "append must rotate cloud.id to invalidate downstream caches"
        );

        assert_eq!(tiles.len(), 2);
        assert_eq!(tiles[0].id, 0);
        assert_eq!(tiles[0].name, "tile_a");
        assert_eq!(tiles[0].input_sha256.as_deref(), Some("sha_a"));
        assert_eq!(tiles[0].point_range, 0..2);

        assert_eq!(rec.id, 1);
        assert_eq!(rec.name, "tile_b");
        assert_eq!(rec.input_sha256.as_deref(), Some("sha_b"));
        assert_eq!(rec.point_range, 2..4);
        assert!(rec.visible);

        assert!(base.has_rgb);
        assert!(base.has_classifications);
        assert_eq!(base.points.len(), 4);

        // Verify < 0.001 m alignment error on both tile_b points in base.origin_world frame.
        let p2 = base.points[2];
        let p3 = base.points[3];
        let w2 =
            base.origin_world + DVec3::new(p2.pos[0] as f64, p2.pos[1] as f64, p2.pos[2] as f64);
        let w3 =
            base.origin_world + DVec3::new(p3.pos[0] as f64, p3.pos[1] as f64, p3.pos[2] as f64);
        assert!(
            (w2 - origin_b).length() < 0.001,
            "w2 drift: {:?}",
            w2 - origin_b
        );
        let expected_w3 = origin_b + DVec3::new(-20.0, 15.0, -0.5);
        assert!(
            (w3 - expected_w3).length() < 0.001,
            "w3 drift: {:?}",
            w3 - expected_w3
        );
        // Raw intensity and classification preserved verbatim.
        assert_eq!(p2.raw_intensity(), 1234);
        assert_eq!(p2.classification(), 2);

        // Bounds expanded across both tiles.
        assert!((base.bounds.min_local[0] - 0.0).abs() < 1e-4);
        assert!((base.bounds.max_local[0] - 200.0).abs() < 1e-3);
        assert!((base.bounds.max_world[0] - 500_200.0).abs() < 1e-6);

        let inputs = receipt_tile_inputs(&tiles);
        assert_eq!(inputs.len(), 2);
        assert_eq!(inputs[0].point_count, 2);
        assert_eq!(inputs[1].point_count, 2);
    }

    #[test]
    fn empty_or_non_finite_incoming_cloud_does_not_mutate_base_or_tiles() {
        let origin = DVec3::new(500_000.0, 4_500_000.0, 100.0);
        let mut base = make_tile(
            "tile_a",
            origin,
            &[[1.0, 2.0, 3.0]],
            Some("sha_a"),
            false,
            false,
        );
        let mut tiles = Vec::new();

        let empty = make_tile("empty", origin, &[], None, true, true);
        let err = append_cloud_to_composite(&mut base, &mut tiles, empty).unwrap_err();
        assert!(err.to_string().contains(ERR_APPEND_EMPTY_CLOUD));
        assert_eq!(base.points.len(), 1);
        assert!(tiles.is_empty());
        assert!(!base.has_rgb);
        assert!(!base.has_classifications);

        let nan_cloud = make_tile("nan", origin, &[[1.0, f32::NAN, 3.0]], None, true, true);
        let err = append_cloud_to_composite(&mut base, &mut tiles, nan_cloud).unwrap_err();
        assert!(err.to_string().contains(ERR_APPEND_NON_FINITE));
        assert_eq!(base.points.len(), 1);
        assert!(tiles.is_empty());
    }

    #[test]
    fn validate_append_cloud_paths_rejects_invalid_inputs() {
        let err = validate_append_cloud_paths(&[]).unwrap_err();
        assert!(err.to_string().contains(ERR_APPEND_EMPTY_PATHS));

        let err = validate_append_cloud_paths(&["   ".into()]).unwrap_err();
        assert!(err.to_string().contains(ERR_APPEND_EMPTY_PATH));

        let err = validate_append_cloud_paths(&["/tmp/bad\nfile.laz".into()]).unwrap_err();
        assert!(err.to_string().contains(ERR_APPEND_CONTROL_CHAR));

        let err = validate_append_cloud_paths(&["/tmp/not_a_cloud.md".into()]).unwrap_err();
        assert!(err.to_string().contains(ERR_APPEND_UNSUPPORTED_EXT));

        let missing = std::env::temp_dir().join("pcc_definitely_missing_tile_12345.laz");
        let _ = std::fs::remove_file(&missing);
        assert!(validate_append_cloud_paths(&[missing.display().to_string()]).is_err());

        let dir = std::env::temp_dir().join(format!("pcc_tile_val_dir_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let dir_as_laz = dir.join("folder.laz");
        std::fs::create_dir_all(&dir_as_laz).unwrap();
        let err = validate_append_cloud_paths(&[dir_as_laz.display().to_string()]).unwrap_err();
        assert!(err.to_string().contains(ERR_APPEND_NOT_FILE));

        let valid = dir.join("ok.LAZ");
        std::fs::write(&valid, b"fake").unwrap();
        let got = validate_append_cloud_paths(&[valid.display().to_string()]).unwrap();
        assert_eq!(got, vec![valid.clone()]);

        #[cfg(unix)]
        {
            let link = dir.join("link.laz");
            std::os::unix::fs::symlink(&valid, &link).unwrap();
            let err = validate_append_cloud_paths(&[link.display().to_string()]).unwrap_err();
            assert!(err.to_string().contains(ERR_APPEND_SYMLINK));
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn demo_base_is_replaced_cleanly_by_first_real_tile() {
        let mut base = PointCloud::demo_corridor();
        assert!(base.is_demo);
        let demo_pts = base.points.len();
        let mut tiles = vec![TileRecord {
            id: 0,
            name: "stale_demo".into(),
            source_path: None,
            input_sha256: None,
            point_range: 0..demo_pts,
            bounds_local: ([0.0; 3], [1.0; 3]),
            visible: true,
        }];

        // Invalid incoming tile must NOT replace the demo cloud.
        let origin = DVec3::new(500_000.0, 4_500_000.0, 650.0);
        let bad = make_tile("bad", origin, &[[f32::NAN, 0.0, 0.0]], None, false, false);
        assert!(append_cloud_to_composite(&mut base, &mut tiles, bad).is_err());
        assert!(base.is_demo);
        assert_eq!(base.points.len(), demo_pts);
        assert_eq!(tiles.len(), 1);

        let real = make_tile(
            "real_a",
            origin,
            &[[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]],
            Some("sha_real_a"),
            true,
            false,
        );
        let rec = append_cloud_to_composite(&mut base, &mut tiles, real).unwrap();
        assert!(!base.is_demo);
        assert_eq!(base.name, "real_a");
        assert_eq!(base.points.len(), 2);
        assert_eq!(base.origin_world, origin);
        assert_eq!(tiles.len(), 1);
        assert_eq!(rec.id, 0);
        assert_eq!(rec.point_range, 0..2);
        assert_eq!(rec.input_sha256.as_deref(), Some("sha_real_a"));
    }

    #[test]
    fn write_bytes_atomic_writes_and_refuses_symlinks() {
        let dir = std::env::temp_dir().join(format!("pcc_atomic_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let target = dir.join("receipt.json");
        write_bytes_atomic(&target, b"first").unwrap();
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "first");
        write_bytes_atomic(&target, b"second").unwrap();
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "second");

        #[cfg(unix)]
        {
            let link = dir.join("sym.json");
            std::os::unix::fs::symlink(&target, &link).unwrap();
            assert!(write_bytes_atomic(&link, b"bad").is_err());
            assert_eq!(std::fs::read_to_string(&target).unwrap(), "second");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn append_rejects_crs_or_units_mismatch_without_mutation() {
        let origin = DVec3::new(500_000.0, 4_500_000.0, 100.0);
        let mut base = make_tile(
            "tile_a",
            origin,
            &[[0.0, 0.0, 0.0]],
            Some("sha_a"),
            false,
            false,
        );
        let mut tiles = Vec::new();

        // 1. Units mismatch ("m" vs "us-ft").
        let mut ft_tile = make_tile(
            "tile_ft",
            origin,
            &[[1.0, 0.0, 0.0]],
            Some("sha_ft"),
            true,
            true,
        );
        ft_tile.crs.units = "us-ft".into();
        let err = append_cloud_to_composite(&mut base, &mut tiles, ft_tile).unwrap_err();
        assert!(err.to_string().contains(ERR_APPEND_CRS_MISMATCH));
        assert_eq!(base.points.len(), 1);
        assert!(tiles.is_empty());
        assert!(!base.has_rgb);

        // 2. Known units ("m") vs "unknown" must also be rejected.
        let mut unk_tile = make_tile(
            "tile_unk",
            origin,
            &[[1.0, 0.0, 0.0]],
            Some("sha_unk"),
            false,
            false,
        );
        unk_tile.crs.units = "unknown".into();
        let err = append_cloud_to_composite(&mut base, &mut tiles, unk_tile).unwrap_err();
        assert!(err.to_string().contains(ERR_APPEND_CRS_MISMATCH));
        assert_eq!(base.points.len(), 1);
        assert!(tiles.is_empty());

        // 3. Differing explicit EPSG codes in label.
        let mut other_epsg = make_tile(
            "tile_epsg",
            origin,
            &[[1.0, 0.0, 0.0]],
            Some("sha_epsg"),
            false,
            false,
        );
        other_epsg.crs.label = "EPSG:26912".into();
        let err = append_cloud_to_composite(&mut base, &mut tiles, other_epsg).unwrap_err();
        assert!(err.to_string().contains(ERR_APPEND_CRS_MISMATCH));
        assert_eq!(base.points.len(), 1);
        assert!(tiles.is_empty());

        // 4. Differing explicit EPSG codes in WKT (ignoring inner unit/datum codes).
        let mut wkt_base = make_tile(
            "wkt_a",
            origin,
            &[[0.0, 0.0, 0.0]],
            Some("sha_wa"),
            false,
            false,
        );
        wkt_base.crs = CrsInfo {
            label: "NAD83 / UTM zone 11N".into(),
            units: "m".into(),
            wkt: Some(
                "PROJCS[\"NAD83 / UTM zone 11N\",GEOGCS[\"NAD83\",AUTHORITY[\"EPSG\",\"4269\"]],UNIT[\"metre\",1,AUTHORITY[\"EPSG\",\"9001\"]],AUTHORITY[\"EPSG\",\"26911\"]]"
                    .into(),
            ),
        };
        let mut wkt_other = make_tile(
            "wkt_b",
            origin,
            &[[2.0, 0.0, 0.0]],
            Some("sha_wb"),
            false,
            false,
        );
        wkt_other.crs = CrsInfo {
            label: "NAD83 / UTM zone 12N".into(),
            units: "M".into(),
            wkt: Some(
                "PROJCRS[\"NAD83 / UTM zone 12N\",LENGTHUNIT[\"metre\",1,ID[\"EPSG\",9001]],ID[\"EPSG\",26912]]"
                    .into(),
            ),
        };
        let mut wkt_tiles = Vec::new();
        let err = append_cloud_to_composite(&mut wkt_base, &mut wkt_tiles, wkt_other).unwrap_err();
        assert!(err.to_string().contains(ERR_APPEND_CRS_MISMATCH));
        assert_eq!(wkt_base.points.len(), 1);
        assert!(wkt_tiles.is_empty());

        // 5. Case-insensitive matching units + matching EPSG succeeds.
        let mut same_wkt = make_tile(
            "wkt_ok",
            origin,
            &[[2.0, 0.0, 0.0]],
            Some("sha_wok"),
            false,
            false,
        );
        same_wkt.crs = CrsInfo {
            label: "EPSG:26911".into(),
            units: "M".into(),
            wkt: None,
        };
        append_cloud_to_composite(&mut wkt_base, &mut wkt_tiles, same_wkt).unwrap();
        assert_eq!(wkt_base.points.len(), 2);
        assert_eq!(wkt_tiles.len(), 2);

        // 6. Both "unknown"/"" units are ignored and allowed to merge.
        let mut unk_a = make_tile(
            "unk_a",
            origin,
            &[[0.0, 0.0, 0.0]],
            Some("sha_ua"),
            false,
            false,
        );
        unk_a.crs = CrsInfo {
            label: "Unknown".into(),
            units: "unknown".into(),
            wkt: None,
        };
        let mut unk_b = make_tile(
            "unk_b",
            origin,
            &[[1.0, 0.0, 0.0]],
            Some("sha_ub"),
            false,
            false,
        );
        unk_b.crs = CrsInfo {
            label: "Unknown".into(),
            units: "".into(),
            wkt: None,
        };
        let mut unk_tiles = Vec::new();
        append_cloud_to_composite(&mut unk_a, &mut unk_tiles, unk_b).unwrap();
        assert_eq!(unk_a.points.len(), 2);
        assert_eq!(unk_tiles.len(), 2);
    }

    #[test]
    fn append_rejects_duplicate_tile_sha() {
        let origin = DVec3::new(500_000.0, 4_500_000.0, 100.0);
        let mut base = make_tile(
            "tile_a",
            origin,
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            Some("deadbeef"),
            false,
            false,
        );
        let mut tiles = Vec::new();

        // Duplicate SHA against base (even before `tiles` has tile 0 materialized).
        let dup_base_sha = make_tile(
            "tile_copy",
            origin,
            &[[5.0, 0.0, 0.0]],
            Some("DEADBEEF"),
            true,
            true,
        );
        let err = append_cloud_to_composite(&mut base, &mut tiles, dup_base_sha).unwrap_err();
        assert!(err.to_string().contains(ERR_DUPLICATE_TILE));
        assert_eq!(base.points.len(), 2);
        assert!(tiles.is_empty());

        // Distinct second tile appends cleanly.
        let tile_b = make_tile(
            "tile_b",
            origin,
            &[[2.0, 0.0, 0.0]],
            Some("cafebabe"),
            false,
            false,
        );
        append_cloud_to_composite(&mut base, &mut tiles, tile_b).unwrap();
        assert_eq!(base.points.len(), 3);
        assert_eq!(tiles.len(), 2);

        // Duplicate SHA against already-appended tile record.
        let dup_second_sha = make_tile(
            "tile_b_copy",
            origin,
            &[[3.0, 0.0, 0.0]],
            Some("cafebabe"),
            false,
            false,
        );
        let err = append_cloud_to_composite(&mut base, &mut tiles, dup_second_sha).unwrap_err();
        assert!(err.to_string().contains(ERR_DUPLICATE_TILE));
        assert_eq!(base.points.len(), 3);
        assert_eq!(tiles.len(), 2);

        // Duplicate canonical source_path even with empty sha256.
        let dir = std::env::temp_dir().join(format!("pcc_dup_path_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let real_path = dir.join("tile_c.laz");
        std::fs::write(&real_path, b"stub").unwrap();
        let mut tile_c = make_tile("tile_c", origin, &[[4.0, 0.0, 0.0]], Some(""), false, false);
        tile_c.source_path = Some(real_path.clone());
        append_cloud_to_composite(&mut base, &mut tiles, tile_c).unwrap();
        assert_eq!(base.points.len(), 4);
        assert_eq!(tiles.len(), 3);

        let mut dup_path = make_tile(
            "tile_c_again",
            origin,
            &[[5.0, 0.0, 0.0]],
            Some(""),
            false,
            false,
        );
        dup_path.source_path = Some(dir.join(".").join("tile_c.laz"));
        let err = append_cloud_to_composite(&mut base, &mut tiles, dup_path).unwrap_err();
        assert!(err.to_string().contains(ERR_DUPLICATE_TILE));
        assert_eq!(base.points.len(), 4);
        assert_eq!(tiles.len(), 3);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
