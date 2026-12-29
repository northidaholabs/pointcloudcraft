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
    "Unsupported tile extension (expected .las, .laz, .ply, or .tzf)";
pub const ERR_APPEND_NON_FINITE: &str =
    "Cannot append point cloud with non-finite coordinates or origin";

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

/// Append `incoming` into `base`'s shared `f64` `origin_world` frame.
///
/// Every incoming point is reconstructed in `f64` as
/// `(incoming.origin_world + local_f64) - base.origin_world` before packing to `f32`,
/// keeping State Plane tiles sub-millimeter accurate across offsets.
/// When `base` is empty (no points/tiles) or synthetic demo (`base.is_demo && !incoming.is_demo`),
/// `base` is replaced cleanly with `incoming` instead of mixing real points into demo geometry.
/// Rejects empty or non-finite clouds without mutating `base` or `tiles`.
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

        let mut tiles = Vec::new();
        let rec = append_cloud_to_composite(&mut base, &mut tiles, incoming).unwrap();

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

        let err = validate_append_cloud_paths(&["/tmp/not_a_cloud.txt".into()]).unwrap_err();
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
}
