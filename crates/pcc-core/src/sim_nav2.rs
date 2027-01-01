//! Pure-Rust **ROS 2 / Nav2** 2D occupancy-grid generator (`map.pgm` + `map.yaml`).
//!
//! Slices points relative to bare-earth elevation (from an optional `BareEarthSurface` or
//! floor elevation) across `[z_min, z_max]`, ignoring overhead beams/ceilings above `z_max`
//! and configured noise classes (`7, 18` by default).

use crate::landxml_read::SurfaceGridSampler;
use crate::{sha256_file, write_file_atomic, BareEarthSurface, PccError, PointCloud, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Occupancy values matching ROS 2 / Nav2 `trinary` mode with `negate: 0`.
pub const NAV2_OCCUPIED: u8 = 0;
pub const NAV2_UNKNOWN: u8 = 205;
pub const NAV2_FREE: u8 = 254;

/// Parameters controlling Nav2 occupancy-grid generation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Nav2SliceOptions {
    pub z_min: f64,
    pub z_max: f64,
    pub resolution: f64,
    pub floor_z: Vec<f64>,
    pub exclude_classes: Vec<u8>,
}

impl Default for Nav2SliceOptions {
    fn default() -> Self {
        Self {
            z_min: 0.15,
            z_max: 2.0,
            resolution: 0.05,
            floor_z: Vec::new(),
            exclude_classes: vec![7, 18],
        }
    }
}

/// Generated Nav2 map pair (`.pgm` + `.yaml`) and provenance metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Nav2MapArtifact {
    pub floor_index: Option<usize>,
    pub floor_z_world: Option<f64>,
    pub pgm_path: PathBuf,
    pub pgm_sha256: String,
    pub yaml_path: PathBuf,
    pub yaml_sha256: String,
    pub width: usize,
    pub height: usize,
    pub resolution: f64,
    pub origin_world: [f64; 3],
    pub occupied_cells: usize,
    pub free_cells: usize,
    pub unknown_cells: usize,
}

const MAX_NAV2_CELLS: usize = 16_000_000;

/// Generate one (`map.pgm` + `map.yaml`) or multi-floor (`map_floor_<N>.*`) Nav2 occupancy grids.
pub fn generate_nav2_maps(
    cloud: &PointCloud,
    surface: Option<&BareEarthSurface>,
    out_dir: &Path,
    opts: &Nav2SliceOptions,
) -> Result<Vec<Nav2MapArtifact>> {
    if cloud.points.is_empty() {
        return Err(PccError::InvalidData(
            "Cannot build Nav2 occupancy grid from an empty point cloud".into(),
        ));
    }
    if !opts.resolution.is_finite() || opts.resolution <= 0.0 {
        return Err(PccError::InvalidData(
            "Nav2 resolution must be finite and > 0".into(),
        ));
    }
    if !opts.z_min.is_finite() || !opts.z_max.is_finite() || opts.z_max <= opts.z_min {
        return Err(PccError::InvalidData(
            "Nav2 slice bounds must satisfy finite z_max > z_min".into(),
        ));
    }
    std::fs::create_dir_all(out_dir)?;

    let min_x = cloud.bounds.min_local[0] as f64;
    let max_x = cloud.bounds.max_local[0] as f64;
    let min_y = cloud.bounds.min_local[1] as f64;
    let max_y = cloud.bounds.max_local[1] as f64;
    let res = opts.resolution;
    let width = ((max_x - min_x) / res).floor().max(0.0) as usize + 1;
    let height = ((max_y - min_y) / res).floor().max(0.0) as usize + 1;
    let total_cells = width.saturating_mul(height);
    if total_cells > MAX_NAV2_CELLS {
        return Err(PccError::InvalidData(format!(
            "Nav2 grid {}x{} ({} cells) exceeds safety cap {}",
            width, height, total_cells, MAX_NAV2_CELLS
        )));
    }

    let sampler = surface.map(SurfaceGridSampler::new);
    let default_ground_z = cloud.bounds.min_local[2] as f64;
    let origin_x_world = cloud.origin_world.x + min_x;
    let origin_y_world = cloud.origin_world.y + min_y;

    let slices: Vec<(Option<usize>, Option<f64>, Option<f64>)> = if opts.floor_z.is_empty() {
        vec![(None, None, None)]
    } else {
        let min_wz = cloud.bounds.min_world[2];
        let max_wz = cloud.bounds.max_world[2];
        opts.floor_z
            .iter()
            .enumerate()
            .map(|(i, &fz)| {
                let is_world = fz >= min_wz - 50.0 && fz <= max_wz + 50.0;
                let world_z = if is_world {
                    fz
                } else {
                    cloud.origin_world.z + fz
                };
                let local_z = world_z - cloud.origin_world.z;
                (Some(i), Some(world_z), Some(local_z))
            })
            .collect()
    };

    let mut artifacts = Vec::with_capacity(slices.len());
    for (floor_idx, floor_world_z, floor_local_z) in slices {
        let mut grid = vec![NAV2_UNKNOWN; total_cells];
        for pt in cloud.points.iter() {
            if opts.exclude_classes.contains(&pt.classification()) {
                continue;
            }
            let px = pt.pos[0] as f64;
            let py = pt.pos[1] as f64;
            let pz = pt.pos[2] as f64;
            let ground_z = match floor_local_z {
                Some(flz) => flz,
                None => sampler
                    .as_ref()
                    .and_then(|s| s.sample_z(cloud.origin_world.x + px, cloud.origin_world.y + py))
                    .map(|wz| wz - cloud.origin_world.z)
                    .unwrap_or(default_ground_z),
            };
            let rel_z = pz - ground_z;
            if rel_z < -0.5 || rel_z > opts.z_max {
                continue;
            }
            let col =
                (((px - min_x) / res).floor() as isize).clamp(0, (width - 1) as isize) as usize;
            let row_south =
                (((py - min_y) / res).floor() as isize).clamp(0, (height - 1) as isize) as usize;
            // PGM row 0 is the north (max Y) edge.
            let row_pgm = (height - 1) - row_south;
            let idx = row_pgm * width + col;
            if rel_z >= opts.z_min {
                grid[idx] = NAV2_OCCUPIED;
            } else if grid[idx] == NAV2_UNKNOWN {
                grid[idx] = NAV2_FREE;
            }
        }

        let (mut occ, mut free, mut unk) = (0usize, 0usize, 0usize);
        for &v in &grid {
            match v {
                NAV2_OCCUPIED => occ += 1,
                NAV2_FREE => free += 1,
                _ => unk += 1,
            }
        }

        let stem = match floor_idx {
            Some(i) => format!("map_floor_{i}"),
            None => "map".to_string(),
        };
        let pgm_name = format!("{stem}.pgm");
        let yaml_name = format!("{stem}.yaml");
        let pgm_path = out_dir.join(&pgm_name);
        let yaml_path = out_dir.join(&yaml_name);

        let mut pgm_bytes = format!("P5\n{width} {height}\n255\n").into_bytes();
        pgm_bytes.extend_from_slice(&grid);
        write_file_atomic(&pgm_path, &pgm_bytes)?;

        let yaml = format!(
            "image: {pgm_name}\n\
             mode: trinary\n\
             resolution: {res:.6}\n\
             origin: [{origin_x_world:.6}, {origin_y_world:.6}, 0.0]\n\
             negate: 0\n\
             occupied_thresh: 0.65\n\
             free_thresh: 0.196\n"
        );
        write_file_atomic(&yaml_path, yaml.as_bytes())?;

        artifacts.push(Nav2MapArtifact {
            floor_index: floor_idx,
            floor_z_world: floor_world_z,
            pgm_sha256: sha256_file(&pgm_path)?,
            yaml_sha256: sha256_file(&yaml_path)?,
            pgm_path,
            yaml_path,
            width,
            height,
            resolution: res,
            origin_world: [origin_x_world, origin_y_world, 0.0],
            occupied_cells: occ,
            free_cells: free,
            unknown_cells: unk,
        });
    }
    Ok(artifacts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CloudBounds, CloudPointGpu, CrsInfo};
    use glam::DVec3;
    use std::sync::Arc;

    fn make_cloud(pts: Vec<CloudPointGpu>, origin: DVec3) -> PointCloud {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for p in &pts {
            for k in 0..3 {
                lo[k] = lo[k].min(p.pos[k]);
                hi[k] = hi[k].max(p.pos[k]);
            }
        }
        PointCloud {
            id: 1,
            source_path: None,
            input_sha256: None,
            name: "nav2_test".into(),
            is_demo: false,
            origin_world: origin,
            bounds: CloudBounds {
                min_world: [
                    origin.x + lo[0] as f64,
                    origin.y + lo[1] as f64,
                    origin.z + lo[2] as f64,
                ],
                max_world: [
                    origin.x + hi[0] as f64,
                    origin.y + hi[1] as f64,
                    origin.z + hi[2] as f64,
                ],
                min_local: lo,
                max_local: hi,
            },
            crs: CrsInfo::default(),
            has_rgb: false,
            has_classifications: true,
            points: Arc::from(pts),
            registration: None,
            scalar_fields: Default::default(),
            active_scalar_field: None,
            opaque_extra_bytes: None,
            las_roundtrip: None,
        }
    }

    fn read_pgm_pixels(path: &Path) -> (usize, usize, Vec<u8>) {
        let bytes = std::fs::read(path).unwrap();
        let mut nl = 0usize;
        let mut hdr_end = 0usize;
        for (i, &b) in bytes.iter().enumerate() {
            if b == b'\n' {
                nl += 1;
                if nl == 3 {
                    hdr_end = i + 1;
                    break;
                }
            }
        }
        let hdr = std::str::from_utf8(&bytes[..hdr_end]).unwrap();
        let dims: Vec<usize> = hdr
            .lines()
            .nth(1)
            .unwrap()
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        (dims[0], dims[1], bytes[hdr_end..].to_vec())
    }

    #[test]
    fn nav2_marks_floor_free_column_occupied_ignores_overhead_and_slices_floors() {
        let origin = DVec3::new(100.0, 200.0, 10.0);
        let pts = vec![
            // Bare floor across 0..2 x 0..2
            CloudPointGpu::new([0.25, 0.25, 0.0], 0.5, [255; 4], 2),
            CloudPointGpu::new([1.25, 0.25, 0.0], 0.5, [255; 4], 2),
            CloudPointGpu::new([1.75, 1.75, 0.0], 0.5, [255; 4], 2),
            // Column obstacle at (1.25, 0.25) inside [0.15, 2.0]
            CloudPointGpu::new([1.25, 0.25, 1.0], 0.5, [255; 4], 1),
            // Overhead beam at (0.25, 0.25) ABOVE z_max (should be ignored -> stays free!)
            CloudPointGpu::new([0.25, 0.25, 2.8], 0.5, [255; 4], 1),
            // Noise point (class 7) at (1.75, 1.75) inside [0.15, 2.0] (excluded!)
            CloudPointGpu::new([1.75, 1.75, 1.0], 0.5, [255; 4], 7),
            // Second floor slab at z = 4.0
            CloudPointGpu::new([0.25, 0.25, 4.0], 0.5, [255; 4], 2),
            CloudPointGpu::new([1.75, 1.75, 4.0], 0.5, [255; 4], 2),
            CloudPointGpu::new([1.75, 1.75, 5.0], 0.5, [255; 4], 1),
        ];
        let cloud = make_cloud(pts, origin);
        let dir = std::env::temp_dir().join(format!("pcc_nav2_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        // Single floor slice
        let single = generate_nav2_maps(
            &cloud,
            None,
            &dir,
            &Nav2SliceOptions {
                resolution: 0.5,
                z_min: 0.15,
                z_max: 2.0,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].occupied_cells, 1);
        assert_eq!(single[0].free_cells, 2);
        let (w, h, pix) = read_pgm_pixels(&single[0].pgm_path);
        assert_eq!(w, 4);
        assert_eq!(h, 4);
        // Column at col=2, row_south=0 -> row_pgm=3
        assert_eq!(pix[3 * w + 2], NAV2_OCCUPIED);
        // Overhead beam cell at col=0, row_south=0 -> row_pgm=3 stays FREE
        assert_eq!(pix[3 * w], NAV2_FREE);
        // Noise cell at col=3, row_south=3 -> row_pgm=0 stays FREE
        assert_eq!(pix[3], NAV2_FREE);
        let yaml = std::fs::read_to_string(&single[0].yaml_path).unwrap();
        assert!(yaml.contains("resolution: 0.500000"));
        assert!(yaml.contains("origin: [100.250000, 200.250000, 0.0]"));

        // Multi-floor slices
        let multi = generate_nav2_maps(
            &cloud,
            None,
            &dir,
            &Nav2SliceOptions {
                resolution: 0.5,
                z_min: 0.15,
                z_max: 2.0,
                floor_z: vec![10.0, 14.0],
                exclude_classes: vec![7, 18],
            },
        )
        .unwrap();
        assert_eq!(multi.len(), 2);
        assert!(multi[0].pgm_path.ends_with("map_floor_0.pgm"));
        assert!(multi[1].pgm_path.ends_with("map_floor_1.pgm"));
        assert_eq!(multi[0].occupied_cells, 1);
        assert_eq!(multi[1].occupied_cells, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
