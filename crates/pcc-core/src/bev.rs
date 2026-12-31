//! Pure-Rust 10 cm Bird's-Eye View (BEV) scene adapters for LAS/LAZ files and [`PointCloud`].
//!
//! Core BEV voxelization, ground estimation, channel building, tile partitioning, and
//! [`FEATURE_SPEC_HASH`] live in the canonical [`pcc_features`] crate and are re-exported here.

use crate::{PccError, PointCloud, Result};

pub use pcc_features::{
    build_channels, build_channels_with_intensity_mask, build_tiles, cell_index,
    compute_feature_spec_hash, feature_spec_descriptor, meters_per_linear_unit, scale_intensity,
    BevColumns, BevPoint, BevScene, BevTile, TileEntry, BANDS, BASE_CHANNELS, BITS, BLOCK,
    BLOCK_DROP_REACH, CELL, FEATURE_SPEC_HASH, GROUND_BELOW_REACH, GROUND_REACH,
    INTENSITY_MASK_CHANNELS, LOW_SHARE, MARGIN, MIN_BLOCK_COLS, OWN_REACH, PHYS_CHANNELS,
    RGB_CHANNELS, STRIDE, TILE, VOXEL_LOW_REACH,
};

/// Build a 10 cm `BevScene` matching `corridor/scene.py`.
pub fn build_bev_scene(points: &[BevPoint], include_rgb: bool) -> Result<BevScene> {
    Ok(pcc_features::build_bev_scene(points, include_rgb)?)
}

/// Build a `BevScene` directly from a `.las`/`.laz` file using exact raw f64 coordinates,
/// raw scanner intensity, and raw RGB (matching `corridor/points.py` + `corridor/scene.py`).
/// Automatically converts US Survey Feet / International Feet headers into meters.
pub fn build_bev_scene_from_las_path(
    path: &std::path::Path,
    include_rgb: bool,
) -> Result<BevScene> {
    build_bev_scene_from_las_path_inner(path, include_rgb, None)
}

/// Build a `BevScene` from a `.las`/`.laz` file using an explicit `meters_per_unit` scale factor.
pub fn build_bev_scene_from_las_path_scaled(
    path: &std::path::Path,
    include_rgb: bool,
    meters_per_unit: f64,
) -> Result<BevScene> {
    build_bev_scene_from_las_path_inner(path, include_rgb, Some(meters_per_unit))
}

fn build_bev_scene_from_las_path_inner(
    path: &std::path::Path,
    include_rgb: bool,
    explicit_scale: Option<f64>,
) -> Result<BevScene> {
    let mut reader = las::Reader::from_path(path)?;
    let header = reader.header();
    let scale = match explicit_scale {
        Some(s) if s.is_finite() && s > 0.0 => s,
        Some(s) => {
            return Err(PccError::InvalidData(format!(
                "Invalid meters_per_unit scale: {s}"
            )));
        }
        None => {
            let crs = crate::cloud::extract_crs_from_header(header);
            meters_per_linear_unit(&crs.units)
        }
    };
    let has_color = include_rgb && header.point_format().has_color;
    let count_hint = (header.number_of_points() as usize).min(2_000_000);
    struct RawLasPt {
        x: f64,
        y: f64,
        z: f64,
        intensity: f64,
        rgb: Option<[u16; 3]>,
    }
    let mut raw_pts: Vec<RawLasPt> = Vec::with_capacity(count_hint);
    let mut max_rgb: u16 = 0;

    for pt_res in reader.points() {
        let pt = pt_res?;
        let rgb = if has_color {
            pt.color.map(|c| {
                max_rgb = max_rgb.max(c.red).max(c.green).max(c.blue);
                [c.red, c.green, c.blue]
            })
        } else {
            None
        };
        raw_pts.push(RawLasPt {
            x: pt.x * scale,
            y: pt.y * scale,
            z: pt.z * scale,
            intensity: pt.intensity as f64,
            rgb,
        });
    }

    let rgb_denom = if max_rgb > 255 { 65535.0f32 } else { 255.0f32 };
    let any_rgb = has_color && max_rgb > 0;
    let pts: Vec<BevPoint> = raw_pts
        .into_iter()
        .map(|p| BevPoint {
            x: p.x,
            y: p.y,
            z: p.z,
            intensity: p.intensity,
            rgb: if any_rgb {
                p.rgb.map(|[r, g, b]| {
                    [
                        r as f32 / rgb_denom,
                        g as f32 / rgb_denom,
                        b as f32 / rgb_denom,
                    ]
                })
            } else {
                None
            },
        })
        .collect();
    build_bev_scene(&pts, any_rgb)
}

/// Build a `BevScene` directly from a loaded `PointCloud`, scaling non-metric CRS units
/// (e.g. US Survey Feet / International Feet) into the 10 cm metric BEV grid.
pub fn build_bev_scene_from_cloud(cloud: &PointCloud) -> Result<BevScene> {
    if cloud.points.is_empty() {
        return Err(PccError::InvalidData("Point cloud has no points".into()));
    }
    let scale = meters_per_linear_unit(&cloud.crs.units);
    let o = cloud.origin_world;
    let has_rgb = cloud.has_rgb;
    let pts: Vec<BevPoint> = cloud
        .points
        .iter()
        .map(|p| BevPoint {
            x: (o.x + p.pos[0] as f64) * scale,
            y: (o.y + p.pos[1] as f64) * scale,
            z: (o.z + p.pos[2] as f64) * scale,
            intensity: p.raw_intensity() as f64,
            rgb: if has_rgb {
                Some([
                    p.rgba[0] as f32 / 255.0,
                    p.rgba[1] as f32 / 255.0,
                    p.rgba[2] as f32 / 255.0,
                ])
            } else {
                None
            },
        })
        .collect();
    build_bev_scene(&pts, has_rgb)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn us_survey_feet_cloud_and_las_match_metric_bev_grid_dimensions() {
        use crate::{CloudBounds, CloudPointGpu, CrsInfo};
        use glam::DVec3;
        use std::sync::Arc;

        let m_per_us_ft = meters_per_linear_unit("us-ft");
        let us_ft_per_m = 1.0 / m_per_us_ft;
        let state_plane_origin = DVec3::new(2_415_200.0, 1_842_600.0, 2_150.0);

        let nx = 100usize;
        let ny = 80usize;
        let mut metric_pts = Vec::with_capacity(nx * ny);
        let mut us_ft_gpu = Vec::with_capacity(nx * ny);

        for ix in 0..nx {
            for iy in 0..ny {
                let lx_m = ix as f64 * 0.10 + 0.05;
                let ly_m = iy as f64 * 0.10 + 0.05;
                let lz_m = 0.0;
                metric_pts.push(CloudPointGpu::new(
                    [lx_m as f32, ly_m as f32, lz_m as f32],
                    0.5,
                    [128, 128, 128, 255],
                    1,
                ));
                us_ft_gpu.push(CloudPointGpu::new(
                    [
                        (lx_m * us_ft_per_m) as f32,
                        (ly_m * us_ft_per_m) as f32,
                        (lz_m * us_ft_per_m) as f32,
                    ],
                    0.5,
                    [128, 128, 128, 255],
                    1,
                ));
            }
        }

        let make_cloud = |origin: DVec3, units: &str, pts: Vec<CloudPointGpu>| PointCloud {
            id: crate::next_cloud_id(),
            source_path: None,
            input_sha256: None,
            name: format!("synth_{units}"),
            is_demo: false,
            origin_world: origin,
            bounds: CloudBounds {
                min_world: [origin.x, origin.y, origin.z],
                max_world: [origin.x + 10.0, origin.y + 8.0, origin.z + 1.0],
                min_local: [0.0, 0.0, 0.0],
                max_local: [10.0, 8.0, 1.0],
            },
            crs: CrsInfo {
                label: if units == "us-ft" {
                    "EPSG:2243".into()
                } else {
                    "Metric".into()
                },
                units: units.into(),
                wkt: None,
            },
            has_rgb: false,
            has_classifications: false,
            points: Arc::new(pts),
            registration: None,
            scalar_fields: Default::default(),
            active_scalar_field: None,
            opaque_extra_bytes: None,
            las_roundtrip: None,
        };

        let metric_cloud = make_cloud(DVec3::new(500_000.0, 4_900_000.0, 650.0), "m", metric_pts);
        let us_ft_cloud = make_cloud(state_plane_origin, "us-ft", us_ft_gpu);

        let scene_m = build_bev_scene_from_cloud(&metric_cloud).expect("metric bev");
        let scene_ft = build_bev_scene_from_cloud(&us_ft_cloud).expect("us-ft bev");

        let dims = |s: &BevScene| {
            let min_x = s.columns.ix.iter().copied().min().unwrap_or(0);
            let max_x = s.columns.ix.iter().copied().max().unwrap_or(0);
            let min_y = s.columns.iy.iter().copied().min().unwrap_or(0);
            let max_y = s.columns.iy.iter().copied().max().unwrap_or(0);
            ((max_x - min_x + 1) as usize, (max_y - min_y + 1) as usize)
        };

        assert_eq!(dims(&scene_m), (nx, ny));
        assert_eq!(dims(&scene_ft), dims(&scene_m));
        assert_eq!(scene_ft.columns.ix.len(), scene_m.columns.ix.len());

        // Also verify LAS path auto-detects EPSG:2243 US Survey Feet from GeoKeyDirectoryTag.
        let las_path =
            std::env::temp_dir().join(format!("pcc_bev_usft_{}.las", std::process::id()));
        let mut builder = las::Builder::from((1, 2));
        builder.point_format = las::point::Format::new(0).expect("fmt 0");
        builder.transforms = las::Vector {
            x: las::Transform {
                scale: 0.001,
                offset: state_plane_origin.x,
            },
            y: las::Transform {
                scale: 0.001,
                offset: state_plane_origin.y,
            },
            z: las::Transform {
                scale: 0.001,
                offset: state_plane_origin.z,
            },
        };
        let shorts: [u16; 12] = [1, 1, 0, 2, 3072, 0, 1, 2243, 3076, 0, 1, 9003];
        let mut vlr_data = Vec::with_capacity(shorts.len() * 2);
        for s in shorts {
            vlr_data.extend_from_slice(&s.to_le_bytes());
        }
        builder.vlrs.push(las::Vlr {
            user_id: "LASF_Projection".into(),
            record_id: 34735,
            description: "GeoKeyDirectoryTag".into(),
            data: vlr_data,
        });
        let header = builder.into_header().expect("header");
        {
            let mut writer = las::Writer::from_path(&las_path, header).expect("writer");
            for ix in 0..nx {
                for iy in 0..ny {
                    let pt = las::Point {
                        x: state_plane_origin.x + (ix as f64 * 0.10 + 0.05) * us_ft_per_m,
                        y: state_plane_origin.y + (iy as f64 * 0.10 + 0.05) * us_ft_per_m,
                        z: state_plane_origin.z,
                        intensity: 100,
                        ..Default::default()
                    };
                    writer.write_point(pt).expect("write pt");
                }
            }
            writer.close().expect("close");
        }
        let scene_las = build_bev_scene_from_las_path(&las_path, false).expect("las bev");
        let _ = std::fs::remove_file(&las_path);
        assert_eq!(dims(&scene_las), (nx, ny));
        assert_eq!(scene_las.columns.ix.len(), nx * ny);
    }
}
