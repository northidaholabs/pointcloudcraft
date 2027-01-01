//! Pure-Rust GeoTIFF raster product generator: DSM, DTM, CHM, Hillshade, Ortho RGB, and Ortho Intensity.

use crate::geotiff::{
    parse_epsg_from_crs, write_geotiff_f32, write_geotiff_gray_u8, write_geotiff_rgb_u8,
    write_tfw_worldfile, GEOTIFF_NODATA_F32,
};
use crate::{
    receipt_path_for_export, write_export_receipt_with_meta, ExportReceiptMeta, PccError,
    PointCloud, QaQueue, Result,
};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::Path;

pub const MAX_RASTER_PIXELS: usize = 16_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RasterProduct {
    Dsm,
    Dtm,
    Chm,
    Hillshade,
    OrthoRgb,
    OrthoIntensity,
}

impl RasterProduct {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dsm => "dsm",
            Self::Dtm => "dtm",
            Self::Chm => "chm",
            Self::Hillshade => "hillshade",
            Self::OrthoRgb => "ortho_rgb",
            Self::OrthoIntensity => "ortho_intensity",
        }
    }

    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "dsm" => Some(Self::Dsm),
            "dtm" => Some(Self::Dtm),
            "chm" => Some(Self::Chm),
            "hillshade" | "hs" => Some(Self::Hillshade),
            "ortho_rgb" | "rgb" | "ortho" => Some(Self::OrthoRgb),
            "ortho_intensity" | "intensity" => Some(Self::OrthoIntensity),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RasterParams {
    pub product: RasterProduct,
    pub cell_size: f64,
    pub class_mask: u32,
    pub deflate: bool,
    pub hillshade_azimuth_deg: f64,
    pub hillshade_altitude_deg: f64,
    pub hillshade_z_factor: f64,
    pub fill_dtm_gaps: bool,
}

impl Default for RasterParams {
    fn default() -> Self {
        Self {
            product: RasterProduct::Dsm,
            cell_size: 0.5,
            class_mask: u32::MAX,
            deflate: true,
            hillshade_azimuth_deg: 315.0,
            hillshade_altitude_deg: 45.0,
            hillshade_z_factor: 1.0,
            fill_dtm_gaps: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RasterSummary {
    pub product: String,
    pub width: u32,
    pub height: u32,
    pub cell_size: f64,
    pub bounds_world: [f64; 4],
    pub valid_pixels: usize,
    pub nodata_pixels: usize,
    pub min_val: f64,
    pub max_val: f64,
    pub epsg_code: Option<u16>,
    pub tif_path: String,
    pub tfw_path: String,
    pub receipt_path: String,
    pub output_sha256: String,
}

fn fill_nodata_bfs(grid: &mut [f32], width: usize, height: usize) {
    let mut visited: Vec<bool> = grid
        .iter()
        .map(|&v| v != GEOTIFF_NODATA_F32 && v.is_finite())
        .collect();
    let mut q = VecDeque::new();
    for y in 0..height {
        for x in 0..width {
            if visited[y * width + x] {
                q.push_back((x, y));
            }
        }
    }
    let dirs: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    while let Some((x, y)) = q.pop_front() {
        let val = grid[y * width + x];
        for (dx, dy) in dirs {
            let nx = x as isize + dx;
            let ny = y as isize + dy;
            if nx < 0 || ny < 0 || nx >= width as isize || ny >= height as isize {
                continue;
            }
            let ni = ny as usize * width + nx as usize;
            if !visited[ni] {
                visited[ni] = true;
                grid[ni] = val;
                q.push_back((nx as usize, ny as usize));
            }
        }
    }
}

fn compute_hillshade(dsm: &[f32], width: usize, height: usize, params: &RasterParams) -> Vec<u8> {
    let az = (360.0 - params.hillshade_azimuth_deg + 90.0).to_radians();
    let alt = params.hillshade_altitude_deg.to_radians();
    let zenith = std::f64::consts::FRAC_PI_2 - alt;
    let cs = params.cell_size;
    let zf = params.hillshade_z_factor;
    let mut out = vec![0u8; width * height];

    for y in 0..height {
        for x in 0..width {
            let c = dsm[y * width + x];
            if c == GEOTIFF_NODATA_F32 || !c.is_finite() {
                continue;
            }
            let get = |gx: usize, gy: usize| -> f64 {
                let v = dsm[gy * width + gx];
                if v == GEOTIFF_NODATA_F32 || !v.is_finite() {
                    c as f64
                } else {
                    v as f64
                }
            };
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(width - 1);
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(height - 1);
            let dzdx = (get(xp, y) - get(xm, y)) / ((xp - xm).max(1) as f64 * cs);
            let dzdy = (get(x, ym) - get(x, yp)) / ((yp - ym).max(1) as f64 * cs);
            let slope = (zf * dzdx.hypot(dzdy)).atan();
            let aspect = dzdy.atan2(-dzdx);
            let hs = zenith.cos() * slope.cos() + zenith.sin() * slope.sin() * (az - aspect).cos();
            out[y * width + x] = (hs.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    out
}

/// Generate and atomically write a georeferenced GeoTIFF (`.tif`), ESRI worldfile (`.tfw`),
/// and SHA-256 `receipt.json`.
pub fn export_geotiff_raster(
    cloud: &PointCloud,
    params: &RasterParams,
    slice_bounds: Option<([f32; 3], [f32; 3])>,
    out_path: &Path,
) -> Result<RasterSummary> {
    if cloud.points.is_empty() {
        return Err(PccError::InvalidData(
            "Cannot export GeoTIFF from an empty point cloud".into(),
        ));
    }
    if !params.cell_size.is_finite() || params.cell_size <= 0.0 {
        return Err(PccError::InvalidData(
            "cell_size must be finite and > 0".into(),
        ));
    }
    let ox = cloud.origin_world.x;
    let oy = cloud.origin_world.y;
    let oz = cloud.origin_world.z;
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let filter_cls = params.class_mask != u32::MAX;

    for pt in cloud.points.iter() {
        if !pt.pos[0].is_finite() || !pt.pos[1].is_finite() || !pt.pos[2].is_finite() {
            continue;
        }
        if let Some((bmin, bmax)) = slice_bounds {
            if pt.pos[0] < bmin[0]
                || pt.pos[0] > bmax[0]
                || pt.pos[1] < bmin[1]
                || pt.pos[1] > bmax[1]
                || pt.pos[2] < bmin[2]
                || pt.pos[2] > bmax[2]
            {
                continue;
            }
        }
        if filter_cls && (params.class_mask & (1u32 << (pt.classification().min(31) as u32))) == 0 {
            continue;
        }
        let wx = ox + pt.pos[0] as f64;
        let wy = oy + pt.pos[1] as f64;
        min_x = min_x.min(wx);
        max_x = max_x.max(wx);
        min_y = min_y.min(wy);
        max_y = max_y.max(wy);
    }
    if !min_x.is_finite() {
        return Err(PccError::InvalidData(
            "No visible points matched filters for GeoTIFF export".into(),
        ));
    }

    let cs = params.cell_size;
    let width = (((max_x - min_x) / cs).floor() as usize + 1).max(1);
    let height = (((max_y - min_y) / cs).floor() as usize + 1).max(1);
    let total = width
        .checked_mul(height)
        .ok_or_else(|| PccError::InvalidData("GeoTIFF dimensions overflow".into()))?;
    if total > MAX_RASTER_PIXELS {
        return Err(PccError::InvalidData(format!(
            "GeoTIFF ({width}x{height} = {total} px) exceeds max {MAX_RASTER_PIXELS}; increase cell_size"
        )));
    }

    let mut dsm = vec![f32::NEG_INFINITY; total];
    let mut dtm = vec![f32::INFINITY; total];
    let mut dtm_any_ground = false;
    let mut dtm_fallback = vec![f32::INFINITY; total];
    let mut rgb_top_z = vec![f32::NEG_INFINITY; total];
    let mut rgb = vec![0u8; total * 3];
    let mut int_sum = vec![0.0_f64; total];
    let mut int_cnt = vec![0u32; total];
    let mut valid_mask = vec![false; total];

    let max_y_aligned = min_y + height as f64 * cs;
    for pt in cloud.points.iter() {
        if !pt.pos[0].is_finite() || !pt.pos[1].is_finite() || !pt.pos[2].is_finite() {
            continue;
        }
        if let Some((bmin, bmax)) = slice_bounds {
            if pt.pos[0] < bmin[0]
                || pt.pos[0] > bmax[0]
                || pt.pos[1] < bmin[1]
                || pt.pos[1] > bmax[1]
                || pt.pos[2] < bmin[2]
                || pt.pos[2] > bmax[2]
            {
                continue;
            }
        }
        let cls = pt.classification();
        if filter_cls && (params.class_mask & (1u32 << (cls.min(31) as u32))) == 0 {
            continue;
        }
        let wx = ox + pt.pos[0] as f64;
        let wy = oy + pt.pos[1] as f64;
        let wz = (oz + pt.pos[2] as f64) as f32;
        let gx = (((wx - min_x) / cs).floor() as usize).min(width - 1);
        let row_from_bottom = (((wy - min_y) / cs).floor() as usize).min(height - 1);
        let gy = height - 1 - row_from_bottom;
        let i = gy * width + gx;
        valid_mask[i] = true;
        if wz > dsm[i] {
            dsm[i] = wz;
        }
        if wz < dtm_fallback[i] {
            dtm_fallback[i] = wz;
        }
        if cls == 2 || cls == 11 {
            dtm_any_ground = true;
            if wz < dtm[i] {
                dtm[i] = wz;
            }
        }
        if wz >= rgb_top_z[i] {
            rgb_top_z[i] = wz;
            rgb[i * 3] = pt.rgba[0];
            rgb[i * 3 + 1] = pt.rgba[1];
            rgb[i * 3 + 2] = pt.rgba[2];
        }
        int_sum[i] += pt.intensity() as f64;
        int_cnt[i] += 1;
    }

    let mut dsm_f32: Vec<f32> = dsm
        .iter()
        .map(|&v| if v.is_finite() { v } else { GEOTIFF_NODATA_F32 })
        .collect();
    let mut dtm_f32: Vec<f32> = (0..total)
        .map(|i| {
            if dtm_any_ground && dtm[i].is_finite() {
                dtm[i]
            } else if !dtm_any_ground && dtm_fallback[i].is_finite() {
                dtm_fallback[i]
            } else {
                GEOTIFF_NODATA_F32
            }
        })
        .collect();
    if params.fill_dtm_gaps
        && matches!(
            params.product,
            RasterProduct::Dtm | RasterProduct::Chm | RasterProduct::Hillshade
        )
    {
        fill_nodata_bfs(&mut dtm_f32, width, height);
    }

    let (valid_pixels, min_val, max_val) = match params.product {
        RasterProduct::Dsm => {
            write_geotiff_f32(
                out_path,
                width as u32,
                height as u32,
                &dsm_f32,
                min_x,
                max_y_aligned,
                cs,
                &cloud.crs,
                params.deflate,
            )?;
            stats_f32(&dsm_f32)
        }
        RasterProduct::Dtm => {
            write_geotiff_f32(
                out_path,
                width as u32,
                height as u32,
                &dtm_f32,
                min_x,
                max_y_aligned,
                cs,
                &cloud.crs,
                params.deflate,
            )?;
            stats_f32(&dtm_f32)
        }
        RasterProduct::Chm => {
            let chm: Vec<f32> = (0..total)
                .map(|i| {
                    if dsm_f32[i] == GEOTIFF_NODATA_F32 || dtm_f32[i] == GEOTIFF_NODATA_F32 {
                        GEOTIFF_NODATA_F32
                    } else {
                        (dsm_f32[i] - dtm_f32[i]).max(0.0)
                    }
                })
                .collect();
            write_geotiff_f32(
                out_path,
                width as u32,
                height as u32,
                &chm,
                min_x,
                max_y_aligned,
                cs,
                &cloud.crs,
                params.deflate,
            )?;
            stats_f32(&chm)
        }
        RasterProduct::Hillshade => {
            if params.fill_dtm_gaps {
                fill_nodata_bfs(&mut dsm_f32, width, height);
            }
            let hs = compute_hillshade(&dsm_f32, width, height, params);
            write_geotiff_gray_u8(
                out_path,
                width as u32,
                height as u32,
                &hs,
                min_x,
                max_y_aligned,
                cs,
                &cloud.crs,
                params.deflate,
            )?;
            stats_u8(&hs, &valid_mask)
        }
        RasterProduct::OrthoRgb => {
            write_geotiff_rgb_u8(
                out_path,
                width as u32,
                height as u32,
                &rgb,
                min_x,
                max_y_aligned,
                cs,
                &cloud.crs,
                params.deflate,
            )?;
            let valid = valid_mask.iter().filter(|&&v| v).count();
            (valid, 0.0, 255.0)
        }
        RasterProduct::OrthoIntensity => {
            let gray: Vec<u8> = (0..total)
                .map(|i| {
                    if int_cnt[i] == 0 {
                        0
                    } else {
                        ((int_sum[i] / int_cnt[i] as f64).clamp(0.0, 1.0) * 255.0).round() as u8
                    }
                })
                .collect();
            write_geotiff_gray_u8(
                out_path,
                width as u32,
                height as u32,
                &gray,
                min_x,
                max_y_aligned,
                cs,
                &cloud.crs,
                params.deflate,
            )?;
            stats_u8(&gray, &valid_mask)
        }
    };

    let tfw_path = out_path.with_extension("tfw");
    write_tfw_worldfile(&tfw_path, min_x, max_y_aligned, cs)?;
    let rec_path = receipt_path_for_export(out_path);
    let meta = ExportReceiptMeta {
        export_scope: Some(format!("geotiff_{}", params.product.as_str())),
        exported_point_count: Some(valid_pixels),
        ..Default::default()
    };
    let receipt =
        write_export_receipt_with_meta(cloud, out_path, &QaQueue::default(), &rec_path, &meta)?;

    Ok(RasterSummary {
        product: params.product.as_str().into(),
        width: width as u32,
        height: height as u32,
        cell_size: cs,
        bounds_world: [min_x, min_y, min_x + width as f64 * cs, max_y_aligned],
        valid_pixels,
        nodata_pixels: total.saturating_sub(valid_pixels),
        min_val,
        max_val,
        epsg_code: parse_epsg_from_crs(&cloud.crs),
        tif_path: out_path.display().to_string(),
        tfw_path: tfw_path.display().to_string(),
        receipt_path: rec_path.display().to_string(),
        output_sha256: receipt.output_sha256,
    })
}

fn stats_f32(vals: &[f32]) -> (usize, f64, f64) {
    let mut n = 0usize;
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in vals {
        if v == GEOTIFF_NODATA_F32 || !v.is_finite() {
            continue;
        }
        n += 1;
        lo = lo.min(v as f64);
        hi = hi.max(v as f64);
    }
    if n == 0 {
        (0, 0.0, 0.0)
    } else {
        (n, lo, hi)
    }
}

fn stats_u8(vals: &[u8], valid: &[bool]) -> (usize, f64, f64) {
    let mut n = 0usize;
    let mut lo = 255.0_f64;
    let mut hi = 0.0_f64;
    for (&v, &ok) in vals.iter().zip(valid.iter()) {
        if !ok {
            continue;
        }
        n += 1;
        lo = lo.min(v as f64);
        hi = hi.max(v as f64);
    }
    if n == 0 {
        (0, 0.0, 0.0)
    } else {
        (n, lo, hi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CloudBounds, CloudPointGpu, CrsInfo};
    use glam::DVec3;
    use std::sync::Arc;

    #[test]
    fn chm_hillshade_ortho_and_tfw_export_produce_verified_rasters() {
        let origin = DVec3::new(500_000.0, 5_200_000.0, 600.0);
        let mut pts = Vec::new();
        for ix in 0..10 {
            for iy in 0..10 {
                let x = ix as f32;
                let y = iy as f32;
                let z = 0.2 * x; // sloped ground
                pts.push(CloudPointGpu::new([x, y, z], 0.6, [120, 140, 110, 255], 2));
                if (3..6).contains(&ix) && (3..6).contains(&iy) {
                    pts.push(CloudPointGpu::new(
                        [x, y, z + 8.0],
                        0.4,
                        [40, 160, 60, 255],
                        5,
                    ));
                }
            }
        }
        let cloud = PointCloud {
            id: crate::next_cloud_id(),
            source_path: None,
            input_sha256: None,
            name: "raster_test".into(),
            is_demo: false,
            origin_world: origin,
            bounds: CloudBounds {
                min_world: [origin.x, origin.y, origin.z],
                max_world: [origin.x + 10.0, origin.y + 10.0, origin.z + 10.0],
                min_local: [0.0, 0.0, 0.0],
                max_local: [10.0, 10.0, 10.0],
            },
            crs: CrsInfo {
                label: "EPSG:26911".into(),
                units: "m".into(),
                wkt: None,
            },
            has_rgb: true,
            has_classifications: true,
            points: Arc::new(pts),
            registration: None,
            scalar_fields: Default::default(),
            active_scalar_field: None,
            opaque_extra_bytes: None,
            las_roundtrip: None,
        };

        let dir = std::env::temp_dir().join(format!("pcc_raster_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let chm_p = dir.join("chm.tif");
        let chm = export_geotiff_raster(
            &cloud,
            &RasterParams {
                product: RasterProduct::Chm,
                cell_size: 1.0,
                ..Default::default()
            },
            None,
            &chm_p,
        )
        .unwrap();
        assert_eq!(chm.epsg_code, Some(26911));
        assert!((chm.max_val - 8.0).abs() < 1e-4, "chm max={}", chm.max_val);
        assert!(Path::new(&chm.tfw_path).is_file());
        assert!(Path::new(&chm.receipt_path).is_file());
        let tfw = std::fs::read_to_string(&chm.tfw_path).unwrap();
        assert!(
            tfw.contains("500000.50000000"),
            "tfw pixel-center X missing: {tfw}"
        );

        let hs = export_geotiff_raster(
            &cloud,
            &RasterParams {
                product: RasterProduct::Hillshade,
                cell_size: 1.0,
                ..Default::default()
            },
            None,
            &dir.join("hs.tif"),
        )
        .unwrap();
        assert!(
            hs.max_val > hs.min_val,
            "hillshade must vary on sloped/canopy terrain"
        );

        let rgb = export_geotiff_raster(
            &cloud,
            &RasterParams {
                product: RasterProduct::OrthoRgb,
                cell_size: 1.0,
                ..Default::default()
            },
            None,
            &dir.join("rgb.tif"),
        )
        .unwrap();
        assert_eq!(rgb.valid_pixels, 100);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn real_cda_3dep_laz_exports_chm_geotiff_tfw_and_receipt() {
        let laz = Path::new("/home/jim/Projects/northidaholabs/infrastructure/runs/idaho-3dep/cda-road-crop-500x200.laz");
        if !laz.is_file() {
            return;
        }
        let cloud = PointCloud::from_las_path(laz).unwrap();
        let dir = std::env::temp_dir().join(format!("pcc_raster_real_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let chm_p = dir.join("cda_chm.tif");
        let sum = export_geotiff_raster(
            &cloud,
            &RasterParams {
                product: RasterProduct::Chm,
                cell_size: 1.0,
                deflate: true,
                ..Default::default()
            },
            None,
            &chm_p,
        )
        .unwrap();
        assert!(sum.width > 10 && sum.height > 10);
        assert!(sum.valid_pixels > 100);
        assert!(sum.max_val > 0.0);
        assert!(chm_p.is_file());
        assert!(Path::new(&sum.tfw_path).is_file());
        assert!(Path::new(&sum.receipt_path).is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
