//! Pure-Rust earthwork volumetrics (Cut / Fill / Net, 2D plan area, 3D surface area).
//!
//! Computes exact cell-wise prismoidal volumes in full `f64` world precision against a fixed
//! datum elevation, least-squares perimeter best-fit plane, LandXML/TIN surface, or reference cloud.

use crate::landxml_read::SurfaceGridSampler;
use crate::{
    meters_per_linear_unit, point_in_polygon_2d, polygon_area_2d, BareEarthSurface, PccError,
    PointCloud, Result,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub const VOLUME_DISCLAIMER: &str =
    "Volume calculation is a drafting/estimating aid for licensed PLS/PE review — not a certified earthwork audit.";
pub const MAX_VOLUME_CELLS: usize = 4_000_000;
const M3_PER_YD3: f64 = 0.764_554_857_984;
const M3_PER_FT3: f64 = 0.028_316_846_592;

/// Base reference surface for Cut / Fill volume integration.
pub enum VolumeBaseMode<'a> {
    /// Horizontal plane at fixed world Z elevation.
    FixedDatum(f64),
    /// Least-squares plane fitted to visible points in a perimeter band around the polygon.
    BestFitPlane,
    /// Second TIN / LandXML bare-earth surface.
    ReferenceSurface(&'a BareEarthSurface),
    /// Second epoch / reference point cloud binned onto the same grid.
    ReferenceCloud(&'a PointCloud),
}

/// Parameters controlling earthwork volume calculation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VolumeParams {
    pub cell_size: f64,
    pub class_mask: u32,
    pub perimeter_band: f64,
}

impl Default for VolumeParams {
    fn default() -> Self {
        Self {
            cell_size: 0.5,
            class_mask: u32::MAX,
            perimeter_band: 1.0,
        }
    }
}

/// Per-cell volume sample used for live 3D Cut/Fill heat-map overlays and CSV export.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VolumeCell {
    pub world_x: f64,
    pub world_y: f64,
    pub surface_z: f64,
    pub base_z: f64,
    /// Signed elevation difference: `surface_z - base_z` (`> 0` = Fill/Stockpile above base, `< 0` = Cut below base).
    pub dz: f64,
}

/// Complete Cut / Fill / Net earthwork volume result in active and standard survey units.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VolumeResult {
    pub cut_volume: f64,
    pub fill_volume: f64,
    /// `fill_volume - cut_volume` (positive when net material is above base / stockpile).
    pub net_volume: f64,
    pub cut_m3: f64,
    pub fill_m3: f64,
    pub net_m3: f64,
    pub cut_yd3: f64,
    pub fill_yd3: f64,
    pub net_yd3: f64,
    pub cut_ft3: f64,
    pub fill_ft3: f64,
    pub net_ft3: f64,
    pub plan_area_2d: f64,
    pub covered_area_2d: f64,
    pub surface_area_3d: f64,
    pub coverage_pct: f64,
    pub cell_size: f64,
    pub inside_cells: usize,
    pub covered_cells: usize,
    pub linear_unit: String,
    pub base_description: String,
    pub polygon_xy: Vec<[f64; 2]>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub cells: Vec<VolumeCell>,
    pub disclaimer: String,
}

/// Fit `z = a*x + b*y + c` using ordinary least squares (3×3 normal equations, `f64`).
#[allow(clippy::needless_range_loop)]
fn fit_plane_ols(pts: &[[f64; 3]], pivot: [f64; 2]) -> Result<[f64; 3]> {
    if pts.len() < 3 {
        return Err(PccError::InvalidData(
            "Best-fit plane requires at least 3 perimeter points around the polygon".into(),
        ));
    }
    let mut m = [[0.0_f64; 3]; 3];
    let mut rhs = [0.0_f64; 3];
    for p in pts {
        let x = p[0] - pivot[0];
        let y = p[1] - pivot[1];
        let z = p[2];
        let row = [x, y, 1.0];
        for r in 0..3 {
            rhs[r] += row[r] * z;
            for c in 0..3 {
                m[r][c] += row[r] * row[c];
            }
        }
    }
    for (i, row) in m.iter_mut().enumerate() {
        row[i] += 1e-9;
    }
    // Gaussian elimination for 3×3
    for col in 0..3 {
        let mut piv = col;
        for r in (col + 1)..3 {
            if m[r][col].abs() > m[piv][col].abs() {
                piv = r;
            }
        }
        if m[piv][col].abs() < 1e-12 {
            let mean_z = pts.iter().map(|p| p[2]).sum::<f64>() / pts.len() as f64;
            return Ok([0.0, 0.0, mean_z]);
        }
        m.swap(col, piv);
        rhs.swap(col, piv);
        let d = m[col][col];
        for r in (col + 1)..3 {
            let f = m[r][col] / d;
            for c in col..3 {
                let v = m[col][c];
                m[r][c] -= f * v;
            }
            rhs[r] -= f * rhs[col];
        }
    }
    let mut sol = [0.0; 3];
    for r in (0..3).rev() {
        let mut s = rhs[r];
        for c in (r + 1)..3 {
            s -= m[r][c] * sol[c];
        }
        sol[r] = s / m[r][r];
    }
    Ok(sol)
}

fn distance_to_polygon_edges(px: f64, py: f64, poly: &[[f64; 2]]) -> f64 {
    let mut best = f64::INFINITY;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len2 = dx * dx + dy * dy;
        let t = if len2 > 1e-12 {
            (((px - a[0]) * dx + (py - a[1]) * dy) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let cx = a[0] + t * dx;
        let cy = a[1] + t * dy;
        best = best.min((px - cx).hypot(py - cy));
    }
    best
}

fn bin_cloud_z_grid(
    cloud: &PointCloud,
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    cell_size: f64,
    class_mask: u32,
) -> HashMap<(i64, i64), f64> {
    let mut accum: HashMap<(i64, i64), (f64, usize)> = HashMap::new();
    let ox = cloud.origin_world.x;
    let oy = cloud.origin_world.y;
    let oz = cloud.origin_world.z;
    let filter_cls = class_mask != u32::MAX;
    for pt in cloud.points.iter() {
        if !pt.pos[0].is_finite() || !pt.pos[1].is_finite() || !pt.pos[2].is_finite() {
            continue;
        }
        if filter_cls {
            let c = pt.classification();
            if (class_mask & (1u32 << (c.min(31) as u32))) == 0 {
                continue;
            }
        }
        let wx = ox + pt.pos[0] as f64;
        let wy = oy + pt.pos[1] as f64;
        if wx < min_x || wx > max_x || wy < min_y || wy > max_y {
            continue;
        }
        let wz = oz + pt.pos[2] as f64;
        let gx = ((wx - min_x) / cell_size).floor() as i64;
        let gy = ((wy - min_y) / cell_size).floor() as i64;
        let entry = accum.entry((gx, gy)).or_insert((0.0, 0));
        entry.0 += wz;
        entry.1 += 1;
    }
    accum
        .into_iter()
        .map(|(k, (s, c))| (k, s / c as f64))
        .collect()
}

/// Compute exact earthwork Cut / Fill / Net volume and 2D/3D areas inside a closed 2D world-XY polygon.
pub fn compute_earthwork_volume(
    cloud: &PointCloud,
    polygon_xy: &[[f64; 2]],
    params: &VolumeParams,
    base_mode: VolumeBaseMode<'_>,
) -> Result<VolumeResult> {
    if polygon_xy.len() < 3 {
        return Err(PccError::InvalidData(
            "Volume polygon requires at least 3 vertices".into(),
        ));
    }
    if !polygon_xy
        .iter()
        .all(|p| p[0].is_finite() && p[1].is_finite())
    {
        return Err(PccError::InvalidData(
            "Volume polygon vertices must be finite".into(),
        ));
    }
    if !params.cell_size.is_finite() || params.cell_size <= 0.0 {
        return Err(PccError::InvalidData(
            "cell_size must be finite and > 0".into(),
        ));
    }

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for p in polygon_xy {
        min_x = min_x.min(p[0]);
        max_x = max_x.max(p[0]);
        min_y = min_y.min(p[1]);
        max_y = max_y.max(p[1]);
    }
    let cs = params.cell_size;
    let nx = (((max_x - min_x) / cs).ceil() as usize).max(1);
    let ny = (((max_y - min_y) / cs).ceil() as usize).max(1);
    let total_cells = nx
        .checked_mul(ny)
        .ok_or_else(|| PccError::InvalidData("Volume grid dimensions overflow".into()))?;
    if total_cells > MAX_VOLUME_CELLS {
        return Err(PccError::InvalidData(format!(
            "Volume grid ({nx}x{ny}) exceeds max {MAX_VOLUME_CELLS} cells; increase cell_size"
        )));
    }

    let poly3d: Vec<[f64; 3]> = polygon_xy.iter().map(|p| [p[0], p[1], 0.0]).collect();
    let plan_area_2d = polygon_area_2d(&poly3d);
    let grid_z = bin_cloud_z_grid(cloud, min_x, min_y, max_x, max_y, cs, params.class_mask);

    let pivot = [(min_x + max_x) * 0.5, (min_y + max_y) * 0.5];
    let (base_desc, plane_opt, ref_grid_opt, surf_sampler_opt) = match base_mode {
        VolumeBaseMode::FixedDatum(z) => {
            if !z.is_finite() {
                return Err(PccError::InvalidData(
                    "Fixed datum elevation must be finite".into(),
                ));
            }
            (
                format!("Fixed datum Z = {z:.3}"),
                Some([0.0, 0.0, z]),
                None,
                None,
            )
        }
        VolumeBaseMode::BestFitPlane => {
            let band = params.perimeter_band.max(cs);
            let ox = cloud.origin_world.x;
            let oy = cloud.origin_world.y;
            let oz = cloud.origin_world.z;
            let mut perim = Vec::new();
            for pt in cloud.points.iter() {
                let wx = ox + pt.pos[0] as f64;
                let wy = oy + pt.pos[1] as f64;
                if wx < min_x - band || wx > max_x + band || wy < min_y - band || wy > max_y + band
                {
                    continue;
                }
                if distance_to_polygon_edges(wx, wy, polygon_xy) <= band {
                    perim.push([wx, wy, oz + pt.pos[2] as f64]);
                }
            }
            let coeffs = fit_plane_ols(&perim, pivot)?;
            (
                format!(
                    "Best-fit plane ({} perimeter pts, pivot Z={:.3})",
                    perim.len(),
                    coeffs[2]
                ),
                Some(coeffs),
                None,
                None,
            )
        }
        VolumeBaseMode::ReferenceSurface(surf) => (
            format!("Reference TIN surface ({} faces)", surf.faces.len()),
            None,
            None,
            Some(SurfaceGridSampler::new(surf)),
        ),
        VolumeBaseMode::ReferenceCloud(ref_cloud) => (
            format!("Reference cloud ({})", ref_cloud.name),
            None,
            Some(bin_cloud_z_grid(
                ref_cloud,
                min_x,
                min_y,
                max_x,
                max_y,
                cs,
                params.class_mask,
            )),
            None,
        ),
    };

    let cell_area = cs * cs;
    let mut inside_cells = 0usize;
    let mut covered_cells = 0usize;
    let mut fill_vol = 0.0_f64;
    let mut cut_vol = 0.0_f64;
    let mut surface_area_3d = 0.0_f64;
    let mut cells = Vec::new();

    for gy in 0..ny {
        let wy = min_y + (gy as f64 + 0.5) * cs;
        for gx in 0..nx {
            let wx = min_x + (gx as f64 + 0.5) * cs;
            if !point_in_polygon_2d(wx, wy, polygon_xy) {
                continue;
            }
            inside_cells += 1;
            let key = (gx as i64, gy as i64);
            let Some(&sz) = grid_z.get(&key) else {
                continue;
            };
            let bz = if let Some([a, b, c]) = plane_opt {
                a * (wx - pivot[0]) + b * (wy - pivot[1]) + c
            } else if let Some(ref rg) = ref_grid_opt {
                let Some(&z) = rg.get(&key) else { continue };
                z
            } else if let Some(ref sampler) = surf_sampler_opt {
                let Some(z) = sampler.sample_z(wx, wy) else {
                    continue;
                };
                z
            } else {
                continue;
            };

            covered_cells += 1;
            let dz = sz - bz;
            if dz >= 0.0 {
                fill_vol += dz * cell_area;
            } else {
                cut_vol += (-dz) * cell_area;
            }
            // Local gradient estimate for 3D surface area: A_3d = A_2d * sqrt(1 + dzdx^2 + dzdy^2)
            let dzdx = match (
                grid_z.get(&(gx as i64 + 1, gy as i64)),
                grid_z.get(&(gx as i64 - 1, gy as i64)),
            ) {
                (Some(zp), Some(zm)) => (zp - zm) / (2.0 * cs),
                (Some(zp), None) => (zp - sz) / cs,
                (None, Some(zm)) => (sz - zm) / cs,
                (None, None) => 0.0,
            };
            let dzdy = match (
                grid_z.get(&(gx as i64, gy as i64 + 1)),
                grid_z.get(&(gx as i64, gy as i64 - 1)),
            ) {
                (Some(zp), Some(zm)) => (zp - zm) / (2.0 * cs),
                (Some(zp), None) => (zp - sz) / cs,
                (None, Some(zm)) => (sz - zm) / cs,
                (None, None) => 0.0,
            };
            surface_area_3d += cell_area * (1.0 + dzdx * dzdx + dzdy * dzdy).sqrt();
            cells.push(VolumeCell {
                world_x: wx,
                world_y: wy,
                surface_z: sz,
                base_z: bz,
                dz,
            });
        }
    }

    if covered_cells == 0 {
        return Err(PccError::InvalidData(
            "No covered grid cells inside polygon matched the selected base surface".into(),
        ));
    }

    let net_vol = fill_vol - cut_vol;
    let m_per_unit = meters_per_linear_unit(&cloud.crs.units);
    let m3_factor = m_per_unit * m_per_unit * m_per_unit;
    let cut_m3 = cut_vol * m3_factor;
    let fill_m3 = fill_vol * m3_factor;
    let net_m3 = net_vol * m3_factor;
    let covered_area_2d = covered_cells as f64 * cell_area;
    let coverage_pct = if inside_cells > 0 {
        (covered_cells as f64 / inside_cells as f64) * 100.0
    } else {
        0.0
    };

    Ok(VolumeResult {
        cut_volume: cut_vol,
        fill_volume: fill_vol,
        net_volume: net_vol,
        cut_m3,
        fill_m3,
        net_m3,
        cut_yd3: cut_m3 / M3_PER_YD3,
        fill_yd3: fill_m3 / M3_PER_YD3,
        net_yd3: net_m3 / M3_PER_YD3,
        cut_ft3: cut_m3 / M3_PER_FT3,
        fill_ft3: fill_m3 / M3_PER_FT3,
        net_ft3: net_m3 / M3_PER_FT3,
        plan_area_2d,
        covered_area_2d,
        surface_area_3d,
        coverage_pct,
        cell_size: cs,
        inside_cells,
        covered_cells,
        linear_unit: cloud.crs.units.clone(),
        base_description: base_desc,
        polygon_xy: polygon_xy.to_vec(),
        cells,
        disclaimer: VOLUME_DISCLAIMER.into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CloudBounds, CloudPointGpu, CrsInfo};
    use glam::DVec3;
    use std::sync::Arc;

    fn make_box_stockpile() -> PointCloud {
        let origin = DVec3::new(500_000.0, 5_200_000.0, 100.0);
        let mut pts = Vec::new();
        for ix in 0..40 {
            for iy in 0..40 {
                let x = ix as f32 * 0.25;
                let y = iy as f32 * 0.25;
                // 10x10 region, stockpile height +2.0 m on [2..6, 2..6] (area=16, vol=32)
                // plus cut pit -1.0 m on [6..8, 2..6] (area=8, vol=-8) -> net = +24
                let z = if (2.0..6.0).contains(&x) && (2.0..6.0).contains(&y) {
                    2.0
                } else if (6.0..8.0).contains(&x) && (2.0..6.0).contains(&y) {
                    -1.0
                } else {
                    0.0
                };
                pts.push(CloudPointGpu::new([x, y, z], 0.5, [120, 120, 120, 255], 2));
            }
        }
        PointCloud {
            id: crate::next_cloud_id(),
            source_path: None,
            input_sha256: None,
            name: "stockpile".into(),
            is_demo: false,
            origin_world: origin,
            bounds: CloudBounds {
                min_world: [origin.x, origin.y, origin.z - 1.0],
                max_world: [origin.x + 10.0, origin.y + 10.0, origin.z + 2.0],
                min_local: [0.0, 0.0, -1.0],
                max_local: [10.0, 10.0, 2.0],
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
        }
    }

    #[test]
    fn analytical_cut_fill_and_net_match_exact_geometry() {
        let cloud = make_box_stockpile();
        let o = cloud.origin_world;
        let poly = vec![
            [o.x + 1.0, o.y + 1.0],
            [o.x + 9.0, o.y + 1.0],
            [o.x + 9.0, o.y + 7.0],
            [o.x + 1.0, o.y + 7.0],
        ];
        let res = compute_earthwork_volume(
            &cloud,
            &poly,
            &VolumeParams {
                cell_size: 0.25,
                class_mask: u32::MAX,
                perimeter_band: 0.5,
            },
            VolumeBaseMode::FixedDatum(o.z),
        )
        .unwrap();
        assert!((res.fill_m3 - 32.0).abs() < 0.5, "fill={}", res.fill_m3);
        assert!((res.cut_m3 - 8.0).abs() < 0.5, "cut={}", res.cut_m3);
        assert!((res.net_m3 - 24.0).abs() < 0.5, "net={}", res.net_m3);
        assert!((res.plan_area_2d - 48.0).abs() < 1e-6);
        assert!(res.surface_area_3d >= res.covered_area_2d);
        assert!((res.fill_yd3 - res.fill_m3 / M3_PER_YD3).abs() < 1e-6);
    }

    #[test]
    fn volume_against_reference_surface_gives_exact_zero_when_equal() {
        let cloud = make_box_stockpile();
        let o = cloud.origin_world;
        let surf = BareEarthSurface {
            origin_world: [o.x, o.y, o.z],
            nodes: vec![
                [o.x, o.y, o.z + 2.0],
                [o.x + 10.0, o.y, o.z + 2.0],
                [o.x + 10.0, o.y + 10.0, o.z + 2.0],
                [o.x, o.y + 10.0, o.z + 2.0],
            ],
            faces: vec![[0, 1, 2], [0, 2, 3]],
            contours: Vec::new(),
            z_min: o.z + 2.0,
            z_max: o.z + 2.0,
        };
        let poly = vec![
            [o.x + 2.0, o.y + 2.0],
            [o.x + 6.0, o.y + 2.0],
            [o.x + 6.0, o.y + 6.0],
            [o.x + 2.0, o.y + 6.0],
        ];
        let res = compute_earthwork_volume(
            &cloud,
            &poly,
            &VolumeParams {
                cell_size: 0.25,
                ..Default::default()
            },
            VolumeBaseMode::ReferenceSurface(&surf),
        )
        .unwrap();
        assert!(res.cut_m3 < 1e-4 && res.fill_m3 < 1e-4);
    }
}
