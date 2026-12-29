pub use crate::surface_io::{
    atomic_write_bytes, validate_surface_output_path, write_contours_dxf, write_landxml_1_2,
};
use crate::{DxfDocument, DxfPolyline3d, PccError, PointCloud, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

/// Maximum regular-grid cell count allowed when building a bare-earth surface
/// so huge extents with tiny `cell_size` cannot exhaust memory.
pub const MAX_SURFACE_GRID_CELLS: usize = 250_000;
/// Maximum number of contour elevation slices extracted in one run.
pub const MAX_CONTOUR_LEVELS: i64 = 2_000;

pub const CONTOUR_LAYER_MAJOR: &str = "CONTOUR_MAJOR";
pub const CONTOUR_LAYER_MINOR: &str = "CONTOUR_MINOR";

pub const SURFACE_ERR_EMPTY_CLOUD: &str =
    "Cannot build bare-earth surface from an empty point cloud";
pub const SURFACE_ERR_NO_POINTS: &str = "No points matched the surface filters/bounds";
pub const SURFACE_ERR_INVALID_CELL_SIZE: &str = "cell_size must be a finite positive number";
pub const SURFACE_ERR_INVALID_CONTOUR_INTERVAL: &str =
    "contour_interval must be a finite positive number";
pub const SURFACE_ERR_INVALID_PERCENTILE: &str =
    "low_percentile must be a finite value in [0.0, 1.0]";
pub const SURFACE_ERR_INVALID_MAJOR_EVERY: &str = "major_every must be >= 1";
pub const SURFACE_ERR_INVALID_CLASS: &str = "ground_classes entries must be in 0..=31";
pub const SURFACE_ERR_GRID_TOO_LARGE: &str =
    "Surface grid exceeds maximum allowed cell count (250,000); increase cell_size";
pub const SURFACE_ERR_TOO_MANY_CONTOUR_LEVELS: &str =
    "Contour interval produces too many elevation levels (>2,000); increase contour_interval";
pub const SURFACE_ERR_EMPTY_SURFACE: &str =
    "Cannot build/export an empty bare-earth surface (no TIN faces)";
pub const SURFACE_ERR_EMPTY_CONTOURS: &str =
    "Cannot export contours DXF: surface contains no contour polylines";
pub const SURFACE_ERR_INVALID_OUT_PATH: &str = "Invalid surface output path";
pub const SURFACE_DISCLAIMER: &str =
    "Drafting aid for licensed PLS review — not a sealed survey or certified DTM.";

/// Parameters controlling bare-earth grid generation, TIN construction, and contour extraction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurfaceParams {
    /// Horizontal grid spacing in the cloud's linear units (must be finite and > 0).
    pub cell_size: f64,
    /// Low-elevation quantile per grid cell in `[0.0, 1.0]` (default `0.10` = favor low points).
    pub low_percentile: f32,
    /// ASPRS class codes included in the surface (empty = all points).
    pub ground_classes: Vec<u8>,
    /// Vertical elevation spacing between contour lines (must be finite and > 0).
    pub contour_interval: f64,
    /// Emit `CONTOUR_MAJOR` every Nth contour multiple of `contour_interval` (default `5`).
    pub major_every: usize,
}

impl Default for SurfaceParams {
    fn default() -> Self {
        Self {
            cell_size: 1.0,
            low_percentile: 0.10,
            ground_classes: Vec::new(),
            contour_interval: 0.5,
            major_every: 5,
        }
    }
}

/// Structured bare-earth TIN surface and stitched 3D contour polylines in full `f64` world coords.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BareEarthSurface {
    /// Cloud world origin `[E, N, Z]` used when shifting local `f32` points to `f64` world space.
    pub origin_world: [f64; 3],
    /// TIN vertex coordinates `[Easting (X), Northing (Y), Elevation (Z)]` in full `f64` world space.
    /// Note: LandXML 1.2 `<P id>` serializes these as `Northing Easting Elevation` (`Y X Z`).
    pub nodes: Vec<[f64; 3]>,
    /// 0-indexed triangles referencing `nodes` (CCW winding looking from +Z).
    pub faces: Vec<[usize; 3]>,
    /// Extracted 3D contour polylines on layers `CONTOUR_MAJOR` and `CONTOUR_MINOR`.
    pub contours: Vec<DxfPolyline3d>,
    /// Minimum node elevation in full `f64` world space.
    pub z_min: f64,
    /// Maximum node elevation in full `f64` world space.
    pub z_max: f64,
}

/// Compact summary statistics suitable for CLI/RPC/UI readouts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurfaceSummary {
    pub origin_world: [f64; 3],
    pub node_count: usize,
    pub face_count: usize,
    pub contour_count: usize,
    pub major_contour_count: usize,
    pub minor_contour_count: usize,
    pub z_min: f64,
    pub z_max: f64,
}

impl BareEarthSurface {
    pub fn summary(&self) -> SurfaceSummary {
        let major_contour_count = self
            .contours
            .iter()
            .filter(|c| c.layer == CONTOUR_LAYER_MAJOR)
            .count();
        let minor_contour_count = self.contours.len().saturating_sub(major_contour_count);
        SurfaceSummary {
            origin_world: self.origin_world,
            node_count: self.nodes.len(),
            face_count: self.faces.len(),
            contour_count: self.contours.len(),
            major_contour_count,
            minor_contour_count,
            z_min: self.z_min,
            z_max: self.z_max,
        }
    }

    /// Build an R12 `DxfDocument` containing only the extracted contours.
    /// Rejects empty contour deliverables rather than emitting an empty DXF.
    pub fn to_contours_dxf(&self) -> Result<DxfDocument> {
        if self.contours.is_empty() {
            return Err(PccError::InvalidData(SURFACE_ERR_EMPTY_CONTOURS.into()));
        }
        let mut doc = DxfDocument {
            header_comment: Some(SURFACE_DISCLAIMER.to_string()),
            ..DxfDocument::default()
        };
        for pl in &self.contours {
            if pl.vertices.len() < 2 {
                continue;
            }
            doc.add_polyline(pl.layer.clone(), pl.vertices.clone(), pl.closed)?;
        }
        if doc.polylines.is_empty() {
            return Err(PccError::InvalidData(SURFACE_ERR_EMPTY_CONTOURS.into()));
        }
        Ok(doc)
    }
}

fn validate_surface_params(params: &SurfaceParams) -> Result<()> {
    if !params.cell_size.is_finite() || params.cell_size <= 0.0 {
        return Err(PccError::InvalidData(SURFACE_ERR_INVALID_CELL_SIZE.into()));
    }
    if !params.contour_interval.is_finite() || params.contour_interval <= 0.0 {
        return Err(PccError::InvalidData(
            SURFACE_ERR_INVALID_CONTOUR_INTERVAL.into(),
        ));
    }
    if !params.low_percentile.is_finite() || !(0.0..=1.0).contains(&params.low_percentile) {
        return Err(PccError::InvalidData(SURFACE_ERR_INVALID_PERCENTILE.into()));
    }
    if params.major_every == 0 {
        return Err(PccError::InvalidData(
            SURFACE_ERR_INVALID_MAJOR_EVERY.into(),
        ));
    }
    if params.ground_classes.iter().any(|&c| c > 31) {
        return Err(PccError::InvalidData(SURFACE_ERR_INVALID_CLASS.into()));
    }
    Ok(())
}

/// Build a pure-Rust bare-earth `favor-low-points` grid -> structured TIN surface ->
/// marching-squares stitched contour polylines in full `f64` world coordinates.
pub fn build_bare_earth_surface(
    cloud: &PointCloud,
    params: &SurfaceParams,
    slice_bounds: Option<([f32; 3], [f32; 3])>,
) -> Result<BareEarthSurface> {
    validate_surface_params(params)?;
    if cloud.points.is_empty() {
        return Err(PccError::InvalidData(SURFACE_ERR_EMPTY_CLOUD.into()));
    }

    let mut class_mask = 0u32;
    let filter_classes = !params.ground_classes.is_empty();
    for &cls in &params.ground_classes {
        class_mask |= 1u32 << (cls as u32);
    }

    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut filtered_indices = Vec::new();

    for (idx, pt) in cloud.points.iter().enumerate() {
        let [lx, ly, lz] = pt.pos;
        if !lx.is_finite() || !ly.is_finite() || !lz.is_finite() {
            continue;
        }
        if let Some((bmin, bmax)) = slice_bounds {
            if lx < bmin[0]
                || lx > bmax[0]
                || ly < bmin[1]
                || ly > bmax[1]
                || lz < bmin[2]
                || lz > bmax[2]
            {
                continue;
            }
        }
        if filter_classes {
            let cls = pt.classification();
            if cls > 31 || (class_mask & (1u32 << (cls as u32))) == 0 {
                continue;
            }
        }
        let x = lx as f64;
        let y = ly as f64;
        if x < min_x {
            min_x = x;
        }
        if x > max_x {
            max_x = x;
        }
        if y < min_y {
            min_y = y;
        }
        if y > max_y {
            max_y = y;
        }
        filtered_indices.push(idx);
    }

    if filtered_indices.is_empty() {
        return Err(PccError::InvalidData(SURFACE_ERR_NO_POINTS.into()));
    }

    let cell_size = params.cell_size;
    let nx_f = ((max_x - min_x) / cell_size).floor() + 1.0;
    let ny_f = ((max_y - min_y) / cell_size).floor() + 1.0;
    if !nx_f.is_finite()
        || !ny_f.is_finite()
        || nx_f < 1.0
        || ny_f < 1.0
        || nx_f > MAX_SURFACE_GRID_CELLS as f64
        || ny_f > MAX_SURFACE_GRID_CELLS as f64
    {
        return Err(PccError::InvalidData(SURFACE_ERR_GRID_TOO_LARGE.into()));
    }
    let nx = nx_f as usize;
    let ny = ny_f as usize;
    let total_cells = nx
        .checked_mul(ny)
        .filter(|&n| n <= MAX_SURFACE_GRID_CELLS)
        .ok_or_else(|| PccError::InvalidData(SURFACE_ERR_GRID_TOO_LARGE.into()))?;

    let mut buckets: Vec<Vec<f64>> = vec![Vec::new(); total_cells];
    let ox = cloud.origin_world.x;
    let oy = cloud.origin_world.y;
    let oz = cloud.origin_world.z;

    for idx in filtered_indices {
        let pt = cloud.points[idx];
        let ix = (((pt.pos[0] as f64 - min_x) / cell_size).floor() as usize).min(nx - 1);
        let iy = (((pt.pos[1] as f64 - min_y) / cell_size).floor() as usize).min(ny - 1);
        let cell_idx = iy * nx + ix;
        buckets[cell_idx].push(oz + pt.pos[2] as f64);
    }

    let pct = params.low_percentile as f64;
    let mut cell_z: Vec<Option<f64>> = vec![None; total_cells];
    let mut cell_node: Vec<Option<usize>> = vec![None; total_cells];
    let mut nodes: Vec<[f64; 3]> = Vec::new();
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;

    for iy in 0..ny {
        let wy = oy + min_y + (iy as f64 + 0.5) * cell_size;
        for ix in 0..nx {
            let cell_idx = iy * nx + ix;
            let vals = &mut buckets[cell_idx];
            if vals.is_empty() {
                continue;
            }
            let k = (((vals.len() - 1) as f64) * pct)
                .round()
                .clamp(0.0, (vals.len() - 1) as f64) as usize;
            let (_, &mut wz, _) = vals.select_nth_unstable_by(k, f64::total_cmp);
            if !wz.is_finite() {
                continue;
            }
            let wx = ox + min_x + (ix as f64 + 0.5) * cell_size;
            let node_idx = nodes.len();
            nodes.push([wx, wy, wz]);
            cell_z[cell_idx] = Some(wz);
            cell_node[cell_idx] = Some(node_idx);
            if wz < z_min {
                z_min = wz;
            }
            if wz > z_max {
                z_max = wz;
            }
        }
    }

    let mut faces: Vec<[usize; 3]> = Vec::new();
    if nx >= 2 && ny >= 2 {
        for iy in 0..(ny - 1) {
            for ix in 0..(nx - 1) {
                let n0 = cell_node[iy * nx + ix];
                let n1 = cell_node[iy * nx + (ix + 1)];
                let n2 = cell_node[(iy + 1) * nx + (ix + 1)];
                let n3 = cell_node[(iy + 1) * nx + ix];
                match (n0, n1, n2, n3) {
                    (Some(a), Some(b), Some(c), Some(d)) => {
                        faces.push([a, b, c]);
                        faces.push([a, c, d]);
                    }
                    (Some(a), Some(b), Some(c), None) => faces.push([a, b, c]),
                    (Some(a), Some(b), None, Some(d)) => faces.push([a, b, d]),
                    (Some(a), None, Some(c), Some(d)) => faces.push([a, c, d]),
                    (None, Some(b), Some(c), Some(d)) => faces.push([b, c, d]),
                    _ => {}
                }
            }
        }
    }

    if faces.is_empty() || !z_min.is_finite() || !z_max.is_finite() {
        return Err(PccError::InvalidData(SURFACE_ERR_EMPTY_SURFACE.into()));
    }

    let contours = extract_contours(
        &cell_z,
        nx,
        ny,
        ox + min_x,
        oy + min_y,
        cell_size,
        z_min,
        z_max,
        params.contour_interval,
        params.major_every,
    )?;

    Ok(BareEarthSurface {
        origin_world: [ox, oy, oz],
        nodes,
        faces,
        contours,
        z_min,
        z_max,
    })
}

#[derive(Clone, Copy)]
struct Corner {
    x: f64,
    y: f64,
    z: f64,
}

#[inline]
fn interp_edge(a: Corner, b: Corner, level: f64) -> [f64; 2] {
    let dz = b.z - a.z;
    let t = if dz.abs() < 1e-12 {
        0.5
    } else {
        ((level - a.z) / dz).clamp(0.0, 1.0)
    };
    [a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t]
}

fn quad_segments(c: [Corner; 4], level: f64, out: &mut Vec<([f64; 2], [f64; 2])>) {
    let mut case_idx = 0u8;
    if c[0].z >= level {
        case_idx |= 1;
    }
    if c[1].z >= level {
        case_idx |= 2;
    }
    if c[2].z >= level {
        case_idx |= 4;
    }
    if c[3].z >= level {
        case_idx |= 8;
    }
    if case_idx == 0 || case_idx == 15 {
        return;
    }

    // Edge indices: 0 = bottom (0-1), 1 = right (1-2), 2 = top (2-3), 3 = left (3-0).
    let edge = |e: usize| -> [f64; 2] {
        match e {
            0 => interp_edge(c[0], c[1], level),
            1 => interp_edge(c[1], c[2], level),
            2 => interp_edge(c[2], c[3], level),
            _ => interp_edge(c[3], c[0], level),
        }
    };
    let mut push = |e1: usize, e2: usize| {
        let p1 = edge(e1);
        let p2 = edge(e2);
        let dx = p2[0] - p1[0];
        let dy = p2[1] - p1[1];
        if dx * dx + dy * dy > 1e-18 {
            out.push((p1, p2));
        }
    };

    let center_high = 0.25 * (c[0].z + c[1].z + c[2].z + c[3].z) >= level;
    match case_idx {
        1 | 14 => push(3, 0),
        2 | 13 => push(0, 1),
        3 | 12 => push(3, 1),
        4 | 11 => push(1, 2),
        5 => {
            if center_high {
                push(3, 2);
                push(0, 1);
            } else {
                push(3, 0);
                push(1, 2);
            }
        }
        6 | 9 => push(0, 2),
        7 | 8 => push(2, 3),
        10 => {
            if center_high {
                push(3, 0);
                push(1, 2);
            } else {
                push(3, 2);
                push(0, 1);
            }
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_contours(
    cell_z: &[Option<f64>],
    nx: usize,
    ny: usize,
    grid_origin_x: f64,
    grid_origin_y: f64,
    cell_size: f64,
    z_min: f64,
    z_max: f64,
    interval: f64,
    major_every: usize,
) -> Result<Vec<DxfPolyline3d>> {
    if nx < 2 || ny < 2 || (z_max - z_min) <= 1e-12 {
        return Ok(Vec::new());
    }
    let start_f = (z_min / interval).floor();
    let end_f = (z_max / interval).ceil();
    if !start_f.is_finite() || !end_f.is_finite() {
        return Err(PccError::InvalidData(
            SURFACE_ERR_INVALID_CONTOUR_INTERVAL.into(),
        ));
    }
    let count_f = end_f - start_f;
    if count_f > MAX_CONTOUR_LEVELS as f64 {
        return Err(PccError::InvalidData(
            SURFACE_ERR_TOO_MANY_CONTOUR_LEVELS.into(),
        ));
    }
    let start_k = start_f as i64;
    let end_k = end_f as i64;
    let major_mod = major_every as i64;

    let mut contours = Vec::new();
    let mut segs: Vec<([f64; 2], [f64; 2])> = Vec::new();

    for k in start_k..=end_k {
        let level = k as f64 * interval;
        if level <= z_min || level >= z_max {
            continue;
        }
        segs.clear();
        for iy in 0..(ny - 1) {
            let y0 = grid_origin_y + (iy as f64 + 0.5) * cell_size;
            let y1 = y0 + cell_size;
            for ix in 0..(nx - 1) {
                let (Some(z0), Some(z1), Some(z2), Some(z3)) = (
                    cell_z[iy * nx + ix],
                    cell_z[iy * nx + (ix + 1)],
                    cell_z[(iy + 1) * nx + (ix + 1)],
                    cell_z[(iy + 1) * nx + ix],
                ) else {
                    continue;
                };
                let x0 = grid_origin_x + (ix as f64 + 0.5) * cell_size;
                let x1 = x0 + cell_size;
                quad_segments(
                    [
                        Corner {
                            x: x0,
                            y: y0,
                            z: z0,
                        },
                        Corner {
                            x: x1,
                            y: y0,
                            z: z1,
                        },
                        Corner {
                            x: x1,
                            y: y1,
                            z: z2,
                        },
                        Corner {
                            x: x0,
                            y: y1,
                            z: z3,
                        },
                    ],
                    level,
                    &mut segs,
                );
            }
        }
        if segs.is_empty() {
            continue;
        }
        let layer = if k.rem_euclid(major_mod) == 0 {
            CONTOUR_LAYER_MAJOR
        } else {
            CONTOUR_LAYER_MINOR
        };
        stitch_segments_into_polylines(&segs, level, layer, &mut contours);
    }

    Ok(contours)
}

#[inline]
fn quantize_xy(p: [f64; 2]) -> (i64, i64) {
    // Micrometer quantization in world coords so shared quad-edge intersections stitch cleanly.
    (
        (p[0] * 1_000_000.0).round() as i64,
        (p[1] * 1_000_000.0).round() as i64,
    )
}

fn stitch_segments_into_polylines(
    segs: &[([f64; 2], [f64; 2])],
    level: f64,
    layer: &str,
    out: &mut Vec<DxfPolyline3d>,
) {
    let mut adj: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    let mut keys: Vec<((i64, i64), (i64, i64))> = Vec::with_capacity(segs.len());
    for (seg_idx, &(a, b)) in segs.iter().enumerate() {
        let ka = quantize_xy(a);
        let kb = quantize_xy(b);
        keys.push((ka, kb));
        adj.entry(ka).or_default().push(seg_idx);
        adj.entry(kb).or_default().push(seg_idx);
    }

    // Collect deterministic start order: degree-1 open-chain ends first, then any remaining node.
    let mut degree_map: BTreeMap<(i64, i64), usize> = BTreeMap::new();
    for (&k, list) in &adj {
        degree_map.insert(k, list.len());
    }
    let mut used = vec![false; segs.len()];

    let walk = |start_seg: usize,
                start_key: (i64, i64),
                used: &mut [bool],
                adj: &HashMap<(i64, i64), Vec<usize>>|
     -> (Vec<[f64; 3]>, bool) {
        let (p0, p1) = segs[start_seg];
        let (ka, kb) = keys[start_seg];
        let (mut cur_pt, mut cur_key, first_pt, first_key) = if start_key == ka {
            (p1, kb, p0, ka)
        } else {
            (p0, ka, p1, kb)
        };
        used[start_seg] = true;
        let mut verts = vec![
            [first_pt[0], first_pt[1], level],
            [cur_pt[0], cur_pt[1], level],
        ];
        let mut closed = false;

        loop {
            let next_seg = adj
                .get(&cur_key)
                .and_then(|list| list.iter().copied().find(|&si| !used[si]));
            let Some(si) = next_seg else {
                break;
            };
            used[si] = true;
            let (sa, sb) = segs[si];
            let (ska, skb) = keys[si];
            let (nxt_pt, nxt_key) = if cur_key == ska { (sb, skb) } else { (sa, ska) };
            cur_pt = nxt_pt;
            cur_key = nxt_key;
            if cur_key == first_key {
                closed = verts.len() >= 3;
                break;
            }
            verts.push([cur_pt[0], cur_pt[1], level]);
        }
        (verts, closed)
    };

    // Pass 1: open chains starting at degree-1 endpoints.
    for (&node_key, &deg) in &degree_map {
        if deg != 1 {
            continue;
        }
        let start_seg = adj
            .get(&node_key)
            .and_then(|list| list.iter().copied().find(|&si| !used[si]));
        if let Some(si) = start_seg {
            let (verts, closed) = walk(si, node_key, &mut used, &adj);
            if verts.len() >= 2 {
                out.push(DxfPolyline3d {
                    layer: layer.to_string(),
                    vertices: verts,
                    closed,
                });
            }
        }
    }

    // Pass 2: closed loops (and any remaining unvisited segments).
    for seg_idx in 0..segs.len() {
        if used[seg_idx] {
            continue;
        }
        let start_key = keys[seg_idx].0;
        let (verts, closed) = walk(seg_idx, start_key, &mut used, &adj);
        if verts.len() >= 2 {
            out.push(DxfPolyline3d {
                layer: layer.to_string(),
                vertices: verts,
                closed,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CloudBounds, CloudPointGpu, CrsInfo};
    use glam::DVec3;
    use std::path::PathBuf;
    use std::sync::Arc;

    fn make_cloud(origin: [f64; 3], pts: Vec<CloudPointGpu>) -> PointCloud {
        let mut min_l = [f32::INFINITY; 3];
        let mut max_l = [f32::NEG_INFINITY; 3];
        for p in &pts {
            for i in 0..3 {
                min_l[i] = min_l[i].min(p.pos[i]);
                max_l[i] = max_l[i].max(p.pos[i]);
            }
        }
        if pts.is_empty() {
            min_l = [0.0; 3];
            max_l = [0.0; 3];
        }
        let ov = DVec3::from_array(origin);
        PointCloud {
            source_path: None,
            input_sha256: None,
            name: "test_plane".into(),
            is_demo: false,
            origin_world: ov,
            bounds: CloudBounds {
                min_world: [
                    origin[0] + min_l[0] as f64,
                    origin[1] + min_l[1] as f64,
                    origin[2] + min_l[2] as f64,
                ],
                max_world: [
                    origin[0] + max_l[0] as f64,
                    origin[1] + max_l[1] as f64,
                    origin[2] + max_l[2] as f64,
                ],
                min_local: min_l,
                max_local: max_l,
            },
            crs: CrsInfo {
                label: "EPSG:2243 & <Test>".into(),
                units: "m".into(),
                wkt: None,
            },
            has_rgb: false,
            has_classifications: true,
            points: Arc::new(pts),
        }
    }

    #[test]
    fn sloped_plane_yields_exact_tin_and_contours() {
        // Plane z = 100.0 + 0.1 * x for x in [0, 20), y in [0, 10) -> z spans [100.0, 101.9].
        let origin = [500_000.0, 4_500_000.0, 100.0];
        let mut pts = Vec::new();
        for ix in 0..20 {
            for iy in 0..10 {
                let x = ix as f32;
                let y = iy as f32;
                let z = 0.1 * x;
                pts.push(CloudPointGpu::new([x, y, z], 0.5, [120, 120, 120, 255], 2));
            }
        }
        let cloud = make_cloud(origin, pts);
        let params = SurfaceParams {
            cell_size: 1.0,
            low_percentile: 0.10,
            ground_classes: Vec::new(),
            contour_interval: 0.5,
            major_every: 2, // 100.0 (skipped at min), 100.5 minor, 101.0 major, 101.5 minor
        };
        let surface = build_bare_earth_surface(&cloud, &params, None).unwrap();
        assert_eq!(surface.nodes.len(), 200);
        assert_eq!(surface.faces.len(), 19 * 9 * 2);
        assert!((surface.z_min - 100.0).abs() < 1e-5);
        assert!((surface.z_max - 101.9).abs() < 1e-5);

        // Expect exact 3 stitched straight-line contours at Z = 100.5, 101.0, 101.5.
        assert_eq!(surface.contours.len(), 3);
        let mut levels: Vec<(f64, &str)> = surface
            .contours
            .iter()
            .map(|c| (c.vertices[0][2], c.layer.as_str()))
            .collect();
        levels.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert!((levels[0].0 - 100.5).abs() < 1e-6);
        assert_eq!(levels[0].1, CONTOUR_LAYER_MINOR);
        assert!((levels[1].0 - 101.0).abs() < 1e-6);
        assert_eq!(levels[1].1, CONTOUR_LAYER_MAJOR);
        assert!((levels[2].0 - 101.5).abs() < 1e-6);
        assert_eq!(levels[2].1, CONTOUR_LAYER_MINOR);
    }

    #[test]
    fn ground_only_filter_ignores_canopy_outliers() {
        let mut pts = Vec::new();
        for ix in 0..5 {
            for iy in 0..5 {
                pts.push(CloudPointGpu::new(
                    [ix as f32, iy as f32, 0.0],
                    0.5,
                    [100, 100, 100, 255],
                    2,
                ));
                pts.push(CloudPointGpu::new(
                    [ix as f32, iy as f32, 12.0],
                    0.5,
                    [40, 140, 40, 255],
                    5,
                ));
            }
        }
        let cloud = make_cloud([0.0, 0.0, 10.0], pts);
        let params = SurfaceParams {
            cell_size: 1.0,
            low_percentile: 0.90,
            ground_classes: vec![2],
            contour_interval: 0.5,
            major_every: 5,
        };
        let surface = build_bare_earth_surface(&cloud, &params, None).unwrap();
        assert!((surface.z_max - 10.0).abs() < 1e-5);
    }

    #[test]
    fn cone_peak_produces_closed_contour_loop() {
        let mut pts = Vec::new();
        for ix in 0..11 {
            for iy in 0..11 {
                let dx = ix as f32 - 5.0;
                let dy = iy as f32 - 5.0;
                let z = (5.0 - (dx * dx + dy * dy).sqrt()).max(0.0);
                pts.push(CloudPointGpu::new(
                    [ix as f32, iy as f32, z],
                    0.5,
                    [120, 120, 120, 255],
                    2,
                ));
            }
        }
        let cloud = make_cloud([0.0, 0.0, 0.0], pts);
        let params = SurfaceParams {
            cell_size: 1.0,
            low_percentile: 0.5,
            ground_classes: Vec::new(),
            contour_interval: 1.0,
            major_every: 2,
        };
        let surface = build_bare_earth_surface(&cloud, &params, None).unwrap();
        assert!(surface.contours.iter().any(|c| c.closed));
    }

    #[test]
    fn landxml_1_2_structure_n_e_z_order_escaping_and_face_bounds() {
        let origin = [500_000.0, 4_500_000.0, 200.0];
        let mut pts = Vec::new();
        for ix in 0..4 {
            for iy in 0..4 {
                pts.push(CloudPointGpu::new(
                    [ix as f32, iy as f32, ix as f32 * 0.4],
                    0.5,
                    [120, 120, 120, 255],
                    2,
                ));
            }
        }
        let cloud = make_cloud(origin, pts);
        let surface = build_bare_earth_surface(&cloud, &SurfaceParams::default(), None).unwrap();

        let out_xml = std::env::temp_dir().join(format!("pcc_dtm_test_{}.xml", std::process::id()));
        write_landxml_1_2(&surface, &cloud.crs, &out_xml).unwrap();
        let xml = std::fs::read_to_string(&out_xml).unwrap();
        drop(std::fs::remove_file(&out_xml));

        assert!(xml.contains("<LandXML"));
        assert!(xml.contains("version=\"1.2\""));
        assert!(xml.contains("<Surface name=\"PCC_DTM\">"));
        assert!(xml.contains("<Definition surfType=\"TIN\">"));
        assert!(xml.contains("EPSG:2243 &amp; &lt;Test&gt;"));
        assert!(!xml.contains("ogcWktCode"));

        // Verify <P id="1"> has Northing (Y) first, Easting (X) second, Elevation (Z) third.
        let p1_start = xml.find("<P id=\"1\">").unwrap() + "<P id=\"1\">".len();
        let p1_end = xml[p1_start..].find("</P>").unwrap() + p1_start;
        let coords: Vec<f64> = xml[p1_start..p1_end]
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        assert_eq!(coords.len(), 3);
        assert!((coords[0] - surface.nodes[0][1]).abs() < 1e-5); // Northing = Y
        assert!((coords[1] - surface.nodes[0][0]).abs() < 1e-5); // Easting = X
        assert!((coords[2] - surface.nodes[0][2]).abs() < 1e-5); // Elevation = Z

        // Every <F>i j k</F> must be in 1..=nodes.len().
        let n_nodes = surface.nodes.len();
        let mut face_count = 0usize;
        let mut rest = xml.as_str();
        while let Some(s) = rest.find("<F>") {
            let after = &rest[s + 3..];
            let e = after.find("</F>").unwrap();
            let idxs: Vec<usize> = after[..e]
                .split_whitespace()
                .map(|t| t.parse().unwrap())
                .collect();
            assert_eq!(idxs.len(), 3);
            for i in idxs {
                assert!((1..=n_nodes).contains(&i), "face index {} out of range", i);
            }
            face_count += 1;
            rest = &after[e + 4..];
        }
        assert_eq!(face_count, surface.faces.len());
    }

    #[test]
    fn rejects_invalid_params_empty_cloud_and_bad_paths() {
        let empty = make_cloud([0.0; 3], Vec::new());
        assert_eq!(
            build_bare_earth_surface(&empty, &SurfaceParams::default(), None)
                .unwrap_err()
                .to_string(),
            format!("Invalid spatial data: {}", SURFACE_ERR_EMPTY_CLOUD)
        );

        let pts = vec![
            CloudPointGpu::new([0.0, 0.0, 0.0], 0.5, [0, 0, 0, 255], 2),
            CloudPointGpu::new([2.0, 0.0, 1.0], 0.5, [0, 0, 0, 255], 2),
            CloudPointGpu::new([0.0, 2.0, 1.0], 0.5, [0, 0, 0, 255], 2),
            CloudPointGpu::new([2.0, 2.0, 2.0], 0.5, [0, 0, 0, 255], 2),
        ];
        let cloud = make_cloud([0.0; 3], pts);

        assert!(build_bare_earth_surface(
            &cloud,
            &SurfaceParams {
                cell_size: 0.0,
                ..SurfaceParams::default()
            },
            None
        )
        .is_err());
        assert!(build_bare_earth_surface(
            &cloud,
            &SurfaceParams {
                cell_size: f64::NAN,
                ..SurfaceParams::default()
            },
            None
        )
        .is_err());
        assert!(build_bare_earth_surface(
            &cloud,
            &SurfaceParams {
                contour_interval: 0.0,
                ..SurfaceParams::default()
            },
            None
        )
        .is_err());
        assert!(build_bare_earth_surface(
            &cloud,
            &SurfaceParams {
                contour_interval: -1.0,
                ..SurfaceParams::default()
            },
            None
        )
        .is_err());
        assert!(build_bare_earth_surface(
            &cloud,
            &SurfaceParams {
                cell_size: 0.001,
                ..SurfaceParams::default()
            },
            None
        )
        .is_err());

        // Path validation: append missing extension, reject control char & mismatched extension.
        let appended = validate_surface_output_path("/tmp/pcc_surf_out", "xml").unwrap();
        assert_eq!(appended, PathBuf::from("/tmp/pcc_surf_out.xml"));
        assert!(validate_surface_output_path("/tmp/pcc_surf_out.txt", "xml").is_err());
        assert!(validate_surface_output_path("/tmp/bad\nname.xml", "xml").is_err());

        #[cfg(unix)]
        {
            let target =
                std::env::temp_dir().join(format!("pcc_sym_tgt_{}.xml", std::process::id()));
            let link = std::env::temp_dir().join(format!("pcc_sym_lnk_{}.xml", std::process::id()));
            drop(std::fs::remove_file(&link));
            drop(std::fs::remove_file(&target));
            std::fs::write(&target, b"keep").unwrap();
            std::os::unix::fs::symlink(&target, &link).unwrap();
            assert!(validate_surface_output_path(&link.display().to_string(), "xml").is_err());
            drop(std::fs::remove_file(&link));
            drop(std::fs::remove_file(&target));
        }
    }

    #[test]
    fn empty_contours_dxf_rejected_without_truncating_existing_file() {
        let surface = BareEarthSurface {
            origin_world: [0.0; 3],
            nodes: vec![[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
            faces: vec![[0, 1, 2]],
            contours: Vec::new(),
            z_min: 1.0,
            z_max: 1.0,
        };
        let out = std::env::temp_dir().join(format!("pcc_no_truncate_{}.dxf", std::process::id()));
        std::fs::write(&out, b"original-data").unwrap();
        assert!(write_contours_dxf(&surface, &out).is_err());
        assert_eq!(std::fs::read_to_string(&out).unwrap(), "original-data");
        drop(std::fs::remove_file(&out));
    }

    #[test]
    fn contours_dxf_roundtrips_major_and_minor_layers() {
        let mut pts = Vec::new();
        for ix in 0..12 {
            for iy in 0..4 {
                pts.push(CloudPointGpu::new(
                    [ix as f32, iy as f32, ix as f32 * 0.25],
                    0.5,
                    [100, 100, 100, 255],
                    2,
                ));
            }
        }
        let cloud = make_cloud([1000.0, 2000.0, 50.0], pts);
        let params = SurfaceParams {
            cell_size: 1.0,
            low_percentile: 0.5,
            ground_classes: Vec::new(),
            contour_interval: 0.5,
            major_every: 2,
        };
        let surface = build_bare_earth_surface(&cloud, &params, None).unwrap();
        assert!(!surface.contours.is_empty());

        let out_dxf =
            std::env::temp_dir().join(format!("pcc_contours_rt_{}.dxf", std::process::id()));
        write_contours_dxf(&surface, &out_dxf).unwrap();
        let loaded = DxfDocument::from_dxf_path(&out_dxf).unwrap();
        drop(std::fs::remove_file(&out_dxf));

        assert_eq!(loaded.polylines.len(), surface.contours.len());
        assert!(loaded
            .polylines
            .iter()
            .any(|p| p.layer == CONTOUR_LAYER_MAJOR));
        assert!(loaded
            .polylines
            .iter()
            .any(|p| p.layer == CONTOUR_LAYER_MINOR));
    }
}
