pub use crate::surface_io::{
    atomic_write_bytes, validate_surface_output_path, write_contours_dxf, write_landxml_1_2,
};
use crate::{DxfDocument, DxfPolyline3d, PccError, PointCloud, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

/// Maximum regular-grid cell count allowed when building a bare-earth surface
/// so huge extents with tiny `cell_size` cannot exhaust memory.
/// Sparse active-cell tracking ensures memory scales with populated cells, not bbox area.
pub const MAX_SURFACE_GRID_CELLS: usize = 16_000_000;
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
    "Surface grid exceeds maximum allowed cell count (16,000,000); increase cell_size";
pub const SURFACE_ERR_TOO_MANY_CONTOUR_LEVELS: &str =
    "Contour interval produces too many elevation levels (>2,000); increase contour_interval";
pub const SURFACE_ERR_EMPTY_SURFACE: &str =
    "Cannot build/export an empty bare-earth surface (no TIN faces)";
pub const SURFACE_ERR_EMPTY_CONTOURS: &str =
    "Cannot export contours DXF: surface contains no contour polylines";
pub const SURFACE_ERR_INVALID_OUT_PATH: &str = "Invalid surface output path";

fn default_class_mask() -> u32 {
    u32::MAX
}

/// Parameters controlling bare-earth grid generation, TIN construction, and contour extraction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurfaceParams {
    /// Horizontal grid spacing in the cloud's linear units (must be finite and > 0).
    pub cell_size: f64,
    /// Low-elevation quantile per grid cell in `[0.0, 1.0]` (default `0.10` = favor low points).
    pub low_percentile: f32,
    /// ASPRS class codes included in the surface (empty = all classes allowed by `class_mask`).
    pub ground_classes: Vec<u8>,
    /// Bitmask of visible ASPRS classes (bit `c` = class `c`, default `u32::MAX` = all visible).
    /// When `ground_classes` is empty, hidden classes (bit 0) are strictly excluded.
    /// When `ground_classes` is non-empty, both filters are intersected.
    #[serde(default = "default_class_mask")]
    pub class_mask: u32,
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
            class_mask: u32::MAX,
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
        let mut doc = DxfDocument::default();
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

/// Build a pure-Rust bare-earth `favor-low-points` sparse grid -> unbiased TIN surface ->
/// triangle-exact stitched contour polylines in full `f64` world coordinates.
///
/// **Memory scaling:** Active-cell tracking is sparse (does not allocate `nx * ny` grid storage
/// across empty bbox area), while filtered input points are buffered in memory during
/// per-cell quantile selection: peak memory is `O(filtered_points + active_cells)`.
pub fn build_bare_earth_surface(
    cloud: &PointCloud,
    params: &SurfaceParams,
    slice_bounds: Option<([f32; 3], [f32; 3])>,
) -> Result<BareEarthSurface> {
    validate_surface_params(params)?;
    if cloud.points.is_empty() {
        return Err(PccError::InvalidData(SURFACE_ERR_EMPTY_CLOUD.into()));
    }

    let effective_mask = if params.ground_classes.is_empty() {
        params.class_mask
    } else {
        let mut ground_mask = 0u32;
        for &cls in &params.ground_classes {
            ground_mask |= 1u32 << (cls as u32);
        }
        ground_mask & params.class_mask
    };
    let filter_classes = effective_mask != u32::MAX;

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
            if cls > 31 || (effective_mask & (1u32 << (cls as u32))) == 0 {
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
    if nx
        .checked_mul(ny)
        .is_none_or(|n| n > MAX_SURFACE_GRID_CELLS)
    {
        return Err(PccError::InvalidData(SURFACE_ERR_GRID_TOO_LARGE.into()));
    }

    // Sparse buckets keyed by (ix, iy) avoid allocating empty bbox cells (nx * ny).
    // Note: all filtered points are held in memory until per-cell quantile selection completes.
    let mut buckets: HashMap<(usize, usize), Vec<[f64; 3]>> = HashMap::new();
    let ox = cloud.origin_world.x;
    let oy = cloud.origin_world.y;
    let oz = cloud.origin_world.z;

    for idx in filtered_indices {
        let pt = cloud.points[idx];
        let ix = (((pt.pos[0] as f64 - min_x) / cell_size).floor() as usize).min(nx - 1);
        let iy = (((pt.pos[1] as f64 - min_y) / cell_size).floor() as usize).min(ny - 1);
        let world_pt = [
            ox + pt.pos[0] as f64,
            oy + pt.pos[1] as f64,
            oz + pt.pos[2] as f64,
        ];
        buckets.entry((ix, iy)).or_default().push(world_pt);
    }

    // Sort active cell keys by (iy, ix) for deterministic node/face ordering.
    let mut cell_keys: Vec<(usize, usize)> = buckets.keys().copied().collect();
    cell_keys.sort_unstable_by_key(|&(ix, iy)| (iy, ix));

    let pct = params.low_percentile as f64;
    let mut cell_node: HashMap<(usize, usize), usize> = HashMap::with_capacity(cell_keys.len());
    let mut nodes: Vec<[f64; 3]> = Vec::with_capacity(cell_keys.len());
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;

    for key in &cell_keys {
        let Some(vals) = buckets.get_mut(key) else {
            continue;
        };
        if vals.is_empty() {
            continue;
        }
        let k = (((vals.len() - 1) as f64) * pct)
            .round()
            .clamp(0.0, (vals.len() - 1) as f64) as usize;
        let (_, &mut chosen, _) = vals.select_nth_unstable_by(k, |a, b| {
            a[2].total_cmp(&b[2])
                .then_with(|| a[0].total_cmp(&b[0]))
                .then_with(|| a[1].total_cmp(&b[1]))
        });
        if !chosen[0].is_finite() || !chosen[1].is_finite() || !chosen[2].is_finite() {
            continue;
        }
        let node_idx = nodes.len();
        // Place each TIN node at the exact (x, y, z) of the chosen low-percentile point
        // so elevations on slopes are never biased by shifting to the cell center.
        nodes.push(chosen);
        cell_node.insert(*key, node_idx);
        if chosen[2] < z_min {
            z_min = chosen[2];
        }
        if chosen[2] > z_max {
            z_max = chosen[2];
        }
    }
    drop(buckets);

    let mut faces: Vec<[usize; 3]> = Vec::new();
    let tri_cross = |a: usize, b: usize, c: usize| -> f64 {
        let pa = nodes[a];
        let pb = nodes[b];
        let pc = nodes[c];
        (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
    };
    let push_strict_ccw = |a: usize, b: usize, c: usize, faces: &mut Vec<[usize; 3]>| {
        // Strictly reject degenerate or clockwise/folded triangles instead of flipping winding
        // onto a neighboring face.
        if tri_cross(a, b, c) > 1e-12 {
            faces.push([a, b, c]);
        }
    };

    if nx >= 2 && ny >= 2 {
        let emit_quad = |qx: usize, qy: usize, faces: &mut Vec<[usize; 3]>| {
            let n0 = cell_node.get(&(qx, qy)).copied();
            let n1 = cell_node.get(&(qx + 1, qy)).copied();
            let n2 = cell_node.get(&(qx + 1, qy + 1)).copied();
            let n3 = cell_node.get(&(qx, qy + 1)).copied();
            match (n0, n1, n2, n3) {
                (Some(a), Some(b), Some(c), Some(d)) => {
                    if tri_cross(a, b, c) > 1e-12 && tri_cross(a, c, d) > 1e-12 {
                        faces.push([a, b, c]);
                        faces.push([a, c, d]);
                    } else if tri_cross(a, b, d) > 1e-12 && tri_cross(b, c, d) > 1e-12 {
                        faces.push([a, b, d]);
                        faces.push([b, c, d]);
                    }
                }
                (Some(a), Some(b), Some(c), None) => push_strict_ccw(a, b, c, faces),
                (Some(a), Some(b), None, Some(d)) => push_strict_ccw(a, b, d, faces),
                (Some(a), None, Some(c), Some(d)) => push_strict_ccw(a, c, d, faces),
                (None, Some(b), Some(c), Some(d)) => push_strict_ccw(b, c, d, faces),
                _ => {}
            }
        };

        for &(cx, cy) in &cell_keys {
            if !cell_node.contains_key(&(cx, cy)) || cy + 1 >= ny {
                continue;
            }
            // Visit quad anchored at (cx, cy) (covers all cases where bottom-left is populated).
            if cx + 1 < nx {
                emit_quad(cx, cy, &mut faces);
            }
            // Also visit (cx - 1, cy) only when its bottom-left is empty (covers (None, b, c, d)).
            if cx > 0 && !cell_node.contains_key(&(cx - 1, cy)) {
                emit_quad(cx - 1, cy, &mut faces);
            }
        }
    }

    if faces.is_empty() || !z_min.is_finite() || !z_max.is_finite() {
        return Err(PccError::InvalidData(SURFACE_ERR_EMPTY_SURFACE.into()));
    }

    let contours = extract_contours(
        &nodes,
        &faces,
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

#[inline]
fn interp_tri_edge(a: [f64; 3], b: [f64; 3], level: f64) -> [f64; 2] {
    // Canonical endpoint ordering guarantees bit-identical intersection coordinates
    // on shared edges regardless of triangle winding order.
    let (p, q) = if (a[2], a[0], a[1]) <= (b[2], b[0], b[1]) {
        (a, b)
    } else {
        (b, a)
    };
    let dz = q[2] - p[2];
    let t = if dz.abs() < 1e-12 {
        0.5
    } else {
        ((level - p[2]) / dz).clamp(0.0, 1.0)
    };
    [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t]
}

#[inline]
fn triangle_segment(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    level: f64,
) -> Option<([f64; 2], [f64; 2])> {
    let a0 = p0[2] >= level;
    let a1 = p1[2] >= level;
    let a2 = p2[2] >= level;
    let (lone, o1, o2) = match (a0, a1, a2) {
        (true, true, true) | (false, false, false) => return None,
        (true, false, false) | (false, true, true) => (p0, p1, p2),
        (false, true, false) | (true, false, true) => (p1, p2, p0),
        (false, false, true) | (true, true, false) => (p2, p0, p1),
    };
    let q1 = interp_tri_edge(lone, o1, level);
    let q2 = interp_tri_edge(lone, o2, level);
    let dx = q2[0] - q1[0];
    let dy = q2[1] - q1[1];
    if dx * dx + dy * dy > 1e-18 {
        Some((q1, q2))
    } else {
        None
    }
}

fn extract_contours(
    nodes: &[[f64; 3]],
    faces: &[[usize; 3]],
    z_min: f64,
    z_max: f64,
    interval: f64,
    major_every: usize,
) -> Result<Vec<DxfPolyline3d>> {
    if faces.is_empty() || (z_max - z_min) <= 1e-12 {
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
    let level_count = (end_k - start_k) as usize + 1;

    // Bucket face crossings per level in a single pass over `faces` (O(faces + segments)
    // instead of scanning every face for every contour level).
    let mut level_segs: Vec<Vec<([f64; 2], [f64; 2])>> = vec![Vec::new(); level_count];
    for &[i0, i1, i2] in faces {
        let p0 = nodes[i0];
        let p1 = nodes[i1];
        let p2 = nodes[i2];
        let fmin = p0[2].min(p1[2]).min(p2[2]);
        let fmax = p0[2].max(p1[2]).max(p2[2]);
        if !fmin.is_finite() || !fmax.is_finite() || (fmax - fmin) <= 1e-12 {
            continue;
        }
        let lo_k = (fmin / interval).floor().clamp(start_f, end_f) as i64;
        let hi_k = (fmax / interval).ceil().clamp(start_f, end_f) as i64;
        let lo_idx = (lo_k - start_k) as usize;
        let hi_idx = (hi_k - start_k) as usize;
        for (offset, bucket) in level_segs[lo_idx..=hi_idx].iter_mut().enumerate() {
            let k = start_k + (lo_idx + offset) as i64;
            let level = k as f64 * interval;
            if level <= z_min || level >= z_max {
                continue;
            }
            if let Some((q1, q2)) = triangle_segment(p0, p1, p2, level) {
                if quantize_xy(q1) != quantize_xy(q2) {
                    bucket.push((q1, q2));
                }
            }
        }
    }

    let mut contours = Vec::new();
    let mut segs: Vec<([f64; 2], [f64; 2])> = Vec::new();
    let mut seen_edges: std::collections::HashSet<((i64, i64), (i64, i64))> =
        std::collections::HashSet::new();

    for (idx, raw_segs) in level_segs.into_iter().enumerate() {
        if raw_segs.is_empty() {
            continue;
        }
        let k = start_k + idx as i64;
        let level = k as f64 * interval;
        segs.clear();
        seen_edges.clear();
        for (q1, q2) in raw_segs {
            let ka = quantize_xy(q1);
            let kb = quantize_xy(q2);
            let edge_key = if ka <= kb { (ka, kb) } else { (kb, ka) };
            if seen_edges.insert(edge_key) {
                segs.push((q1, q2));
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
            id: crate::next_cloud_id(),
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
            registration: None,
            scalar_fields: Default::default(),
            active_scalar_field: None,
            opaque_extra_bytes: None,
            las_roundtrip: None,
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
            class_mask: u32::MAX,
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
            class_mask: u32::MAX,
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
            class_mask: u32::MAX,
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
        assert!(!xml.to_ascii_lowercase().contains("sealed survey"));
        assert!(!xml.to_ascii_lowercase().contains("drafting aid"));
        let header_end = xml.find('>').unwrap();
        let landxml_start = xml.find("<LandXML").unwrap();
        let landxml_end = xml[landxml_start..].find('>').unwrap() + landxml_start;
        let header_tag = &xml[landxml_start..=landxml_end];
        assert!(header_end < landxml_start);

        let attr_value = |tag: &str, name: &str| -> String {
            let key = format!("{}=\"", name);
            let start = tag
                .find(&key)
                .unwrap_or_else(|| panic!("missing {} in {}", name, tag))
                + key.len();
            let end = tag[start..].find('"').unwrap() + start;
            tag[start..end].to_string()
        };
        let date_val = attr_value(header_tag, "date");
        let time_val = attr_value(header_tag, "time");
        assert_eq!(date_val.len(), 10, "invalid date: {}", date_val);
        assert_eq!(&date_val[4..5], "-");
        assert_eq!(&date_val[7..8], "-");
        assert!(date_val
            .bytes()
            .enumerate()
            .all(|(i, b)| i == 4 || i == 7 || b.is_ascii_digit()));
        assert_eq!(time_val.len(), 8, "invalid time: {}", time_val);
        assert_eq!(&time_val[2..3], ":");
        assert_eq!(&time_val[5..6], ":");
        assert!(time_val
            .bytes()
            .enumerate()
            .all(|(i, b)| i == 2 || i == 5 || b.is_ascii_digit()));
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
        let err_too_large = build_bare_earth_surface(
            &cloud,
            &SurfaceParams {
                cell_size: 0.0004,
                ..SurfaceParams::default()
            },
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err_too_large.contains(SURFACE_ERR_GRID_TOO_LARGE),
            "unexpected error: {}",
            err_too_large
        );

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
            class_mask: u32::MAX,
            contour_interval: 0.5,
            major_every: 2,
        };
        let surface = build_bare_earth_surface(&cloud, &params, None).unwrap();
        assert!(!surface.contours.is_empty());

        let out_dxf =
            std::env::temp_dir().join(format!("pcc_contours_rt_{}.dxf", std::process::id()));
        write_contours_dxf(&surface, &out_dxf).unwrap();
        let dxf_raw = std::fs::read_to_string(&out_dxf).unwrap();
        let loaded = DxfDocument::from_dxf_path(&out_dxf).unwrap();
        drop(std::fs::remove_file(&out_dxf));

        assert!(loaded.header_comment.is_none());
        assert!(!dxf_raw.to_ascii_lowercase().contains("sealed survey"));
        assert!(!dxf_raw.to_ascii_lowercase().contains("drafting aid"));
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

    #[test]
    fn sloped_plane_node_z_matches_plane_at_node_xy() {
        let origin = [500_000.0, 4_500_000.0, 100.0];
        let mut pts = Vec::new();
        // Multiple sub-cell points per 1 m cell so low_percentile=0.10 selects a point
        // strictly downhill from the cell center on plane z = 100 + 0.1 * (x - ox).
        for ix in 0..8 {
            for iy in 0..8 {
                for sx in 0..4 {
                    for sy in 0..4 {
                        let x = ix as f32 + (sx as f32 + 0.1) * 0.22;
                        let y = iy as f32 + (sy as f32 + 0.1) * 0.22;
                        let z = (0.1_f64 * x as f64) as f32;
                        pts.push(CloudPointGpu::new([x, y, z], 0.5, [120, 120, 120, 255], 2));
                    }
                }
            }
        }
        let cloud = make_cloud(origin, pts);
        let params = SurfaceParams {
            cell_size: 1.0,
            low_percentile: 0.10,
            ground_classes: Vec::new(),
            class_mask: u32::MAX,
            contour_interval: 0.2,
            major_every: 5,
        };
        let surface = build_bare_earth_surface(&cloud, &params, None).unwrap();
        assert_eq!(surface.nodes.len(), 64);
        for node in &surface.nodes {
            let expected_z = 100.0 + 0.1 * (node[0] - origin[0]);
            assert!(
                (node[2] - expected_z).abs() < 1e-6,
                "node ({}, {}, {}) deviates from plane z={}",
                node[0],
                node[1],
                node[2],
                expected_z
            );
        }
    }

    #[test]
    fn hidden_class_mask_excludes_low_noise_points() {
        let mut pts = Vec::new();
        for ix in 0..5 {
            for iy in 0..5 {
                pts.push(CloudPointGpu::new(
                    [ix as f32, iy as f32, 0.0],
                    0.5,
                    [110, 110, 110, 255],
                    2,
                ));
                // Class 7 low noise 5 m below ground.
                pts.push(CloudPointGpu::new(
                    [ix as f32, iy as f32, -5.0],
                    0.5,
                    [200, 40, 40, 255],
                    7,
                ));
            }
        }
        let cloud = make_cloud([0.0, 0.0, 100.0], pts);
        let params_all = SurfaceParams {
            cell_size: 1.0,
            low_percentile: 0.10,
            ground_classes: Vec::new(),
            class_mask: u32::MAX,
            contour_interval: 0.5,
            major_every: 5,
        };
        let surf_all = build_bare_earth_surface(&cloud, &params_all, None).unwrap();
        assert!((surf_all.z_min - 95.0).abs() < 1e-5);

        let params_hide_7 = SurfaceParams {
            class_mask: !(1u32 << 7),
            ..params_all
        };
        let surf_clean = build_bare_earth_surface(&cloud, &params_hide_7, None).unwrap();
        assert!(
            (surf_clean.z_min - 100.0).abs() < 1e-5,
            "hidden class 7 must not pull z_min down, got {}",
            surf_clean.z_min
        );
    }

    #[test]
    fn sparse_1km_cloud_builds_at_1m_cell_size() {
        let mut pts = Vec::new();
        // Two distant 5x5 m patches across a 1000x1000 m extent (> 1M bbox cells, 50 populated).
        for base in [0.0_f32, 1000.0_f32] {
            for ix in 0..5 {
                for iy in 0..5 {
                    let x = base + ix as f32;
                    let y = base + iy as f32;
                    pts.push(CloudPointGpu::new(
                        [x, y, ix as f32 * 0.4],
                        0.5,
                        [120, 120, 120, 255],
                        2,
                    ));
                }
            }
        }
        let cloud = make_cloud([500_000.0, 4_500_000.0, 50.0], pts);
        let params = SurfaceParams {
            cell_size: 1.0,
            low_percentile: 0.10,
            ground_classes: Vec::new(),
            class_mask: u32::MAX,
            contour_interval: 0.5,
            major_every: 2,
        };
        let surface = build_bare_earth_surface(&cloud, &params, None).unwrap();
        assert_eq!(surface.nodes.len(), 50);
        assert_eq!(surface.faces.len(), 2 * 4 * 4 * 2);
        assert!(!surface.contours.is_empty());
    }

    #[test]
    fn contour_vertices_lie_on_tin_face_edges_at_exact_level() {
        // Include an L-shaped 3-node edge triangle alongside full quads.
        let pts = vec![
            CloudPointGpu::new([0.0, 0.0, 0.0], 0.5, [100, 100, 100, 255], 2),
            CloudPointGpu::new([1.2, 0.1, 1.4], 0.5, [100, 100, 100, 255], 2),
            CloudPointGpu::new([0.1, 1.3, 2.1], 0.5, [100, 100, 100, 255], 2),
            CloudPointGpu::new([1.1, 1.2, 0.6], 0.5, [100, 100, 100, 255], 2),
            CloudPointGpu::new([2.3, 0.2, 0.2], 0.5, [100, 100, 100, 255], 2),
            CloudPointGpu::new([2.2, 1.1, 1.9], 0.5, [100, 100, 100, 255], 2),
            // Extra corner creating a standalone 3-node boundary triangle (no 4th corner).
            CloudPointGpu::new([3.2, 0.3, 1.7], 0.5, [100, 100, 100, 255], 2),
            CloudPointGpu::new([3.1, 1.2, 0.3], 0.5, [100, 100, 100, 255], 2),
            CloudPointGpu::new([2.1, 2.2, 0.1], 0.5, [100, 100, 100, 255], 2),
        ];
        let cloud = make_cloud([100.0, 200.0, 10.0], pts);
        let params = SurfaceParams {
            cell_size: 1.0,
            low_percentile: 0.5,
            ground_classes: Vec::new(),
            class_mask: u32::MAX,
            contour_interval: 0.5,
            major_every: 2,
        };
        let surface = build_bare_earth_surface(&cloud, &params, None).unwrap();
        assert!(!surface.contours.is_empty());

        let on_edge = |v: [f64; 3], a: [f64; 3], b: [f64; 3]| -> bool {
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let len2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
            if len2 <= 1e-18 {
                return false;
            }
            let t = ((v[0] - a[0]) * ab[0] + (v[1] - a[1]) * ab[1] + (v[2] - a[2]) * ab[2]) / len2;
            if !(-1e-9..=1.0 + 1e-9).contains(&t) {
                return false;
            }
            let px = a[0] + t * ab[0];
            let py = a[1] + t * ab[1];
            let pz = a[2] + t * ab[2];
            let d2 = (v[0] - px).powi(2) + (v[1] - py).powi(2) + (v[2] - pz).powi(2);
            d2 < 1e-12
        };

        for pl in &surface.contours {
            let level = pl.vertices[0][2];
            let ratio = level / params.contour_interval;
            assert!(
                (ratio - ratio.round()).abs() < 1e-9,
                "contour Z {} not on interval {}",
                level,
                params.contour_interval
            );
            for &v in &pl.vertices {
                assert!((v[2] - level).abs() < 1e-9);
                let found = surface.faces.iter().any(|&[i0, i1, i2]| {
                    let p0 = surface.nodes[i0];
                    let p1 = surface.nodes[i1];
                    let p2 = surface.nodes[i2];
                    on_edge(v, p0, p1) || on_edge(v, p1, p2) || on_edge(v, p2, p0)
                });
                assert!(
                    found,
                    "contour vertex {:?} does not lie on any TIN face edge",
                    v
                );
            }
        }
    }

    #[test]
    fn landxml_units_always_emitted_and_handles_bare_ft_and_unknown() {
        let pts = vec![
            CloudPointGpu::new([0.0, 0.0, 0.0], 0.5, [0, 0, 0, 255], 2),
            CloudPointGpu::new([1.0, 0.0, 1.0], 0.5, [0, 0, 0, 255], 2),
            CloudPointGpu::new([0.0, 1.0, 0.5], 0.5, [0, 0, 0, 255], 2),
        ];
        let cloud = make_cloud([0.0; 3], pts);
        let surface = build_bare_earth_surface(&cloud, &SurfaceParams::default(), None).unwrap();
        let out_xml =
            std::env::temp_dir().join(format!("pcc_units_test_{}.xml", std::process::id()));

        let cases = [
            ("m", "linearUnit=\"meter\"", false),
            ("us-ft", "linearUnit=\"USSurveyFoot\"", false),
            ("ft_us", "linearUnit=\"USSurveyFoot\"", false),
            ("ft", "linearUnit=\"foot\"", true),
            ("intl-ft", "linearUnit=\"foot\"", false),
            ("unknown", "linearUnit=\"meter\"", true),
            ("", "linearUnit=\"meter\"", true),
            ("bad--unit", "linearUnit=\"meter\"", true),
        ];
        for (unit, expected_attr, expect_comment) in cases {
            let crs = CrsInfo {
                label: "Test".into(),
                units: unit.into(),
                wkt: None,
            };
            write_landxml_1_2(&surface, &crs, &out_xml).unwrap();
            let xml = std::fs::read_to_string(&out_xml).unwrap();
            assert!(xml.contains("<Units>"), "missing <Units> for '{}'", unit);
            assert!(
                xml.contains(expected_attr),
                "expected {} for '{}', got:\n{}",
                expected_attr,
                unit,
                xml
            );
            assert_eq!(
                xml.contains("<!--"),
                expect_comment,
                "comment expectation mismatch for '{}'",
                unit
            );
            if unit == "bad--unit" {
                assert!(
                    !xml.contains("bad--unit"),
                    "raw -- must be escaped in comment"
                );
            }
        }
        drop(std::fs::remove_file(&out_xml));
    }

    #[test]
    fn large_grid_fine_contour_extraction_is_fast() {
        // 101 x 101 nodes => 20,000 faces across 1,000 contour levels.
        let mut pts = Vec::with_capacity(101 * 101);
        for iy in 0..101 {
            for ix in 0..101 {
                let x = ix as f32;
                let y = iy as f32;
                let z = (x * 0.05) + (y * 0.05);
                pts.push(CloudPointGpu::new([x, y, z], 0.5, [120, 120, 120, 255], 2));
            }
        }
        let cloud = make_cloud([0.0, 0.0, 0.0], pts);
        let params = SurfaceParams {
            cell_size: 1.0,
            low_percentile: 0.5,
            ground_classes: Vec::new(),
            class_mask: u32::MAX,
            contour_interval: 0.01,
            major_every: 10,
        };
        let t0 = std::time::Instant::now();
        let surface = build_bare_earth_surface(&cloud, &params, None).unwrap();
        let elapsed = t0.elapsed();

        assert_eq!(surface.faces.len(), 20_000);
        assert_eq!(surface.contours.len(), 999);
        assert!(
            elapsed < std::time::Duration::from_secs(5),
            "expected fast O(faces + segments) contour extraction, took {:?}",
            elapsed
        );
    }

    #[test]
    fn sliver_and_folded_quads_reject_cw_triangles_without_flipping() {
        // Case 1: Sliver vertices a=(0.999, 0), b=(1, 0.999), c=(1, 1), paired with d=(0, 1).
        let pts_sliver = vec![
            CloudPointGpu::new([0.999, 0.0, 0.0], 0.5, [100, 100, 100, 255], 2),
            CloudPointGpu::new([1.0, 0.999, 1.0], 0.5, [100, 100, 100, 255], 2),
            CloudPointGpu::new([1.0, 1.0, 2.0], 0.5, [100, 100, 100, 255], 2),
            CloudPointGpu::new([0.0, 1.0, 0.5], 0.5, [100, 100, 100, 255], 2),
        ];
        let cloud_sliver = make_cloud([0.0; 3], pts_sliver);
        let surf_sliver =
            build_bare_earth_surface(&cloud_sliver, &SurfaceParams::default(), None).unwrap();
        for &[i0, i1, i2] in &surf_sliver.faces {
            let (pa, pb, pc) = (
                surf_sliver.nodes[i0],
                surf_sliver.nodes[i1],
                surf_sliver.nodes[i2],
            );
            let cross = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]);
            assert!(cross > 1e-12, "non-CCW face detected: cross={}", cross);
        }

        // Case 2: Concave quad where diagonal a-c makes (a,b,c) CW, so emission must switch
        // to alternate diagonal b-d rather than flipping (a,b,c) onto (a,c,d).
        // Cell indices with cell_size=1.0 (min_x=0, min_y=0):
        //   a=(0.95, 0.0) -> (0,0), b=(1.0, 0.99) -> (1,0),
        //   c=(1.95, 1.0) -> (1,1), d=(0.0, 1.9)  -> (0,1).
        // cross(a, b, c) = 0.05*1.0 - 0.99*1.0 = -0.94 < 0 (CW/folded).
        let pts_concave = vec![
            CloudPointGpu::new([0.95, 0.0, 0.0], 0.5, [100, 100, 100, 255], 2),
            CloudPointGpu::new([1.0, 0.99, 1.0], 0.5, [100, 100, 100, 255], 2),
            CloudPointGpu::new([1.95, 1.0, 2.0], 0.5, [100, 100, 100, 255], 2),
            CloudPointGpu::new([0.0, 1.9, 0.5], 0.5, [100, 100, 100, 255], 2),
        ];
        let cloud_concave = make_cloud([0.0; 3], pts_concave);
        let surf_concave =
            build_bare_earth_surface(&cloud_concave, &SurfaceParams::default(), None).unwrap();
        assert_eq!(surf_concave.faces.len(), 2);
        let mut total_area = 0.0;
        for &[i0, i1, i2] in &surf_concave.faces {
            let (pa, pb, pc) = (
                surf_concave.nodes[i0],
                surf_concave.nodes[i1],
                surf_concave.nodes[i2],
            );
            let cross = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]);
            assert!(cross > 1e-12, "non-CCW face detected: cross={}", cross);
            total_area += 0.5 * cross;
        }
        // Shoelace area of polygon a-b-c-d (from f32-stored positions) is strictly less than
        // overlapping flipped triangles.
        let poly: [[f64; 2]; 4] = [
            [0.95_f32 as f64, 0.0_f32 as f64],
            [1.0_f32 as f64, 0.99_f32 as f64],
            [1.95_f32 as f64, 1.0_f32 as f64],
            [0.0_f32 as f64, 1.9_f32 as f64],
        ];
        let expected_area: f64 = (0..4)
            .map(|i| {
                let j = (i + 1) % 4;
                poly[i][0] * poly[j][1] - poly[j][0] * poly[i][1]
            })
            .sum::<f64>()
            * 0.5;
        assert!(
            (total_area - expected_area).abs() < 1e-9,
            "triangulated area {} != quad area {} (overlapping faces)",
            total_area,
            expected_area
        );

        // Case 3: Standalone 3-node CW sliver triangle alongside a valid quad must be skipped.
        let pts_3cw = vec![
            // Valid quad on cells (0,0), (1,0), (1,1), (0,1).
            CloudPointGpu::new([0.0, 0.0, 0.0], 0.5, [100, 100, 100, 255], 2),
            CloudPointGpu::new([1.0, 0.0, 0.5], 0.5, [100, 100, 100, 255], 2),
            CloudPointGpu::new([1.0, 1.0, 1.0], 0.5, [100, 100, 100, 255], 2),
            CloudPointGpu::new([0.0, 1.0, 0.5], 0.5, [100, 100, 100, 255], 2),
            // Separate 3-node L-shape in cells (3,0), (4,0), (4,1) whose (a,b,c) winding is CW.
            CloudPointGpu::new([3.95, 0.0, 0.0], 0.5, [100, 100, 100, 255], 2),
            CloudPointGpu::new([4.0, 0.99, 1.0], 0.5, [100, 100, 100, 255], 2),
            CloudPointGpu::new([4.95, 1.0, 2.0], 0.5, [100, 100, 100, 255], 2),
        ];
        let cloud_3cw = make_cloud([0.0; 3], pts_3cw);
        let surf_3cw =
            build_bare_earth_surface(&cloud_3cw, &SurfaceParams::default(), None).unwrap();
        assert_eq!(surf_3cw.faces.len(), 2, "CW 3-node sliver must be skipped");
    }
}
