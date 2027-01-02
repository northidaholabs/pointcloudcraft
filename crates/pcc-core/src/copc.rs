use crate::{PccError, Result};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// COPC 1.0 Info VLR payload (`user_id = "copc"`, `record_id = 1`, 160 bytes).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CopcInfo {
    pub center: [f64; 3],
    pub halfsize: f64,
    pub spacing: f64,
    pub root_hier_offset: u64,
    pub root_hier_size: u64,
    pub gpstime_minimum: f64,
    pub gpstime_maximum: f64,
}

/// Single spatial octree node parsed from COPC hierarchy pages.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CopcNode {
    pub level: i32,
    pub x: i32,
    pub y: i32,
    pub z: i32,
    pub offset: u64,
    pub byte_size: i32,
    pub point_count: i32,
    pub min_world: [f64; 3],
    pub max_world: [f64; 3],
    pub spacing: f64,
}

fn read_le_f64(buf: &[u8], off: usize) -> Result<f64> {
    let bytes: [u8; 8] = buf
        .get(off..off + 8)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| PccError::InvalidData("Truncated COPC f64 field".into()))?;
    Ok(f64::from_le_bytes(bytes))
}

fn read_le_u64(buf: &[u8], off: usize) -> Result<u64> {
    let bytes: [u8; 8] = buf
        .get(off..off + 8)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| PccError::InvalidData("Truncated COPC u64 field".into()))?;
    Ok(u64::from_le_bytes(bytes))
}

fn read_le_i32(buf: &[u8], off: usize) -> Result<i32> {
    let bytes: [u8; 4] = buf
        .get(off..off + 4)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| PccError::InvalidData("Truncated COPC i32 field".into()))?;
    Ok(i32::from_le_bytes(bytes))
}

/// Parse a 160-byte COPC Info VLR payload.
pub fn parse_copc_info_vlr(data: &[u8]) -> Result<CopcInfo> {
    if data.len() < 72 {
        return Err(PccError::InvalidData(
            "COPC Info VLR is truncated (< 72 bytes)".into(),
        ));
    }
    let center = [
        read_le_f64(data, 0)?,
        read_le_f64(data, 8)?,
        read_le_f64(data, 16)?,
    ];
    let halfsize = read_le_f64(data, 24)?;
    let spacing = read_le_f64(data, 32)?;
    let root_hier_offset = read_le_u64(data, 40)?;
    let root_hier_size = read_le_u64(data, 48)?;
    let gpstime_minimum = read_le_f64(data, 56)?;
    let gpstime_maximum = read_le_f64(data, 64)?;
    if !halfsize.is_finite() || halfsize <= 0.0 || !spacing.is_finite() || spacing <= 0.0 {
        return Err(PccError::InvalidData(
            "Invalid COPC halfsize or spacing".into(),
        ));
    }
    Ok(CopcInfo {
        center,
        halfsize,
        spacing,
        root_hier_offset,
        root_hier_size,
        gpstime_minimum,
        gpstime_maximum,
    })
}

/// Compute world-space AABB and point spacing for a COPC octree voxel key `(level, x, y, z)`.
pub fn copc_node_bounds(
    info: &CopcInfo,
    level: i32,
    x: i32,
    y: i32,
    z: i32,
) -> ([f64; 3], [f64; 3], f64) {
    let denom = 2.0f64.powi(level.max(0));
    let cell = (info.halfsize * 2.0) / denom;
    let origin = [
        info.center[0] - info.halfsize,
        info.center[1] - info.halfsize,
        info.center[2] - info.halfsize,
    ];
    let min_w = [
        origin[0] + x as f64 * cell,
        origin[1] + y as f64 * cell,
        origin[2] + z as f64 * cell,
    ];
    let max_w = [min_w[0] + cell, min_w[1] + cell, min_w[2] + cell];
    let spacing = info.spacing / denom;
    (min_w, max_w, spacing)
}

/// Detect and parse the full COPC 1.0 octree hierarchy from a `.copc.laz` file without
/// decompressing point chunks. Returns `Ok(None)` for standard non-COPC `.las`/`.laz` files.
pub fn read_copc_octree(path: impl AsRef<Path>) -> Result<Option<(CopcInfo, Vec<CopcNode>)>> {
    let path = path.as_ref();
    let reader = las::Reader::from_path(path)?;
    let copc_vlr = reader
        .header()
        .vlrs()
        .iter()
        .find(|v| v.user_id.eq_ignore_ascii_case("copc") && v.record_id == 1);
    let Some(vlr) = copc_vlr else {
        return Ok(None);
    };
    let info = parse_copc_info_vlr(&vlr.data)?;
    drop(reader);

    let mut file = File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut nodes = Vec::new();
    let mut pending_pages = vec![(info.root_hier_offset, info.root_hier_size)];
    let mut visited_pages = 0usize;
    const MAX_HIER_PAGES: usize = 4096;
    const MAX_PAGE_BYTES: u64 = 16 * 1024 * 1024;

    while let Some((offset, size)) = pending_pages.pop() {
        visited_pages += 1;
        if visited_pages > MAX_HIER_PAGES {
            break;
        }
        if size == 0 || size > MAX_PAGE_BYTES || offset.saturating_add(size) > file_len {
            return Err(PccError::InvalidData(
                "COPC hierarchy page offset/size exceeds file bounds".into(),
            ));
        }
        file.seek(SeekFrom::Start(offset))?;
        let mut buf = vec![0u8; size as usize];
        file.read_exact(&mut buf)?;

        for entry in buf.as_chunks::<32>().0 {
            let level = read_le_i32(entry, 0)?;
            let x = read_le_i32(entry, 4)?;
            let y = read_le_i32(entry, 8)?;
            let z = read_le_i32(entry, 12)?;
            let chunk_off = read_le_u64(entry, 16)?;
            let byte_size = read_le_i32(entry, 24)?;
            let point_count = read_le_i32(entry, 28)?;
            if point_count == -1 && byte_size > 0 {
                pending_pages.push((chunk_off, byte_size as u64));
            } else if point_count > 0 && byte_size > 0 && level >= 0 {
                let (min_world, max_world, spacing) = copc_node_bounds(&info, level, x, y, z);
                nodes.push(CopcNode {
                    level,
                    x,
                    y,
                    z,
                    offset: chunk_off,
                    byte_size,
                    point_count,
                    min_world,
                    max_world,
                    spacing,
                });
            }
        }
    }

    Ok(Some((info, nodes)))
}

/// Select COPC octree node indices prioritized by screen-space error (coarse-to-fine,
/// largest projected spacing first) while strictly respecting `max_points_budget`.
pub fn select_visible_copc_nodes(
    nodes: &[CopcNode],
    camera_world: [f64; 3],
    viewport_height_px: f32,
    fov_y_rad: f32,
    max_points_budget: usize,
) -> Vec<usize> {
    let focal_px =
        (viewport_height_px.max(1.0) as f64) / (2.0 * (fov_y_rad as f64 * 0.5).tan().max(1e-4));
    let mut scored: Vec<(usize, f64)> = nodes
        .iter()
        .enumerate()
        .map(|(idx, n)| {
            let cx = (n.min_world[0] + n.max_world[0]) * 0.5;
            let cy = (n.min_world[1] + n.max_world[1]) * 0.5;
            let cz = (n.min_world[2] + n.max_world[2]) * 0.5;
            let dx = cx - camera_world[0];
            let dy = cy - camera_world[1];
            let dz = cz - camera_world[2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(0.5);
            // Projected pixel size of this node's point spacing (higher = coarser / higher priority).
            let sse_px = (n.spacing * focal_px) / dist;
            (idx, sse_px)
        })
        .collect();

    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| nodes[a.0].level.cmp(&nodes[b.0].level))
    });

    let mut chosen = Vec::new();
    let mut total_pts = 0usize;
    for (idx, _sse) in scored {
        let pts = nodes[idx].point_count.max(0) as usize;
        if total_pts.saturating_add(pts) > max_points_budget && !chosen.is_empty() {
            continue;
        }
        total_pts = total_pts.saturating_add(pts);
        chosen.push(idx);
        if total_pts >= max_points_budget {
            break;
        }
    }
    chosen
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copc_info_parser_and_sse_selector_enforce_budget() {
        let mut raw = vec![0u8; 160];
        raw[0..8].copy_from_slice(&100.0f64.to_le_bytes());
        raw[8..16].copy_from_slice(&200.0f64.to_le_bytes());
        raw[16..24].copy_from_slice(&50.0f64.to_le_bytes());
        raw[24..32].copy_from_slice(&64.0f64.to_le_bytes()); // halfsize
        raw[32..40].copy_from_slice(&1.0f64.to_le_bytes()); // spacing
        raw[40..48].copy_from_slice(&4096u64.to_le_bytes());
        raw[48..56].copy_from_slice(&320u64.to_le_bytes());
        let info = parse_copc_info_vlr(&raw).unwrap();
        assert_eq!(info.center, [100.0, 200.0, 50.0]);
        assert_eq!(info.halfsize, 64.0);

        let (min0, max0, sp0) = copc_node_bounds(&info, 0, 0, 0, 0);
        assert_eq!(min0, [36.0, 136.0, -14.0]);
        assert_eq!(max0, [164.0, 264.0, 114.0]);
        assert_eq!(sp0, 1.0);

        let (min1, max1, sp1) = copc_node_bounds(&info, 1, 0, 0, 0);
        let nodes = vec![
            CopcNode {
                level: 0,
                x: 0,
                y: 0,
                z: 0,
                offset: 0,
                byte_size: 1000,
                point_count: 50_000,
                min_world: min0,
                max_world: max0,
                spacing: sp0,
            },
            CopcNode {
                level: 1,
                x: 0,
                y: 0,
                z: 0,
                offset: 1000,
                byte_size: 1000,
                point_count: 80_000,
                min_world: min1,
                max_world: max1,
                spacing: sp1,
            },
        ];

        // Budget of 60k must pick the coarse root node (50k) and stay <= budget.
        let picked = select_visible_copc_nodes(&nodes, [100.0, 200.0, 150.0], 1080.0, 0.87, 60_000);
        assert_eq!(picked, vec![0]);
    }
}
