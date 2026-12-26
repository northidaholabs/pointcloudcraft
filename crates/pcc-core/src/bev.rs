//! Pure-Rust 10 cm Bird's-Eye View (BEV) scene, ground estimation, 23-channel feature
//! tensor builder, and overlapping 256x256 tile partitioner.
//!
//! Matches `corridor/scene.py` and `corridor/bev.py` mathematically so ONNX models exported
//! from North Idaho Labs PyTorch checkpoints run natively in Rust with zero Python/Docker.

use crate::{PccError, PointCloud, Result};
use std::collections::HashMap;

pub const CELL: f64 = 0.10;
pub const BITS: u32 = 21;
pub const BLOCK: i64 = 10;
pub const LOW_SHARE: f64 = 0.25;
pub const GROUND_REACH: f64 = 0.5;
pub const GROUND_BELOW_REACH: f64 = 0.6;
pub const BLOCK_DROP_REACH: f64 = 0.6;
pub const VOXEL_LOW_REACH: f64 = 0.6;
pub const MIN_BLOCK_COLS: usize = 8;
pub const OWN_REACH: f64 = 1.0;

pub const TILE: usize = 256;
pub const STRIDE: usize = 192;
pub const MARGIN: usize = (TILE - STRIDE) / 2;
pub const BANDS: [(f64, f64); 4] = [(0.5, 1.5), (1.5, 3.0), (3.0, 6.0), (6.0, 10.0)];
pub const BASE_CHANNELS: usize = 6 + 2 * BANDS.len() + 1; // 15
pub const RGB_CHANNELS: usize = 4;
pub const PHYS_CHANNELS: usize = 4;
pub const INTENSITY_MASK_CHANNELS: usize = 1;

/// A single 3D point in full f64 world coordinates for BEV voxelization.
#[derive(Debug, Clone, Copy)]
pub struct BevPoint {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub intensity: f64,
    /// Normalized RGB in `[0.0, 1.0]` when present.
    pub rgb: Option<[f32; 3]>,
}

/// 10 cm 3D voxels sorted by `(ix, iy, iz)` with precomputed per-column ground estimates.
#[derive(Debug, Clone)]
pub struct BevScene {
    /// Cell index of the cloud's lowest corner minus 1 (`origin_world_m = origin * CELL`).
    pub origin: [i64; 3],
    pub voxel_ix: Vec<i64>,
    pub voxel_iy: Vec<i64>,
    pub voxel_iz: Vec<i64>,
    pub voxel_n: Vec<f64>,
    pub voxel_sx: Vec<f64>,
    pub voxel_sy: Vec<f64>,
    pub voxel_sz: Vec<f64>,
    pub voxel_si: Vec<f64>,
    pub voxel_szz: Vec<f64>,
    pub voxel_top: Vec<f64>,
    pub voxel_sr: Option<Vec<f64>>,
    pub voxel_sg: Option<Vec<f64>>,
    pub voxel_sb: Option<Vec<f64>>,
    pub columns: BevColumns,
    pub column_of: Vec<usize>,
    pub above: Vec<f64>,
}

/// Per-10 cm plan cell ground estimate and attributes.
#[derive(Debug, Clone)]
pub struct BevColumns {
    pub first: Vec<usize>,
    pub last: Vec<usize>,
    pub ix: Vec<i64>,
    pub iy: Vec<i64>,
    pub iz: Vec<i64>,
    pub n: Vec<f64>,
    pub xyz: Vec<[f64; 3]>,
    pub intensity: Vec<f64>,
    pub rough: Vec<f64>,
    pub level: Vec<f64>,
    pub ground: Vec<bool>,
    pub rgb: Option<Vec<[f32; 3]>>,
    pub rgb_valid: Option<Vec<bool>>,
}

/// One column's placement inside a 256x256 BEV inference tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileEntry {
    pub lx: u16,
    pub ly: u16,
    pub col_idx: u32,
    pub is_home: bool,
}

/// A single 256x256 BEV tile with world tile coordinates `(tx, ty)`.
#[derive(Debug, Clone)]
pub struct BevTile {
    pub tx: i64,
    pub ty: i64,
    pub entries: Vec<TileEntry>,
}

#[inline]
pub fn cell_index(v: f64) -> i64 {
    (v / CELL).floor() as i64
}

/// Linear scale factor (meters per native CRS linear unit) for converting
/// US Survey Feet or International Feet coordinates into the 10 cm metric BEV frame.
pub fn meters_per_linear_unit(units: &str) -> f64 {
    match units.trim().to_ascii_lowercase().as_str() {
        "us-ft" | "us_ft" | "us-survey-foot" => 1200.0 / 3937.0,
        "ft" | "int-ft" | "foot" | "feet" => 0.3048,
        _ => 1.0,
    }
}

#[inline]
fn pack3(ix: i64, iy: i64, iz: i64) -> u64 {
    ((ix as u64) << (2 * BITS)) | ((iy as u64) << BITS) | (iz as u64)
}

#[inline]
fn pack2(ix: i64, iy: i64) -> u64 {
    ((ix as u64) << BITS) | (iy as u64)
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

/// Build a 10 cm `BevScene` matching `corridor/scene.py`.
pub fn build_bev_scene(points: &[BevPoint], include_rgb: bool) -> Result<BevScene> {
    if points.is_empty() {
        return Err(PccError::InvalidData("Point cloud has no points".into()));
    }

    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut min_z = f64::INFINITY;
    for p in points {
        if !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite() {
            return Err(PccError::InvalidData(
                "Point cloud contains non-finite coordinates".into(),
            ));
        }
        min_x = min_x.min(p.x);
        min_y = min_y.min(p.y);
        min_z = min_z.min(p.z);
    }

    let origin = [
        cell_index(min_x) - 1,
        cell_index(min_y) - 1,
        cell_index(min_z) - 1,
    ];
    let ox_m = origin[0] as f64 * CELL;
    let oy_m = origin[1] as f64 * CELL;
    let oz_m = origin[2] as f64 * CELL;
    let max_idx = (1i64 << BITS) - 1;

    struct VoxelAccum {
        n: f64,
        sx: f64,
        sy: f64,
        sz: f64,
        si: f64,
        szz: f64,
        top: f64,
        sr: f64,
        sg: f64,
        sb: f64,
    }

    let mut map: HashMap<u64, VoxelAccum> = HashMap::with_capacity(points.len().min(500_000));
    let any_rgb = include_rgb && points.iter().any(|p| p.rgb.is_some());

    for p in points {
        let ix = cell_index(p.x) - origin[0];
        let iy = cell_index(p.y) - origin[1];
        let iz = cell_index(p.z) - origin[2];
        if ix < 1 || iy < 1 || iz < 1 || ix >= max_idx || iy >= max_idx || iz >= max_idx {
            return Err(PccError::InvalidData(
                "Point cloud extent exceeds 21-bit 10 cm BEV grid (~209 km)".into(),
            ));
        }
        let lx = p.x - ox_m;
        let ly = p.y - oy_m;
        let lz = p.z - oz_m;
        let inten = if p.intensity.is_finite() {
            p.intensity
        } else {
            0.0
        };
        let [r, g, b] = p.rgb.unwrap_or([0.0, 0.0, 0.0]);
        let key = pack3(ix, iy, iz);
        map.entry(key)
            .and_modify(|v| {
                v.n += 1.0;
                v.sx += lx;
                v.sy += ly;
                v.sz += lz;
                v.si += inten;
                v.szz += lz * lz;
                if inten > v.top {
                    v.top = inten;
                }
                if any_rgb {
                    v.sr += r as f64;
                    v.sg += g as f64;
                    v.sb += b as f64;
                }
            })
            .or_insert(VoxelAccum {
                n: 1.0,
                sx: lx,
                sy: ly,
                sz: lz,
                si: inten,
                szz: lz * lz,
                top: inten,
                sr: if any_rgb { r as f64 } else { 0.0 },
                sg: if any_rgb { g as f64 } else { 0.0 },
                sb: if any_rgb { b as f64 } else { 0.0 },
            });
    }

    let mut entries: Vec<(u64, VoxelAccum)> = map.into_iter().collect();
    entries.sort_unstable_by_key(|(k, _)| *k);

    let nv = entries.len();
    let mask = ((1u64 << BITS) - 1) as i64;
    let mut voxel_ix = Vec::with_capacity(nv);
    let mut voxel_iy = Vec::with_capacity(nv);
    let mut voxel_iz = Vec::with_capacity(nv);
    let mut voxel_n = Vec::with_capacity(nv);
    let mut voxel_sx = Vec::with_capacity(nv);
    let mut voxel_sy = Vec::with_capacity(nv);
    let mut voxel_sz = Vec::with_capacity(nv);
    let mut voxel_si = Vec::with_capacity(nv);
    let mut voxel_szz = Vec::with_capacity(nv);
    let mut voxel_top = Vec::with_capacity(nv);
    let mut voxel_sr = any_rgb.then(|| Vec::with_capacity(nv));
    let mut voxel_sg = any_rgb.then(|| Vec::with_capacity(nv));
    let mut voxel_sb = any_rgb.then(|| Vec::with_capacity(nv));

    for (k, v) in entries {
        voxel_ix.push(((k >> (2 * BITS)) as i64) & mask);
        voxel_iy.push(((k >> BITS) as i64) & mask);
        voxel_iz.push((k as i64) & mask);
        voxel_n.push(v.n);
        voxel_sx.push(v.sx);
        voxel_sy.push(v.sy);
        voxel_sz.push(v.sz);
        voxel_si.push(v.si);
        voxel_szz.push(v.szz);
        voxel_top.push(v.top);
        if let (Some(sr), Some(sg), Some(sb)) = (&mut voxel_sr, &mut voxel_sg, &mut voxel_sb) {
            sr.push(v.sr);
            sg.push(v.sg);
            sb.push(v.sb);
        }
    }

    let columns = build_columns(
        origin,
        &voxel_ix,
        &voxel_iy,
        &voxel_iz,
        &voxel_n,
        &voxel_sx,
        &voxel_sy,
        &voxel_sz,
        &voxel_si,
        &voxel_szz,
        voxel_sr.as_deref(),
        voxel_sg.as_deref(),
        voxel_sb.as_deref(),
    );

    let mut column_of = vec![0usize; nv];
    let mut above = vec![0.0f64; nv];
    for (c, (&f, &l)) in columns.first.iter().zip(columns.last.iter()).enumerate() {
        let lvl = columns.level[c];
        for v in f..l {
            column_of[v] = c;
            above[v] = (voxel_iz[v] + origin[2]) as f64 * CELL - lvl;
        }
    }

    Ok(BevScene {
        origin,
        voxel_ix,
        voxel_iy,
        voxel_iz,
        voxel_n,
        voxel_sx,
        voxel_sy,
        voxel_sz,
        voxel_si,
        voxel_szz,
        voxel_top,
        voxel_sr,
        voxel_sg,
        voxel_sb,
        columns,
        column_of,
        above,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_columns(
    origin: [i64; 3],
    voxel_ix: &[i64],
    voxel_iy: &[i64],
    voxel_iz: &[i64],
    voxel_n: &[f64],
    voxel_sx: &[f64],
    voxel_sy: &[f64],
    voxel_sz: &[f64],
    voxel_si: &[f64],
    voxel_szz: &[f64],
    voxel_sr: Option<&[f64]>,
    voxel_sg: Option<&[f64]>,
    voxel_sb: Option<&[f64]>,
) -> BevColumns {
    let nv = voxel_ix.len();
    let mut first = Vec::new();
    for i in 0..nv {
        if i == 0 || voxel_ix[i] != voxel_ix[i - 1] || voxel_iy[i] != voxel_iy[i - 1] {
            first.push(i);
        }
    }
    let nc = first.len();
    let mut last = Vec::with_capacity(nc);
    for c in 0..nc {
        last.push(if c + 1 < nc { first[c + 1] } else { nv });
    }
    let ix: Vec<i64> = first.iter().map(|&i| voxel_ix[i]).collect();
    let iy: Vec<i64> = first.iter().map(|&i| voxel_iy[i]).collect();

    let mut low_idx = first.clone();
    let mut cols = populate_columns(
        origin, &first, &last, &ix, &iy, &low_idx, voxel_iz, voxel_n, voxel_sx, voxel_sy, voxel_sz,
        voxel_si, voxel_szz, voxel_sr, voxel_sg, voxel_sb,
    );

    let coarse = compute_level(origin, &cols.ix, &cols.iy, &cols.xyz);
    let mut advanced = false;
    let oz = origin[2] as f64;
    for c in 0..nc {
        if cols.xyz[c][2] < coarse[c] - VOXEL_LOW_REACH {
            let want_iz = (((coarse[c] - VOXEL_LOW_REACH) / CELL) - oz)
                .ceil()
                .max(0.0) as i64;
            let slice = &voxel_iz[first[c] + 1..last[c]];
            let rel = slice.partition_point(|&z| z < want_iz);
            let cand = first[c] + 1 + rel;
            if cand < last[c] {
                let cand_z = (voxel_iz[cand] as f64 + oz) * CELL;
                if cand_z <= coarse[c] + GROUND_REACH {
                    low_idx[c] = cand;
                    advanced = true;
                }
            }
        }
    }

    if advanced {
        cols = populate_columns(
            origin, &first, &last, &ix, &iy, &low_idx, voxel_iz, voxel_n, voxel_sx, voxel_sy,
            voxel_sz, voxel_si, voxel_szz, voxel_sr, voxel_sg, voxel_sb,
        );
    }

    let level = compute_level(origin, &cols.ix, &cols.iy, &cols.xyz);
    let ground: Vec<bool> = cols
        .xyz
        .iter()
        .zip(level.iter())
        .map(|(p, &lvl)| p[2] >= lvl - GROUND_BELOW_REACH && p[2] <= lvl + GROUND_REACH)
        .collect();
    cols.level = level;
    cols.ground = ground;
    cols
}

#[allow(clippy::too_many_arguments)]
fn populate_columns(
    origin: [i64; 3],
    first: &[usize],
    last: &[usize],
    ix: &[i64],
    iy: &[i64],
    low_idx: &[usize],
    voxel_iz: &[i64],
    voxel_n: &[f64],
    voxel_sx: &[f64],
    voxel_sy: &[f64],
    voxel_sz: &[f64],
    voxel_si: &[f64],
    voxel_szz: &[f64],
    voxel_sr: Option<&[f64]>,
    voxel_sg: Option<&[f64]>,
    voxel_sb: Option<&[f64]>,
) -> BevColumns {
    let nc = first.len();
    let nv = voxel_iz.len();
    let ox_m = origin[0] as f64 * CELL;
    let oy_m = origin[1] as f64 * CELL;
    let oz_m = origin[2] as f64 * CELL;
    let has_rgb = voxel_sr.is_some() && voxel_sg.is_some() && voxel_sb.is_some();

    let mut iz = Vec::with_capacity(nc);
    let mut n_vec = Vec::with_capacity(nc);
    let mut xyz = Vec::with_capacity(nc);
    let mut intensity = Vec::with_capacity(nc);
    let mut rough = Vec::with_capacity(nc);
    let mut rgb = has_rgb.then(|| Vec::with_capacity(nc));
    let mut rgb_valid = has_rgb.then(|| Vec::with_capacity(nc));

    for c in 0..nc {
        let lo = low_idx[c];
        let lo_iz = voxel_iz[lo];
        let second = (lo + 1).min(nv.saturating_sub(1));
        let joined = second < last[c] && voxel_iz[second] == lo_iz + 1;
        let extra = if joined { 1.0 } else { 0.0 };

        let n = voxel_n[lo] + extra * voxel_n[second];
        let sx = voxel_sx[lo] + extra * voxel_sx[second];
        let sy = voxel_sy[lo] + extra * voxel_sy[second];
        let sz = voxel_sz[lo] + extra * voxel_sz[second];
        let si = voxel_si[lo] + extra * voxel_si[second];
        let szz = voxel_szz[lo] + extra * voxel_szz[second];

        let mean_z = sz / n;
        iz.push(lo_iz);
        n_vec.push(n);
        xyz.push([sx / n + ox_m, sy / n + oy_m, mean_z + oz_m]);
        intensity.push(si / n);
        rough.push((szz / n - mean_z * mean_z).max(0.0).sqrt());

        if let (Some(sr), Some(sg), Some(sb), Some(rgb_out), Some(valid_out)) =
            (voxel_sr, voxel_sg, voxel_sb, &mut rgb, &mut rgb_valid)
        {
            let r = ((sr[lo] + extra * sr[second]) / n) as f32;
            let g = ((sg[lo] + extra * sg[second]) / n) as f32;
            let b = ((sb[lo] + extra * sb[second]) / n) as f32;
            valid_out.push(r > 0.0 || g > 0.0 || b > 0.0);
            rgb_out.push([r, g, b]);
        }
    }

    BevColumns {
        first: first.to_vec(),
        last: last.to_vec(),
        ix: ix.to_vec(),
        iy: iy.to_vec(),
        iz,
        n: n_vec,
        xyz,
        intensity,
        rough,
        level: vec![0.0; nc],
        ground: vec![false; nc],
        rgb,
        rgb_valid,
    }
}

fn compute_level(origin: [i64; 3], ix: &[i64], iy: &[i64], xyz: &[[f64; 3]]) -> Vec<f64> {
    let nc = ix.len();
    if nc == 0 {
        return Vec::new();
    }
    let ox_blk = origin[0].div_euclid(BLOCK);
    let oy_blk = origin[1].div_euclid(BLOCK);

    let mut col_bkey = Vec::with_capacity(nc);
    let mut order: Vec<usize> = (0..nc).collect();
    for c in 0..nc {
        let bx = (ix[c] + origin[0]).div_euclid(BLOCK) - ox_blk + 1;
        let by = (iy[c] + origin[1]).div_euclid(BLOCK) - oy_blk + 1;
        col_bkey.push(pack2(bx, by));
    }
    order.sort_unstable_by(|&a, &b| {
        col_bkey[a]
            .cmp(&col_bkey[b])
            .then_with(|| xyz[a][2].total_cmp(&xyz[b][2]))
    });

    let mut blocks: Vec<u64> = Vec::new();
    let mut low: Vec<f64> = Vec::new();
    let mut dense_block: Vec<bool> = Vec::new();
    let mut i = 0usize;
    while i < nc {
        let bk = col_bkey[order[i]];
        let start = i;
        while i < nc && col_bkey[order[i]] == bk {
            i += 1;
        }
        let size = i - start;
        let offset = ((size as f64) * LOW_SHARE) as usize;
        blocks.push(bk);
        low.push(xyz[order[start + offset.min(size - 1)]][2]);
        dense_block.push(size >= MIN_BLOCK_COLS);
    }

    let use_dense = dense_block.iter().any(|&d| d);
    let mask = ((1u64 << BITS) - 1) as i64;
    let n_blocks = blocks.len();
    let mut block_level = Vec::with_capacity(n_blocks);

    for b in 0..n_blocks {
        let bbx = ((blocks[b] >> BITS) as i64) & mask;
        let bby = (blocks[b] as i64) & mask;
        let mut nbr = [f64::INFINITY; 9];
        let mut cnt = 0usize;
        for dx in -1..=1 {
            for dy in -1..=1 {
                let nx = bbx + dx;
                let ny = bby + dy;
                if nx < 0 || ny < 0 {
                    continue;
                }
                let want = pack2(nx, ny);
                if let Ok(pos) = blocks.binary_search(&want) {
                    if !use_dense || dense_block[pos] {
                        nbr[cnt] = low[pos];
                        cnt += 1;
                    }
                }
            }
        }
        nbr[..cnt].sort_unstable_by(|a, b| a.total_cmp(b));
        let around = if cnt >= 3 {
            nbr[1]
        } else if cnt >= 1 {
            nbr[0]
        } else {
            low[b]
        };
        let bl = if low[b] >= around - BLOCK_DROP_REACH && low[b] <= around + OWN_REACH {
            low[b]
        } else {
            around
        };
        block_level.push(bl);
    }

    let mut out = Vec::with_capacity(nc);
    for &bk in &col_bkey {
        let pos = blocks.binary_search(&bk).unwrap_or(0);
        out.push(block_level[pos]);
    }
    out
}

pub use crate::bev_features::{
    build_channels, build_channels_with_intensity_mask, build_tiles, scale_intensity,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_corridor_points() -> Vec<BevPoint> {
        let mut pts = Vec::new();
        // Flat road deck 24 m x 10 m at z = 100.0 m with bright lane paint along y = 5.0 m.
        for ix in 0..240 {
            for iy in 0..100 {
                let x = 500_000.0 + ix as f64 * 0.10 + 0.05;
                let y = 4_900_000.0 + iy as f64 * 0.10 + 0.05;
                let is_paint = (iy == 50) || (iy == 51);
                pts.push(BevPoint {
                    x,
                    y,
                    z: 100.0,
                    intensity: if is_paint { 220.0 } else { 60.0 },
                    rgb: Some(if is_paint {
                        [0.9, 0.9, 0.9]
                    } else {
                        [0.2, 0.2, 0.2]
                    }),
                });
            }
        }
        // Add a vertical pole at (500_010.05, 4_900_008.05) from z = 100.5..105.0 m.
        for iz in 5..50 {
            pts.push(BevPoint {
                x: 500_010.05,
                y: 4_900_008.05,
                z: 100.0 + iz as f64 * 0.10,
                intensity: 180.0,
                rgb: Some([0.5, 0.5, 0.5]),
            });
        }
        // Add an isolated below-ground multipath outlier at z = 97.0 m.
        pts.push(BevPoint {
            x: 500_005.05,
            y: 4_900_005.05,
            z: 97.0,
            intensity: 10.0,
            rgb: Some([0.1, 0.1, 0.1]),
        });
        pts
    }

    #[test]
    fn bev_scene_bins_10cm_columns_and_rejects_below_ground_outlier() {
        let pts = synthetic_corridor_points();
        let scene = build_bev_scene(&pts, true).expect("scene build");
        assert_eq!(scene.columns.ix.len(), 240 * 100);
        // Almost every column should be classified as ground near z = 100.0, including the outlier column.
        let ground_count = scene.columns.ground.iter().filter(|&&g| g).count();
        assert_eq!(ground_count, 240 * 100);
        for &lvl in &scene.columns.level {
            assert!((lvl - 100.0).abs() < 0.15, "unexpected level {lvl}");
        }
    }

    #[test]
    fn scale_intensity_matches_percentile_and_fallback() {
        let vals: Vec<f64> = (1..=100).map(|v| v as f64).collect();
        let mask = vec![true; 100];
        let p50 = scale_intensity(&vals, &mask, 50.0, 15.0);
        assert!((p50 - 50.5).abs() < 1e-6, "p50={p50}");
        let small = vec![10.0, 20.0, 30.0];
        let small_mask = vec![true; 3];
        assert_eq!(scale_intensity(&small, &small_mask, 50.0, 15.0), 15.0);
    }

    #[test]
    fn build_channels_23ch_layout_for_v62() {
        let pts = synthetic_corridor_points();
        let scene = build_bev_scene(&pts, true).expect("scene");
        let (ch, n_ch) = build_channels(&scene, true, true);
        assert_eq!(n_ch, 23);
        assert_eq!(ch.len(), scene.columns.ix.len() * 23);

        // Locate the pole column at (500_010.05, 4_900_008.05) and verify above-ground bands + phys.
        let pole_col = scene
            .columns
            .xyz
            .iter()
            .position(|p| (p[0] - 500_010.05).abs() < 0.06 && (p[1] - 4_900_008.05).abs() < 0.06)
            .expect("pole column");
        let base = pole_col * 23;
        assert_eq!(ch[base], 1.0); // ground present
        assert!(ch[base + 6] > 0.5, "band 0.5-1.5m occupancy");
        assert!(ch[base + 8] > 0.5, "band 1.5-3.0m occupancy");
        assert!(ch[base + 14] > 0.4, "max height normalized");
        assert_eq!(ch[base + 18], 1.0); // rgb_valid mask
        assert!(ch[base + 21] > 0.0, "above_zmin phys channel");
        assert!(ch[base + 22] > 0.0, "sign_mean_intensity phys channel");
    }

    #[test]
    fn build_tiles_covers_every_column_exactly_once_as_home() {
        let pts = synthetic_corridor_points();
        let scene = build_bev_scene(&pts, false).expect("scene");
        let tiles = build_tiles(&scene);
        assert!(!tiles.is_empty());
        let mut home_hits = vec![0u32; scene.columns.ix.len()];
        for t in &tiles {
            for e in &t.entries {
                assert!((e.lx as usize) < TILE);
                assert!((e.ly as usize) < TILE);
                if e.is_home {
                    home_hits[e.col_idx as usize] += 1;
                }
            }
        }
        assert!(
            home_hits.iter().all(|&h| h == 1),
            "every column must have exactly 1 home tile"
        );
    }

    #[test]
    fn meters_per_linear_unit_maps_survey_int_metric_and_unknown() {
        let us_ft = 1200.0 / 3937.0;
        assert!((meters_per_linear_unit("us-ft") - us_ft).abs() < 1e-15);
        assert!((meters_per_linear_unit("US_FT") - us_ft).abs() < 1e-15);
        assert!((meters_per_linear_unit("us-survey-foot") - us_ft).abs() < 1e-15);
        assert!((meters_per_linear_unit("ft") - 0.3048).abs() < 1e-15);
        assert!((meters_per_linear_unit("int-ft") - 0.3048).abs() < 1e-15);
        assert!((meters_per_linear_unit("foot") - 0.3048).abs() < 1e-15);
        assert!((meters_per_linear_unit("feet") - 0.3048).abs() < 1e-15);
        assert_eq!(meters_per_linear_unit("m"), 1.0);
        assert_eq!(meters_per_linear_unit("unknown"), 1.0);
        assert_eq!(meters_per_linear_unit(""), 1.0);
    }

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
