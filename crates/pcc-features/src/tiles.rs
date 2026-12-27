//! Overlapping 256x256 BEV tile partitioner (stride 192, margin 32) matching `corridor/bev.py`.

use crate::scene::BevScene;
use crate::spec::{MARGIN, STRIDE, TILE};
use std::collections::HashMap;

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

/// Partition columns into overlapping 256x256 BEV tiles (stride 192, margin 32) matching `corridor/bev.py`.
pub fn build_tiles(scene: &BevScene) -> Vec<BevTile> {
    let cols = &scene.columns;
    let nc = cols.ix.len();
    if nc == 0 {
        return Vec::new();
    }

    let ox = scene.origin[0];
    let oy = scene.origin[1];
    let stride = STRIDE as i64;
    let margin = MARGIN as i64;
    let tile_i = TILE as i64;

    let mut home_xy: Vec<(i64, i64)> = Vec::with_capacity(nc);
    let mut unique_tiles: Vec<(i64, i64)> = Vec::new();
    for c in 0..nc {
        let ax = cols.ix[c] + ox;
        let ay = cols.iy[c] + oy;
        let hx = (ax - margin).div_euclid(stride);
        let hy = (ay - margin).div_euclid(stride);
        home_xy.push((hx, hy));
        unique_tiles.push((hx, hy));
    }
    unique_tiles.sort_unstable();
    unique_tiles.dedup();

    let mut tile_map: HashMap<(i64, i64), usize> = HashMap::with_capacity(unique_tiles.len());
    let mut tiles: Vec<BevTile> = Vec::with_capacity(unique_tiles.len());
    for (idx, &(tx, ty)) in unique_tiles.iter().enumerate() {
        tile_map.insert((tx, ty), idx);
        tiles.push(BevTile {
            tx,
            ty,
            entries: Vec::new(),
        });
    }

    for (c, &(hx, hy)) in home_xy.iter().enumerate() {
        let ax = cols.ix[c] + ox;
        let ay = cols.iy[c] + oy;
        for sx in -1..=1 {
            for sy in -1..=1 {
                let tx = hx + sx;
                let ty = hy + sy;
                let lx = ax - tx * stride;
                let ly = ay - ty * stride;
                if (0..tile_i).contains(&lx) && (0..tile_i).contains(&ly) {
                    if let Some(&tid) = tile_map.get(&(tx, ty)) {
                        tiles[tid].entries.push(TileEntry {
                            lx: lx as u16,
                            ly: ly as u16,
                            col_idx: c as u32,
                            is_home: sx == 0 && sy == 0,
                        });
                    }
                }
            }
        }
    }

    tiles
}
