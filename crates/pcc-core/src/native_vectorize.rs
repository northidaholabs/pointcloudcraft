//! Pure-Rust vectorization of 12-channel BEV probabilities into R12 3D DXF layers,
//! `PCCASPR1` ASPRS classification grids, Glass-Box `qa_flags.json`, and SHA-256 `receipt.json`.

use crate::asprs_grid::{AsprsGrid, ASPRS_GRID_MAGIC};
use crate::bev::{meters_per_linear_unit, BevScene, CELL};
use crate::license::LicenseAttribution;
use crate::{DxfDocument, PointCloud, QaQueue, Receipt, Result};
use serde_json::json;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;

pub const NUM_PROBS: usize = 12;
pub const CH_OTHER: usize = 0;
pub const CH_ROAD: usize = 1;
pub const CH_PAINT: usize = 2;
pub const CH_POLE: usize = 3;
pub const CH_SIGN: usize = 4;
pub const CH_SIDEWALK: usize = 5;
pub const CH_CROSSWALK: usize = 6;
pub const CH_MEDIAN: usize = 7;
pub const CH_SIGNAL: usize = 8;
pub const CH_FENCE_BARRIER: usize = 9;
pub const CH_BUILDING: usize = 10;
pub const CH_VEGETATION: usize = 11;

const POLE_THRESH: f32 = 0.90;
const POLE_QA_MIN: f32 = 0.60;
const POLE_MIN_CELLS: usize = 4;
const POLE_MERGE_DIST_M: f64 = 2.0;

const SIGN_THRESH: f32 = 0.70;
const SIGN_QA_MIN: f32 = 0.50;
const SIGN_MIN_CELLS: usize = 3;

const SIGNAL_THRESH: f32 = 0.70;
const SIGNAL_QA_MIN: f32 = 0.50;
const SIGNAL_MIN_CELLS: usize = 3;

const ROAD_THRESH: f32 = 0.50;
const PAINT_THRESH: f32 = 0.50;
const SIDEWALK_THRESH: f32 = 0.50;
const CROSSWALK_THRESH: f32 = 0.50;
const FENCE_THRESH: f32 = 0.55;
const BUILDING_THRESH: f32 = 0.55;
const VEGETATION_THRESH: f32 = 0.50;

const GROUND_DZ_THRESHOLD_M: f64 = 0.30;
const LOW_VEG_DZ_THRESHOLD_M: f64 = 1.50;
const MED_VEG_DZ_THRESHOLD_M: f64 = 3.00;

/// Summary of vectorized 3D CAD and ASPRS outputs from native ONNX extraction.
#[derive(Debug, Clone)]
pub struct NativeVectorSummary {
    pub polyline_count: usize,
    pub point_count: usize,
    pub qa_flag_count: usize,
    pub classified_points: usize,
    pub asprs_classes: Vec<u8>,
}

struct PointDetection {
    layer: &'static str,
    kind: &'static str,
    pos: [f64; 3],
    confidence: f32,
}

/// Convert per-column 12-channel BEV probabilities (`n_cols * 12`) into R12 3D DXF,
/// `PCCASPR1` ASPRS grid, `qa_flags.json`, and SHA-256 `receipt.json`.
#[allow(clippy::too_many_arguments)]
pub fn vectorize_bev_outputs(
    scene: &BevScene,
    probs: &[f32],
    cloud: &PointCloud,
    out_dxf: &Path,
    out_qa: &Path,
    out_asprs_grid: &Path,
    out_receipt: &Path,
    model_version: &str,
) -> Result<NativeVectorSummary> {
    vectorize_bev_outputs_with_license(
        scene,
        probs,
        cloud,
        out_dxf,
        out_qa,
        out_asprs_grid,
        out_receipt,
        model_version,
        None,
    )
}

/// Convert per-column 12-channel BEV probabilities into R12 3D DXF, ASPRS grid, QA JSON,
/// and SHA-256 receipt, embedding license attribution in the DXF `999` header and receipt
/// when a verified offline license is active.
#[allow(clippy::too_many_arguments)]
pub fn vectorize_bev_outputs_with_license(
    scene: &BevScene,
    probs: &[f32],
    cloud: &PointCloud,
    out_dxf: &Path,
    out_qa: &Path,
    out_asprs_grid: &Path,
    out_receipt: &Path,
    model_version: &str,
    license: Option<&LicenseAttribution>,
) -> Result<NativeVectorSummary> {
    vectorize_bev_outputs_with_license_and_topo(
        scene,
        probs,
        cloud,
        out_dxf,
        out_qa,
        out_asprs_grid,
        out_receipt,
        model_version,
        license,
        None,
    )
}

/// Same as `vectorize_bev_outputs_with_license`, optionally running Stage-2 `TopoPatchNet`
/// ONNX inference (`topo_head_onnx`) along `PAVEMENT_EDGE` to emit `ADA_CURB_RAMP` &
/// `STORM_INLET` DXF block inserts and QA flags.
#[allow(clippy::too_many_arguments)]
pub fn vectorize_bev_outputs_with_license_and_topo(
    scene: &BevScene,
    probs: &[f32],
    cloud: &PointCloud,
    out_dxf: &Path,
    out_qa: &Path,
    out_asprs_grid: &Path,
    out_receipt: &Path,
    model_version: &str,
    license: Option<&LicenseAttribution>,
    topo_head_source: Option<crate::topo_head::TopoModelSource<'_>>,
) -> Result<NativeVectorSummary> {
    let nc = scene.columns.ix.len();
    let mut cell_to_col: HashMap<(i64, i64), usize> = HashMap::with_capacity(nc);
    for c in 0..nc {
        cell_to_col.insert((scene.columns.ix[c], scene.columns.iy[c]), c);
    }

    let meters_per_unit = meters_per_linear_unit(&cloud.crs.units);
    let units_per_meter = 1.0 / meters_per_unit;
    let mut doc = DxfDocument {
        header_comment: license.map(LicenseAttribution::dxf_comment),
        ..DxfDocument::default()
    };
    let mut qa_items: Vec<serde_json::Value> = Vec::new();

    // 1. Road boundary polylines -> PAVEMENT_EDGE
    let road_cells: HashSet<(i64, i64)> = (0..nc)
        .filter(|&c| {
            let p = &probs[c * NUM_PROBS..(c + 1) * NUM_PROBS];
            p[CH_ROAD] + p[CH_PAINT] + p[CH_CROSSWALK] >= ROAD_THRESH
        })
        .map(|c| (scene.columns.ix[c], scene.columns.iy[c]))
        .collect();
    add_boundary_polylines(
        &road_cells,
        &cell_to_col,
        scene,
        "PAVEMENT_EDGE",
        12,
        units_per_meter,
        &mut doc,
    )?;

    // 2. Lane markings -> MARKING
    let paint_cells: HashSet<(i64, i64)> = (0..nc)
        .filter(|&c| probs[c * NUM_PROBS + CH_PAINT] >= PAINT_THRESH)
        .map(|c| (scene.columns.ix[c], scene.columns.iy[c]))
        .collect();
    add_chain_polylines(
        &paint_cells,
        &cell_to_col,
        scene,
        "MARKING",
        6,
        units_per_meter,
        &mut doc,
    )?;

    // 3. Sidewalk edges -> SIDEWALK_EDGE
    let sidewalk_cells: HashSet<(i64, i64)> = (0..nc)
        .filter(|&c| probs[c * NUM_PROBS + CH_SIDEWALK] >= SIDEWALK_THRESH)
        .map(|c| (scene.columns.ix[c], scene.columns.iy[c]))
        .collect();
    add_boundary_polylines(
        &sidewalk_cells,
        &cell_to_col,
        scene,
        "SIDEWALK_EDGE",
        10,
        units_per_meter,
        &mut doc,
    )?;

    // 4. Crosswalks -> CROSSWALK
    let crosswalk_cells: HashSet<(i64, i64)> = (0..nc)
        .filter(|&c| probs[c * NUM_PROBS + CH_CROSSWALK] >= CROSSWALK_THRESH)
        .map(|c| (scene.columns.ix[c], scene.columns.iy[c]))
        .collect();
    add_boundary_polylines(
        &crosswalk_cells,
        &cell_to_col,
        scene,
        "CROSSWALK",
        8,
        units_per_meter,
        &mut doc,
    )?;

    // 5. Fence / barrier -> FENCE_BARRIER
    let fence_cells: HashSet<(i64, i64)> = (0..nc)
        .filter(|&c| probs[c * NUM_PROBS + CH_FENCE_BARRIER] >= FENCE_THRESH)
        .map(|c| (scene.columns.ix[c], scene.columns.iy[c]))
        .collect();
    add_chain_polylines(
        &fence_cells,
        &cell_to_col,
        scene,
        "FENCE_BARRIER",
        8,
        units_per_meter,
        &mut doc,
    )?;

    // 6. Building footprints -> BUILDING_FOOTPRINT
    let building_cells: HashSet<(i64, i64)> = (0..nc)
        .filter(|&c| probs[c * NUM_PROBS + CH_BUILDING] >= BUILDING_THRESH)
        .map(|c| (scene.columns.ix[c], scene.columns.iy[c]))
        .collect();
    add_boundary_polylines(
        &building_cells,
        &cell_to_col,
        scene,
        "BUILDING_FOOTPRINT",
        16,
        units_per_meter,
        &mut doc,
    )?;

    // 7. Vertical point features: POLE, SIGN, SIGNAL + low-confidence QA flags
    let poles = extract_point_components(
        scene,
        probs,
        &cell_to_col,
        CH_POLE,
        POLE_QA_MIN,
        POLE_MIN_CELLS,
        POLE_MERGE_DIST_M,
        "POLE",
        "pole",
    );
    for mut d in poles {
        d.pos = scale_xyz(d.pos, units_per_meter);
        if d.confidence >= POLE_THRESH {
            doc.add_point(d.layer, d.pos)?;
        } else {
            qa_items.push(qa_flag_json(&d));
        }
    }

    let signs = extract_point_components(
        scene,
        probs,
        &cell_to_col,
        CH_SIGN,
        SIGN_QA_MIN,
        SIGN_MIN_CELLS,
        POLE_MERGE_DIST_M,
        "SIGN",
        "sign",
    );
    for mut d in signs {
        d.pos = scale_xyz(d.pos, units_per_meter);
        if d.confidence >= SIGN_THRESH {
            doc.add_point(d.layer, d.pos)?;
        } else {
            qa_items.push(qa_flag_json(&d));
        }
    }

    let signals = extract_point_components(
        scene,
        probs,
        &cell_to_col,
        CH_SIGNAL,
        SIGNAL_QA_MIN,
        SIGNAL_MIN_CELLS,
        POLE_MERGE_DIST_M,
        "SIGNAL",
        "signal",
    );
    for mut d in signals {
        d.pos = scale_xyz(d.pos, units_per_meter);
        if d.confidence >= SIGNAL_THRESH {
            doc.add_point(d.layer, d.pos)?;
        } else {
            qa_items.push(qa_flag_json(&d));
        }
    }

    // Optional Stage-2 TopoPatchNet ONNX inference -> ADA_CURB_RAMP & STORM_INLET DXF blocks
    if let Some(topo_source) = topo_head_source {
        let guide_m: Vec<Vec<[f64; 3]>> = doc
            .polylines
            .iter()
            .filter(|p| p.layer == "PAVEMENT_EDGE")
            .map(|p| {
                p.vertices
                    .iter()
                    .map(|&v| scale_xyz(v, meters_per_unit))
                    .collect()
            })
            .collect();
        match crate::topo_head::detect_scene_topo_assets_from_source(
            scene,
            topo_source,
            &guide_m,
            crate::topo_head::TOPO_QA_MIN_CONF,
            crate::topo_head::TOPO_STRIDE_M,
        ) {
            Ok(dets) => {
                for det in dets {
                    let pos = scale_xyz(det.pos_m, units_per_meter);
                    if det.confidence >= crate::topo_head::TOPO_MIN_CONF {
                        doc.add_point(det.layer, pos)?;
                    } else {
                        qa_items.push(json!({
                            "layer": det.layer,
                            "kind": det.cad_block,
                            "x": pos[0],
                            "y": pos[1],
                            "z": pos[2],
                            "confidence": det.confidence,
                        }));
                    }
                }
            }
            Err(err) => {
                eprintln!("[pcc-native] topo_head skipped: {err}");
            }
        }
    }

    // Write R12 3D DXF
    if let Some(parent) = out_dxf.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    doc.write_dxf(out_dxf)?;

    // Write Glass-Box qa_flags.json
    let qa_payload = json!({
        "model_version": model_version,
        "flagged": qa_items,
    });
    std::fs::write(out_qa, serde_json::to_string_pretty(&qa_payload)?)?;

    // Build and write PCCASPR1 ASPRS grid + per-point ASPRS class array
    let grid = build_asprs_grid_scaled(scene, probs, meters_per_unit);
    write_asprs_grid_file(&grid, out_asprs_grid)?;
    let (asprs_classes, classified_points) = classify_cloud_points(cloud, &grid);

    // Load QA queue and write SHA-256 provenance receipt.json
    let qa_queue = QaQueue::from_corridor_qa_json(out_qa, cloud.origin_world)?;
    Receipt::build_and_write_with_model_and_license(
        cloud,
        out_dxf,
        &qa_queue,
        out_receipt,
        model_version,
        license.map(|l| l.licensed_to.as_str()),
        license.map(|l| l.license_id.as_str()),
    )?;

    Ok(NativeVectorSummary {
        polyline_count: doc.polylines.len(),
        point_count: doc.points.len(),
        qa_flag_count: qa_queue.flags.len(),
        classified_points,
        asprs_classes,
    })
}

fn qa_flag_json(d: &PointDetection) -> serde_json::Value {
    json!({
        "layer": d.layer,
        "kind": d.kind,
        "x": d.pos[0],
        "y": d.pos[1],
        "z": d.pos[2],
        "confidence": d.confidence,
    })
}

#[inline]
fn scale_xyz(p: [f64; 3], factor: f64) -> [f64; 3] {
    [p[0] * factor, p[1] * factor, p[2] * factor]
}

/// Build a `PCCASPR1` `AsprsGrid` from BEV columns and 12-channel probabilities in meters.
pub fn build_asprs_grid(scene: &BevScene, probs: &[f32]) -> AsprsGrid {
    build_asprs_grid_scaled(scene, probs, 1.0)
}

/// Build a `PCCASPR1` `AsprsGrid` scaled back into the cloud's native CRS linear units.
pub fn build_asprs_grid_scaled(scene: &BevScene, probs: &[f32], meters_per_unit: f64) -> AsprsGrid {
    let nc = scene.columns.ix.len();
    let inv_scale = 1.0 / meters_per_unit;
    let ox_m = scene.origin[0] as f64 * CELL;
    let oy_m = scene.origin[1] as f64 * CELL;
    let oz_m = scene.origin[2] as f64 * CELL;
    let mut cells = HashMap::with_capacity(nc);

    for c in 0..nc {
        let p = &probs[c * NUM_PROBS..(c + 1) * NUM_PROBS];
        let road_p = p[CH_ROAD] + p[CH_PAINT] + p[CH_CROSSWALK];
        let ground_cls: u8 = if road_p >= ROAD_THRESH {
            11 // ASPRS Road Surface
        } else if scene.columns.ground[c] {
            2 // ASPRS Ground
        } else {
            1 // Unassigned
        };

        let above_cls: u8 = if p[CH_POLE] >= 0.70 || p[CH_SIGN] >= 0.70 || p[CH_SIGNAL] >= 0.70 {
            15 // Pole / Sign / Signal
        } else if p[CH_BUILDING] >= BUILDING_THRESH {
            6 // Building
        } else if p[CH_VEGETATION] >= VEGETATION_THRESH {
            5 // Vegetation (height-sliced to 3/4/5 per point)
        } else {
            1 // Unassigned
        };

        let ground_z_rel = ((scene.columns.level[c] - oz_m) * inv_scale) as f32;
        cells.insert(
            (scene.columns.ix[c] as i32, scene.columns.iy[c] as i32),
            (ground_z_rel, ground_cls, above_cls),
        );
    }

    AsprsGrid {
        cell_size_m: (CELL * inv_scale) as f32,
        origin_x: ox_m * inv_scale,
        origin_y: oy_m * inv_scale,
        origin_z: oz_m * inv_scale,
        cells,
    }
}

/// Serialize an `AsprsGrid` into the exact `PCCASPR1` binary format expected by `AsprsGrid::from_bytes`.
pub fn write_asprs_grid_file(grid: &AsprsGrid, path: &Path) -> Result<()> {
    let count = grid.cells.len() as u32;
    let mut buf = Vec::with_capacity(40 + grid.cells.len() * 14);
    buf.extend_from_slice(ASPRS_GRID_MAGIC);
    buf.extend_from_slice(&grid.cell_size_m.to_le_bytes());
    buf.extend_from_slice(&grid.origin_x.to_le_bytes());
    buf.extend_from_slice(&grid.origin_y.to_le_bytes());
    buf.extend_from_slice(&grid.origin_z.to_le_bytes());
    buf.extend_from_slice(&count.to_le_bytes());
    for (&(ix, iy), &(gz, g_cls, a_cls)) in &grid.cells {
        buf.extend_from_slice(&ix.to_le_bytes());
        buf.extend_from_slice(&iy.to_le_bytes());
        buf.extend_from_slice(&gz.to_le_bytes());
        buf.push(g_cls);
        buf.push(a_cls);
    }
    std::fs::write(path, buf)?;
    Ok(())
}

/// Compute per-point ASPRS classification array matching `apply_asprs_grid_to_cloud`.
pub fn classify_cloud_points(cloud: &PointCloud, grid: &AsprsGrid) -> (Vec<u8>, usize) {
    let o = cloud.origin_world;
    let inv_cell = 1.0 / grid.cell_size_m as f64;
    let meters_per_unit = meters_per_linear_unit(&cloud.crs.units);
    let mut classes = Vec::with_capacity(cloud.points.len());
    let mut classified = 0usize;
    for pt in cloud.points.iter() {
        let wx = o.x + pt.pos[0] as f64;
        let wy = o.y + pt.pos[1] as f64;
        let wz = o.z + pt.pos[2] as f64;
        let ix = ((wx - grid.origin_x) * inv_cell).floor() as i32;
        let iy = ((wy - grid.origin_y) * inv_cell).floor() as i32;
        let cls = if let Some(&(gz, g_cls, a_cls)) = grid.cells.get(&(ix, iy)) {
            let dz_m = (wz - (grid.origin_z + gz as f64)) * meters_per_unit;
            if dz_m <= GROUND_DZ_THRESHOLD_M {
                g_cls
            } else if a_cls == 5 {
                if dz_m < LOW_VEG_DZ_THRESHOLD_M {
                    3
                } else if dz_m < MED_VEG_DZ_THRESHOLD_M {
                    4
                } else {
                    5
                }
            } else {
                a_cls
            }
        } else {
            1
        };
        if cls >= 2 {
            classified += 1;
        }
        classes.push(cls);
    }
    (classes, classified)
}

#[allow(clippy::too_many_arguments)]
fn extract_point_components(
    scene: &BevScene,
    probs: &[f32],
    cell_to_col: &HashMap<(i64, i64), usize>,
    channel: usize,
    min_thresh: f32,
    min_cells: usize,
    merge_dist_m: f64,
    layer: &'static str,
    kind: &'static str,
) -> Vec<PointDetection> {
    let nc = scene.columns.ix.len();
    let active: HashSet<(i64, i64)> = (0..nc)
        .filter(|&c| probs[c * NUM_PROBS + channel] >= min_thresh)
        .map(|c| (scene.columns.ix[c], scene.columns.iy[c]))
        .collect();

    let components = connected_components_8(&active);
    let mut raw: Vec<PointDetection> = Vec::new();
    for comp in components {
        if comp.len() < min_cells {
            continue;
        }
        let mut sx = 0.0f64;
        let mut sy = 0.0f64;
        let mut sz = 0.0f64;
        let mut wsum = 0.0f64;
        let mut max_p = 0.0f32;
        for cell in &comp {
            if let Some(&c) = cell_to_col.get(cell) {
                let p = probs[c * NUM_PROBS + channel];
                let w = p as f64;
                sx += scene.columns.xyz[c][0] * w;
                sy += scene.columns.xyz[c][1] * w;
                sz += scene.columns.level[c] * w;
                wsum += w;
                if p > max_p {
                    max_p = p;
                }
            }
        }
        if wsum > 0.0 {
            raw.push(PointDetection {
                layer,
                kind,
                pos: [sx / wsum, sy / wsum, sz / wsum],
                confidence: max_p,
            });
        }
    }

    // Greedy confidence-ordered NMS merge within `merge_dist_m` (2.0 m for poles/signs/signals).
    raw.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    let merge_sq = merge_dist_m * merge_dist_m;
    let mut merged: Vec<PointDetection> = Vec::new();
    for cand in raw {
        let too_close = merged.iter().any(|kept| {
            let dx = kept.pos[0] - cand.pos[0];
            let dy = kept.pos[1] - cand.pos[1];
            dx * dx + dy * dy <= merge_sq
        });
        if !too_close {
            merged.push(cand);
        }
    }
    merged
}

fn add_boundary_polylines(
    cells: &HashSet<(i64, i64)>,
    cell_to_col: &HashMap<(i64, i64), usize>,
    scene: &BevScene,
    layer: &str,
    min_cells: usize,
    units_per_meter: f64,
    doc: &mut DxfDocument,
) -> Result<()> {
    let mut boundary: HashSet<(i64, i64)> = HashSet::new();
    for &(ix, iy) in cells {
        let is_edge = !cells.contains(&(ix - 1, iy))
            || !cells.contains(&(ix + 1, iy))
            || !cells.contains(&(ix, iy - 1))
            || !cells.contains(&(ix, iy + 1));
        if is_edge {
            boundary.insert((ix, iy));
        }
    }
    add_chain_polylines(
        &boundary,
        cell_to_col,
        scene,
        layer,
        min_cells,
        units_per_meter,
        doc,
    )
}

fn add_chain_polylines(
    cells: &HashSet<(i64, i64)>,
    cell_to_col: &HashMap<(i64, i64), usize>,
    scene: &BevScene,
    layer: &str,
    min_cells: usize,
    units_per_meter: f64,
    doc: &mut DxfDocument,
) -> Result<()> {
    for comp in connected_components_8(cells) {
        if comp.len() < min_cells {
            continue;
        }
        let ordered = order_cell_chain(&comp);
        let pts: Vec<[f64; 3]> = ordered
            .iter()
            .filter_map(|cell| cell_to_col.get(cell))
            .map(|&c| {
                [
                    scene.columns.xyz[c][0],
                    scene.columns.xyz[c][1],
                    scene.columns.level[c],
                ]
            })
            .collect();
        let simplified = simplify_rdp_3d(&pts, 0.15);
        if simplified.len() >= 2 {
            let scaled = if (units_per_meter - 1.0).abs() > f64::EPSILON {
                simplified
                    .into_iter()
                    .map(|p| scale_xyz(p, units_per_meter))
                    .collect()
            } else {
                simplified
            };
            doc.add_polyline(layer, scaled, false)?;
        }
    }
    Ok(())
}

fn connected_components_8(cells: &HashSet<(i64, i64)>) -> Vec<Vec<(i64, i64)>> {
    let mut visited: HashSet<(i64, i64)> = HashSet::with_capacity(cells.len());
    let mut sorted: Vec<(i64, i64)> = cells.iter().copied().collect();
    sorted.sort_unstable();

    let mut comps = Vec::new();
    let mut q = VecDeque::new();
    for seed in sorted {
        if !visited.insert(seed) {
            continue;
        }
        let mut comp = Vec::new();
        q.push_back(seed);
        while let Some((x, y)) = q.pop_front() {
            comp.push((x, y));
            for dx in -1..=1 {
                for dy in -1..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nb = (x + dx, y + dy);
                    if cells.contains(&nb) && visited.insert(nb) {
                        q.push_back(nb);
                    }
                }
            }
        }
        comps.push(comp);
    }
    comps
}

/// Order a connected component of 2D grid cells into a greedy nearest-neighbor chain.
fn order_cell_chain(comp: &[(i64, i64)]) -> Vec<(i64, i64)> {
    if comp.len() <= 2 {
        return comp.to_vec();
    }
    let set: HashSet<(i64, i64)> = comp.iter().copied().collect();
    // Start from an endpoint (lowest degree) for open chains, or min-coordinate cell for loops.
    let start = comp
        .iter()
        .copied()
        .min_by_key(|&(x, y)| {
            let mut deg = 0u8;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    if (dx != 0 || dy != 0) && set.contains(&(x + dx, y + dy)) {
                        deg += 1;
                    }
                }
            }
            (deg, x, y)
        })
        .unwrap_or(comp[0]);

    let mut remaining = set;
    remaining.remove(&start);
    let mut chain = Vec::with_capacity(comp.len());
    chain.push(start);
    let mut cur = start;

    while !remaining.is_empty() {
        let mut best: Option<(i64, i64)> = None;
        let mut best_d2 = i64::MAX;
        for dx in -2..=2 {
            for dy in -2..=2 {
                let cand = (cur.0 + dx, cur.1 + dy);
                if remaining.contains(&cand) {
                    let d2 = dx * dx + dy * dy;
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best = Some(cand);
                    }
                }
            }
        }
        let Some(next) = best else {
            break;
        };
        remaining.remove(&next);
        chain.push(next);
        cur = next;
    }
    chain
}

/// Ramer-Douglas-Peucker 3D polyline simplification.
fn simplify_rdp_3d(pts: &[[f64; 3]], eps: f64) -> Vec<[f64; 3]> {
    if pts.len() <= 2 {
        return pts.to_vec();
    }
    let mut keep = vec![false; pts.len()];
    keep[0] = true;
    keep[pts.len() - 1] = true;
    let eps_sq = eps * eps;
    let mut stack = vec![(0usize, pts.len() - 1)];

    while let Some((a, b)) = stack.pop() {
        if b <= a + 1 {
            continue;
        }
        let pa = pts[a];
        let pb = pts[b];
        let ab = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let ab_len_sq = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];

        let mut max_d2 = 0.0f64;
        let mut max_i = a;
        for (i, p) in pts.iter().enumerate().take(b).skip(a + 1) {
            let ap = [p[0] - pa[0], p[1] - pa[1], p[2] - pa[2]];
            let t = if ab_len_sq > 1e-12 {
                ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / ab_len_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let dx = ap[0] - t * ab[0];
            let dy = ap[1] - t * ab[1];
            let dz = ap[2] - t * ab[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 > max_d2 {
                max_d2 = d2;
                max_i = i;
            }
        }
        if max_d2 > eps_sq {
            keep[max_i] = true;
            stack.push((a, max_i));
            stack.push((max_i, b));
        }
    }

    pts.iter()
        .enumerate()
        .filter_map(|(i, &p)| keep[i].then_some(p))
        .collect()
}
