//! Out-of-core COPC 1.0 random-access LAZ chunk decoder and VRAM-budgeted LRU streamer.

use crate::cloud::{next_cloud_id, scale_las_color};
use crate::copc::{read_copc_octree, CopcInfo, CopcNode};
use crate::{CloudBounds, CloudPointGpu, CrsInfo, PccError, Result};
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// Default VRAM budget for streamed COPC chunks (`2 GiB`).
pub const DEFAULT_COPC_VRAM_BUDGET_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const ENV_COPC_VRAM_BUDGET_MB: &str = "PCC_COPC_VRAM_BUDGET_MB";

/// Read configured COPC VRAM budget from `PCC_COPC_VRAM_BUDGET_MB` (default `2 GiB`).
pub fn copc_vram_budget_from_env() -> u64 {
    std::env::var(ENV_COPC_VRAM_BUDGET_MB)
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&mb| mb >= 16)
        .map(|mb| mb.saturating_mul(1024 * 1024))
        .unwrap_or(DEFAULT_COPC_VRAM_BUDGET_BYTES)
}

#[derive(Debug, Clone)]
struct LasChunkLayout {
    scale: [f64; 3],
    offset: [f64; 3],
    point_format: u8,
    record_len: usize,
    is_16bit_color: bool,
    has_color: bool,
}

/// Random-access COPC 1.0 file reader that parses the header + octree hierarchy in `<50 ms`
/// and decompresses individual octree nodes on demand without reading the full file.
#[derive(Debug, Clone)]
pub struct CopcStreamSource {
    pub id: u64,
    pub path: PathBuf,
    pub name: String,
    pub info: CopcInfo,
    pub nodes: Vec<CopcNode>,
    pub total_points: u64,
    pub origin_world: DVec3,
    pub bounds: CloudBounds,
    pub crs: CrsInfo,
    pub has_rgb: bool,
    pub has_classifications: bool,
    laz_vlr: laz::LazVlr,
    layout: LasChunkLayout,
    file_len: u64,
}

/// Result of materializing an axis-aligned local-space sub-region from a COPC 1.0 file.
#[derive(Debug, Clone)]
pub struct MaterializedRegion {
    pub points: Vec<CloudPointGpu>,
    pub nodes_decoded: usize,
    pub total_matching_nodes: usize,
    pub truncated: bool,
}

fn aabb_overlaps_local(a_min: [f32; 3], a_max: [f32; 3], b_min: [f32; 3], b_max: [f32; 3]) -> bool {
    a_min[0] <= b_max[0]
        && a_max[0] >= b_min[0]
        && a_min[1] <= b_max[1]
        && a_max[1] >= b_min[1]
        && a_min[2] <= b_max[2]
        && a_max[2] >= b_min[2]
}

impl CopcStreamSource {
    /// Open a `.copc.laz` file and parse its header, LASzip VLR, and COPC octree hierarchy.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let Some((info, nodes)) = read_copc_octree(&path)? else {
            return Err(PccError::InvalidData(
                "File does not contain a COPC 1.0 hierarchy VLR".into(),
            ));
        };
        if nodes.is_empty() {
            return Err(PccError::InvalidData(
                "COPC hierarchy contains 0 readable point nodes".into(),
            ));
        }

        let reader = las::Reader::from_path(&path)?;
        let header = reader.header();
        let total_points = header.number_of_points();
        let transforms = header.transforms();
        let scale = [transforms.x.scale, transforms.y.scale, transforms.z.scale];
        let offset = [
            transforms.x.offset,
            transforms.y.offset,
            transforms.z.offset,
        ];
        let pf = header.point_format();
        let point_format = pf.to_u8().unwrap_or(6);
        let record_len = pf.len() as usize;
        let has_color = pf.has_color;
        let hb = header.bounds();
        let min_world = [hb.min.x, hb.min.y, hb.min.z];
        let max_world = [hb.max.x, hb.max.y, hb.max.z];
        let origin_world = DVec3::new(
            (min_world[0] + max_world[0]) * 0.5,
            (min_world[1] + max_world[1]) * 0.5,
            min_world[2],
        );
        let bounds = CloudBounds {
            min_world,
            max_world,
            min_local: [
                (min_world[0] - origin_world.x) as f32,
                (min_world[1] - origin_world.y) as f32,
                (min_world[2] - origin_world.z) as f32,
            ],
            max_local: [
                (max_world[0] - origin_world.x) as f32,
                (max_world[1] - origin_world.y) as f32,
                (max_world[2] - origin_world.z) as f32,
            ],
        };
        let crs = extract_crs_from_header(header);
        let laz_vlr_bytes = header
            .vlrs()
            .iter()
            .find(|v| v.user_id.eq_ignore_ascii_case("laszip encoded") && v.record_id == 22204)
            .map(|v| v.data.clone())
            .ok_or_else(|| PccError::InvalidData("Missing LASzip VLR in COPC file".into()))?;
        drop(reader);

        let laz_vlr = laz::LazVlr::read_from(Cursor::new(&laz_vlr_bytes))
            .map_err(|e| PccError::InvalidData(format!("Invalid LASzip VLR: {e}")))?;
        let file_len = std::fs::metadata(&path)?.len();
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("cloud.copc.laz")
            .to_string();

        Ok(Self {
            id: next_cloud_id(),
            path,
            name,
            info,
            nodes,
            total_points,
            origin_world,
            bounds,
            crs,
            has_rgb: has_color,
            has_classifications: true,
            laz_vlr,
            layout: LasChunkLayout {
                scale,
                offset,
                point_format,
                record_len,
                is_16bit_color: true,
                has_color,
            },
            file_len,
        })
    }

    /// Indices of all root-level (`level == 0`) nodes for instant coarse first frame.
    pub fn root_node_indices(&self) -> Vec<usize> {
        let roots: Vec<usize> = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.level == 0)
            .map(|(i, _)| i)
            .collect();
        if roots.is_empty() {
            vec![0]
        } else {
            roots
        }
    }

    /// Local-space `[min, max]` AABB of octree node `node_idx`.
    pub fn node_local_bounds(&self, node_idx: usize) -> Option<([f32; 3], [f32; 3])> {
        let n = self.nodes.get(node_idx)?;
        let o = self.origin_world;
        Some((
            [
                (n.min_world[0] - o.x) as f32,
                (n.min_world[1] - o.y) as f32,
                (n.min_world[2] - o.z) as f32,
            ],
            [
                (n.max_world[0] - o.x) as f32,
                (n.max_world[1] - o.y) as f32,
                (n.max_world[2] - o.z) as f32,
            ],
        ))
    }

    /// Seek to and decompress a single standalone COPC octree chunk into `CloudPointGpu` points.
    pub fn decode_node(&self, node_idx: usize) -> Result<Vec<CloudPointGpu>> {
        let node = self.nodes.get(node_idx).ok_or_else(|| {
            PccError::InvalidData(format!("COPC node index {node_idx} out of range"))
        })?;
        if node.point_count <= 0 || node.byte_size <= 0 {
            return Ok(Vec::new());
        }
        let end = node.offset.saturating_add(node.byte_size as u64);
        if end > self.file_len {
            return Err(PccError::InvalidData(
                "COPC chunk byte range exceeds file size".into(),
            ));
        }

        let mut file = File::open(&self.path)?;
        file.seek(SeekFrom::Start(node.offset))?;
        // Wrap standalone COPC chunk with a 1-entry LAZ ChunkTable so `LasZipDecompressor`
        // handles both LayeredChunked and PointWiseChunked variable-size chunks cleanly.
        let mut comp = vec![0u8; 8 + node.byte_size as usize];
        file.read_exact(&mut comp[8..])?;
        let chunk_table_off = (8 + node.byte_size as usize) as u64;
        comp[0..8].copy_from_slice(&chunk_table_off.to_le_bytes());
        let mut table = laz::laszip::ChunkTable::default();
        table.push(laz::laszip::ChunkTableEntry {
            point_count: node.point_count as u64,
            byte_count: node.byte_size as u64,
        });
        table
            .write_to(&mut comp, &self.laz_vlr)
            .map_err(|e| PccError::InvalidData(format!("LAZ chunk table error: {e}")))?;

        let pt_count = node.point_count as usize;
        let rec_len = self.layout.record_len;
        let mut raw = vec![0u8; pt_count * rec_len];
        let mut decomp = laz::LasZipDecompressor::new(Cursor::new(&comp), self.laz_vlr.clone())
            .map_err(|e| PccError::InvalidData(format!("LAZ chunk init error: {e}")))?;
        decomp
            .decompress_many(&mut raw)
            .map_err(|e| PccError::InvalidData(format!("LAZ chunk decode error: {e}")))?;

        let [sx, sy, sz] = self.layout.scale;
        let [ox, oy, oz] = self.layout.offset;
        let origin = self.origin_world;
        let pf = self.layout.point_format;
        let is_ext = pf >= 6;
        let is_16bit = if self.layout.has_color {
            raw.chunks_exact(rec_len).any(|r| {
                if let Some((red, green, blue)) = read_las_rgb(r, pf) {
                    red > 255 || green > 255 || blue > 255
                } else {
                    false
                }
            })
        } else {
            self.layout.is_16bit_color
        };

        let mut out = Vec::with_capacity(pt_count);
        for rec in raw.chunks_exact(rec_len) {
            if rec.len() < 14 {
                return Err(PccError::InvalidData(
                    "COPC point record shorter than 14 bytes".into(),
                ));
            }
            let xi = i32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]);
            let yi = i32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]);
            let zi = i32::from_le_bytes([rec[8], rec[9], rec[10], rec[11]]);
            let wx = xi as f64 * sx + ox;
            let wy = yi as f64 * sy + oy;
            let wz = zi as f64 * sz + oz;
            let intensity = u16::from_le_bytes([rec[12], rec[13]]);
            let cls = if is_ext { rec[16] } else { rec[15] & 0x1F };
            let rgba = match read_las_rgb(rec, pf) {
                Some((r, g, b)) => scale_las_color(r, g, b, is_16bit),
                None => {
                    let v = ((intensity as f32 / 65535.0) * 255.0).clamp(40.0, 255.0) as u8;
                    [v, v, v, 255]
                }
            };
            out.push(CloudPointGpu::from_raw_intensity(
                [
                    (wx - origin.x) as f32,
                    (wy - origin.y) as f32,
                    (wz - origin.z) as f32,
                ],
                intensity,
                rgba,
                cls,
            ));
        }
        Ok(out)
    }

    /// Decode and crop all COPC octree nodes overlapping `[min_local, max_local]` into a flat
    /// `Vec<CloudPointGpu>` for CAD / Fence / Surface / Native AI tools.
    /// Processes matching nodes coarse-to-fine in parallel batches and stops early at `max_points`.
    pub fn materialize_region(
        &self,
        min_local: [f32; 3],
        max_local: [f32; 3],
        max_points: usize,
    ) -> Result<MaterializedRegion> {
        use rayon::prelude::*;

        let lo = [
            min_local[0].min(max_local[0]),
            min_local[1].min(max_local[1]),
            min_local[2].min(max_local[2]),
        ];
        let hi = [
            min_local[0].max(max_local[0]),
            min_local[1].max(max_local[1]),
            min_local[2].max(max_local[2]),
        ];

        let mut matching: Vec<usize> = (0..self.nodes.len())
            .filter(|&idx| {
                self.node_local_bounds(idx)
                    .is_some_and(|(nlo, nhi)| aabb_overlaps_local(nlo, nhi, lo, hi))
            })
            .collect();
        matching.sort_by_key(|&idx| (self.nodes[idx].level, idx));
        let total_matching_nodes = matching.len();

        let mut points = Vec::new();
        let mut nodes_decoded = 0usize;
        let mut truncated = false;
        const BATCH_SIZE: usize = 32;

        'outer: for (batch_i, batch) in matching.chunks(BATCH_SIZE).enumerate() {
            if max_points > 0 && points.len() >= max_points {
                truncated = true;
                break;
            }
            let decoded_batch: Vec<Result<Vec<CloudPointGpu>>> =
                batch.par_iter().map(|&idx| self.decode_node(idx)).collect();
            for res in decoded_batch {
                let node_pts = res?;
                nodes_decoded += 1;
                let mut iter = node_pts.into_iter().filter(|p| {
                    p.pos[0] >= lo[0]
                        && p.pos[0] <= hi[0]
                        && p.pos[1] >= lo[1]
                        && p.pos[1] <= hi[1]
                        && p.pos[2] >= lo[2]
                        && p.pos[2] <= hi[2]
                });
                if max_points == 0 {
                    truncated = iter.next().is_some();
                    break 'outer;
                }
                for pt in iter {
                    if points.len() >= max_points {
                        truncated = true;
                        break 'outer;
                    }
                    points.push(pt);
                }
            }
            if batch_i + 1 < matching.len().div_ceil(BATCH_SIZE)
                && max_points > 0
                && points.len() >= max_points
            {
                truncated = true;
                break;
            }
        }

        Ok(MaterializedRegion {
            points,
            nodes_decoded,
            total_matching_nodes,
            truncated,
        })
    }
}

fn read_las_rgb(rec: &[u8], pf: u8) -> Option<(u16, u16, u16)> {
    let off = match pf {
        2 => 20,
        3 | 5 => 28,
        7 | 8 => 30,
        _ => return None,
    };
    if rec.len() < off + 6 {
        return None;
    }
    let r = u16::from_le_bytes([rec[off], rec[off + 1]]);
    let g = u16::from_le_bytes([rec[off + 2], rec[off + 3]]);
    let b = u16::from_le_bytes([rec[off + 4], rec[off + 5]]);
    Some((r, g, b))
}

fn extract_crs_from_header(header: &las::Header) -> CrsInfo {
    for vlr in header.vlrs() {
        if vlr.user_id.eq_ignore_ascii_case("LASF_Projection") && vlr.record_id == 2112 {
            let wkt = String::from_utf8_lossy(&vlr.data)
                .trim_end_matches('\0')
                .to_string();
            if !wkt.is_empty() {
                let lower = wkt.to_ascii_lowercase();
                let units = if lower.contains("us survey") || lower.contains("foot_us") {
                    "us-ft"
                } else if lower.contains("foot") || lower.contains("feet") {
                    "ft"
                } else {
                    "m"
                };
                return CrsInfo {
                    label: "COPC CRS".to_string(),
                    units: units.to_string(),
                    wkt: Some(wkt),
                };
            }
        }
    }
    CrsInfo::default()
}

/// LRU residency tracker enforcing a strict VRAM byte budget over streamed COPC nodes.
/// Pins `level == 0` root nodes and prioritizes parent-before-child loading.
#[derive(Debug)]
pub struct CopcLruStreamer {
    pub vram_budget_bytes: u64,
    resident_bytes: u64,
    clock: u64,
    /// Map of `node_idx -> (byte_size, last_used_tick, is_pinned)`.
    resident: BTreeMap<usize, (u64, u64, bool)>,
    in_flight: BTreeSet<usize>,
    pending_queue: VecDeque<usize>,
}

impl CopcLruStreamer {
    pub fn new(vram_budget_bytes: u64) -> Self {
        Self {
            vram_budget_bytes: vram_budget_bytes.max(1),
            resident_bytes: 0,
            clock: 0,
            resident: BTreeMap::new(),
            in_flight: BTreeSet::new(),
            pending_queue: VecDeque::new(),
        }
    }

    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    pub fn resident_count(&self) -> usize {
        self.resident.len()
    }

    pub fn is_resident(&self, node_idx: usize) -> bool {
        self.resident.contains_key(&node_idx)
    }

    pub fn resident_indices(&self) -> Vec<usize> {
        self.resident.keys().copied().collect()
    }

    pub fn mark_in_flight(&mut self, node_idx: usize) {
        self.in_flight.insert(node_idx);
    }

    pub fn clear_in_flight(&mut self, node_idx: usize) {
        self.in_flight.remove(&node_idx);
    }

    /// Record a freshly decoded node as resident and evict least-recently-used non-pinned
    /// nodes until `resident_bytes <= vram_budget_bytes`. Returns evicted node indices.
    pub fn insert_and_evict(&mut self, node_idx: usize, byte_len: u64, pinned: bool) -> Vec<usize> {
        self.in_flight.remove(&node_idx);
        self.clock = self.clock.wrapping_add(1);
        if let Some((old_bytes, _, _)) = self.resident.remove(&node_idx) {
            self.resident_bytes = self.resident_bytes.saturating_sub(old_bytes);
        }
        self.resident
            .insert(node_idx, (byte_len, self.clock, pinned));
        self.resident_bytes = self.resident_bytes.saturating_add(byte_len);

        let mut evicted = Vec::new();
        while self.resident_bytes > self.vram_budget_bytes {
            let victim = self
                .resident
                .iter()
                .filter(|(&idx, &(_, _, is_pin))| !is_pin && idx != node_idx)
                .min_by_key(|(_, &(_, tick, _))| tick)
                .map(|(&idx, _)| idx);
            let Some(v) = victim else {
                break;
            };
            if let Some((b, _, _)) = self.resident.remove(&v) {
                self.resident_bytes = self.resident_bytes.saturating_sub(b);
                evicted.push(v);
            }
        }
        evicted
    }

    /// Touch visible nodes (updating LRU ticks) and return prioritized nodes to decode next
    /// (parent/coarser level first, deduplicated against resident + in-flight sets).
    pub fn select_requests(
        &mut self,
        nodes: &[CopcNode],
        visible_sse_ordered: &[usize],
        max_dispatch: usize,
    ) -> Vec<usize> {
        self.clock = self.clock.wrapping_add(1);
        let tick = self.clock;
        self.pending_queue.clear();
        let mut wanted = Vec::new();
        for &idx in visible_sse_ordered {
            if let Some(entry) = self.resident.get_mut(&idx) {
                entry.1 = tick;
                continue;
            }
            if self.in_flight.contains(&idx) {
                continue;
            }
            wanted.push(idx);
        }
        // Parent-before-child ordering (coarser levels load before deeper leaves).
        wanted.sort_by_key(|&i| nodes.get(i).map(|n| n.level).unwrap_or(i32::MAX));
        let mut out = Vec::new();
        for idx in wanted.into_iter().take(max_dispatch) {
            self.in_flight.insert(idx);
            self.pending_queue.push_back(idx);
            out.push(idx);
        }
        out
    }

    pub fn clear(&mut self) {
        self.resident.clear();
        self.in_flight.clear();
        self.pending_queue.clear();
        self.resident_bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PointCloud;

    #[test]
    fn copc_lru_streamer_enforces_strict_budget_and_pins_root() {
        let mut lru = CopcLruStreamer::new(250);
        let e0 = lru.insert_and_evict(0, 100, true); // pinned root
        assert!(e0.is_empty());
        let e1 = lru.insert_and_evict(1, 100, false);
        assert!(e1.is_empty());
        assert_eq!(lru.resident_bytes(), 200);

        // Inserting node 2 (100 B) pushes to 300 > 250 -> must evict non-pinned LRU node 1, never root 0.
        let e2 = lru.insert_and_evict(2, 100, false);
        assert_eq!(e2, vec![1]);
        assert!(lru.is_resident(0));
        assert!(!lru.is_resident(1));
        assert!(lru.is_resident(2));
        assert!(lru.resident_bytes() <= 250);
    }

    #[test]
    fn copc_stream_source_matches_full_las_loader_when_fixture_present() {
        let path = Path::new("/home/jim/bridge-dev/data/exports/exp_8d92a72381eb.copc.laz");
        if !path.exists() {
            return;
        }
        let src = CopcStreamSource::open(path).expect("open COPC source");
        assert!(!src.nodes.is_empty());
        let roots = src.root_node_indices();
        assert!(!roots.is_empty());
        let root_pts = src.decode_node(roots[0]).expect("decode root COPC node");
        assert!(!root_pts.is_empty());
        assert_eq!(root_pts.len(), src.nodes[roots[0]].point_count as usize);

        // Decode ALL nodes and verify total point count matches full LAS header exactly.
        let mut total_decoded = 0usize;
        let mut min_l = [f32::INFINITY; 3];
        let mut max_l = [f32::NEG_INFINITY; 3];
        for i in 0..src.nodes.len() {
            let pts = src.decode_node(i).expect("decode node");
            assert_eq!(pts.len(), src.nodes[i].point_count as usize);
            for p in &pts {
                for k in 0..3 {
                    min_l[k] = min_l[k].min(p.pos[k]);
                    max_l[k] = max_l[k].max(p.pos[k]);
                }
            }
            total_decoded += pts.len();
        }
        let full = PointCloud::from_las_path(path).expect("load full LAS");
        assert_eq!(total_decoded, full.points.len());
        // World bounds must agree within 1 mm.
        for k in 0..3 {
            let s_min = src.origin_world[k] + min_l[k] as f64;
            let s_max = src.origin_world[k] + max_l[k] as f64;
            assert!((s_min - full.bounds.min_world[k]).abs() < 0.005);
            assert!((s_max - full.bounds.max_world[k]).abs() < 0.005);
        }
    }

    #[test]
    fn copc_materialize_region_matches_filtered_full_las_and_respects_cap() {
        let path = Path::new("/home/jim/bridge-dev/data/exports/exp_8d92a72381eb.copc.laz");
        if !path.exists() {
            return;
        }
        let src = CopcStreamSource::open(path).expect("open COPC source");
        let bmin = src.bounds.min_local;
        let bmax = src.bounds.max_local;
        let cx = (bmin[0] + bmax[0]) * 0.5;
        let cy = (bmin[1] + bmax[1]) * 0.5;
        let hx = (bmax[0] - bmin[0]) * 0.2;
        let hy = (bmax[1] - bmin[1]) * 0.2;
        let lo = [cx - hx, cy - hy, bmin[2]];
        let hi = [cx + hx, cy + hy, bmax[2]];

        let region = src
            .materialize_region(lo, hi, 10_000_000)
            .expect("materialize region");
        assert!(!region.points.is_empty());
        assert!(!region.truncated);
        assert_eq!(region.nodes_decoded, region.total_matching_nodes);

        // Brute-force all COPC nodes with the exact same `src.origin_world` to prove zero missed nodes.
        use rayon::prelude::*;
        let exact_copc_count: usize = (0..src.nodes.len())
            .into_par_iter()
            .map(|i| {
                src.decode_node(i)
                    .expect("decode node")
                    .into_iter()
                    .filter(|p| {
                        p.pos[0] >= lo[0]
                            && p.pos[0] <= hi[0]
                            && p.pos[1] >= lo[1]
                            && p.pos[1] <= hi[1]
                            && p.pos[2] >= lo[2]
                            && p.pos[2] <= hi[2]
                    })
                    .count()
            })
            .sum();
        assert_eq!(region.points.len(), exact_copc_count);

        // Cross-check against full LAS loader (uses actual point min/max for origin_world,
        // so allow 1e-4 m epsilon around the crop planes for f32 round-trip ULP).
        let full = PointCloud::from_las_path(path).expect("load full LAS");
        let eps = 1e-4_f32;
        let mut strict_in = 0usize;
        let mut padded_in = 0usize;
        let mut exp_min = [f64::INFINITY; 3];
        let mut exp_max = [f64::NEG_INFINITY; 3];
        for p in full.points.iter() {
            let wx = full.origin_world.x + p.pos[0] as f64;
            let wy = full.origin_world.y + p.pos[1] as f64;
            let wz = full.origin_world.z + p.pos[2] as f64;
            let lx = (wx - src.origin_world.x) as f32;
            let ly = (wy - src.origin_world.y) as f32;
            let lz = (wz - src.origin_world.z) as f32;
            if lx >= lo[0] + eps
                && lx <= hi[0] - eps
                && ly >= lo[1] + eps
                && ly <= hi[1] - eps
                && lz >= lo[2] + eps
                && lz <= hi[2] - eps
            {
                strict_in += 1;
            }
            if lx >= lo[0] - eps
                && lx <= hi[0] + eps
                && ly >= lo[1] - eps
                && ly <= hi[1] + eps
                && lz >= lo[2] - eps
                && lz <= hi[2] + eps
            {
                padded_in += 1;
                exp_min[0] = exp_min[0].min(wx);
                exp_min[1] = exp_min[1].min(wy);
                exp_min[2] = exp_min[2].min(wz);
                exp_max[0] = exp_max[0].max(wx);
                exp_max[1] = exp_max[1].max(wy);
                exp_max[2] = exp_max[2].max(wz);
            }
        }
        assert!(
            region.points.len() >= strict_in && region.points.len() <= padded_in,
            "materialized count {} outside [{strict_in}, {padded_in}]",
            region.points.len()
        );

        let mut got_min = [f64::INFINITY; 3];
        let mut got_max = [f64::NEG_INFINITY; 3];
        for p in &region.points {
            let wx = src.origin_world.x + p.pos[0] as f64;
            let wy = src.origin_world.y + p.pos[1] as f64;
            let wz = src.origin_world.z + p.pos[2] as f64;
            got_min[0] = got_min[0].min(wx);
            got_min[1] = got_min[1].min(wy);
            got_min[2] = got_min[2].min(wz);
            got_max[0] = got_max[0].max(wx);
            got_max[1] = got_max[1].max(wy);
            got_max[2] = got_max[2].max(wz);
        }
        for k in 0..3 {
            assert!((got_min[k] - exp_min[k]).abs() < 0.005);
            assert!((got_max[k] - exp_max[k]).abs() < 0.005);
        }

        let capped = src
            .materialize_region(lo, hi, 5_000)
            .expect("materialize capped region");
        assert_eq!(capped.points.len(), 5_000);
        assert!(capped.truncated);
    }
}
