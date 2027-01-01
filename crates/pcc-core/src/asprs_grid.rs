use crate::{DxfDocument, PccError, PointCloud, Result};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

/// Magic header for PointCloudCraft ASPRS 2.5D classification grid files (`*-asprs-grid.bin`).
pub const ASPRS_GRID_MAGIC: &[u8; 8] = b"PCCASPR1";
/// Fixed little-endian binary header length in bytes.
pub const ASPRS_GRID_HEADER_BYTES: usize = 40;
/// Fixed little-endian binary record length in bytes (`<iifBB`).
pub const ASPRS_GRID_RECORD_BYTES: usize = 14;
/// Maximum allowed cell record count to guard against corrupt/malicious headers.
pub const ASPRS_GRID_MAX_RECORDS: u32 = 50_000_000;

const GROUND_DZ_THRESHOLD_M: f64 = 0.30;
const LOW_VEG_DZ_THRESHOLD_M: f64 = 1.50;
const MED_VEG_DZ_THRESHOLD_M: f64 = 3.00;
const WIRE_MIN_DZ_M: f64 = 2.00;
const WIRE_MAX_DIST_M: f64 = 0.40;
const POLE_MAX_DIST_2D_M: f64 = 0.60;

/// 2.5D ASPRS classification grid loaded from a `PCCASPR1` (`*-asprs-grid.bin`) file.
#[derive(Debug, Clone)]
pub struct AsprsGrid {
    pub cell_size_m: f32,
    pub origin_x: f64,
    pub origin_y: f64,
    pub origin_z: f64,
    /// Map from `(ix, iy)` grid indices to `(ground_z_rel, ground_cls, above_cls)`.
    pub cells: HashMap<(i32, i32), (f32, u8, u8)>,
}

fn read_le_bytes<const N: usize>(slice: &[u8]) -> Result<[u8; N]> {
    slice
        .try_into()
        .map_err(|_| PccError::InvalidData(format!("Expected {N} bytes in ASPRS grid record")))
}

impl AsprsGrid {
    /// Parse a `PCCASPR1` binary buffer with strict header and bounds validation.
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        if data.len() < ASPRS_GRID_HEADER_BYTES {
            return Err(PccError::InvalidData(format!(
                "ASPRS grid file too small ({} bytes; expected at least {})",
                data.len(),
                ASPRS_GRID_HEADER_BYTES
            )));
        }
        if &data[0..8] != ASPRS_GRID_MAGIC {
            return Err(PccError::InvalidData(
                "Invalid ASPRS grid magic (expected PCCASPR1)".into(),
            ));
        }

        let cell_size_m = f32::from_le_bytes(read_le_bytes::<4>(&data[8..12])?);
        if !cell_size_m.is_finite() || cell_size_m <= 0.0 {
            return Err(PccError::InvalidData(format!(
                "Invalid ASPRS grid cell_size_m: {}",
                cell_size_m
            )));
        }

        let origin_x = f64::from_le_bytes(read_le_bytes::<8>(&data[12..20])?);
        let origin_y = f64::from_le_bytes(read_le_bytes::<8>(&data[20..28])?);
        let origin_z = f64::from_le_bytes(read_le_bytes::<8>(&data[28..36])?);
        if !origin_x.is_finite() || !origin_y.is_finite() || !origin_z.is_finite() {
            return Err(PccError::InvalidData(
                "ASPRS grid origin coordinates must be finite".into(),
            ));
        }

        let count = u32::from_le_bytes(read_le_bytes::<4>(&data[36..40])?);
        if count > ASPRS_GRID_MAX_RECORDS {
            return Err(PccError::InvalidData(format!(
                "ASPRS grid record count {} exceeds maximum {}",
                count, ASPRS_GRID_MAX_RECORDS
            )));
        }

        let expected_len =
            ASPRS_GRID_HEADER_BYTES as u64 + (count as u64) * (ASPRS_GRID_RECORD_BYTES as u64);
        if (data.len() as u64) != expected_len {
            return Err(PccError::InvalidData(format!(
                "ASPRS grid byte length mismatch (got {}, expected {} for {} records)",
                data.len(),
                expected_len,
                count
            )));
        }

        let mut cells = HashMap::with_capacity(count as usize);
        let (chunks, _) = data[ASPRS_GRID_HEADER_BYTES..].as_chunks::<ASPRS_GRID_RECORD_BYTES>();
        for chunk in chunks {
            let ix = i32::from_le_bytes(read_le_bytes::<4>(&chunk[0..4])?);
            let iy = i32::from_le_bytes(read_le_bytes::<4>(&chunk[4..8])?);
            let ground_z = f32::from_le_bytes(read_le_bytes::<4>(&chunk[8..12])?);
            if !ground_z.is_finite() {
                return Err(PccError::InvalidData(format!(
                    "ASPRS grid cell ({}, {}) has non-finite ground_z",
                    ix, iy
                )));
            }
            let ground_cls = chunk[12];
            let above_cls = chunk[13];
            cells.insert((ix, iy), (ground_z, ground_cls, above_cls));
        }

        Ok(Self {
            cell_size_m,
            origin_x,
            origin_y,
            origin_z,
            cells,
        })
    }

    /// Load and validate a `PCCASPR1` (`*-asprs-grid.bin`) file from disk.
    pub fn from_path(path: &Path) -> Result<Self> {
        let meta = std::fs::metadata(path)?;
        let max_bytes = ASPRS_GRID_HEADER_BYTES as u64
            + (ASPRS_GRID_MAX_RECORDS as u64) * (ASPRS_GRID_RECORD_BYTES as u64);
        if meta.len() > max_bytes {
            return Err(PccError::InvalidData(format!(
                "ASPRS grid file size {} exceeds maximum allowed {} bytes",
                meta.len(),
                max_bytes
            )));
        }
        let bytes = std::fs::read(path)?;
        Self::from_bytes(&bytes)
    }
}

struct WireSegment {
    a: [f64; 3],
    ab: [f64; 3],
    ab_len_sq: f64,
    min: [f64; 3],
    max: [f64; 3],
}

impl WireSegment {
    fn new(a: [f64; 3], b: [f64; 3], pad: f64) -> Self {
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ab_len_sq = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        Self {
            a,
            ab,
            ab_len_sq,
            min: [
                a[0].min(b[0]) - pad,
                a[1].min(b[1]) - pad,
                a[2].min(b[2]) - pad,
            ],
            max: [
                a[0].max(b[0]) + pad,
                a[1].max(b[1]) + pad,
                a[2].max(b[2]) + pad,
            ],
        }
    }

    #[inline]
    fn contains_aabb(&self, x: f64, y: f64, z: f64) -> bool {
        x >= self.min[0]
            && x <= self.max[0]
            && y >= self.min[1]
            && y <= self.max[1]
            && z >= self.min[2]
            && z <= self.max[2]
    }

    #[inline]
    fn dist_sq_to_point(&self, x: f64, y: f64, z: f64) -> f64 {
        let ap = [x - self.a[0], y - self.a[1], z - self.a[2]];
        let t = if self.ab_len_sq > 1e-12 {
            ((ap[0] * self.ab[0] + ap[1] * self.ab[1] + ap[2] * self.ab[2]) / self.ab_len_sq)
                .clamp(0.0, 1.0)
        } else {
            0.0
        };
        let dx = ap[0] - t * self.ab[0];
        let dy = ap[1] - t * self.ab[1];
        let dz = ap[2] - t * self.ab[2];
        dx * dx + dy * dy + dz * dz
    }
}

struct DxfOverlayIndex {
    wire_segments: Vec<WireSegment>,
    wire_min: [f64; 3],
    wire_max: [f64; 3],
    wire_max_dist: f64,
    pole_xy: Vec<[f64; 2]>,
    pole_min: [f64; 2],
    pole_max: [f64; 2],
    pole_max_dist_2d: f64,
}

impl DxfOverlayIndex {
    fn from_dxf(doc: Option<&DxfDocument>, units_per_meter: f64) -> Self {
        let mut wire_segments = Vec::new();
        let mut wire_min = [f64::INFINITY; 3];
        let mut wire_max = [f64::NEG_INFINITY; 3];
        let mut pole_xy = Vec::new();
        let mut pole_min = [f64::INFINITY; 2];
        let mut pole_max = [f64::NEG_INFINITY; 2];
        let wire_max_dist = WIRE_MAX_DIST_M * units_per_meter;
        let pole_max_dist_2d = POLE_MAX_DIST_2D_M * units_per_meter;

        if let Some(dxf) = doc {
            for pl in &dxf.polylines {
                let upper = pl.layer.to_ascii_uppercase();
                if upper != "OVERHEAD_WIRE" && !upper.contains("WIRE") {
                    continue;
                }
                for pair in pl.vertices.windows(2) {
                    let seg = WireSegment::new(pair[0], pair[1], wire_max_dist);
                    for i in 0..3 {
                        wire_min[i] = wire_min[i].min(seg.min[i]);
                        wire_max[i] = wire_max[i].max(seg.max[i]);
                    }
                    wire_segments.push(seg);
                }
                if pl.closed && pl.vertices.len() >= 3 {
                    if let Some(&last) = pl.vertices.last() {
                        let seg = WireSegment::new(last, pl.vertices[0], wire_max_dist);
                        for i in 0..3 {
                            wire_min[i] = wire_min[i].min(seg.min[i]);
                            wire_max[i] = wire_max[i].max(seg.max[i]);
                        }
                        wire_segments.push(seg);
                    }
                }
            }

            for pt in &dxf.points {
                let upper = pt.layer.to_ascii_uppercase();
                if matches!(upper.as_str(), "POLE" | "SIGN" | "SUGGEST_POLE") {
                    let xy = [pt.pos[0], pt.pos[1]];
                    pole_min[0] = pole_min[0].min(xy[0] - pole_max_dist_2d);
                    pole_min[1] = pole_min[1].min(xy[1] - pole_max_dist_2d);
                    pole_max[0] = pole_max[0].max(xy[0] + pole_max_dist_2d);
                    pole_max[1] = pole_max[1].max(xy[1] + pole_max_dist_2d);
                    pole_xy.push(xy);
                }
            }
        }

        Self {
            wire_segments,
            wire_min,
            wire_max,
            wire_max_dist,
            pole_xy,
            pole_min,
            pole_max,
            pole_max_dist_2d,
        }
    }

    #[inline]
    fn near_wire(&self, x: f64, y: f64, z: f64) -> bool {
        if self.wire_segments.is_empty()
            || x < self.wire_min[0]
            || x > self.wire_max[0]
            || y < self.wire_min[1]
            || y > self.wire_max[1]
            || z < self.wire_min[2]
            || z > self.wire_max[2]
        {
            return false;
        }
        let max_sq = self.wire_max_dist * self.wire_max_dist;
        self.wire_segments
            .iter()
            .any(|seg| seg.contains_aabb(x, y, z) && seg.dist_sq_to_point(x, y, z) <= max_sq)
    }

    #[inline]
    fn near_pole(&self, x: f64, y: f64) -> bool {
        if self.pole_xy.is_empty()
            || x < self.pole_min[0]
            || x > self.pole_max[0]
            || y < self.pole_min[1]
            || y > self.pole_max[1]
        {
            return false;
        }
        let max_sq = self.pole_max_dist_2d * self.pole_max_dist_2d;
        self.pole_xy.iter().any(|p| {
            let dx = x - p[0];
            let dy = y - p[1];
            dx * dx + dy * dy <= max_sq
        })
    }
}

/// Apply an `AsprsGrid` (and optional DXF overlay refinement for overhead wires and poles)
/// to every point in `cloud` in parallel.
///
/// Updates `cloud.has_classifications = classified_count > 0` and returns the number of points
/// with ASPRS classification `>= 2`.
pub fn apply_asprs_grid_to_cloud(
    cloud: &mut PointCloud,
    grid: &AsprsGrid,
    overlay_dxf: Option<&DxfDocument>,
) -> usize {
    let origin = cloud.origin_world;
    let inv_cell = 1.0 / (grid.cell_size_m as f64);
    let meters_per_unit = crate::bev::meters_per_linear_unit(&cloud.crs.units);
    let overlay = DxfOverlayIndex::from_dxf(overlay_dxf, 1.0 / meters_per_unit);
    let points = Arc::make_mut(&mut cloud.points);

    let classified_count: usize = points
        .par_iter_mut()
        .map(|pt| {
            let world_x = origin.x + pt.pos[0] as f64;
            let world_y = origin.y + pt.pos[1] as f64;
            let world_z = origin.z + pt.pos[2] as f64;

            let ix = ((world_x - grid.origin_x) * inv_cell).floor() as i32;
            let iy = ((world_y - grid.origin_y) * inv_cell).floor() as i32;

            if let Some(&(ground_z, ground_cls, above_cls)) = grid.cells.get(&(ix, iy)) {
                let dz_m = (world_z - (grid.origin_z + ground_z as f64)) * meters_per_unit;
                let mut cls = if dz_m <= GROUND_DZ_THRESHOLD_M {
                    ground_cls
                } else if above_cls == 5 {
                    if dz_m < LOW_VEG_DZ_THRESHOLD_M {
                        3
                    } else if dz_m < MED_VEG_DZ_THRESHOLD_M {
                        4
                    } else {
                        5
                    }
                } else {
                    above_cls
                };

                if dz_m >= WIRE_MIN_DZ_M && overlay.near_wire(world_x, world_y, world_z) {
                    cls = 14;
                } else if dz_m > GROUND_DZ_THRESHOLD_M && overlay.near_pole(world_x, world_y) {
                    cls = 15;
                }

                pt.set_classification(cls);
            }

            usize::from(pt.classification() >= 2)
        })
        .sum();

    cloud.has_classifications = classified_count > 0;
    classified_count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CloudBounds, CloudPointGpu, CrsInfo};
    use glam::DVec3;

    fn encode_grid_bytes(
        cell_size_m: f32,
        origin: [f64; 3],
        records: &[(i32, i32, f32, u8, u8)],
    ) -> Vec<u8> {
        let mut buf =
            Vec::with_capacity(ASPRS_GRID_HEADER_BYTES + records.len() * ASPRS_GRID_RECORD_BYTES);
        buf.extend_from_slice(ASPRS_GRID_MAGIC);
        buf.extend_from_slice(&cell_size_m.to_le_bytes());
        buf.extend_from_slice(&origin[0].to_le_bytes());
        buf.extend_from_slice(&origin[1].to_le_bytes());
        buf.extend_from_slice(&origin[2].to_le_bytes());
        buf.extend_from_slice(&(records.len() as u32).to_le_bytes());
        for &(ix, iy, gz, gcls, acls) in records {
            buf.extend_from_slice(&ix.to_le_bytes());
            buf.extend_from_slice(&iy.to_le_bytes());
            buf.extend_from_slice(&gz.to_le_bytes());
            buf.push(gcls);
            buf.push(acls);
        }
        buf
    }

    fn make_test_cloud(origin: DVec3, pts: Vec<[f32; 3]>) -> PointCloud {
        let gpu_pts: Vec<CloudPointGpu> = pts
            .into_iter()
            .map(|p| CloudPointGpu::new(p, 0.5, [120, 120, 120, 255], 0))
            .collect();
        PointCloud {
            id: crate::next_cloud_id(),
            source_path: None,
            input_sha256: None,
            name: "test".into(),
            is_demo: false,
            origin_world: origin,
            bounds: CloudBounds {
                min_world: [origin.x, origin.y, origin.z],
                max_world: [origin.x + 10.0, origin.y + 10.0, origin.z + 10.0],
                min_local: [0.0, 0.0, 0.0],
                max_local: [10.0, 10.0, 10.0],
            },
            crs: CrsInfo::default(),
            has_rgb: true,
            has_classifications: false,
            points: Arc::new(gpu_pts),
            registration: None,
            scalar_fields: Default::default(),
            active_scalar_field: None,
            opaque_extra_bytes: None,
            las_roundtrip: None,
        }
    }

    #[test]
    fn parses_valid_grid_and_applies_ground_road_veg_building_classes() {
        let origin = DVec3::new(500_000.0, 4_500_000.0, 100.0);
        let bytes = encode_grid_bytes(
            1.0,
            [origin.x, origin.y, origin.z],
            &[
                (0, 0, 0.0, 11, 1), // Road surface + unclassified above
                (1, 0, 0.0, 2, 5),  // Ground + vegetation above (stratified 3/4/5)
                (2, 0, 0.5, 2, 6),  // Ground at z=0.5 + building above
            ],
        );

        let tmp =
            std::env::temp_dir().join(format!("pcc_asprs_grid_valid_{}.bin", std::process::id()));
        std::fs::write(&tmp, &bytes).unwrap();
        let grid = AsprsGrid::from_path(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(grid.cell_size_m, 1.0);
        assert_eq!(grid.cells.len(), 3);

        let mut cloud = make_test_cloud(
            origin,
            vec![
                [0.2, 0.2, 0.10], // cell (0,0), dz=0.10 -> Road (11)
                [0.2, 0.2, 1.00], // cell (0,0), dz=1.00 -> above_cls (1)
                [1.2, 0.2, 0.20], // cell (1,0), dz=0.20 -> Ground (2)
                [1.2, 0.2, 0.80], // cell (1,0), dz=0.80 -> Low Veg (3)
                [1.2, 0.2, 2.20], // cell (1,0), dz=2.20 -> Med Veg (4)
                [1.2, 0.2, 4.50], // cell (1,0), dz=4.50 -> High Veg (5)
                [2.2, 0.2, 0.70], // cell (2,0), dz=0.20 -> Ground (2)
                [2.2, 0.2, 3.50], // cell (2,0), dz=3.00 -> Building (6)
                [9.5, 9.5, 1.00], // missing cell -> remains 0
            ],
        );

        let classified = apply_asprs_grid_to_cloud(&mut cloud, &grid, None);
        assert!(cloud.has_classifications);
        // 7 points have cls >= 2 (point 1 is cls 1, point 8 is cls 0).
        assert_eq!(classified, 7);

        let classes: Vec<u8> = cloud.points.iter().map(|p| p.classification()).collect();
        assert_eq!(classes, vec![11, 1, 2, 3, 4, 5, 2, 6, 0]);
        // Intensity bits must remain intact.
        for p in cloud.points.iter() {
            assert!((p.intensity() - 0.5).abs() < 0.01);
        }
    }

    #[test]
    fn refines_overhead_wire_and_pole_from_dxf_overlay() {
        let origin = DVec3::new(1000.0, 2000.0, 50.0);
        let bytes = encode_grid_bytes(
            2.0,
            [origin.x, origin.y, origin.z],
            &[(0, 0, 0.0, 2, 5), (1, 0, 0.0, 2, 1)],
        );
        let grid = AsprsGrid::from_bytes(&bytes).unwrap();

        let mut dxf = DxfDocument::default();
        dxf.add_polyline(
            "OVERHEAD_WIRE",
            vec![
                [origin.x + 0.0, origin.y + 1.0, origin.z + 6.0],
                [origin.x + 4.0, origin.y + 1.0, origin.z + 6.0],
            ],
            false,
        )
        .unwrap();
        dxf.add_point("POLE", [origin.x + 3.0, origin.y + 1.0, origin.z])
            .unwrap();
        dxf.add_point("SUGGEST_POLE", [origin.x + 0.5, origin.y + 0.5, origin.z])
            .unwrap();

        let mut cloud = make_test_cloud(
            origin,
            vec![
                [1.0, 1.1, 6.2], // dz=6.2 >= 2.0, dist to wire = sqrt(0.01+0.04) = 0.22 <= 0.40 -> 14
                [1.0, 1.1, 1.5], // dz=1.5 < 2.0 -> not wire, veg -> 4
                [3.2, 1.1, 2.5], // dz=2.5 > 0.30, 2D dist to POLE = 0.22 <= 0.60 -> 15
                [3.2, 1.1, 0.2], // dz=0.2 <= 0.30 -> stays Ground (2)
                [0.6, 0.6, 1.2], // dz=1.2 > 0.30, 2D dist to SUGGEST_POLE = 0.14 <= 0.60 -> 15
            ],
        );

        let classified = apply_asprs_grid_to_cloud(&mut cloud, &grid, Some(&dxf));
        assert_eq!(classified, 5);
        let classes: Vec<u8> = cloud.points.iter().map(|p| p.classification()).collect();
        assert_eq!(classes, vec![14, 4, 15, 2, 15]);
    }

    #[test]
    fn rejects_corrupt_magic_truncated_and_invalid_headers() {
        // Too short
        assert!(AsprsGrid::from_bytes(&[0u8; 12]).is_err());

        // Bad magic
        let mut bad_magic = encode_grid_bytes(1.0, [0.0; 3], &[]);
        bad_magic[0] = b'X';
        assert!(AsprsGrid::from_bytes(&bad_magic).is_err());

        // Non-positive cell size
        let zero_cell = encode_grid_bytes(0.0, [0.0; 3], &[]);
        assert!(AsprsGrid::from_bytes(&zero_cell).is_err());
        let neg_cell = encode_grid_bytes(-0.5, [0.0; 3], &[]);
        assert!(AsprsGrid::from_bytes(&neg_cell).is_err());
        let nan_cell = encode_grid_bytes(f32::NAN, [0.0; 3], &[]);
        assert!(AsprsGrid::from_bytes(&nan_cell).is_err());

        // Non-finite origin
        let inf_origin = encode_grid_bytes(1.0, [f64::INFINITY, 0.0, 0.0], &[]);
        assert!(AsprsGrid::from_bytes(&inf_origin).is_err());

        // Truncated payload
        let mut trunc = encode_grid_bytes(1.0, [0.0; 3], &[(0, 0, 1.0, 2, 5)]);
        trunc.pop();
        assert!(AsprsGrid::from_bytes(&trunc).is_err());

        // Count exceeds 50M cap
        let mut huge_count = encode_grid_bytes(1.0, [0.0; 3], &[]);
        huge_count[36..40].copy_from_slice(&(ASPRS_GRID_MAX_RECORDS + 1).to_le_bytes());
        assert!(AsprsGrid::from_bytes(&huge_count).is_err());

        // Non-finite ground_z
        let nan_gz = encode_grid_bytes(1.0, [0.0; 3], &[(0, 0, f32::NAN, 2, 5)]);
        assert!(AsprsGrid::from_bytes(&nan_gz).is_err());
    }
}
