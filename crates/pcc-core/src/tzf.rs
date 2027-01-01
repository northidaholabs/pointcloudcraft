//! Native Trimble `.tzf` laser-scan reader built on the Apache-2.0 `trimble-tzf` crate.
//!
//! Decodes levelled f64 XYZ coordinates from `.tzf` files on disk or in-memory byte buffers
//! (e.g., streamed from `GET /v1/scans/{scan_id}/tzf`), computes double-precision `origin_world`
//! and bounds, and populates `CrsInfo` (`Local / Trimble X9 Levelled`, metres).

use crate::qa::sha256_file_cancellable;
use crate::{CloudBounds, CloudPointGpu, CrsInfo, PccError, PointCloud, Result};
use glam::DVec3;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Canonical CRS label for levelled Trimble X9 `.tzf` scans.
pub const TZF_CRS_LABEL: &str = "Local / Trimble X9 Levelled";

/// Default `CrsInfo` for levelled `.tzf` scans.
pub fn tzf_crs_info() -> CrsInfo {
    CrsInfo {
        label: TZF_CRS_LABEL.to_string(),
        units: "m".to_string(),
        wkt: None,
    }
}

/// Decode a `.tzf` file from disk into a `PointCloud` with f64 `origin_world`,
/// SHA-256 provenance, and levelled metric CRS.
pub fn load_tzf_path(path: &Path, cancel: &AtomicBool) -> Result<PointCloud> {
    if cancel.load(Ordering::Relaxed) {
        return Err(PccError::Cancelled("TZF load cancelled".into()));
    }
    let meta = std::fs::metadata(path)?;
    if !meta.is_file() {
        return Err(PccError::InvalidData(format!(
            "Path is not a regular file: {}",
            path.display()
        )));
    }

    let hash = sha256_file_cancellable(path, cancel)?;
    if cancel.load(Ordering::Relaxed) {
        return Err(PccError::Cancelled("TZF load cancelled".into()));
    }

    let tzf = trimble_tzf::Tzf::open(path)
        .map_err(|e| PccError::InvalidData(format!("TZF open failed: {}", e)))?;
    let raw_points = tzf
        .points()
        .map_err(|e| PccError::InvalidData(format!("TZF decode failed: {}", e)))?;
    if cancel.load(Ordering::Relaxed) {
        return Err(PccError::Cancelled("TZF load cancelled".into()));
    }

    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("scan.tzf")
        .to_string();
    let world_pts = raw_points_to_world(&raw_points, 0.0, [0.0, 0.0, 0.0]);
    build_point_cloud_from_world_points(name, Some(path.to_path_buf()), Some(hash), &world_pts)
}

/// Decode an in-memory `.tzf` byte buffer into a `PointCloud` (used for live X9 bridge sync).
pub fn load_tzf_bytes(bytes: Vec<u8>, name: &str) -> Result<PointCloud> {
    let hash = hex::encode(Sha256::digest(&bytes));
    let tzf = trimble_tzf::Tzf::from_bytes(bytes)
        .map_err(|e| PccError::InvalidData(format!("TZF parse failed: {}", e)))?;
    let raw_points = tzf
        .points()
        .map_err(|e| PccError::InvalidData(format!("TZF decode failed: {}", e)))?;
    let world_pts = raw_points_to_world(&raw_points, 0.0, [0.0, 0.0, 0.0]);
    build_point_cloud_from_world_points(name.to_string(), None, Some(hash), &world_pts)
}

/// Decode an in-memory `.tzf` byte buffer and transform each levelled point into a shared
/// project frame by rotating yaw `turn_deg` (degrees around +Z) and translating by `xyz_m`.
pub fn decode_tzf_points_world(
    bytes: Vec<u8>,
    turn_deg: f64,
    xyz_m: [f64; 3],
) -> Result<Vec<([f64; 3], f32)>> {
    let tzf = trimble_tzf::Tzf::from_bytes(bytes)
        .map_err(|e| PccError::InvalidData(format!("TZF parse failed: {}", e)))?;
    let raw_points = tzf
        .points()
        .map_err(|e| PccError::InvalidData(format!("TZF decode failed: {}", e)))?;
    Ok(raw_points_to_world(&raw_points, turn_deg, xyz_m))
}

fn raw_points_to_world(
    raw_points: &[trimble_tzf::Point],
    turn_deg: f64,
    xyz_m: [f64; 3],
) -> Vec<([f64; 3], f32)> {
    let rad = turn_deg.to_radians();
    let (sin_t, cos_t) = rad.sin_cos();
    let mut out = Vec::with_capacity(raw_points.len());
    for p in raw_points {
        let px = p.x as f64;
        let py = p.y as f64;
        let pz = p.z as f64;
        if !px.is_finite() || !py.is_finite() || !pz.is_finite() {
            continue;
        }
        let wx = cos_t * px - sin_t * py + xyz_m[0];
        let wy = sin_t * px + cos_t * py + xyz_m[1];
        let wz = pz + xyz_m[2];
        out.push(([wx, wy, wz], p.intensity));
    }
    out
}

/// Build a `PointCloud` from levelled f64 world XYZ + intensity tuples (single or merged stations).
pub fn build_point_cloud_from_world_points(
    name: String,
    source_path: Option<PathBuf>,
    input_sha256: Option<String>,
    world_pts: &[([f64; 3], f32)],
) -> Result<PointCloud> {
    if world_pts.is_empty() {
        return Err(PccError::InvalidData(
            "TZF scan contains 0 valid points".into(),
        ));
    }

    let mut min_w = [f64::INFINITY; 3];
    let mut max_w = [f64::NEG_INFINITY; 3];
    let mut max_intensity = 0.0f32;
    for (p, inten) in world_pts {
        min_w[0] = min_w[0].min(p[0]);
        min_w[1] = min_w[1].min(p[1]);
        min_w[2] = min_w[2].min(p[2]);
        max_w[0] = max_w[0].max(p[0]);
        max_w[1] = max_w[1].max(p[1]);
        max_w[2] = max_w[2].max(p[2]);
        if inten.is_finite() && *inten > max_intensity {
            max_intensity = *inten;
        }
    }

    let origin_world = DVec3::new(
        (min_w[0] + max_w[0]) * 0.5,
        (min_w[1] + max_w[1]) * 0.5,
        min_w[2],
    );
    let z_span = (max_w[2] - min_w[2]).max(1e-3);
    let has_intensity = max_intensity > 0.0;

    let mut points = Vec::with_capacity(world_pts.len());
    for (p, inten) in world_pts {
        let lx = (p[0] - origin_world.x) as f32;
        let ly = (p[1] - origin_world.y) as f32;
        let lz = (p[2] - origin_world.z) as f32;
        let norm_i = if has_intensity && inten.is_finite() {
            (*inten / max_intensity).clamp(0.0, 1.0)
        } else {
            ((p[2] - min_w[2]) / z_span).clamp(0.15, 0.95) as f32
        };
        let shade = (norm_i * 255.0).clamp(48.0, 240.0) as u8;
        points.push(CloudPointGpu::new(
            [lx, ly, lz],
            norm_i,
            [shade, shade, shade, 255],
            0,
        ));
    }

    let bounds = CloudBounds {
        min_world: min_w,
        max_world: max_w,
        min_local: [
            (min_w[0] - origin_world.x) as f32,
            (min_w[1] - origin_world.y) as f32,
            (min_w[2] - origin_world.z) as f32,
        ],
        max_local: [
            (max_w[0] - origin_world.x) as f32,
            (max_w[1] - origin_world.y) as f32,
            (max_w[2] - origin_world.z) as f32,
        ],
    };

    Ok(PointCloud {
        id: crate::next_cloud_id(),
        source_path,
        input_sha256,
        name,
        is_demo: false,
        origin_world,
        bounds,
        crs: tzf_crs_info(),
        has_rgb: false,
        has_classifications: false,
        points: Arc::new(points),
        registration: None,
        scalar_fields: Default::default(),
        active_scalar_field: None,
        opaque_extra_bytes: None,
        las_roundtrip: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{audit_scan, LoadStreamEvent};
    use std::io::Write;
    use std::sync::mpsc;

    fn deflate_raw(data: &[u8]) -> Vec<u8> {
        let mut e = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
        e.write_all(data).unwrap();
        e.finish().unwrap()
    }

    fn push_block(
        buf: &mut Vec<u8>,
        component: u32,
        tile: (u32, u32),
        w: u32,
        h: u32,
        raw: u32,
        payload: &[u8],
    ) {
        let comp = (payload.len() + 28) as u32;
        buf.extend_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        for v in [200u32, 16, comp, component, tile.0, tile.1, 100, w, h, raw] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&1.0f32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(payload);
    }

    /// Build a minimal valid synthetic `.tzf` buffer containing a 4x4 grid of levelled points.
    pub(crate) fn synthetic_tzf_bytes() -> Vec<u8> {
        let (w, h) = (4u32, 4u32);
        let n = (w * h) as usize;
        let raw_size = (n * 4) as u32;

        // Ranges in mm (scale=1.0 -> raw / 1000.0 m): 5.0 m to 8.0 m.
        let mut range_plane = Vec::with_capacity(raw_size as usize);
        let mut va_plane = Vec::with_capacity(raw_size as usize);
        let mut ha_plane = Vec::with_capacity(raw_size as usize);

        for line in 0..w {
            let ha0 = (line as i32) * 150_000; // 0.15 rad steps
            for k in 0..h {
                let r_mm = 5_000u32 + line * 500 + k * 250;
                range_plane.extend_from_slice(&r_mm.to_le_bytes());
                // First cell per line is absolute µrad; subsequent cells are i32 deltas.
                let va_val: i32 = if k == 0 { 1_200_000 } else { 100_000 };
                let ha_val: i32 = if k == 0 { ha0 } else { 0 };
                va_plane.extend_from_slice(&(va_val as u32).to_le_bytes());
                ha_plane.extend_from_slice(&(ha_val as u32).to_le_bytes());
            }
        }

        let wrap_deflate = |plane: &[u8]| -> Vec<u8> {
            let mut p = Vec::new();
            p.extend_from_slice(&raw_size.to_le_bytes());
            p.extend_from_slice(&[0x78, 0x01]);
            p.extend_from_slice(&deflate_raw(plane));
            p
        };

        let mut buf = vec![0u8; trimble_tzf::FIRST_DESCRIPTOR];
        buf[..8].copy_from_slice(&trimble_tzf::MAGIC);

        push_block(
            &mut buf,
            trimble_tzf::COMPONENT_RANGE,
            (0, 0),
            w,
            h,
            raw_size,
            &wrap_deflate(&range_plane),
        );
        push_block(
            &mut buf,
            trimble_tzf::COMPONENT_VERTICAL_ANGLE,
            (0, 0),
            w,
            h,
            raw_size,
            &wrap_deflate(&va_plane),
        );
        push_block(
            &mut buf,
            trimble_tzf::COMPONENT_HORIZONTAL_ANGLE,
            (0, 0),
            w,
            h,
            raw_size,
            &wrap_deflate(&ha_plane),
        );

        let meta_offset = buf.len() as u64;
        buf[trimble_tzf::SECTION_POS[0]..trimble_tzf::SECTION_POS[0] + 8]
            .copy_from_slice(&meta_offset.to_le_bytes());

        // Scan metadata block: 0x44 bytes + 72-byte identity rotation matrix.
        let mut meta = vec![0u8; 0x44 + 72];
        meta[0x10..0x18].copy_from_slice(&0.15f64.to_le_bytes());
        meta[0x18..0x20].copy_from_slice(&0.10f64.to_le_bytes());
        meta[0x20..0x28].copy_from_slice(&1.20f64.to_le_bytes());
        meta[0x28..0x30].copy_from_slice(&0.0f64.to_le_bytes());
        meta[0x30..0x34].copy_from_slice(&h.to_le_bytes());
        meta[0x34..0x38].copy_from_slice(&w.to_le_bytes());
        meta[0x38..0x3c].copy_from_slice(&512u32.to_le_bytes());
        meta[0x3c..0x40].copy_from_slice(&(n as u32).to_le_bytes());
        let eye = [1.0f64, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        for (idx, val) in eye.iter().enumerate() {
            meta[0x44 + idx * 8..0x44 + (idx + 1) * 8].copy_from_slice(&val.to_le_bytes());
        }
        buf.extend_from_slice(&meta);
        buf
    }

    #[test]
    fn load_tzf_bytes_decodes_levelled_xyz_and_crs() {
        let bytes = synthetic_tzf_bytes();
        let cloud = load_tzf_bytes(bytes, "station_01.tzf").unwrap();
        assert_eq!(cloud.name, "station_01.tzf");
        assert_eq!(cloud.points.len(), 16);
        assert_eq!(cloud.crs.label, TZF_CRS_LABEL);
        assert_eq!(cloud.crs.units, "m");
        assert!(cloud.crs.wkt.is_none());
        assert!(cloud.input_sha256.is_some());
        assert!(cloud.bounds.max_world[0] > 4.0);
        assert!(cloud.origin_world.x.is_finite());
    }

    #[test]
    fn tzf_path_dispatch_and_streaming_work_end_to_end() {
        let path =
            std::env::temp_dir().join(format!("pcc_test_station_{}.tzf", std::process::id()));
        std::fs::write(&path, synthetic_tzf_bytes()).unwrap();

        let cloud = PointCloud::from_las_path(&path).unwrap();
        assert_eq!(cloud.points.len(), 16);
        assert_eq!(cloud.crs.label, TZF_CRS_LABEL);
        let audit = audit_scan(&cloud);
        assert_eq!(audit.point_count, 16);
        assert_eq!(audit.crs_units, "m");
        assert!(audit.crs_warning.is_none());

        let (tx, rx) = mpsc::channel();
        let cancel = AtomicBool::new(false);
        PointCloud::stream_from_las_path(&path, &cancel, &tx);
        let events: Vec<LoadStreamEvent> = rx.try_iter().collect();
        assert!(events
            .iter()
            .any(|e| matches!(e, LoadStreamEvent::Header { .. })));
        assert!(events
            .iter()
            .any(|e| matches!(e, LoadStreamEvent::Chunk { .. })));
        assert!(events
            .iter()
            .any(|e| matches!(e, LoadStreamEvent::Finished { .. })));

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn rejects_invalid_tzf_bytes_cleanly() {
        let err = load_tzf_bytes(vec![0u8; 128], "bad.tzf").unwrap_err();
        assert!(err.to_string().contains("TZF"));
    }
}
