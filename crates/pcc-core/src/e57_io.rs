//! Pure-Rust ASTM `.e57` point cloud reader built on the `e57` crate.
//!
//! Supports single- and multi-scan files, Cartesian (`x, y, z`) and spherical
//! (`range, azimuth, elevation`) coordinates, per-scan rigid pose transforms
//! (quaternion rotation + translation) applied in `f64` before subtracting
//! `origin_world`, RGB color scaling, intensity normalization (unit float,
//! u8/u16, scaled integer, and arbitrary f64 ranges), streaming chunks,
//! load-time SHA-256 provenance, and cancellation.

use crate::qa::sha256_file_cancellable;
use crate::{CloudBounds, CloudPointGpu, CrsInfo, LoadStreamEvent, PccError, PointCloud, Result};
use e57::{
    CartesianCoordinate, ColorLimits, E57Reader, IntensityLimits, RecordDataType, RecordName,
    RecordValue, Transform,
};
use glam::DVec3;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;

/// Canonical CRS label for ASTM E57 scans when no WKT coordinate metadata is present.
pub const E57_DEFAULT_CRS_LABEL: &str = "Local / E57 (Meters)";

const CANCEL_CHECK_INTERVAL: usize = 16_384;
const STREAM_CHUNK_POINTS: usize = 250_000;
const MAX_INITIAL_CAPACITY: u64 = 16_000_000;
const MAX_ORIGIN_OFFSET_M: f64 = 50_000.0;
const ERR_ZERO_VALID_POINTS: &str = "E57 file contains 0 valid points";

fn scan_has_rgb_fields(pc: &e57::PointCloud) -> bool {
    let has = |name: RecordName| pc.prototype.iter().any(|r| r.name == name);
    has(RecordName::ColorRed) && has(RecordName::ColorGreen) && has(RecordName::ColorBlue)
}

struct RawE57Point {
    xyz: [f64; 3],
    rgb: Option<[f64; 3]>,
    intensity: Option<f64>,
}

#[derive(Debug, Clone, Copy)]
struct ValueRange {
    min: f64,
    max: f64,
}

impl ValueRange {
    fn from_bounds(min: f64, max: f64) -> Option<Self> {
        (min.is_finite() && max.is_finite() && max > min).then_some(Self { min, max })
    }

    #[inline]
    fn normalize(self, val: f64) -> f32 {
        if !val.is_finite() {
            return 0.0;
        }
        ((val - self.min) / (self.max - self.min)).clamp(0.0, 1.0) as f32
    }
}

struct ScanRanges {
    intensity: Option<ValueRange>,
    red: Option<ValueRange>,
    green: Option<ValueRange>,
    blue: Option<ValueRange>,
}

impl ScanRanges {
    fn from_pointcloud(pc: &e57::PointCloud) -> Self {
        let find_dt = |name: RecordName| {
            pc.prototype
                .iter()
                .find(|r| r.name == name)
                .map(|r| &r.data_type)
        };
        let (i_dt, r_dt, g_dt, b_dt) = (
            find_dt(RecordName::Intensity),
            find_dt(RecordName::ColorRed),
            find_dt(RecordName::ColorGreen),
            find_dt(RecordName::ColorBlue),
        );
        let intensity = pc
            .intensity_limits
            .as_ref()
            .and_then(|l: &IntensityLimits| {
                range_from_limits(&l.intensity_min, &l.intensity_max, i_dt)
            })
            .or_else(|| i_dt.and_then(range_from_type));
        let col =
            |lo: &Option<RecordValue>, hi: &Option<RecordValue>, dt: Option<&RecordDataType>| {
                range_from_limits(lo, hi, dt).or_else(|| dt.and_then(range_from_type))
            };
        let (red, green, blue) = match pc.color_limits.as_ref() {
            Some(l) => {
                let l: &ColorLimits = l;
                (
                    col(&l.red_min, &l.red_max, r_dt),
                    col(&l.green_min, &l.green_max, g_dt),
                    col(&l.blue_min, &l.blue_max, b_dt),
                )
            }
            None => (
                r_dt.and_then(range_from_type),
                g_dt.and_then(range_from_type),
                b_dt.and_then(range_from_type),
            ),
        };
        Self {
            intensity,
            red,
            green,
            blue,
        }
    }

    /// Resolve deterministic scaling ranges from header limits / prototype data types
    /// with fixed unit `[0.0, 1.0]` fallback so single-pass load and streaming match
    /// bit-for-bit regardless of chunk boundaries or point order.
    fn resolved_fixed(&self) -> (Option<ValueRange>, [ValueRange; 3]) {
        let unit = ValueRange { min: 0.0, max: 1.0 };
        (
            self.intensity,
            [
                self.red.unwrap_or(unit),
                self.green.unwrap_or(unit),
                self.blue.unwrap_or(unit),
            ],
        )
    }
}

fn limit_to_f64(val: &RecordValue, dt: Option<&RecordDataType>) -> Option<f64> {
    let v = match val {
        RecordValue::Double(d) => *d,
        RecordValue::Single(s) => *s as f64,
        RecordValue::Integer(i) => *i as f64,
        RecordValue::ScaledInteger(i) => {
            if let Some(RecordDataType::ScaledInteger { scale, offset, .. }) = dt {
                *i as f64 * *scale + *offset
            } else {
                *i as f64
            }
        }
    };
    v.is_finite().then_some(v)
}

fn range_from_limits(
    lo: &Option<RecordValue>,
    hi: &Option<RecordValue>,
    dt: Option<&RecordDataType>,
) -> Option<ValueRange> {
    ValueRange::from_bounds(
        limit_to_f64(lo.as_ref()?, dt)?,
        limit_to_f64(hi.as_ref()?, dt)?,
    )
}

fn range_from_type(dt: &RecordDataType) -> Option<ValueRange> {
    match dt {
        RecordDataType::Single {
            min: Some(lo),
            max: Some(hi),
        } => ValueRange::from_bounds(*lo as f64, *hi as f64),
        RecordDataType::Double {
            min: Some(lo),
            max: Some(hi),
        } => ValueRange::from_bounds(*lo, *hi),
        RecordDataType::ScaledInteger {
            min,
            max,
            scale,
            offset,
        } => ValueRange::from_bounds(
            *min as f64 * *scale + *offset,
            *max as f64 * *scale + *offset,
        ),
        RecordDataType::Integer { min, max } if *min != i64::MIN && *max != i64::MAX => {
            ValueRange::from_bounds(*min as f64, *max as f64)
        }
        _ => None,
    }
}

/// Apply an E57 rigid pose transform (unit quaternion rotation + translation) in `f64`.
pub(crate) fn apply_e57_pose(x: f64, y: f64, z: f64, transform: Option<&Transform>) -> [f64; 3] {
    let Some(t) = transform else {
        return [x, y, z];
    };
    let q = &t.rotation;
    let norm_sq = q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z;
    let (qw, qx, qy, qz) = if norm_sq.is_finite() && norm_sq > 0.0 {
        if (norm_sq - 1.0).abs() > 1e-6 {
            let inv = 1.0 / norm_sq.sqrt();
            (q.w * inv, q.x * inv, q.y * inv, q.z * inv)
        } else {
            (q.w, q.x, q.y, q.z)
        }
    } else {
        (1.0, 0.0, 0.0, 0.0)
    };
    let r00 = qw * qw + qx * qx - qy * qy - qz * qz;
    let r01 = 2.0 * (qx * qy - qw * qz);
    let r02 = 2.0 * (qx * qz + qw * qy);
    let r10 = 2.0 * (qx * qy + qw * qz);
    let r11 = qw * qw + qy * qy - qx * qx - qz * qz;
    let r12 = 2.0 * (qy * qz - qw * qx);
    let r20 = 2.0 * (qx * qz - qw * qy);
    let r21 = 2.0 * (qy * qz + qw * qx);
    let r22 = qw * qw + qz * qz - qx * qx - qy * qy;
    [
        r00 * x + r01 * y + r02 * z + t.translation.x,
        r10 * x + r11 * y + r12 * z + t.translation.y,
        r20 * x + r21 * y + r22 * z + t.translation.z,
    ]
}

fn parse_e57_crs(wkt_opt: Option<&str>) -> CrsInfo {
    let Some(raw) = wkt_opt.map(str::trim).filter(|s| !s.is_empty()) else {
        return CrsInfo {
            label: E57_DEFAULT_CRS_LABEL.to_string(),
            units: "m".to_string(),
            wkt: None,
        };
    };
    let mut label = raw
        .find('"')
        .and_then(|s| {
            raw[s + 1..]
                .find('"')
                .map(|e| raw[s + 1..s + 1 + e].to_string())
        })
        .unwrap_or_else(|| "E57 WKT CRS".to_string());
    let lower = raw.to_ascii_lowercase();
    let wkt_mentions_feet =
        lower.contains("foot") || lower.contains("feet") || lower.contains("ftus");
    // ASTM E57 §5.3 mandates all Cartesian coordinates in meters regardless of WKT linear unit.
    // Drop foot-unit WKT so downstream exporters never pair a foot CRS with meter XYZ values.
    let wkt = if wkt_mentions_feet {
        if !label.to_ascii_lowercase().contains("meters") {
            label.push_str(" (E57 XYZ in meters)");
        }
        None
    } else {
        Some(raw.to_string())
    };
    CrsInfo {
        label,
        units: "m".to_string(),
        wkt,
    }
}

fn pack_raw_point(
    raw: &RawE57Point,
    origin: DVec3,
    i_range: Option<ValueRange>,
    rgb_ranges: [ValueRange; 3],
) -> CloudPointGpu {
    let norm_i = match (raw.intensity, i_range) {
        (Some(val), Some(range)) => range.normalize(val),
        (Some(val), None) if val.is_finite() => val.clamp(0.0, 1.0) as f32,
        _ => 0.5,
    };
    let rgba = match raw.rgb {
        Some([r, g, b]) => {
            let ru = (rgb_ranges[0].normalize(r) * 255.0).round() as u8;
            let gu = (rgb_ranges[1].normalize(g) * 255.0).round() as u8;
            let bu = (rgb_ranges[2].normalize(b) * 255.0).round() as u8;
            [ru, gu, bu, 255]
        }
        None => {
            let v = (norm_i * 255.0).clamp(40.0, 255.0) as u8;
            [v, v, v, 255]
        }
    };
    let local = [
        (raw.xyz[0] - origin.x) as f32,
        (raw.xyz[1] - origin.y) as f32,
        (raw.xyz[2] - origin.z) as f32,
    ];
    CloudPointGpu::new(local, norm_i, rgba, 0)
}

#[inline]
fn expand_minmax(min_w: &mut [f64; 3], max_w: &mut [f64; 3], xyz: [f64; 3]) {
    for i in 0..3 {
        min_w[i] = min_w[i].min(xyz[i]);
        max_w[i] = max_w[i].max(xyz[i]);
    }
}

fn bounds_from_minmax(min_w: [f64; 3], max_w: [f64; 3], origin: DVec3) -> CloudBounds {
    CloudBounds {
        min_world: min_w,
        max_world: max_w,
        min_local: [
            (min_w[0] - origin.x) as f32,
            (min_w[1] - origin.y) as f32,
            (min_w[2] - origin.z) as f32,
        ],
        max_local: [
            (max_w[0] - origin.x) as f32,
            (max_w[1] - origin.y) as f32,
            (max_w[2] - origin.z) as f32,
        ],
    }
}

fn origin_from_minmax(min_w: [f64; 3], max_w: [f64; 3]) -> DVec3 {
    DVec3::new(
        (min_w[0] + max_w[0]) * 0.5,
        (min_w[1] + max_w[1]) * 0.5,
        min_w[2],
    )
}

fn origin_needs_rebase(origin: DVec3, min_w: [f64; 3], max_w: [f64; 3]) -> bool {
    let max_dist = |o: DVec3| {
        let oa = [o.x, o.y, o.z];
        (0..3)
            .map(|i| (min_w[i] - oa[i]).abs().max((max_w[i] - oa[i]).abs()))
            .fold(0.0_f64, f64::max)
    };
    let current = max_dist(origin);
    current > MAX_ORIGIN_OFFSET_M && max_dist(origin_from_minmax(min_w, max_w)) < current * 0.5
}

fn estimate_header_bounds(pointclouds: &[e57::PointCloud]) -> Option<([f64; 3], [f64; 3])> {
    let (mut min_w, mut max_w, mut any) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3], false);
    for pc in pointclouds {
        if pc.records == 0 {
            continue;
        }
        let cb = pc.get_cartesian_bounds()?;
        let (x0, x1, y0, y1, z0, z1) = (
            cb.x_min?, cb.x_max?, cb.y_min?, cb.y_max?, cb.z_min?, cb.z_max?,
        );
        if ![x0, x1, y0, y1, z0, z1].iter().all(|v| v.is_finite()) || x0 > x1 || y0 > y1 || z0 > z1
        {
            return None;
        }
        any = true;
        for &x in &[x0, x1] {
            for &y in &[y0, y1] {
                for &z in &[z0, z1] {
                    let w = apply_e57_pose(x, y, z, pc.transform.as_ref());
                    if !w.iter().all(|v| v.is_finite()) {
                        return None;
                    }
                    expand_minmax(&mut min_w, &mut max_w, w);
                }
            }
        }
    }
    (any && min_w.iter().chain(max_w.iter()).all(|v| v.is_finite())).then_some((min_w, max_w))
}

struct OpenedE57 {
    reader: E57Reader<BufReader<File>>,
    pointclouds: Vec<e57::PointCloud>,
    crs: CrsInfo,
    expected_points: u64,
    name: String,
}

fn open_e57_file(path: &Path) -> Result<OpenedE57> {
    let reader = E57Reader::from_file(path)
        .map_err(|e| PccError::InvalidData(format!("E57 open failed: {}", e)))?;
    let pointclouds = reader.pointclouds();
    if pointclouds.is_empty() {
        return Err(PccError::InvalidData(
            "E57 file contains no point clouds".into(),
        ));
    }
    let expected_points = pointclouds
        .iter()
        .map(|p| p.records)
        .fold(0u64, u64::saturating_add);
    if expected_points == 0 {
        return Err(PccError::InvalidData("E57 file contains 0 points".into()));
    }
    let crs = parse_e57_crs(reader.coordinate_metadata());
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("scan.e57")
        .to_string();
    Ok(OpenedE57 {
        reader,
        pointclouds,
        crs,
        expected_points,
        name,
    })
}

fn with_e57_hash<T>(
    path: &Path,
    cancel: &AtomicBool,
    work: impl FnOnce() -> Result<T>,
) -> Result<(T, String)> {
    if cancel.load(Ordering::Relaxed) {
        return Err(PccError::Cancelled("E57 load cancelled".into()));
    }
    let meta = std::fs::metadata(path)?;
    if !meta.is_file() {
        return Err(PccError::InvalidData(format!(
            "Path is not a regular file: {}",
            path.display()
        )));
    }
    let (file_len, mtime_before) = (meta.len(), meta.modified().ok());
    let local_abort = AtomicBool::new(false);
    std::thread::scope(|s| {
        let hash_handle = s.spawn(|| {
            if cancel.load(Ordering::Relaxed) {
                return Err(PccError::Cancelled("E57 load cancelled".into()));
            }
            sha256_file_cancellable(path, &local_abort).and_then(|h| {
                if cancel.load(Ordering::Relaxed) {
                    Err(PccError::Cancelled("E57 load cancelled".into()))
                } else {
                    Ok(h)
                }
            })
        });
        match work() {
            Ok(val) => {
                let hash = hash_handle
                    .join()
                    .map_err(|_| PccError::InvalidData("Hash worker panicked".into()))??;
                let meta_after = std::fs::metadata(path)?;
                if meta_after.len() != file_len || meta_after.modified().ok() != mtime_before {
                    return Err(PccError::InvalidData(
                        "Source E57 file changed on disk during load".into(),
                    ));
                }
                Ok((val, hash))
            }
            Err(err) => {
                local_abort.store(true, Ordering::Relaxed);
                drop(hash_handle.join());
                Err(err)
            }
        }
    })
}

#[derive(Debug, Default, Clone, Copy)]
struct ScanReadStats {
    valid: u64,
    skipped: u64,
}

impl ScanReadStats {
    fn merge(&mut self, other: Self) {
        self.valid = self.valid.saturating_add(other.valid);
        self.skipped = self.skipped.saturating_add(other.skipped);
    }
}

fn read_scan_points(
    reader: &mut E57Reader<BufReader<File>>,
    pc: &e57::PointCloud,
    scan_idx: usize,
    cancel: &AtomicBool,
    on_point: &mut impl FnMut(RawE57Point) -> Result<()>,
) -> Result<ScanReadStats> {
    let label = pc
        .name
        .clone()
        .unwrap_or_else(|| format!("scan_{}", scan_idx));
    let mut iter = reader
        .pointcloud_simple(pc)
        .map_err(|e| PccError::InvalidData(format!("E57 scan '{}' read failed: {}", label, e)))?;
    iter.spherical_to_cartesian(true);
    iter.apply_pose(false);
    iter.intensity_to_color(false);
    iter.normalize_intensity(false);
    iter.normalize_color(false);
    let transform = pc.transform.as_ref();
    let mut stats = ScanReadStats::default();
    for (seen, item) in iter.enumerate() {
        if seen.is_multiple_of(CANCEL_CHECK_INTERVAL) && cancel.load(Ordering::Relaxed) {
            return Err(PccError::Cancelled("E57 load cancelled".into()));
        }
        let pt = item.map_err(|e| {
            PccError::InvalidData(format!("E57 scan '{}' decode failed: {}", label, e))
        })?;
        let CartesianCoordinate::Valid { x, y, z } = pt.cartesian else {
            stats.skipped = stats.skipped.saturating_add(1);
            continue;
        };
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            stats.skipped = stats.skipped.saturating_add(1);
            continue;
        }
        let xyz = apply_e57_pose(x, y, z, transform);
        if !xyz.iter().all(|v| v.is_finite()) {
            stats.skipped = stats.skipped.saturating_add(1);
            continue;
        }
        let rgb = pt
            .color
            .map(|c| [c.red as f64, c.green as f64, c.blue as f64]);
        let intensity = pt.intensity.map(|v| v as f64);
        on_point(RawE57Point {
            xyz,
            rgb,
            intensity,
        })?;
        stats.valid = stats.valid.saturating_add(1);
    }
    Ok(stats)
}

struct DecodedE57 {
    origin_world: DVec3,
    min_w: [f64; 3],
    max_w: [f64; 3],
    points: Vec<CloudPointGpu>,
    has_rgb: bool,
    stats: ScanReadStats,
}

fn decode_e57_scans(
    opened: &mut OpenedE57,
    cancel: &AtomicBool,
    origin: Option<DVec3>,
) -> Result<DecodedE57> {
    let (mut min_w, mut max_w) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    let (mut has_rgb, mut stats) = (false, ScanReadStats::default());
    let mut points = origin
        .map(|_| Vec::with_capacity(opened.expected_points.min(MAX_INITIAL_CAPACITY) as usize))
        .unwrap_or_default();
    let mut buffered = Vec::new();
    for (idx, pc) in opened.pointclouds.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(PccError::Cancelled("E57 load cancelled".into()));
        }
        if pc.records == 0 {
            continue;
        }
        let (i_range, rgb_ranges) = ScanRanges::from_pointcloud(pc).resolved_fixed();
        let scan_rgb = scan_has_rgb_fields(pc);
        let mut scan_raw = if origin.is_none() {
            Vec::with_capacity(pc.records.min(MAX_INITIAL_CAPACITY) as usize)
        } else {
            Vec::new()
        };
        let scan_stats = read_scan_points(&mut opened.reader, pc, idx, cancel, &mut |pt| {
            expand_minmax(&mut min_w, &mut max_w, pt.xyz);
            match origin {
                Some(o) => points.push(pack_raw_point(&pt, o, i_range, rgb_ranges)),
                None => scan_raw.push(pt),
            }
            Ok(())
        })?;
        if scan_stats.valid > 0 {
            has_rgb |= scan_rgb;
        }
        stats.merge(scan_stats);
        if origin.is_none() {
            buffered.push((i_range, rgb_ranges, scan_raw));
        }
    }
    let origin_world = match origin {
        Some(o) => o,
        None if stats.valid > 0 => {
            let o = origin_from_minmax(min_w, max_w);
            points.reserve((stats.valid as usize).min(MAX_INITIAL_CAPACITY as usize));
            for (i_range, rgb_ranges, scan_raw) in buffered {
                for raw in &scan_raw {
                    points.push(pack_raw_point(raw, o, i_range, rgb_ranges));
                }
            }
            o
        }
        None => DVec3::ZERO,
    };
    Ok(DecodedE57 {
        origin_world,
        min_w,
        max_w,
        points,
        has_rgb,
        stats,
    })
}

/// Load a single- or multi-scan ASTM `.e57` file into a `PointCloud` with `f64`
/// pose transforms applied before subtracting `origin_world`, SHA-256 provenance,
/// and cooperative cancellation.
///
/// When every non-empty scan has finite bounds from `get_cartesian_bounds()`
/// (`cartesianBounds`, or `sphericalBounds::to_cartesian()` via `e57`), packs points
/// directly into `Vec<CloudPointGpu>` in a single pass (~24 B/pt instead of buffering
/// `RawE57Point` at ~72 B/pt). Falls back to (or re-bases via) a two-pass buffer when
/// header bounds are incomplete or deviate far from decoded coordinates.
pub fn load_e57_path(path: &Path, cancel: &AtomicBool) -> Result<PointCloud> {
    let (mut cloud, hash) = with_e57_hash(path, cancel, || {
        let mut opened = open_e57_file(path)?;
        let header_origin = estimate_header_bounds(&opened.pointclouds)
            .map(|(h_min, h_max)| origin_from_minmax(h_min, h_max));
        let mut decoded = decode_e57_scans(&mut opened, cancel, header_origin)?;
        if header_origin.is_some()
            && decoded.stats.valid > 0
            && origin_needs_rebase(decoded.origin_world, decoded.min_w, decoded.max_w)
        {
            drop(decoded);
            let mut reopened = open_e57_file(path)?;
            decoded = decode_e57_scans(&mut reopened, cancel, None)?;
        }
        if decoded.stats.valid == 0 || decoded.points.is_empty() {
            return Err(PccError::InvalidData(ERR_ZERO_VALID_POINTS.into()));
        }
        Ok(PointCloud {
            id: crate::next_cloud_id(),
            source_path: Some(path.to_path_buf()),
            input_sha256: None,
            name: opened.name,
            is_demo: false,
            origin_world: decoded.origin_world,
            bounds: bounds_from_minmax(decoded.min_w, decoded.max_w, decoded.origin_world),
            crs: opened.crs,
            has_rgb: decoded.has_rgb,
            has_classifications: false,
            points: Arc::new(decoded.points),
            registration: None,
            scalar_fields: Default::default(),
            active_scalar_field: None,
            opaque_extra_bytes: None,
            las_roundtrip: None,
        })
    })?;
    cloud.input_sha256 = Some(hash);
    Ok(cloud)
}

struct StreamState<'a> {
    path: &'a Path,
    name: &'a str,
    expected_points: u64,
    crs: &'a CrsInfo,
    tx: &'a Sender<LoadStreamEvent>,
    cancel: &'a AtomicBool,
    origin_world: Option<DVec3>,
    min_w: [f64; 3],
    max_w: [f64; 3],
    any_rgb: bool,
    stats: ScanReadStats,
}

impl StreamState<'_> {
    fn ensure_header(&mut self, min_w: [f64; 3], max_w: [f64; 3]) -> Result<DVec3> {
        if let Some(origin) = self.origin_world {
            return Ok(origin);
        }
        let origin = origin_from_minmax(min_w, max_w);
        self.tx
            .send(LoadStreamEvent::Header {
                source_path: self.path.to_path_buf(),
                name: self.name.to_string(),
                expected_points: self.expected_points,
                origin_world: origin,
                bounds: bounds_from_minmax(min_w, max_w, origin),
                crs: self.crs.clone(),
                copc_node_count: None,
            })
            .map_err(|_| PccError::Cancelled("E57 stream receiver closed".into()))?;
        self.origin_world = Some(origin);
        Ok(origin)
    }

    fn flush_gpu(&mut self, gpu_buf: &mut Vec<CloudPointGpu>, has_rgb: bool) -> Result<()> {
        if gpu_buf.is_empty() {
            return Ok(());
        }
        let points = std::mem::replace(gpu_buf, Vec::with_capacity(STREAM_CHUNK_POINTS));
        self.any_rgb |= has_rgb;
        self.tx
            .send(LoadStreamEvent::Chunk {
                points,
                has_rgb,
                has_classifications: false,
            })
            .map_err(|_| PccError::Cancelled("E57 stream receiver closed".into()))?;
        if self.cancel.load(Ordering::Relaxed) {
            return Err(PccError::Cancelled("E57 load cancelled".into()));
        }
        Ok(())
    }

    fn flush_raw(
        &mut self,
        raw_buf: &mut Vec<RawE57Point>,
        i_range: Option<ValueRange>,
        rgb_ranges: [ValueRange; 3],
        has_rgb: bool,
    ) -> Result<()> {
        if raw_buf.is_empty() {
            return Ok(());
        }
        let origin = self.ensure_header(self.min_w, self.max_w)?;
        let mut points = Vec::with_capacity(raw_buf.len());
        for raw in raw_buf.iter() {
            points.push(pack_raw_point(raw, origin, i_range, rgb_ranges));
        }
        raw_buf.clear();
        self.flush_gpu(&mut points, has_rgb)
    }
}

/// Stream a single- or multi-scan ASTM `.e57` file in chunks over `tx`, applying
/// each scan's rigid `Transform` in `f64` before subtracting `origin_world`.
pub fn stream_from_e57_path(path: &Path, cancel: &AtomicBool, tx: &Sender<LoadStreamEvent>) {
    let res = with_e57_hash(path, cancel, || {
        let mut opened = open_e57_file(path)?;
        let mut state = StreamState {
            path,
            name: &opened.name,
            expected_points: opened.expected_points,
            crs: &opened.crs,
            tx,
            cancel,
            origin_world: None,
            min_w: [f64::INFINITY; 3],
            max_w: [f64::NEG_INFINITY; 3],
            any_rgb: false,
            stats: ScanReadStats::default(),
        };
        if let Some((h_min, h_max)) = estimate_header_bounds(&opened.pointclouds) {
            state.ensure_header(h_min, h_max)?;
        }
        for (idx, pc) in opened.pointclouds.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err(PccError::Cancelled("E57 load cancelled".into()));
            }
            if pc.records == 0 {
                continue;
            }
            let (i_range, rgb_ranges) = ScanRanges::from_pointcloud(pc).resolved_fixed();
            let scan_rgb = scan_has_rgb_fields(pc);
            let mut raw_buf = Vec::new();
            let mut gpu_buf = Vec::with_capacity(STREAM_CHUNK_POINTS);
            let scan_stats = read_scan_points(&mut opened.reader, pc, idx, cancel, &mut |pt| {
                expand_minmax(&mut state.min_w, &mut state.max_w, pt.xyz);
                if let Some(origin) = state.origin_world {
                    gpu_buf.push(pack_raw_point(&pt, origin, i_range, rgb_ranges));
                    if gpu_buf.len() >= STREAM_CHUNK_POINTS {
                        state.flush_gpu(&mut gpu_buf, scan_rgb)?;
                    }
                } else {
                    raw_buf.push(pt);
                    if raw_buf.len() >= STREAM_CHUNK_POINTS {
                        state.flush_raw(&mut raw_buf, i_range, rgb_ranges, scan_rgb)?;
                    }
                }
                Ok(())
            })?;
            state.stats.merge(scan_stats);
            state.flush_raw(&mut raw_buf, i_range, rgb_ranges, scan_rgb)?;
            state.flush_gpu(&mut gpu_buf, scan_rgb)?;
        }
        let Some(origin) = state.origin_world.filter(|_| state.stats.valid > 0) else {
            return Err(PccError::InvalidData(ERR_ZERO_VALID_POINTS.into()));
        };
        Ok((
            bounds_from_minmax(state.min_w, state.max_w, origin),
            state.any_rgb,
        ))
    });
    match res {
        Ok(((bounds, has_rgb), input_sha256)) => {
            if !cancel.load(Ordering::Relaxed) {
                drop(tx.send(LoadStreamEvent::Finished {
                    input_sha256,
                    bounds,
                    has_rgb,
                    has_classifications: false,
                }));
            }
        }
        Err(err) => {
            if !cancel.load(Ordering::Relaxed) {
                drop(tx.send(LoadStreamEvent::Error(err)));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit_scan;
    use e57::{E57Writer, Quaternion, Record, Translation};
    use std::path::PathBuf;
    use std::sync::mpsc;

    fn temp_e57_path(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "pcc_test_{}_{}_{}.e57",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    #[test]
    fn single_scan_cartesian_rgb_and_intensity_u16_roundtrip() {
        let path = temp_e57_path("single_cart");
        let mut writer = E57Writer::from_file(&path, "root-guid-1").unwrap();
        let proto = vec![
            Record::CARTESIAN_X_F64,
            Record::CARTESIAN_Y_F64,
            Record::CARTESIAN_Z_F64,
            Record::COLOR_RED_U8,
            Record::COLOR_GREEN_U8,
            Record::COLOR_BLUE_U8,
            Record::INTENSITY_U16,
        ];
        let mut pc = writer.add_pointcloud("scan-guid-1", proto).unwrap();
        pc.set_name(Some("station_a".into()));

        let (base_x, base_y, base_z) = (500_000.0, 4_500_000.0, 650.0);
        let samples = [
            (base_x, base_y, base_z, 255i64, 0i64, 0i64, 0i64),
            (base_x + 2.5, base_y + 1.0, base_z + 0.5, 0, 128, 64, 32_768),
            (
                base_x + 5.0,
                base_y - 1.5,
                base_z + 1.25,
                10,
                20,
                240,
                65_535,
            ),
        ];
        for (x, y, z, r, g, b, inten) in samples {
            pc.add_point(vec![
                RecordValue::Double(x),
                RecordValue::Double(y),
                RecordValue::Double(z),
                RecordValue::Integer(r),
                RecordValue::Integer(g),
                RecordValue::Integer(b),
                RecordValue::Integer(inten),
            ])
            .unwrap();
        }
        pc.finalize().unwrap();
        writer.finalize().unwrap();

        let cloud = PointCloud::from_las_path(&path).unwrap();
        assert_eq!(cloud.points.len(), 3);
        assert!(cloud.has_rgb);
        assert!(!cloud.has_classifications);
        assert_eq!(cloud.crs.units, "m");
        assert!(cloud.input_sha256.as_ref().is_some_and(|h| h.len() == 64));

        let p0_w = cloud.local_to_world(glam::Vec3::from_array(cloud.points[0].pos));
        assert!((p0_w.x - base_x).abs() < 1e-4);
        assert!((p0_w.y - base_y).abs() < 1e-4);
        assert!((p0_w.z - base_z).abs() < 1e-4);
        assert_eq!(cloud.points[0].rgba, [255, 0, 0, 255]);
        assert!((cloud.points[0].intensity() - 0.0).abs() < 1e-3);
        assert_eq!(cloud.points[1].rgba, [0, 128, 64, 255]);
        assert!((cloud.points[1].intensity() - 0.5).abs() < 1e-2);
        assert_eq!(cloud.points[2].rgba, [10, 20, 240, 255]);
        assert!((cloud.points[2].intensity() - 1.0).abs() < 1e-3);

        let audit = audit_scan(&cloud);
        assert_eq!(audit.point_count, 3);
        assert!(audit.crs_warning.is_none());

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn multi_scan_applies_pose_rotation_and_translation_in_f64() {
        let path = temp_e57_path("multi_pose");
        let mut writer = E57Writer::from_file(&path, "root-guid-multi").unwrap();
        let proto = vec![
            Record::CARTESIAN_X_F64,
            Record::CARTESIAN_Y_F64,
            Record::CARTESIAN_Z_F64,
            Record::INTENSITY_UNIT_F32,
        ];
        let mut pc1 = writer.add_pointcloud("scan-1", proto.clone()).unwrap();
        pc1.add_point(vec![
            RecordValue::Double(1.0),
            RecordValue::Double(0.0),
            RecordValue::Double(0.0),
            RecordValue::Single(0.25),
        ])
        .unwrap();
        pc1.finalize().unwrap();

        let mut pc2 = writer.add_pointcloud("scan-2", proto).unwrap();
        let half = std::f64::consts::FRAC_1_SQRT_2;
        let pose = Transform {
            rotation: Quaternion {
                w: half,
                x: 0.0,
                y: 0.0,
                z: half,
            },
            translation: Translation {
                x: 500_000.0,
                y: 4_500_000.0,
                z: 100.0,
            },
        };
        pc2.set_transform(Some(pose.clone()));
        pc2.add_point(vec![
            RecordValue::Double(1.0),
            RecordValue::Double(0.0),
            RecordValue::Double(0.0),
            RecordValue::Single(0.80),
        ])
        .unwrap();
        pc2.finalize().unwrap();
        writer.finalize().unwrap();

        let cloud = load_e57_path(&path, &AtomicBool::new(false)).unwrap();
        assert_eq!(cloud.points.len(), 2);
        assert!(!cloud.has_rgb);

        let w0 = cloud.local_to_world(glam::Vec3::from_array(cloud.points[0].pos));
        let w1 = cloud.local_to_world(glam::Vec3::from_array(cloud.points[1].pos));
        assert!((w0.x - 1.0).abs() < 0.25 && w0.y.abs() < 0.25 && w0.z.abs() < 0.25);
        assert!(
            (w1.x - 500_000.0).abs() < 0.25
                && (w1.y - 4_500_001.0).abs() < 0.25
                && (w1.z - 100.0).abs() < 0.25
        );
        assert!((cloud.points[0].intensity() - 0.25).abs() < 1e-2);
        assert!((cloud.points[1].intensity() - 0.80).abs() < 1e-2);

        let exact = apply_e57_pose(1.0, 0.0, 0.0, Some(&pose));
        assert!((exact[0] - 500_000.0).abs() < 1e-9);
        assert!((exact[1] - 4_500_001.0).abs() < 1e-9);
        assert!((exact[2] - 100.0).abs() < 1e-9);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn spherical_points_and_f64_intensity_and_unit_rgb_decode() {
        let path = temp_e57_path("spherical");
        let mut writer = E57Writer::from_file(&path, "root-guid-sph").unwrap();
        let proto = vec![
            Record::SPHERICAL_RANGE_F64,
            Record::SPHERICAL_AZIMUTH_F64,
            Record::SPHERICAL_ELEVATION_F64,
            Record::COLOR_RED_UNIT_F32,
            Record::COLOR_GREEN_UNIT_F32,
            Record::COLOR_BLUE_UNIT_F32,
            Record {
                name: RecordName::Intensity,
                data_type: RecordDataType::F64,
            },
        ];
        let mut pc = writer.add_pointcloud("scan-sph", proto).unwrap();
        pc.set_intensity_limits(Some(IntensityLimits {
            intensity_min: Some(RecordValue::Double(100.0)),
            intensity_max: Some(RecordValue::Double(200.0)),
        }));
        pc.add_point(vec![
            RecordValue::Double(10.0),
            RecordValue::Double(0.0),
            RecordValue::Double(0.0),
            RecordValue::Single(1.0),
            RecordValue::Single(0.5),
            RecordValue::Single(0.0),
            RecordValue::Double(100.0),
        ])
        .unwrap();
        pc.add_point(vec![
            RecordValue::Double(10.0),
            RecordValue::Double(std::f64::consts::FRAC_PI_2),
            RecordValue::Double(0.0),
            RecordValue::Single(0.0),
            RecordValue::Single(0.25),
            RecordValue::Single(1.0),
            RecordValue::Double(200.0),
        ])
        .unwrap();
        pc.finalize().unwrap();
        writer.finalize().unwrap();

        let cloud = load_e57_path(&path, &AtomicBool::new(false)).unwrap();
        assert_eq!(cloud.points.len(), 2);
        assert!(cloud.has_rgb);

        let w0 = cloud.local_to_world(glam::Vec3::from_array(cloud.points[0].pos));
        let w1 = cloud.local_to_world(glam::Vec3::from_array(cloud.points[1].pos));
        assert!((w0.x - 10.0).abs() < 1e-4 && w0.y.abs() < 1e-4 && w0.z.abs() < 1e-4);
        assert!(w1.x.abs() < 1e-4 && (w1.y - 10.0).abs() < 1e-4 && w1.z.abs() < 1e-4);
        assert_eq!(cloud.points[0].rgba, [255, 128, 0, 255]);
        assert_eq!(cloud.points[1].rgba, [0, 64, 255, 255]);
        assert!((cloud.points[0].intensity() - 0.0).abs() < 1e-3);
        assert!((cloud.points[1].intensity() - 1.0).abs() < 1e-3);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn cancellation_empty_corrupt_and_streaming_behave_cleanly() {
        let path = temp_e57_path("stream");
        let mut writer = E57Writer::from_file(&path, "root-guid-stream").unwrap();
        let proto = vec![
            Record::CARTESIAN_X_F32,
            Record::CARTESIAN_Y_F32,
            Record::CARTESIAN_Z_F32,
        ];
        let mut pc = writer.add_pointcloud("scan-stream", proto).unwrap();
        for i in 0..8 {
            pc.add_point(vec![
                RecordValue::Single(i as f32),
                RecordValue::Single((i * 2) as f32),
                RecordValue::Single(0.5),
            ])
            .unwrap();
        }
        pc.finalize().unwrap();
        writer.finalize().unwrap();

        let err = load_e57_path(&path, &AtomicBool::new(true)).unwrap_err();
        assert!(matches!(err, PccError::Cancelled(_)));

        let (tx, rx) = mpsc::channel();
        PointCloud::stream_from_las_path(&path, &AtomicBool::new(false), &tx);
        let events: Vec<LoadStreamEvent> = rx.try_iter().collect();
        assert!(events
            .iter()
            .any(|e| matches!(e, LoadStreamEvent::Header { .. })));
        assert!(events
            .iter()
            .any(|e| matches!(e, LoadStreamEvent::Chunk { points, .. } if points.len() == 8)));
        assert!(events
            .iter()
            .any(|e| matches!(e, LoadStreamEvent::Finished { .. })));

        let empty_path = temp_e57_path("empty");
        let mut empty_writer = E57Writer::from_file(&empty_path, "empty-guid").unwrap();
        empty_writer.finalize().unwrap();
        let err = load_e57_path(&empty_path, &AtomicBool::new(false)).unwrap_err();
        assert!(matches!(err, PccError::InvalidData(_)));

        let bad_path = temp_e57_path("corrupt");
        std::fs::write(&bad_path, b"not an e57 file at all").unwrap();
        let err = load_e57_path(&bad_path, &AtomicBool::new(false)).unwrap_err();
        assert!(matches!(err, PccError::InvalidData(_)));

        std::fs::remove_file(&path).ok();
        std::fs::remove_file(&empty_path).ok();
        std::fs::remove_file(&bad_path).ok();
    }

    #[test]
    fn header_bounds_single_pass_uses_cartesian_bounds_center() {
        let path = temp_e57_path("hdr_bounds");
        let mut writer = E57Writer::from_file(&path, "root-guid-hdr").unwrap();
        let proto = vec![
            Record::CARTESIAN_X_F64,
            Record::CARTESIAN_Y_F64,
            Record::CARTESIAN_Z_F64,
        ];
        let mut pc = writer.add_pointcloud("scan-hdr", proto).unwrap();
        pc.add_point(vec![
            RecordValue::Double(10.0),
            RecordValue::Double(20.0),
            RecordValue::Double(5.0),
        ])
        .unwrap();
        pc.add_point(vec![
            RecordValue::Double(12.0),
            RecordValue::Double(22.0),
            RecordValue::Double(6.0),
        ])
        .unwrap();
        // Deliberately wider/shifted header bounds prove single-pass derives origin_world
        // from cartesianBounds rather than buffering all points to compute it.
        pc.set_cartesian_bounds(Some(e57::CartesianBounds {
            x_min: Some(0.0),
            x_max: Some(100.0),
            y_min: Some(200.0),
            y_max: Some(400.0),
            z_min: Some(10.0),
            z_max: Some(50.0),
        }));
        pc.finalize().unwrap();
        writer.finalize().unwrap();

        let cloud = load_e57_path(&path, &AtomicBool::new(false)).unwrap();
        assert_eq!(cloud.points.len(), 2);
        assert!((cloud.origin_world.x - 50.0).abs() < 1e-9);
        assert!((cloud.origin_world.y - 300.0).abs() < 1e-9);
        assert!((cloud.origin_world.z - 10.0).abs() < 1e-9);
        // Reported bounds still reflect actual decoded points.
        assert!((cloud.bounds.min_world[0] - 10.0).abs() < 1e-9);
        assert!((cloud.bounds.max_world[0] - 12.0).abs() < 1e-9);
        assert!((cloud.bounds.min_world[1] - 20.0).abs() < 1e-9);
        assert!((cloud.bounds.max_world[1] - 22.0).abs() < 1e-9);
        assert!((cloud.bounds.min_world[2] - 5.0).abs() < 1e-9);
        assert!((cloud.bounds.max_world[2] - 6.0).abs() < 1e-9);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn e57_with_state_plane_ftus_wkt_reports_meters() {
        let path = temp_e57_path("ftus_wkt");
        let wkt = r#"PROJCS["NAD83 / Idaho West (ftUS)",GEOGCS["NAD83",DATUM["North_American_Datum_1983"]],UNIT["US survey foot",0.3048006096012192,AUTHORITY["EPSG","9003"]]]"#;
        let mut writer = E57Writer::from_file(&path, "root-guid-ftus").unwrap();
        writer.set_coordinate_metadata(Some(wkt.to_string()));
        let proto = vec![
            Record::CARTESIAN_X_F64,
            Record::CARTESIAN_Y_F64,
            Record::CARTESIAN_Z_F64,
        ];
        let mut pc = writer.add_pointcloud("scan-ftus", proto).unwrap();
        pc.add_point(vec![
            RecordValue::Double(100.0),
            RecordValue::Double(200.0),
            RecordValue::Double(50.0),
        ])
        .unwrap();
        pc.finalize().unwrap();
        writer.finalize().unwrap();

        let cloud = load_e57_path(&path, &AtomicBool::new(false)).unwrap();
        assert_eq!(cloud.crs.units, "m");
        assert!(cloud.crs.wkt.is_none());
        assert!(cloud.crs.label.contains("NAD83 / Idaho West (ftUS)"));
        assert!(cloud.crs.label.contains("E57 XYZ in meters"));
        assert!(audit_scan(&cloud).crs_warning.is_none());

        let (tx, rx) = mpsc::channel();
        stream_from_e57_path(&path, &AtomicBool::new(false), &tx);
        let header_crs = rx
            .try_iter()
            .find_map(|e| match e {
                LoadStreamEvent::Header { crs, .. } => Some(crs),
                _ => None,
            })
            .unwrap();
        assert_eq!(header_crs.units, "m");
        assert!(header_crs.wkt.is_none());
        assert!(header_crs.label.contains("E57 XYZ in meters"));

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn mixed_bounds_multi_scan_keeps_submm_world_precision() {
        let path = temp_e57_path("mixed_bounds");
        let mut writer = E57Writer::from_file(&path, "root-guid-mixed").unwrap();
        let proto = vec![
            Record::CARTESIAN_X_F64,
            Record::CARTESIAN_Y_F64,
            Record::CARTESIAN_Z_F64,
        ];
        let (base_x, base_y, base_z) = (500_000.0, 4_500_000.0, 100.0);
        // Scan A declares bounds near (0, 0, 0) while scan B omits bounds and transforms
        // into State Plane (~500 km away). estimate_header_bounds must return None so we
        // fall back to actual decoded coordinates rather than anchoring at (0, 0, 0).
        let mut pc_a = writer.add_pointcloud("scan-a", proto.clone()).unwrap();
        pc_a.set_cartesian_bounds(Some(e57::CartesianBounds {
            x_min: Some(0.0),
            x_max: Some(1.0),
            y_min: Some(0.0),
            y_max: Some(1.0),
            z_min: Some(0.0),
            z_max: Some(1.0),
        }));
        pc_a.add_point(vec![
            RecordValue::Double(base_x),
            RecordValue::Double(base_y),
            RecordValue::Double(base_z),
        ])
        .unwrap();
        pc_a.finalize().unwrap();

        let mut pc_b = writer.add_pointcloud("scan-b", proto).unwrap();
        let pose = Transform {
            rotation: Quaternion {
                w: 1.0,
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            translation: Translation {
                x: base_x,
                y: base_y,
                z: base_z,
            },
        };
        pc_b.set_transform(Some(pose));
        pc_b.add_point(vec![
            RecordValue::Double(1.2345),
            RecordValue::Double(2.3456),
            RecordValue::Double(3.4567),
        ])
        .unwrap();
        // Call after add_point because e57::E57Writer updates cartesian_bounds during add_point.
        pc_b.set_cartesian_bounds(None);
        pc_b.finalize().unwrap();
        writer.finalize().unwrap();

        let opened = open_e57_file(&path).unwrap();
        assert!(estimate_header_bounds(&opened.pointclouds).is_none());
        drop(opened);

        let cloud = load_e57_path(&path, &AtomicBool::new(false)).unwrap();
        assert_eq!(cloud.points.len(), 2);
        let w0 = cloud.local_to_world(glam::Vec3::from_array(cloud.points[0].pos));
        let w1 = cloud.local_to_world(glam::Vec3::from_array(cloud.points[1].pos));
        assert!((w0.x - base_x).abs() < 1e-3);
        assert!((w0.y - base_y).abs() < 1e-3);
        assert!((w0.z - base_z).abs() < 1e-3);
        assert!((w1.x - (base_x + 1.2345)).abs() < 1e-3);
        assert!((w1.y - (base_y + 2.3456)).abs() < 1e-3);
        assert!((w1.z - (base_z + 3.4567)).abs() < 1e-3);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn header_bounds_offset_by_1e6_rebases_for_submm_precision() {
        let path = temp_e57_path("hdr_offset_1e6");
        let mut writer = E57Writer::from_file(&path, "root-guid-rebase").unwrap();
        let proto = vec![
            Record::CARTESIAN_X_F64,
            Record::CARTESIAN_Y_F64,
            Record::CARTESIAN_Z_F64,
        ];
        let mut pc = writer.add_pointcloud("scan-rebase", proto).unwrap();
        let pts = [(10.1234, 20.5678, 5.25), (12.8765, 22.3456, 6.75)];
        for (x, y, z) in pts {
            pc.add_point(vec![
                RecordValue::Double(x),
                RecordValue::Double(y),
                RecordValue::Double(z),
            ])
            .unwrap();
        }
        // Offset header bounds by 1e6 m so single-pass triggers precision re-basing.
        pc.set_cartesian_bounds(Some(e57::CartesianBounds {
            x_min: Some(1_000_010.0),
            x_max: Some(1_000_013.0),
            y_min: Some(1_000_020.0),
            y_max: Some(1_000_023.0),
            z_min: Some(5.0),
            z_max: Some(7.0),
        }));
        pc.finalize().unwrap();
        writer.finalize().unwrap();

        let opened = open_e57_file(&path).unwrap();
        assert!(estimate_header_bounds(&opened.pointclouds).is_some());
        drop(opened);

        let cloud = load_e57_path(&path, &AtomicBool::new(false)).unwrap();
        assert_eq!(cloud.points.len(), 2);
        assert!(cloud.origin_world.x < 100.0);
        assert!(cloud.origin_world.y < 100.0);
        for (i, &(ex, ey, ez)) in pts.iter().enumerate() {
            let w = cloud.local_to_world(glam::Vec3::from_array(cloud.points[i].pos));
            assert!(
                (w.x - ex).abs() < 1e-3,
                "x err at {}: {}",
                i,
                (w.x - ex).abs()
            );
            assert!(
                (w.y - ey).abs() < 1e-3,
                "y err at {}: {}",
                i,
                (w.y - ey).abs()
            );
            assert!(
                (w.z - ez).abs() < 1e-3,
                "z err at {}: {}",
                i,
                (w.z - ez).abs()
            );
        }

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn all_black_rgb_scan_reports_has_rgb_true() {
        let path = temp_e57_path("all_black_rgb");
        let mut writer = E57Writer::from_file(&path, "root-guid-black").unwrap();
        let proto = vec![
            Record::CARTESIAN_X_F64,
            Record::CARTESIAN_Y_F64,
            Record::CARTESIAN_Z_F64,
            Record::COLOR_RED_U8,
            Record::COLOR_GREEN_U8,
            Record::COLOR_BLUE_U8,
        ];
        let mut pc = writer.add_pointcloud("scan-black", proto).unwrap();
        for i in 0..4 {
            pc.add_point(vec![
                RecordValue::Double(i as f64),
                RecordValue::Double(0.0),
                RecordValue::Double(0.0),
                RecordValue::Integer(0),
                RecordValue::Integer(0),
                RecordValue::Integer(0),
            ])
            .unwrap();
        }
        pc.finalize().unwrap();
        writer.finalize().unwrap();

        let cloud = load_e57_path(&path, &AtomicBool::new(false)).unwrap();
        assert!(cloud.has_rgb);
        assert_eq!(cloud.points.len(), 4);
        assert!(cloud.points.iter().all(|p| p.rgba == [0, 0, 0, 255]));

        let (tx, rx) = mpsc::channel();
        stream_from_e57_path(&path, &AtomicBool::new(false), &tx);
        let mut chunk_has_rgb = None;
        let mut finished_has_rgb = None;
        for ev in rx.try_iter() {
            match ev {
                LoadStreamEvent::Chunk { has_rgb, .. } => chunk_has_rgb = Some(has_rgb),
                LoadStreamEvent::Finished { has_rgb, .. } => finished_has_rgb = Some(has_rgb),
                LoadStreamEvent::Error(e) => panic!("unexpected stream error: {}", e),
                LoadStreamEvent::Header { .. } => {}
            }
        }
        assert_eq!(chunk_has_rgb, Some(true));
        assert_eq!(finished_has_rgb, Some(true));

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn stream_and_load_agree_on_intensity_for_scan_larger_than_chunk() {
        let path = temp_e57_path("intensity_parity");
        let n_points = STREAM_CHUNK_POINTS + 10_000;
        let mut writer = E57Writer::from_file(&path, "root-guid-parity").unwrap();
        let proto = vec![
            Record::CARTESIAN_X_F32,
            Record::CARTESIAN_Y_F32,
            Record::CARTESIAN_Z_F32,
            Record::INTENSITY_U16,
        ];
        let mut pc = writer.add_pointcloud("scan-parity", proto).unwrap();
        // Omit explicit intensity_limits so both paths resolve from prototype [0..=65535].
        pc.set_intensity_limits(None);
        for i in 0..n_points {
            let inten = if i < STREAM_CHUNK_POINTS {
                ((i * 16_384) / STREAM_CHUNK_POINTS) as i64
            } else {
                let tail = i - STREAM_CHUNK_POINTS;
                (32_768 + (tail * 32_767) / 9_999) as i64
            };
            pc.add_point(vec![
                RecordValue::Single((i % 1_000) as f32),
                RecordValue::Single((i / 1_000) as f32),
                RecordValue::Single(0.0),
                RecordValue::Integer(inten),
            ])
            .unwrap();
        }
        pc.finalize().unwrap();
        writer.finalize().unwrap();

        let loaded = load_e57_path(&path, &AtomicBool::new(false)).unwrap();
        assert_eq!(loaded.points.len(), n_points);

        let (tx, rx) = mpsc::channel();
        stream_from_e57_path(&path, &AtomicBool::new(false), &tx);
        let mut streamed_pts = Vec::with_capacity(n_points);
        let mut saw_finished = false;
        let mut chunk_count = 0usize;
        for ev in rx.try_iter() {
            match ev {
                LoadStreamEvent::Chunk { points, .. } => {
                    chunk_count += 1;
                    streamed_pts.extend(points);
                }
                LoadStreamEvent::Finished { .. } => saw_finished = true,
                LoadStreamEvent::Error(e) => panic!("unexpected stream error: {}", e),
                LoadStreamEvent::Header { .. } => {}
            }
        }
        assert!(saw_finished);
        assert!(chunk_count >= 2);
        assert_eq!(streamed_pts.len(), n_points);
        for (idx, (lp, sp)) in loaded.points.iter().zip(streamed_pts.iter()).enumerate() {
            assert_eq!(
                lp.intensity().to_bits(),
                sp.intensity().to_bits(),
                "intensity mismatch at point {}",
                idx
            );
        }
        // Chunk 1 stays below 0.3 while tail rises to ~1.0 (never crushed by chunk-1 max).
        assert!(loaded.points[STREAM_CHUNK_POINTS - 1].intensity() < 0.3);
        assert!(loaded.points[n_points - 1].intensity() > 0.99);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn stream_cancel_mid_scan_stops_without_finished() {
        let path = temp_e57_path("cancel_mid");
        let n_points = STREAM_CHUNK_POINTS + 65_536;
        let mut writer = E57Writer::from_file(&path, "root-guid-cancel").unwrap();
        let proto = vec![
            Record::CARTESIAN_X_F32,
            Record::CARTESIAN_Y_F32,
            Record::CARTESIAN_Z_F32,
        ];
        let mut pc = writer.add_pointcloud("scan-cancel", proto).unwrap();
        for i in 0..n_points {
            pc.add_point(vec![
                RecordValue::Single((i % 500) as f32),
                RecordValue::Single((i / 500) as f32),
                RecordValue::Single(0.0),
            ])
            .unwrap();
        }
        pc.finalize().unwrap();
        writer.finalize().unwrap();

        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let path_worker = path.clone();
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            stream_from_e57_path(&path_worker, &cancel_worker, &tx);
        });

        let mut saw_header = false;
        let mut saw_chunk = false;
        let mut saw_finished = false;
        let mut saw_error = false;
        let mut streamed_pts = 0usize;
        for ev in rx {
            match ev {
                LoadStreamEvent::Header { .. } => saw_header = true,
                LoadStreamEvent::Chunk { points, .. } => {
                    streamed_pts += points.len();
                    if !saw_chunk {
                        saw_chunk = true;
                        cancel.store(true, Ordering::SeqCst);
                    }
                }
                LoadStreamEvent::Finished { .. } => saw_finished = true,
                LoadStreamEvent::Error(_) => saw_error = true,
            }
        }
        handle.join().unwrap();
        assert!(saw_header);
        assert!(saw_chunk);
        assert!(!saw_finished);
        assert!(!saw_error);
        assert!(streamed_pts < n_points);

        std::fs::remove_file(&path).ok();
    }
}
