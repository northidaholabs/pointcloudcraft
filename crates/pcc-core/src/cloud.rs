use crate::qa::sha256_file_cancellable;
use crate::{PccError, Result};
use bytemuck::{Pod, Zeroable};
use glam::{DVec3, Vec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

static NEXT_CLOUD_ID: AtomicU64 = AtomicU64::new(1);

/// Return a process-unique monotonic identifier for a newly loaded or created `PointCloud`.
pub fn next_cloud_id() -> u64 {
    NEXT_CLOUD_ID.fetch_add(1, Ordering::Relaxed)
}

/// GPU-ready packed point vertex (20 bytes, 17% smaller than 24 B with zero precision loss).
/// Coordinates are camera-relative f32 shifted by `PointCloud::origin_world` (f64)
/// so large State Plane / UTM coordinates never suffer float jitter.
/// `packed_ic` packs `(intensity_u16 << 16) | (sor_outlier_bit8) | (classification_u8)`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CloudPointGpu {
    pub pos: [f32; 3],
    /// Packed RGBA8 color (R, G, B, 255).
    pub rgba: [u8; 4],
    /// High 16 bits: normalized intensity [0..=65535]; bit 8: SOR outlier flag; low 8 bits: ASPRS classification.
    pub packed_ic: u32,
}

const _: () = assert!(std::mem::size_of::<CloudPointGpu>() == 20);

impl CloudPointGpu {
    #[inline]
    pub fn new(pos: [f32; 3], intensity_norm: f32, rgba: [u8; 4], classification: u8) -> Self {
        let i16_u = (intensity_norm.clamp(0.0, 1.0) * 65535.0).round() as u32;
        Self {
            pos,
            rgba,
            packed_ic: (i16_u << 16) | (classification as u32),
        }
    }

    #[inline]
    pub fn from_raw_intensity(
        pos: [f32; 3],
        raw_intensity: u16,
        rgba: [u8; 4],
        classification: u8,
    ) -> Self {
        Self {
            pos,
            rgba,
            packed_ic: ((raw_intensity as u32) << 16) | (classification as u32),
        }
    }

    #[inline]
    pub fn raw_intensity(self) -> u16 {
        (self.packed_ic >> 16) as u16
    }

    #[inline]
    pub fn intensity(self) -> f32 {
        (self.packed_ic >> 16) as f32 / 65535.0
    }

    #[inline]
    pub fn set_intensity(&mut self, intensity_norm: f32) {
        let i16_u = (intensity_norm.clamp(0.0, 1.0) * 65535.0).round() as u32;
        self.packed_ic = (i16_u << 16) | (self.packed_ic & 0xFFFF);
    }

    #[inline]
    pub fn classification(self) -> u8 {
        (self.packed_ic & 0xFF) as u8
    }

    #[inline]
    pub fn set_classification(&mut self, cls: u8) {
        self.packed_ic = (self.packed_ic & 0xFFFF_FF00) | (cls as u32);
    }

    #[inline]
    pub fn is_sor_outlier(self) -> bool {
        (self.packed_ic & crate::sor::SOR_OUTLIER_BIT) != 0
    }

    #[inline]
    pub fn set_sor_outlier(&mut self, flagged: bool) {
        if flagged {
            self.packed_ic |= crate::sor::SOR_OUTLIER_BIT;
        } else {
            self.packed_ic &= !crate::sor::SOR_OUTLIER_BIT;
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CloudBounds {
    pub min_world: [f64; 3],
    pub max_world: [f64; 3],
    pub min_local: [f32; 3],
    pub max_local: [f32; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrsInfo {
    pub label: String,
    pub units: String,
    pub wkt: Option<String>,
}

impl Default for CrsInfo {
    fn default() -> Self {
        Self {
            label: "Local / Unknown CRS".to_string(),
            units: "unknown".to_string(),
            wkt: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CloudSummary {
    pub source: String,
    pub point_count: usize,
    pub origin_world: [f64; 3],
    pub bounds: CloudBounds,
    pub crs: CrsInfo,
    pub class_counts: Vec<(u8, usize)>,
}

#[derive(Debug, Clone)]
pub struct PointCloud {
    /// Monotonic process-unique identity used to invalidate caches across equal-length reloads.
    pub id: u64,
    pub source_path: Option<PathBuf>,
    /// Load-time SHA-256 of the source file so receipts attest to the exact bytes loaded.
    pub input_sha256: Option<String>,
    pub name: String,
    pub is_demo: bool,
    /// Double-precision world origin subtracted from every point before GPU upload.
    pub origin_world: DVec3,
    pub bounds: CloudBounds,
    pub crs: CrsInfo,
    /// True when the source cloud contains non-zero RGB color data.
    pub has_rgb: bool,
    /// True when the source cloud contains classified ASPRS points (code >= 2).
    pub has_classifications: bool,
    /// Shared zero-copy GPU vertex buffer (Arc<Vec<...>> avoids reallocation on wrap).
    pub points: Arc<Vec<CloudPointGpu>>,
    /// Active datum shift / Helmert / ICP registration provenance inherited by exports.
    pub registration: Option<crate::RegistrationProvenance>,
    /// Lossless 10-variant typed scalar fields attached 1:1 with `points`.
    pub scalar_fields: std::collections::BTreeMap<String, crate::ScalarField>,
    /// Currently selected scalar field for non-mutating display coloring.
    pub active_scalar_field: Option<String>,
    /// Undocumented LAS Extra Bytes (`data_type == 0`) preserved verbatim across LAS -> LAS.
    pub opaque_extra_bytes: Option<crate::OpaqueExtraBytes>,
    /// Source LAS header and per-point metadata for byte-identical LAS -> LAS round-trips.
    pub las_roundtrip: Option<Arc<crate::LasRoundtripMeta>>,
}

/// Incremental events emitted by `PointCloud::stream_from_las_path` so desktop UIs
/// can render the first coarse chunk of an 80M+ point `.copc.laz` or `.las` scan in
/// `<300 ms` while the remaining chunks and SHA-256 hash stream in the background.
pub enum LoadStreamEvent {
    Header {
        source_path: PathBuf,
        name: String,
        expected_points: u64,
        origin_world: DVec3,
        bounds: CloudBounds,
        crs: CrsInfo,
        copc_node_count: Option<usize>,
    },
    Chunk {
        points: Vec<CloudPointGpu>,
        has_rgb: bool,
        has_classifications: bool,
    },
    Finished {
        input_sha256: String,
        bounds: CloudBounds,
        has_rgb: bool,
        has_classifications: bool,
    },
    Error(PccError),
}

/// Convert raw LAS 8-bit or 16-bit color channels into normalized 8-bit RGBA using
/// a file-level bit-depth flag (`is_16bit_color`), preventing dark 16-bit pixels
/// (e.g. 200/65535) from being misread as bright 8-bit values.
pub fn scale_las_color(red: u16, green: u16, blue: u16, is_16bit_color: bool) -> [u8; 4] {
    if is_16bit_color {
        [(red >> 8) as u8, (green >> 8) as u8, (blue >> 8) as u8, 255]
    } else {
        [red as u8, green as u8, blue as u8, 255]
    }
}

/// Normalize LAS intensity by the file's observed maximum so 8-bit, 12-bit, and 16-bit
/// LiDAR sensors all render with full dynamic range.
pub fn normalize_intensity(raw: u16, max_intensity: u16) -> f32 {
    if max_intensity == 0 {
        0.5
    } else {
        (raw as f32 / max_intensity as f32).clamp(0.0, 1.0)
    }
}

/// Compute P2–P98 intensity contrast bounds from a strided subsample (up to 16,384 points)
/// so retroreflective road signs/outliers never crush asphalt & lane markings to black.
pub fn intensity_percentile_range(samples: &[u16]) -> (u16, u16) {
    if samples.is_empty() {
        return (0, 0);
    }
    const MAX_SUB: usize = 16_384;
    let step = (samples.len() / MAX_SUB).max(1);
    let mut sub: Vec<u16> = samples.iter().step_by(step).copied().collect();
    sub.sort_unstable();
    let n = sub.len();
    let p2 = sub[(n * 2) / 100];
    let p98 = sub[((n * 98) / 100).min(n - 1)];
    if p98 > p2 {
        (p2, p98)
    } else {
        let lo = sub[0];
        let hi = sub[n - 1];
        (lo, hi)
    }
}

/// Normalize raw LAS intensity against a `(lo, hi)` percentile contrast window.
pub fn normalize_intensity_range(raw: u16, lo: u16, hi: u16) -> f32 {
    if hi <= lo {
        normalize_intensity(raw, hi)
    } else {
        ((raw.saturating_sub(lo)) as f32 / (hi - lo) as f32).clamp(0.0, 1.0)
    }
}

impl PointCloud {
    /// Load a `.las` or `.laz` file with f64 origin-shift precision, load-time SHA-256
    /// provenance, bounded pre-allocation, true point-derived bounds, and chunked conversion.
    pub fn from_las_path(path: impl AsRef<Path>) -> Result<Self> {
        let never_cancel = AtomicBool::new(false);
        Self::from_las_path_cancellable(path, &never_cancel)
    }

    /// Cancellable variant of `from_las_path` so overlapping UI drops immediately abort
    /// the superseded worker instead of decoding two full clouds in RAM simultaneously.
    pub fn from_las_path_cancellable(path: impl AsRef<Path>, cancel: &AtomicBool) -> Result<Self> {
        let path = path.as_ref();
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("ply"))
        {
            return Self::from_ply_path_cancellable(path, cancel);
        }
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("tzf"))
        {
            return crate::tzf::load_tzf_path(path, cancel);
        }
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("e57"))
        {
            return crate::e57_io::load_e57_path(path, cancel);
        }
        if crate::ascii_parse::is_ascii_cloud_path(path) {
            return crate::ascii_io::load_ascii_path(path, cancel);
        }
        let meta_before = std::fs::metadata(path)?;
        if !meta_before.is_file() {
            return Err(PccError::InvalidData(format!(
                "Path is not a regular file: {}",
                path.display()
            )));
        }
        let file_len = meta_before.len();
        let mtime_before = meta_before.modified().ok();

        // Run streaming SHA-256 concurrently with LAS parsing so both share the OS page cache.
        // External cancel or an early parse error sets `local_abort` so the hash worker stops promptly.
        let local_abort = AtomicBool::new(false);
        std::thread::scope(|s| {
            let hash_handle = s.spawn(|| {
                if cancel.load(Ordering::Relaxed) {
                    return Err(PccError::InvalidData("Load cancelled".into()));
                }
                sha256_file_cancellable(path, &local_abort).and_then(|h| {
                    if cancel.load(Ordering::Relaxed) {
                        Err(PccError::InvalidData("Load cancelled".into()))
                    } else {
                        Ok(h)
                    }
                })
            });

            let parse_res: Result<Self> = (|| {
                if cancel.load(Ordering::Relaxed) {
                    return Err(PccError::InvalidData("Load cancelled".into()));
                }
                let mut reader = las::Reader::from_path(path)?;
                let header = reader.header().clone();
                let expected = header.number_of_points();
                if expected == 0 {
                    return Err(PccError::InvalidData(
                        "LAS/LAZ file contains 0 points".into(),
                    ));
                }

                // Guard against corrupt/untrusted LAS headers claiming e.g. 10^12 points (OOM/abort).
                // Worst-case LAZ compression is ~1.25 bytes/pt (16x over 20-byte LAS format 0);
                // cap initial Vec reservation at 16M points (Vec grows dynamically if needed).
                const MIN_LAS_RECORD_BYTES: u64 = 20;
                const MAX_LAZ_COMPRESSION_RATIO: u64 = 16;
                const MAX_INITIAL_CAPACITY: u64 = 16_000_000;
                let max_plausible = file_len
                    .saturating_mul(MAX_LAZ_COMPRESSION_RATIO)
                    .checked_div(MIN_LAS_RECORD_BYTES)
                    .unwrap_or(0)
                    .max(1024);
                let initial_cap = expected.min(max_plausible).min(MAX_INITIAL_CAPACITY) as usize;

                let crs = extract_crs_from_header(&header);
                let extra_descs = crate::parse_las_extra_bytes_vlr(&header);
                let extra_stride = header.point_format().extra_bytes as usize;
                let has_extra = !extra_descs.is_empty() && extra_stride > 0;
                let src_pf = *header.point_format();
                let src_version = (header.version().major, header.version().minor);
                let src_fmt_id = src_pf.to_u8().unwrap_or(7);
                let src_tf = header.transforms();
                let src_transforms = [
                    (src_tf.x.scale, src_tf.x.offset),
                    (src_tf.y.scale, src_tf.y.offset),
                    (src_tf.z.scale, src_tf.z.offset),
                ];

                const CHUNK_SIZE: usize = 65_536;
                let mut points: Vec<CloudPointGpu> = Vec::with_capacity(initial_cap);
                let mut has_color_flags: Vec<bool> = Vec::with_capacity(initial_cap);
                let mut extra_bytes_warnings: Vec<String> = Vec::new();
                let mut extra_decoder = if has_extra {
                    match crate::LasExtraChunkDecoder::new(&extra_descs, extra_stride, initial_cap)
                    {
                        Ok(dec) => Some(dec),
                        Err(err) => {
                            extra_bytes_warnings.push(format!("las_extra_bytes_ignored: {err}"));
                            None
                        }
                    }
                } else {
                    None
                };
                let mut point_attrs = extra_decoder.is_some().then(|| {
                    crate::LasPointAttrs::with_capacity(
                        initial_cap,
                        src_pf.has_gps_time,
                        src_pf.has_nir,
                        src_pf.has_color,
                    )
                });
                let mut raw_chunk: Vec<las::Point> = Vec::with_capacity(CHUNK_SIZE);
                let mut is_16bit_color = false;
                let mut max_intensity: u16 = 0;
                let mut origin_world: Option<DVec3> = None;
                let mut min_w = [f64::INFINITY; 3];
                let mut max_w = [f64::NEG_INFINITY; 3];

                let mut iter = reader.points();
                loop {
                    if cancel.load(Ordering::Relaxed) {
                        return Err(PccError::InvalidData("Load cancelled".into()));
                    }
                    raw_chunk.clear();
                    for _ in 0..CHUNK_SIZE {
                        match iter.next() {
                            Some(Ok(pt)) => raw_chunk.push(pt),
                            Some(Err(e)) => return Err(e.into()),
                            None => break,
                        }
                    }
                    if raw_chunk.is_empty() {
                        break;
                    }

                    for p in &raw_chunk {
                        min_w[0] = min_w[0].min(p.x);
                        min_w[1] = min_w[1].min(p.y);
                        min_w[2] = min_w[2].min(p.z);
                        max_w[0] = max_w[0].max(p.x);
                        max_w[1] = max_w[1].max(p.y);
                        max_w[2] = max_w[2].max(p.z);
                    }

                    let origin = *origin_world.get_or_insert_with(|| {
                        DVec3::new(
                            (min_w[0] + max_w[0]) * 0.5,
                            (min_w[1] + max_w[1]) * 0.5,
                            min_w[2],
                        )
                    });

                    let chunk_has_16bit = raw_chunk.par_iter().any(|p| {
                        p.color
                            .is_some_and(|c| c.red > 255 || c.green > 255 || c.blue > 255)
                    });
                    if chunk_has_16bit && !is_16bit_color {
                        is_16bit_color = true;
                        points
                            .par_iter_mut()
                            .zip(has_color_flags.par_iter())
                            .for_each(|(pt, &had_color)| {
                                if had_color {
                                    pt.rgba = [0, 0, 0, 255];
                                }
                            });
                    }

                    let chunk_max_i = raw_chunk.par_iter().map(|p| p.intensity).max().unwrap_or(0);
                    max_intensity = max_intensity.max(chunk_max_i);

                    let converted: Vec<(CloudPointGpu, bool)> = raw_chunk
                        .par_iter()
                        .map(|p| {
                            let lx = (p.x - origin.x) as f32;
                            let ly = (p.y - origin.y) as f32;
                            let lz = (p.z - origin.z) as f32;
                            let (rgba, had_color) = match p.color {
                                Some(c) => (
                                    scale_las_color(c.red, c.green, c.blue, is_16bit_color),
                                    true,
                                ),
                                None => ([128, 128, 128, 255], false),
                            };
                            let class_u8: u8 = p.classification.into();
                            (
                                CloudPointGpu::from_raw_intensity(
                                    [lx, ly, lz],
                                    p.intensity,
                                    rgba,
                                    class_u8,
                                ),
                                had_color,
                            )
                        })
                        .collect();

                    for (pt, had_color) in converted {
                        points.push(pt);
                        has_color_flags.push(had_color);
                    }
                    if let Some(dec) = &mut extra_decoder {
                        dec.push_rows(raw_chunk.iter().map(|p| p.extra_bytes.as_slice()));
                    }
                    if let Some(attrs) = &mut point_attrs {
                        for p in &raw_chunk {
                            attrs.push_from_point(p);
                        }
                    }
                }

                let Some(origin_world) = origin_world else {
                    return Err(PccError::InvalidData(
                        "LAS/LAZ file contains 0 readable points".into(),
                    ));
                };

                let has_rgb =
                    points
                        .par_iter()
                        .zip(has_color_flags.par_iter())
                        .any(|(pt, &had)| {
                            had && (pt.rgba[0] != 0 || pt.rgba[1] != 0 || pt.rgba[2] != 0)
                        });
                let has_classifications = points.par_iter().any(|pt| pt.classification() > 1);

                let raw_i_samples: Vec<u16> = {
                    let step = (points.len() / 16_384).max(1);
                    points
                        .iter()
                        .step_by(step)
                        .map(|pt| pt.raw_intensity())
                        .collect()
                };
                let (i_lo, i_hi) = intensity_percentile_range(&raw_i_samples);
                let i_hi = if i_hi == 0 { max_intensity } else { i_hi };

                points
                    .par_iter_mut()
                    .zip(has_color_flags.par_iter())
                    .for_each(|(pt, &had_color)| {
                        let norm = normalize_intensity_range(pt.raw_intensity(), i_lo, i_hi);
                        pt.set_intensity(norm);
                        if !had_color {
                            let v = (norm * 255.0).clamp(40.0, 255.0) as u8;
                            pt.rgba = [v, v, v, 255];
                        }
                    });

                let min_local = [
                    (min_w[0] - origin_world.x) as f32,
                    (min_w[1] - origin_world.y) as f32,
                    (min_w[2] - origin_world.z) as f32,
                ];
                let max_local = [
                    (max_w[0] - origin_world.x) as f32,
                    (max_w[1] - origin_world.y) as f32,
                    (max_w[2] - origin_world.z) as f32,
                ];

                let bounds = CloudBounds {
                    min_world: min_w,
                    max_world: max_w,
                    min_local,
                    max_local,
                };

                let name = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("pointcloud.laz")
                    .to_string();

                let (scalar_fields, opaque_extra_bytes, extra_layout) = match extra_decoder {
                    Some(dec) => dec.finish(true)?,
                    None => (Default::default(), None, Vec::new()),
                };
                let las_roundtrip = Some(Arc::new(crate::LasRoundtripMeta {
                    version: src_version,
                    point_format_id: src_fmt_id,
                    transforms: src_transforms,
                    extra_layout,
                    point_attrs: point_attrs.map(Arc::new),
                    extra_bytes_warnings,
                }));

                Ok(Self {
                    id: next_cloud_id(),
                    source_path: Some(path.to_path_buf()),
                    input_sha256: None,
                    name,
                    is_demo: false,
                    origin_world,
                    bounds,
                    crs,
                    has_rgb,
                    has_classifications,
                    points: Arc::new(points),
                    registration: None,
                    scalar_fields,
                    active_scalar_field: None,
                    opaque_extra_bytes,
                    las_roundtrip,
                })
            })();

            match parse_res {
                Ok(mut cloud) => {
                    let hash_before = hash_handle
                        .join()
                        .map_err(|_| PccError::InvalidData("Hash worker panicked".into()))??;
                    // Re-stat AFTER both parser and hash worker finish so any concurrent
                    // modification during either pass is caught.
                    let meta_after = std::fs::metadata(path)?;
                    if meta_after.len() != file_len || meta_after.modified().ok() != mtime_before {
                        return Err(PccError::InvalidData(
                            "Source LAS/LAZ file changed on disk during load".into(),
                        ));
                    }
                    cloud.input_sha256 = Some(hash_before);
                    Ok(cloud)
                }
                Err(err) => {
                    // Signal hash worker to stop immediately so cancellations/errors never
                    // wait for a multi-GB file hash to complete.
                    local_abort.store(true, Ordering::Relaxed);
                    let _ = hash_handle.join();
                    Err(err)
                }
            }
        })
    }

    /// Stream a `.las` or `.laz` (including `.copc.laz`) file in 500k-point chunks over `tx`,
    /// emitting `Header` immediately (<5 ms) followed by GPU-ready `Chunk` batches so the
    /// viewport becomes interactive in `<300 ms` even on 80M+ point clouds.
    pub fn stream_from_las_path(
        path: impl AsRef<Path>,
        cancel: &AtomicBool,
        tx: &std::sync::mpsc::Sender<LoadStreamEvent>,
    ) {
        let path = path.as_ref();
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("ply"))
        {
            match Self::from_ply_path_cancellable(path, cancel) {
                Ok(c) => {
                    let expected = c.points.len() as u64;
                    let _ = tx.send(LoadStreamEvent::Header {
                        source_path: path.to_path_buf(),
                        name: c.name.clone(),
                        expected_points: expected,
                        origin_world: c.origin_world,
                        bounds: c.bounds.clone(),
                        crs: c.crs.clone(),
                        copc_node_count: None,
                    });
                    let points = Arc::try_unwrap(c.points).unwrap_or_else(|arc| (*arc).clone());
                    let _ = tx.send(LoadStreamEvent::Chunk {
                        points,
                        has_rgb: c.has_rgb,
                        has_classifications: c.has_classifications,
                    });
                    let _ = tx.send(LoadStreamEvent::Finished {
                        input_sha256: c.input_sha256.unwrap_or_default(),
                        bounds: c.bounds,
                        has_rgb: c.has_rgb,
                        has_classifications: c.has_classifications,
                    });
                }
                Err(e) => {
                    let _ = tx.send(LoadStreamEvent::Error(e));
                }
            }
            return;
        }
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("tzf"))
        {
            match crate::tzf::load_tzf_path(path, cancel) {
                Ok(c) => {
                    let expected = c.points.len() as u64;
                    if tx
                        .send(LoadStreamEvent::Header {
                            source_path: path.to_path_buf(),
                            name: c.name.clone(),
                            expected_points: expected,
                            origin_world: c.origin_world,
                            bounds: c.bounds.clone(),
                            crs: c.crs.clone(),
                            copc_node_count: None,
                        })
                        .is_err()
                    {
                        return;
                    }
                    let points = Arc::try_unwrap(c.points).unwrap_or_else(|arc| (*arc).clone());
                    if tx
                        .send(LoadStreamEvent::Chunk {
                            points,
                            has_rgb: c.has_rgb,
                            has_classifications: c.has_classifications,
                        })
                        .is_err()
                    {
                        return;
                    }
                    if tx
                        .send(LoadStreamEvent::Finished {
                            input_sha256: c.input_sha256.unwrap_or_default(),
                            bounds: c.bounds,
                            has_rgb: c.has_rgb,
                            has_classifications: c.has_classifications,
                        })
                        .is_err()
                    {
                        return;
                    }
                }
                Err(e) => {
                    if tx.send(LoadStreamEvent::Error(e)).is_err() {
                        return;
                    }
                }
            }
            return;
        }
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("e57"))
        {
            crate::e57_io::stream_from_e57_path(path, cancel, tx);
            return;
        }
        if crate::ascii_parse::is_ascii_cloud_path(path) {
            crate::ascii_io::stream_from_ascii_path(path, cancel, tx);
            return;
        }
        let meta_before = match std::fs::metadata(path) {
            Ok(m) => m,
            Err(e) => {
                let _ = tx.send(LoadStreamEvent::Error(PccError::Io(e)));
                return;
            }
        };
        if !meta_before.is_file() {
            let _ = tx.send(LoadStreamEvent::Error(PccError::InvalidData(format!(
                "Path is not a regular file: {}",
                path.display()
            ))));
            return;
        }
        let file_len = meta_before.len();
        let mtime_before = meta_before.modified().ok();
        let copc_node_count = crate::copc::read_copc_octree(path)
            .ok()
            .flatten()
            .map(|(_, nodes)| nodes.len());

        let local_abort = AtomicBool::new(false);
        std::thread::scope(|s| {
            let hash_handle = s.spawn(|| {
                if cancel.load(Ordering::Relaxed) {
                    return Err(PccError::InvalidData("Load cancelled".into()));
                }
                sha256_file_cancellable(path, &local_abort).and_then(|h| {
                    if cancel.load(Ordering::Relaxed) {
                        Err(PccError::InvalidData("Load cancelled".into()))
                    } else {
                        Ok(h)
                    }
                })
            });

            let stream_res: Result<(CloudBounds, bool, bool)> = (|| {
                if cancel.load(Ordering::Relaxed) {
                    return Err(PccError::InvalidData("Load cancelled".into()));
                }
                let mut reader = las::Reader::from_path(path)?;
                let header = reader.header().clone();
                let expected = header.number_of_points();
                if expected == 0 {
                    return Err(PccError::InvalidData(
                        "LAS/LAZ file contains 0 points".into(),
                    ));
                }
                let crs = extract_crs_from_header(&header);
                let hb = header.bounds();
                let header_valid = hb.min.x.is_finite()
                    && hb.max.x.is_finite()
                    && hb.max.x >= hb.min.x
                    && hb.min.y.is_finite()
                    && hb.max.y.is_finite()
                    && hb.max.y >= hb.min.y
                    && hb.min.z.is_finite()
                    && hb.max.z.is_finite()
                    && hb.max.z >= hb.min.z;

                let origin_world = if header_valid {
                    DVec3::new(
                        (hb.min.x + hb.max.x) * 0.5,
                        (hb.min.y + hb.max.y) * 0.5,
                        hb.min.z,
                    )
                } else {
                    DVec3::ZERO
                };
                let init_bounds = if header_valid {
                    CloudBounds {
                        min_world: [hb.min.x, hb.min.y, hb.min.z],
                        max_world: [hb.max.x, hb.max.y, hb.max.z],
                        min_local: [
                            (hb.min.x - origin_world.x) as f32,
                            (hb.min.y - origin_world.y) as f32,
                            (hb.min.z - origin_world.z) as f32,
                        ],
                        max_local: [
                            (hb.max.x - origin_world.x) as f32,
                            (hb.max.y - origin_world.y) as f32,
                            (hb.max.z - origin_world.z) as f32,
                        ],
                    }
                } else {
                    CloudBounds {
                        min_world: [0.0; 3],
                        max_world: [1.0; 3],
                        min_local: [0.0; 3],
                        max_local: [1.0; 3],
                    }
                };
                let name = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("pointcloud.laz")
                    .to_string();

                let _ = tx.send(LoadStreamEvent::Header {
                    source_path: path.to_path_buf(),
                    name,
                    expected_points: expected,
                    origin_world,
                    bounds: init_bounds,
                    crs,
                    copc_node_count,
                });

                const STREAM_CHUNK: usize = 500_000;
                let mut raw_chunk: Vec<las::Point> = Vec::with_capacity(STREAM_CHUNK);
                let mut min_w = [f64::INFINITY; 3];
                let mut max_w = [f64::NEG_INFINITY; 3];
                let mut is_16bit_color = false;
                let mut intensity_window: Option<(u16, u16)> = None;
                let mut any_rgb = false;
                let mut any_class = false;
                let mut total_read = 0usize;

                loop {
                    if cancel.load(Ordering::Relaxed) {
                        return Err(PccError::InvalidData("Load cancelled".into()));
                    }
                    raw_chunk.clear();
                    for item in reader.points().take(STREAM_CHUNK) {
                        let p = item?;
                        if !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite() {
                            return Err(PccError::InvalidData(
                                "LAS/LAZ point contains NaN or Inf coordinate".into(),
                            ));
                        }
                        raw_chunk.push(p);
                    }
                    if raw_chunk.is_empty() {
                        break;
                    }
                    total_read += raw_chunk.len();

                    for p in &raw_chunk {
                        min_w[0] = min_w[0].min(p.x);
                        min_w[1] = min_w[1].min(p.y);
                        min_w[2] = min_w[2].min(p.z);
                        max_w[0] = max_w[0].max(p.x);
                        max_w[1] = max_w[1].max(p.y);
                        max_w[2] = max_w[2].max(p.z);
                    }

                    if !is_16bit_color
                        && raw_chunk.par_iter().any(|p| {
                            p.color
                                .is_some_and(|c| c.red > 255 || c.green > 255 || c.blue > 255)
                        })
                    {
                        is_16bit_color = true;
                    }
                    let (i_lo, i_hi) = match intensity_window {
                        Some(w) => w,
                        None => {
                            let samples: Vec<u16> = raw_chunk.iter().map(|p| p.intensity).collect();
                            let w = intensity_percentile_range(&samples);
                            intensity_window = Some(w);
                            w
                        }
                    };

                    let gpu_chunk: Vec<CloudPointGpu> = raw_chunk
                        .par_iter()
                        .map(|p| {
                            let lx = (p.x - origin_world.x) as f32;
                            let ly = (p.y - origin_world.y) as f32;
                            let lz = (p.z - origin_world.z) as f32;
                            let norm = normalize_intensity_range(p.intensity, i_lo, i_hi);
                            let rgba = match p.color {
                                Some(c) => scale_las_color(c.red, c.green, c.blue, is_16bit_color),
                                None => {
                                    let v = (norm * 255.0).clamp(40.0, 255.0) as u8;
                                    [v, v, v, 255]
                                }
                            };
                            let class_u8: u8 = p.classification.into();
                            CloudPointGpu::new([lx, ly, lz], norm, rgba, class_u8)
                        })
                        .collect();

                    let chunk_rgb = raw_chunk.par_iter().any(|p| {
                        p.color
                            .is_some_and(|c| c.red != 0 || c.green != 0 || c.blue != 0)
                    });
                    let chunk_cls = gpu_chunk.par_iter().any(|pt| pt.classification() > 1);
                    any_rgb |= chunk_rgb;
                    any_class |= chunk_cls;

                    if tx
                        .send(LoadStreamEvent::Chunk {
                            points: gpu_chunk,
                            has_rgb: chunk_rgb,
                            has_classifications: chunk_cls,
                        })
                        .is_err()
                    {
                        return Err(PccError::InvalidData("Load cancelled".into()));
                    }
                }

                if total_read == 0 {
                    return Err(PccError::InvalidData(
                        "LAS/LAZ file contains 0 readable points".into(),
                    ));
                }

                let final_bounds = CloudBounds {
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
                Ok((final_bounds, any_rgb, any_class))
            })();

            match stream_res {
                Ok((bounds, has_rgb, has_classifications)) => {
                    let hash_res = hash_handle
                        .join()
                        .map_err(|_| PccError::InvalidData("Hash worker panicked".into()))
                        .and_then(|r| r);
                    match hash_res {
                        Ok(input_sha256) => {
                            let meta_after = match std::fs::metadata(path) {
                                Ok(m) => m,
                                Err(e) => {
                                    let _ = tx.send(LoadStreamEvent::Error(PccError::Io(e)));
                                    return;
                                }
                            };
                            if meta_after.len() != file_len
                                || meta_after.modified().ok() != mtime_before
                            {
                                let _ = tx.send(LoadStreamEvent::Error(PccError::InvalidData(
                                    "Source LAS/LAZ file changed on disk during load".into(),
                                )));
                                return;
                            }
                            let _ = tx.send(LoadStreamEvent::Finished {
                                input_sha256,
                                bounds,
                                has_rgb,
                                has_classifications,
                            });
                        }
                        Err(err) => {
                            if !cancel.load(Ordering::Relaxed) {
                                let _ = tx.send(LoadStreamEvent::Error(err));
                            }
                        }
                    }
                }
                Err(err) => {
                    local_abort.store(true, Ordering::Relaxed);
                    let _ = hash_handle.join();
                    if !cancel.load(Ordering::Relaxed) {
                        let _ = tx.send(LoadStreamEvent::Error(err));
                    }
                }
            }
        });
    }

    /// Load an ASCII or binary little-endian `.ply` point cloud (e.g., COLMAP / SfM / terrestrial
    /// scans) into `PointCloud` with full `f64` world-origin shift and load-time SHA-256.
    pub fn from_ply_path(path: impl AsRef<Path>) -> Result<Self> {
        let never_cancel = AtomicBool::new(false);
        Self::from_ply_path_cancellable(path, &never_cancel)
    }

    pub fn from_ply_path_cancellable(path: impl AsRef<Path>, cancel: &AtomicBool) -> Result<Self> {
        use std::io::{BufRead, BufReader, Read};
        let path = path.as_ref();
        if cancel.load(Ordering::Relaxed) {
            return Err(PccError::InvalidData("Load cancelled".into()));
        }
        let meta_before = std::fs::metadata(path)?;
        if !meta_before.is_file() {
            return Err(PccError::InvalidData(format!(
                "Path is not a regular file: {}",
                path.display()
            )));
        }
        let file_len = meta_before.len();
        let mtime_before = meta_before.modified().ok();
        let file = std::fs::File::open(path)?;
        let mut reader = BufReader::new(file);

        let mut is_binary_le = false;
        let mut is_ascii = false;
        let mut vertex_count: usize = 0;
        let mut seen_vertex = false;
        let mut non_vertex_before_vertex = false;
        let mut in_vertex = false;
        let mut props: Vec<(String, String)> = Vec::new();

        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line)?;
            if n == 0 {
                return Err(PccError::InvalidData(
                    "PLY header missing end_header".into(),
                ));
            }
            let t = line.trim();
            if t == "end_header" {
                break;
            }
            let parts: Vec<&str> = t.split_whitespace().collect();
            if parts.len() >= 2 && parts[0] == "format" {
                if parts[1] == "ascii" {
                    is_ascii = true;
                } else if parts[1] == "binary_little_endian" {
                    is_binary_le = true;
                }
            } else if parts.len() >= 3 && parts[0] == "element" {
                in_vertex = parts[1] == "vertex";
                if in_vertex {
                    seen_vertex = true;
                    vertex_count = parts[2].parse().unwrap_or(0);
                } else if !seen_vertex {
                    non_vertex_before_vertex = true;
                }
            } else if in_vertex && parts.len() >= 3 && parts[0] == "property" {
                if parts[1] == "list" {
                    return Err(PccError::InvalidData(
                        "Unsupported PLY vertex list property".into(),
                    ));
                }
                props.push((parts[1].to_string(), parts[2].to_string()));
            }
        }
        if !is_ascii && !is_binary_le {
            return Err(PccError::InvalidData(
                "Unsupported PLY format (expected ascii or binary_little_endian)".into(),
            ));
        }
        if non_vertex_before_vertex {
            return Err(PccError::InvalidData(
                "Unsupported PLY layout: non-vertex element appears before vertex".into(),
            ));
        }
        if vertex_count == 0 || vertex_count > 100_000_000 {
            return Err(PccError::InvalidData(format!(
                "Invalid PLY vertex count: {}",
                vertex_count
            )));
        }

        let mut raw_xyz: Vec<[f64; 3]> = Vec::new();
        let mut raw_rgb: Vec<Option<[u8; 3]>> = Vec::new();
        let mut raw_rgb_f: Vec<Option<[f64; 3]>> = Vec::new();
        let mut rgb_is_float = false;
        let reserved_ply = ["x", "y", "z", "red", "green", "blue", "r", "g", "b"];
        let extra_ply_props: Vec<(usize, String, String)> = props
            .iter()
            .enumerate()
            .filter(|(_, (_, n))| !reserved_ply.contains(&n.as_str()))
            .map(|(i, (ty, n))| (i, ty.clone(), n.clone()))
            .collect();
        let mut ply_extra_u8: Vec<Vec<u8>> = Vec::new();
        let mut ply_extra_i8: Vec<Vec<i8>> = Vec::new();
        let mut ply_extra_u16: Vec<Vec<u16>> = Vec::new();
        let mut ply_extra_i16: Vec<Vec<i16>> = Vec::new();
        let mut ply_extra_u32: Vec<Vec<u32>> = Vec::new();
        let mut ply_extra_i32: Vec<Vec<i32>> = Vec::new();
        let mut ply_extra_u64: Vec<Vec<u64>> = Vec::new();
        let mut ply_extra_i64: Vec<Vec<i64>> = Vec::new();
        let mut ply_extra_f32: Vec<Vec<f32>> = Vec::new();
        let mut ply_extra_f64: Vec<Vec<f64>> = Vec::new();
        let mut ply_extra_meta: Vec<(String, String, usize)> = Vec::new();
        let mut ply_extra_masks: Vec<(Vec<u8>, bool)> = Vec::new();
        let mut ply_ascii_row_idx = 0usize;
        for (_, ty, name) in &extra_ply_props {
            let slot = match ty.as_str() {
                "uchar" | "uint8" => {
                    ply_extra_u8.push(Vec::new());
                    ply_extra_u8.len() - 1
                }
                "char" | "int8" => {
                    ply_extra_i8.push(Vec::new());
                    ply_extra_i8.len() - 1
                }
                "ushort" | "uint16" => {
                    ply_extra_u16.push(Vec::new());
                    ply_extra_u16.len() - 1
                }
                "short" | "int16" => {
                    ply_extra_i16.push(Vec::new());
                    ply_extra_i16.len() - 1
                }
                "uint" | "uint32" => {
                    ply_extra_u32.push(Vec::new());
                    ply_extra_u32.len() - 1
                }
                "int" | "int32" => {
                    ply_extra_i32.push(Vec::new());
                    ply_extra_i32.len() - 1
                }
                "uint64" => {
                    ply_extra_u64.push(Vec::new());
                    ply_extra_u64.len() - 1
                }
                "int64" => {
                    ply_extra_i64.push(Vec::new());
                    ply_extra_i64.len() - 1
                }
                "float" | "float32" => {
                    ply_extra_f32.push(Vec::new());
                    ply_extra_f32.len() - 1
                }
                _ => {
                    ply_extra_f64.push(Vec::new());
                    ply_extra_f64.len() - 1
                }
            };
            ply_extra_meta.push((name.clone(), ty.clone(), slot));
            ply_extra_masks.push((Vec::new(), false));
        }
        let mut min_w = [f64::INFINITY; 3];
        let mut max_w = [f64::NEG_INFINITY; 3];

        let is_float_ty = |ty: &str| matches!(ty, "float" | "float32" | "double" | "float64");
        let scale_int_color = |val: f64, ty: &str| -> u8 {
            match ty {
                "ushort" | "uint16" => ((val.clamp(0.0, 65535.0) as u16) >> 8) as u8,
                _ => val.clamp(0.0, 255.0) as u8,
            }
        };

        if is_ascii {
            let max_plausible = ((file_len as usize) / 6).clamp(64, 1_000_000);
            let cap = vertex_count.min(max_plausible);
            raw_xyz.reserve(cap);
            let ix = props.iter().position(|(_, n)| n == "x");
            let iy = props.iter().position(|(_, n)| n == "y");
            let iz = props.iter().position(|(_, n)| n == "z");
            let ir = props.iter().position(|(_, n)| n == "red" || n == "r");
            let ig = props.iter().position(|(_, n)| n == "green" || n == "g");
            let ib = props.iter().position(|(_, n)| n == "blue" || n == "b");
            let (Some(ix), Some(iy), Some(iz)) = (ix, iy, iz) else {
                return Err(PccError::InvalidData(
                    "PLY missing x/y/z vertex properties".into(),
                ));
            };
            if let (Some(r), Some(g), Some(b)) = (ir, ig, ib) {
                rgb_is_float = is_float_ty(&props[r].0)
                    || is_float_ty(&props[g].0)
                    || is_float_ty(&props[b].0);
            }
            if rgb_is_float {
                raw_rgb_f.reserve(cap);
            } else {
                raw_rgb.reserve(cap);
            }
            for idx in 0..vertex_count {
                if idx % 16_384 == 0 && cancel.load(Ordering::Relaxed) {
                    return Err(PccError::InvalidData("Load cancelled".into()));
                }
                line.clear();
                if reader.read_line(&mut line)? == 0 {
                    return Err(PccError::InvalidData(format!(
                        "Truncated ASCII PLY: expected {} vertices, got {}",
                        vertex_count, idx
                    )));
                }
                let cols: Vec<&str> = line.split_whitespace().collect();
                if cols.len() <= ix.max(iy).max(iz) {
                    return Err(PccError::InvalidData(format!(
                        "Malformed ASCII PLY row {}: too few columns",
                        idx
                    )));
                }
                let x: f64 = cols[ix].parse().map_err(|_| {
                    PccError::InvalidData(format!("Invalid ASCII PLY x at row {}", idx))
                })?;
                let y: f64 = cols[iy].parse().map_err(|_| {
                    PccError::InvalidData(format!("Invalid ASCII PLY y at row {}", idx))
                })?;
                let z: f64 = cols[iz].parse().map_err(|_| {
                    PccError::InvalidData(format!("Invalid ASCII PLY z at row {}", idx))
                })?;
                if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                    return Err(PccError::InvalidData(format!(
                        "Non-finite ASCII PLY coordinate at row {}",
                        idx
                    )));
                }
                min_w[0] = min_w[0].min(x);
                min_w[1] = min_w[1].min(y);
                min_w[2] = min_w[2].min(z);
                max_w[0] = max_w[0].max(x);
                max_w[1] = max_w[1].max(y);
                max_w[2] = max_w[2].max(z);
                raw_xyz.push([x, y, z]);
                if rgb_is_float {
                    let rgb = match (ir, ig, ib) {
                        (Some(r), Some(g), Some(b)) if cols.len() > r.max(g).max(b) => Some([
                            cols[r].parse::<f64>().unwrap_or(180.0),
                            cols[g].parse::<f64>().unwrap_or(180.0),
                            cols[b].parse::<f64>().unwrap_or(180.0),
                        ]),
                        _ => None,
                    };
                    raw_rgb_f.push(rgb);
                } else {
                    let rgb = match (ir, ig, ib) {
                        (Some(r), Some(g), Some(b)) if cols.len() > r.max(g).max(b) => Some([
                            scale_int_color(cols[r].parse::<f64>().unwrap_or(180.0), &props[r].0),
                            scale_int_color(cols[g].parse::<f64>().unwrap_or(180.0), &props[g].0),
                            scale_int_color(cols[b].parse::<f64>().unwrap_or(180.0), &props[b].0),
                        ]),
                        _ => None,
                    };
                    raw_rgb.push(rgb);
                }
                let row_idx = ply_ascii_row_idx;
                ply_ascii_row_idx += 1;
                if row_idx.is_multiple_of(8) {
                    for (m, _) in &mut ply_extra_masks {
                        m.push(0);
                    }
                }
                for (ei, &(ci, ref ty, _)) in extra_ply_props.iter().enumerate() {
                    let s = cols.get(ci).copied().unwrap_or("");
                    let slot = ply_extra_meta[ei].2;
                    let valid = match ty.as_str() {
                        "uchar" | "uint8" => match s.parse::<u8>() {
                            Ok(v) => {
                                ply_extra_u8[slot].push(v);
                                true
                            }
                            Err(_) => {
                                ply_extra_u8[slot].push(0);
                                false
                            }
                        },
                        "char" | "int8" => match s.parse::<i8>() {
                            Ok(v) => {
                                ply_extra_i8[slot].push(v);
                                true
                            }
                            Err(_) => {
                                ply_extra_i8[slot].push(0);
                                false
                            }
                        },
                        "ushort" | "uint16" => match s.parse::<u16>() {
                            Ok(v) => {
                                ply_extra_u16[slot].push(v);
                                true
                            }
                            Err(_) => {
                                ply_extra_u16[slot].push(0);
                                false
                            }
                        },
                        "short" | "int16" => match s.parse::<i16>() {
                            Ok(v) => {
                                ply_extra_i16[slot].push(v);
                                true
                            }
                            Err(_) => {
                                ply_extra_i16[slot].push(0);
                                false
                            }
                        },
                        "uint" | "uint32" => match s.parse::<u32>() {
                            Ok(v) => {
                                ply_extra_u32[slot].push(v);
                                true
                            }
                            Err(_) => {
                                ply_extra_u32[slot].push(0);
                                false
                            }
                        },
                        "int" | "int32" => match s.parse::<i32>() {
                            Ok(v) => {
                                ply_extra_i32[slot].push(v);
                                true
                            }
                            Err(_) => {
                                ply_extra_i32[slot].push(0);
                                false
                            }
                        },
                        "uint64" => match s.parse::<u64>() {
                            Ok(v) => {
                                ply_extra_u64[slot].push(v);
                                true
                            }
                            Err(_) => {
                                ply_extra_u64[slot].push(0);
                                false
                            }
                        },
                        "int64" => match s.parse::<i64>() {
                            Ok(v) => {
                                ply_extra_i64[slot].push(v);
                                true
                            }
                            Err(_) => {
                                ply_extra_i64[slot].push(0);
                                false
                            }
                        },
                        "float" | "float32" => {
                            let v = s.parse::<f32>().unwrap_or(f32::NAN);
                            ply_extra_f32[slot].push(v);
                            v.is_finite()
                        }
                        _ => {
                            let v = s.parse::<f64>().unwrap_or(f64::NAN);
                            ply_extra_f64[slot].push(v);
                            v.is_finite()
                        }
                    };
                    if valid {
                        crate::set_valid_bit(&mut ply_extra_masks[ei].0, row_idx, true);
                    } else {
                        ply_extra_masks[ei].1 = true;
                    }
                }
            }
        } else {
            let prop_size = |ty: &str| -> Result<usize> {
                match ty {
                    "char" | "uchar" | "int8" | "uint8" => Ok(1),
                    "short" | "ushort" | "int16" | "uint16" => Ok(2),
                    "int" | "uint" | "int32" | "uint32" | "float" | "float32" => Ok(4),
                    "double" | "float64" | "int64" | "uint64" => Ok(8),
                    _ => Err(PccError::InvalidData(format!(
                        "Unsupported PLY property type: {}",
                        ty
                    ))),
                }
            };
            let mut stride = 0usize;
            let mut offsets: Vec<(String, String, usize)> = Vec::new();
            for (ty, name) in &props {
                let sz = prop_size(ty)?;
                offsets.push((ty.clone(), name.clone(), stride));
                stride += sz;
            }
            if stride == 0
                || (vertex_count as u128).saturating_mul(stride as u128) > file_len as u128
            {
                return Err(PccError::InvalidData(format!(
                    "PLY declares {} vertices ({} bytes/vertex) exceeding file size ({} bytes)",
                    vertex_count, stride, file_len
                )));
            }
            raw_xyz.reserve(vertex_count);
            let mut row = vec![0u8; stride];
            let read_scalar = |buf: &[u8], ty: &str, off: usize| -> f64 {
                match ty {
                    "char" | "int8" => (buf[off] as i8) as f64,
                    "uchar" | "uint8" => buf[off] as f64,
                    "short" | "int16" => {
                        i16::from_le_bytes(buf[off..off + 2].try_into().unwrap()) as f64
                    }
                    "ushort" | "uint16" => {
                        u16::from_le_bytes(buf[off..off + 2].try_into().unwrap()) as f64
                    }
                    "int" | "int32" => {
                        i32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as f64
                    }
                    "uint" | "uint32" => {
                        u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as f64
                    }
                    "float" | "float32" => {
                        f32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as f64
                    }
                    "double" | "float64" => {
                        f64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
                    }
                    "int64" => i64::from_le_bytes(buf[off..off + 8].try_into().unwrap()) as f64,
                    "uint64" => u64::from_le_bytes(buf[off..off + 8].try_into().unwrap()) as f64,
                    _ => 0.0,
                }
            };
            let x_prop = offsets.iter().find(|(_, n, _)| n == "x").cloned();
            let y_prop = offsets.iter().find(|(_, n, _)| n == "y").cloned();
            let z_prop = offsets.iter().find(|(_, n, _)| n == "z").cloned();
            let r_prop = offsets
                .iter()
                .find(|(_, n, _)| n == "red" || n == "r")
                .cloned();
            let g_prop = offsets
                .iter()
                .find(|(_, n, _)| n == "green" || n == "g")
                .cloned();
            let b_prop = offsets
                .iter()
                .find(|(_, n, _)| n == "blue" || n == "b")
                .cloned();
            let (Some((xt, _, xo)), Some((yt, _, yo)), Some((zt, _, zo))) =
                (x_prop, y_prop, z_prop)
            else {
                return Err(PccError::InvalidData(
                    "PLY missing x/y/z vertex properties".into(),
                ));
            };
            if let (Some((rt, _, _)), Some((gt, _, _)), Some((bt, _, _))) =
                (&r_prop, &g_prop, &b_prop)
            {
                rgb_is_float = is_float_ty(rt) || is_float_ty(gt) || is_float_ty(bt);
            }
            if rgb_is_float {
                raw_rgb_f.reserve(vertex_count);
            } else {
                raw_rgb.reserve(vertex_count);
            }
            for idx in 0..vertex_count {
                if idx % 16_384 == 0 && cancel.load(Ordering::Relaxed) {
                    return Err(PccError::InvalidData("Load cancelled".into()));
                }
                if reader.read_exact(&mut row).is_err() {
                    return Err(PccError::InvalidData(format!(
                        "Truncated binary PLY: expected {} vertices, got {}",
                        vertex_count, idx
                    )));
                }
                let x = read_scalar(&row, &xt, xo);
                let y = read_scalar(&row, &yt, yo);
                let z = read_scalar(&row, &zt, zo);
                if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                    return Err(PccError::InvalidData(format!(
                        "Non-finite binary PLY coordinate at row {}",
                        idx
                    )));
                }
                min_w[0] = min_w[0].min(x);
                min_w[1] = min_w[1].min(y);
                min_w[2] = min_w[2].min(z);
                max_w[0] = max_w[0].max(x);
                max_w[1] = max_w[1].max(y);
                max_w[2] = max_w[2].max(z);
                raw_xyz.push([x, y, z]);
                if rgb_is_float {
                    let rgb = match (&r_prop, &g_prop, &b_prop) {
                        (Some((rt, _, ro)), Some((gt, _, go)), Some((bt, _, bo))) => Some([
                            read_scalar(&row, rt, *ro),
                            read_scalar(&row, gt, *go),
                            read_scalar(&row, bt, *bo),
                        ]),
                        _ => None,
                    };
                    raw_rgb_f.push(rgb);
                } else {
                    let rgb = match (&r_prop, &g_prop, &b_prop) {
                        (Some((rt, _, ro)), Some((gt, _, go)), Some((bt, _, bo))) => Some([
                            scale_int_color(read_scalar(&row, rt, *ro), rt),
                            scale_int_color(read_scalar(&row, gt, *go), gt),
                            scale_int_color(read_scalar(&row, bt, *bo), bt),
                        ]),
                        _ => None,
                    };
                    raw_rgb.push(rgb);
                }
                for (ei, &(pi, ref ty, _)) in extra_ply_props.iter().enumerate() {
                    let off = offsets[pi].2;
                    let slot = ply_extra_meta[ei].2;
                    match ty.as_str() {
                        "uchar" | "uint8" => ply_extra_u8[slot].push(row[off]),
                        "char" | "int8" => ply_extra_i8[slot].push(row[off] as i8),
                        "ushort" | "uint16" => ply_extra_u16[slot]
                            .push(u16::from_le_bytes(row[off..off + 2].try_into().unwrap())),
                        "short" | "int16" => ply_extra_i16[slot]
                            .push(i16::from_le_bytes(row[off..off + 2].try_into().unwrap())),
                        "uint" | "uint32" => ply_extra_u32[slot]
                            .push(u32::from_le_bytes(row[off..off + 4].try_into().unwrap())),
                        "int" | "int32" => ply_extra_i32[slot]
                            .push(i32::from_le_bytes(row[off..off + 4].try_into().unwrap())),
                        "uint64" => ply_extra_u64[slot]
                            .push(u64::from_le_bytes(row[off..off + 8].try_into().unwrap())),
                        "int64" => ply_extra_i64[slot]
                            .push(i64::from_le_bytes(row[off..off + 8].try_into().unwrap())),
                        "float" | "float32" => ply_extra_f32[slot]
                            .push(f32::from_le_bytes(row[off..off + 4].try_into().unwrap())),
                        _ => ply_extra_f64[slot]
                            .push(f64::from_le_bytes(row[off..off + 8].try_into().unwrap())),
                    }
                }
            }
        }

        if rgb_is_float {
            let max_c = raw_rgb_f
                .iter()
                .flatten()
                .flat_map(|c| c.iter().copied())
                .filter(|v| v.is_finite())
                .fold(0.0f64, f64::max);
            let mult = if max_c <= 1.0 { 255.0 } else { 1.0 };
            raw_rgb = raw_rgb_f
                .into_iter()
                .map(|opt| {
                    opt.map(|[r, g, b]| {
                        [
                            (r * mult).round().clamp(0.0, 255.0) as u8,
                            (g * mult).round().clamp(0.0, 255.0) as u8,
                            (b * mult).round().clamp(0.0, 255.0) as u8,
                        ]
                    })
                })
                .collect();
        }

        if raw_xyz.is_empty() {
            return Err(PccError::InvalidData("PLY contains 0 valid points".into()));
        }
        let origin_world = DVec3::new(
            (min_w[0] + max_w[0]) * 0.5,
            (min_w[1] + max_w[1]) * 0.5,
            min_w[2],
        );
        let has_rgb = raw_rgb
            .iter()
            .any(|c| c.is_some_and(|[r, g, b]| r != 0 || g != 0 || b != 0));
        let points: Vec<CloudPointGpu> = raw_xyz
            .iter()
            .zip(raw_rgb.iter())
            .map(|(xyz, rgb)| {
                let rgba = match rgb {
                    Some([r, g, b]) => [*r, *g, *b, 255],
                    None => [180, 185, 195, 255],
                };
                CloudPointGpu::new(
                    [
                        (xyz[0] - origin_world.x) as f32,
                        (xyz[1] - origin_world.y) as f32,
                        (xyz[2] - origin_world.z) as f32,
                    ],
                    0.75,
                    rgba,
                    1,
                )
            })
            .collect();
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
        let input_sha256 = Some(sha256_file_cancellable(path, cancel)?);
        let meta_after = std::fs::metadata(path)?;
        if meta_after.len() != file_len || meta_after.modified().ok() != mtime_before {
            return Err(PccError::InvalidData(
                "Source PLY file changed on disk during load".into(),
            ));
        }
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("cloud.ply")
            .to_string();

        let mut scalar_fields = std::collections::BTreeMap::new();
        for (ei, (name, ty, slot)) in ply_extra_meta.into_iter().enumerate() {
            let sv = match ty.as_str() {
                "uchar" | "uint8" => {
                    crate::ScalarValues::U8(Arc::new(std::mem::take(&mut ply_extra_u8[slot])))
                }
                "char" | "int8" => {
                    crate::ScalarValues::I8(Arc::new(std::mem::take(&mut ply_extra_i8[slot])))
                }
                "ushort" | "uint16" => {
                    crate::ScalarValues::U16(Arc::new(std::mem::take(&mut ply_extra_u16[slot])))
                }
                "short" | "int16" => {
                    crate::ScalarValues::I16(Arc::new(std::mem::take(&mut ply_extra_i16[slot])))
                }
                "uint" | "uint32" => {
                    crate::ScalarValues::U32(Arc::new(std::mem::take(&mut ply_extra_u32[slot])))
                }
                "int" | "int32" => {
                    crate::ScalarValues::I32(Arc::new(std::mem::take(&mut ply_extra_i32[slot])))
                }
                "uint64" => {
                    crate::ScalarValues::U64(Arc::new(std::mem::take(&mut ply_extra_u64[slot])))
                }
                "int64" => {
                    crate::ScalarValues::I64(Arc::new(std::mem::take(&mut ply_extra_i64[slot])))
                }
                "float" | "float32" => {
                    crate::ScalarValues::F32(Arc::new(std::mem::take(&mut ply_extra_f32[slot])))
                }
                _ => crate::ScalarValues::F64(Arc::new(std::mem::take(&mut ply_extra_f64[slot]))),
            };
            let (parsed_mask, parsed_any_invalid) = std::mem::take(&mut ply_extra_masks[ei]);
            let vm = if parsed_any_invalid && !parsed_mask.is_empty() {
                Some(Arc::new(parsed_mask))
            } else {
                match &sv {
                    crate::ScalarValues::F32(v) if v.iter().any(|x| !x.is_finite()) => {
                        let mut m = vec![0u8; v.len().div_ceil(8)];
                        for (i, x) in v.iter().enumerate() {
                            if x.is_finite() {
                                crate::set_valid_bit(&mut m, i, true);
                            }
                        }
                        Some(Arc::new(m))
                    }
                    crate::ScalarValues::F64(v) if v.iter().any(|x| !x.is_finite()) => {
                        let mut m = vec![0u8; v.len().div_ceil(8)];
                        for (i, x) in v.iter().enumerate() {
                            if x.is_finite() {
                                crate::set_valid_bit(&mut m, i, true);
                            }
                        }
                        Some(Arc::new(m))
                    }
                    _ => None,
                }
            };
            if let Ok(sf) = crate::ScalarField::new(name.clone(), sv, vm, None, None, None) {
                scalar_fields.insert(name, sf);
            }
        }
        crate::attach_paired_valid_masks(&mut scalar_fields);

        Ok(Self {
            id: next_cloud_id(),
            source_path: Some(path.to_path_buf()),
            input_sha256,
            name,
            is_demo: false,
            origin_world,
            bounds,
            crs: CrsInfo::default(),
            has_rgb,
            has_classifications: false,
            points: Arc::new(points),
            registration: None,
            scalar_fields,
            active_scalar_field: None,
            opaque_extra_bytes: None,
            las_roundtrip: None,
        })
    }

    /// Generate a realistic synthetic road-corridor point cloud (~120k points) so users
    /// can test PointCloudCraft immediately with zero files on disk.
    pub fn demo_corridor() -> Self {
        let origin_world = DVec3::new(2_415_200.0, 1_842_600.0, 650.0);
        let mut points = Vec::with_capacity(140_000);

        // Simple deterministic PRNG (xorshift64)
        let mut seed: u64 = 0x5043_435F_3230_3237;
        let mut next_f32 = || -> f32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 40) as f32) / ((1u32 << 24) as f32)
        };

        // 1. Roadway pavement + painted lane markings (80m long, 12m wide)
        for _ in 0..85_000 {
            let x = (next_f32() - 0.5) * 80.0;
            let y = (next_f32() - 0.5) * 12.0;
            // Subtle road crown
            let crown = (1.0 - (y / 6.0).powi(2)).max(0.0) * 0.14;
            let z = crown + (next_f32() - 0.5) * 0.02;

            // Center dashed double-yellow & edge white lines
            let is_center_stripe = y.abs() < 0.18 && ((x + 40.0) % 6.0) < 3.2;
            let is_edge_stripe = (y.abs() - 4.8).abs() < 0.14;

            let (rgba, intensity, classification) = if is_center_stripe {
                ([245, 200, 45, 255], 0.92, 11u32) // ASPRS Road Surface / high intensity
            } else if is_edge_stripe {
                ([240, 244, 248, 255], 0.95, 11u32)
            } else {
                let g = (58.0 + next_f32() * 24.0) as u8;
                ([g, g + 2, g + 5, 255], 0.25 + next_f32() * 0.12, 11u32)
            };

            points.push(CloudPointGpu::new(
                [x, y, z],
                intensity,
                rgba,
                classification as u8,
            ));
        }

        // 2. Curbs + sidewalks on both sides
        for side in [-1.0f32, 1.0f32] {
            for _ in 0..15_000 {
                let x = (next_f32() - 0.5) * 80.0;
                let offset = next_f32() * 2.8;
                let y = side * (6.0 + offset);
                let z = if offset < 0.25 {
                    offset / 0.25 * 0.16
                } else {
                    0.16 + (next_f32() - 0.5) * 0.015
                };
                let c = (145.0 + next_f32() * 30.0) as u8;
                points.push(CloudPointGpu::new(
                    [x, y, z],
                    0.45 + next_f32() * 0.15,
                    [c, c, c - 6, 255],
                    2, // Ground
                ));
            }
        }

        // 3. Light poles + traffic signs along the corridor
        let pole_xs = [-30.0f32, -10.0, 10.0, 30.0];
        for &px in &pole_xs {
            for side in [-1.0f32, 1.0f32] {
                let py = side * 6.8;
                for _ in 0..900 {
                    let h = next_f32() * 7.2;
                    let ang = next_f32() * std::f32::consts::TAU;
                    let r = 0.11;
                    points.push(CloudPointGpu::new(
                        [px + r * ang.cos(), py + r * ang.sin(), 0.16 + h],
                        0.72,
                        [185, 195, 205, 255],
                        15, // Pole / Transmission Structure
                    ));
                }
            }
        }

        // 4. Roadside vegetation / trees
        let tree_centers = [
            (-22.0f32, 10.5f32),
            (2.0, -10.2),
            (22.0, 10.8),
            (-6.0, 11.0),
        ];
        for &(tx, ty) in &tree_centers {
            for _ in 0..3_200 {
                let u = next_f32() * 2.0 - 1.0;
                let theta = next_f32() * std::f32::consts::TAU;
                let rad = 2.6 * next_f32().cbrt();
                let s = (1.0 - u * u).sqrt();
                let px = tx + rad * s * theta.cos();
                let py = ty + rad * s * theta.sin();
                let pz = 4.2 + rad * u;
                let g = (90.0 + next_f32() * 85.0) as u8;
                points.push(CloudPointGpu::new(
                    [px, py, pz.max(0.2)],
                    0.35 + next_f32() * 0.2,
                    [35, g, 42, 255],
                    5, // High Vegetation
                ));
            }
        }

        let min_local = [-40.0, -13.5, 0.0];
        let max_local = [40.0, 13.5, 7.5];
        let bounds = CloudBounds {
            min_world: [
                origin_world.x + min_local[0] as f64,
                origin_world.y + min_local[1] as f64,
                origin_world.z + min_local[2] as f64,
            ],
            max_world: [
                origin_world.x + max_local[0] as f64,
                origin_world.y + max_local[1] as f64,
                origin_world.z + max_local[2] as f64,
            ],
            min_local,
            max_local,
        };

        Self {
            id: next_cloud_id(),
            source_path: None,
            input_sha256: None,
            name: "demo_corridor.laz (synthetic)".to_string(),
            is_demo: true,
            origin_world,
            bounds,
            crs: CrsInfo {
                label: "Local Metric (Demo Corridor)".to_string(),
                units: "m".to_string(),
                wkt: None,
            },
            has_rgb: true,
            has_classifications: true,
            points: Arc::new(points),
            registration: None,
            scalar_fields: Default::default(),
            active_scalar_field: None,
            opaque_extra_bytes: None,
            las_roundtrip: None,
        }
    }

    pub fn local_to_world(&self, local: Vec3) -> DVec3 {
        self.origin_world + local.as_dvec3()
    }

    pub fn summary(&self) -> CloudSummary {
        let mut counts = [0usize; 256];
        for p in self.points.iter() {
            counts[p.classification() as usize] += 1;
        }
        let class_counts: Vec<(u8, usize)> = counts
            .iter()
            .enumerate()
            .filter(|&(_, &c)| c > 0)
            .map(|(k, &c)| (k as u8, c))
            .collect();

        CloudSummary {
            source: self
                .source_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| self.name.clone()),
            point_count: self.points.len(),
            origin_world: self.origin_world.to_array(),
            bounds: self.bounds.clone(),
            crs: self.crs.clone(),
            class_counts,
        }
    }
}

fn parse_wkt_vlr(data: &[u8]) -> CrsInfo {
    let wkt = String::from_utf8_lossy(data)
        .trim_end_matches('\0')
        .to_string();
    let label = parse_wkt_name(&wkt).unwrap_or_else(|| "WKT CRS".to_string());
    let lower = wkt.to_ascii_lowercase();
    let units = if lower.contains("us survey foot") || lower.contains("foot_us") {
        "us-ft".to_string()
    } else if lower.contains("foot") || lower.contains("feet") {
        "ft".to_string()
    } else if lower.contains("metre") || lower.contains("meter") {
        "m".to_string()
    } else {
        "unknown".to_string()
    };
    CrsInfo {
        label,
        units,
        wkt: Some(wkt),
    }
}

pub(crate) fn extract_crs_from_header(header: &las::Header) -> CrsInfo {
    // 1. Prefer OGC WKT VLR (record_id 2112) in both VLRs and LAS 1.4 EVLRs.
    for vlr in header.vlrs().iter().chain(header.evlrs().iter()) {
        if vlr.user_id.eq_ignore_ascii_case("LASF_Projection") && vlr.record_id == 2112 {
            return parse_wkt_vlr(&vlr.data);
        }
    }
    // 2. Fallback to GeoTIFF GeoKeyDirectoryTag (record_id 34735) in VLRs or EVLRs.
    for vlr in header.vlrs().iter().chain(header.evlrs().iter()) {
        if vlr.user_id.eq_ignore_ascii_case("LASF_Projection") && vlr.record_id == 34735 {
            if let Some(crs) = parse_geokeys(&vlr.data) {
                return crs;
            }
        }
    }
    CrsInfo::default()
}

/// Parse GeoTIFF GeoKeyDirectoryTag (VLR 34735) for EPSG code (3072/2048) and linear units (3076).
pub fn parse_geokeys(data: &[u8]) -> Option<CrsInfo> {
    if data.len() < 8 {
        return None;
    }
    let read_u16 = |offset: usize| -> u16 { u16::from_le_bytes([data[offset], data[offset + 1]]) };
    let num_keys = read_u16(6) as usize;
    let mut epsg: Option<u16> = None;
    let mut units = "unknown".to_string();

    for i in 0..num_keys {
        let base = 8 + i * 8;
        if base + 8 > data.len() {
            break;
        }
        let key_id = read_u16(base);
        let tiff_tag_location = read_u16(base + 2);
        let value_offset = read_u16(base + 6);
        if tiff_tag_location != 0 {
            continue;
        }
        match key_id {
            3072 | 2048 if value_offset != 0 && value_offset != 32767 => {
                epsg = Some(value_offset);
            }
            3076 => {
                units = match value_offset {
                    9001 => "m".to_string(),
                    9002 => "ft".to_string(),
                    9003 => "us-ft".to_string(),
                    _ => "unknown".to_string(),
                };
            }
            _ => {}
        }
    }

    if epsg.is_some() || units != "unknown" {
        Some(CrsInfo {
            label: epsg
                .map(|c| format!("EPSG:{}", c))
                .unwrap_or_else(|| "GeoTIFF CRS".to_string()),
            units,
            wkt: None,
        })
    } else {
        None
    }
}

fn parse_wkt_name(wkt: &str) -> Option<String> {
    let start = wkt.find('"')? + 1;
    let end = wkt[start..].find('"')? + start;
    Some(wkt[start..end].to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demo_corridor_has_expected_classes_and_precision() {
        let cloud = PointCloud::demo_corridor();
        assert!(cloud.points.len() > 100_000);
        let world = cloud.local_to_world(Vec3::new(1.5, -2.0, 0.1));
        assert!((world.x - (cloud.origin_world.x + 1.5)).abs() < 1e-6);
        let summary = cloud.summary();
        assert!(summary.class_counts.iter().any(|(cls, _)| *cls == 11));
        assert!(summary.class_counts.iter().any(|(cls, _)| *cls == 15));
    }

    #[test]
    fn dark_16bit_color_maps_near_zero_and_12bit_intensity_scales() {
        let dark = scale_las_color(200, 200, 200, true);
        assert_eq!(dark, [0, 0, 0, 255]);
        let bright_8bit = scale_las_color(200, 100, 50, false);
        assert_eq!(bright_8bit, [200, 100, 50, 255]);
        let norm_12bit = normalize_intensity(2048, 4095);
        assert!((norm_12bit - 0.5).abs() < 0.01);
    }

    #[test]
    fn missing_projection_vlr_reports_unknown_units_and_geokeys_parse() {
        let empty_header = las::Builder::default().into_header().unwrap();
        let crs = extract_crs_from_header(&empty_header);
        assert_eq!(crs.units, "unknown");

        // Build GeoKeyDirectoryTag with 2 keys: EPSG:2243 (3072) and US Survey Foot (3076 -> 9003)
        let shorts: [u16; 12] = [1, 1, 0, 2, 3072, 0, 1, 2243, 3076, 0, 1, 9003];
        let mut bytes = Vec::with_capacity(shorts.len() * 2);
        for s in shorts {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        let parsed = parse_geokeys(&bytes).unwrap();
        assert_eq!(parsed.label, "EPSG:2243");
        assert_eq!(parsed.units, "us-ft");
    }

    #[test]
    fn cross_chunk_16bit_color_backfill_zeros_earlier_dark_chunk() {
        let path = std::env::temp_dir().join("pcc_cross_chunk_16bit.las");
        let mut builder = las::Builder::from((1, 2));
        builder.point_format = las::point::Format::new(2).unwrap(); // XYZ + RGB
        let header = builder.into_header().unwrap();
        {
            let mut writer = las::Writer::from_path(&path, header).unwrap();
            // Chunk 1 (65,536 points): dark 16-bit values (200/65535) that look <= 255
            for i in 0..65_536u32 {
                let pt = las::Point {
                    x: (i % 256) as f64,
                    y: (i / 256) as f64,
                    z: 1.0,
                    intensity: 100,
                    color: Some(las::Color {
                        red: 200,
                        green: 200,
                        blue: 200,
                    }),
                    ..Default::default()
                };
                writer.write_point(pt).unwrap();
            }
            // Chunk 2 (point 65,536): first value > 255 triggers retroactive 16-bit backfill
            let bright = las::Point {
                x: 300.0,
                y: 300.0,
                z: 2.0,
                intensity: 200,
                color: Some(las::Color {
                    red: 51_200,
                    green: 25_600,
                    blue: 12_800,
                }),
                ..Default::default()
            };
            writer.write_point(bright).unwrap();
            writer.close().unwrap();
        }

        let cloud = PointCloud::from_las_path(&path).unwrap();
        assert_eq!(cloud.points.len(), 65_537);
        // Chunk-1 points must have been backfilled to [0, 0, 0, 255]
        assert_eq!(cloud.points[0].rgba, [0, 0, 0, 255]);
        assert_eq!(cloud.points[65_535].rgba, [0, 0, 0, 255]);
        // Chunk-2 bright point must be properly right-shifted by 8
        assert_eq!(cloud.points[65_536].rgba, [200, 100, 50, 255]);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn corrupt_header_claiming_trillion_points_returns_err_without_oom() {
        let path = std::env::temp_dir().join("pcc_corrupt_header_1e12.las");
        // Write a minimal 375-byte LAS 1.4 header claiming 10^12 points with 0 point payload bytes.
        let mut hdr = vec![0u8; 375];
        hdr[0..4].copy_from_slice(b"LASF");
        hdr[24] = 1; // major 1
        hdr[25] = 4; // minor 4
        hdr[94..96].copy_from_slice(&375u16.to_le_bytes()); // header size
        hdr[96..100].copy_from_slice(&375u32.to_le_bytes()); // offset to point data
        hdr[104] = 6; // point format 6
        hdr[105..107].copy_from_slice(&30u16.to_le_bytes()); // record length
        hdr[247..255].copy_from_slice(&1_000_000_000_000u64.to_le_bytes()); // 10^12 points!
        std::fs::write(&path, &hdr).unwrap();

        let res = PointCloud::from_las_path(&path);
        assert!(res.is_err());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn zeroed_header_bounds_still_compute_true_world_bounds_and_small_local_coords() {
        let path = std::env::temp_dir().join("pcc_zeroed_bounds.las");
        let mut builder = las::Builder::from((1, 2));
        builder.transforms.x.offset = 2_415_000.0;
        builder.transforms.y.offset = 1_842_000.0;
        let header = builder.into_header().unwrap();
        {
            let mut writer = las::Writer::from_path(&path, header).unwrap();
            for &(x, y, z) in &[
                (2_415_190.0, 1_842_595.0, 650.0),
                (2_415_210.0, 1_842_605.0, 655.0),
            ] {
                writer
                    .write_point(las::Point {
                        x,
                        y,
                        z,
                        ..Default::default()
                    })
                    .unwrap();
            }
            writer.close().unwrap();
        }
        // Patch LAS 1.2 header max/min X,Y,Z (bytes 179..227) to zero to simulate stale filter output.
        let mut raw = std::fs::read(&path).unwrap();
        for b in &mut raw[179..227] {
            *b = 0;
        }
        std::fs::write(&path, &raw).unwrap();

        let cloud = PointCloud::from_las_path(&path).unwrap();
        assert!((cloud.bounds.min_world[0] - 2_415_190.0).abs() < 0.01);
        assert!((cloud.bounds.max_world[0] - 2_415_210.0).abs() < 0.01);
        for p in cloud.points.iter() {
            assert!(p.pos[0].abs() < 1e3 && p.pos[1].abs() < 1e3 && p.pos[2].abs() < 1e3);
        }
        let _ = std::fs::remove_file(path);
    }

    #[cfg(unix)]
    #[test]
    fn non_regular_device_path_returns_err_promptly() {
        let res = PointCloud::from_las_path("/dev/zero");
        assert!(res.is_err());
    }

    #[test]
    fn cancelled_load_aborts_hash_and_returns_promptly() {
        let path = std::env::temp_dir().join("pcc_cancel_test.bin");
        // Write 4 MiB dummy file; pre-cancelled call must abort immediately (< 100ms).
        std::fs::write(&path, vec![0u8; 4 * 1024 * 1024]).unwrap();
        let cancel = AtomicBool::new(true);
        let t0 = std::time::Instant::now();
        let res = PointCloud::from_las_path_cancellable(&path, &cancel);
        assert!(res.is_err());
        assert!(t0.elapsed().as_millis() < 200);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn wkt_in_evlr_is_detected() {
        let mut builder = las::Builder::from((1, 4));
        builder.evlrs.push(las::Vlr {
            user_id: "LASF_Projection".to_string(),
            record_id: 2112,
            description: "OGC WKT".to_string(),
            data: b"PROJCS[\"NAD83 / Idaho West (ftUS)\",UNIT[\"US survey foot\",0.3048006]]\0"
                .to_vec(),
        });
        let header = builder.into_header().unwrap();
        let crs = extract_crs_from_header(&header);
        assert_eq!(crs.label, "NAD83 / Idaho West (ftUS)");
        assert_eq!(crs.units, "us-ft");
    }

    #[test]
    fn stream_from_las_path_emits_header_chunks_and_finished_with_sha256() {
        use las::{point::Classification, Builder, Color, Point, Writer};

        let path = std::env::temp_dir().join("pcc_stream_test.las");
        let mut builder = Builder::from((1, 2));
        builder.point_format = las::point::Format::new(2).unwrap();
        builder.transforms.x.offset = 500_000.0;
        builder.transforms.y.offset = 4_800_000.0;
        let header = builder.into_header().unwrap();
        {
            let mut writer = Writer::from_path(&path, header).unwrap();
            for i in 0..120 {
                writer
                    .write_point(Point {
                        x: 500_000.0 + i as f64 * 0.1,
                        y: 4_800_000.0 + i as f64 * 0.1,
                        z: 650.0 + (i % 5) as f64,
                        intensity: 1000,
                        classification: Classification::Ground,
                        color: Some(Color {
                            red: 40_000,
                            green: 20_000,
                            blue: 10_000,
                        }),
                        ..Default::default()
                    })
                    .unwrap();
            }
        }

        let (tx, rx) = std::sync::mpsc::channel();
        let cancel = AtomicBool::new(false);
        PointCloud::stream_from_las_path(&path, &cancel, &tx);
        drop(tx);

        let mut saw_header = false;
        let mut streamed_pts = 0usize;
        let mut saw_finished = false;
        for ev in rx {
            match ev {
                LoadStreamEvent::Header {
                    expected_points, ..
                } => {
                    assert!(!saw_header);
                    assert_eq!(expected_points, 120);
                    saw_header = true;
                }
                LoadStreamEvent::Chunk {
                    points,
                    has_rgb,
                    has_classifications,
                } => {
                    assert!(saw_header, "Chunk must arrive after Header");
                    assert!(has_rgb);
                    assert!(has_classifications);
                    streamed_pts += points.len();
                }
                LoadStreamEvent::Finished {
                    input_sha256,
                    has_rgb,
                    has_classifications,
                    ..
                } => {
                    assert_eq!(input_sha256.len(), 64);
                    assert!(has_rgb);
                    assert!(has_classifications);
                    saw_finished = true;
                }
                LoadStreamEvent::Error(e) => panic!("unexpected stream error: {}", e),
            }
        }
        assert!(saw_header && saw_finished);
        assert_eq!(streamed_pts, 120);

        // Pre-cancelled stream must not emit Finished.
        let (tx2, rx2) = std::sync::mpsc::channel();
        let cancel2 = AtomicBool::new(true);
        PointCloud::stream_from_las_path(&path, &cancel2, &tx2);
        drop(tx2);
        for ev in rx2 {
            assert!(!matches!(ev, LoadStreamEvent::Finished { .. }));
        }

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn ply_ascii_and_binary_little_endian_clouds_load_with_f64_origin() {
        let p_ascii = std::env::temp_dir().join("pcc_test_ascii.ply");
        std::fs::write(
            &p_ascii,
            "ply\nformat ascii 1.0\nelement vertex 2\nproperty double x\nproperty double y\nproperty double z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n500000.0 4800000.0 650.0 255 10 20\n500010.0 4800005.0 652.0 30 200 40\n",
        )
        .unwrap();
        let c1 = PointCloud::from_las_path(&p_ascii).unwrap();
        assert_eq!(c1.points.len(), 2);
        assert!(c1.has_rgb);
        use sha2::{Digest, Sha256};
        let expected_sha = format!("{:x}", Sha256::digest(std::fs::read(&p_ascii).unwrap()));
        assert_eq!(c1.input_sha256.as_deref(), Some(expected_sha.as_str()));
        assert!((c1.origin_world.x - 500_005.0).abs() < 1e-6);
        let _ = std::fs::remove_file(&p_ascii);

        let p_bin = std::env::temp_dir().join("pcc_test_bin.ply");
        let mut data = b"ply\nformat binary_little_endian 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n".to_vec();
        for (x, y, z, r, g, b) in [
            (10.0f32, 20.0f32, 1.0f32, 250u8, 10u8, 10u8),
            (14.0f32, 24.0f32, 3.0f32, 10u8, 250u8, 10u8),
        ] {
            data.extend_from_slice(&x.to_le_bytes());
            data.extend_from_slice(&y.to_le_bytes());
            data.extend_from_slice(&z.to_le_bytes());
            data.extend_from_slice(&[r, g, b]);
        }
        std::fs::write(&p_bin, &data).unwrap();
        let c2 = PointCloud::from_las_path(&p_bin).unwrap();
        assert_eq!(c2.points.len(), 2);
        assert!(c2.has_rgb);
        assert_eq!(c2.points[0].rgba, [250, 10, 10, 255]);
        let _ = std::fs::remove_file(&p_bin);

        // Binary PLY with integer coordinates (property int x/y/z) and float RGB (0..1)
        let p_int_float = std::env::temp_dir().join("pcc_test_int_float.ply");
        let mut data2 = b"ply\nformat binary_little_endian 1.0\nelement vertex 2\nproperty int x\nproperty int y\nproperty int z\nproperty float red\nproperty float green\nproperty float blue\nend_header\n".to_vec();
        for (x, y, z, r, g, b) in [
            (100i32, 200i32, 10i32, 1.0f32, 0.5f32, 0.0f32),
            (110i32, 220i32, 12i32, 0.0f32, 1.0f32, 0.5f32),
        ] {
            data2.extend_from_slice(&x.to_le_bytes());
            data2.extend_from_slice(&y.to_le_bytes());
            data2.extend_from_slice(&z.to_le_bytes());
            data2.extend_from_slice(&r.to_le_bytes());
            data2.extend_from_slice(&g.to_le_bytes());
            data2.extend_from_slice(&b.to_le_bytes());
        }
        std::fs::write(&p_int_float, &data2).unwrap();
        let c3 = PointCloud::from_las_path(&p_int_float).unwrap();
        assert_eq!(c3.points.len(), 2);
        assert!((c3.origin_world.x - 105.0).abs() < 1e-6);
        assert!((c3.origin_world.y - 210.0).abs() < 1e-6);
        assert_eq!(c3.points[0].rgba, [255, 128, 0, 255]);
        assert_eq!(c3.points[1].rgba, [0, 255, 128, 255]);

        // Pre-cancelled PLY load aborts immediately.
        let cancel_ply = AtomicBool::new(true);
        assert!(PointCloud::from_las_path_cancellable(&p_int_float, &cancel_ply).is_err());
        let _ = std::fs::remove_file(&p_int_float);

        // Corrupt ASCII PLY token (`abc`) must return Err, never silently become (0, 0, 0).
        let p_bad_ascii = std::env::temp_dir().join("pcc_test_bad_ascii.ply");
        std::fs::write(
            &p_bad_ascii,
            "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\nabc 2.0 3.0\n",
        )
        .unwrap();
        assert!(PointCloud::from_las_path(&p_bad_ascii).is_err());
        let _ = std::fs::remove_file(&p_bad_ascii);

        // Truncated binary PLY (declares 3 vertices, holds 2 rows) must return Err.
        let p_trunc_bin = std::env::temp_dir().join("pcc_test_trunc_bin.ply");
        let mut trunc_data = b"ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nend_header\n".to_vec();
        for (x, y, z) in [(1.0f32, 2.0f32, 3.0f32), (4.0f32, 5.0f32, 6.0f32)] {
            trunc_data.extend_from_slice(&x.to_le_bytes());
            trunc_data.extend_from_slice(&y.to_le_bytes());
            trunc_data.extend_from_slice(&z.to_le_bytes());
        }
        std::fs::write(&p_trunc_bin, &trunc_data).unwrap();
        assert!(PointCloud::from_las_path(&p_trunc_bin).is_err());
        let _ = std::fs::remove_file(&p_trunc_bin);

        // Mixed-magnitude 0..255 float RGB must pick file-wide scale (not per-channel).
        let p_mixed_rgb = std::env::temp_dir().join("pcc_test_mixed_float_rgb.ply");
        std::fs::write(
            &p_mixed_rgb,
            "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nproperty float red\nproperty float green\nproperty float blue\nend_header\n1.0 2.0 3.0 200.0 0.5 1.0\n",
        )
        .unwrap();
        let c_mix = PointCloud::from_las_path(&p_mixed_rgb).unwrap();
        assert_eq!(c_mix.points[0].rgba, [200, 1, 1, 255]);
        let _ = std::fs::remove_file(&p_mixed_rgb);
    }

    #[test]
    fn ply_header_vertex_count_exceeding_file_size_errors_without_alloc() {
        let p_bomb = std::env::temp_dir().join("pcc_test_ply_bomb.ply");
        std::fs::write(
            &p_bomb,
            "ply\nformat binary_little_endian 1.0\nelement vertex 99999999\nproperty float x\nproperty float y\nproperty float z\nend_header\n",
        )
        .unwrap();
        let res = PointCloud::from_las_path(&p_bomb);
        assert!(res.is_err());
        let _ = std::fs::remove_file(&p_bomb);
    }

    #[test]
    fn intensity_percentile_stretch_prevents_bright_sign_outliers_from_darkening_road() {
        // 980 road/curb points in 5..=35 + 15 retroreflective road signs at 65535.
        let mut samples: Vec<u16> = (0..980).map(|i| 5 + (i % 31) as u16).collect();
        samples.extend(std::iter::repeat_n(65535u16, 15));
        let (lo, hi) = intensity_percentile_range(&samples);
        assert!(
            lo <= 10 && hi <= 50,
            "expected road window, got ({}, {})",
            lo,
            hi
        );
        // Mid-road intensity (20) should map near ~0.5 instead of ~0.0003.
        let mid = normalize_intensity_range(20, lo, hi);
        assert!(
            mid > 0.35 && mid < 0.75,
            "expected readable mid-tone, got {}",
            mid
        );
        // Retroreflective sign clamps cleanly to 1.0.
        assert_eq!(normalize_intensity_range(65535, lo, hi), 1.0);
    }
}
