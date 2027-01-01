//! Streaming LAS/LAZ disk merge with CRS/unit checks, exact-grid reuse, and
//! grid-snapped scale/offset reconciliation (no `f32` intermediate buffer).

use crate::cloud::extract_crs_from_header;
use crate::export::{
    create_sibling_tmp, receipt_path_for_export, remove_tmp_best_effort, rename_or_cleanup,
    validate_export_path, write_export_receipt_with_meta, ExportReceiptMeta, SurveyExportFormat,
};
use crate::multi_cloud::validate_crs_compatible;
use crate::qa::sha256_file;
use crate::scene::TransformResult;
use crate::{CrsInfo, PccError, PointCloud, QaQueue, ReceiptTileInput, Result};
use serde::{Deserialize, Serialize};
use std::io::BufWriter;
use std::path::{Path, PathBuf};

/// Maximum acceptable quantization step (meters) before streaming LAS merge fails closed.
pub const MAX_STREAM_LAS_SCALE_M: f64 = 0.001;

/// Options controlling streaming LAS/LAZ disk merge.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamMergeOptions {
    pub allow_mixed_crs: bool,
    pub allow_coarse_scale: bool,
}

/// Summary report emitted by [`stream_merge_las_files`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamMergeReport {
    pub out_path: PathBuf,
    pub receipt_path: PathBuf,
    pub output_sha256: String,
    pub point_count: u64,
    pub scale: [f64; 3],
    pub offset: [f64; 3],
    pub exact_grid_preserved: bool,
    pub inputs: Vec<ReceiptTileInput>,
    pub warnings: Vec<String>,
}

struct InputHeaderMeta {
    path: PathBuf,
    name: String,
    sha256: String,
    crs: CrsInfo,
    wkt: Option<String>,
    crs_vlrs: Vec<las::Vlr>,
    scale: [f64; 3],
    offset: [f64; 3],
    version: (u8, u8),
}

fn infer_las_format(out: &Path) -> Result<SurveyExportFormat> {
    match out
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("laz") => Ok(SurveyExportFormat::Laz),
        Some("las") => Ok(SurveyExportFormat::Las),
        _ => Err(PccError::InvalidData(
            "Streaming merge output must be a .las or .laz path".into(),
        )),
    }
}

fn same_path(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

fn validate_merge_input(path: &Path) -> Result<()> {
    let ext_ok = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("las") || e.eq_ignore_ascii_case("laz"));
    if !ext_ok {
        return Err(PccError::InvalidData(format!(
            "Streaming pcc merge supports .las/.laz inputs (got '{}')",
            path.display()
        )));
    }
    let meta = std::fs::symlink_metadata(path).map_err(|e| {
        PccError::InvalidData(format!("Input file unreadable ({}): {e}", path.display()))
    })?;
    if meta.file_type().is_symlink() {
        return Err(PccError::InvalidData(format!(
            "Refusing to merge through symlink: {}",
            path.display()
        )));
    }
    if !meta.is_file() {
        return Err(PccError::InvalidData(format!(
            "Merge input is not a regular file: {}",
            path.display()
        )));
    }
    Ok(())
}

fn widen_scale_to_fit(finest: f64, half_span: f64) -> f64 {
    let limit = (i32::MAX as f64) - 1.0;
    if half_span / finest <= limit {
        return finest;
    }
    let min_needed = half_span / limit;
    let mut s = finest;
    while s < min_needed {
        s *= 10.0;
    }
    s
}

struct OutputGridSpec {
    scale: [f64; 3],
    offset: [f64; 3],
    exact_grid_preserved: bool,
    warnings: Vec<String>,
}

fn choose_output_grid(
    metas: &[InputHeaderMeta],
    union_min: [f64; 3],
    union_max: [f64; 3],
    allow_coarse_scale: bool,
) -> Result<OutputGridSpec> {
    let first_scale = metas[0].scale;
    let first_offset = metas[0].offset;
    let identical_grid = metas.iter().all(|m| {
        (0..3).all(|k| {
            m.scale[k].to_bits() == first_scale[k].to_bits()
                && m.offset[k].to_bits() == first_offset[k].to_bits()
        })
    });
    if identical_grid {
        return Ok(OutputGridSpec {
            scale: first_scale,
            offset: first_offset,
            exact_grid_preserved: true,
            warnings: Vec::new(),
        });
    }

    let mut out_scale = [0.0f64; 3];
    let mut out_offset = [0.0f64; 3];
    let mut warnings = Vec::new();
    for k in 0..3 {
        let finest = metas
            .iter()
            .map(|m| m.scale[k])
            .filter(|s| s.is_finite() && *s > 0.0)
            .fold(f64::INFINITY, f64::min);
        let finest = if finest.is_finite() && finest > 0.0 {
            finest
        } else {
            MAX_STREAM_LAS_SCALE_M
        };
        let half_span = (union_max[k] - union_min[k]).abs() * 0.5;
        let midpoint = 0.5 * (union_min[k] + union_max[k]);
        let s = widen_scale_to_fit(finest, half_span);
        if s > MAX_STREAM_LAS_SCALE_M && s > finest {
            if !allow_coarse_scale {
                return Err(PccError::InvalidData(format!(
                    "Streaming LAS merge axis {k} span ({:.2} m) requires scale {s:.6} m > {MAX_STREAM_LAS_SCALE_M:.3} m (1 mm limit). Pass --allow-coarse-scale to proceed.",
                    half_span * 2.0
                )));
            }
            warnings.push(format!(
                "coarse_las_scale: axis={k}, scale_m={s:.6}, span_m={:.2}",
                half_span * 2.0
            ));
        }
        let snapped_offset = (midpoint / s).round() * s;
        out_scale[k] = s;
        out_offset[k] = snapped_offset;
    }
    Ok(OutputGridSpec {
        scale: out_scale,
        offset: out_offset,
        exact_grid_preserved: false,
        warnings,
    })
}

/// Pre-scan input headers, validate CRS/units & output scale grid, and stream-merge
/// all points directly in `f64` world space into `out_path` (+ `receipt.json`).
pub fn stream_merge_las_files(
    inputs: &[PathBuf],
    out_path: &Path,
    opts: StreamMergeOptions,
) -> Result<StreamMergeReport> {
    if inputs.len() < 2 {
        return Err(PccError::InvalidData(
            "Streaming pcc merge requires at least 2 input files".into(),
        ));
    }
    let fmt = infer_las_format(out_path)?;
    validate_export_path(out_path, fmt)?;
    for p in inputs {
        validate_merge_input(p)?;
        if same_path(p, out_path) {
            return Err(PccError::InvalidData(
                "Merge output path must differ from every input path".into(),
            ));
        }
    }

    let mut metas: Vec<InputHeaderMeta> = Vec::with_capacity(inputs.len());
    let mut warnings = Vec::new();
    let mut union_min = [f64::INFINITY; 3];
    let mut union_max = [f64::NEG_INFINITY; 3];
    let mut has_color = false;
    let mut has_gps_time = false;
    let mut any_v14 = false;

    for (idx, path) in inputs.iter().enumerate() {
        let mut reader = las::Reader::from_path(path)?;
        let header = reader.header().clone();
        let crs = extract_crs_from_header(&header);
        let bounds = header.bounds();
        let transforms = header.transforms();
        let scale = [transforms.x.scale, transforms.y.scale, transforms.z.scale];
        let offset = [
            transforms.x.offset,
            transforms.y.offset,
            transforms.z.offset,
        ];
        let hdr_min = [bounds.min.x, bounds.min.y, bounds.min.z];
        let hdr_max = [bounds.max.x, bounds.max.y, bounds.max.z];
        if idx > 0 {
            if let Err(err) = validate_crs_compatible(&metas[0].crs, &crs) {
                if !opts.allow_mixed_crs {
                    return Err(err);
                }
                warnings.push(format!("mixed_crs_override: {}", path.display()));
            }
        }
        let pf = header.point_format();
        has_color |= pf.has_color;
        has_gps_time |= pf.has_gps_time;
        let ver = (header.version().major, header.version().minor);
        if ver >= (1, 4) {
            any_v14 = true;
        }
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("input.las")
            .to_string();
        if pf.has_nir {
            warnings.push(format!(
                "attribute_dropped: file={name}, attribute=nir, format={}",
                pf.to_u8().unwrap_or(0)
            ));
        }
        if pf.has_waveform {
            warnings.push(format!(
                "attribute_dropped: file={name}, attribute=waveform, format={}",
                pf.to_u8().unwrap_or(0)
            ));
        }
        if pf.extra_bytes > 0 {
            warnings.push(format!(
                "attribute_dropped: file={name}, attribute=extra_bytes, bytes={}",
                pf.extra_bytes
            ));
        }
        let mut scan_min = [f64::INFINITY; 3];
        let mut scan_max = [f64::NEG_INFINITY; 3];
        let mut scanned_count = 0u64;
        for pt_res in reader.points() {
            let pt = pt_res?;
            let coords = [pt.x, pt.y, pt.z];
            if !coords.iter().all(|v| v.is_finite()) {
                return Err(PccError::InvalidData(format!(
                    "Input file contains non-finite coordinates: {}",
                    path.display()
                )));
            }
            for k in 0..3 {
                scan_min[k] = scan_min[k].min(coords[k]);
                scan_max[k] = scan_max[k].max(coords[k]);
            }
            scanned_count += 1;
        }
        if scanned_count == 0 {
            return Err(PccError::InvalidData(format!(
                "Cannot stream-merge empty LAS/LAZ file: {}",
                path.display()
            )));
        }
        let header_stale = !hdr_min.iter().all(|v| v.is_finite())
            || !hdr_max.iter().all(|v| v.is_finite())
            || (0..3).any(|k| scan_min[k] < hdr_min[k] - 1e-9 || scan_max[k] > hdr_max[k] + 1e-9);
        if header_stale {
            warnings.push(format!("stale_header_bounds: file={name}"));
        }
        for k in 0..3 {
            union_min[k] = union_min[k].min(scan_min[k]);
            union_max[k] = union_max[k].max(scan_max[k]);
        }
        let crs_vlrs: Vec<las::Vlr> = header
            .vlrs()
            .iter()
            .chain(header.evlrs().iter())
            .filter(|v| {
                v.user_id.eq_ignore_ascii_case("LASF_Projection")
                    && matches!(v.record_id, 34735..=34737)
            })
            .cloned()
            .collect();
        let sha256 = sha256_file(path)?;
        metas.push(InputHeaderMeta {
            path: path.clone(),
            name,
            sha256,
            crs: crs.clone(),
            wkt: crs.wkt.clone(),
            crs_vlrs,
            scale,
            offset,
            version: ver,
        });
    }

    let grid = choose_output_grid(&metas, union_min, union_max, opts.allow_coarse_scale)?;
    let (out_scale, out_offset, exact_grid_preserved) =
        (grid.scale, grid.offset, grid.exact_grid_preserved);
    warnings.extend(grid.warnings);

    // Check every input fits in output i32 bounds even on exact-grid path.
    let use_v14 = any_v14 || metas[0].version >= (1, 4);
    let mut builder = las::Builder::from(if use_v14 { (1, 4) } else { (1, 2) });
    let fmt_code = match (use_v14, has_color, has_gps_time) {
        (true, true, _) => 7,
        (true, false, _) => 6,
        (false, true, true) => 3,
        (false, true, false) => 2,
        (false, false, true) => 1,
        (false, false, false) => 0,
    };
    let mut pf = las::point::Format::new(fmt_code)?;
    pf.is_compressed = matches!(fmt, SurveyExportFormat::Laz);
    builder.point_format = pf;
    builder.transforms = las::Vector {
        x: las::Transform {
            scale: out_scale[0],
            offset: out_offset[0],
        },
        y: las::Transform {
            scale: out_scale[1],
            offset: out_offset[1],
        },
        z: las::Transform {
            scale: out_scale[2],
            offset: out_offset[2],
        },
    };
    builder.generating_software = "PointCloudCraft".into();
    if let Some(wkt) = metas[0].wkt.as_deref().filter(|w| !w.trim().is_empty()) {
        builder.has_wkt_crs = true;
        let mut data = Vec::with_capacity(wkt.len() + 1);
        data.extend_from_slice(wkt.as_bytes());
        data.push(0);
        let vlr = las::Vlr {
            user_id: "LASF_Projection".into(),
            record_id: 2112,
            description: "OGC WKT".into(),
            data,
        };
        if vlr.data.len() > u16::MAX as usize {
            builder.evlrs.push(vlr);
        } else {
            builder.vlrs.push(vlr);
        }
    } else if !metas[0].crs_vlrs.is_empty() {
        builder.has_wkt_crs = false;
        for vlr in &metas[0].crs_vlrs {
            if vlr.data.len() > u16::MAX as usize {
                builder.evlrs.push(vlr.clone());
            } else {
                builder.vlrs.push(vlr.clone());
            }
        }
    }

    let header = builder.into_header()?;
    let (tmp_path, file) = create_sibling_tmp(out_path)?;
    let mut writer = match las::Writer::new(BufWriter::new(file), header) {
        Ok(w) => w,
        Err(err) => {
            remove_tmp_best_effort(&tmp_path);
            return Err(err.into());
        }
    };

    let mut total_written = 0u64;
    let mut tile_inputs = Vec::with_capacity(metas.len());
    let write_res: Result<()> = (|| {
        for meta in &metas {
            let mut reader = las::Reader::from_path(&meta.path)?;
            let mut count = 0u64;
            for pt_res in reader.points() {
                let mut pt = pt_res?;
                // Verify output i32 encoding stays inside bounds without silent wrapping.
                let coords = [
                    (pt.x - out_offset[0]) / out_scale[0],
                    (pt.y - out_offset[1]) / out_scale[1],
                    (pt.z - out_offset[2]) / out_scale[2],
                ];
                for (axis, q) in coords.into_iter().enumerate() {
                    if !q.is_finite() || q.round() < i32::MIN as f64 || q.round() > i32::MAX as f64
                    {
                        return Err(PccError::InvalidData(format!(
                            "Merged coordinate overflows i32 on axis {axis} for scale {}",
                            out_scale[axis]
                        )));
                    }
                }
                if has_color && pt.color.is_none() {
                    pt.color = Some(las::Color::new(0, 0, 0));
                }
                if !has_color {
                    pt.color = None;
                }
                if (use_v14 || has_gps_time) && pt.gps_time.is_none() {
                    pt.gps_time = Some(0.0);
                }
                if !use_v14 && !has_gps_time {
                    pt.gps_time = None;
                }
                pt.nir = None;
                pt.waveform = None;
                pt.extra_bytes.clear();
                writer.write_point(pt)?;
                count += 1;
            }
            total_written += count;
            tile_inputs.push(ReceiptTileInput {
                name: meta.name.clone(),
                input_sha256: Some(meta.sha256.clone()),
                point_count: count as usize,
            });
        }
        writer.close()?;
        Ok(())
    })();

    if let Err(err) = write_res {
        drop(writer);
        remove_tmp_best_effort(&tmp_path);
        return Err(err);
    }
    rename_or_cleanup(&tmp_path, out_path)?;

    let output_sha256 = sha256_file(out_path)?;
    let receipt_path = receipt_path_for_export(out_path);
    let dummy_cloud = PointCloud {
        id: 0,
        source_path: None,
        input_sha256: None,
        name: out_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("merged.las")
            .into(),
        is_demo: false,
        origin_world: glam::DVec3::from_array(out_offset),
        bounds: crate::CloudBounds {
            min_world: union_min,
            max_world: union_max,
            min_local: [
                (union_min[0] - out_offset[0]) as f32,
                (union_min[1] - out_offset[1]) as f32,
                (union_min[2] - out_offset[2]) as f32,
            ],
            max_local: [
                (union_max[0] - out_offset[0]) as f32,
                (union_max[1] - out_offset[1]) as f32,
                (union_max[2] - out_offset[2]) as f32,
            ],
        },
        crs: metas[0].crs.clone(),
        has_rgb: has_color,
        has_classifications: false,
        points: std::sync::Arc::new(Vec::new()),
        registration: None,
        scalar_fields: Default::default(),
        active_scalar_field: None,
        opaque_extra_bytes: None,
        las_roundtrip: None,
    };
    let qa = QaQueue::default();
    let meta = ExportReceiptMeta {
        format: Some(fmt),
        exported_point_count: Some(total_written as usize),
        export_scope: Some("stream_merge".into()),
        input_tiles: tile_inputs.clone(),
        merge_scale: Some(out_scale),
        merge_offset: Some(out_offset),
        exact_grid_preserved: Some(exact_grid_preserved),
        warnings: warnings.clone(),
        ..ExportReceiptMeta::default()
    };
    write_export_receipt_with_meta(&dummy_cloud, out_path, &qa, &receipt_path, &meta)?;

    Ok(StreamMergeReport {
        out_path: out_path.to_path_buf(),
        receipt_path,
        output_sha256,
        point_count: total_written,
        scale: out_scale,
        offset: out_offset,
        exact_grid_preserved,
        inputs: tile_inputs,
        warnings,
    })
}

/// Export an in-memory transformed cloud atomically to `.las`/`.laz` + `receipt.json`.
pub fn write_transformed_las_laz(
    cloud: &PointCloud,
    result: &TransformResult,
    out_path: &Path,
) -> Result<(PathBuf, String)> {
    let fmt = infer_las_format(out_path)?;
    validate_export_path(out_path, fmt)?;
    let count = crate::export_cloud_las_laz(cloud, out_path, u32::MAX, None)?;
    let receipt_path = receipt_path_for_export(out_path);
    let qa = QaQueue::default();
    let meta = ExportReceiptMeta {
        format: Some(fmt),
        exported_point_count: Some(count),
        export_scope: Some("affine_transform".into()),
        worst_case_f32_error_m: Some(result.worst_case_f32_error_m),
        warnings: result.warnings.clone(),
        ..ExportReceiptMeta::default()
    };
    write_export_receipt_with_meta(cloud, out_path, &qa, &receipt_path, &meta)?;
    let sha = sha256_file(out_path)?;
    Ok((receipt_path, sha))
}

/// Parse and affine-validate a JSON object containing `"matrix"` (4×4 nested array,
/// 16-element flat array, or whitespace/comma string) or `"matrix_file"` (file path).
pub fn parse_matrix4x4_json(params: &serde_json::Value) -> Result<[[f64; 4]; 4]> {
    if let Some(arr) = params.get("matrix").and_then(|v| v.as_array()) {
        if arr.len() == 4 && arr[0].is_array() {
            let mut m = [[0.0f64; 4]; 4];
            for (r, row_v) in arr.iter().enumerate() {
                let row = row_v.as_array().ok_or_else(|| {
                    PccError::InvalidData("matrix rows must be arrays of 4 numbers".into())
                })?;
                if row.len() != 4 {
                    return Err(PccError::InvalidData(
                        "matrix rows must have exactly 4 entries".into(),
                    ));
                }
                for (c, val) in row.iter().enumerate() {
                    m[r][c] = val.as_f64().ok_or_else(|| {
                        PccError::InvalidData("matrix entries must be numbers".into())
                    })?;
                }
            }
            let _ = crate::scene::validate_affine_matrix4x4(&m)?;
            return Ok(m);
        }
        if arr.len() == 16 {
            let mut m = [[0.0f64; 4]; 4];
            for (i, val) in arr.iter().enumerate() {
                m[i / 4][i % 4] = val.as_f64().ok_or_else(|| {
                    PccError::InvalidData("matrix entries must be numbers".into())
                })?;
            }
            let _ = crate::scene::validate_affine_matrix4x4(&m)?;
            return Ok(m);
        }
        return Err(PccError::InvalidData(
            "matrix must be a 4x4 nested array or 16-element flat array".into(),
        ));
    }
    if let Some(raw) = params.get("matrix").and_then(|v| v.as_str()) {
        return crate::scene::parse_matrix4x4_str(raw);
    }
    if let Some(path) = params.get("matrix_file").and_then(|v| v.as_str()) {
        return crate::scene::parse_matrix4x4_file(Path::new(path));
    }
    Err(PccError::InvalidData(
        "Missing 'matrix' or 'matrix_file' parameter".into(),
    ))
}

pub(crate) fn apply_registration_receipt_defaults(
    receipt: &mut crate::Receipt,
    cloud: &PointCloud,
) {
    let Some(reg) = cloud.registration.as_ref() else {
        return;
    };
    if receipt.worst_case_f32_error_m.is_none() {
        receipt.worst_case_f32_error_m = reg.worst_case_f32_error_m;
    }
    if receipt.input_tiles.is_empty() {
        if let Some(tiles) = reg.input_tiles.as_ref().filter(|t| !t.is_empty()) {
            receipt.input_tiles = tiles.clone();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    fn write_test_las(
        path: &Path,
        scale: [f64; 3],
        offset: [f64; 3],
        pts_world: &[[f64; 3]],
        epsg_wkt: Option<&str>,
    ) {
        let mut builder = las::Builder::from((1, 4));
        builder.point_format = las::point::Format::new(7).unwrap();
        builder.transforms = las::Vector {
            x: las::Transform {
                scale: scale[0],
                offset: offset[0],
            },
            y: las::Transform {
                scale: scale[1],
                offset: offset[1],
            },
            z: las::Transform {
                scale: scale[2],
                offset: offset[2],
            },
        };
        if let Some(wkt) = epsg_wkt {
            builder.has_wkt_crs = true;
            let mut data = wkt.as_bytes().to_vec();
            data.push(0);
            builder.vlrs.push(las::Vlr {
                user_id: "LASF_Projection".into(),
                record_id: 2112,
                description: "OGC WKT".into(),
                data,
            });
        }
        let header = builder.into_header().unwrap();
        let mut writer = las::Writer::from_path(path, header).unwrap();
        for p in pts_world {
            writer
                .write_point(las::Point {
                    x: p[0],
                    y: p[1],
                    z: p[2],
                    color: Some(las::Color::new(100, 200, 300)),
                    gps_time: Some(0.0),
                    ..Default::default()
                })
                .unwrap();
        }
        writer.close().unwrap();
    }

    fn read_raw_xyz_i32(path: &Path) -> Vec<[i32; 3]> {
        let mut buf = Vec::new();
        std::fs::File::open(path)
            .unwrap()
            .read_to_end(&mut buf)
            .unwrap();
        let offset_to_pts = u32::from_le_bytes(buf[96..100].try_into().unwrap()) as usize;
        let rec_len = u16::from_le_bytes(buf[105..107].try_into().unwrap()) as usize;
        let n = u32::from_le_bytes(buf[107..111].try_into().unwrap()) as usize;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let base = offset_to_pts + i * rec_len;
            out.push([
                i32::from_le_bytes(buf[base..base + 4].try_into().unwrap()),
                i32::from_le_bytes(buf[base + 4..base + 8].try_into().unwrap()),
                i32::from_le_bytes(buf[base + 8..base + 12].try_into().unwrap()),
            ]);
        }
        out
    }

    #[test]
    fn identical_scale_offset_preserves_exact_i32_coordinates() {
        let dir = std::env::temp_dir().join(format!("pcc_merge_exact_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let a = dir.join("a.las");
        let b = dir.join("b.las");
        let out = dir.join("merged.las");
        let scale = [0.001, 0.001, 0.001];
        let offset = [500_000.0, 5_000_000.0, 600.0];
        write_test_las(
            &a,
            scale,
            offset,
            &[[500_001.234, 5_000_002.345, 601.456]],
            None,
        );
        write_test_las(
            &b,
            scale,
            offset,
            &[[500_010.789, 5_000_020.987, 605.321]],
            None,
        );

        let rep =
            stream_merge_las_files(&[a.clone(), b.clone()], &out, StreamMergeOptions::default())
                .unwrap();
        assert!(rep.exact_grid_preserved);
        assert_eq!(rep.scale, scale);
        assert_eq!(rep.offset, offset);

        let mut expected = read_raw_xyz_i32(&a);
        expected.extend(read_raw_xyz_i32(&b));
        let got = read_raw_xyz_i32(&out);
        assert_eq!(got, expected);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn differing_scale_offset_reconciles_to_finest_grid_under_1mm() {
        let dir = std::env::temp_dir().join(format!("pcc_merge_diff_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let a = dir.join("a.las");
        let b = dir.join("b.las");
        let out = dir.join("merged.las");
        let p1 = [500_000.123, 5_000_000.456, 600.789];
        let p2 = [500_123.456_7, 5_000_234.567_8, 610.123_4];
        write_test_las(
            &a,
            [0.001, 0.001, 0.001],
            [0.0, 5_000_000.0, 0.0],
            &[p1],
            None,
        );
        write_test_las(
            &b,
            [0.0001, 0.0001, 0.0001],
            [500_000.123_4, 5_000_000.0, 600.0],
            &[p2],
            None,
        );
        let rep = stream_merge_las_files(&[a, b], &out, StreamMergeOptions::default()).unwrap();
        assert!(!rep.exact_grid_preserved);
        assert_eq!(rep.scale, [0.0001, 0.0001, 0.0001]);
        for k in 0..3 {
            let rem = (rep.offset[k] / rep.scale[k]).round() * rep.scale[k] - rep.offset[k];
            assert!(rem.abs() < 1e-12);
        }
        let mut r = las::Reader::from_path(&out).unwrap();
        let pts: Vec<_> = r.points().map(|p| p.unwrap()).collect();
        assert_eq!(pts.len(), 2);
        assert!((pts[0].x - p1[0]).abs() < 0.001);
        assert!((pts[1].x - p2[0]).abs() < 0.001);
        assert!((pts[1].y - p2[1]).abs() < 0.001);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn streaming_merge_100km_apart_keeps_sub_mm_precision() {
        let dir = std::env::temp_dir().join(format!("pcc_merge_100km_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let a = dir.join("a.las");
        let b = dir.join("b.las");
        let out = dir.join("merged.las");
        let p1 = [0.1234, 10.5678, 100.0];
        let p2 = [100_000.876_5, 10.5678, 100.0];
        write_test_las(&a, [0.0001, 0.0001, 0.0001], [0.0, 0.0, 0.0], &[p1], None);
        write_test_las(
            &b,
            [0.0001, 0.0001, 0.0001],
            [100_000.0, 0.0, 0.0],
            &[p2],
            None,
        );
        let rep = stream_merge_las_files(&[a, b], &out, StreamMergeOptions::default()).unwrap();
        assert!(rep.warnings.is_empty());
        let mut r = las::Reader::from_path(&out).unwrap();
        let pts: Vec<_> = r.points().map(|p| p.unwrap()).collect();
        assert!((pts[0].x - p1[0]).abs() < 0.001);
        assert!((pts[1].x - p2[0]).abs() < 0.001);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn streaming_merge_rejects_mixed_crs_and_5000km_span() {
        let dir = std::env::temp_dir().join(format!("pcc_merge_err_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let a = dir.join("a.las");
        let b = dir.join("b.las");
        let c = dir.join("c.las");
        let out = dir.join("out.las");
        write_test_las(
            &a,
            [0.001, 0.001, 0.001],
            [0.0, 0.0, 0.0],
            &[[1.0, 2.0, 3.0]],
            Some("PROJCS[\"UTM11\",AUTHORITY[\"EPSG\",\"26911\"]]"),
        );
        write_test_las(
            &b,
            [0.001, 0.001, 0.001],
            [0.0, 0.0, 0.0],
            &[[4.0, 5.0, 6.0]],
            Some("PROJCS[\"UTM12\",AUTHORITY[\"EPSG\",\"26912\"]]"),
        );
        assert!(
            stream_merge_las_files(&[a.clone(), b], &out, StreamMergeOptions::default()).is_err()
        );

        write_test_las(
            &c,
            [0.001, 0.001, 0.001],
            [5_000_000.0, 0.0, 0.0],
            &[[5_000_001.0, 2.0, 3.0]],
            Some("PROJCS[\"UTM11\",AUTHORITY[\"EPSG\",\"26911\"]]"),
        );
        assert!(stream_merge_las_files(
            &[a.clone(), c.clone()],
            &out,
            StreamMergeOptions::default()
        )
        .is_err());

        // With explicit overrides, receipts must persist warnings and grid metadata.
        let rep = stream_merge_las_files(
            &[a, c],
            &out,
            StreamMergeOptions {
                allow_mixed_crs: false,
                allow_coarse_scale: true,
            },
        )
        .unwrap();
        let rec: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&rep.receipt_path).unwrap()).unwrap();
        assert_eq!(rec["exact_grid_preserved"], false);
        assert!(rec["merge_scale"].is_array());
        assert!(rec["merge_offset"].is_array());
        assert!(rec["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w.as_str().unwrap_or("").starts_with("coarse_las_scale")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn transform_receipt_records_coarse_origin_bound_and_warning() {
        let dir = std::env::temp_dir().join(format!("pcc_xform_rec_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("src.las");
        let out = dir.join("out.las");
        write_test_las(
            &src,
            [0.001, 0.001, 0.001],
            [0.0, 0.0, 0.0],
            &[[-1_000.0, 0.0, 0.0], [1_000.0, 0.0, 0.0]],
            None,
        );
        let cloud = PointCloud::from_las_path(&src).unwrap();
        let scale10 = [
            [10.0, 0.0, 0.0, 0.0],
            [0.0, 10.0, 0.0, 0.0],
            [0.0, 0.0, 10.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let (xformed, res) = crate::transform_cloud(
            &cloud,
            &scale10,
            crate::TransformOptions {
                allow_coarse_origin: true,
            },
        )
        .unwrap();
        let (rec_path, _) = write_transformed_las_laz(&xformed, &res, &out).unwrap();
        let rec: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&rec_path).unwrap()).unwrap();
        assert!(rec["worst_case_f32_error_m"].as_f64().unwrap() > 0.0);
        assert!(rec["warnings"].as_array().unwrap().iter().any(|w| w
            .as_str()
            .unwrap_or("")
            .starts_with("transform_extent_exceeds_1mm_precision")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stream_merge_warns_when_format8_nir_attribute_dropped() {
        let dir = std::env::temp_dir().join(format!("pcc_merge_nir_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let write_fmt8 = |path: &Path, pts: &[[f64; 3]]| {
            let mut builder = las::Builder::from((1, 4));
            builder.point_format = las::point::Format::new(8).unwrap();
            builder.transforms = las::Vector {
                x: las::Transform {
                    scale: 0.001,
                    offset: 0.0,
                },
                y: las::Transform {
                    scale: 0.001,
                    offset: 0.0,
                },
                z: las::Transform {
                    scale: 0.001,
                    offset: 0.0,
                },
            };
            let mut writer = las::Writer::from_path(path, builder.into_header().unwrap()).unwrap();
            for p in pts {
                let pt = las::Point {
                    x: p[0],
                    y: p[1],
                    z: p[2],
                    color: Some(las::Color::new(100, 200, 300)),
                    gps_time: Some(1.0),
                    nir: Some(500),
                    ..Default::default()
                };
                writer.write_point(pt).unwrap();
            }
            writer.close().unwrap();
        };
        let a = dir.join("a_nir.las");
        let b = dir.join("b_nir.las");
        let out = dir.join("merged_nir.las");
        write_fmt8(&a, &[[0.0, 0.0, 0.0]]);
        write_fmt8(&b, &[[5.0, 0.0, 0.0]]);
        let rep = stream_merge_las_files(&[a, b], &out, StreamMergeOptions::default()).unwrap();
        assert!(rep
            .warnings
            .iter()
            .any(|w| w.starts_with("attribute_dropped:") && w.contains("attribute=nir")));
        let rec: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&rep.receipt_path).unwrap()).unwrap();
        assert!(rec["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w.as_str().unwrap_or("").contains("attribute=nir")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stream_merge_reconciles_stale_narrow_header_bounds() {
        let dir = std::env::temp_dir().join(format!("pcc_merge_stale_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let a = dir.join("a_stale.las");
        let b = dir.join("b_ok.las");
        let out = dir.join("merged_stale.las");
        write_test_las(
            &a,
            [0.001, 0.001, 0.001],
            [0.0, 0.0, 0.0],
            &[[0.0, 0.0, 0.0], [100_000.0, 0.0, 0.0]],
            None,
        );
        // Corrupt header max_x in place to a stale narrow bound (10.0 m instead of 100_000.0 m).
        let mut bytes = std::fs::read(&a).unwrap();
        let stale_max_x = 10.0f64.to_le_bytes();
        bytes[179..187].copy_from_slice(&stale_max_x);
        std::fs::write(&a, bytes).unwrap();
        write_test_las(
            &b,
            [0.002, 0.002, 0.002],
            [1.0, 0.0, 0.0],
            &[[1.0, 0.0, 0.0]],
            None,
        );
        let rep = stream_merge_las_files(&[a, b], &out, StreamMergeOptions::default()).unwrap();
        assert_eq!(rep.point_count, 3);
        assert!(rep
            .warnings
            .iter()
            .any(|w| w.starts_with("stale_header_bounds:")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn differing_offsets_at_native_0_01_scale_small_span_merges_without_coarse_flag() {
        let dir = std::env::temp_dir().join(format!("pcc_merge_001_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let a = dir.join("a.las");
        let b = dir.join("b.las");
        let out = dir.join("out.las");
        write_test_las(
            &a,
            [0.01, 0.01, 0.01],
            [0.0, 0.0, 0.0],
            &[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
            None,
        );
        write_test_las(
            &b,
            [0.01, 0.01, 0.01],
            [1.0, 0.0, 0.0],
            &[[10.0, 0.0, 0.0]],
            None,
        );
        let rep = stream_merge_las_files(&[a, b], &out, StreamMergeOptions::default()).unwrap();
        assert_eq!(rep.point_count, 3);
        assert_eq!(rep.scale, [0.01, 0.01, 0.01]);
        assert!(!rep.exact_grid_preserved);
        assert!(!rep
            .warnings
            .iter()
            .any(|w| w.starts_with("coarse_las_scale")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stream_merge_preserves_geokey_only_las12_epsg26911_crs() {
        let dir = std::env::temp_dir().join(format!("pcc_merge_geokey_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let write_geokey_las12 = |path: &Path, offset: [f64; 3], pt: [f64; 3]| {
            let mut builder = las::Builder::from((1, 2));
            builder.point_format = las::point::Format::new(2).unwrap();
            builder.transforms = las::Vector {
                x: las::Transform {
                    scale: 0.001,
                    offset: offset[0],
                },
                y: las::Transform {
                    scale: 0.001,
                    offset: offset[1],
                },
                z: las::Transform {
                    scale: 0.001,
                    offset: offset[2],
                },
            };
            // GeoKeyDirectoryTag (34735): header + ProjectedCSTypeGeoKey (3072) = 26911 + ProjLinearUnitsGeoKey (3076) = 9001
            let mut data = Vec::with_capacity(24);
            for v in [1u16, 1, 0, 2, 3072, 0, 1, 26911, 3076, 0, 1, 9001] {
                data.extend_from_slice(&v.to_le_bytes());
            }
            builder.vlrs.push(las::Vlr {
                user_id: "LASF_Projection".into(),
                record_id: 34735,
                description: "GeoKeyDirectoryTag".into(),
                data,
            });
            let mut writer = las::Writer::from_path(path, builder.into_header().unwrap()).unwrap();
            writer
                .write_point(las::Point {
                    x: pt[0],
                    y: pt[1],
                    z: pt[2],
                    color: Some(las::Color::new(10, 20, 30)),
                    ..Default::default()
                })
                .unwrap();
            writer.close().unwrap();
        };
        let a = dir.join("a_gk.las");
        let b = dir.join("b_gk.las");
        let out = dir.join("merged_gk.las");
        write_geokey_las12(
            &a,
            [500_000.0, 5_000_000.0, 0.0],
            [500_001.0, 5_000_001.0, 1.0],
        );
        write_geokey_las12(
            &b,
            [500_000.0, 5_000_000.0, 0.0],
            [500_002.0, 5_000_002.0, 2.0],
        );
        let rep = stream_merge_las_files(&[a, b], &out, StreamMergeOptions::default()).unwrap();
        assert_eq!(rep.point_count, 2);
        let reader = las::Reader::from_path(&out).unwrap();
        let crs = extract_crs_from_header(reader.header());
        assert!(crs.label.contains("26911"), "got crs label={}", crs.label);
        assert_eq!(crs.units, "m");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
