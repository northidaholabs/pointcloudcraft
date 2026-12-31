//! Streamed LAS/LAZ/COPC file-to-file subsampling that preserves classification,
//! intensity, RGB, and GPS time without loading the full source cloud.

use crate::cloud::extract_crs_from_header;
use crate::export::{
    create_sibling_tmp, receipt_path_for_export, remove_tmp_best_effort, rename_or_cleanup,
    validate_export_path,
};
use crate::qa::sha256_file;
use crate::subsample::{
    point_cloud_from_subsample_points, subsample_point_cloud, SubsampleMethod, SubsamplePoint,
    SubsampleSink, SubsampleStats,
};
use crate::{
    write_export_receipt_with_meta, ExportReceiptMeta, PccError, PointCloud, QaQueue, Result,
    SurveyExportFormat,
};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

/// Result of writing a subsampled cloud to disk.
#[derive(Debug, Clone)]
pub struct SubsampleFileResult {
    pub stats: SubsampleStats,
    pub out_path: PathBuf,
    pub receipt_path: PathBuf,
    pub output_sha256: String,
    pub streamed: bool,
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
            "Subsample output must be a .las or .laz path".into(),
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

fn is_streamable_las(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
        let e = e.to_ascii_lowercase();
        e == "las" || e == "laz"
    })
}

fn las_point_to_subsample(p: &las::Point, is_16bit_color: bool) -> SubsamplePoint {
    let (rgba, has_rgb) = match p.color {
        Some(c) => (
            crate::cloud::scale_las_color(c.red, c.green, c.blue, is_16bit_color),
            true,
        ),
        None => ([128, 128, 128, 255], false),
    };
    SubsamplePoint {
        x: p.x,
        y: p.y,
        z: p.z,
        intensity: p.intensity,
        classification: p.classification.into(),
        rgba,
        gps_time: p.gps_time,
        has_rgb,
    }
}

fn detect_16bit_color(path: &Path, cancel: &AtomicBool) -> Result<bool> {
    let mut reader = las::Reader::from_path(path)?;
    for pt in reader.points() {
        if cancel.load(Ordering::Relaxed) {
            return Err(PccError::Cancelled("Subsample cancelled".into()));
        }
        let p = pt?;
        if p.color
            .is_some_and(|c| c.red > 255 || c.green > 255 || c.blue > 255)
        {
            return Ok(true);
        }
    }
    Ok(false)
}

fn count_las_points(path: &Path, cancel: &AtomicBool) -> Result<u64> {
    let mut reader = las::Reader::from_path(path)?;
    let header_n = reader.header().number_of_points();
    if header_n > 0 {
        return Ok(header_n);
    }
    let mut n = 0u64;
    for pt in reader.points() {
        if cancel.load(Ordering::Relaxed) {
            return Err(PccError::Cancelled("Subsample cancelled".into()));
        }
        pt?;
        n += 1;
    }
    Ok(n)
}

fn write_kept_las(
    kept: &[SubsamplePoint],
    crs_wkt: Option<String>,
    out_path: &Path,
    is_laz: bool,
) -> Result<usize> {
    if kept.is_empty() {
        return Err(PccError::InvalidData(
            "Subsampling kept 0 points; relax the count, percent, spacing, or voxel size".into(),
        ));
    }
    let mut min_w = [f64::INFINITY; 3];
    let mut max_w = [f64::NEG_INFINITY; 3];
    let has_rgb = kept.iter().any(|p| p.has_rgb);
    for pt in kept {
        min_w[0] = min_w[0].min(pt.x);
        min_w[1] = min_w[1].min(pt.y);
        min_w[2] = min_w[2].min(pt.z);
        max_w[0] = max_w[0].max(pt.x);
        max_w[1] = max_w[1].max(pt.y);
        max_w[2] = max_w[2].max(pt.z);
    }
    let offset_x = (min_w[0] + max_w[0]) * 0.5;
    let offset_y = (min_w[1] + max_w[1]) * 0.5;
    let offset_z = (min_w[2] + max_w[2]) * 0.5;
    let max_half_span = (max_w[0] - min_w[0])
        .max(max_w[1] - min_w[1])
        .max(max_w[2] - min_w[2])
        * 0.5;
    let scale = if max_half_span <= 2_000_000.0 {
        0.001
    } else {
        (max_half_span / 2_000_000_000.0).max(0.001)
    };

    let mut builder = las::Builder::from((1, 4));
    let fmt_code = if has_rgb { 7 } else { 6 };
    let mut fmt = las::point::Format::new(fmt_code)?;
    fmt.is_compressed = is_laz;
    builder.point_format = fmt;
    builder.transforms = las::Vector {
        x: las::Transform {
            scale,
            offset: offset_x,
        },
        y: las::Transform {
            scale,
            offset: offset_y,
        },
        z: las::Transform {
            scale,
            offset: offset_z,
        },
    };
    builder.generating_software = "PointCloudCraft".to_string();
    builder.has_wkt_crs = true;
    if let Some(wkt) = crs_wkt.filter(|w| !w.trim().is_empty()) {
        let mut data = Vec::with_capacity(wkt.len() + 1);
        data.extend_from_slice(wkt.as_bytes());
        data.push(0);
        let vlr = las::Vlr {
            user_id: "LASF_Projection".to_string(),
            record_id: 2112,
            description: "OGC WKT".to_string(),
            data,
        };
        if vlr.data.len() > u16::MAX as usize {
            builder.evlrs.push(vlr);
        } else {
            builder.vlrs.push(vlr);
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
    let write_res = (|| -> Result<usize> {
        let mut written = 0usize;
        for pt in kept {
            let cls = pt.classification;
            let (classification, is_overlap) = if cls == 12 {
                (las::point::Classification::Unclassified, true)
            } else {
                (las::point::Classification::new(cls)?, false)
            };
            let color = pt.has_rgb.then(|| las::Color {
                red: u16::from(pt.rgba[0]) * 257,
                green: u16::from(pt.rgba[1]) * 257,
                blue: u16::from(pt.rgba[2]) * 257,
            });
            writer.write_point(las::Point {
                x: pt.x,
                y: pt.y,
                z: pt.z,
                intensity: pt.intensity,
                classification,
                is_overlap,
                gps_time: pt.gps_time.or(Some(0.0)),
                color,
                ..Default::default()
            })?;
            written += 1;
        }
        Ok(written)
    })();
    let close_res = writer.close();
    drop(writer);
    let written = match write_res {
        Ok(n) => n,
        Err(err) => {
            remove_tmp_best_effort(&tmp_path);
            return Err(err);
        }
    };
    if let Err(err) = close_res {
        remove_tmp_best_effort(&tmp_path);
        return Err(err.into());
    }
    rename_or_cleanup(&tmp_path, out_path)?;
    Ok(written)
}

fn finish_receipt(
    source: &PointCloud,
    out_path: &Path,
    exported: usize,
    method: SubsampleMethod,
) -> Result<(PathBuf, String)> {
    let receipt_path = receipt_path_for_export(out_path);
    let meta = ExportReceiptMeta {
        format: Some(infer_las_format(out_path)?),
        exported_point_count: Some(exported),
        export_scope: Some(format!("subsample_{}", method.as_str())),
        ..Default::default()
    };
    let rec = write_export_receipt_with_meta(
        source,
        out_path,
        &QaQueue::default(),
        &receipt_path,
        &meta,
    )?;
    Ok((receipt_path, rec.output_sha256))
}

/// Stream a LAS/LAZ/COPC file, keep a subsample, and write a new cloud.
/// The source file is opened read-only and is never rewritten.
pub fn subsample_las_path(
    input: &Path,
    output: &Path,
    method: SubsampleMethod,
    cancel: &AtomicBool,
) -> Result<SubsampleFileResult> {
    let method = method.validate()?;
    if same_path(input, output) {
        return Err(PccError::InvalidData(
            "Subsample output path must differ from the source cloud".into(),
        ));
    }
    let fmt = infer_las_format(output)?;
    let out_path = validate_export_path(output, fmt)?;
    if !input.is_file() {
        return Err(PccError::InvalidData(format!(
            "Source cloud is not a file: {}",
            input.display()
        )));
    }

    if !is_streamable_las(input) {
        let cloud = PointCloud::from_las_path(input)?;
        let (sub, stats) = subsample_point_cloud(&cloud, method)?;
        let kept: Vec<SubsamplePoint> = sub
            .points
            .iter()
            .map(|pt| SubsamplePoint {
                x: sub.origin_world.x + pt.pos[0] as f64,
                y: sub.origin_world.y + pt.pos[1] as f64,
                z: sub.origin_world.z + pt.pos[2] as f64,
                intensity: pt.raw_intensity(),
                classification: pt.classification(),
                rgba: pt.rgba,
                gps_time: None,
                has_rgb: sub.has_rgb,
            })
            .collect();
        let exported = write_kept_las(
            &kept,
            cloud.crs.wkt.clone(),
            &out_path,
            fmt == SurveyExportFormat::Laz,
        )?;
        let (receipt_path, output_sha256) = finish_receipt(&cloud, &out_path, exported, method)?;
        return Ok(SubsampleFileResult {
            stats,
            out_path,
            receipt_path,
            output_sha256,
            streamed: false,
        });
    }

    let expected = count_las_points(input, cancel)?;
    if expected == 0 {
        return Err(PccError::InvalidData(
            "Source LAS/LAZ file contains 0 points".into(),
        ));
    }
    let is_16bit = detect_16bit_color(input, cancel)?;
    let mut reader = las::Reader::from_path(input)?;
    let header = reader.header().clone();
    let crs = extract_crs_from_header(&header);
    let mut sink = SubsampleSink::new(method, expected)?;
    for pt in reader.points() {
        if cancel.load(Ordering::Relaxed) {
            return Err(PccError::Cancelled("Subsample cancelled".into()));
        }
        sink.consider(las_point_to_subsample(&pt?, is_16bit));
    }
    let (kept, stats) = sink.finish();
    let exported = write_kept_las(
        &kept,
        crs.wkt.clone(),
        &out_path,
        fmt == SurveyExportFormat::Laz,
    )?;
    let preview = point_cloud_from_subsample_points(
        input
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("cloud")
            .to_string(),
        Some(input.to_path_buf()),
        crs,
        kept.iter().any(|p| p.has_rgb),
        &kept,
    )?;
    let mut preview = preview;
    preview.input_sha256 = sha256_file(input).ok();
    let (receipt_path, output_sha256) = finish_receipt(&preview, &out_path, exported, method)?;
    Ok(SubsampleFileResult {
        stats,
        out_path,
        receipt_path,
        output_sha256,
        streamed: true,
    })
}

/// Subsample an already loaded cloud and optionally write a LAS/LAZ copy.
pub fn subsample_loaded_cloud_to_path(
    cloud: &PointCloud,
    output: Option<&Path>,
    method: SubsampleMethod,
) -> Result<(PointCloud, SubsampleFileResult)> {
    if let (Some(src), Some(out)) = (cloud.source_path.as_deref(), output) {
        if is_streamable_las(src) && src.is_file() {
            let cancel = AtomicBool::new(false);
            let file_res = subsample_las_path(src, out, method, &cancel)?;
            let loaded = PointCloud::from_las_path(&file_res.out_path)?;
            return Ok((loaded, file_res));
        }
    }
    let (sub, stats) = subsample_point_cloud(cloud, method)?;
    if let Some(out) = output {
        let fmt = infer_las_format(out)?;
        let out_path = validate_export_path(out, fmt)?;
        if let Some(src) = cloud.source_path.as_deref() {
            if same_path(src, &out_path) {
                return Err(PccError::InvalidData(
                    "Subsample output path must differ from the source cloud".into(),
                ));
            }
        }
        let kept: Vec<SubsamplePoint> = sub
            .points
            .iter()
            .map(|pt| SubsamplePoint {
                x: sub.origin_world.x + pt.pos[0] as f64,
                y: sub.origin_world.y + pt.pos[1] as f64,
                z: sub.origin_world.z + pt.pos[2] as f64,
                intensity: pt.raw_intensity(),
                classification: pt.classification(),
                rgba: pt.rgba,
                gps_time: None,
                has_rgb: sub.has_rgb,
            })
            .collect();
        let exported = write_kept_las(
            &kept,
            cloud.crs.wkt.clone(),
            &out_path,
            fmt == SurveyExportFormat::Laz,
        )?;
        let (receipt_path, output_sha256) = finish_receipt(cloud, &out_path, exported, method)?;
        let loaded = PointCloud::from_las_path(&out_path)?;
        return Ok((
            loaded,
            SubsampleFileResult {
                stats,
                out_path,
                receipt_path,
                output_sha256,
                streamed: false,
            },
        ));
    }
    Ok((
        sub,
        SubsampleFileResult {
            stats,
            out_path: PathBuf::new(),
            receipt_path: PathBuf::new(),
            output_sha256: String::new(),
            streamed: false,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::subsample::SubsampleMethod;

    fn write_fixture(path: &Path) {
        let mut builder = las::Builder::from((1, 4));
        let mut fmt = las::point::Format::new(3).unwrap();
        fmt.is_compressed = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("laz"));
        builder.point_format = fmt;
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
        let header = builder.into_header().unwrap();
        let mut writer = las::Writer::from_path(path, header).unwrap();
        for i in 0..200u32 {
            writer
                .write_point(las::Point {
                    x: (i % 20) as f64 * 0.25,
                    y: (i / 20) as f64 * 0.25,
                    z: 1.0 + (i % 5) as f64 * 0.1,
                    intensity: 1000 + i as u16,
                    classification: las::point::Classification::new(2).unwrap(),
                    gps_time: Some(10.0 + i as f64 * 0.01),
                    color: Some(las::Color {
                        red: 1000,
                        green: 2000,
                        blue: 3000,
                    }),
                    ..Default::default()
                })
                .unwrap();
        }
        writer.close().unwrap();
    }

    #[test]
    fn streamed_voxel_preserves_attributes_and_leaves_source_bytes() {
        let dir = std::env::temp_dir().join(format!("pcc_subsample_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let src = dir.join("src.las");
        let out = dir.join("out.laz");
        write_fixture(&src);
        let before = std::fs::read(&src).unwrap();
        let cancel = AtomicBool::new(false);
        let res = subsample_las_path(
            &src,
            &out,
            SubsampleMethod::Voxel { voxel_size: 0.5 },
            &cancel,
        )
        .unwrap();
        assert!(res.streamed);
        assert!(res.stats.output_count < res.stats.input_count);
        assert_eq!(std::fs::read(&src).unwrap(), before);

        let mut reader = las::Reader::from_path(&out).unwrap();
        let pts: Vec<_> = reader.points().map(|p| p.unwrap()).collect();
        assert_eq!(pts.len() as u64, res.stats.output_count);
        assert!(pts.iter().all(|p| p.intensity >= 1000));
        assert!(pts.iter().all(|p| u8::from(p.classification) == 2));
        assert!(pts.iter().all(|p| p.color.is_some()));
        assert!(pts.iter().all(|p| p.gps_time.unwrap_or(0.0) >= 10.0));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn refuses_to_overwrite_source_path() {
        let dir = std::env::temp_dir().join(format!("pcc_subsample_same_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let src = dir.join("src.las");
        write_fixture(&src);
        let cancel = AtomicBool::new(false);
        let err = subsample_las_path(
            &src,
            &src,
            SubsampleMethod::RandomCount { count: 10, seed: 1 },
            &cancel,
        )
        .unwrap_err();
        assert!(err.to_string().contains("must differ"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore]
    fn bench_streamed_subsample_200k() {
        let dir = std::env::temp_dir().join(format!("pcc_subsample_bench_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let src = dir.join("bench.las");
        let mut builder = las::Builder::from((1, 4));
        builder.point_format = las::point::Format::new(3).unwrap();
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
        let header = builder.into_header().unwrap();
        let mut writer = las::Writer::from_path(&src, header).unwrap();
        for i in 0..200_000u32 {
            writer
                .write_point(las::Point {
                    x: (i % 500) as f64 * 0.05,
                    y: ((i / 500) % 400) as f64 * 0.05,
                    z: (i % 17) as f64 * 0.02,
                    intensity: (i % 1000) as u16,
                    classification: las::point::Classification::new(2).unwrap(),
                    gps_time: Some(i as f64 * 0.001),
                    color: Some(las::Color {
                        red: 100,
                        green: 120,
                        blue: 140,
                    }),
                    ..Default::default()
                })
                .unwrap();
        }
        writer.close().unwrap();
        let cancel = AtomicBool::new(false);
        for (label, method) in [
            (
                "random",
                SubsampleMethod::RandomCount {
                    count: 20_000,
                    seed: 1,
                },
            ),
            ("spatial", SubsampleMethod::Spatial { min_distance: 0.50 }),
            ("voxel", SubsampleMethod::Voxel { voxel_size: 0.50 }),
        ] {
            let out = dir.join(format!("{label}.laz"));
            let t0 = std::time::Instant::now();
            let res = subsample_las_path(&src, &out, method, &cancel).unwrap();
            eprintln!(
                "BENCH {label}: in={} out={} ms={}",
                res.stats.input_count,
                res.stats.output_count,
                t0.elapsed().as_millis()
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
