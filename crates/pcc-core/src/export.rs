use crate::{CrsInfo, DxfDocument, PccError, PointCloud, QaQueue, Receipt, Result};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

/// Coordinate column order for survey point CSV exports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CsvCoordOrder {
    /// Point, Northing (Y), Easting (X), Elevation (Z), Description
    Pnezd,
    /// Point, Easting (X), Northing (Y), Elevation (Z), Description
    Penzd,
}

impl CsvCoordOrder {
    pub fn header(self) -> &'static str {
        match self {
            Self::Pnezd => "Point,Northing,Easting,Elevation,Description",
            Self::Penzd => "Point,Easting,Northing,Elevation,Description",
        }
    }
}

/// Supported survey deliverable export formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurveyExportFormat {
    Dxf,
    Laz,
    Las,
    CsvPnezd,
    CsvPenzd,
    GeoJson,
}

impl SurveyExportFormat {
    pub fn from_str_loose(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "dxf" | "r12" => Some(Self::Dxf),
            "laz" => Some(Self::Laz),
            "las" => Some(Self::Las),
            "csv_pnezd" | "csv-pnezd" | "pnezd" => Some(Self::CsvPnezd),
            "csv_penzd" | "csv-penzd" | "penzd" => Some(Self::CsvPenzd),
            "geojson" | "json" => Some(Self::GeoJson),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dxf => "dxf",
            Self::Laz => "laz",
            Self::Las => "las",
            Self::CsvPnezd => "csv_pnezd",
            Self::CsvPenzd => "csv_penzd",
            Self::GeoJson => "geojson",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            Self::Dxf => "dxf",
            Self::Laz => "laz",
            Self::Las => "las",
            Self::CsvPnezd | Self::CsvPenzd => "csv",
            Self::GeoJson => "geojson",
        }
    }

    pub fn default_filename(self) -> &'static str {
        match self {
            Self::Dxf => "pointcloudcraft_export.dxf",
            Self::Laz => "pointcloudcraft_export.laz",
            Self::Las => "pointcloudcraft_export.las",
            Self::CsvPnezd => "pointcloudcraft_pnezd.csv",
            Self::CsvPenzd => "pointcloudcraft_penzd.csv",
            Self::GeoJson => "pointcloudcraft_export.geojson",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Dxf => "R12 3D DXF (.dxf)",
            Self::Laz => "Classified / Cropped LAZ (.laz)",
            Self::Las => "Classified / Cropped LAS (.las)",
            Self::CsvPnezd => "PNEZD Survey CSV (.csv)",
            Self::CsvPenzd => "PENZD Survey CSV (.csv)",
            Self::GeoJson => "GeoJSON FeatureCollection (.geojson)",
        }
    }

    pub fn filter_name(self) -> &'static str {
        match self {
            Self::Dxf => "AutoCAD 3D DXF",
            Self::Laz => "Compressed LAZ Point Cloud",
            Self::Las => "LAS Point Cloud",
            Self::CsvPnezd | Self::CsvPenzd => "Survey Point CSV",
            Self::GeoJson => "GeoJSON FeatureCollection",
        }
    }

    /// Return whether `path` has a file extension compatible with this export format
    /// (case-insensitive). GeoJSON accepts both `.geojson` and `.json`.
    pub fn matches_extension(self, path: &Path) -> bool {
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            return false;
        };
        match self {
            Self::Dxf => ext.eq_ignore_ascii_case("dxf"),
            Self::Laz => ext.eq_ignore_ascii_case("laz"),
            Self::Las => ext.eq_ignore_ascii_case("las"),
            Self::CsvPnezd | Self::CsvPenzd => ext.eq_ignore_ascii_case("csv"),
            Self::GeoJson => {
                ext.eq_ignore_ascii_case("geojson") || ext.eq_ignore_ascii_case("json")
            }
        }
    }

    /// Human-readable expected extension(s) for error messages.
    pub fn expected_extensions(self) -> &'static str {
        match self {
            Self::Dxf => ".dxf",
            Self::Laz => ".laz",
            Self::Las => ".las",
            Self::CsvPnezd | Self::CsvPenzd => ".csv",
            Self::GeoJson => ".geojson or .json",
        }
    }
}

/// Companion `receipt.json` provenance path for an exported deliverable.
///
/// Appends `.receipt.json` to the full filename (e.g. `survey.laz.receipt.json`,
/// `survey.csv.receipt.json`) so multiple formats sharing a stem never collide.
pub fn receipt_path_for_export(out_path: &Path) -> PathBuf {
    let mut name = out_path.as_os_str().to_os_string();
    name.push(".receipt.json");
    PathBuf::from(name)
}

fn write_bytes_atomic(out_path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = out_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let fname = out_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("export");
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_path = parent.join(format!(".{}.{}.{}.tmp", fname, std::process::id(), nanos));
    let write_res = (|| -> std::io::Result<()> {
        let mut f = File::create(&tmp_path)?;
        f.write_all(bytes)?;
        f.flush()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        if std::fs::remove_file(&tmp_path).is_err() {
            // Best-effort cleanup of incomplete temp file.
        }
        return Err(err.into());
    }
    if let Err(err) = std::fs::rename(&tmp_path, out_path) {
        if std::fs::remove_file(&tmp_path).is_err() {
            // Best-effort cleanup of temp file after failed rename.
        }
        return Err(err.into());
    }
    Ok(())
}

/// Write a SHA-256 `receipt.json` provenance record alongside an exported deliverable.
pub fn write_export_receipt(
    cloud: &PointCloud,
    out_path: &Path,
    qa: &QaQueue,
    receipt_path: &Path,
) -> Result<Receipt> {
    Receipt::build_and_write(cloud, out_path, qa, receipt_path)
}

fn validate_finite_xyz(coords: [f64; 3], context: &str) -> Result<()> {
    if !coords[0].is_finite() || !coords[1].is_finite() || !coords[2].is_finite() {
        return Err(PccError::InvalidData(format!(
            "Non-finite coordinates in {}",
            context
        )));
    }
    Ok(())
}

fn validate_slice_bounds(slice_bounds: Option<([f32; 3], [f32; 3])>) -> Result<()> {
    if let Some((mn, mx)) = slice_bounds {
        for i in 0..3 {
            if !mn[i].is_finite() || !mx[i].is_finite() {
                return Err(PccError::InvalidData(
                    "Slice bounds must contain only finite numbers".into(),
                ));
            }
            if mn[i] > mx[i] {
                return Err(PccError::InvalidData(
                    "Slice min bound must be <= max bound on every axis".into(),
                ));
            }
        }
    }
    Ok(())
}

fn point_matches_filters(
    pos: [f32; 3],
    cls: u8,
    class_mask: u32,
    slice_bounds: Option<([f32; 3], [f32; 3])>,
) -> bool {
    let bit = 1u32 << (cls.min(31) as u32);
    if (class_mask & bit) == 0 {
        return false;
    }
    if let Some((mn, mx)) = slice_bounds {
        return pos[0] >= mn[0]
            && pos[0] <= mx[0]
            && pos[1] >= mn[1]
            && pos[1] <= mx[1]
            && pos[2] >= mn[2]
            && pos[2] <= mx[2];
    }
    true
}

/// Export visible/classified/cropped points from `cloud` to a `.las` or compressed `.laz` file
/// in full `f64` world coordinates (`origin_world + local`), preserving RGB (scaled to 16-bit),
/// raw intensity, and current ASPRS classification.
pub fn export_cloud_las_laz(
    cloud: &PointCloud,
    out_path: &Path,
    class_mask: u32,
    slice_bounds: Option<([f32; 3], [f32; 3])>,
) -> Result<usize> {
    let ext = out_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let is_laz = match ext.as_str() {
        "laz" => true,
        "las" => false,
        _ => {
            return Err(PccError::InvalidData(format!(
                "Invalid LAS/LAZ export extension '{}' (expected .las or .laz)",
                ext
            )));
        }
    };

    validate_slice_bounds(slice_bounds)?;

    let origin = cloud.origin_world;
    let mut min_w = [f64::INFINITY; 3];
    let mut max_w = [f64::NEG_INFINITY; 3];
    let mut matched = 0usize;

    for pt in cloud.points.iter() {
        if !point_matches_filters(pt.pos, pt.classification(), class_mask, slice_bounds) {
            continue;
        }
        let wx = origin.x + pt.pos[0] as f64;
        let wy = origin.y + pt.pos[1] as f64;
        let wz = origin.z + pt.pos[2] as f64;
        validate_finite_xyz([wx, wy, wz], "LAS/LAZ export")?;
        min_w[0] = min_w[0].min(wx);
        min_w[1] = min_w[1].min(wy);
        min_w[2] = min_w[2].min(wz);
        max_w[0] = max_w[0].max(wx);
        max_w[1] = max_w[1].max(wy);
        max_w[2] = max_w[2].max(wz);
        matched += 1;
    }

    if matched == 0 {
        return Err(PccError::InvalidData(
            "No points match the current class mask / slice filter".into(),
        ));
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
    let fmt_code = if cloud.has_rgb { 7 } else { 6 };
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

    if let Some(wkt) = &cloud.crs.wkt {
        let trimmed = wkt.trim();
        if !trimmed.is_empty() && trimmed.len() < u16::MAX as usize {
            let mut data = Vec::with_capacity(trimmed.len() + 1);
            data.extend_from_slice(trimmed.as_bytes());
            data.push(0);
            builder.evlrs.push(las::Vlr {
                user_id: "LASF_Projection".to_string(),
                record_id: 2112,
                description: "OGC WKT".to_string(),
                data,
            });
        }
    }

    let header = builder.into_header()?;
    let mut writer = las::Writer::from_path(out_path, header)?;
    let write_res = (|| -> Result<usize> {
        let mut written = 0usize;
        for pt in cloud.points.iter() {
            let cls = pt.classification();
            if !point_matches_filters(pt.pos, cls, class_mask, slice_bounds) {
                continue;
            }
            let (classification, is_overlap) = if cls == 12 {
                (las::point::Classification::Unclassified, true)
            } else {
                (las::point::Classification::new(cls)?, false)
            };
            let color = cloud.has_rgb.then(|| las::Color {
                red: u16::from(pt.rgba[0]) * 257,
                green: u16::from(pt.rgba[1]) * 257,
                blue: u16::from(pt.rgba[2]) * 257,
            });
            writer.write_point(las::Point {
                x: origin.x + pt.pos[0] as f64,
                y: origin.y + pt.pos[1] as f64,
                z: origin.z + pt.pos[2] as f64,
                intensity: pt.raw_intensity(),
                classification,
                is_overlap,
                gps_time: Some(0.0),
                color,
                ..Default::default()
            })?;
            written += 1;
        }
        Ok(written)
    })();
    let close_res = writer.close();
    let written = write_res?;
    close_res?;
    Ok(written)
}

fn csv_escape(field: &str) -> String {
    if field.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", field.replace('"', "\"\""))
    } else {
        field.to_string()
    }
}

fn write_csv_row<W: Write>(
    w: &mut W,
    pt_num: usize,
    pos: [f64; 3],
    desc: &str,
    order: CsvCoordOrder,
) -> Result<()> {
    validate_finite_xyz(pos, "CSV export")?;
    let easting = pos[0];
    let northing = pos[1];
    let elev = pos[2];
    let esc = csv_escape(desc);
    match order {
        CsvCoordOrder::Pnezd => {
            writeln!(
                w,
                "{},{:.6},{:.6},{:.6},{}",
                pt_num, northing, easting, elev, esc
            )?;
        }
        CsvCoordOrder::Penzd => {
            writeln!(
                w,
                "{},{:.6},{:.6},{:.6},{}",
                pt_num, easting, northing, elev, esc
            )?;
        }
    }
    Ok(())
}

/// Export survey points (and optionally 3D polyline vertices) to a `PNEZD` or `PENZD` CSV
/// in full `f64` world coordinates (`Northing = Y`, `Easting = X`).
///
/// Builds and validates the full CSV payload in memory and writes via temp file + rename
/// so errors never leave a truncated header-only file behind. Third-party DXF layer names
/// with spaces or special characters are preserved via RFC-4180 CSV escaping.
pub fn export_survey_csv(
    doc: &DxfDocument,
    out_path: &Path,
    order: CsvCoordOrder,
    include_polyline_vertices: bool,
) -> Result<usize> {
    let mut buf = Vec::new();
    writeln!(buf, "{}", order.header())?;

    let mut count = 0usize;
    for pt in &doc.points {
        count += 1;
        write_csv_row(&mut buf, count, pt.pos, &pt.layer, order)?;
    }

    if include_polyline_vertices {
        for (pl_idx, pl) in doc.polylines.iter().enumerate() {
            for (v_idx, &v) in pl.vertices.iter().enumerate() {
                count += 1;
                let desc = format!("{}_P{}_V{}", pl.layer, pl_idx + 1, v_idx + 1);
                write_csv_row(&mut buf, count, v, &desc, order)?;
            }
        }
    }

    write_bytes_atomic(out_path, &buf)?;
    Ok(count)
}

/// Export a `DxfDocument` as a 3D GeoJSON `FeatureCollection` in source/projected survey
/// coordinates (not reprojected to WGS84 lon/lat) with `Point`, `LineString`, and closed
/// `Polygon` geometries plus `layer` and `crs_label` properties.
///
/// Third-party DXF layer names (including spaces) are serialized directly as JSON strings.
/// Writes atomically via a sibling temp file + rename.
pub fn export_geojson(doc: &DxfDocument, crs: &CrsInfo, out_path: &Path) -> Result<usize> {
    let mut features = Vec::with_capacity(doc.points.len() + doc.polylines.len());

    for pt in &doc.points {
        validate_finite_xyz(pt.pos, "GeoJSON point")?;
        features.push(json!({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [pt.pos[0], pt.pos[1], pt.pos[2]],
            },
            "properties": {
                "layer": pt.layer,
                "crs_label": crs.label,
                "entity": "point",
            }
        }));
    }

    for pl in &doc.polylines {
        if pl.vertices.len() < 2 {
            continue;
        }
        for &v in &pl.vertices {
            validate_finite_xyz(v, "GeoJSON polyline")?;
        }
        if pl.closed {
            let mut ring = pl.vertices.clone();
            if ring.first() != ring.last() {
                if let Some(&first) = ring.first() {
                    ring.push(first);
                }
            }
            if ring.len() >= 4 {
                features.push(json!({
                    "type": "Feature",
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [ring],
                    },
                    "properties": {
                        "layer": pl.layer,
                        "crs_label": crs.label,
                        "entity": "polygon",
                        "closed": true,
                    }
                }));
            } else {
                features.push(json!({
                    "type": "Feature",
                    "geometry": {
                        "type": "LineString",
                        "coordinates": ring,
                    },
                    "properties": {
                        "layer": pl.layer,
                        "crs_label": crs.label,
                        "entity": "polyline",
                        "closed": true,
                    }
                }));
            }
        } else {
            features.push(json!({
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": pl.vertices,
                },
                "properties": {
                    "layer": pl.layer,
                    "crs_label": crs.label,
                    "entity": "polyline",
                    "closed": false,
                }
            }));
        }
    }

    let count = features.len();
    let collection = json!({
        "type": "FeatureCollection",
        "name": "PointCloudCraft Survey Export",
        "crs_label": crs.label,
        "crs_units": crs.units,
        "features": features,
    });
    let encoded = serde_json::to_string_pretty(&collection)?;
    write_bytes_atomic(out_path, encoded.as_bytes())?;
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CloudPointGpu;
    use glam::DVec3;
    use std::sync::Arc;

    fn unique_tmp(name: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "pcc_export_{}_{}_{}",
            std::process::id(),
            nanos,
            name
        ))
    }

    fn make_state_plane_cloud() -> PointCloud {
        let origin = DVec3::new(2_415_200.125, 1_842_600.500, 650.250);
        let pts = vec![
            CloudPointGpu::from_raw_intensity([0.0, 0.0, 0.0], 1234, [20, 40, 60, 255], 2),
            CloudPointGpu::from_raw_intensity([5.5, -2.25, 0.5], 4096, [200, 180, 160, 255], 11),
            CloudPointGpu::from_raw_intensity([12.0, 4.0, 3.75], 900, [10, 250, 10, 255], 5),
            CloudPointGpu::from_raw_intensity([30.0, 10.0, 7.0], 555, [255, 128, 0, 255], 15),
        ];
        let mut cloud = PointCloud::demo_corridor();
        cloud.name = "state_plane_fixture".into();
        cloud.is_demo = false;
        cloud.origin_world = origin;
        cloud.has_rgb = true;
        cloud.has_classifications = true;
        cloud.crs = CrsInfo {
            label: "NAD83 / Idaho West".into(),
            units: "us-ft".into(),
            wkt: Some("PROJCS[\"NAD83 / Idaho West\"]".into()),
        };
        cloud.points = Arc::new(pts);
        cloud
    }

    #[test]
    fn laz_and_las_roundtrip_preserve_f64_world_coords_rgb_intensity_and_classes() {
        let cloud = make_state_plane_cloud();
        for ext in ["laz", "las"] {
            let out = unique_tmp(&format!("rt.{}", ext));
            let count = export_cloud_las_laz(&cloud, &out, u32::MAX, None).unwrap();
            assert_eq!(count, 4);

            let mut reader = las::Reader::from_path(&out).unwrap();
            assert_eq!(reader.header().point_format().is_compressed, ext == "laz");
            let raw_pts: Vec<las::Point> = reader.points().map(|p| p.unwrap()).collect();
            assert_eq!(raw_pts.len(), 4);
            for orig in cloud.points.iter() {
                let ow = [
                    cloud.origin_world.x + orig.pos[0] as f64,
                    cloud.origin_world.y + orig.pos[1] as f64,
                    cloud.origin_world.z + orig.pos[2] as f64,
                ];
                let raw_match = raw_pts
                    .iter()
                    .find(|p| {
                        (p.x - ow[0]).abs() < 0.002
                            && (p.y - ow[1]).abs() < 0.002
                            && (p.z - ow[2]).abs() < 0.002
                    })
                    .expect("matching raw LAS point");
                assert_eq!(raw_match.intensity, orig.raw_intensity());
                let raw_cls: u8 = raw_match.classification.into();
                assert_eq!(raw_cls, orig.classification());
                let c = raw_match.color.expect("RGB color");
                assert_eq!((c.red >> 8) as u8, orig.rgba[0]);
                assert_eq!((c.green >> 8) as u8, orig.rgba[1]);
                assert_eq!((c.blue >> 8) as u8, orig.rgba[2]);
            }
            drop(reader);

            let reloaded = PointCloud::from_las_path(&out).unwrap();
            assert_eq!(reloaded.points.len(), 4);
            assert!(reloaded.has_rgb);
            assert!(reloaded.has_classifications);
            assert_eq!(reloaded.crs.label, "NAD83 / Idaho West");

            for orig in cloud.points.iter() {
                let ow = [
                    cloud.origin_world.x + orig.pos[0] as f64,
                    cloud.origin_world.y + orig.pos[1] as f64,
                    cloud.origin_world.z + orig.pos[2] as f64,
                ];
                let found = reloaded.points.iter().find(|r| {
                    let rw = [
                        reloaded.origin_world.x + r.pos[0] as f64,
                        reloaded.origin_world.y + r.pos[1] as f64,
                        reloaded.origin_world.z + r.pos[2] as f64,
                    ];
                    (rw[0] - ow[0]).abs() < 0.002
                        && (rw[1] - ow[1]).abs() < 0.002
                        && (rw[2] - ow[2]).abs() < 0.002
                });
                let r = found.expect("matching round-tripped point");
                assert_eq!(r.classification(), orig.classification());
                assert_eq!(r.rgba, orig.rgba);
            }
            let _ = std::fs::remove_file(&out);
        }
    }

    #[test]
    fn las_export_filters_by_class_mask_and_slice_and_handles_overlap_class() {
        let mut cloud = make_state_plane_cloud();
        let mut pts = (*cloud.points).clone();
        pts.push(CloudPointGpu::from_raw_intensity(
            [1.0, 1.0, 1.0],
            321,
            [100, 100, 100, 255],
            12, // overlap bit in LAS 1.4
        ));
        cloud.points = Arc::new(pts);

        let out = unique_tmp("filtered.LAZ");
        // Keep classes 2 (Ground), 11 (RoadSurface), 12 (Overlap) inside X in [0..10]
        let mask = (1u32 << 2) | (1u32 << 11) | (1u32 << 12);
        let slice = Some(([0.0, -5.0, -1.0], [10.0, 5.0, 2.0]));
        let count = export_cloud_las_laz(&cloud, &out, mask, slice).unwrap();
        assert_eq!(count, 3);

        let mut reader = las::Reader::from_path(&out).unwrap();
        assert!(reader.header().point_format().is_compressed);
        let raw_pts: Vec<las::Point> = reader.points().map(|p| p.unwrap()).collect();
        assert_eq!(raw_pts.len(), 3);
        assert!(raw_pts.iter().any(|p| p.is_overlap));
        let _ = std::fs::remove_file(&out);

        // Reject invalid extension, zero matching points, and non-finite slice.
        assert!(export_cloud_las_laz(&cloud, &unique_tmp("bad.xyz"), u32::MAX, None).is_err());
        assert!(export_cloud_las_laz(&cloud, &unique_tmp("empty.las"), 0, None).is_err());
        assert!(export_cloud_las_laz(
            &cloud,
            &unique_tmp("nan.las"),
            u32::MAX,
            Some(([f32::NAN, 0.0, 0.0], [1.0, 1.0, 1.0]))
        )
        .is_err());
        assert!(export_cloud_las_laz(
            &cloud,
            &unique_tmp("rev.las"),
            u32::MAX,
            Some(([5.0, 0.0, 0.0], [1.0, 1.0, 1.0]))
        )
        .is_err());
    }

    #[test]
    fn csv_pnezd_and_penzd_order_precision_and_polyline_vertices() {
        let mut doc = DxfDocument::default();
        doc.add_point("POLE", [500_123.456789, 4_500_987.654321, 712.345678])
            .unwrap();
        doc.add_polyline(
            "CURB",
            vec![
                [500_100.0, 4_500_900.0, 710.0],
                [500_110.0, 4_500_905.0, 710.5],
            ],
            false,
        )
        .unwrap();

        let pnezd_path = unique_tmp("pnezd.csv");
        let n_pnezd = export_survey_csv(&doc, &pnezd_path, CsvCoordOrder::Pnezd, false).unwrap();
        assert_eq!(n_pnezd, 1);
        let pnezd_text = std::fs::read_to_string(&pnezd_path).unwrap();
        let lines: Vec<&str> = pnezd_text.lines().collect();
        assert_eq!(lines[0], "Point,Northing,Easting,Elevation,Description");
        assert_eq!(lines[1], "1,4500987.654321,500123.456789,712.345678,POLE");

        let penzd_path = unique_tmp("penzd.csv");
        let n_penzd = export_survey_csv(&doc, &penzd_path, CsvCoordOrder::Penzd, true).unwrap();
        assert_eq!(n_penzd, 3);
        let penzd_text = std::fs::read_to_string(&penzd_path).unwrap();
        let plines: Vec<&str> = penzd_text.lines().collect();
        assert_eq!(plines[0], "Point,Easting,Northing,Elevation,Description");
        assert_eq!(plines[1], "1,500123.456789,4500987.654321,712.345678,POLE");
        assert_eq!(
            plines[2],
            "2,500100.000000,4500900.000000,710.000000,CURB_P1_V1"
        );
        assert_eq!(
            plines[3],
            "3,500110.000000,4500905.000000,710.500000,CURB_P1_V2"
        );

        assert_eq!(csv_escape("SIMPLE"), "SIMPLE");
        assert_eq!(csv_escape("A,B\"C"), "\"A,B\"\"C\"");

        let _ = std::fs::remove_file(&pnezd_path);
        let _ = std::fs::remove_file(&penzd_path);
    }

    #[test]
    fn geojson_exports_point_linestring_and_closed_polygon_rings() {
        let mut doc = DxfDocument::default();
        doc.add_point("SIGN", [100.125, 200.25, 10.5]).unwrap();
        doc.add_polyline(
            "CURB",
            vec![[10.0, 20.0, 1.0], [15.0, 20.0, 1.2], [20.0, 22.0, 1.4]],
            false,
        )
        .unwrap();
        // Closed polygon WITHOUT repeated closing vertex: exporter must close it.
        doc.add_polyline(
            "BLDG_PAD",
            vec![[0.0, 0.0, 5.0], [10.0, 0.0, 5.0], [10.0, 8.0, 5.0]],
            true,
        )
        .unwrap();
        // Degenerate 2-vertex closed polyline falls back cleanly to LineString.
        doc.add_polyline("SHORT_LOOP", vec![[1.0, 1.0, 2.0], [2.0, 2.0, 2.0]], true)
            .unwrap();
        let crs = CrsInfo {
            label: "EPSG:2243".into(),
            units: "us-ft".into(),
            wkt: None,
        };
        let out = unique_tmp("survey.geojson");
        let n = export_geojson(&doc, &crs, &out).unwrap();
        assert_eq!(n, 4);

        let val: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
        assert_eq!(val["type"], "FeatureCollection");
        let feats = val["features"].as_array().unwrap();
        assert_eq!(feats.len(), 4);

        assert_eq!(feats[0]["geometry"]["type"], "Point");
        assert_eq!(feats[0]["properties"]["layer"], "SIGN");
        assert_eq!(feats[0]["properties"]["crs_label"], "EPSG:2243");

        assert_eq!(feats[1]["geometry"]["type"], "LineString");
        assert_eq!(feats[1]["properties"]["closed"], false);

        assert_eq!(feats[2]["geometry"]["type"], "Polygon");
        let ring = feats[2]["geometry"]["coordinates"][0].as_array().unwrap();
        assert_eq!(ring.len(), 4);
        assert_eq!(ring[0], ring[3]);
        assert_eq!(feats[2]["properties"]["layer"], "BLDG_PAD");

        assert_eq!(feats[3]["geometry"]["type"], "LineString");
        assert_eq!(feats[3]["properties"]["closed"], true);

        let _ = std::fs::remove_file(&out);
    }

    #[test]
    fn write_export_receipt_hashes_exported_deliverable() {
        let cloud = make_state_plane_cloud();
        let qa = QaQueue::default();
        let out = unique_tmp("receipt_target.laz");
        export_cloud_las_laz(&cloud, &out, u32::MAX, None).unwrap();
        let rec_path = receipt_path_for_export(&out);
        let rec = write_export_receipt(&cloud, &out, &qa, &rec_path).unwrap();
        assert_eq!(rec.output_sha256.len(), 64);
        assert!(Receipt::verify_file_for_dxf(&rec_path, &out).is_ok());
        let _ = std::fs::remove_file(&out);
        let _ = std::fs::remove_file(&rec_path);
    }

    #[test]
    fn laz_export_without_rgb_uses_format_6_and_roundtrips() {
        let mut cloud = make_state_plane_cloud();
        cloud.has_rgb = false;
        let out = unique_tmp("no_rgb.laz");
        let count = export_cloud_las_laz(&cloud, &out, u32::MAX, None).unwrap();
        assert_eq!(count, 4);
        let reloaded = PointCloud::from_las_path(&out).unwrap();
        assert_eq!(reloaded.points.len(), 4);
        assert!(!reloaded.has_rgb);
        let _ = std::fs::remove_file(&out);
    }

    #[test]
    fn csv_export_with_spaced_overlay_layer_succeeds() {
        let mut doc = DxfDocument::default();
        // Simulate third-party DXF layers containing spaces (not valid R12 layer names).
        doc.points.push(crate::DxfPoint3d {
            layer: "V-ROAD CURB".into(),
            pos: [100.0, 200.0, 10.5],
        });
        doc.polylines.push(crate::DxfPolyline3d {
            layer: "V-ROAD CURB".into(),
            vertices: vec![[100.0, 200.0, 10.5], [105.0, 202.0, 10.7]],
            closed: false,
        });

        let csv_out = unique_tmp("spaced_layer.csv");
        let n_csv = export_survey_csv(&doc, &csv_out, CsvCoordOrder::Pnezd, true).unwrap();
        assert_eq!(n_csv, 3);
        let csv_text = std::fs::read_to_string(&csv_out).unwrap();
        let lines: Vec<&str> = csv_text.lines().collect();
        assert_eq!(lines[1], "1,200.000000,100.000000,10.500000,V-ROAD CURB");
        assert_eq!(
            lines[2],
            "2,200.000000,100.000000,10.500000,V-ROAD CURB_P1_V1"
        );
        let _ = std::fs::remove_file(&csv_out);

        // GeoJSON must also accept spaced third-party layer names.
        let gj_out = unique_tmp("spaced_layer.geojson");
        let crs = CrsInfo {
            label: "EPSG:2243".into(),
            units: "us-ft".into(),
            wkt: None,
        };
        let n_gj = export_geojson(&doc, &crs, &gj_out).unwrap();
        assert_eq!(n_gj, 2);
        let val: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&gj_out).unwrap()).unwrap();
        assert_eq!(val["features"][0]["properties"]["layer"], "V-ROAD CURB");
        assert_eq!(val["features"][1]["properties"]["layer"], "V-ROAD CURB");
        let _ = std::fs::remove_file(&gj_out);

        // Non-finite coordinate error must NOT leave a truncated header-only CSV file behind.
        let mut bad_doc = DxfDocument::default();
        bad_doc.points.push(crate::DxfPoint3d {
            layer: "BAD".into(),
            pos: [f64::NAN, 1.0, 2.0],
        });
        let bad_csv = unique_tmp("atomic_fail.csv");
        assert!(export_survey_csv(&bad_doc, &bad_csv, CsvCoordOrder::Pnezd, false).is_err());
        assert!(!bad_csv.exists());
    }

    #[test]
    fn receipts_for_same_stem_different_formats_do_not_collide() {
        let dir = Path::new("/tmp/deliverables");
        let laz = receipt_path_for_export(&dir.join("survey.laz"));
        let las = receipt_path_for_export(&dir.join("survey.las"));
        let csv = receipt_path_for_export(&dir.join("survey.csv"));
        let gj = receipt_path_for_export(&dir.join("survey.geojson"));
        let dxf = receipt_path_for_export(&dir.join("survey.dxf"));
        let bare = receipt_path_for_export(&dir.join("survey"));

        assert_eq!(laz, dir.join("survey.laz.receipt.json"));
        assert_eq!(las, dir.join("survey.las.receipt.json"));
        assert_eq!(csv, dir.join("survey.csv.receipt.json"));
        assert_eq!(gj, dir.join("survey.geojson.receipt.json"));
        assert_eq!(dxf, dir.join("survey.dxf.receipt.json"));
        assert_eq!(bare, dir.join("survey.receipt.json"));

        let distinct: std::collections::BTreeSet<_> =
            [laz, las, csv, gj, dxf, bare].into_iter().collect();
        assert_eq!(distinct.len(), 6);
    }
}
