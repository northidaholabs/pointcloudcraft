//! Headless `pcc crop` and `pcc segment` commands.

use clap::Args;
use pcc_core::{
    crop_cloud_by_box, export_cloud_las_laz, parse_polygon_file, receipt_path_for_export,
    segment_cloud_by_polygon, validate_export_path, write_export_receipt_with_meta,
    ExportReceiptMeta, OrientedCropBox, PointCloud, QaQueue, SegmentKeep, SurveyExportFormat,
};
use serde_json::json;
use std::path::{Path, PathBuf};

#[derive(Args, Debug)]
pub(crate) struct CropArgs {
    /// Input .las or .laz point cloud
    #[arg(long = "in")]
    pub input: PathBuf,
    /// Output .las or .laz path
    #[arg(long = "out")]
    pub out: PathBuf,
    /// Axis-aligned world min corner as x,y,z
    #[arg(long)]
    pub min: Option<String>,
    /// Axis-aligned world max corner as x,y,z
    #[arg(long)]
    pub max: Option<String>,
    /// Oriented box center as x,y,z
    #[arg(long)]
    pub center: Option<String>,
    /// Oriented box full size as sx,sy,sz
    #[arg(long)]
    pub size: Option<String>,
    /// Oriented box rotation yaw,pitch,roll in degrees
    #[arg(long, default_value = "0,0,0")]
    pub rotation: String,
    /// Keep points inside or outside the box (default inside)
    #[arg(long, default_value = "inside")]
    pub keep: String,
}

#[derive(Args, Debug)]
pub(crate) struct SegmentArgs {
    /// Input .las or .laz point cloud
    #[arg(long = "in")]
    pub input: PathBuf,
    /// Output .las or .laz path
    #[arg(long = "out")]
    pub out: PathBuf,
    /// Polygon file (.json [[x,y],...], .csv x,y, or .dxf polyline)
    #[arg(long)]
    pub polygon: PathBuf,
    /// Keep points inside or outside the polygon (default inside)
    #[arg(long, default_value = "inside")]
    pub keep: String,
}

pub(crate) fn parse_xyz_triplet(raw: &str, label: &str) -> Result<[f64; 3], String> {
    let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
    if parts.len() != 3 {
        return Err(format!("{label} must be three comma-separated numbers"));
    }
    let mut out = [0.0; 3];
    for (i, p) in parts.iter().enumerate() {
        out[i] = p
            .parse::<f64>()
            .map_err(|_| format!("{label} contains a non-numeric value"))?;
        if !out[i].is_finite() {
            return Err(format!("{label} values must be finite"));
        }
    }
    Ok(out)
}

pub(crate) fn crop_box_from_cli(args: &CropArgs) -> Result<OrientedCropBox, String> {
    if let (Some(min_s), Some(max_s)) = (&args.min, &args.max) {
        let min = parse_xyz_triplet(min_s, "--min")?;
        let max = parse_xyz_triplet(max_s, "--max")?;
        return OrientedCropBox::from_aabb_world(min, max).map_err(|e| e.to_string());
    }
    if let (Some(c), Some(s)) = (&args.center, &args.size) {
        let center = parse_xyz_triplet(c, "--center")?;
        let size = parse_xyz_triplet(s, "--size")?;
        let rotation = parse_xyz_triplet(&args.rotation, "--rotation")?;
        return OrientedCropBox::new(center, size, rotation).map_err(|e| e.to_string());
    }
    Err("Provide --min and --max, or --center and --size".into())
}

fn las_format_for_path(path: &Path) -> Result<SurveyExportFormat, String> {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("laz") => Ok(SurveyExportFormat::Laz),
        Some("las") => Ok(SurveyExportFormat::Las),
        _ => Err("Output path must end with .las or .laz".into()),
    }
}

pub(crate) fn write_extracted_las_laz(
    cloud: &PointCloud,
    out_path: &Path,
    scope: &str,
) -> Result<serde_json::Value, String> {
    let fmt = las_format_for_path(out_path)?;
    validate_export_path(out_path, fmt).map_err(|e| e.to_string())?;
    let exported =
        export_cloud_las_laz(cloud, out_path, u32::MAX, None).map_err(|e| e.to_string())?;
    let receipt_path = receipt_path_for_export(out_path);
    let meta = ExportReceiptMeta {
        format: Some(fmt),
        exported_point_count: Some(exported),
        export_scope: Some(scope.into()),
        registration: cloud.registration.clone(),
        ..Default::default()
    };
    let qa = QaQueue::default();
    let receipt = write_export_receipt_with_meta(cloud, out_path, &qa, &receipt_path, &meta)
        .map_err(|e| e.to_string())?;
    Ok(json!({
        "ok": true,
        "path": out_path,
        "receipt_path": receipt_path,
        "point_count": exported,
        "output_sha256": receipt.output_sha256,
        "origin_world": cloud.origin_world.to_array(),
        "crs": cloud.crs.label,
        "has_rgb": cloud.has_rgb,
        "has_classifications": cloud.has_classifications,
    }))
}

pub(crate) fn run_crop_cmd(args: CropArgs) -> Result<(), Box<dyn std::error::Error>> {
    let keep = SegmentKeep::from_str_loose(&args.keep)
        .ok_or_else(|| pcc_core::ERR_SEGMENT_KEEP.to_string())?;
    let crop_box = crop_box_from_cli(&args)?;
    let cloud = PointCloud::from_las_path(&args.input)?;
    let extracted = if keep == SegmentKeep::Inside {
        crop_cloud_by_box(&cloud, &crop_box, u32::MAX, extracted_name(&cloud, "crop"))?
    } else {
        let mask = pcc_core::mask_oriented_box(&cloud, &crop_box, keep, u32::MAX)?;
        pcc_core::subset_cloud(&cloud, &mask, extracted_name(&cloud, "crop"))?
    };
    let summary = write_extracted_las_laz(&extracted, &args.out, "crop_box")?;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

pub(crate) fn run_segment_cmd(args: SegmentArgs) -> Result<(), Box<dyn std::error::Error>> {
    let keep = SegmentKeep::from_str_loose(&args.keep)
        .ok_or_else(|| pcc_core::ERR_SEGMENT_KEEP.to_string())?;
    let polygon = parse_polygon_file(&args.polygon)?;
    let cloud = PointCloud::from_las_path(&args.input)?;
    let extracted = segment_cloud_by_polygon(
        &cloud,
        &polygon,
        keep,
        u32::MAX,
        None,
        extracted_name(&cloud, "segment"),
    )?;
    let summary = write_extracted_las_laz(&extracted, &args.out, "segment_polygon")?;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

pub(crate) fn extracted_name(cloud: &PointCloud, kind: &str) -> String {
    format!("{} ({kind})", cloud.name)
}

pub(crate) fn json_xyz(value: &serde_json::Value, key: &str) -> Result<[f64; 3], String> {
    let arr = value
        .get(key)
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("Expected '{key}' as [x, y, z]"))?;
    if arr.len() != 3 {
        return Err(format!("Expected '{key}' as [x, y, z]"));
    }
    let mut out = [0.0; 3];
    for (i, item) in arr.iter().enumerate() {
        out[i] = item
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("'{key}' values must be finite numbers"))?;
    }
    Ok(out)
}

pub(crate) fn crop_box_from_json(args: &serde_json::Value) -> Result<OrientedCropBox, String> {
    if args.get("min").is_some() || args.get("max").is_some() {
        let min = json_xyz(args, "min")?;
        let max = json_xyz(args, "max")?;
        return OrientedCropBox::from_aabb_world(min, max).map_err(|e| e.to_string());
    }
    if args.get("center").is_some() || args.get("size").is_some() {
        let center = json_xyz(args, "center")?;
        let size = json_xyz(args, "size")?;
        let rotation = if args.get("rotation").is_some() {
            json_xyz(args, "rotation")?
        } else {
            [0.0, 0.0, 0.0]
        };
        return OrientedCropBox::new(center, size, rotation).map_err(|e| e.to_string());
    }
    Err("Provide min+max bounds or center+size".into())
}

pub(crate) fn polygon_from_json_or_file(args: &serde_json::Value) -> Result<Vec<[f64; 2]>, String> {
    if let Some(path) = args.get("polygon_file").and_then(|v| v.as_str()) {
        return parse_polygon_file(Path::new(path)).map_err(|e| e.to_string());
    }
    let Some(arr) = args.get("polygon_xy").and_then(|v| v.as_array()) else {
        return Err("Provide polygon_xy or polygon_file".into());
    };
    if arr.len() < 3 {
        return Err(pcc_core::ERR_SEGMENT_TOO_FEW_VERTICES.into());
    }
    if arr.len() > pcc_core::MAX_FENCE_VERTICES {
        return Err(pcc_core::ERR_SEGMENT_TOO_MANY_VERTICES.into());
    }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let pair = item
            .as_array()
            .ok_or_else(|| "polygon_xy entries must be [x, y]".to_string())?;
        if pair.len() != 2 {
            return Err("polygon_xy entries must be [x, y]".into());
        }
        let x = pair[0]
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| pcc_core::ERR_SEGMENT_NON_FINITE.to_string())?;
        let y = pair[1]
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| pcc_core::ERR_SEGMENT_NON_FINITE.to_string())?;
        out.push([x, y]);
    }
    Ok(out)
}
