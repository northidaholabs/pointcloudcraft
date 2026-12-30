//! Headless CLI subcommands for PR 4: `pcc clearance` and `pcc raster`.

use clap::Args;
use pcc_core::{
    analyze_clearance, export_geotiff_raster, parse_landxml_alignment, write_clearance_csv,
    write_clearance_dxf, ClearanceMode, ClearanceParams, CorridorAlignment, DxfDocument,
    PointCloud, RasterParams, RasterProduct,
};
use std::path::{Path, PathBuf};

fn load_optional_alignment(path: &Path) -> Result<CorridorAlignment, Box<dyn std::error::Error>> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "xml" {
        Ok(parse_landxml_alignment(path)?)
    } else {
        let doc = DxfDocument::from_dxf_path(path)?;
        Ok(CorridorAlignment::from_dxf_document(&doc, None)?)
    }
}

#[derive(Args)]
pub(crate) struct ClearanceArgs {
    /// Input .las or .laz point cloud
    pub(crate) cloud: PathBuf,
    /// Optional centerline alignment (.dxf or LandXML 1.2 .xml)
    #[arg(long)]
    pub(crate) alignment: Option<PathBuf>,
    /// Clearance mode: vertical | horizontal
    #[arg(long, default_value = "vertical")]
    pub(crate) mode: String,
    /// Minimum acceptable clearance threshold (in cloud linear units)
    #[arg(long, default_value_t = 5.0)]
    pub(crate) threshold: f64,
    /// Station / grid bin size
    #[arg(long, default_value_t = 2.0)]
    pub(crate) step: f64,
    /// Cross-track half-width along alignment
    #[arg(long, default_value_t = 10.0)]
    pub(crate) half_width: f64,
    /// Optional CSV report output path
    #[arg(long)]
    pub(crate) out_csv: Option<PathBuf>,
    /// Optional 3D DXF clearance vectors + receipt.json output path
    #[arg(long)]
    pub(crate) out_dxf: Option<PathBuf>,
}

pub(crate) fn run_clearance_cmd(args: ClearanceArgs) -> Result<(), Box<dyn std::error::Error>> {
    let cloud = PointCloud::from_las_path(&args.cloud)?;
    let al = match &args.alignment {
        Some(p) => Some(load_optional_alignment(p)?),
        None => None,
    };
    let mode = if args.mode.eq_ignore_ascii_case("horizontal") {
        ClearanceMode::Horizontal
    } else {
        ClearanceMode::Vertical
    };
    let params = ClearanceParams {
        mode,
        threshold: args.threshold,
        step: args.step,
        half_width: args.half_width,
        ..Default::default()
    };
    let report = analyze_clearance(&cloud, al.as_ref(), &params, None)?;
    if let Some(p) = &args.out_csv {
        write_clearance_csv(&report, p)?;
    }
    if let Some(p) = &args.out_dxf {
        write_clearance_dxf(&report, &cloud, p)?;
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[derive(Args)]
pub(crate) struct RasterArgs {
    /// Input .las or .laz point cloud
    pub(crate) cloud: PathBuf,
    /// Output GeoTIFF (.tif) file path (also writes .tfw and receipt.json)
    #[arg(short, long)]
    pub(crate) out: PathBuf,
    /// Raster product: dsm | dtm | chm | hillshade | ortho_rgb | ortho_intensity
    #[arg(long, default_value = "dsm")]
    pub(crate) product: String,
    /// Output pixel cell size (in cloud linear units)
    #[arg(long, default_value_t = 0.5)]
    pub(crate) cell_size: f64,
    /// Disable Deflate (ZIP) strip compression
    #[arg(long)]
    pub(crate) no_deflate: bool,
    /// Disable BFS gap-filling for DTM/CHM/Hillshade NODATA cells
    #[arg(long)]
    pub(crate) no_fill_gaps: bool,
}

pub(crate) fn run_raster_cmd(args: RasterArgs) -> Result<(), Box<dyn std::error::Error>> {
    let product = RasterProduct::from_str_loose(&args.product).ok_or_else(|| {
        format!(
            "Unknown raster product '{}'; expected dsm|dtm|chm|hillshade|ortho_rgb|ortho_intensity",
            args.product
        )
    })?;
    let cloud = PointCloud::from_las_path(&args.cloud)?;
    let params = RasterParams {
        product,
        cell_size: args.cell_size,
        deflate: !args.no_deflate,
        fill_dtm_gaps: !args.no_fill_gaps,
        ..Default::default()
    };
    let summary = export_geotiff_raster(&cloud, &params, None, &args.out)?;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}
