//! Headless CLI subcommands for PR 3: `pcc alignment` and `pcc template-step`.

use clap::Args;
use pcc_core::{
    format_station, parse_landxml_alignment, write_cross_sections_dxf, write_station_offset_csv,
    CorridorAlignment, CurbTemplate, DxfDocument, PointCloud, TemplateStepSession,
};
use serde_json::json;
use std::path::{Path, PathBuf};

fn load_alignment_cli(
    path: &Path,
    layer: Option<&str>,
) -> Result<CorridorAlignment, Box<dyn std::error::Error>> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "xml" {
        Ok(parse_landxml_alignment(path)?)
    } else {
        let doc = DxfDocument::from_dxf_path(path)?;
        Ok(CorridorAlignment::from_dxf_document(&doc, layer)?)
    }
}

#[derive(Args)]
pub(crate) struct AlignmentArgs {
    /// Centerline alignment file (.dxf polyline or LandXML 1.2 .xml)
    pub(crate) alignment: PathBuf,
    /// Optional DXF layer hint
    #[arg(long)]
    pub(crate) layer: Option<String>,
    /// Optional point cloud for multi-station cross-section DXF sheet export
    #[arg(long)]
    pub(crate) cloud: Option<PathBuf>,
    /// Station interval for cross-section sheet export
    #[arg(long, default_value_t = 10.0)]
    pub(crate) step: f64,
    /// Cross-section half-width
    #[arg(long, default_value_t = 12.0)]
    pub(crate) half_width: f64,
    /// Optional multi-station cross-section R12 DXF sheet output path
    #[arg(long)]
    pub(crate) out_xs_dxf: Option<PathBuf>,
}

pub(crate) fn run_alignment_cmd(args: AlignmentArgs) -> Result<(), Box<dyn std::error::Error>> {
    let al = load_alignment_cli(&args.alignment, args.layer.as_deref())?;
    if let (Some(cloud_p), Some(out_dxf)) = (&args.cloud, &args.out_xs_dxf) {
        let cloud = PointCloud::from_las_path(cloud_p)?;
        let mut stations = Vec::new();
        let mut s = al.start_station;
        while s <= al.end_station() + 1e-6 && stations.len() < 100 {
            stations.push(s);
            s += args.step.max(1.0);
        }
        write_cross_sections_dxf(&cloud, &al, None, &stations, args.half_width, 1.5, out_dxf)?;
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "name": al.name,
            "start_station": al.start_station,
            "end_station": al.end_station(),
            "start_fmt": format_station(al.start_station),
            "end_fmt": format_station(al.end_station()),
            "total_length": al.total_length,
            "vertex_count": al.vertices_world.len(),
        }))?
    );
    Ok(())
}

#[derive(Args)]
pub(crate) struct TemplateStepArgs {
    /// Input .las or .laz point cloud
    pub(crate) cloud: PathBuf,
    /// Alignment file (.dxf or LandXML 1.2 .xml)
    #[arg(long)]
    pub(crate) alignment: PathBuf,
    /// Curb edge lateral offset from centerline (RT positive, LT negative)
    #[arg(long, default_value_t = 4.0)]
    pub(crate) edge_offset: f64,
    /// Station step interval
    #[arg(long, default_value_t = 2.0)]
    pub(crate) step: f64,
    /// Optional Station/Offset/Elevation CSV output path
    #[arg(long)]
    pub(crate) out_csv: Option<PathBuf>,
    /// Optional multi-station Cross-Section DXF sheet output path
    #[arg(long)]
    pub(crate) out_xs_dxf: Option<PathBuf>,
}

pub(crate) fn run_template_step_cmd(
    args: TemplateStepArgs,
) -> Result<(), Box<dyn std::error::Error>> {
    let cloud = PointCloud::from_las_path(&args.cloud)?;
    let al = load_alignment_cli(&args.alignment, None)?;
    let tmpl = CurbTemplate::standard_curb_and_gutter(args.edge_offset);
    let mut sess = TemplateStepSession::new(tmpl, al.start_station)?;
    let stepped = sess.auto_step(&cloud, &al, args.step, al.end_station(), u32::MAX)?;
    if let Some(p) = &args.out_csv {
        write_station_offset_csv(&sess, &al, &cloud, p)?;
    }
    if let Some(p) = &args.out_xs_dxf {
        let stations: Vec<f64> = sess.samples.iter().map(|s| s.station).collect();
        write_cross_sections_dxf(&cloud, &al, Some(&sess), &stations, 12.0, 1.5, p)?;
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "stepped": stepped,
            "total_samples": sess.samples.len(),
            "paused_reason": sess.paused_reason,
            "breakline_count": sess.to_dxf_polylines().len(),
        }))?
    );
    Ok(())
}
