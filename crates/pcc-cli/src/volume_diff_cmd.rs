//! Headless CLI subcommands for PR 2: `pcc volume` and `pcc diff`.

use crate::bim_mesh_cmd::{run_mesh_diff_core, MeshDiffRequest};
use clap::Args;
use pcc_core::{
    compute_cloud_diff, compute_cloud_to_surface_diff, compute_earthwork_volume,
    parse_landxml_surface, parse_polygon_file, write_diff_report_csv, write_diff_report_json,
    write_volume_boundary_dxf, write_volume_report_csv, write_volume_report_json, BcfVersion,
    DiffMode, DiffParams, PointCloud, VolumeBaseMode, VolumeParams,
};
use serde_json::json;
use std::path::PathBuf;

#[derive(Args)]
pub(crate) struct VolumeArgs {
    /// Input .las or .laz point cloud
    pub(crate) cloud: PathBuf,
    /// Polygon boundary file (.json [[x,y],...], .csv x,y, or closed .dxf polyline)
    #[arg(long)]
    pub(crate) polygon: PathBuf,
    /// Fixed horizontal datum elevation Z (conflicts with --reference)
    #[arg(long, conflicts_with = "reference")]
    pub(crate) datum_z: Option<f64>,
    /// Reference LandXML (.xml) surface or .las/.laz base cloud (omit with no --datum-z for best-fit plane)
    #[arg(long, conflicts_with = "datum_z")]
    pub(crate) reference: Option<PathBuf>,
    /// Grid cell size in cloud linear units
    #[arg(long, default_value_t = 0.5)]
    pub(crate) cell_size: f64,
    /// Optional CSV output report path
    #[arg(long)]
    pub(crate) out_csv: Option<PathBuf>,
    /// Optional JSON output report path (+ companion receipt.json)
    #[arg(long)]
    pub(crate) out_json: Option<PathBuf>,
    /// Optional 3D DXF boundary output path
    #[arg(long)]
    pub(crate) out_dxf: Option<PathBuf>,
}

pub(crate) fn run_volume_cmd(args: VolumeArgs) -> Result<(), Box<dyn std::error::Error>> {
    let cloud = PointCloud::from_las_path(&args.cloud)?;
    let poly = parse_polygon_file(&args.polygon)?;
    let params = VolumeParams {
        cell_size: args.cell_size,
        ..Default::default()
    };
    let result = if let Some(z) = args.datum_z {
        compute_earthwork_volume(&cloud, &poly, &params, VolumeBaseMode::FixedDatum(z))?
    } else if let Some(ref_p) = &args.reference {
        let ext = ref_p
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext == "xml" {
            let surf = parse_landxml_surface(ref_p)?;
            compute_earthwork_volume(
                &cloud,
                &poly,
                &params,
                VolumeBaseMode::ReferenceSurface(&surf),
            )?
        } else {
            let ref_cloud = PointCloud::from_las_path(ref_p)?;
            compute_earthwork_volume(
                &cloud,
                &poly,
                &params,
                VolumeBaseMode::ReferenceCloud(&ref_cloud),
            )?
        }
    } else {
        compute_earthwork_volume(&cloud, &poly, &params, VolumeBaseMode::BestFitPlane)?
    };
    if let Some(p) = &args.out_csv {
        write_volume_report_csv(&result, p)?;
    }
    if let Some(p) = &args.out_json {
        write_volume_report_json(&result, &cloud, p)?;
    }
    if let Some(p) = &args.out_dxf {
        write_volume_boundary_dxf(&result, p)?;
    }
    let mut val = serde_json::to_value(&result)?;
    if let Some(obj) = val.as_object_mut() {
        obj.remove("cells");
    }
    println!("{}", serde_json::to_string_pretty(&val)?);
    Ok(())
}

#[derive(Args)]
pub(crate) struct DiffArgs {
    /// Subject / Epoch 2 / as-built .las or .laz cloud
    pub(crate) cloud: PathBuf,
    /// Reference Epoch 1 (.las/.laz) or LandXML 1.2 design surface (.xml)
    #[arg(long, conflicts_with = "mesh")]
    pub(crate) reference: Option<PathBuf>,
    /// Reference 3D mesh (.obj/.glb/.gltf or explicit-mesh .ifc) for signed Cloud-to-Mesh diff
    #[arg(long, conflicts_with = "reference")]
    pub(crate) mesh: Option<PathBuf>,
    /// Optional BCF 2.1/3.0 (.bcfzip) output path when diffing against --mesh
    #[arg(long)]
    pub(crate) bcf_out: Option<PathBuf>,
    /// BCF version when --bcf-out is specified (2.1 or 3.0)
    #[arg(long, default_value = "2.1")]
    pub(crate) bcf_version: String,
    /// Deviation mode: c2c_dz (default), c2c_3d, or c2s_dz
    #[arg(long, default_value = "c2c_dz")]
    pub(crate) mode: String,
    /// Tolerance band (+/- units)
    #[arg(long, default_value_t = 0.05)]
    pub(crate) tolerance: f64,
    /// Grid cell size for ΔZ binning
    #[arg(long, default_value_t = 0.5)]
    pub(crate) cell_size: f64,
    /// Maximum matching distance
    #[arg(long, default_value_t = 5.0)]
    pub(crate) max_dist: f64,
    /// Optional CSV output report path
    #[arg(long)]
    pub(crate) out_csv: Option<PathBuf>,
    /// Optional JSON output report path (+ companion receipt.json)
    #[arg(long)]
    pub(crate) out_json: Option<PathBuf>,
}

pub(crate) fn run_diff_cmd(args: DiffArgs) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(mesh_path) = args.mesh.as_deref() {
        let ver = BcfVersion::parse_loose(&args.bcf_version);
        let (res, bcf_summary, receipt_path) = run_mesh_diff_core(&MeshDiffRequest {
            cloud_path: &args.cloud,
            mesh_path,
            tolerance: args.tolerance,
            max_dist: args.max_dist,
            bcf_out: args.bcf_out.as_deref(),
            bcf_version: ver,
            out_json: args.out_json.as_deref(),
            author: "PointCloudCraft",
            max_topics: 50,
        })?;
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "summary": res.summary,
                "qa_flag_count": res.qa_flags.len(),
                "bcf": bcf_summary,
                "receipt_path": receipt_path.display().to_string(),
            }))?
        );
        return Ok(());
    }
    let ref_path = args
        .reference
        .as_deref()
        .ok_or("pcc diff requires either --reference <path> or --mesh <path>")?;
    let cloud = PointCloud::from_las_path(&args.cloud)?;
    let mode = match args.mode.to_ascii_lowercase().as_str() {
        "c2c_3d" | "3d" => DiffMode::CloudToCloud3d,
        "c2s_dz" | "surface" => DiffMode::CloudToSurfaceDz,
        _ => DiffMode::CloudToCloudDz,
    };
    let params = DiffParams {
        mode,
        tolerance: args.tolerance,
        cell_size: args.cell_size,
        max_distance: args.max_dist,
        ..Default::default()
    };
    let ext = ref_path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let res = if ext == "xml" {
        let surf = parse_landxml_surface(ref_path)?;
        compute_cloud_to_surface_diff(&cloud, &surf, &params)?
    } else {
        let ref_cloud = PointCloud::from_las_path(ref_path)?;
        compute_cloud_diff(&cloud, &ref_cloud, &params)?
    };
    if let Some(p) = &args.out_csv {
        write_diff_report_csv(&res, p)?;
    }
    if let Some(p) = &args.out_json {
        write_diff_report_json(&res, &cloud, p)?;
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "summary": res.summary,
            "qa_flag_count": res.qa_flags.len(),
        }))?
    );
    Ok(())
}
