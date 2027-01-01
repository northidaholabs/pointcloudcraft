use crate::{
    bim_audit_cmd, bim_cmd, bim_mesh_cmd, bim_sim_cmd, bug_report, clearance_raster_cmd, commands,
    corridor_cmd, crop_cmd, gcp_cmd, ground_align_cmd, scene_cmd, subsample_cmd, volume_diff_cmd,
};
use clap::{Parser, Subcommand};
use pcc_core::{
    audit_scan, control_port_from_env, normalize_control_method, parse_ctl_params,
    send_control_request, DxfDocument, PointCloud, QaQueue, Receipt,
};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "pcc",
    version,
    about = "PointCloudCraft (PCC) headless CLI, desktop control client, and MCP server"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect a point cloud and print a deterministic JSON summary
    Inspect {
        /// Path to a .las, .laz, .e57, .xyz, .txt, .csv, .asc, or .pts file (omit to inspect the built-in demo corridor)
        path: Option<PathBuf>,
    },
    /// Run a deterministic pre-drafting quality audit (1-unit grid density, P10 density and CRS warnings)
    Audit {
        /// Path to a .las, .laz, .e57, .xyz, .txt, .csv, .asc, or .pts file (omit to audit the built-in demo corridor)
        path: Option<PathBuf>,
    },
    /// Export the synthetic demo corridor DXF + cryptographic receipt.json
    DemoExport {
        /// Output .dxf file path
        #[arg(short, long, default_value = "pcc_demo_corridor.dxf")]
        out: PathBuf,
    },
    /// Send a live JSON-RPC command to a running PointCloudCraft desktop window (127.0.0.1)
    Ctl {
        /// Method name (e.g. ping, state, audit, open, view, ui, extract, screenshot — with or without `pcc.` prefix)
        method: String,
        /// Optional JSON object parameters (defaults to "{}"), or a bare path for open/screenshot/workspace
        #[arg(default_value = "{}")]
        params: String,
    },
    /// Run a FIFO batch of Narrow AI workflows (roadway/canopy) across multiple .las/.laz tiles
    Batch {
        /// Narrow AI workflows to run (repeatable: roadway|corridor, canopy|trees)
        #[arg(short, long = "workflow", required = true)]
        workflows: Vec<String>,
        /// Execution target (local|cloud|auto) — defaults strictly to local
        #[arg(long, default_value = "local")]
        target: String,
        /// Input .las/.laz point cloud tiles
        #[arg(required = true)]
        files: Vec<PathBuf>,
    },
    /// Show processed AI run history from the local inventory
    History {
        /// Maximum number of recent runs to return
        #[arg(short, long, default_value_t = 50)]
        limit: usize,
    },
    /// Fine-tune a local corridor adapter from reviewed QA decisions (zero cloud upload)
    Adapt {
        /// Path to PointCloudCraft receipt.json containing Accepted/Rejected qa_decisions
        #[arg(long)]
        receipt: PathBuf,
        /// Existing local corridor job_id (mutually exclusive with --cloud)
        #[arg(long)]
        job_id: Option<String>,
        /// Explicit local .las/.laz point cloud path (mutually exclusive with --job-id)
        #[arg(long)]
        cloud: Option<PathBuf>,
        /// Optional qa_flags.json matching the receipt decisions
        #[arg(long)]
        qa_flags: Option<PathBuf>,
        /// Optional adapter name (^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$)
        #[arg(long)]
        name: Option<String>,
        /// Save the adapter without activating it as the local engine default
        #[arg(long)]
        no_activate: bool,
    },
    /// Run 1-click native ONNX corridor extraction (zero Docker, zero Python)
    #[command(visible_alias = "extract")]
    ExtractNative {
        /// Input .las or .laz point cloud file
        cloud: PathBuf,
        /// Output R12 3D .dxf file path
        #[arg(short, long)]
        out: PathBuf,
        /// Optional native ONNX model directory containing model-manifest.json
        #[arg(long)]
        model_dir: Option<PathBuf>,
        /// Sensor profile routing: auto (default), mls, or airborne
        #[arg(long, default_value = "auto")]
        profile: String,
    },
    /// Import GCP check-shots CSV and compute vertical residuals (RMSE_Z, NSSDA 95%)
    GcpCheck(gcp_cmd::GcpCheckArgs),
    /// Classify bare-earth ground (ASPRS Class 2) via pure-Rust Cloth Simulation Filter (CSF)
    ClassifyGround(ground_align_cmd::ClassifyGroundArgs),
    /// Align cloud via vertical datum shift (ΔZ/GCP bias), 3D Helmert, or point-to-plane ICP
    Align(ground_align_cmd::AlignArgs),
    /// Compute earthwork Cut / Fill / Net volume and 2D/3D areas inside a polygon
    Volume(volume_diff_cmd::VolumeArgs),
    /// Compute Cloud-to-Cloud (ΔZ / Δ3D) or Cloud-to-Surface (LandXML) epoch deviations
    Diff(volume_diff_cmd::DiffArgs),
    /// Import DXF / LandXML 1.2 corridor alignment and optionally export cross-section DXF sheets
    Alignment(corridor_cmd::AlignmentArgs),
    /// Semi-auto curb template stepping along a corridor alignment with Sta/Off CSV & DXF export
    TemplateStep(corridor_cmd::TemplateStepArgs),
    /// Analyze overhead vertical or horizontal clearances with violation flags and 3D DXF vectors
    Clearance(clearance_raster_cmd::ClearanceArgs),
    /// Export georeferenced GeoTIFF 1.1 raster (DSM, DTM, CHM, Hillshade, Ortho RGB/Intensity) + .tfw
    Raster(clearance_raster_cmd::RasterArgs),
    /// Build bare-earth TIN surface, marching-squares contours, and export LandXML 1.2 / 3D DXF
    Surface(commands::SurfaceArgs),
    /// Write a new subsampled cloud (random, spatial, or voxel) and leave the source unchanged
    Subsample(subsample_cmd::SubsampleArgs),
    /// Export classified/cropped LAZ/LAS, PNEZD/PENZD CSV, GeoJSON, or R12 DXF + receipt.json
    Export(commands::ExportArgs),
    /// Export bare-earth TIN surface, corridor alignment, and/or DXF/QA features as IFC 4.3 STEP (.ifc)
    ExportIfc(bim_cmd::ExportIfcArgs),
    /// Export BCF 2.1/3.0 (.bcfzip) issues from a Cloud-to-Mesh diff or qa_flags.json
    ExportBcf(bim_mesh_cmd::ExportBcfArgs),
    /// Audit an IFC2X3/IFC4/IFC4X3_ADD2 file for structural hygiene and buildingSMART IDS 1.0 compliance
    IfcAudit(bim_audit_cmd::IfcAuditArgs),
    /// Non-destructively repair IFC metadata (duplicate/malformed GUIDs, CRS, Pset fills)
    IfcFix(bim_audit_cmd::IfcFixArgs),
    /// Export survey-locked Sim & Robotics pack (scene.usda, scene.glb, Nav2 map(s), anchor_static.laz)
    ExportSim(bim_sim_cmd::ExportSimArgs),
    /// Crop a cloud by axis-aligned bounds or an oriented box and write a new LAS/LAZ
    Crop(crop_cmd::CropArgs),
    /// Segment a cloud by a polygon file and write a new LAS/LAZ
    Segment(crop_cmd::SegmentArgs),
    /// Stream-merge two or more LAS/LAZ files directly in f64 world space
    Merge(scene_cmd::MergeArgs),
    /// Apply a validated 4x4 f64 affine transform matrix and write a new LAS/LAZ
    Transform(scene_cmd::TransformArgs),
    /// Build a redacted pcc.bug_report.v1 bundle (local-only by default; --submit opts in to HTTPS intake)
    #[command(visible_alias = "bug-report")]
    ReportBug(bug_report::ReportBugArgs),
    /// Run the stdio JSON-RPC 2.0 MCP server for external chat windows / AI agents
    Mcp,
}

pub(crate) fn run(
    run_mcp_stdio: impl FnOnce() -> std::io::Result<()>,
) -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Inspect { path } => {
            let cloud = match path {
                Some(p) => PointCloud::from_las_path(&p)?,
                None => PointCloud::demo_corridor(),
            };
            println!("{}", serde_json::to_string_pretty(&cloud.summary())?);
        }
        Commands::Audit { path } => {
            let cloud = match path {
                Some(p) => PointCloud::from_las_path(&p)?,
                None => PointCloud::demo_corridor(),
            };
            println!("{}", serde_json::to_string_pretty(&audit_scan(&cloud))?);
        }
        Commands::DemoExport { out } => {
            let cloud = PointCloud::demo_corridor();
            let qa = QaQueue::demo_corridor_flags();
            let doc = DxfDocument::from_cloud_and_qa(&cloud, &qa)?;
            doc.write_dxf(&out)?;
            let receipt_path = out.with_extension("receipt.json");
            let receipt = Receipt::build_and_write(&cloud, &out, &qa, &receipt_path)?;
            println!("{}", serde_json::to_string_pretty(&receipt)?);
        }
        Commands::Ctl { method, params } => {
            let canonical_method = normalize_control_method(&method);
            let parsed = parse_ctl_params(&canonical_method, &params)?;
            let res = send_control_request(control_port_from_env(), &canonical_method, parsed)?;
            println!("{}", serde_json::to_string_pretty(&res)?);
        }
        Commands::Batch {
            workflows,
            target,
            files,
        } => commands::run_batch_cmd(workflows, target, files)?,
        Commands::History { limit } => commands::run_history_cmd(limit)?,
        Commands::Adapt {
            receipt,
            job_id,
            cloud,
            qa_flags,
            name,
            no_activate,
        } => commands::run_adapt_cmd(receipt, job_id, cloud, qa_flags, name, no_activate)?,
        Commands::ExtractNative {
            cloud,
            out,
            model_dir,
            profile,
        } => commands::run_extract_native_cmd(cloud, out, model_dir, profile)?,
        Commands::GcpCheck(args) => gcp_cmd::run_gcp_check_cmd(args)?,
        Commands::ClassifyGround(args) => ground_align_cmd::run_classify_ground_cmd(args)?,
        Commands::Align(args) => ground_align_cmd::run_align_cmd(args)?,
        Commands::Volume(args) => volume_diff_cmd::run_volume_cmd(args)?,
        Commands::Diff(args) => volume_diff_cmd::run_diff_cmd(args)?,
        Commands::Alignment(args) => corridor_cmd::run_alignment_cmd(args)?,
        Commands::TemplateStep(args) => corridor_cmd::run_template_step_cmd(args)?,
        Commands::Clearance(args) => clearance_raster_cmd::run_clearance_cmd(args)?,
        Commands::Raster(args) => clearance_raster_cmd::run_raster_cmd(args)?,
        Commands::Surface(args) => commands::run_surface_cmd(args)?,
        Commands::Subsample(args) => subsample_cmd::run_subsample_cmd(args)?,
        Commands::Export(args) => commands::run_export_cmd(args)?,
        Commands::ExportIfc(args) => bim_cmd::run_export_ifc_cmd(args)?,
        Commands::ExportBcf(args) => bim_mesh_cmd::run_export_bcf_cmd(args)?,
        Commands::IfcAudit(args) => bim_audit_cmd::run_ifc_audit_cmd(args)?,
        Commands::IfcFix(args) => bim_audit_cmd::run_ifc_fix_cmd(args)?,
        Commands::ExportSim(args) => bim_sim_cmd::run_export_sim_cmd(args)?,
        Commands::Crop(args) => crop_cmd::run_crop_cmd(args)?,
        Commands::Segment(args) => crop_cmd::run_segment_cmd(args)?,
        Commands::Merge(args) => scene_cmd::run_merge_cmd(args)?,
        Commands::Transform(args) => scene_cmd::run_transform_cmd(args)?,
        Commands::ReportBug(args) => bug_report::run_report_bug_cmd(args)?,
        Commands::Mcp => run_mcp_stdio()?,
    }
    Ok(())
}
