//! Headless CLI handler for `pcc export-sim` (v1.4 PR 4 Sim & Robotics export pack).

use clap::Args;
use pcc_core::{
    build_bare_earth_surface, export_sim_robotics_pack, load_reference_mesh, parse_landxml_surface,
    BareEarthSurface, PointCloud, ReferenceMesh, SimExportOptions, SimExportSummary, SurfaceParams,
};
use std::path::PathBuf;

#[derive(Args, Debug, Clone)]
pub(crate) struct ExportSimArgs {
    /// Output directory for scene.usda, scene.glb, Nav2 map(s), anchor_static.laz, sim_manifest.json, receipt.json
    #[arg(long)]
    pub out_dir: PathBuf,
    /// Input point cloud (.las/.laz/.e57/.xyz)
    #[arg(long)]
    pub cloud: Option<PathBuf>,
    /// Optional 3D reference mesh (.obj/.glb/.gltf/.ifc) preserving IFC GUIDs
    #[arg(long)]
    pub mesh: Option<PathBuf>,
    /// Optional LandXML 1.2 bare-earth TIN surface (.xml)
    #[arg(long)]
    pub surface_xml: Option<PathBuf>,
    /// Build bare-earth TIN surface from --cloud when --surface-xml is omitted
    #[arg(long)]
    pub build_surface: bool,
    /// Nav2 obstacle slice lower bound above ground (meters)
    #[arg(long, default_value_t = 0.15)]
    pub z_min: f64,
    /// Nav2 obstacle slice upper bound above ground (meters)
    #[arg(long, default_value_t = 2.0)]
    pub z_max: f64,
    /// Nav2 grid resolution (meters per pixel)
    #[arg(long, default_value_t = 0.05)]
    pub resolution: f64,
    /// Optional comma-separated multi-floor elevations (e.g. 0.0,3.5)
    #[arg(long)]
    pub floor_z: Option<String>,
    /// Voxel size for static ICP localization anchor cloud (meters)
    #[arg(long, default_value_t = 0.10)]
    pub anchor_voxel: f64,
    /// Comma-separated ASPRS classes excluded from Nav2 & anchor cloud (default 7,18)
    #[arg(long, default_value = "7,18")]
    pub exclude_classes: String,
    /// USD scene label
    #[arg(long, default_value = "PointCloudCraftSim")]
    pub scene_name: String,
}

pub(crate) fn run_export_sim_core(
    args: &ExportSimArgs,
) -> Result<SimExportSummary, Box<dyn std::error::Error>> {
    let cloud = match args.cloud.as_deref() {
        Some(p) => PointCloud::from_las_path(p)?,
        None => PointCloud::demo_corridor(),
    };
    let mesh: Option<ReferenceMesh> = match args.mesh.as_deref() {
        Some(p) => Some(load_reference_mesh(p)?),
        None => None,
    };
    let surface: Option<BareEarthSurface> = match args.surface_xml.as_deref() {
        Some(p) => Some(parse_landxml_surface(p)?),
        None if args.build_surface => Some(build_bare_earth_surface(
            &cloud,
            &SurfaceParams::default(),
            None,
        )?),
        None => None,
    };
    let floor_z = match args.floor_z.as_deref() {
        Some(raw) if !raw.trim().is_empty() => raw
            .split(',')
            .map(|s| s.trim().parse::<f64>())
            .collect::<Result<Vec<_>, _>>()?,
        _ => Vec::new(),
    };
    let exclude_classes = args
        .exclude_classes
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse::<u8>())
        .collect::<Result<Vec<_>, _>>()?;

    let summary = export_sim_robotics_pack(
        &args.out_dir,
        &cloud,
        surface.as_ref(),
        mesh.as_ref(),
        &SimExportOptions {
            scene_name: args.scene_name.clone(),
            z_min: args.z_min,
            z_max: args.z_max,
            resolution: args.resolution,
            floor_z,
            anchor_voxel_size: args.anchor_voxel,
            exclude_classes,
        },
    )?;
    Ok(summary)
}

pub(crate) fn run_export_sim_cmd(args: ExportSimArgs) -> Result<(), Box<dyn std::error::Error>> {
    let summary = run_export_sim_core(&args)?;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}
