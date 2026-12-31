//! Headless CLI subcommands for PR 1: `pcc classify-ground` (CSF) and `pcc align` (ΔZ / Helmert / ICP).

use clap::Args;
use pcc_core::{
    align_cloud_helmert, align_icp_point_to_plane, apply_vertical_bias_to_cloud,
    classify_ground_csf_no_deltas, evaluate_gcps_with_tolerance, export_cloud_las_laz,
    parse_correspondences_csv, parse_gcp_csv, receipt_path_for_export, sha256_file,
    validate_export_path, write_export_receipt_with_meta, CsfParams, ExportReceiptMeta,
    GcpCoordOrder, IcpParams, PointCloud, QaQueue, SurveyExportFormat, DEFAULT_GCP_SEARCH_RADIUS,
    DEFAULT_GCP_TOLERANCE,
};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// ASPRS Ground (2) and Road Surface (11) bitmask used by `--ground-only`.
const GROUND_AND_ROAD_CLASS_MASK: u32 = (1u32 << 2) | (1u32 << 11);

pub(crate) fn gcp_align_class_mask(ground_only: bool, class_mask: Option<u32>) -> u32 {
    if ground_only {
        GROUND_AND_ROAD_CLASS_MASK
    } else {
        class_mask.unwrap_or(u32::MAX)
    }
}

fn infer_cloud_export_format(out: &Path) -> SurveyExportFormat {
    if out
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("las"))
    {
        SurveyExportFormat::Las
    } else {
        SurveyExportFormat::Laz
    }
}

#[derive(Args)]
pub(crate) struct ClassifyGroundArgs {
    /// Input .las or .laz point cloud
    pub(crate) cloud: PathBuf,
    /// Output classified .laz or .las path
    #[arg(short, long)]
    pub(crate) out: PathBuf,
    /// Cloth grid spacing in cloud linear units (0.1..=50.0)
    #[arg(long, default_value_t = 1.0)]
    pub(crate) cloth_res: f64,
    /// Cloth rigidness: 1 (steep), 2 (relief), 3 (flat)
    #[arg(long, default_value_t = 2)]
    pub(crate) rigidness: u8,
    /// Vertical distance threshold above cloth to classify as Ground (2)
    #[arg(long, default_value_t = 0.5)]
    pub(crate) threshold: f64,
    /// Maximum physics iterations (1..=2000)
    #[arg(long, default_value_t = 500)]
    pub(crate) max_iter: usize,
    /// ASPRS class assigned to non-ground points (default 1 = Unclassified)
    #[arg(long, default_value_t = 1)]
    pub(crate) non_ground_class: u8,
    /// Preserve existing non-ground classifications (> 2)
    #[arg(long)]
    pub(crate) preserve_existing_non_ground: bool,
    /// Disable slope-smoothing post-pass
    #[arg(long)]
    pub(crate) no_slope_smooth: bool,
}

pub(crate) fn run_classify_ground_cmd(
    args: ClassifyGroundArgs,
) -> Result<(), Box<dyn std::error::Error>> {
    let fmt = infer_cloud_export_format(&args.out);
    let out_path = validate_export_path(&args.out, fmt)?;
    let mut cloud = PointCloud::from_las_path(&args.cloud)?;
    let params = CsfParams {
        cloth_resolution: args.cloth_res,
        rigidness: args.rigidness,
        class_threshold: args.threshold,
        max_iterations: args.max_iter,
        slope_smooth: !args.no_slope_smooth,
        non_ground_class: args.non_ground_class,
        preserve_existing_non_ground: args.preserve_existing_non_ground,
        class_mask: u32::MAX,
    };
    let result = classify_ground_csf_no_deltas(&mut cloud, &params, None)?;
    let exported = export_cloud_las_laz(&cloud, &out_path, u32::MAX, None)?;
    let receipt_path = receipt_path_for_export(&out_path);
    let meta = ExportReceiptMeta {
        format: Some(fmt),
        exported_point_count: Some(exported),
        export_scope: Some("csf_ground_classified".into()),
        ..Default::default()
    };
    let receipt = write_export_receipt_with_meta(
        &cloud,
        &out_path,
        &QaQueue::default(),
        &receipt_path,
        &meta,
    )?;
    let out = json!({
        "out": out_path.display().to_string(),
        "receipt": receipt_path.display().to_string(),
        "output_sha256": receipt.output_sha256,
        "exported_points": exported,
        "result": result,
    });
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

#[derive(Args)]
pub(crate) struct AlignArgs {
    /// Input .las or .laz point cloud
    pub(crate) cloud: PathBuf,
    /// Output aligned .laz or .las path
    #[arg(short, long)]
    pub(crate) out: PathBuf,
    /// Manual vertical datum shift ΔZ added to world elevation
    #[arg(long, conflicts_with_all = ["gcp", "correspondences", "reference"])]
    pub(crate) dz: Option<f64>,
    /// GCP check-shot CSV whose -mean_dz bias is applied automatically
    #[arg(long, conflicts_with_all = ["dz", "correspondences", "reference"])]
    pub(crate) gcp: Option<PathBuf>,
    /// GCP coordinate order (auto|pnezd|penzd)
    #[arg(long, default_value = "auto")]
    pub(crate) order: String,
    /// GCP horizontal search radius
    #[arg(long, default_value_t = DEFAULT_GCP_SEARCH_RADIUS)]
    pub(crate) radius: f64,
    /// GCP tolerance threshold
    #[arg(long, default_value_t = DEFAULT_GCP_TOLERANCE)]
    pub(crate) tolerance: f64,
    /// Restrict GCP Z sampling to ASPRS Ground (2) and Road Surface (11)
    #[arg(long, conflicts_with = "class_mask")]
    pub(crate) ground_only: bool,
    /// 32-bit ASPRS class bitmask for GCP Z sampling (default: all classes)
    #[arg(long)]
    pub(crate) class_mask: Option<u32>,
    /// 3D control correspondences CSV (id,sx,sy,sz,tx,ty,tz) for Helmert/rigid registration
    #[arg(long, conflicts_with_all = ["dz", "gcp", "reference"])]
    pub(crate) correspondences: Option<PathBuf>,
    /// Solve 7-parameter Helmert similarity (allow uniform scale) with --correspondences
    #[arg(long)]
    pub(crate) scale: bool,
    /// Reference .las or .laz cloud for voxelized point-to-plane ICP fine alignment
    #[arg(long, conflicts_with_all = ["dz", "gcp", "correspondences"])]
    pub(crate) reference: Option<PathBuf>,
    /// ICP voxel downsample size
    #[arg(long, default_value_t = 0.25)]
    pub(crate) voxel_size: f64,
    /// ICP max correspondence distance
    #[arg(long, default_value_t = 1.0)]
    pub(crate) max_dist: f64,
    /// ICP max iterations
    #[arg(long, default_value_t = 30)]
    pub(crate) max_iter: usize,
}

pub(crate) fn run_align_cmd(args: AlignArgs) -> Result<(), Box<dyn std::error::Error>> {
    let fmt = infer_cloud_export_format(&args.out);
    let out_path = validate_export_path(&args.out, fmt)?;
    let mut cloud = PointCloud::from_las_path(&args.cloud)?;
    let mut gcp_summary = None;

    let report = if let Some(dz) = args.dz {
        apply_vertical_bias_to_cloud(&mut cloud, dz, None, args.radius, u32::MAX, args.tolerance)?
    } else if let Some(gcp_path) = &args.gcp {
        let order = GcpCoordOrder::parse_loose(&args.order)?;
        let gcps = parse_gcp_csv(gcp_path, order)?;
        let class_mask = gcp_align_class_mask(args.ground_only, args.class_mask);
        let initial =
            evaluate_gcps_with_tolerance(&cloud, &gcps, args.radius, class_mask, args.tolerance);
        if initial.summary.matched == 0 {
            return Err("No matched GCP check-shots found within search radius".into());
        }
        let corr = -initial.summary.mean_dz;
        let rep = apply_vertical_bias_to_cloud(
            &mut cloud,
            corr,
            Some(&gcps),
            args.radius,
            class_mask,
            args.tolerance,
        )?;
        let mut after =
            evaluate_gcps_with_tolerance(&cloud, &gcps, args.radius, class_mask, args.tolerance);
        after.set_source(
            Some(gcp_path.display().to_string()),
            sha256_file(gcp_path).ok(),
            order,
        );
        gcp_summary = Some(after.summary);
        rep
    } else if let Some(csv) = &args.correspondences {
        let pairs = parse_correspondences_csv(csv)?;
        let sha = sha256_file(csv).ok();
        align_cloud_helmert(
            &mut cloud,
            &pairs,
            args.scale,
            Some(csv.display().to_string()),
            sha,
        )?
    } else if let Some(ref_path) = &args.reference {
        let reference = PointCloud::from_las_path(ref_path)?;
        let params = IcpParams {
            voxel_size: args.voxel_size,
            max_correspondence_dist: args.max_dist,
            max_iterations: args.max_iter,
            ..Default::default()
        };
        align_icp_point_to_plane(
            &mut cloud,
            &reference,
            &params,
            Some(ref_path.display().to_string()),
        )?
    } else {
        return Err("Provide one of --dz, --gcp, --correspondences, or --reference".into());
    };

    let exported = export_cloud_las_laz(&cloud, &out_path, u32::MAX, None)?;
    let receipt_path = receipt_path_for_export(&out_path);
    let meta = ExportReceiptMeta {
        format: Some(fmt),
        exported_point_count: Some(exported),
        export_scope: Some(format!("aligned_{}", report.provenance.method)),
        gcp_summary,
        registration: Some(report.provenance.clone()),
        ..Default::default()
    };
    let receipt = write_export_receipt_with_meta(
        &cloud,
        &out_path,
        &QaQueue::default(),
        &receipt_path,
        &meta,
    )?;
    let out: Value = json!({
        "out": out_path.display().to_string(),
        "receipt": receipt_path.display().to_string(),
        "output_sha256": receipt.output_sha256,
        "exported_points": exported,
        "report": report,
    });
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}
