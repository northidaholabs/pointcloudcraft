//! Headless CLI handlers for `pcc diff --mesh` and `pcc export-bcf` (v1.4 PR 2).

use clap::Args;
use pcc_core::{
    bcf_topics_from_mesh_diff, bcf_topics_from_qa_queue, compute_cloud_to_mesh_diff, export_bcfzip,
    load_reference_mesh, receipt_path_for_export, sha256_file, write_file_atomic, BcfExportSummary,
    BcfVersion, MeshDiffParams, MeshDiffResult, PointCloud, QaQueue,
};
use serde_json::json;
use std::path::{Path, PathBuf};

#[derive(Args, Debug, Clone)]
pub(crate) struct ExportBcfArgs {
    /// Destination BCF archive path (.bcfzip)
    #[arg(short, long)]
    pub out: PathBuf,
    /// Input point cloud (.las/.laz/.e57/.xyz) for Cloud-to-Mesh BCF export
    #[arg(long)]
    pub cloud: Option<PathBuf>,
    /// Input 3D reference mesh (.obj/.glb/.gltf/.ifc) for Cloud-to-Mesh BCF export
    #[arg(long)]
    pub mesh: Option<PathBuf>,
    /// Input qa_flags.json when exporting QA issues without a reference mesh
    #[arg(long)]
    pub qa_flags: Option<PathBuf>,
    /// BCF schema version: 2.1 (default) or 3.0
    #[arg(long, default_value = "2.1")]
    pub version: String,
    /// Deviation tolerance band in meters
    #[arg(long, default_value_t = 0.05)]
    pub tolerance: f64,
    /// Maximum matching distance in meters
    #[arg(long, default_value_t = 5.0)]
    pub max_dist: f64,
    /// Maximum BCF topics emitted
    #[arg(long, default_value_t = 50)]
    pub max_topics: usize,
    /// Author written into markup.bcf CreationAuthor
    #[arg(long, default_value = "PointCloudCraft")]
    pub author: String,
}

pub(crate) struct MeshDiffRequest<'a> {
    pub cloud_path: &'a Path,
    pub mesh_path: &'a Path,
    pub tolerance: f64,
    pub max_dist: f64,
    pub bcf_out: Option<&'a Path>,
    pub bcf_version: BcfVersion,
    pub out_json: Option<&'a Path>,
    pub author: &'a str,
    pub max_topics: usize,
}

pub(crate) fn run_mesh_diff_core(
    req: &MeshDiffRequest<'_>,
) -> Result<(MeshDiffResult, Option<BcfExportSummary>, PathBuf), Box<dyn std::error::Error>> {
    let cloud = PointCloud::from_las_path(req.cloud_path)?;
    let mesh = load_reference_mesh(req.mesh_path)?;
    let params = MeshDiffParams {
        tolerance: req.tolerance,
        max_distance: req.max_dist,
        max_qa_flags: req.max_topics,
        ..Default::default()
    };
    let res = compute_cloud_to_mesh_diff(&cloud, &mesh, &params)?;

    let cloud_sha = sha256_file(req.cloud_path).ok();
    let mesh_sha = sha256_file(req.mesh_path).ok();
    let receipt_target = req
        .out_json
        .map(receipt_path_for_export)
        .or_else(|| req.bcf_out.map(receipt_path_for_export))
        .unwrap_or_else(|| req.mesh_path.with_extension("mesh_diff.receipt.json"));

    let bcf_summary = if let Some(bp) = req.bcf_out {
        let topics =
            bcf_topics_from_mesh_diff(&res, cloud_sha.as_deref(), req.author, req.max_topics);
        Some(export_bcfzip(bp, &topics, req.bcf_version)?)
    } else {
        None
    };

    let receipt = json!({
        "schema": "pcc.mesh_diff_receipt.v1",
        "cloud_path": req.cloud_path.display().to_string(),
        "cloud_sha256": cloud_sha,
        "mesh_path": req.mesh_path.display().to_string(),
        "mesh_sha256": mesh_sha,
        "mesh_format": res.summary.mesh_format,
        "summary": res.summary,
        "qa_flag_count": res.qa_flags.len(),
        "bcf": bcf_summary,
    });
    let receipt_bytes = serde_json::to_vec_pretty(&receipt)?;
    write_file_atomic(&receipt_target, &receipt_bytes)?;
    if let Some(jp) = req.out_json {
        write_file_atomic(jp, &receipt_bytes)?;
    }

    Ok((res, bcf_summary, receipt_target))
}

pub(crate) fn run_export_bcf_core(
    args: &ExportBcfArgs,
) -> Result<(BcfExportSummary, PathBuf), Box<dyn std::error::Error>> {
    let ver = BcfVersion::parse_loose(&args.version);
    if let (Some(cp), Some(mp)) = (args.cloud.as_deref(), args.mesh.as_deref()) {
        let (_diff, bcf_opt, receipt_path) = run_mesh_diff_core(&MeshDiffRequest {
            cloud_path: cp,
            mesh_path: mp,
            tolerance: args.tolerance,
            max_dist: args.max_dist,
            bcf_out: Some(&args.out),
            bcf_version: ver,
            out_json: None,
            author: &args.author,
            max_topics: args.max_topics,
        })?;
        let summary = bcf_opt.ok_or("BCF export produced no archive")?;
        return Ok((summary, receipt_path));
    }
    if let Some(qp) = args.qa_flags.as_deref() {
        let (origin, qa_sha) = match args.cloud.as_deref() {
            Some(cp) => {
                let c = PointCloud::from_las_path(cp)?;
                (c.origin_world, sha256_file(cp).ok())
            }
            None => (Default::default(), sha256_file(qp).ok()),
        };
        let qa = QaQueue::from_corridor_qa_json(qp, origin)?;
        let topics = bcf_topics_from_qa_queue(&qa, origin, qa_sha.as_deref(), &args.author);
        let summary = export_bcfzip(&args.out, &topics, ver)?;
        let receipt_path = receipt_path_for_export(&args.out);
        let receipt = json!({
            "schema": "pcc.bcf_receipt.v1",
            "qa_flags_path": qp.display().to_string(),
            "source_sha256": qa_sha,
            "bcf": summary,
        });
        write_file_atomic(&receipt_path, &serde_json::to_vec_pretty(&receipt)?)?;
        return Ok((summary, receipt_path));
    }
    Err("pcc export-bcf requires either (--cloud + --mesh) or --qa-flags".into())
}

pub(crate) fn run_export_bcf_cmd(args: ExportBcfArgs) -> Result<(), Box<dyn std::error::Error>> {
    let (summary, receipt_path) = run_export_bcf_core(&args)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "bcf": summary,
            "receipt_path": receipt_path.display().to_string(),
        }))?
    );
    Ok(())
}
