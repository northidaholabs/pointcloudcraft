//! Headless CLI handlers for `pcc diff --mesh` and `pcc export-bcf` (v1.4 PR 2).

use clap::Args;
use pcc_core::{
    attach_mesh_diff_scalar_fields, bcf_topics_from_mesh_diff, bcf_topics_from_qa_queue,
    compute_cloud_to_mesh_diff, export_bcfzip, export_cloud_ascii_with_scalars,
    export_cloud_las_laz_with_scalars, export_cloud_ply_with_scalars, load_reference_mesh,
    receipt_path_for_export, sha256_file, write_file_atomic, BcfExportSummary, BcfVersion,
    MeshDiffParams, MeshDiffResult, PointCloud, QaQueue, ScalarColormap, ScalarExportOptions,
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
    run_mesh_diff_core_with_export(req, None, false)
}

pub(crate) fn run_mesh_diff_core_with_export(
    req: &MeshDiffRequest<'_>,
    out_cloud: Option<&Path>,
    bake_rgb: bool,
) -> Result<(MeshDiffResult, Option<BcfExportSummary>, PathBuf), Box<dyn std::error::Error>> {
    let mut cloud = PointCloud::from_las_path(req.cloud_path)?;
    let mesh = load_reference_mesh(req.mesh_path)?;
    let params = MeshDiffParams {
        tolerance: req.tolerance,
        max_distance: req.max_dist,
        max_qa_flags: req.max_topics,
        ..Default::default()
    };
    let res = compute_cloud_to_mesh_diff(&cloud, &mesh, &params)?;

    let mut export_warnings = Vec::new();
    let exported_cloud = if let Some(cp) = out_cloud {
        attach_mesh_diff_scalar_fields(&mut cloud, &res)?;
        let tol = req.tolerance.max(1e-4);
        let opts = ScalarExportOptions {
            bake_rgb: bake_rgb.then(|| {
                (
                    "mesh_diff_signed".to_string(),
                    ScalarColormap::Diverging,
                    -3.0 * tol,
                    3.0 * tol,
                )
            }),
            ..Default::default()
        };
        let ext = cp
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        let report = match ext.as_str() {
            "las" | "laz" => export_cloud_las_laz_with_scalars(&cloud, cp, u32::MAX, None, &opts)?,
            "ply" => export_cloud_ply_with_scalars(&cloud, cp, &opts)?,
            "xyz" | "txt" | "csv" | "asc" => export_cloud_ascii_with_scalars(&cloud, cp, &opts)?,
            other => {
                return Err(format!(
                    "Unsupported mesh diff out_cloud extension '.{other}' (expected .las|.laz|.ply|.xyz|.txt|.csv|.asc)"
                )
                .into());
            }
        };
        export_warnings = report.warnings;
        Some(cp.display().to_string())
    } else {
        None
    };

    let cloud_sha = sha256_file(req.cloud_path).ok();
    let mesh_sha = sha256_file(req.mesh_path).ok();
    let receipt_target = req
        .out_json
        .map(receipt_path_for_export)
        .or_else(|| out_cloud.map(receipt_path_for_export))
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
        "out_cloud": exported_cloud,
        "bake_rgb": bake_rgb,
        "scalar_fields": out_cloud.map(|_| vec!["mesh_diff_signed", "mesh_diff_abs", "mesh_diff_element_idx"]),
        "warnings": export_warnings,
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

#[cfg(test)]
mod tests {
    use super::*;
    use pcc_core::export_cloud_las_laz;

    #[test]
    fn mesh_diff_out_cloud_attaches_scalars_and_opt_in_bake_rgb() {
        let dir = std::env::temp_dir().join(format!("pcc_cli_mesh_diff_sf_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let cloud = PointCloud::demo_corridor();
        let orig_rgba: Vec<[u8; 4]> = cloud.points.iter().map(|p| p.rgba).collect();
        let cloud_path = dir.join("scan.las");
        export_cloud_las_laz(&cloud, &cloud_path, u32::MAX, None).unwrap();

        let b = &cloud.bounds;
        let ox = cloud.origin_world.x;
        let oy = cloud.origin_world.y;
        let oz = cloud.origin_world.z;
        let mesh_path = dir.join("plane.obj");
        std::fs::write(
            &mesh_path,
            format!(
                "o Road\nv {} {} {}\nv {} {} {}\nv {} {} {}\nv {} {} {}\nf 1 2 3 4\n",
                ox + b.min_local[0] as f64 - 5.0,
                oy + b.min_local[1] as f64 - 5.0,
                oz + b.min_local[2] as f64 + 0.2,
                ox + b.max_local[0] as f64 + 5.0,
                oy + b.min_local[1] as f64 - 5.0,
                oz + b.min_local[2] as f64 + 0.2,
                ox + b.max_local[0] as f64 + 5.0,
                oy + b.max_local[1] as f64 + 5.0,
                oz + b.min_local[2] as f64 + 0.2,
                ox + b.min_local[0] as f64 - 5.0,
                oy + b.max_local[1] as f64 + 5.0,
                oz + b.min_local[2] as f64 + 0.2,
            ),
        )
        .unwrap();

        let out_non_mut = dir.join("out_non_mut.las");
        run_mesh_diff_core_with_export(
            &MeshDiffRequest {
                cloud_path: &cloud_path,
                mesh_path: &mesh_path,
                tolerance: 0.05,
                max_dist: 50.0,
                bcf_out: None,
                bcf_version: BcfVersion::V2_1,
                out_json: None,
                author: "test",
                max_topics: 10,
            },
            Some(&out_non_mut),
            false,
        )
        .unwrap();
        let reloaded = PointCloud::from_las_path(&out_non_mut).unwrap();
        assert!(reloaded.scalar_fields.contains_key("mesh_diff_signed"));
        assert!(reloaded.scalar_fields.contains_key("mesh_diff_abs"));
        assert!(reloaded.scalar_fields.contains_key("mesh_diff_element_idx"));
        let non_mut_rgba: Vec<[u8; 4]> = reloaded.points.iter().map(|p| p.rgba).collect();
        assert_eq!(non_mut_rgba, orig_rgba);

        let out_baked = dir.join("out_baked.las");
        run_mesh_diff_core_with_export(
            &MeshDiffRequest {
                cloud_path: &cloud_path,
                mesh_path: &mesh_path,
                tolerance: 0.05,
                max_dist: 50.0,
                bcf_out: None,
                bcf_version: BcfVersion::V2_1,
                out_json: None,
                author: "test",
                max_topics: 10,
            },
            Some(&out_baked),
            true,
        )
        .unwrap();
        let baked = PointCloud::from_las_path(&out_baked).unwrap();
        assert!(baked.scalar_fields.contains_key("mesh_diff_signed"));
        let baked_rgba: Vec<[u8; 4]> = baked.points.iter().map(|p| p.rgba).collect();
        assert_ne!(baked_rgba, orig_rgba);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
