//! CLI subcommands for streaming LAS/LAZ merge (`pcc merge`) and 4×4 affine transforms (`pcc transform`).

use clap::Args;
use pcc_core::{
    parse_matrix4x4_file, parse_matrix4x4_str, stream_merge_las_files, transform_cloud,
    write_transform_matrix4x4, write_transformed_las_laz, PointCloud, StreamMergeOptions,
    TransformOptions,
};
use serde_json::json;
use std::path::PathBuf;

#[derive(Args)]
pub(crate) struct MergeArgs {
    /// Input .las/.laz files to stream-merge (at least 2)
    #[arg(required = true)]
    pub files: Vec<PathBuf>,
    /// Output .las/.laz file path
    #[arg(short, long)]
    pub out: PathBuf,
    /// Allow merging inputs with differing CRS or linear units (recorded in receipt.json)
    #[arg(long)]
    pub allow_mixed_crs: bool,
    /// Allow widening output LAS scale beyond 0.001 m (1 mm) for continental spans
    #[arg(long)]
    pub allow_coarse_scale: bool,
}

#[derive(Args)]
pub(crate) struct TransformArgs {
    /// Input point cloud file (.las/.laz/.ply/.e57/.tzf/.xyz)
    pub cloud: PathBuf,
    /// Output transformed .las/.laz file path
    #[arg(short, long)]
    pub out: PathBuf,
    /// Path to plain-text row-major 4x4 affine matrix file
    #[arg(long, conflicts_with = "matrix")]
    pub matrix_file: Option<PathBuf>,
    /// Inline row-major 4x4 affine matrix (16 numbers separated by whitespace/commas)
    #[arg(long, conflicts_with = "matrix_file")]
    pub matrix: Option<String>,
    /// Allow transformed half-extent > 8,192 m (records worst-case f32 error bound)
    #[arg(long)]
    pub allow_coarse_origin: bool,
    /// Optional path to export the validated 4x4 matrix text file
    #[arg(long)]
    pub export_matrix: Option<PathBuf>,
}

pub(crate) fn run_merge_cmd(args: MergeArgs) -> Result<(), Box<dyn std::error::Error>> {
    let opts = StreamMergeOptions {
        allow_mixed_crs: args.allow_mixed_crs,
        allow_coarse_scale: args.allow_coarse_scale,
    };
    let report = stream_merge_las_files(&args.files, &args.out, opts)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

pub(crate) fn run_transform_cmd(args: TransformArgs) -> Result<(), Box<dyn std::error::Error>> {
    let matrix = match (args.matrix_file.as_deref(), args.matrix.as_deref()) {
        (Some(p), None) => parse_matrix4x4_file(p)?,
        (None, Some(s)) => parse_matrix4x4_str(s)?,
        _ => return Err("Provide exactly one of --matrix-file or --matrix".into()),
    };
    let cloud = PointCloud::from_las_path(&args.cloud)?;
    let (transformed, result) = transform_cloud(
        &cloud,
        &matrix,
        TransformOptions {
            allow_coarse_origin: args.allow_coarse_origin,
        },
    )?;
    if let Some(export_m) = args.export_matrix.as_deref() {
        write_transform_matrix4x4(export_m, &matrix)?;
    }
    let (receipt_path, output_sha256) =
        write_transformed_las_laz(&transformed, &result, &args.out)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "out_path": args.out,
            "receipt_path": receipt_path,
            "output_sha256": output_sha256,
            "transform": result,
        }))?
    );
    Ok(())
}
