//! Headless CLI for `pcc subsample`.

use clap::Args;
use pcc_core::{subsample_las_path, SubsampleMethod};
use serde_json::json;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

#[derive(Args)]
pub(crate) struct SubsampleArgs {
    /// Input .las/.laz/.ply/.tzf/.e57 point cloud
    pub(crate) cloud: PathBuf,
    /// Output .laz or .las path (must differ from the source)
    #[arg(short, long)]
    pub(crate) out: PathBuf,
    /// Method: random, random_percent, spatial, or voxel
    #[arg(long, default_value = "random")]
    pub(crate) method: String,
    /// Target point count for random subsampling
    #[arg(long)]
    pub(crate) count: Option<usize>,
    /// Target percent of points for random_percent (0 < percent <= 100)
    #[arg(long)]
    pub(crate) percent: Option<f64>,
    /// Minimum point spacing in cloud units for spatial subsampling
    #[arg(long)]
    pub(crate) min_distance: Option<f64>,
    /// Voxel edge length in cloud units for voxel subsampling
    #[arg(long)]
    pub(crate) voxel_size: Option<f64>,
    /// Deterministic seed for random methods
    #[arg(long, default_value_t = pcc_core::DEFAULT_SUBSAMPLE_SEED)]
    pub(crate) seed: u64,
}

pub(crate) fn parse_method(
    method: &str,
    count: Option<usize>,
    percent: Option<f64>,
    min_distance: Option<f64>,
    voxel_size: Option<f64>,
    seed: Option<u64>,
) -> Result<SubsampleMethod, String> {
    SubsampleMethod::parse(method, count, percent, min_distance, voxel_size, seed)
        .and_then(|m| m.validate())
        .map_err(|e| e.to_string())
}

pub(crate) fn run_subsample_cmd(args: SubsampleArgs) -> Result<(), Box<dyn std::error::Error>> {
    let method = parse_method(
        &args.method,
        args.count,
        args.percent,
        args.min_distance,
        args.voxel_size,
        Some(args.seed),
    )?;
    let cancel = AtomicBool::new(false);
    let result = subsample_las_path(&args.cloud, &args.out, method, &cancel)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "ok": true,
            "method": result.stats.method,
            "input_count": result.stats.input_count,
            "output_count": result.stats.output_count,
            "out": result.out_path,
            "receipt_path": result.receipt_path,
            "output_sha256": result.output_sha256,
            "streamed": result.streamed,
            "source_unchanged": true,
        }))?
    );
    Ok(())
}
