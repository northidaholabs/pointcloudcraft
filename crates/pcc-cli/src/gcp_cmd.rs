use clap::Args;
use pcc_core::{
    evaluate_gcps_with_tolerance, parse_gcp_csv, validate_gcp_params, write_gcp_report_csv,
    write_gcp_report_json, GcpCoordOrder, PointCloud, DEFAULT_GCP_SEARCH_RADIUS,
    DEFAULT_GCP_TOLERANCE,
};
use serde_json::{json, Value};
use std::path::PathBuf;

#[derive(Args)]
pub(crate) struct GcpCheckArgs {
    /// Input .las or .laz point cloud file
    pub(crate) cloud: PathBuf,
    /// Input GCP / check-shot CSV file (.csv or .txt)
    #[arg(long)]
    pub(crate) gcp: PathBuf,
    /// Coordinate column order: auto (default), pnezd, or penzd
    #[arg(long, default_value = "auto")]
    pub(crate) order: String,
    /// Horizontal XY search radius around each check-shot (cloud units)
    #[arg(long, default_value_t = DEFAULT_GCP_SEARCH_RADIUS)]
    pub(crate) radius: f64,
    /// Vertical tolerance threshold for pass/amber/fail pin coloring
    #[arg(long, default_value_t = DEFAULT_GCP_TOLERANCE)]
    pub(crate) tolerance: f64,
    /// Optional destination path for residual CSV report
    #[arg(long)]
    pub(crate) out_csv: Option<PathBuf>,
    /// Optional destination path for residual JSON report
    #[arg(long)]
    pub(crate) out_json: Option<PathBuf>,
}

pub(crate) fn run_gcp_check_cmd(args: GcpCheckArgs) -> Result<(), Box<dyn std::error::Error>> {
    let order = GcpCoordOrder::parse_loose(&args.order)?;
    validate_gcp_params(args.radius, args.tolerance)?;
    let gcps = parse_gcp_csv(&args.gcp, order)?;
    let cloud = PointCloud::from_las_path(&args.cloud)?;
    let mut report =
        evaluate_gcps_with_tolerance(&cloud, &gcps, args.radius, u32::MAX, args.tolerance);
    report.source_csv = Some(args.gcp.display().to_string());
    report.order = order;

    let saved_csv = match &args.out_csv {
        Some(path) => Some(write_gcp_report_csv(&report, path)?),
        None => None,
    };
    let saved_json = match &args.out_json {
        Some(path) => Some(write_gcp_report_json(&report, path)?),
        None => None,
    };

    let mut out = serde_json::to_value(&report)?;
    if let Some(obj) = out.as_object_mut() {
        obj.insert(
            "out_csv".into(),
            saved_csv
                .map(|p| json!(p.display().to_string()))
                .unwrap_or(Value::Null),
        );
        obj.insert(
            "out_json".into(),
            saved_json
                .map(|p| json!(p.display().to_string()))
                .unwrap_or(Value::Null),
        );
    }
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

pub(crate) fn mcp_input_schema() -> Value {
    json!({
        "type": "object",
        "required": ["path"],
        "properties": {
            "path": { "type": "string", "description": "Path to GCP / check-shot .csv or .txt file" },
            "order": { "type": "string", "enum": ["auto", "pnezd", "penzd"], "description": "Coordinate column order (default auto)" },
            "search_radius": { "type": "number", "minimum": 0.05, "maximum": 25.0, "description": "XY search radius around each check-shot (0.05..=25.0, default 0.5)" },
            "tolerance": { "type": "number", "description": "Vertical residual tolerance threshold (default 0.05)" }
        }
    })
}
