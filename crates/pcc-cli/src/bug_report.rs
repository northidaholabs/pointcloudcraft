use clap::Args;
use pcc_core::{
    build_github_issue_url, build_redacted_bug_report, extract_cloud_metadata_from_path,
    hash_receipt_file, send_control_request, submit_bug_report, write_bug_report_file,
    BugCloudMetadata, BugComponent, BugReportInput, BugSeverity, BugSource,
};
use serde_json::{json, Value};
use std::path::PathBuf;

#[derive(Debug, Clone, Args)]
pub(crate) struct ReportBugArgs {
    /// Short redacted bug title (5..140 chars)
    #[arg(long)]
    pub title: String,
    /// Clear redacted description of expected vs. actual behavior (10..4000 chars)
    #[arg(long)]
    pub description: String,
    /// Affected component (cli|mcp|native_extract|viewer|dxf|las_laz|tzf|x9|qa|license|adapt|batch|other)
    #[arg(long, default_value = "other")]
    pub component: String,
    /// Severity level (blocker|high|medium|low)
    #[arg(long, default_value = "medium")]
    pub severity: String,
    /// Reproduction step (repeatable)
    #[arg(long = "repro")]
    pub repro_steps: Vec<String>,
    /// CLI command or MCP tool name that triggered the bug
    #[arg(long)]
    pub command: Option<String>,
    /// Redacted error message or diagnostic snippet
    #[arg(long)]
    pub error: Option<String>,
    /// Reporting agent identifier (e.g. claude-code, antigravity, cursor, grok-cli)
    #[arg(long)]
    pub reporter_agent: Option<String>,
    /// Optional local .las/.laz path to extract strictly non-identifying CRS/count metadata (no filename/coords)
    #[arg(long)]
    pub cloud: Option<PathBuf>,
    /// Optional receipt.json path (only its SHA-256 hash is attached)
    #[arg(long)]
    pub receipt: Option<PathBuf>,
    /// Probe the live PointCloudCraft window for non-identifying CRS/count metadata (ignores errors if closed)
    #[arg(long, default_value_t = false)]
    pub include_live_state: bool,
    /// Optional contact handle/email (omitted unless explicitly supplied)
    #[arg(long)]
    pub contact: Option<String>,
    /// Optional output path or directory for the local redacted JSON bundle
    #[arg(short, long)]
    pub out: Option<PathBuf>,
    /// Explicitly submit the redacted report over HTTPS (default false: air-gap local-only)
    #[arg(long, default_value_t = false)]
    pub submit: bool,
    /// Optional intake endpoint override (defaults to PCC_BUG_REPORT_URL or cad.northidaholabs.com)
    #[arg(long)]
    pub endpoint: Option<String>,
}

fn live_cloud_metadata(port: u16) -> Option<BugCloudMetadata> {
    let state = send_control_request(port, "pcc.state", json!({})).ok()?;
    let crs_label = state
        .get("crs")
        .or_else(|| state.get("crs_label"))
        .and_then(|v| v.as_str())
        .unwrap_or("Unknown")
        .to_string();
    let crs_units = state
        .get("crs_units")
        .or_else(|| state.get("units"))
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();
    let point_count = state
        .get("point_count")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    if point_count == 0 && crs_label == "Unknown" {
        return None;
    }
    Some(BugCloudMetadata {
        crs_label,
        crs_units,
        point_count,
        file_ext: None,
    })
}

fn execute_report_bug(
    args: ReportBugArgs,
    source: BugSource,
    live_port: Option<u16>,
) -> std::result::Result<Value, String> {
    let component = BugComponent::from_str_loose(&args.component).ok_or_else(|| {
        format!(
            "Unknown component '{}' (expected cli|mcp|native_extract|viewer|dxf|las_laz|tzf|x9|qa|license|adapt|batch|other)",
            args.component
        )
    })?;
    let severity = BugSeverity::from_str_loose(&args.severity).ok_or_else(|| {
        format!(
            "Unknown severity '{}' (expected blocker|high|medium|low)",
            args.severity
        )
    })?;

    let cloud_metadata = if let Some(cloud_path) = &args.cloud {
        Some(extract_cloud_metadata_from_path(cloud_path).map_err(|e| e.to_string())?)
    } else if args.include_live_state {
        live_port.and_then(live_cloud_metadata)
    } else {
        None
    };

    let receipt_sha256 = match &args.receipt {
        Some(p) => Some(hash_receipt_file(p).map_err(|e| e.to_string())?),
        None => None,
    };

    let report = build_redacted_bug_report(&BugReportInput {
        source: Some(source),
        reporter_agent: args.reporter_agent,
        severity,
        component,
        title: args.title,
        description: args.description,
        repro_steps: args.repro_steps,
        command_or_tool: args.command,
        error_message: args.error,
        cloud_metadata,
        receipt_sha256,
        contact: args.contact,
        unix_secs: None,
    })
    .map_err(|e| e.to_string())?;

    let local_path =
        write_bug_report_file(&report, args.out.as_deref()).map_err(|e| e.to_string())?;
    let github_issue_url = build_github_issue_url(&report);

    let (submitted, remote, next_step) = if args.submit {
        let receipt =
            submit_bug_report(&report, args.endpoint.as_deref()).map_err(|e| e.to_string())?;
        let canonical = receipt.canonical_bug_id.clone();
        (
            true,
            Some(serde_json::to_value(receipt).map_err(|e| e.to_string())?),
            format!(
                "Submitted redacted report as {}. You can also track or comment via github_issue_url.",
                canonical
            ),
        )
    } else {
        (
            false,
            None,
            format!(
                "Saved locally only (air-gap default) at {}. Re-run with --submit (or submit:true) after human approval, or open github_issue_url.",
                local_path.display()
            ),
        )
    };

    Ok(json!({
        "ok": true,
        "submitted": submitted,
        "bug_id": report.bug_id,
        "fingerprint": report.fingerprint,
        "local_path": local_path.display().to_string(),
        "github_issue_url": github_issue_url,
        "remote": remote,
        "report": report,
        "next_step": next_step,
    }))
}

pub(crate) fn run_report_bug_cmd(args: ReportBugArgs) -> Result<(), Box<dyn std::error::Error>> {
    let port = pcc_core::control_port_from_env();
    let result = execute_report_bug(args, BugSource::ExternalCli, Some(port))?;
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

pub(crate) fn mcp_input_schema() -> Value {
    json!({
        "type": "object",
        "required": ["title", "description"],
        "properties": {
            "title": { "type": "string", "description": "Short redacted bug title (5..140 chars)" },
            "description": { "type": "string", "description": "Redacted expected vs. actual behavior (10..4000 chars)" },
            "component": {
                "type": "string",
                "enum": ["cli", "mcp", "native_extract", "viewer", "dxf", "las_laz", "tzf", "x9", "qa", "license", "adapt", "batch", "other"],
                "description": "Affected subsystem (default: other)"
            },
            "severity": {
                "type": "string",
                "enum": ["blocker", "high", "medium", "low"],
                "description": "Impact severity (default: medium)"
            },
            "repro_steps": {
                "type": "array",
                "items": { "type": "string" },
                "description": "Up to 20 redacted reproduction steps"
            },
            "command_or_tool": { "type": "string", "description": "CLI command or MCP tool that failed" },
            "error_message": { "type": "string", "description": "Redacted error output or snippet" },
            "reporter_agent": { "type": "string", "description": "Agent name (e.g. claude-code, antigravity, cursor)" },
            "cloud_path": { "type": "string", "description": "Optional local .las/.laz path for non-identifying CRS/count metadata only" },
            "receipt_path": { "type": "string", "description": "Optional receipt.json path (only SHA-256 hash is attached)" },
            "include_live_state": { "type": "boolean", "description": "Probe live window for non-identifying CRS/count metadata (default false)" },
            "contact": { "type": "string", "description": "Optional contact email/handle (omitted by default)" },
            "out": { "type": "string", "description": "Optional local JSON output path or directory" },
            "submit": { "type": "boolean", "description": "Opt-in HTTPS submission to cad.northidaholabs.com/api/corridor/bugs (default false: local-only)" },
            "endpoint": { "type": "string", "description": "Optional override intake URL (HTTPS or loopback HTTP)" }
        }
    })
}

fn opt_non_empty_string(
    args_val: &Value,
    key: &str,
) -> std::result::Result<Option<String>, String> {
    match args_val.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => {
            let t = s.trim();
            if t.is_empty() {
                Ok(None)
            } else {
                Ok(Some(t.to_string()))
            }
        }
        Some(_) => Err(format!("Invalid params: '{}' must be a string", key)),
    }
}

fn opt_bool(args_val: &Value, key: &str) -> std::result::Result<bool, String> {
    match args_val.get(key) {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(format!("Invalid params: '{}' must be a boolean", key)),
    }
}

pub(crate) fn run_mcp_report_bug(
    args_val: &Value,
    port: u16,
) -> std::result::Result<Value, String> {
    let title = opt_non_empty_string(args_val, "title")?
        .ok_or_else(|| "Invalid params: 'title' is required".to_string())?;
    let description = opt_non_empty_string(args_val, "description")?
        .ok_or_else(|| "Invalid params: 'description' is required".to_string())?;
    let component = opt_non_empty_string(args_val, "component")?.unwrap_or_else(|| "other".into());
    let severity = opt_non_empty_string(args_val, "severity")?.unwrap_or_else(|| "medium".into());
    let repro_steps = match args_val.get("repro_steps") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) => {
            let mut steps = Vec::with_capacity(items.len());
            for item in items {
                let s = item.as_str().ok_or_else(|| {
                    "Invalid params: 'repro_steps' entries must be strings".to_string()
                })?;
                steps.push(s.to_string());
            }
            steps
        }
        Some(_) => return Err("Invalid params: 'repro_steps' must be an array of strings".into()),
    };
    let command = opt_non_empty_string(args_val, "command_or_tool")?;
    let error = opt_non_empty_string(args_val, "error_message")?;
    let reporter_agent = opt_non_empty_string(args_val, "reporter_agent")?;
    let cloud = opt_non_empty_string(args_val, "cloud_path")?.map(PathBuf::from);
    let receipt = opt_non_empty_string(args_val, "receipt_path")?.map(PathBuf::from);
    let include_live_state = opt_bool(args_val, "include_live_state")?;
    let contact = opt_non_empty_string(args_val, "contact")?;
    let out = opt_non_empty_string(args_val, "out")?.map(PathBuf::from);
    let submit = opt_bool(args_val, "submit")?;
    let endpoint = opt_non_empty_string(args_val, "endpoint")?;

    execute_report_bug(
        ReportBugArgs {
            title,
            description,
            component,
            severity,
            repro_steps,
            command,
            error,
            reporter_agent,
            cloud,
            receipt,
            include_live_state,
            contact,
            out,
            submit,
            endpoint,
        },
        BugSource::ExternalMcp,
        Some(port),
    )
}
