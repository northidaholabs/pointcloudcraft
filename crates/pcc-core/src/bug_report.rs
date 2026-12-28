pub use crate::bug_redact::redact_sensitive_text;
use crate::nilabs::is_loopback_url;
use crate::{
    discover_license_path, discover_native_model_dir, PccError, PointCloud, Result,
    FEATURE_SPEC_HASH,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Canonical wire schema version shared across `pcc-core`, `corridor_lambda`, and `agent-bus`.
pub const BUG_REPORT_SCHEMA_V1: &str = "pcc.bug_report.v1";
/// Default hosted intake endpoint (explicit opt-in only via `--submit` / `submit: true`).
pub const DEFAULT_BUG_REPORT_URL: &str = "https://cad.northidaholabs.com/api/corridor/bugs";
/// Optional override environment variable for bug report submission endpoint.
pub const ENV_BUG_REPORT_URL: &str = "PCC_BUG_REPORT_URL";
/// Canonical GitHub new-issue URL for fallback / human review.
pub const GITHUB_NEW_ISSUE_URL: &str =
    "https://github.com/northidaholabs/pointcloudcraft/issues/new";
/// Hard serialized UTF-8 JSON ceiling (safely under the 32 KiB intake body cap).
pub const MAX_SERIALIZED_REPORT_BYTES: usize = 28_672;

const MAX_TITLE_CHARS: usize = 140;
const MIN_TITLE_CHARS: usize = 5;
const MAX_DESCRIPTION_CHARS: usize = 4_000;
const MIN_DESCRIPTION_CHARS: usize = 10;
const MAX_REPRO_STEPS: usize = 20;
const MAX_REPRO_STEP_CHARS: usize = 400;
const MAX_COMMAND_CHARS: usize = 128;
const MAX_ERROR_CHARS: usize = 2_000;
const MAX_REPORTER_CHARS: usize = 64;
const MAX_CONTACT_CHARS: usize = 120;
const MAX_GITHUB_URL_CHARS: usize = 2_000;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BugSeverity {
    Blocker,
    High,
    #[default]
    Medium,
    Low,
}

impl BugSeverity {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Blocker => "blocker",
            Self::High => "high",
            Self::Medium => "medium",
            Self::Low => "low",
        }
    }

    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "blocker" | "critical" | "p0" => Some(Self::Blocker),
            "high" | "major" | "p1" => Some(Self::High),
            "medium" | "med" | "normal" | "p2" => Some(Self::Medium),
            "low" | "minor" | "p3" => Some(Self::Low),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BugComponent {
    Cli,
    Mcp,
    NativeExtract,
    Viewer,
    Dxf,
    LasLaz,
    Tzf,
    X9,
    Qa,
    License,
    Adapt,
    Batch,
    #[default]
    Other,
}

impl BugComponent {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cli => "cli",
            Self::Mcp => "mcp",
            Self::NativeExtract => "native_extract",
            Self::Viewer => "viewer",
            Self::Dxf => "dxf",
            Self::LasLaz => "las_laz",
            Self::Tzf => "tzf",
            Self::X9 => "x9",
            Self::Qa => "qa",
            Self::License => "license",
            Self::Adapt => "adapt",
            Self::Batch => "batch",
            Self::Other => "other",
        }
    }

    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cli" | "pcc-cli" => Some(Self::Cli),
            "mcp" | "stdio-mcp" => Some(Self::Mcp),
            "native_extract" | "native-extract" | "native" | "onnx" => Some(Self::NativeExtract),
            "viewer" | "ui" | "render" | "pcc-ui" | "pcc-render" => Some(Self::Viewer),
            "dxf" | "cad" => Some(Self::Dxf),
            "las_laz" | "las-laz" | "las" | "laz" | "copc" | "ply" => Some(Self::LasLaz),
            "tzf" | "trimble-tzf" => Some(Self::Tzf),
            "x9" | "x9-bridge" | "scanner" => Some(Self::X9),
            "qa" | "punchcard" | "receipt" => Some(Self::Qa),
            "license" | "nilm" => Some(Self::License),
            "adapt" | "adapter" => Some(Self::Adapt),
            "batch" | "queue" => Some(Self::Batch),
            "other" | "general" => Some(Self::Other),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BugSource {
    ExternalMcp,
    ExternalCli,
    InternalAgent,
    DesktopUi,
}

impl BugSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ExternalMcp => "external_mcp",
            Self::ExternalCli => "external_cli",
            Self::InternalAgent => "internal_agent",
            Self::DesktopUi => "desktop_ui",
        }
    }

    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "external_mcp" | "external-mcp" | "mcp" => Some(Self::ExternalMcp),
            "external_cli" | "external-cli" | "cli" => Some(Self::ExternalCli),
            "internal_agent" | "internal-agent" | "internal" => Some(Self::InternalAgent),
            "desktop_ui" | "desktop-ui" | "ui" => Some(Self::DesktopUi),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct BugReportInput {
    pub source: Option<BugSource>,
    pub reporter_agent: Option<String>,
    pub severity: BugSeverity,
    pub component: BugComponent,
    pub title: String,
    pub description: String,
    pub repro_steps: Vec<String>,
    pub command_or_tool: Option<String>,
    pub error_message: Option<String>,
    pub cloud_metadata: Option<BugCloudMetadata>,
    pub receipt_sha256: Option<String>,
    pub contact: Option<String>,
    pub unix_secs: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BugEnvironment {
    pub os: String,
    pub arch: String,
    pub pcc_version: String,
    pub feature_spec_hash: String,
    pub native_model_dir_present: bool,
    pub license_present: bool,
}

/// Strictly non-identifying cloud metadata. Never carries filenames, paths, or coordinates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BugCloudMetadata {
    pub crs_label: String,
    pub crs_units: String,
    pub point_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_ext: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BugRedactionSummary {
    pub paths_redacted: bool,
    pub secrets_redacted: bool,
    pub raw_cloud_included: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BugReportPayload {
    pub schema_version: String,
    pub bug_id: String,
    pub fingerprint: String,
    pub created_at: String,
    pub source: BugSource,
    pub reporter_agent: String,
    pub product: String,
    pub app_version: String,
    pub severity: BugSeverity,
    pub component: BugComponent,
    pub title: String,
    pub description: String,
    pub repro_steps: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub command_or_tool: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_message: Option<String>,
    pub environment: BugEnvironment,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cloud_metadata: Option<BugCloudMetadata>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub receipt_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contact: Option<String>,
    pub redaction: BugRedactionSummary,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BugSubmissionReceipt {
    pub ok: bool,
    pub bug_id: String,
    pub canonical_bug_id: String,
    pub fingerprint: String,
    pub status: String,
    #[serde(default)]
    pub deduplicated: bool,
    #[serde(default)]
    pub occurrences: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub github_issue_url: Option<String>,
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    s.chars().take(max_chars).collect()
}

fn normalize_ws_lower(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

/// Deterministic 16-hex fingerprint for grouping duplicate agent bug reports.
pub fn compute_bug_fingerprint(
    component: BugComponent,
    title: &str,
    command_or_tool: Option<&str>,
) -> String {
    let mut hasher = Sha256::new();
    let norm_title = normalize_ws_lower(title);
    let norm_cmd = command_or_tool.map(normalize_ws_lower).unwrap_or_default();
    let key = format!("{}|{}|{}", component.as_str(), norm_title, norm_cmd);
    hasher.update(key.as_bytes());
    let digest = hasher.finalize();
    hex::encode(&digest[..8])
}

/// Howard Hinnant's civil-from-days algorithm (UTC, zero chrono dependency).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = y + i64::from(m <= 2);
    (y, m, d)
}

pub fn format_utc_timestamp(unix_secs: u64) -> String {
    let days = (unix_secs / 86_400) as i64;
    let secs_of_day = unix_secs % 86_400;
    let hour = secs_of_day / 3_600;
    let minute = (secs_of_day % 3_600) / 60;
    let second = secs_of_day % 60;
    let (year, month, day) = civil_from_days(days);
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        year, month, day, hour, minute, second
    )
}

pub fn generate_bug_id(unix_secs: u64, fingerprint: &str) -> String {
    let days = (unix_secs / 86_400) as i64;
    let (year, month, day) = civil_from_days(days);
    let suffix_src = format!("{}:{}:{}", unix_secs, fingerprint, std::process::id());
    let mut hasher = Sha256::new();
    hasher.update(suffix_src.as_bytes());
    let mut rnd = [0u8; 4];
    let digest = hasher.finalize();
    if getrandom::fill(&mut rnd).is_err() {
        rnd.copy_from_slice(&digest[..4]);
    }
    let hex_suffix = hex::encode(rnd);
    format!("pcc-{:04}{:02}{:02}-{}", year, month, day, hex_suffix)
}

fn current_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn collect_environment() -> BugEnvironment {
    let model_dir = discover_native_model_dir(None);
    let license_present = model_dir
        .as_deref()
        .and_then(discover_license_path)
        .is_some();
    BugEnvironment {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        pcc_version: env!("CARGO_PKG_VERSION").to_string(),
        feature_spec_hash: FEATURE_SPEC_HASH.to_string(),
        native_model_dir_present: model_dir.is_some(),
        license_present,
    }
}

/// Extract strictly non-identifying metadata from a point cloud path.
/// Never stores filename stem, full path, or world coordinates.
pub fn extract_cloud_metadata_from_path(path: &Path) -> Result<BugCloudMetadata> {
    let file_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| format!(".{}", e.to_ascii_lowercase()));
    let cloud = PointCloud::from_las_path(path)?;
    Ok(BugCloudMetadata {
        crs_label: cloud.crs.label.clone(),
        crs_units: cloud.crs.units.clone(),
        point_count: cloud.points.len(),
        file_ext,
    })
}

/// Compute lowercase 64-char SHA-256 hex digest of a receipt file.
pub fn hash_receipt_file(path: &Path) -> Result<String> {
    let bytes = std::fs::read(path)?;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    Ok(hex::encode(hasher.finalize()))
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

pub fn build_redacted_bug_report(input: &BugReportInput) -> Result<BugReportPayload> {
    let mut paths_redacted = false;
    let mut secrets_redacted = false;

    let (title_red, p, s) = redact_sensitive_text(input.title.trim());
    paths_redacted |= p;
    secrets_redacted |= s;
    let title = truncate_chars(title_red.trim(), MAX_TITLE_CHARS);
    let title_len = title.chars().count();
    if title_len < MIN_TITLE_CHARS {
        return Err(PccError::InvalidData(format!(
            "Bug report title must be at least {} characters",
            MIN_TITLE_CHARS
        )));
    }

    let (desc_red, p, s) = redact_sensitive_text(input.description.trim());
    paths_redacted |= p;
    secrets_redacted |= s;
    let description = truncate_chars(desc_red.trim(), MAX_DESCRIPTION_CHARS);
    let desc_len = description.chars().count();
    if desc_len < MIN_DESCRIPTION_CHARS {
        return Err(PccError::InvalidData(format!(
            "Bug report description must be at least {} characters",
            MIN_DESCRIPTION_CHARS
        )));
    }

    let mut repro_steps = Vec::new();
    for raw_step in input.repro_steps.iter().take(MAX_REPRO_STEPS) {
        let trimmed = raw_step.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (step_red, p, s) = redact_sensitive_text(trimmed);
        paths_redacted |= p;
        secrets_redacted |= s;
        repro_steps.push(truncate_chars(&step_red, MAX_REPRO_STEP_CHARS));
    }

    let command_or_tool = input.command_or_tool.as_deref().and_then(|raw| {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        let (red, p, s) = redact_sensitive_text(trimmed);
        paths_redacted |= p;
        secrets_redacted |= s;
        Some(truncate_chars(red.trim(), MAX_COMMAND_CHARS))
    });

    let error_message = input.error_message.as_deref().and_then(|raw| {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        let (red, p, s) = redact_sensitive_text(trimmed);
        paths_redacted |= p;
        secrets_redacted |= s;
        Some(truncate_chars(red.trim(), MAX_ERROR_CHARS))
    });

    let reporter_agent = input
        .reporter_agent
        .as_deref()
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(|v| truncate_chars(v, MAX_REPORTER_CHARS))
        .unwrap_or_else(|| "unknown-agent".to_string());

    let receipt_sha256 = match input
        .receipt_sha256
        .as_deref()
        .map(str::trim)
        .filter(|v| !v.is_empty())
    {
        Some(h) if is_valid_sha256_hex(h) => Some(h.to_ascii_lowercase()),
        Some(_) => {
            return Err(PccError::InvalidData(
                "receipt_sha256 must be a 64-character hex SHA-256 digest".into(),
            ));
        }
        None => None,
    };

    let contact = input
        .contact
        .as_deref()
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(|v| truncate_chars(v, MAX_CONTACT_CHARS));

    let cloud_metadata = input.cloud_metadata.as_ref().map(|meta| {
        let (crs_label, p, s) = redact_sensitive_text(&meta.crs_label);
        paths_redacted |= p;
        secrets_redacted |= s;
        BugCloudMetadata {
            crs_label: truncate_chars(&crs_label, 160),
            crs_units: truncate_chars(&meta.crs_units, 32),
            point_count: meta.point_count,
            file_ext: meta.file_ext.as_deref().map(|e| truncate_chars(e, 16)),
        }
    });

    let fingerprint = compute_bug_fingerprint(input.component, &title, command_or_tool.as_deref());
    let unix_secs = input.unix_secs.unwrap_or_else(current_unix_secs);
    let created_at = format_utc_timestamp(unix_secs);
    let bug_id = generate_bug_id(unix_secs, &fingerprint);

    let mut report = BugReportPayload {
        schema_version: BUG_REPORT_SCHEMA_V1.to_string(),
        bug_id,
        fingerprint,
        created_at,
        source: input.source.unwrap_or(BugSource::ExternalCli),
        reporter_agent,
        product: "pointcloudcraft".to_string(),
        app_version: env!("CARGO_PKG_VERSION").to_string(),
        severity: input.severity,
        component: input.component,
        title,
        description,
        repro_steps,
        command_or_tool,
        error_message,
        environment: collect_environment(),
        cloud_metadata,
        receipt_sha256,
        contact,
        redaction: BugRedactionSummary {
            paths_redacted,
            secrets_redacted,
            raw_cloud_included: false,
        },
    };
    enforce_serialized_size_cap(&mut report)?;
    Ok(report)
}

fn shrink_string_in_place(target: &mut String, bytes_to_shed: usize) {
    let cur_chars = target.chars().count();
    let keep = cur_chars.saturating_sub(bytes_to_shed.max(1));
    *target = truncate_chars(target, keep);
}

fn enforce_serialized_size_cap(report: &mut BugReportPayload) -> Result<()> {
    for _ in 0..128 {
        let len = serde_json::to_vec(report)?.len();
        if len <= MAX_SERIALIZED_REPORT_BYTES {
            return Ok(());
        }
        let excess = len - MAX_SERIALIZED_REPORT_BYTES;
        if !report.repro_steps.is_empty() {
            report.repro_steps.pop();
            continue;
        }
        if let Some(err) = &mut report.error_message {
            if err.chars().count() > 64 {
                shrink_string_in_place(err, excess.max(128));
                continue;
            }
            report.error_message = None;
            continue;
        }
        if report.description.chars().count() > MIN_DESCRIPTION_CHARS {
            let max_shed = report
                .description
                .chars()
                .count()
                .saturating_sub(MIN_DESCRIPTION_CHARS);
            shrink_string_in_place(&mut report.description, excess.min(max_shed));
            continue;
        }
        return Err(PccError::InvalidData(format!(
            "Serialized bug report exceeds {} byte limit",
            MAX_SERIALIZED_REPORT_BYTES
        )));
    }
    if serde_json::to_vec(report)?.len() <= MAX_SERIALIZED_REPORT_BYTES {
        Ok(())
    } else {
        Err(PccError::InvalidData(format!(
            "Serialized bug report exceeds {} byte limit",
            MAX_SERIALIZED_REPORT_BYTES
        )))
    }
}

fn percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else if b == b' ' {
            out.push('+');
        } else {
            out.push('%');
            out.push_str(&format!("{:02X}", b));
        }
    }
    out
}

/// Build a bounded prefilled GitHub Issue URL for `agent_bug_report.yml`.
pub fn build_github_issue_url(report: &BugReportPayload) -> String {
    let mut params = vec![
        ("template", "agent_bug_report.yml".to_string()),
        ("title", report.title.clone()),
        ("component", report.component.as_str().to_string()),
        ("severity", report.severity.as_str().to_string()),
        ("app_version", report.app_version.clone()),
        ("bug_id", report.bug_id.clone()),
    ];
    if let Some(cmd) = &report.command_or_tool {
        params.push(("command_or_tool", cmd.clone()));
    }
    let query = params
        .into_iter()
        .map(|(k, v)| format!("{}={}", k, percent_encode(&v)))
        .collect::<Vec<_>>()
        .join("&");
    let url = format!("{}?{}", GITHUB_NEW_ISSUE_URL, query);
    if url.len() <= MAX_GITHUB_URL_CHARS {
        url
    } else {
        truncate_chars(&url, MAX_GITHUB_URL_CHARS)
    }
}

/// Default local directory for storing redacted bug reports offline.
pub fn default_bug_report_dir() -> Result<PathBuf> {
    if let Ok(override_dir) = std::env::var("PCC_BUG_REPORT_DIR") {
        let trimmed = override_dir.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed));
        }
    }

    #[cfg(target_os = "windows")]
    {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
            let trimmed = local_app_data.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed)
                    .join("pointcloudcraft")
                    .join("bug-reports"));
            }
        }
        Err(PccError::InvalidData(
            "LOCALAPPDATA environment variable is not set".into(),
        ))
    }

    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed)
                    .join("Library")
                    .join("Application Support")
                    .join("pointcloudcraft")
                    .join("bug-reports"));
            }
        }
        Err(PccError::InvalidData(
            "HOME environment variable is not set".into(),
        ))
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            let trimmed = xdg.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed)
                    .join("pointcloudcraft")
                    .join("bug-reports"));
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed)
                    .join(".local")
                    .join("share")
                    .join("pointcloudcraft")
                    .join("bug-reports"));
            }
        }
        Err(PccError::InvalidData(
            "Neither XDG_DATA_HOME nor HOME is set".into(),
        ))
    }
}

/// Write a redacted `BugReportPayload` JSON file to `out_path` or the default local dir.
pub fn write_bug_report_file(
    report: &BugReportPayload,
    out_path: Option<&Path>,
) -> Result<PathBuf> {
    let target = match out_path {
        Some(p) if p.is_dir() => p.join(format!("{}.json", report.bug_id)),
        Some(p) => p.to_path_buf(),
        None => default_bug_report_dir()?.join(format!("{}.json", report.bug_id)),
    };
    if let Some(parent) = target.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let json_text = serde_json::to_string_pretty(report)?;
    std::fs::write(&target, format!("{}\n", json_text))?;
    Ok(target)
}

/// Enforce HTTPS for remote intake endpoints, allowing plain HTTP only for loopback testing.
pub fn validate_bug_report_url(raw: &str) -> Result<String> {
    let url = raw.trim().trim_end_matches('/').to_string();
    if url.is_empty() {
        return Err(PccError::InvalidData(
            "Bug report endpoint URL must not be empty".into(),
        ));
    }
    let after_scheme = if let Some(rest) = url.strip_prefix("https://") {
        rest
    } else if let Some(rest) = url.strip_prefix("http://") {
        if !is_loopback_url(&url) {
            return Err(PccError::InvalidData(
                "Plain HTTP bug report URLs are only allowed for loopback hosts (127.0.0.1, localhost, [::1]); use https:// for remote endpoints".into(),
            ));
        }
        rest
    } else {
        return Err(PccError::InvalidData(
            "Bug report URL must start with https:// (or http:// on loopback)".into(),
        ));
    };

    let authority = after_scheme
        .split('/')
        .next()
        .unwrap_or("")
        .split('?')
        .next()
        .unwrap_or("");
    if authority.is_empty() {
        return Err(PccError::InvalidData(
            "Bug report URL is missing a host".into(),
        ));
    }
    if authority.contains('@') {
        return Err(PccError::InvalidData(
            "Bug report URL must not contain embedded credentials".into(),
        ));
    }
    Ok(url)
}

/// Submit a redacted bug report over HTTPS (or loopback HTTP for tests).
pub fn submit_bug_report(
    report: &BugReportPayload,
    endpoint_override: Option<&str>,
) -> Result<BugSubmissionReceipt> {
    let env_url = std::env::var(ENV_BUG_REPORT_URL)
        .ok()
        .filter(|s| !s.trim().is_empty());
    let chosen = endpoint_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or(env_url.as_deref())
        .unwrap_or(DEFAULT_BUG_REPORT_URL);
    let endpoint = validate_bug_report_url(chosen)?;

    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(15)))
        .https_only(!is_loopback_url(&endpoint))
        .max_redirects(0)
        .http_status_as_error(false)
        .build()
        .new_agent();

    let mut resp = agent
        .post(&endpoint)
        .header(
            "User-Agent",
            format!("pointcloudcraft/{}", env!("CARGO_PKG_VERSION")),
        )
        .header("Accept", "application/json")
        .send_json(report)
        .map_err(|e| PccError::InvalidData(format!("Bug report POST failed: {}", e)))?;

    let status_code = resp.status().as_u16();
    let body_text = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| PccError::InvalidData(format!("Failed reading bug report response: {}", e)))?;

    if !(200..300).contains(&status_code) {
        let msg = serde_json::from_str::<serde_json::Value>(&body_text)
            .ok()
            .and_then(|v| v.get("error").and_then(|e| e.as_str()).map(String::from))
            .unwrap_or_else(|| truncate_chars(body_text.trim(), 300));
        return Err(PccError::InvalidData(format!(
            "Bug report rejected (HTTP {}): {}",
            status_code, msg
        )));
    }

    let receipt: BugSubmissionReceipt = serde_json::from_str(&body_text)?;
    Ok(receipt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    #[test]
    fn redacts_paths_secrets_and_emails() {
        let ctrl_tok = "0123456789abcdef".repeat(4);
        let raw = format!(
            "Failed reading /run/media/jim/Survey2026/ClientX/notes, /run/media/jim/My Passport/ClientX/notes, C:\\Users\\Bob Smith\\Acme Corp\\notes, path:/home/u/ClientX/a, /private/var/folders/ab/client_tmp, file:///home/alice/ClientX/site, /home/alice/ClientX/secret.laz, ~/proj/corridor.dxf, D:\\Jobs\\Acme\\scan.laz (also bare site.laz) with Bearer abc+def/ghi==, nilc_abc123, ghp_xyz987, token=supersecret, AKIAIOSFODNN7EXAMPLE, ctrl {}, contact alice@example.com — endpoint https://cad.northidaholabs.com/api/corridor/bugs route /api/corridor/bugs",
            ctrl_tok
        );
        let (clean, paths, secrets) = redact_sensitive_text(&raw);
        assert!(paths);
        assert!(secrets);
        for leaked in [
            "/run/media",
            "Survey2026",
            "My Passport",
            "Passport/ClientX",
            "Bob Smith",
            "Acme Corp",
            "Corp\\notes",
            "/home/u/ClientX",
            "/private/var",
            "client_tmp",
            "file://",
            "/home/alice",
            "ClientX",
            "secret.laz",
            "~/proj",
            "corridor.dxf",
            "D:\\Jobs",
            "Acme",
            "scan.laz",
            "site.laz",
            "abc+def/ghi==",
            "nilc_abc123",
            "ghp_xyz987",
            "supersecret",
            "AKIAIOSFODNN7EXAMPLE",
            ctrl_tok.as_str(),
            "alice@example.com",
        ] {
            assert!(
                !clean.contains(leaked),
                "leaked `{}` in `{}`",
                leaked,
                clean
            );
        }
        assert!(clean.contains("<PATH>"));
        assert!(clean.contains("path:<PATH>"));
        assert!(clean.contains("<REDACTED_SECRET>"));
        assert!(clean.contains("<REDACTED_EMAIL>"));
        assert!(clean.contains("https://cad.northidaholabs.com/api/corridor/bugs"));
        assert!(clean.contains("route /api/corridor/bugs"));
    }

    #[test]
    fn enforces_max_serialized_report_bytes_with_multibyte_and_escapes() {
        let step = "ΔZ°\"\\\n".repeat(66);
        let input = BugReportInput {
            title: "Max size multibyte UTF-8 bug report test".into(),
            description: "é°\"\\\n".repeat(800),
            repro_steps: vec![step; 20],
            error_message: Some("x\"\\".repeat(660)),
            component: BugComponent::NativeExtract,
            severity: BugSeverity::Medium,
            receipt_sha256: Some("a".repeat(64)),
            unix_secs: Some(1_766_860_800),
            ..Default::default()
        };
        let report = build_redacted_bug_report(&input).unwrap();
        let bytes = serde_json::to_vec(&report).unwrap();
        assert!(
            bytes.len() <= MAX_SERIALIZED_REPORT_BYTES,
            "got {} bytes",
            bytes.len()
        );
        assert_eq!(
            report.receipt_sha256.as_deref(),
            Some("a".repeat(64).as_str())
        );
        assert_eq!(report.environment.feature_spec_hash, FEATURE_SPEC_HASH);
    }

    #[test]
    fn fingerprint_is_deterministic_and_normalized() {
        let fp1 = compute_bug_fingerprint(
            BugComponent::NativeExtract,
            "Crash on Empty  Tile",
            Some("pcc_extract_native"),
        );
        let fp2 = compute_bug_fingerprint(
            BugComponent::NativeExtract,
            "crash on empty tile",
            Some("PCC_EXTRACT_NATIVE"),
        );
        assert_eq!(fp1.len(), 16);
        assert_eq!(fp1, fp2);
    }

    #[test]
    fn validates_title_description_and_url_scheme() {
        let bad_title = BugReportInput {
            title: "hi".into(),
            description: "Valid long description here".into(),
            ..Default::default()
        };
        assert!(build_redacted_bug_report(&bad_title).is_err());

        let bad_desc = BugReportInput {
            title: "Valid title".into(),
            description: "short".into(),
            ..Default::default()
        };
        assert!(build_redacted_bug_report(&bad_desc).is_err());

        let bad_receipt = BugReportInput {
            title: "Valid title".into(),
            description: "Valid long description here".into(),
            receipt_sha256: Some("not-a-sha".into()),
            ..Default::default()
        };
        assert!(build_redacted_bug_report(&bad_receipt).is_err());

        assert!(
            validate_bug_report_url("https://cad.northidaholabs.com/api/corridor/bugs").is_ok()
        );
        assert!(validate_bug_report_url("http://127.0.0.1:8787/bugs").is_ok());
        assert!(validate_bug_report_url("http://localhost:8080/bugs").is_ok());
        assert!(validate_bug_report_url("http://example.com/bugs").is_err());
        assert!(validate_bug_report_url("https://user:pass@example.com/bugs").is_err());
        assert!(validate_bug_report_url("ftp://example.com/bugs").is_err());
    }

    #[test]
    fn build_report_and_github_issue_url_scrubs_and_omits_raw_cloud() {
        let input = BugReportInput {
            source: Some(BugSource::ExternalMcp),
            reporter_agent: Some("claude-code".into()),
            severity: BugSeverity::High,
            component: BugComponent::Mcp,
            title: "pcc_extract_native panics on /home/jim/private.laz".into(),
            description: "Called with nilc_secretvalue on /Users/jim/data.laz".into(),
            repro_steps: vec!["Run pcc mcp".into(), "Call pcc_extract_native".into()],
            command_or_tool: Some("pcc_extract_native".into()),
            error_message: Some("token=abc123 failed".into()),
            cloud_metadata: Some(BugCloudMetadata {
                crs_label: "NAD83 / UTM 11N".into(),
                crs_units: "m".into(),
                point_count: 1000,
                file_ext: Some(".laz".into()),
            }),
            receipt_sha256: Some("a".repeat(64)),
            unix_secs: Some(1_766_860_800),
            ..Default::default()
        };
        let report = build_redacted_bug_report(&input).unwrap();
        assert_eq!(report.schema_version, BUG_REPORT_SCHEMA_V1);
        assert!(report.bug_id.starts_with("pcc-20251227-"));
        assert!(report.redaction.paths_redacted);
        assert!(report.redaction.secrets_redacted);
        assert!(!report.redaction.raw_cloud_included);
        assert!(!report.title.contains("/home/jim"));
        assert!(!report.title.contains("private.laz"));
        assert!(!report.description.contains("nilc_secretvalue"));
        assert!(!report.description.contains("data.laz"));
        let gh = build_github_issue_url(&report);
        assert!(gh.starts_with(GITHUB_NEW_ISSUE_URL));
        assert!(gh.contains("template=agent_bug_report.yml"));
        assert!(gh.len() <= MAX_GITHUB_URL_CHARS);
    }

    fn spawn_mock_server(status_line: &'static str, body: &'static str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                let resp = format!(
                    "HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    status_line,
                    body.len(),
                    body
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });
        format!("http://127.0.0.1:{}/api/corridor/bugs", addr.port())
    }

    #[test]
    fn submit_bug_report_handles_201_429_and_400() {
        let input = BugReportInput {
            title: "Mock HTTP round-trip bug".into(),
            description: "Testing local TcpListener submission handling".into(),
            component: BugComponent::Cli,
            severity: BugSeverity::Low,
            unix_secs: Some(1_766_860_800),
            ..Default::default()
        };
        let report = build_redacted_bug_report(&input).unwrap();

        let ok_url = spawn_mock_server(
            "201 Created",
            r#"{"ok":true,"bug_id":"pcc-20251227-01020304","canonical_bug_id":"pcc-20251227-01020304","fingerprint":"deadbeefcafebabe","status":"received","deduplicated":false,"occurrences":1}"#,
        );
        let receipt = submit_bug_report(&report, Some(&ok_url)).unwrap();
        assert!(receipt.ok);
        assert_eq!(receipt.status, "received");
        assert_eq!(receipt.occurrences, 1);

        let rl_url = spawn_mock_server(
            "429 Too Many Requests",
            r#"{"error":"rate limit exceeded"}"#,
        );
        let err_429 = submit_bug_report(&report, Some(&rl_url))
            .unwrap_err()
            .to_string();
        assert!(err_429.contains("429"));
        assert!(err_429.contains("rate limit exceeded"));

        let bad_url = spawn_mock_server("400 Bad Request", r#"{"error":"invalid component"}"#);
        let err_400 = submit_bug_report(&report, Some(&bad_url))
            .unwrap_err()
            .to_string();
        assert!(err_400.contains("400"));
        assert!(err_400.contains("invalid component"));
    }
}
