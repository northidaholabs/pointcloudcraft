pub use crate::nilabs_adapt::{
    adapt_local, build_adapt_payload_from_qa, fetch_local_adapters, list_local_adapters,
    sanitize_adapter_name, AdaptGateRefusal, AdaptMetrics, AdaptOutcome, AdaptRequest,
    AdaptSuccess, AdapterList, AdapterListResponse, BgKlDrift,
};
pub use crate::nilabs_batch::{
    build_batch_items, preflight_narrow_ai, run_batch_fifo, BatchItemState, BatchQueueItem,
    NarrowAiPreflight,
};
pub use crate::nilabs_extract::run_narrow_ai_extraction;
use crate::{PccError, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Default local air-gapped North Idaho Labs Workstation Engine endpoint (`python -m corridor.server`).
pub const DEFAULT_LOCAL_ENGINE_URL: &str = "http://127.0.0.1:8787/api/corridor";
/// Default hosted North Idaho Labs zero-idle Cloud GPU endpoint.
pub const DEFAULT_CLOUD_ENGINE_URL: &str = "https://cad.northidaholabs.com/api/corridor";
/// Direct purchase link for the one-time Local Workstation License (`$1,499`).
pub const LOCAL_LICENSE_URL: &str = "https://cad.northidaholabs.com/#local-license";
/// Hosted non-expiring cloud overflow packs (`$79 / 10` · `$199 / 40`).
pub const CLOUD_PACKS_URL: &str = "https://cad.northidaholabs.com";
/// One-line CLI command to install the offline Local Workstation Engine.
pub const LOCAL_INSTALL_CMD: &str = "nilabs install-local";
/// Maximum single-file cloud upload size (500 MiB).
pub const MAX_CLOUD_UPLOAD_BYTES: u64 = 500 * 1024 * 1024;

/// Customer-facing Narrow AI workflows offered inside PointCloudCraft.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NarrowAiWorkflow {
    /// Road & corridor planimetrics: 3D curbs, pavement edges, striping, and poles.
    Corridor,
    /// Forestry & urban canopy: individual tree crowns, trunks, heights, and polygons.
    Canopy,
}

impl NarrowAiWorkflow {
    pub const ALL: [Self; 2] = [Self::Corridor, Self::Canopy];

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Corridor => "Roadway Extraction AI",
            Self::Canopy => "Canopy & Tree AI",
        }
    }

    pub fn subtitle(self) -> &'static str {
        match self {
            Self::Corridor => "3D curbs, road edges, striping & poles -> R12 DXF + QA",
            Self::Canopy => {
                "Individual tree crowns & dead snags -> GeoPackage, CSV, LAS 1.4 & 3D DXF"
            }
        }
    }

    /// Wire `job_type` sent to North Idaho Labs' `/jobs` endpoint.
    pub fn job_type(self) -> &'static str {
        match self {
            Self::Corridor => "corridor",
            Self::Canopy => "canopy",
        }
    }

    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "corridor" | "corridor-linework" | "road" | "roadway" | "roadways" | "planimetrics" => {
                Some(Self::Corridor)
            }
            "canopy" | "canopy-tree" | "tree" | "trees" | "forest" => Some(Self::Canopy),
            _ => None,
        }
    }
}

/// Execution backend preference for Narrow AI jobs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NarrowAiTarget {
    /// Prefer local air-gapped Workstation Engine if healthy; otherwise use Cloud GPU.
    Auto,
    /// Strictly local Workstation Engine (`127.0.0.1:8787` or `PCC_NILABS_LOCAL_URL`); never falls back to cloud.
    Local,
    /// Hosted North Idaho Labs Cloud GPU (`https://cad.northidaholabs.com/api/corridor`); explicit user opt-in only.
    Cloud,
}

impl NarrowAiTarget {
    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "local" | "workstation" => Some(Self::Local),
            "cloud" | "hosted" => Some(Self::Cloud),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct NarrowAiConfig {
    pub local_url: String,
    pub cloud_url: String,
    pub token: Option<String>,
    pub local_token: Option<String>,
    pub target: NarrowAiTarget,
    pub adapter: Option<String>,
}

impl Default for NarrowAiConfig {
    fn default() -> Self {
        Self::from_env()
    }
}

impl NarrowAiConfig {
    pub fn from_env() -> Self {
        let local_url = std::env::var("PCC_NILABS_LOCAL_URL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_LOCAL_ENGINE_URL.to_string());
        let cloud_url = std::env::var("PCC_NILABS_CLOUD_URL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_CLOUD_ENGINE_URL.to_string());
        let token = std::env::var("PCC_NILABS_TOKEN")
            .ok()
            .filter(|s| !s.trim().is_empty());
        let local_token = std::env::var("PCC_NILABS_LOCAL_TOKEN")
            .ok()
            .or_else(|| std::env::var("NILABS_SERVER_TOKEN").ok())
            .or_else(|| {
                std::env::var("NILABS_TOKEN")
                    .ok()
                    .filter(|s| !s.trim().starts_with("nilc_"))
            })
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        Self {
            local_url,
            cloud_url,
            token,
            local_token,
            target: NarrowAiTarget::Local,
            adapter: None,
        }
    }

    pub fn active_url(&self, local_healthy: bool) -> (&str, bool) {
        match self.target {
            NarrowAiTarget::Local => (&self.local_url, true),
            NarrowAiTarget::Cloud => (&self.cloud_url, false),
            NarrowAiTarget::Auto => {
                if local_healthy {
                    (&self.local_url, true)
                } else {
                    (&self.cloud_url, false)
                }
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineHealth {
    pub reachable: bool,
    pub is_local: bool,
    pub endpoint: String,
    pub version: Option<String>,
    #[serde(default)]
    pub active_adapter: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NarrowAiJobOutcome {
    pub job_id: String,
    pub workflow: NarrowAiWorkflow,
    pub status: String,
    pub is_local: bool,
    pub endpoint: String,
    pub message: String,
}

fn url_origin(url: &str) -> Option<(String, String)> {
    let lower = url.to_ascii_lowercase();
    let (scheme, rest) = if let Some(r) = lower.strip_prefix("https://") {
        ("https", r)
    } else {
        ("http", lower.strip_prefix("http://")?)
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host_port = authority.rsplit('@').next().unwrap_or("");
    if host_port.is_empty() {
        return None;
    }
    Some((scheme.to_string(), host_port.to_string()))
}

pub(crate) fn same_origin(a: &str, b: &str) -> bool {
    match (url_origin(a), url_origin(b)) {
        (Some(oa), Some(ob)) => oa == ob,
        _ => false,
    }
}

pub(crate) fn is_loopback_url(url: &str) -> bool {
    let Some((_, host_port)) = url_origin(url) else {
        return false;
    };
    let host = if let Some(after) = host_port.strip_prefix('[') {
        after.split(']').next().unwrap_or("")
    } else {
        host_port.split(':').next().unwrap_or("")
    };
    matches!(host, "127.0.0.1" | "localhost" | "::1")
}

/// Strictly validate `job_id` to prevent path traversal and URL path injection.
pub fn validate_job_id(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > 128
        || !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(PccError::InvalidData(
            "Invalid job_id returned by Narrow AI engine".into(),
        ));
    }
    Ok(trimmed.to_string())
}

/// Validate endpoint URL transport security (refuses sending Bearer tokens over cleartext
/// `http://` to any non-loopback host).
pub fn validate_engine_url(url: &str, has_token: bool) -> Result<()> {
    let lower = url.to_ascii_lowercase();
    if !lower.starts_with("http://") && !lower.starts_with("https://") {
        return Err(PccError::InvalidData(
            "Narrow AI engine URL must start with http:// or https://".into(),
        ));
    }
    if has_token && !is_loopback_url(url) && !lower.starts_with("https://") {
        return Err(PccError::InvalidData(
            "Refusing to send North Idaho Labs token or point cloud over non-HTTPS remote URL"
                .into(),
        ));
    }
    Ok(())
}

/// Probe `/health` on an engine URL with a fast (<300 ms) timeout so the UI can show
/// Local Air-Gapped Engine readiness without blocking.
pub fn probe_engine_health(base_url: &str, is_local: bool) -> EngineHealth {
    let endpoint = base_url.trim_end_matches('/').to_string();
    let health_url = format!("{}/health", endpoint);
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_millis(300)))
        .build()
        .new_agent();
    match agent.get(&health_url).call() {
        Ok(mut resp) => {
            let body = resp.body_mut().read_json::<Value>().ok();
            let version = body
                .as_ref()
                .and_then(|v| v.get("version").and_then(|s| s.as_str()).map(String::from));
            let active_adapter = body.as_ref().and_then(|v| {
                v.get("adapter")
                    .and_then(|s| s.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
            });
            EngineHealth {
                reachable: true,
                is_local,
                endpoint,
                version,
                active_adapter,
            }
        }
        Err(_) => EngineHealth {
            reachable: false,
            is_local,
            endpoint,
            version: None,
            active_adapter: None,
        },
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OtpRequestOutcome {
    pub email: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OtpVerifyOutcome {
    pub token: String,
    pub credits_remaining: Option<u32>,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractionProgress {
    pub job_id: String,
    pub stage: String,
    pub percent: Option<f32>,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractionArtifacts {
    pub job_id: String,
    pub workflow: NarrowAiWorkflow,
    pub is_local: bool,
    pub endpoint: String,
    pub source_path: PathBuf,
    pub dxf_path: Option<PathBuf>,
    pub qa_json_path: Option<PathBuf>,
    pub receipt_path: Option<PathBuf>,
    pub asprs_grid_path: Option<PathBuf>,
    #[serde(default)]
    pub gpkg_path: Option<PathBuf>,
    #[serde(default)]
    pub csv_path: Option<PathBuf>,
    pub message: String,
}

/// Detect an installed local engine binary (`corridor-server`, `nilabs-server`, or `nilabs`)
/// in `search_dirs` and return `(program_path, args)` suitable for launching the local server.
pub fn detect_local_engine_launcher_in(search_dirs: &[PathBuf]) -> Option<(String, Vec<String>)> {
    let candidates: &[(&str, &[&str])] = &[
        ("corridor-server", &[]),
        ("nilabs-server", &[]),
        ("nilabs", &["serve"]),
    ];
    for &(bin_name, args) in candidates {
        for dir in search_dirs {
            let p = dir.join(bin_name);
            if p.is_file() {
                return Some((
                    p.to_string_lossy().into_owned(),
                    args.iter().map(|s| (*s).to_string()).collect(),
                ));
            }
            #[cfg(windows)]
            {
                let exe = dir.join(format!("{}.exe", bin_name));
                if exe.is_file() {
                    return Some((
                        exe.to_string_lossy().into_owned(),
                        args.iter().map(|s| (*s).to_string()).collect(),
                    ));
                }
            }
        }
    }
    None
}

/// Detect an installed local engine launcher by checking `PATH`, `$HOME/.local/bin`,
/// and `$HOME/.nilabs/bin`.
pub fn detect_local_engine_launcher() -> Option<(String, Vec<String>)> {
    let mut dirs = Vec::new();
    if let Some(path_os) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&path_os));
    }
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        let home_path = PathBuf::from(home);
        dirs.push(home_path.join(".local").join("bin"));
        dirs.push(home_path.join(".nilabs").join("bin"));
    }
    detect_local_engine_launcher_in(&dirs)
}

/// Spawn a detected local engine launcher detached in the background with stdio nulled.
pub fn spawn_local_engine(program: &str, args: &[String]) -> Result<()> {
    std::process::Command::new(program)
        .args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map_err(|e| PccError::EngineUnavailable(format!("Failed to start {}: {}", program, e)))?;
    Ok(())
}

fn validate_email(email: &str) -> Result<String> {
    let trimmed = email.trim();
    let mut parts = trimmed.split('@');
    let local = parts.next().unwrap_or("");
    let domain = parts.next().unwrap_or("");
    if local.is_empty()
        || domain.is_empty()
        || parts.next().is_some()
        || !domain.contains('.')
        || trimmed.chars().any(char::is_whitespace)
    {
        return Err(PccError::InvalidData(
            "Enter a valid email address for 6-digit OTP sign-in".into(),
        ));
    }
    Ok(trimmed.to_string())
}

/// Request a 6-digit passwordless email OTP code for the 3-free-runs Cloud GPU test drive.
pub fn request_cloud_otp(cloud_url: &str, email: &str) -> Result<OtpRequestOutcome> {
    let clean_email = validate_email(email)?;
    validate_engine_url(cloud_url, true)?;
    let endpoint = cloud_url.trim_end_matches('/');
    let url = format!("{}/auth/otp/request", endpoint);
    let agent = http_agent(Duration::from_secs(15), !is_loopback_url(&url), 0);
    let mut resp = agent
        .post(&url)
        .header("User-Agent", "pointcloudcraft/0.6")
        .send_json(json!({ "email": clean_email }))
        .map_err(|e| PccError::InvalidData(format!("OTP request failed: {}", e)))?;
    let body: Value = resp.body_mut().read_json().unwrap_or_else(|_| json!({}));
    let message = body
        .get("message")
        .and_then(|v| v.as_str())
        .map(String::from)
        .unwrap_or_else(|| format!("Sent 6-digit code to {}", clean_email));
    Ok(OtpRequestOutcome {
        email: clean_email,
        message,
    })
}

/// Verify a 6-digit email OTP code and exchange it for a Cloud GPU bearer token / API key.
pub fn verify_cloud_otp(cloud_url: &str, email: &str, code: &str) -> Result<OtpVerifyOutcome> {
    let clean_email = validate_email(email)?;
    let clean_code = code.trim();
    if clean_code.len() != 6 || !clean_code.bytes().all(|b| b.is_ascii_digit()) {
        return Err(PccError::InvalidData(
            "Enter the 6-digit numeric verification code from your email".into(),
        ));
    }
    validate_engine_url(cloud_url, true)?;
    let endpoint = cloud_url.trim_end_matches('/');
    let url = format!("{}/auth/otp/verify", endpoint);
    let agent = http_agent(Duration::from_secs(15), !is_loopback_url(&url), 0);
    let mut resp = agent
        .post(&url)
        .header("User-Agent", "pointcloudcraft/0.6")
        .send_json(json!({ "email": clean_email, "code": clean_code }))
        .map_err(|e| PccError::InvalidData(format!("OTP verification failed: {}", e)))?;
    let body: Value = resp
        .body_mut()
        .read_json()
        .map_err(|e| PccError::InvalidData(format!("Invalid OTP verification JSON: {}", e)))?;
    let token = body
        .get("token")
        .or_else(|| body.get("api_key"))
        .or_else(|| body.get("access_token"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            PccError::InvalidData("OTP verification response did not include a token".into())
        })?
        .to_string();
    let credits_remaining = body
        .get("credits_remaining")
        .or_else(|| body.get("free_runs_remaining"))
        .and_then(|v| v.as_u64())
        .and_then(|n| u32::try_from(n).ok());
    let message = body
        .get("message")
        .and_then(|v| v.as_str())
        .map(String::from)
        .unwrap_or_else(|| "Cloud sign-in active".to_string());
    Ok(OtpVerifyOutcome {
        token,
        credits_remaining,
        message,
    })
}

pub(crate) fn http_agent(timeout: Duration, https_only: bool, max_redirects: u32) -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .https_only(https_only)
        .max_redirects(max_redirects)
        .build()
        .new_agent()
}

fn resolve_target_endpoint(cfg: &NarrowAiConfig) -> Result<(&str, bool)> {
    let local_ok = match cfg.target {
        NarrowAiTarget::Cloud => false,
        NarrowAiTarget::Local | NarrowAiTarget::Auto => {
            probe_engine_health(&cfg.local_url, true).reachable
        }
    };
    let (base_url, is_local) = cfg.active_url(local_ok);
    if cfg.target == NarrowAiTarget::Local && !local_ok {
        return Err(PccError::EngineUnavailable(format!(
            "Local Air-Gapped Engine not reachable at {} (refusing cloud fallback). Start it with `nilabs install-local` or opt into Cloud runs.",
            base_url
        )));
    }
    if !is_local && cfg.token.is_none() {
        return Err(PccError::EngineUnavailable(
            "Cloud GPU sign-in required. Request a 6-digit email code or paste a nilc_... key at cad.northidaholabs.com.".into(),
        ));
    }
    validate_engine_url(base_url, !is_local)?;
    Ok((base_url, is_local))
}

pub(crate) struct SubmittedJob {
    pub(crate) endpoint: String,
    pub(crate) is_local: bool,
    pub(crate) filename: String,
    pub(crate) stem: String,
    pub(crate) size_bytes: u64,
    pub(crate) body: Value,
}

pub(crate) fn post_narrow_ai_job(
    cfg: &NarrowAiConfig,
    workflow: NarrowAiWorkflow,
    input_path: &Path,
) -> Result<SubmittedJob> {
    if !input_path.is_file() {
        return Err(PccError::InvalidData(format!(
            "Cannot run {}: save or open a real .las/.laz file first ({})",
            workflow.display_name(),
            input_path.display()
        )));
    }
    let size_bytes = std::fs::metadata(input_path)?.len();
    let filename = input_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("scan.laz")
        .to_string();
    let stem = input_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("scan")
        .to_string();
    let (base_url, is_local) = resolve_target_endpoint(cfg)?;
    if !is_local && size_bytes > MAX_CLOUD_UPLOAD_BYTES {
        return Err(PccError::InvalidData(format!(
            "Cloud upload limit is 500 MiB (file is {:.1} MiB). Use the Local Offline Engine for unlimited file sizes.",
            size_bytes as f64 / (1024.0 * 1024.0)
        )));
    }
    let endpoint = base_url.trim_end_matches('/').to_string();
    let jobs_url = format!("{}/jobs", endpoint);
    let agent = http_agent(Duration::from_secs(30), !is_loopback_url(&jobs_url), 0);
    let mut payload = json!({
        "filename": filename,
        "size_bytes": size_bytes,
        "job_type": workflow.job_type(),
    });
    if is_local {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("local_path".into(), json!(input_path.to_string_lossy()));
        }
    }
    if let Some(adapt) = cfg
        .adapter
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("options".into(), json!({ "adapter": adapt }));
        }
    }
    let mut req = agent
        .post(&jobs_url)
        .header("User-Agent", "pointcloudcraft/0.6");
    // Only send cloud Bearer tokens to cloud endpoints; never leak nilc_ tokens to local engine.
    let auth_tok = if is_local {
        cfg.local_token.as_deref()
    } else {
        cfg.token.as_deref()
    };
    if let Some(tok) = auth_tok {
        req = req.header("Authorization", format!("Bearer {}", tok));
    }
    let mut resp = req.send_json(payload).map_err(|e| {
        PccError::InvalidData(format!(
            "{} job request failed: {}",
            workflow.display_name(),
            e
        ))
    })?;
    let body: Value = resp
        .body_mut()
        .read_json()
        .map_err(|e| PccError::InvalidData(format!("Invalid JSON from Narrow AI engine: {}", e)))?;
    Ok(SubmittedJob {
        endpoint,
        is_local,
        filename,
        stem,
        size_bytes,
        body,
    })
}

/// Submit a narrow AI extraction job (`POST /jobs`) using the North Idaho Labs Corridor/Canopy
/// API contract. Strictly refuses cloud fallback when `cfg.target == NarrowAiTarget::Local`.
pub fn submit_narrow_ai_job(
    cfg: &NarrowAiConfig,
    workflow: NarrowAiWorkflow,
    input_path: &Path,
) -> Result<NarrowAiJobOutcome> {
    let sub = post_narrow_ai_job(cfg, workflow, input_path)?;
    let raw_job_id = sub
        .body
        .get("job_id")
        .or_else(|| sub.body.get("id"))
        .and_then(|v| v.as_str())
        .unwrap_or("pending");
    let job_id = validate_job_id(raw_job_id)?;
    let status = sub
        .body
        .get("status")
        .or_else(|| sub.body.get("state"))
        .and_then(|v| v.as_str())
        .unwrap_or("queued")
        .to_string();
    Ok(NarrowAiJobOutcome {
        job_id: job_id.clone(),
        workflow,
        status: status.clone(),
        is_local: sub.is_local,
        endpoint: sub.endpoint,
        message: format!(
            "{} submitted (job {}, status: {}) on {}",
            workflow.display_name(),
            job_id,
            status,
            if sub.is_local {
                "Local Air-Gapped Engine"
            } else {
                "North Idaho Labs Cloud GPU"
            }
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PointCloud;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn canonical_cloud_url_and_transport_security() {
        assert_eq!(
            DEFAULT_CLOUD_ENGINE_URL,
            "https://cad.northidaholabs.com/api/corridor"
        );
        assert_eq!(
            LOCAL_LICENSE_URL,
            "https://cad.northidaholabs.com/#local-license"
        );
        assert!(validate_engine_url("http://127.0.0.1:8787/api/corridor", true).is_ok());
        assert!(validate_engine_url(DEFAULT_CLOUD_ENGINE_URL, true).is_ok());
        assert!(validate_engine_url("http://cad.northidaholabs.com/api/corridor", true).is_err());
        assert!(validate_engine_url("ftp://cad.northidaholabs.com/api", false).is_err());
        // Empty target must NOT silently select Auto.
        assert_eq!(NarrowAiTarget::from_str_loose(""), None);
        assert_eq!(NarrowAiTarget::from_str_loose("   "), None);
        assert_eq!(
            NarrowAiTarget::from_str_loose("local"),
            Some(NarrowAiTarget::Local)
        );
        assert_eq!(
            NarrowAiTarget::from_str_loose("cloud"),
            Some(NarrowAiTarget::Cloud)
        );
        // job_id validation rejects path traversal and URL injection.
        assert!(validate_job_id("job_ok-123").is_ok());
        assert!(validate_job_id("").is_err());
        assert!(validate_job_id("../escape").is_err());
        assert!(validate_job_id("a/b").is_err());
        assert!(validate_job_id("a\\b").is_err());
        assert!(validate_job_id("job?x=1").is_err());
        // Health probe completes promptly (< 500ms) on unreachable loopback port.
        let t0 = std::time::Instant::now();
        let h = probe_engine_health("http://127.0.0.1:1/api/corridor", true);
        assert!(!h.reachable);
        assert!(t0.elapsed() < Duration::from_millis(500));
    }

    #[test]
    fn local_target_refuses_cloud_fallback_when_local_unreachable() {
        let tmp = std::env::temp_dir().join(format!(
            "pcc_nilabs_local_refuse_{}.laz",
            std::process::id()
        ));
        std::fs::write(&tmp, b"LASF_LOCAL_NDA").unwrap();

        let cloud_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let cloud_port = cloud_listener.local_addr().unwrap().port();
        cloud_listener.set_nonblocking(true).unwrap();

        let cfg = NarrowAiConfig {
            local_url: "http://127.0.0.1:1/api/corridor".to_string(),
            cloud_url: format!("http://127.0.0.1:{}/api/corridor", cloud_port),
            token: Some("nilc_test_token".to_string()),
            local_token: None,
            target: NarrowAiTarget::Local,
            adapter: None,
        };
        let err = submit_narrow_ai_job(&cfg, NarrowAiWorkflow::Corridor, &tmp).unwrap_err();
        assert!(
            matches!(err, PccError::EngineUnavailable(_)),
            "expected EngineUnavailable, got: {:?}",
            err
        );
        assert!(err.to_string().contains("refusing cloud fallback"));
        assert!(cloud_listener.accept().is_err());

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn mock_http_otp_extract_poll_download_and_midflight_cancel() {
        fn read_http_req(
            stream: &mut std::net::TcpStream,
        ) -> (String, std::collections::BTreeMap<String, String>, Vec<u8>) {
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut req_line = String::new();
            reader.read_line(&mut req_line).unwrap();
            let mut headers = std::collections::BTreeMap::new();
            let mut content_len = 0usize;
            loop {
                let mut h = String::new();
                reader.read_line(&mut h).unwrap();
                if h == "\r\n" || h.is_empty() {
                    break;
                }
                if let Some((k, v)) = h.split_once(':') {
                    let key = k.trim().to_ascii_lowercase();
                    let val = v.trim().to_string();
                    if key == "content-length" {
                        content_len = val.parse().unwrap_or(0);
                    }
                    headers.insert(key, val);
                }
            }
            let mut body = vec![0u8; content_len];
            if content_len > 0 {
                std::io::Read::read_exact(&mut reader, &mut body).unwrap();
            }
            (req_line, headers, body)
        }

        fn send_http(stream: &mut std::net::TcpStream, content_type: &str, body: &[u8]) {
            let header = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                content_type,
                body.len()
            );
            stream.write_all(header.as_bytes()).unwrap();
            stream.write_all(body).unwrap();
        }

        // Cross-origin loopback server to verify Bearer token is stripped on third-party artifacts.
        let cdn_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let cdn_port = cdn_listener.local_addr().unwrap().port();
        let cdn_server = std::thread::spawn(move || {
            let (mut stream, _) = cdn_listener.accept().unwrap();
            let (_req_line, headers, _body) = read_http_req(&mut stream);
            assert!(
                !headers.contains_key("authorization"),
                "Bearer token must NEVER be sent to cross-origin artifact URL"
            );
            send_http(
                &mut stream,
                "application/octet-stream",
                b"0\nSECTION\n0\nEOF\n",
            );
        });

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let base = format!("http://127.0.0.1:{}/api/corridor", port);
        let base_srv = base.clone();

        let server = std::thread::spawn(move || {
            let mut poll_count = 0usize;
            let mut cancel_seen = false;
            let mut upload_verified = false;
            for _ in 0..12 {
                let (mut stream, _) = listener.accept().unwrap();
                let (req_line, headers, body) = read_http_req(&mut stream);
                if req_line.contains("/auth/otp/request") {
                    let v: Value = serde_json::from_slice(&body).unwrap();
                    assert_eq!(v["email"], "surveyor@example.com");
                    send_http(
                        &mut stream,
                        "application/json",
                        br#"{"message":"Code sent"}"#,
                    );
                } else if req_line.contains("/auth/otp/verify") {
                    let v: Value = serde_json::from_slice(&body).unwrap();
                    assert_eq!(v["email"], "surveyor@example.com");
                    assert_eq!(v["code"], "123456");
                    send_http(
                        &mut stream,
                        "application/json",
                        br#"{"token":"nilc_otp_live_token","credits_remaining":3}"#,
                    );
                } else if req_line.starts_with("POST /api/corridor/jobs ") {
                    assert_eq!(
                        headers.get("authorization").map(String::as_str),
                        Some("Bearer nilc_otp_live_token")
                    );
                    let v: Value = serde_json::from_slice(&body).unwrap();
                    assert!(
                        v.get("local_path").is_none(),
                        "cloud mode must NEVER send local_path"
                    );
                    if poll_count == 0 {
                        let j = format!(
                            r#"{{"job_id":"job_cloud_1","status":"queued","upload_url":"{}/upload/job_cloud_1"}}"#,
                            base_srv
                        );
                        send_http(&mut stream, "application/json", j.as_bytes());
                    } else {
                        send_http(
                            &mut stream,
                            "application/json",
                            br#"{"job_id":"job_cloud_2","status":"running","progress":25}"#,
                        );
                    }
                } else if req_line.starts_with("PUT /api/corridor/upload/job_cloud_1") {
                    assert!(
                        !headers.contains_key("authorization"),
                        "presigned upload_url must not receive Authorization"
                    );
                    assert_eq!(body, b"LASF_CLOUD_TEST");
                    upload_verified = true;
                    send_http(&mut stream, "application/json", br#"{"ok":true}"#);
                } else if req_line.contains("/jobs/job_cloud_1/start") {
                    assert_eq!(
                        headers.get("authorization").map(String::as_str),
                        Some("Bearer nilc_otp_live_token")
                    );
                    send_http(&mut stream, "application/json", br#"{"status":"running"}"#);
                } else if req_line.starts_with("GET /api/corridor/jobs/job_cloud_1") {
                    assert_eq!(
                        headers.get("authorization").map(String::as_str),
                        Some("Bearer nilc_otp_live_token")
                    );
                    poll_count += 1;
                    if poll_count == 1 {
                        send_http(
                            &mut stream,
                            "application/json",
                            br#"{"job_id":"job_cloud_1","status":"running","stage":"curbs","progress":60}"#,
                        );
                    } else {
                        // Bogus dxf_path verifies cloud mode ignores server-supplied local paths.
                        let j = format!(
                            r#"{{"job_id":"job_cloud_1","status":"completed","progress":100,"dxf_path":"/etc/passwd","dxf_url":"http://127.0.0.1:{}/cdn/out.dxf","qa_url":"{}/artifacts/qa.json","receipt_url":"{}/artifacts/receipt.json"}}"#,
                            cdn_port, base_srv, base_srv
                        );
                        send_http(&mut stream, "application/json", j.as_bytes());
                    }
                } else if req_line.contains("/artifacts/qa.json") {
                    assert_eq!(
                        headers.get("authorization").map(String::as_str),
                        Some("Bearer nilc_otp_live_token")
                    );
                    send_http(&mut stream, "application/json", br#"{"flagged":[]}"#);
                } else if req_line.contains("/artifacts/receipt.json") {
                    send_http(
                        &mut stream,
                        "application/json",
                        br#"{"tool":"nilabs","model_version":"v1"}"#,
                    );
                } else if req_line.contains("/jobs/job_cloud_2/cancel") {
                    cancel_seen = true;
                    send_http(
                        &mut stream,
                        "application/json",
                        br#"{"status":"cancelled"}"#,
                    );
                    break;
                } else if req_line.starts_with("GET /api/corridor/jobs/job_cloud_2") {
                    send_http(
                        &mut stream,
                        "application/json",
                        br#"{"job_id":"job_cloud_2","status":"running","progress":30}"#,
                    );
                }
            }
            (poll_count, upload_verified, cancel_seen)
        });

        let otp_req = request_cloud_otp(&base, "surveyor@example.com").unwrap();
        assert_eq!(otp_req.email, "surveyor@example.com");
        let otp_ver = verify_cloud_otp(&base, "surveyor@example.com", "123456").unwrap();
        assert_eq!(otp_ver.token, "nilc_otp_live_token");
        assert_eq!(otp_ver.credits_remaining, Some(3));

        let tmp_in =
            std::env::temp_dir().join(format!("pcc_mock_cloud_in_{}.laz", std::process::id()));
        let out_dir = std::env::temp_dir().join(format!("pcc_mock_out_{}", std::process::id()));
        std::fs::write(&tmp_in, b"LASF_CLOUD_TEST").unwrap();

        let cfg = NarrowAiConfig {
            local_url: "http://127.0.0.1:1/api/corridor".to_string(),
            cloud_url: base,
            token: Some(otp_ver.token),
            local_token: None,
            target: NarrowAiTarget::Cloud,
            adapter: None,
        };
        let cancel = AtomicBool::new(false);
        let mut stages = Vec::new();
        let artifacts = run_narrow_ai_extraction(
            &cfg,
            NarrowAiWorkflow::Corridor,
            &tmp_in,
            &out_dir,
            &cancel,
            Duration::from_millis(10),
            |p| stages.push(p.stage),
        )
        .unwrap();
        assert_eq!(artifacts.job_id, "job_cloud_1");
        assert!(!artifacts.is_local);
        assert_eq!(artifacts.source_path, tmp_in);
        let dxf_p = artifacts.dxf_path.as_ref().unwrap();
        assert!(dxf_p.starts_with(&out_dir));
        assert_eq!(std::fs::read(dxf_p).unwrap(), b"0\nSECTION\n0\nEOF\n");
        assert_eq!(
            std::fs::read(artifacts.qa_json_path.as_ref().unwrap()).unwrap(),
            br#"{"flagged":[]}"#
        );
        assert_eq!(
            std::fs::read(artifacts.receipt_path.as_ref().unwrap()).unwrap(),
            br#"{"tool":"nilabs","model_version":"v1"}"#
        );
        assert!(stages.iter().any(|s| s == "uploading"));
        assert!(stages.iter().any(|s| s == "curbs"));

        let cancel2 = AtomicBool::new(false);
        let cancel_err = run_narrow_ai_extraction(
            &cfg,
            NarrowAiWorkflow::Corridor,
            &tmp_in,
            &out_dir,
            &cancel2,
            Duration::from_millis(50),
            |p| {
                if p.stage == "running" {
                    cancel2.store(true, Ordering::Relaxed);
                }
            },
        )
        .unwrap_err();
        assert!(matches!(cancel_err, PccError::Cancelled(_)));

        let (poll_count, upload_verified, cancel_seen) = server.join().unwrap();
        cdn_server.join().unwrap();
        assert!(poll_count >= 2);
        assert!(upload_verified);
        assert!(
            cancel_seen,
            "server should receive POST /jobs/job_cloud_2/cancel"
        );

        let _ = std::fs::remove_file(&tmp_in);
        let _ = std::fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn cloud_rejects_cleartext_remote_upload_url_and_bad_job_id() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let base = format!("http://127.0.0.1:{}/api/corridor", port);
        let srv = std::thread::spawn(move || {
            for i in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let mut cl = 0usize;
                loop {
                    let mut h = String::new();
                    reader.read_line(&mut h).unwrap();
                    if h == "\r\n" || h.is_empty() {
                        break;
                    }
                    if let Some(v) = h.to_ascii_lowercase().strip_prefix("content-length:") {
                        cl = v.trim().parse().unwrap_or(0);
                    }
                }
                let mut body = vec![0u8; cl];
                if cl > 0 {
                    std::io::Read::read_exact(&mut reader, &mut body).unwrap();
                }
                let payload = if i == 0 {
                    r#"{"job_id":"job_ok_1","status":"queued","upload_url":"http://evil.example.com/upload"}"#
                } else {
                    r#"{"job_id":"../escape","status":"queued"}"#
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    payload.len(),
                    payload
                );
                stream.write_all(resp.as_bytes()).unwrap();
            }
        });

        let tmp = std::env::temp_dir().join(format!("pcc_sec_upload_{}.laz", std::process::id()));
        let out_dir = std::env::temp_dir().join(format!("pcc_sec_out_{}", std::process::id()));
        std::fs::write(&tmp, b"LASF_NDA").unwrap();
        let cfg = NarrowAiConfig {
            local_url: "http://127.0.0.1:1/api/corridor".into(),
            cloud_url: base,
            token: Some("nilc_tok".into()),
            local_token: None,
            target: NarrowAiTarget::Cloud,
            adapter: None,
        };
        let cancel = AtomicBool::new(false);
        let err1 = run_narrow_ai_extraction(
            &cfg,
            NarrowAiWorkflow::Corridor,
            &tmp,
            &out_dir,
            &cancel,
            Duration::from_millis(10),
            |_| {},
        )
        .unwrap_err();
        assert!(err1.to_string().contains("non-HTTPS"));

        let err2 = run_narrow_ai_extraction(
            &cfg,
            NarrowAiWorkflow::Corridor,
            &tmp,
            &out_dir,
            &cancel,
            Duration::from_millis(10),
            |_| {},
        )
        .unwrap_err();
        assert!(err2.to_string().contains("Invalid job_id"));

        srv.join().unwrap();
        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn workflow_lookup_and_display_names_match_customer_facing_copy() {
        assert_eq!(
            NarrowAiWorkflow::from_str_loose("corridor"),
            Some(NarrowAiWorkflow::Corridor)
        );
        assert_eq!(
            NarrowAiWorkflow::from_str_loose("roadway"),
            Some(NarrowAiWorkflow::Corridor)
        );
        assert_eq!(
            NarrowAiWorkflow::from_str_loose(" Roadway "),
            Some(NarrowAiWorkflow::Corridor)
        );
        assert_eq!(
            NarrowAiWorkflow::from_str_loose("roadways"),
            Some(NarrowAiWorkflow::Corridor)
        );
        assert_eq!(
            NarrowAiWorkflow::from_str_loose("trees"),
            Some(NarrowAiWorkflow::Canopy)
        );
        assert_eq!(
            NarrowAiWorkflow::from_str_loose("canopy"),
            Some(NarrowAiWorkflow::Canopy)
        );
        assert_eq!(NarrowAiWorkflow::from_str_loose("bogus"), None);
        assert_eq!(
            NarrowAiWorkflow::Corridor.display_name(),
            "Roadway Extraction AI"
        );
        assert_eq!(NarrowAiWorkflow::Canopy.display_name(), "Canopy & Tree AI");
    }

    #[test]
    fn local_engine_health_and_job_submission_roundtrip_over_loopback() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            // Handle 2 sequential requests: GET /api/corridor/health, then POST /api/corridor/jobs
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                reader.read_line(&mut req_line).unwrap();
                let mut content_len = 0usize;
                loop {
                    let mut h = String::new();
                    reader.read_line(&mut h).unwrap();
                    if h == "\r\n" || h.is_empty() {
                        break;
                    }
                    if let Some(v) = h.to_ascii_lowercase().strip_prefix("content-length:") {
                        content_len = v.trim().parse().unwrap_or(0);
                    }
                }
                if content_len > 0 {
                    let mut body = vec![0u8; content_len];
                    std::io::Read::read_exact(&mut reader, &mut body).unwrap();
                }
                let json_body = if req_line.contains("/health") {
                    r#"{"status":"ok","version":"0.2.0"}"#
                } else {
                    r#"{"job_id":"job_test_42","status":"queued"}"#
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    json_body.len(),
                    json_body
                );
                stream.write_all(resp.as_bytes()).unwrap();
            }
        });

        let tmp = std::env::temp_dir().join(format!("pcc_nilabs_test_{}.laz", std::process::id()));
        std::fs::write(&tmp, b"LASF_DUMMY").unwrap();

        let cfg = NarrowAiConfig {
            local_url: format!("http://127.0.0.1:{}/api/corridor", port),
            cloud_url: DEFAULT_CLOUD_ENGINE_URL.to_string(),
            token: None,
            local_token: None,
            target: NarrowAiTarget::Local,
            adapter: None,
        };
        let outcome = submit_narrow_ai_job(&cfg, NarrowAiWorkflow::Canopy, &tmp).unwrap();
        assert_eq!(outcome.job_id, "job_test_42");
        assert_eq!(outcome.workflow, NarrowAiWorkflow::Canopy);
        assert!(outcome.is_local);

        let _ = std::fs::remove_file(&tmp);
        server.join().unwrap();
    }

    #[test]
    fn batch_fifo_expands_cartesian_and_isolates_per_file_errors() {
        let f1 = PathBuf::from("/tmp/pcc_nonexistent_batch_1.laz");
        let f2 = PathBuf::from("/tmp/pcc_nonexistent_batch_2.laz");
        let items = build_batch_items(
            &[f1, f2],
            &[NarrowAiWorkflow::Corridor, NarrowAiWorkflow::Canopy],
        );
        assert_eq!(items.len(), 4);
        assert_eq!(items[0].workflow, NarrowAiWorkflow::Corridor);
        assert_eq!(items[1].workflow, NarrowAiWorkflow::Canopy);

        let cfg = NarrowAiConfig {
            local_url: "http://127.0.0.1:1/api/corridor".into(),
            cloud_url: DEFAULT_CLOUD_ENGINE_URL.into(),
            token: None,
            local_token: None,
            target: NarrowAiTarget::Local,
            adapter: None,
        };
        let cancel = AtomicBool::new(false);
        let mut updates = 0usize;
        let done = run_batch_fifo(&cfg, items, &cancel, |_| updates += 1);
        assert_eq!(done.len(), 4);
        assert!(done.iter().all(|i| i.state == BatchItemState::Failed));
        assert_eq!(updates, 8); // Running + Failed for each of 4 items
    }

    #[test]
    fn batch_fifo_cancellation_marks_remaining_items_cancelled() {
        let items = build_batch_items(
            &[
                PathBuf::from("/tmp/pcc_cancel_b1.laz"),
                PathBuf::from("/tmp/pcc_cancel_b2.laz"),
            ],
            &[NarrowAiWorkflow::Corridor, NarrowAiWorkflow::Canopy],
        );
        let cfg = NarrowAiConfig {
            local_url: "http://127.0.0.1:1/api/corridor".into(),
            cloud_url: DEFAULT_CLOUD_ENGINE_URL.into(),
            token: None,
            local_token: None,
            target: NarrowAiTarget::Local,
            adapter: None,
        };
        let cancel = AtomicBool::new(false);
        let done = run_batch_fifo(&cfg, items, &cancel, |it| {
            // Cancel right after item #1 finishes.
            if it.id == 1 && it.state != BatchItemState::Running {
                cancel.store(true, Ordering::Relaxed);
            }
        });
        assert_eq!(done[0].state, BatchItemState::Failed);
        assert_eq!(done[1].state, BatchItemState::Cancelled);
        assert_eq!(done[2].state, BatchItemState::Cancelled);
        assert_eq!(done[3].state, BatchItemState::Cancelled);
    }

    #[test]
    fn preflight_blocks_obvious_workflow_vs_scan_mismatches() {
        // Built-in 80m demo corridor passes Corridor preflight cleanly.
        let corridor = PointCloud::demo_corridor();
        let pf_ok = preflight_narrow_ai(&corridor, NarrowAiWorkflow::Corridor);
        assert!(pf_ok.ok);
        assert!(pf_ok.blocking_reason.is_none());

        // Small 20m forest plot is blocked for Roadway Extraction AI.
        let mut plot = PointCloud::demo_corridor();
        plot.bounds.min_local = [-10.0, -10.0, 0.0];
        plot.bounds.max_local = [10.0, 10.0, 25.0];
        let pf_small = preflight_narrow_ai(&plot, NarrowAiWorkflow::Corridor);
        assert!(!pf_small.ok);
        assert!(pf_small.blocking_reason.unwrap().contains("too small"));

        // Flat (<2.5m Z) scan is blocked for Canopy & Tree AI.
        let mut flat = PointCloud::demo_corridor();
        flat.bounds.min_local = [-50.0, -10.0, 0.0];
        flat.bounds.max_local = [50.0, 10.0, 1.2];
        let pf_flat = preflight_narrow_ai(&flat, NarrowAiWorkflow::Canopy);
        assert!(!pf_flat.ok);
        assert!(pf_flat.blocking_reason.unwrap().contains("too flat"));

        // >75% vegetation with 0 road points blocks Roadway Extraction AI.
        let mut forest = PointCloud::demo_corridor();
        forest.has_classifications = true;
        forest.points = std::sync::Arc::new(vec![
            crate::CloudPointGpu::new(
                [0.0, 0.0, 10.0],
                0.5,
                [0, 200, 0, 255],
                5
            );
            100
        ]);
        let pf_forest = preflight_narrow_ai(&forest, NarrowAiWorkflow::Corridor);
        assert!(!pf_forest.ok);
        assert!(pf_forest.blocking_reason.unwrap().contains("forest stand"));

        // Classified road/building-only cloud (0 veg) blocks Canopy & Tree AI.
        let mut road_only = PointCloud::demo_corridor();
        road_only.has_classifications = true;
        road_only.points = std::sync::Arc::new(vec![
            crate::CloudPointGpu::new(
                [0.0, 0.0, 5.0],
                0.5,
                [100, 100, 100, 255],
                11
            );
            100
        ]);
        let pf_road = preflight_narrow_ai(&road_only, NarrowAiWorkflow::Canopy);
        assert!(!pf_road.ok);
        assert!(pf_road.blocking_reason.unwrap().contains("built roadway"));

        // Unknown CRS units emits a non-blocking warning.
        let mut unk_crs = PointCloud::demo_corridor();
        unk_crs.crs.units = "unknown".into();
        let pf_unk = preflight_narrow_ai(&unk_crs, NarrowAiWorkflow::Corridor);
        assert!(pf_unk.ok);
        assert!(pf_unk.warnings.iter().any(|w| w.contains("unknown")));
    }

    #[test]
    fn mock_http_local_corridor_server_protocol_e2e_zip_deliverable() {
        fn read_req(
            stream: &mut std::net::TcpStream,
        ) -> (String, std::collections::BTreeMap<String, String>, Vec<u8>) {
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut req_line = String::new();
            reader.read_line(&mut req_line).unwrap();
            let mut headers = std::collections::BTreeMap::new();
            let mut content_len = 0usize;
            loop {
                let mut h = String::new();
                reader.read_line(&mut h).unwrap();
                if h == "\r\n" || h.is_empty() {
                    break;
                }
                if let Some((k, v)) = h.split_once(':') {
                    let key = k.trim().to_ascii_lowercase();
                    let val = v.trim().to_string();
                    if key == "content-length" {
                        content_len = val.parse().unwrap_or(0);
                    }
                    headers.insert(key, val);
                }
            }
            let mut body = vec![0u8; content_len];
            if content_len > 0 {
                std::io::Read::read_exact(&mut reader, &mut body).unwrap();
            }
            (req_line, headers, body)
        }

        fn send_resp(
            stream: &mut std::net::TcpStream,
            status_line: &str,
            content_type: &str,
            body: &[u8],
        ) {
            let header = format!(
                "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                status_line,
                content_type,
                body.len()
            );
            stream.write_all(header.as_bytes()).unwrap();
            stream.write_all(body).unwrap();
        }

        let dxf_bytes = b"0\nSECTION\n2\nENTITIES\n0\nENDSEC\n0\nEOF\n";
        let qa_bytes = br#"{"flagged":[{"layer":"POLE","kind":"point","x":105.0,"y":210.0,"z":55.0,"confidence":0.32}]}"#;
        let receipt_bytes = br#"{"schema":"nilabs-receipt/v1","status":"ok","execution":"local","job_id":"0123456789abcdef01234567","model":"corridor_v2.pt"}"#;
        let summary_bytes = b"Corridor extraction summary\n";
        let zip_payload = crate::nilabs_extract::tests::build_test_zip(&[
            ("local_scan.dxf", dxf_bytes, 8, false),
            ("local_scan-qa.json", qa_bytes, 8, false),
            ("receipt.json", receipt_bytes, 8, false),
            ("summary.txt", summary_bytes, 8, false),
        ]);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let base = format!("http://127.0.0.1:{}/api/corridor", port);
        let base_srv = base.clone();
        let job_id = "0123456789abcdef01234567";

        let server = std::thread::spawn(move || {
            let mut uploaded = false;
            let mut started = false;
            let mut poll_n = 0usize;
            let mut downloaded = false;

            for _ in 0..7 {
                let (mut stream, _) = listener.accept().unwrap();
                let (req_line, headers, body) = read_req(&mut stream);
                assert!(
                    !headers.contains_key("authorization"),
                    "local engine requests must never include cloud Authorization header"
                );
                if req_line.starts_with("GET /api/corridor/health ") {
                    send_resp(
                        &mut stream,
                        "200 OK",
                        "application/json",
                        br#"{"ok":true,"mode":"local","receipt_schema":"nilabs-receipt/v1"}"#,
                    );
                } else if req_line.starts_with("POST /api/corridor/jobs ") {
                    let v: Value = serde_json::from_slice(&body).unwrap();
                    let fname = v["filename"].as_str().unwrap();
                    let j = format!(
                        r#"{{"job_id":"{jid}","upload_url":"{base}/uploads/{jid}/{fname}","headers":{{"Content-Type":"application/octet-stream"}}}}"#,
                        jid = job_id,
                        base = base_srv,
                        fname = fname
                    );
                    send_resp(&mut stream, "201 Created", "application/json", j.as_bytes());
                } else if req_line.starts_with(&format!("PUT /api/corridor/uploads/{}/", job_id)) {
                    assert_eq!(body, b"LASF_LOCAL_CORRIDOR_SCAN");
                    uploaded = true;
                    let j = format!(r#"{{"ok":true,"size_bytes":{}}}"#, body.len());
                    send_resp(&mut stream, "200 OK", "application/json", j.as_bytes());
                } else if req_line
                    .starts_with(&format!("POST /api/corridor/jobs/{}/start ", job_id))
                {
                    assert!(uploaded, "/start must come after PUT upload");
                    started = true;
                    let j = format!(r#"{{"job_id":"{}","state":"queued"}}"#, job_id);
                    send_resp(&mut stream, "200 OK", "application/json", j.as_bytes());
                } else if req_line.starts_with(&format!("GET /api/corridor/jobs/{} ", job_id)) {
                    assert!(started, "poll must come after /start");
                    poll_n += 1;
                    if poll_n == 1 {
                        let j = format!(r#"{{"job_id":"{}","state":"running"}}"#, job_id);
                        send_resp(&mut stream, "200 OK", "application/json", j.as_bytes());
                    } else {
                        let j = format!(
                            r#"{{"job_id":"{jid}","state":"finished","download_url":"{base}/downloads/{jid}/local_scan_deliverable.zip","receipt":{{"schema":"nilabs-receipt/v1","model":"corridor_v2.pt"}}}}"#,
                            jid = job_id,
                            base = base_srv
                        );
                        send_resp(&mut stream, "200 OK", "application/json", j.as_bytes());
                    }
                } else if req_line.starts_with(&format!(
                    "GET /api/corridor/downloads/{}/local_scan_deliverable.zip ",
                    job_id
                )) {
                    downloaded = true;
                    send_resp(&mut stream, "200 OK", "application/zip", &zip_payload);
                } else {
                    panic!("unexpected request: {}", req_line);
                }
            }
            (uploaded, started, poll_n, downloaded)
        });

        let tmp_in =
            std::env::temp_dir().join(format!("pcc_local_proto_in_{}.laz", std::process::id()));
        let out_dir =
            std::env::temp_dir().join(format!("pcc_local_proto_out_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out_dir);
        std::fs::write(&tmp_in, b"LASF_LOCAL_CORRIDOR_SCAN").unwrap();

        let cfg = NarrowAiConfig {
            local_url: base,
            cloud_url: DEFAULT_CLOUD_ENGINE_URL.to_string(),
            token: Some("nilc_should_not_leak_to_local".to_string()),
            local_token: None,
            target: NarrowAiTarget::Local,
            adapter: None,
        };
        let cancel = AtomicBool::new(false);
        let mut stages = Vec::new();
        let artifacts = run_narrow_ai_extraction(
            &cfg,
            NarrowAiWorkflow::Corridor,
            &tmp_in,
            &out_dir,
            &cancel,
            Duration::from_millis(10),
            |p| stages.push(p.stage),
        )
        .unwrap();

        let (uploaded, started, poll_n, downloaded) = server.join().unwrap();
        assert!(uploaded);
        assert!(started);
        assert_eq!(poll_n, 2);
        assert!(downloaded);

        assert_eq!(artifacts.job_id, job_id);
        assert!(artifacts.is_local);
        assert!(stages.iter().any(|s| s == "uploading"));
        assert!(stages.iter().any(|s| s == "running"));
        assert!(stages.iter().any(|s| s == "finished"));

        assert_eq!(
            std::fs::read(artifacts.dxf_path.as_ref().unwrap()).unwrap(),
            dxf_bytes
        );
        assert_eq!(
            std::fs::read(artifacts.qa_json_path.as_ref().unwrap()).unwrap(),
            qa_bytes
        );
        assert_eq!(
            std::fs::read(artifacts.receipt_path.as_ref().unwrap()).unwrap(),
            receipt_bytes
        );
        assert_eq!(
            std::fs::read(out_dir.join("summary.txt")).unwrap(),
            summary_bytes
        );

        let qa = crate::QaQueue::from_corridor_qa_json(
            artifacts.qa_json_path.as_ref().unwrap(),
            glam::DVec3::new(100.0, 200.0, 50.0),
        )
        .unwrap();
        assert_eq!(qa.flags.len(), 1);
        assert_eq!(qa.flags[0].layer, "POLE");
        assert_eq!(qa.flags[0].pos_local, [5.0, 10.0, 5.0]);

        let _ = std::fs::remove_file(&tmp_in);
        let _ = std::fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn canopy_subtitle_and_local_engine_launcher_detection() {
        assert_eq!(
            NarrowAiWorkflow::Canopy.subtitle(),
            "Individual tree crowns & dead snags -> GeoPackage, CSV, LAS 1.4 & 3D DXF"
        );
        let dir = std::env::temp_dir().join(format!("pcc_launcher_detect_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        assert!(detect_local_engine_launcher_in(std::slice::from_ref(&dir)).is_none());

        let nilabs_bin = dir.join("nilabs");
        std::fs::write(&nilabs_bin, b"#!/bin/sh\n").unwrap();
        let found = detect_local_engine_launcher_in(std::slice::from_ref(&dir)).unwrap();
        assert_eq!(found.0, nilabs_bin.to_string_lossy());
        assert_eq!(found.1, vec!["serve".to_string()]);

        // corridor-server takes precedence over nilabs when present.
        let cs_bin = dir.join("corridor-server");
        std::fs::write(&cs_bin, b"#!/bin/sh\n").unwrap();
        let found2 = detect_local_engine_launcher_in(std::slice::from_ref(&dir)).unwrap();
        assert_eq!(found2.0, cs_bin.to_string_lossy());
        assert!(found2.1.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
