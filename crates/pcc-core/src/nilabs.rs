pub use crate::nilabs_batch::{
    build_batch_items, preflight_narrow_ai, run_batch_fifo, BatchItemState, BatchQueueItem,
    NarrowAiPreflight,
};
use crate::{PccError, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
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
            Self::Canopy => "Individual tree crowns, trunks & heights -> 3D DXF + CSV",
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
            "corridor" | "corridor-linework" | "road" | "planimetrics" => Some(Self::Corridor),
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
            "auto" | "" => Some(Self::Auto),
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
    pub target: NarrowAiTarget,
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
        Self {
            local_url,
            cloud_url,
            token,
            target: NarrowAiTarget::Local,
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

fn is_loopback_url(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    let rest = lower
        .strip_prefix("http://")
        .or_else(|| lower.strip_prefix("https://"))
        .unwrap_or("");
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host_port = authority.rsplit('@').next().unwrap_or("");
    let host = if let Some(after) = host_port.strip_prefix('[') {
        after.split(']').next().unwrap_or("")
    } else {
        host_port.split(':').next().unwrap_or("")
    };
    matches!(host, "127.0.0.1" | "localhost" | "::1")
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
            "Refusing to send North Idaho Labs token over non-HTTPS remote URL".into(),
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
            let version = resp
                .body_mut()
                .read_json::<Value>()
                .ok()
                .and_then(|v| v.get("version").and_then(|s| s.as_str()).map(String::from));
            EngineHealth {
                reachable: true,
                is_local,
                endpoint,
                version,
            }
        }
        Err(_) => EngineHealth {
            reachable: false,
            is_local,
            endpoint,
            version: None,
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
    pub dxf_path: Option<PathBuf>,
    pub qa_json_path: Option<PathBuf>,
    pub receipt_path: Option<PathBuf>,
    pub message: String,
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
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(15)))
        .build()
        .new_agent();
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
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(15)))
        .build()
        .new_agent();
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

fn http_agent(timeout: Duration) -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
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
    validate_engine_url(base_url, !is_local || cfg.token.is_some())?;
    Ok((base_url, is_local))
}

struct SubmittedJob {
    endpoint: String,
    is_local: bool,
    filename: String,
    stem: String,
    body: Value,
}

fn post_narrow_ai_job(
    agent: &ureq::Agent,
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
    let endpoint = base_url.trim_end_matches('/').to_string();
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
    let mut req = agent
        .post(format!("{}/jobs", endpoint))
        .header("User-Agent", "pointcloudcraft/0.6");
    if let Some(tok) = &cfg.token {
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
        body,
    })
}

fn resolve_or_download_artifact(
    agent: &ureq::Agent,
    body: &Value,
    path_key: &str,
    url_key: &str,
    endpoint: &str,
    token: Option<&str>,
    dest: &Path,
) -> Result<Option<PathBuf>> {
    if let Some(pb) = body
        .get(path_key)
        .and_then(|v| v.as_str())
        .map(PathBuf::from)
    {
        if pb.is_file() {
            return Ok(Some(pb));
        }
    }
    let Some(raw_url) = body
        .get(url_key)
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return Ok(None);
    };
    let full_url = if raw_url.starts_with("http://") || raw_url.starts_with("https://") {
        raw_url.to_string()
    } else {
        format!(
            "{}/{}",
            endpoint.trim_end_matches('/'),
            raw_url.trim_start_matches('/')
        )
    };
    validate_engine_url(&full_url, token.is_some())?;
    let mut req = agent
        .get(&full_url)
        .header("User-Agent", "pointcloudcraft/0.6");
    if let Some(tok) = token {
        req = req.header("Authorization", format!("Bearer {}", tok));
    }
    let mut resp = req.call().map_err(|e| {
        PccError::InvalidData(format!("Artifact download failed ({}): {}", full_url, e))
    })?;
    let bytes = resp.body_mut().read_to_vec().map_err(|e| {
        PccError::InvalidData(format!("Artifact read failed ({}): {}", full_url, e))
    })?;
    std::fs::write(dest, bytes)?;
    Ok(Some(dest.to_path_buf()))
}

fn sleep_cancellable(duration: Duration, cancel: &AtomicBool) -> bool {
    let step = Duration::from_millis(25);
    let mut remaining = duration;
    while !remaining.is_zero() {
        if cancel.load(Ordering::Relaxed) {
            return true;
        }
        let chunk = remaining.min(step);
        std::thread::sleep(chunk);
        remaining = remaining.saturating_sub(chunk);
    }
    cancel.load(Ordering::Relaxed)
}

fn send_cancel_best_effort(agent: &ureq::Agent, endpoint: &str, job_id: &str, token: Option<&str>) {
    let mut req = agent
        .post(format!("{}/jobs/{}/cancel", endpoint, job_id))
        .header("User-Agent", "pointcloudcraft/0.6");
    if let Some(tok) = token {
        req = req.header("Authorization", format!("Bearer {}", tok));
    }
    if req.send_empty().is_err() {
        // Best-effort cancellation; local cancel token already halted polling.
    }
}

/// Submit a narrow AI extraction job (`POST /jobs`) using the North Idaho Labs Corridor/Canopy
/// API contract. Strictly refuses cloud fallback when `cfg.target == NarrowAiTarget::Local`.
pub fn submit_narrow_ai_job(
    cfg: &NarrowAiConfig,
    workflow: NarrowAiWorkflow,
    input_path: &Path,
) -> Result<NarrowAiJobOutcome> {
    let agent = http_agent(Duration::from_secs(30));
    let sub = post_narrow_ai_job(&agent, cfg, workflow, input_path)?;
    let job_id = sub
        .body
        .get("job_id")
        .or_else(|| sub.body.get("id"))
        .and_then(|v| v.as_str())
        .unwrap_or("pending")
        .to_string();
    let status = sub
        .body
        .get("status")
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

/// Run a full extraction job end-to-end: submit -> optional cloud upload -> poll with live
/// progress & mid-flight cancellation -> download/resolve DXF, QA flags, and `receipt.json`.
pub fn run_narrow_ai_extraction<F>(
    cfg: &NarrowAiConfig,
    workflow: NarrowAiWorkflow,
    input_path: &Path,
    output_dir: &Path,
    cancel: &AtomicBool,
    poll_interval: Duration,
    mut on_progress: F,
) -> Result<ExtractionArtifacts>
where
    F: FnMut(ExtractionProgress),
{
    if cancel.load(Ordering::Relaxed) {
        return Err(PccError::Cancelled(
            "Extraction cancelled before start".into(),
        ));
    }
    let agent = http_agent(Duration::from_secs(60));
    let sub = post_narrow_ai_job(&agent, cfg, workflow, input_path)?;
    let endpoint = sub.endpoint;
    let is_local = sub.is_local;
    let token_ref = cfg.token.as_deref();
    let mut body = sub.body;
    let job_id = body
        .get("job_id")
        .or_else(|| body.get("id"))
        .and_then(|v| v.as_str())
        .ok_or_else(|| PccError::InvalidData("Narrow AI engine response missing job_id".into()))?
        .to_string();

    on_progress(ExtractionProgress {
        job_id: job_id.clone(),
        stage: "submitted".into(),
        percent: Some(5.0),
        message: format!("Submitted {} (job {})", workflow.display_name(), job_id),
    });

    if !is_local {
        if let Some(upload_url) = body
            .get("upload_url")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if cancel.load(Ordering::Relaxed) {
                send_cancel_best_effort(&agent, &endpoint, &job_id, token_ref);
                return Err(PccError::Cancelled(format!("Job {} cancelled", job_id)));
            }
            validate_engine_url(upload_url, false)?;
            on_progress(ExtractionProgress {
                job_id: job_id.clone(),
                stage: "uploading".into(),
                percent: Some(15.0),
                message: format!("Uploading {} to Cloud GPU…", sub.filename),
            });
            let bytes = std::fs::read(input_path)?;
            agent
                .put(upload_url)
                .header("Content-Type", "application/octet-stream")
                .send(bytes)
                .map_err(|e| PccError::InvalidData(format!("Cloud upload failed: {}", e)))?;
            if cancel.load(Ordering::Relaxed) {
                send_cancel_best_effort(&agent, &endpoint, &job_id, token_ref);
                return Err(PccError::Cancelled(format!("Job {} cancelled", job_id)));
            }
            let mut start_req = agent
                .post(format!("{}/jobs/{}/start", endpoint, job_id))
                .header("User-Agent", "pointcloudcraft/0.6");
            if let Some(tok) = token_ref {
                start_req = start_req.header("Authorization", format!("Bearer {}", tok));
            }
            start_req
                .send_empty()
                .map_err(|e| PccError::InvalidData(format!("Failed to start job: {}", e)))?;
        }
    }

    let status_url = format!("{}/jobs/{}", endpoint, job_id);
    loop {
        let status = body
            .get("status")
            .and_then(|v| v.as_str())
            .unwrap_or("queued")
            .to_ascii_lowercase();
        let pct = body
            .get("progress")
            .or_else(|| body.get("percent"))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32);
        let stage = body
            .get("stage")
            .and_then(|v| v.as_str())
            .unwrap_or(&status)
            .to_string();
        let detail = body
            .get("message")
            .and_then(|v| v.as_str())
            .map(String::from)
            .unwrap_or_else(|| format!("{} · {}", workflow.display_name(), stage));

        on_progress(ExtractionProgress {
            job_id: job_id.clone(),
            stage,
            percent: pct,
            message: detail,
        });

        match status.as_str() {
            "completed" | "done" | "succeeded" => break,
            "failed" | "error" => {
                let reason = body
                    .get("error")
                    .or_else(|| body.get("message"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("Extraction job failed");
                return Err(PccError::InvalidData(reason.to_string()));
            }
            "cancelled" | "canceled" => {
                return Err(PccError::Cancelled(format!("Job {} cancelled", job_id)));
            }
            _ => {}
        }

        if sleep_cancellable(poll_interval, cancel) {
            send_cancel_best_effort(&agent, &endpoint, &job_id, token_ref);
            return Err(PccError::Cancelled(format!("Job {} cancelled", job_id)));
        }

        let mut poll_req = agent
            .get(&status_url)
            .header("User-Agent", "pointcloudcraft/0.6");
        if let Some(tok) = token_ref {
            poll_req = poll_req.header("Authorization", format!("Bearer {}", tok));
        }
        let mut poll_resp = poll_req
            .call()
            .map_err(|e| PccError::InvalidData(format!("Job poll failed: {}", e)))?;
        body = poll_resp
            .body_mut()
            .read_json()
            .map_err(|e| PccError::InvalidData(format!("Invalid poll JSON: {}", e)))?;
    }

    std::fs::create_dir_all(output_dir)?;
    let dxf_dest = output_dir.join(format!("{}_{}.dxf", sub.stem, job_id));
    let qa_dest = output_dir.join(format!("{}_{}_qa.json", sub.stem, job_id));
    let receipt_dest = dxf_dest.with_extension("receipt.json");

    let dxf_path = resolve_or_download_artifact(
        &agent, &body, "dxf_path", "dxf_url", &endpoint, token_ref, &dxf_dest,
    )?;
    let qa_json_path = resolve_or_download_artifact(
        &agent,
        &body,
        "qa_json_path",
        "qa_url",
        &endpoint,
        token_ref,
        &qa_dest,
    )?;
    let receipt_path = resolve_or_download_artifact(
        &agent,
        &body,
        "receipt_path",
        "receipt_url",
        &endpoint,
        token_ref,
        &receipt_dest,
    )?;

    Ok(ExtractionArtifacts {
        job_id: job_id.clone(),
        workflow,
        is_local,
        endpoint,
        dxf_path,
        qa_json_path,
        receipt_path,
        message: format!(
            "{} completed (job {}) on {} — drafting aid ready for licensed QA review",
            workflow.display_name(),
            job_id,
            if is_local {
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
    }

    #[test]
    fn local_target_refuses_cloud_fallback_when_local_unreachable() {
        let tmp = std::env::temp_dir().join("pcc_nilabs_local_refuse.laz");
        std::fs::write(&tmp, b"LASF_LOCAL_NDA").unwrap();

        // Bind a mock cloud server that would succeed if ever contacted.
        let cloud_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let cloud_port = cloud_listener.local_addr().unwrap().port();
        cloud_listener.set_nonblocking(true).unwrap();

        let cfg = NarrowAiConfig {
            local_url: "http://127.0.0.1:1/api/corridor".to_string(),
            cloud_url: format!("http://127.0.0.1:{}/api/corridor", cloud_port),
            token: Some("nilc_test_token".to_string()),
            target: NarrowAiTarget::Local,
        };
        let err = submit_narrow_ai_job(&cfg, NarrowAiWorkflow::Corridor, &tmp).unwrap_err();
        assert!(
            matches!(err, PccError::EngineUnavailable(_)),
            "expected EngineUnavailable, got: {:?}",
            err
        );
        assert!(err.to_string().contains("refusing cloud fallback"));
        // Verify cloud server was NEVER contacted.
        assert!(cloud_listener.accept().is_err());

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn mock_http_otp_extract_poll_download_and_midflight_cancel() {
        fn read_http_req(stream: &mut std::net::TcpStream) -> (String, Vec<u8>) {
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
            let mut body = vec![0u8; content_len];
            if content_len > 0 {
                std::io::Read::read_exact(&mut reader, &mut body).unwrap();
            }
            (req_line, body)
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

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let base = format!("http://127.0.0.1:{}/api/corridor", port);
        let base_srv = base.clone();

        let server = std::thread::spawn(move || {
            let mut poll_count = 0usize;
            let mut cancel_seen = false;
            // Flow 1: OTP request -> OTP verify -> POST /jobs -> PUT /upload -> POST /start -> 2x GET /jobs/j1 -> GET dxf -> GET qa -> GET receipt
            // Flow 2 (cancel): POST /jobs (j2) -> GET /jobs/j2 (running) -> POST /jobs/j2/cancel
            for _ in 0..13 {
                let (mut stream, _) = listener.accept().unwrap();
                let (req_line, _body) = read_http_req(&mut stream);
                if req_line.contains("/auth/otp/request") {
                    send_http(
                        &mut stream,
                        "application/json",
                        br#"{"message":"Code sent"}"#,
                    );
                } else if req_line.contains("/auth/otp/verify") {
                    send_http(
                        &mut stream,
                        "application/json",
                        br#"{"token":"nilc_otp_live_token","credits_remaining":3}"#,
                    );
                } else if req_line.starts_with("POST /api/corridor/jobs ") {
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
                    send_http(&mut stream, "application/json", br#"{"ok":true}"#);
                } else if req_line.contains("/jobs/job_cloud_1/start") {
                    send_http(&mut stream, "application/json", br#"{"status":"running"}"#);
                } else if req_line.starts_with("GET /api/corridor/jobs/job_cloud_1") {
                    poll_count += 1;
                    if poll_count == 1 {
                        send_http(
                            &mut stream,
                            "application/json",
                            br#"{"job_id":"job_cloud_1","status":"running","stage":"curbs","progress":60}"#,
                        );
                    } else {
                        let j = format!(
                            r#"{{"job_id":"job_cloud_1","status":"completed","progress":100,"dxf_url":"{}/artifacts/out.dxf","qa_url":"{}/artifacts/qa.json","receipt_url":"{}/artifacts/receipt.json"}}"#,
                            base_srv, base_srv, base_srv
                        );
                        send_http(&mut stream, "application/json", j.as_bytes());
                    }
                } else if req_line.contains("/artifacts/out.dxf") {
                    send_http(
                        &mut stream,
                        "application/octet-stream",
                        b"0\nSECTION\n0\nEOF\n",
                    );
                } else if req_line.contains("/artifacts/qa.json") {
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
            cancel_seen
        });

        // 1. OTP request -> verify
        let otp_req = request_cloud_otp(&base, "surveyor@example.com").unwrap();
        assert_eq!(otp_req.email, "surveyor@example.com");
        let otp_ver = verify_cloud_otp(&base, "surveyor@example.com", "123456").unwrap();
        assert_eq!(otp_ver.token, "nilc_otp_live_token");
        assert_eq!(otp_ver.credits_remaining, Some(3));

        // 2. Submit -> upload -> start -> poll -> DXF + QA + receipt download
        let tmp_in = std::env::temp_dir().join("pcc_mock_cloud_in.laz");
        let out_dir = std::env::temp_dir().join(format!("pcc_mock_out_{}", std::process::id()));
        std::fs::write(&tmp_in, b"LASF_CLOUD_TEST").unwrap();

        let cfg = NarrowAiConfig {
            local_url: "http://127.0.0.1:1/api/corridor".to_string(),
            cloud_url: base,
            token: Some(otp_ver.token),
            target: NarrowAiTarget::Cloud,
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
        assert!(artifacts.dxf_path.as_ref().is_some_and(|p| p.is_file()));
        assert!(artifacts.qa_json_path.as_ref().is_some_and(|p| p.is_file()));
        assert!(artifacts.receipt_path.as_ref().is_some_and(|p| p.is_file()));
        assert!(stages.iter().any(|s| s == "uploading"));
        assert!(stages.iter().any(|s| s == "curbs"));

        // 3. Mid-flight cancel token aborts polling and notifies /cancel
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

        let cancel_seen = server.join().unwrap();
        assert!(
            cancel_seen,
            "server should receive POST /jobs/job_cloud_2/cancel"
        );

        let _ = std::fs::remove_file(&tmp_in);
        let _ = std::fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn workflow_lookup_and_display_names_match_customer_facing_copy() {
        assert_eq!(
            NarrowAiWorkflow::from_str_loose("corridor"),
            Some(NarrowAiWorkflow::Corridor)
        );
        assert_eq!(
            NarrowAiWorkflow::from_str_loose("trees"),
            Some(NarrowAiWorkflow::Canopy)
        );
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

        let tmp = std::env::temp_dir().join("pcc_nilabs_test.laz");
        std::fs::write(&tmp, b"LASF_DUMMY").unwrap();

        let cfg = NarrowAiConfig {
            local_url: format!("http://127.0.0.1:{}/api/corridor", port),
            cloud_url: DEFAULT_CLOUD_ENGINE_URL.to_string(),
            token: None,
            target: NarrowAiTarget::Local,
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
            target: NarrowAiTarget::Local,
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
            target: NarrowAiTarget::Local,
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
}
