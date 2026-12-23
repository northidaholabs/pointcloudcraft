use crate::nilabs::{
    http_agent, is_loopback_url, post_narrow_ai_job, same_origin, validate_engine_url,
    validate_job_id, ExtractionArtifacts, ExtractionProgress, NarrowAiConfig, NarrowAiWorkflow,
};
use crate::{PccError, Result};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const MAX_ARTIFACT_DOWNLOAD_BYTES: u64 = 256 * 1024 * 1024;
const MAX_POLL_DURATION: Duration = Duration::from_secs(3600);

struct CancellableFileReader<'a> {
    inner: std::fs::File,
    cancel: &'a AtomicBool,
}

impl std::io::Read for CancellableFileReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "Upload cancelled",
            ));
        }
        self.inner.read(buf)
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_or_download_artifact(
    body: &Value,
    path_key: &str,
    url_key: &str,
    endpoint: &str,
    is_local: bool,
    token: Option<&str>,
    dest: &Path,
) -> Result<Option<PathBuf>> {
    // Only trust server-supplied local filesystem paths when talking to the Local Engine.
    if is_local {
        if let Some(pb) = body
            .get(path_key)
            .and_then(|v| v.as_str())
            .map(PathBuf::from)
        {
            if pb.is_file() {
                return Ok(Some(pb));
            }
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
    validate_engine_url(&full_url, !is_local)?;
    let agent = http_agent(Duration::from_secs(120), !is_loopback_url(&full_url), 3);
    let mut req = agent
        .get(&full_url)
        .header("User-Agent", "pointcloudcraft/0.6");
    // Only attach Bearer token when talking to cloud AND origin matches the API endpoint.
    if !is_local && same_origin(&full_url, endpoint) {
        if let Some(tok) = token {
            req = req.header("Authorization", format!("Bearer {}", tok));
        }
    }
    let mut resp = req.call().map_err(|e| {
        PccError::InvalidData(format!("Artifact download failed ({}): {}", full_url, e))
    })?;
    let mut limited =
        std::io::Read::take(resp.body_mut().as_reader(), MAX_ARTIFACT_DOWNLOAD_BYTES + 1);
    let mut file = std::fs::File::create(dest)?;
    let written = std::io::copy(&mut limited, &mut file)?;
    if written > MAX_ARTIFACT_DOWNLOAD_BYTES {
        drop(file);
        if std::fs::remove_file(dest).is_err() {
            // Best-effort cleanup of oversized download.
        }
        return Err(PccError::InvalidData(format!(
            "Artifact exceeded maximum size limit ({} MiB)",
            MAX_ARTIFACT_DOWNLOAD_BYTES / (1024 * 1024)
        )));
    }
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

fn send_cancel_best_effort(endpoint: &str, job_id: &str, is_local: bool, token: Option<&str>) {
    let url = format!("{}/jobs/{}/cancel", endpoint, job_id);
    let agent = http_agent(Duration::from_secs(10), !is_loopback_url(&url), 0);
    let mut req = agent.post(&url).header("User-Agent", "pointcloudcraft/0.6");
    if !is_local {
        if let Some(tok) = token {
            req = req.header("Authorization", format!("Bearer {}", tok));
        }
    }
    if req.send_empty().is_err() {
        // Best-effort cancellation; local cancel token already halted polling.
    }
}

/// Run a full extraction job end-to-end: submit -> optional streaming cloud upload -> poll with
/// live progress & mid-flight cancellation -> download/resolve DXF, QA flags, and `receipt.json`.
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
    let sub = post_narrow_ai_job(cfg, workflow, input_path)?;
    let endpoint = sub.endpoint;
    let is_local = sub.is_local;
    let token_ref = if is_local { None } else { cfg.token.as_deref() };
    let mut body = sub.body;
    let raw_job_id = body
        .get("job_id")
        .or_else(|| body.get("id"))
        .and_then(|v| v.as_str())
        .ok_or_else(|| PccError::InvalidData("Narrow AI engine response missing job_id".into()))?;
    let job_id = validate_job_id(raw_job_id)?;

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
                send_cancel_best_effort(&endpoint, &job_id, is_local, token_ref);
                return Err(PccError::Cancelled(format!("Job {} cancelled", job_id)));
            }
            // Enforce HTTPS for any non-loopback upload_url (never upload NDA scans in cleartext).
            validate_engine_url(upload_url, true)?;
            on_progress(ExtractionProgress {
                job_id: job_id.clone(),
                stage: "uploading".into(),
                percent: Some(15.0),
                message: format!("Uploading {} to Cloud GPU…", sub.filename),
            });
            let upload_agent = ureq::Agent::config_builder()
                .https_only(!is_loopback_url(upload_url))
                .max_redirects(0)
                .timeout_connect(Some(Duration::from_secs(15)))
                .timeout_send_body(Some(Duration::from_secs(600)))
                .timeout_recv_response(Some(Duration::from_secs(60)))
                .build()
                .new_agent();
            let file = std::fs::File::open(input_path)?;
            let mut reader = CancellableFileReader {
                inner: file,
                cancel,
            };
            let upload_res = upload_agent
                .put(upload_url)
                .header("Content-Type", "application/octet-stream")
                .header("Content-Length", sub.size_bytes.to_string())
                .send(ureq::SendBody::from_reader(&mut reader));
            if cancel.load(Ordering::Relaxed) {
                send_cancel_best_effort(&endpoint, &job_id, is_local, token_ref);
                return Err(PccError::Cancelled(format!("Job {} cancelled", job_id)));
            }
            upload_res.map_err(|e| PccError::InvalidData(format!("Cloud upload failed: {}", e)))?;

            let start_url = format!("{}/jobs/{}/start", endpoint, job_id);
            let start_agent = http_agent(Duration::from_secs(30), !is_loopback_url(&start_url), 0);
            let mut start_req = start_agent
                .post(&start_url)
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
    let poll_agent = http_agent(Duration::from_secs(30), !is_loopback_url(&status_url), 0);
    let poll_started = Instant::now();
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

        if poll_started.elapsed() >= MAX_POLL_DURATION {
            return Err(PccError::InvalidData(format!(
                "Job {} timed out waiting for completion",
                job_id
            )));
        }

        if sleep_cancellable(poll_interval, cancel) {
            send_cancel_best_effort(&endpoint, &job_id, is_local, token_ref);
            return Err(PccError::Cancelled(format!("Job {} cancelled", job_id)));
        }

        let mut poll_req = poll_agent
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
        &body, "dxf_path", "dxf_url", &endpoint, is_local, token_ref, &dxf_dest,
    )?;
    let qa_json_path = resolve_or_download_artifact(
        &body,
        "qa_json_path",
        "qa_url",
        &endpoint,
        is_local,
        token_ref,
        &qa_dest,
    )?;
    let receipt_path = resolve_or_download_artifact(
        &body,
        "receipt_path",
        "receipt_url",
        &endpoint,
        is_local,
        token_ref,
        &receipt_dest,
    )?;

    Ok(ExtractionArtifacts {
        job_id: job_id.clone(),
        workflow,
        is_local,
        endpoint,
        source_path: input_path.to_path_buf(),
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
