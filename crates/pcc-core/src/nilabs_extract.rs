use crate::nilabs::{
    http_agent, is_loopback_url, post_narrow_ai_job, same_origin, validate_engine_url,
    validate_job_id, ExtractionArtifacts, ExtractionProgress, NarrowAiConfig, NarrowAiWorkflow,
};
use crate::{PccError, Result};
use flate2::read::DeflateDecoder;
use flate2::Crc;
use serde_json::Value;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const MAX_ARTIFACT_DOWNLOAD_BYTES: u64 = 256 * 1024 * 1024;
const MAX_ZIP_ENTRIES: usize = 512;
const MAX_ZIP_ENTRY_UNCOMPRESSED_BYTES: u64 = 256 * 1024 * 1024;
const MAX_ZIP_TOTAL_UNCOMPRESSED_BYTES: u64 = 512 * 1024 * 1024;
const MAX_POLL_DURATION: Duration = Duration::from_secs(3600);

const ZIP_EOCD_SIG: u32 = 0x0605_4b50;
const ZIP_CDFH_SIG: u32 = 0x0201_4b50;
const ZIP_LFH_SIG: u32 = 0x0403_4b50;
const ZIP_METHOD_STORED: u16 = 0;
const ZIP_METHOD_DEFLATE: u16 = 8;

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

fn resolve_url(endpoint: &str, raw_url: &str) -> String {
    if raw_url.starts_with("http://") || raw_url.starts_with("https://") {
        raw_url.to_string()
    } else {
        format!(
            "{}/{}",
            endpoint.trim_end_matches('/'),
            raw_url.trim_start_matches('/')
        )
    }
}

fn download_url_to_path(
    raw_url: &str,
    endpoint: &str,
    is_local: bool,
    token: Option<&str>,
    dest: &Path,
) -> Result<PathBuf> {
    let full_url = resolve_url(endpoint, raw_url);
    validate_engine_url(&full_url, !is_local)?;
    let agent = http_agent(Duration::from_secs(120), !is_loopback_url(&full_url), 3);
    let mut req = agent
        .get(&full_url)
        .header("User-Agent", "pointcloudcraft/0.6");
    // Only attach Bearer token when origin matches the API endpoint (never to cross-origin CDN URLs).
    if same_origin(&full_url, endpoint) {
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
    Ok(dest.to_path_buf())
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
    download_url_to_path(raw_url, endpoint, is_local, token, dest).map(Some)
}

fn read_u16_le(data: &[u8], offset: usize) -> Result<u16> {
    let bytes: [u8; 2] = data
        .get(offset..offset + 2)
        .ok_or_else(|| PccError::InvalidData("Truncated ZIP archive".into()))?
        .try_into()
        .map_err(|_| PccError::InvalidData("Truncated ZIP archive".into()))?;
    Ok(u16::from_le_bytes(bytes))
}

fn read_u32_le(data: &[u8], offset: usize) -> Result<u32> {
    let bytes: [u8; 4] = data
        .get(offset..offset + 4)
        .ok_or_else(|| PccError::InvalidData("Truncated ZIP archive".into()))?
        .try_into()
        .map_err(|_| PccError::InvalidData("Truncated ZIP archive".into()))?;
    Ok(u32::from_le_bytes(bytes))
}

/// Sanitize a ZIP entry path to prevent zip-slip / path traversal attacks.
fn sanitize_zip_entry_path(raw: &str) -> Result<PathBuf> {
    if raw.is_empty()
        || raw.starts_with('/')
        || raw.starts_with('\\')
        || raw.chars().any(|c| c == '\0' || c.is_control())
    {
        return Err(PccError::InvalidData(format!(
            "Unsafe ZIP entry path rejected: {:?}",
            raw
        )));
    }
    let mut clean = PathBuf::new();
    for part in raw.split(['/', '\\']) {
        if part.is_empty() || part == "." || part == ".." || part.contains(':') {
            return Err(PccError::InvalidData(format!(
                "Unsafe ZIP entry path rejected: {:?}",
                raw
            )));
        }
        clean.push(part);
    }
    if clean.as_os_str().is_empty() {
        return Err(PccError::InvalidData(format!(
            "Empty ZIP entry path rejected: {:?}",
            raw
        )));
    }
    Ok(clean)
}

/// Safely extract a ZIP archive (Stored method 0 and Deflate method 8) into `output_dir`,
/// reading from the End of Central Directory and Central Directory so data-descriptor
/// entries work reliably. Enforces path sanitization and per-file / total decompressed limits.
pub(crate) fn extract_zip_bytes_with_limits(
    data: &[u8],
    output_dir: &Path,
    max_entry_bytes: u64,
    max_total_bytes: u64,
) -> Result<Vec<PathBuf>> {
    if data.len() < 22 {
        return Err(PccError::InvalidData(
            "Invalid ZIP archive: too small for End of Central Directory".into(),
        ));
    }
    let min_eocd_pos = data.len().saturating_sub(22 + 65_535);
    let mut eocd_pos = None;
    for pos in (min_eocd_pos..=data.len() - 22).rev() {
        if read_u32_le(data, pos)? == ZIP_EOCD_SIG {
            let comment_len = read_u16_le(data, pos + 20)? as usize;
            if pos + 22 + comment_len == data.len() {
                eocd_pos = Some(pos);
                break;
            }
        }
    }
    let eocd = eocd_pos.ok_or_else(|| {
        PccError::InvalidData("Invalid ZIP archive: End of Central Directory not found".into())
    })?;

    let disk_num = read_u16_le(data, eocd + 4)?;
    let cd_disk = read_u16_le(data, eocd + 6)?;
    let entries_disk = read_u16_le(data, eocd + 8)?;
    let total_entries = read_u16_le(data, eocd + 10)?;
    let cd_size = read_u32_le(data, eocd + 12)?;
    let cd_offset = read_u32_le(data, eocd + 16)?;

    if disk_num != 0 || cd_disk != 0 || entries_disk != total_entries {
        return Err(PccError::InvalidData(
            "Multi-disk ZIP archives are not supported".into(),
        ));
    }
    if total_entries == u16::MAX || cd_size == u32::MAX || cd_offset == u32::MAX {
        return Err(PccError::InvalidData(
            "ZIP64 archives are not supported".into(),
        ));
    }
    if (total_entries as usize) > MAX_ZIP_ENTRIES {
        return Err(PccError::InvalidData(format!(
            "ZIP archive exceeds maximum entry count ({})",
            MAX_ZIP_ENTRIES
        )));
    }

    let cd_start = cd_offset as usize;
    let cd_end = cd_start
        .checked_add(cd_size as usize)
        .filter(|&end| end <= eocd)
        .ok_or_else(|| {
            PccError::InvalidData("Invalid ZIP archive: Central Directory out of bounds".into())
        })?;

    std::fs::create_dir_all(output_dir)?;

    let mut extracted = Vec::new();
    let mut total_written: u64 = 0;
    let mut cursor = cd_start;

    for _ in 0..total_entries {
        if cursor + 46 > cd_end || read_u32_le(data, cursor)? != ZIP_CDFH_SIG {
            return Err(PccError::InvalidData(
                "Invalid ZIP archive: malformed Central Directory entry".into(),
            ));
        }
        let method = read_u16_le(data, cursor + 10)?;
        let expected_crc = read_u32_le(data, cursor + 16)?;
        let compressed_size = read_u32_le(data, cursor + 20)? as usize;
        let uncompressed_size = read_u32_le(data, cursor + 24)? as u64;
        let name_len = read_u16_le(data, cursor + 28)? as usize;
        let extra_len = read_u16_le(data, cursor + 30)? as usize;
        let comment_len = read_u16_le(data, cursor + 32)? as usize;
        let lfh_offset = read_u32_le(data, cursor + 42)? as usize;

        let name_start = cursor + 46;
        let name_end = name_start
            .checked_add(name_len)
            .filter(|&e| e <= cd_end)
            .ok_or_else(|| {
                PccError::InvalidData("Invalid ZIP archive: entry filename out of bounds".into())
            })?;
        let next_cursor = name_end
            .checked_add(extra_len)
            .and_then(|v| v.checked_add(comment_len))
            .filter(|&e| e <= cd_end)
            .ok_or_else(|| {
                PccError::InvalidData("Invalid ZIP archive: entry metadata out of bounds".into())
            })?;
        let raw_name = std::str::from_utf8(&data[name_start..name_end])
            .map_err(|_| PccError::InvalidData("ZIP entry filename is not valid UTF-8".into()))?;
        cursor = next_cursor;

        if raw_name.ends_with('/') || raw_name.ends_with('\\') {
            continue;
        }

        let rel_path = sanitize_zip_entry_path(raw_name)?;
        if uncompressed_size > max_entry_bytes {
            return Err(PccError::InvalidData(format!(
                "ZIP entry '{}' exceeds per-file decompressed size limit ({} bytes)",
                raw_name, max_entry_bytes
            )));
        }
        if total_written.saturating_add(uncompressed_size) > max_total_bytes {
            return Err(PccError::InvalidData(format!(
                "ZIP archive exceeds total decompressed size limit ({} bytes)",
                max_total_bytes
            )));
        }

        if lfh_offset.checked_add(30).is_none_or(|e| e > data.len())
            || read_u32_le(data, lfh_offset)? != ZIP_LFH_SIG
        {
            return Err(PccError::InvalidData(format!(
                "Invalid ZIP archive: bad Local File Header for '{}'",
                raw_name
            )));
        }
        let lfh_name_len = read_u16_le(data, lfh_offset + 26)? as usize;
        let lfh_extra_len = read_u16_le(data, lfh_offset + 28)? as usize;
        let payload_start = lfh_offset
            .checked_add(30)
            .and_then(|v| v.checked_add(lfh_name_len))
            .and_then(|v| v.checked_add(lfh_extra_len))
            .ok_or_else(|| {
                PccError::InvalidData("Invalid ZIP archive: Local File Header overflow".into())
            })?;
        let payload_end = payload_start
            .checked_add(compressed_size)
            .filter(|&e| e <= data.len())
            .ok_or_else(|| {
                PccError::InvalidData(format!(
                    "Invalid ZIP archive: payload out of bounds for '{}'",
                    raw_name
                ))
            })?;
        let compressed = &data[payload_start..payload_end];

        let dest = output_dir.join(&rel_path);
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let remaining_total = max_total_bytes.saturating_sub(total_written);
        let entry_cap = max_entry_bytes.min(remaining_total);

        let write_res: Result<u64> = (|| {
            let mut out_file = std::fs::File::create(&dest)?;
            let mut crc = Crc::new();
            let written: u64 = match method {
                ZIP_METHOD_STORED => {
                    if (compressed.len() as u64) != uncompressed_size {
                        return Err(PccError::InvalidData(format!(
                            "ZIP stored entry '{}' size mismatch",
                            raw_name
                        )));
                    }
                    if (compressed.len() as u64) > entry_cap {
                        return Err(PccError::InvalidData(format!(
                            "ZIP entry '{}' exceeds decompressed size limit",
                            raw_name
                        )));
                    }
                    crc.update(compressed);
                    out_file.write_all(compressed)?;
                    compressed.len() as u64
                }
                ZIP_METHOD_DEFLATE => {
                    let mut decoder = DeflateDecoder::new(compressed);
                    let mut buf = [0u8; 64 * 1024];
                    let mut entry_written: u64 = 0;
                    loop {
                        let n = decoder.read(&mut buf).map_err(|e| {
                            PccError::InvalidData(format!(
                                "Failed to decompress ZIP entry '{}': {}",
                                raw_name, e
                            ))
                        })?;
                        if n == 0 {
                            break;
                        }
                        entry_written = entry_written.saturating_add(n as u64);
                        if entry_written > entry_cap {
                            return Err(PccError::InvalidData(format!(
                                "ZIP entry '{}' exceeded decompressed size limit",
                                raw_name
                            )));
                        }
                        crc.update(&buf[..n]);
                        out_file.write_all(&buf[..n])?;
                    }
                    entry_written
                }
                other => {
                    return Err(PccError::InvalidData(format!(
                        "Unsupported ZIP compression method {} for '{}'",
                        other, raw_name
                    )));
                }
            };

            if written != uncompressed_size {
                return Err(PccError::InvalidData(format!(
                    "ZIP entry '{}' decompressed size mismatch (expected {}, got {})",
                    raw_name, uncompressed_size, written
                )));
            }
            if crc.sum() != expected_crc {
                return Err(PccError::InvalidData(format!(
                    "ZIP entry '{}' CRC-32 mismatch",
                    raw_name
                )));
            }
            Ok(written)
        })();

        match write_res {
            Ok(written) => {
                total_written = total_written.saturating_add(written);
                extracted.push(dest);
            }
            Err(e) => {
                if std::fs::remove_file(&dest).is_err() {
                    // Best-effort cleanup of partial or corrupted file.
                }
                return Err(e);
            }
        }
    }

    Ok(extracted)
}

#[derive(Default)]
struct ClassifiedArtifacts {
    dxf_path: Option<PathBuf>,
    qa_json_path: Option<PathBuf>,
    receipt_path: Option<PathBuf>,
    asprs_grid_path: Option<PathBuf>,
    gpkg_path: Option<PathBuf>,
    csv_path: Option<PathBuf>,
}

fn classify_extracted_artifacts(extracted: &[PathBuf]) -> ClassifiedArtifacts {
    let mut out = ClassifiedArtifacts::default();
    for path in extracted {
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        if out.dxf_path.is_none() && lower.ends_with(".dxf") {
            out.dxf_path = Some(path.clone());
        } else if out.receipt_path.is_none()
            && (lower == "receipt.json" || lower.ends_with(".receipt.json"))
        {
            out.receipt_path = Some(path.clone());
        } else if out.qa_json_path.is_none()
            && lower != "receipt.json"
            && !lower.ends_with(".receipt.json")
            && (lower.ends_with("-qa.json")
                || lower.ends_with("_qa.json")
                || (lower.starts_with("qa") && lower.ends_with(".json")))
        {
            out.qa_json_path = Some(path.clone());
        } else if out.asprs_grid_path.is_none()
            && (lower.ends_with("-asprs-grid.bin")
                || lower.ends_with("_asprs_grid.bin")
                || lower == "asprs-grid.bin")
        {
            out.asprs_grid_path = Some(path.clone());
        } else if out.gpkg_path.is_none() && lower.ends_with(".gpkg") {
            out.gpkg_path = Some(path.clone());
        } else if out.csv_path.is_none() && lower.ends_with(".csv") {
            out.csv_path = Some(path.clone());
        }
    }
    out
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

/// Run a full extraction job end-to-end: submit -> streaming upload + `/start` whenever
/// `upload_url` is returned -> poll with live progress & mid-flight cancellation ->
/// download/unzip or resolve DXF, QA flags, and `receipt.json`.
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
    let token_ref = if is_local {
        cfg.local_token.as_deref()
    } else {
        cfg.token.as_deref()
    };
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

    if let Some(raw_upload_url) = body
        .get("upload_url")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if cancel.load(Ordering::Relaxed) {
            send_cancel_best_effort(&endpoint, &job_id, is_local, token_ref);
            return Err(PccError::Cancelled(format!("Job {} cancelled", job_id)));
        }
        let upload_url = resolve_url(&endpoint, raw_upload_url);
        // Enforce HTTPS for non-loopback cloud uploads while allowing local loopback HTTP.
        validate_engine_url(&upload_url, !is_local)?;
        on_progress(ExtractionProgress {
            job_id: job_id.clone(),
            stage: "uploading".into(),
            percent: Some(15.0),
            message: format!(
                "Uploading {} to {}…",
                sub.filename,
                if is_local {
                    "Local Engine"
                } else {
                    "Cloud GPU"
                }
            ),
        });
        let upload_agent = ureq::Agent::config_builder()
            .https_only(!is_loopback_url(&upload_url))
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
        let mut upload_req = upload_agent
            .put(&upload_url)
            .header("Content-Type", "application/octet-stream")
            .header("Content-Length", sub.size_bytes.to_string());
        if is_local && same_origin(&upload_url, &endpoint) {
            if let Some(tok) = token_ref {
                upload_req = upload_req.header("Authorization", format!("Bearer {}", tok));
            }
        }
        let upload_res = upload_req.send(ureq::SendBody::from_reader(&mut reader));
        if cancel.load(Ordering::Relaxed) {
            send_cancel_best_effort(&endpoint, &job_id, is_local, token_ref);
            return Err(PccError::Cancelled(format!("Job {} cancelled", job_id)));
        }
        upload_res.map_err(|e| PccError::InvalidData(format!("Upload failed: {}", e)))?;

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

    let status_url = format!("{}/jobs/{}", endpoint, job_id);
    let poll_agent = http_agent(Duration::from_secs(30), !is_loopback_url(&status_url), 0);
    let poll_started = Instant::now();
    loop {
        let status = body
            .get("status")
            .or_else(|| body.get("state"))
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
            "completed" | "done" | "succeeded" | "finished" => break,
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

    let mut classified = ClassifiedArtifacts::default();

    if let Some(download_url) = body
        .get("download_url")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let zip_tmp = output_dir.join(format!(".{}_{}.zip.tmp", sub.stem, job_id));
        let dl_res = download_url_to_path(download_url, &endpoint, is_local, token_ref, &zip_tmp);
        let extract_res = dl_res.and_then(|zp| {
            let zip_bytes = std::fs::read(&zp)?;
            extract_zip_bytes_with_limits(
                &zip_bytes,
                output_dir,
                MAX_ZIP_ENTRY_UNCOMPRESSED_BYTES,
                MAX_ZIP_TOTAL_UNCOMPRESSED_BYTES,
            )
        });
        if std::fs::remove_file(&zip_tmp).is_err() {
            // Best-effort cleanup of temporary downloaded archive.
        }
        let extracted = extract_res?;
        classified = classify_extracted_artifacts(&extracted);
    }

    let dxf_dest = output_dir.join(format!("{}_{}.dxf", sub.stem, job_id));
    let qa_dest = output_dir.join(format!("{}_{}_qa.json", sub.stem, job_id));
    let receipt_dest = dxf_dest.with_extension("receipt.json");
    let asprs_dest = output_dir.join(format!("{}_{}-asprs-grid.bin", sub.stem, job_id));
    let gpkg_dest = output_dir.join(format!("{}_{}.gpkg", sub.stem, job_id));
    let csv_dest = output_dir.join(format!("{}_{}.csv", sub.stem, job_id));

    if classified.dxf_path.is_none() {
        classified.dxf_path = resolve_or_download_artifact(
            &body, "dxf_path", "dxf_url", &endpoint, is_local, token_ref, &dxf_dest,
        )?;
    }
    if classified.qa_json_path.is_none() {
        classified.qa_json_path = resolve_or_download_artifact(
            &body,
            "qa_json_path",
            "qa_url",
            &endpoint,
            is_local,
            token_ref,
            &qa_dest,
        )?;
    }
    if classified.receipt_path.is_none() {
        classified.receipt_path = resolve_or_download_artifact(
            &body,
            "receipt_path",
            "receipt_url",
            &endpoint,
            is_local,
            token_ref,
            &receipt_dest,
        )?;
    }
    if classified.asprs_grid_path.is_none() {
        classified.asprs_grid_path = resolve_or_download_artifact(
            &body,
            "asprs_grid_path",
            "asprs_grid_url",
            &endpoint,
            is_local,
            token_ref,
            &asprs_dest,
        )?;
    }
    if classified.gpkg_path.is_none() {
        classified.gpkg_path = resolve_or_download_artifact(
            &body,
            "gpkg_path",
            "gpkg_url",
            &endpoint,
            is_local,
            token_ref,
            &gpkg_dest,
        )?;
    }
    if classified.csv_path.is_none() {
        classified.csv_path = resolve_or_download_artifact(
            &body, "csv_path", "csv_url", &endpoint, is_local, token_ref, &csv_dest,
        )?;
    }

    Ok(ExtractionArtifacts {
        job_id: job_id.clone(),
        workflow,
        is_local,
        endpoint,
        source_path: input_path.to_path_buf(),
        dxf_path: classified.dxf_path,
        qa_json_path: classified.qa_json_path,
        receipt_path: classified.receipt_path,
        asprs_grid_path: classified.asprs_grid_path,
        gpkg_path: classified.gpkg_path,
        csv_path: classified.csv_path,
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
pub(crate) mod tests {
    use super::*;
    use flate2::write::DeflateEncoder;
    use flate2::Compression;

    pub(crate) fn build_test_zip(entries: &[(&str, &[u8], u16, bool)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();

        for &(name, content, method, use_data_descriptor) in entries {
            let lfh_offset = out.len() as u32;
            let mut crc = Crc::new();
            crc.update(content);
            let crc32 = crc.sum();

            let compressed = match method {
                ZIP_METHOD_STORED => content.to_vec(),
                ZIP_METHOD_DEFLATE => {
                    let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
                    enc.write_all(content).unwrap();
                    enc.finish().unwrap()
                }
                _ => panic!("unsupported test method"),
            };

            let flags: u16 = if use_data_descriptor { 0x0008 } else { 0 };
            let name_bytes = name.as_bytes();
            let lfh_crc = if use_data_descriptor { 0 } else { crc32 };
            let lfh_comp = if use_data_descriptor {
                0
            } else {
                compressed.len() as u32
            };
            let lfh_uncomp = if use_data_descriptor {
                0
            } else {
                content.len() as u32
            };

            // Local File Header
            out.extend_from_slice(&ZIP_LFH_SIG.to_le_bytes());
            out.extend_from_slice(&20u16.to_le_bytes()); // version needed
            out.extend_from_slice(&flags.to_le_bytes());
            out.extend_from_slice(&method.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // mod time
            out.extend_from_slice(&0u16.to_le_bytes()); // mod date
            out.extend_from_slice(&lfh_crc.to_le_bytes());
            out.extend_from_slice(&lfh_comp.to_le_bytes());
            out.extend_from_slice(&lfh_uncomp.to_le_bytes());
            out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // extra len
            out.extend_from_slice(name_bytes);
            out.extend_from_slice(&compressed);

            if use_data_descriptor {
                out.extend_from_slice(&0x0807_4b50u32.to_le_bytes());
                out.extend_from_slice(&crc32.to_le_bytes());
                out.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
                out.extend_from_slice(&(content.len() as u32).to_le_bytes());
            }

            // Central Directory File Header
            cd.extend_from_slice(&ZIP_CDFH_SIG.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes()); // version made by
            cd.extend_from_slice(&20u16.to_le_bytes()); // version needed
            cd.extend_from_slice(&flags.to_le_bytes());
            cd.extend_from_slice(&method.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes()); // mod time
            cd.extend_from_slice(&0u16.to_le_bytes()); // mod date
            cd.extend_from_slice(&crc32.to_le_bytes());
            cd.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(content.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes()); // extra len
            cd.extend_from_slice(&0u16.to_le_bytes()); // comment len
            cd.extend_from_slice(&0u16.to_le_bytes()); // disk start
            cd.extend_from_slice(&0u16.to_le_bytes()); // internal attr
            cd.extend_from_slice(&0u32.to_le_bytes()); // external attr
            cd.extend_from_slice(&lfh_offset.to_le_bytes());
            cd.extend_from_slice(name_bytes);
        }

        let cd_offset = out.len() as u32;
        let cd_size = cd.len() as u32;
        out.extend_from_slice(&cd);

        // End of Central Directory
        let count = entries.len() as u16;
        out.extend_from_slice(&ZIP_EOCD_SIG.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // disk num
        out.extend_from_slice(&0u16.to_le_bytes()); // cd disk
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // comment len
        out
    }

    #[test]
    fn zip_extracts_stored_deflate_and_data_descriptor_entries() {
        let dir = std::env::temp_dir().join(format!("pcc_zip_ok_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let zip_bytes = build_test_zip(&[
            (
                "scan.dxf",
                b"0\nSECTION\n0\nEOF\n",
                ZIP_METHOD_DEFLATE,
                true,
            ),
            (
                "scan-qa.json",
                br#"{"flagged":[]}"#,
                ZIP_METHOD_STORED,
                false,
            ),
            (
                "receipt.json",
                br#"{"schema":"nilabs-receipt/v1","status":"ok"}"#,
                ZIP_METHOD_DEFLATE,
                false,
            ),
            ("scan-asprs-grid.bin", b"PCCASPR1", ZIP_METHOD_STORED, false),
            ("summary.txt", b"ok\n", ZIP_METHOD_STORED, true),
        ]);

        let extracted =
            extract_zip_bytes_with_limits(&zip_bytes, &dir, 1024 * 1024, 2 * 1024 * 1024).unwrap();
        assert_eq!(extracted.len(), 5);

        let c = classify_extracted_artifacts(&extracted);
        assert_eq!(c.dxf_path.as_ref().unwrap(), &dir.join("scan.dxf"));
        assert_eq!(c.qa_json_path.as_ref().unwrap(), &dir.join("scan-qa.json"));
        assert_eq!(c.receipt_path.as_ref().unwrap(), &dir.join("receipt.json"));
        assert_eq!(
            c.asprs_grid_path.as_ref().unwrap(),
            &dir.join("scan-asprs-grid.bin")
        );
        assert_eq!(
            std::fs::read(dir.join("scan.dxf")).unwrap(),
            b"0\nSECTION\n0\nEOF\n"
        );
        assert_eq!(std::fs::read(dir.join("summary.txt")).unwrap(), b"ok\n");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn zip_rejects_zip_slip_and_path_traversal() {
        let dir = std::env::temp_dir().join(format!("pcc_zip_slip_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        for bad_name in [
            "../evil.dxf",
            "sub/../../evil.dxf",
            "/etc/passwd",
            "\\windows\\system32\\cmd.exe",
            "C:evil.dxf",
        ] {
            let zip_bytes = build_test_zip(&[(bad_name, b"boom", ZIP_METHOD_STORED, false)]);
            let err = extract_zip_bytes_with_limits(&zip_bytes, &dir, 1024, 2048).unwrap_err();
            assert!(
                err.to_string().contains("Unsafe ZIP entry path"),
                "expected zip-slip rejection for {:?}, got: {}",
                bad_name,
                err
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn zip_enforces_per_file_and_total_decompressed_size_caps() {
        let dir = std::env::temp_dir().join(format!("pcc_zip_cap_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let big_payload = vec![b'A'; 4096];
        let zip_per_file = build_test_zip(&[("bomb.dxf", &big_payload, ZIP_METHOD_DEFLATE, false)]);
        let err1 = extract_zip_bytes_with_limits(&zip_per_file, &dir, 1024, 10_000).unwrap_err();
        assert!(err1.to_string().contains("size limit"), "got: {}", err1);

        let chunk = vec![b'B'; 600];
        let zip_total = build_test_zip(&[
            ("a.txt", &chunk, ZIP_METHOD_DEFLATE, false),
            ("b.txt", &chunk, ZIP_METHOD_DEFLATE, false),
        ]);
        let err2 = extract_zip_bytes_with_limits(&zip_total, &dir, 1000, 1000).unwrap_err();
        assert!(err2.to_string().contains("size limit"), "got: {}", err2);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn canopy_zip_preserves_gpkg_csv_trees_json_and_las_deliverables() {
        let dir = std::env::temp_dir().join(format!("pcc_canopy_zip_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let zip_bytes = build_test_zip(&[
            (
                "trees.dxf",
                b"0\nSECTION\n0\nEOF\n",
                ZIP_METHOD_DEFLATE,
                false,
            ),
            ("trees.gpkg", b"SQLite format 3\0", ZIP_METHOD_STORED, false),
            (
                "trees.csv",
                b"tree_id,height_m\n1,24.5\n",
                ZIP_METHOD_DEFLATE,
                false,
            ),
            (
                "trees.json",
                br#"{"trees":[{"id":1}]}"#,
                ZIP_METHOD_DEFLATE,
                false,
            ),
            (
                "classified.las",
                b"LASF_CANOPY_14",
                ZIP_METHOD_STORED,
                false,
            ),
            ("receipt.json", br#"{"ok":true}"#, ZIP_METHOD_DEFLATE, false),
        ]);
        let extracted =
            extract_zip_bytes_with_limits(&zip_bytes, &dir, 1024 * 1024, 4 * 1024 * 1024).unwrap();
        let classified = classify_extracted_artifacts(&extracted);

        assert_eq!(
            classified.dxf_path.as_deref(),
            Some(dir.join("trees.dxf").as_path())
        );
        assert_eq!(
            classified.gpkg_path.as_deref(),
            Some(dir.join("trees.gpkg").as_path())
        );
        assert_eq!(
            classified.csv_path.as_deref(),
            Some(dir.join("trees.csv").as_path())
        );
        assert_eq!(
            classified.receipt_path.as_deref(),
            Some(dir.join("receipt.json").as_path())
        );
        assert!(dir.join("trees.json").is_file());
        assert!(dir.join("classified.las").is_file());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
