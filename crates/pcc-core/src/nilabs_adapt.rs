use crate::nilabs::{http_agent, is_loopback_url, validate_engine_url, NarrowAiConfig};
use crate::{PccError, PointCloud, QaDecision, QaQueue, Result, DXF_FORMAT_LABEL};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::time::Duration;

/// Metrics reported before and after local adaptation (`before_metrics` / `after_metrics`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AdaptMetrics {
    #[serde(default)]
    pub n_targets: usize,
    #[serde(default)]
    pub mean_margin: f64,
    #[serde(default)]
    pub verified_pos_mean_prob: Option<f64>,
    #[serde(default)]
    pub hard_neg_mean_prob: Option<f64>,
    #[serde(default)]
    pub margin_gain: Option<f64>,
}

/// Background KL drift summary reported by `POST /api/corridor/adapt`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BgKlDrift {
    #[serde(default)]
    pub mean: f64,
    #[serde(default)]
    pub max: f64,
    #[serde(default)]
    pub max_prob_shift: f64,
}

/// Request body sent to `POST /api/corridor/adapt`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdaptRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cloud_path: Option<String>,
    pub receipt: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub qa_flags: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_name: Option<String>,
    pub activate: bool,
}

/// Successful promotion payload returned by `POST /api/corridor/adapt` (HTTP 200).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdaptSuccess {
    #[serde(default)]
    pub ok: bool,
    #[serde(default)]
    pub promoted: bool,
    #[serde(default)]
    pub adapter_id: String,
    #[serde(default)]
    pub adapter_file: String,
    #[serde(default)]
    pub adapter_path: String,
    #[serde(default)]
    pub adapter_sha256: Option<String>,
    #[serde(default)]
    pub base_model_sha256: Option<String>,
    #[serde(default)]
    pub receipt_sha256: Option<String>,
    #[serde(default)]
    pub active: bool,
    #[serde(default)]
    pub n_accepted: usize,
    #[serde(default)]
    pub n_rejected: usize,
    #[serde(default)]
    pub layers: Vec<String>,
    #[serde(default)]
    pub before_metrics: AdaptMetrics,
    #[serde(default)]
    pub after_metrics: AdaptMetrics,
    #[serde(default)]
    pub bg_kl_drift: BgKlDrift,
}

impl AdaptSuccess {
    /// Effective margin gain, preferring server-reported `after_metrics.margin_gain`
    /// and falling back to `after_metrics.mean_margin - before_metrics.mean_margin`.
    pub fn margin_gain(&self) -> f64 {
        self.after_metrics
            .margin_gain
            .unwrap_or(self.after_metrics.mean_margin - self.before_metrics.mean_margin)
    }

    /// Human-readable adapter label (`adapter_id` if present, otherwise `adapter_file`).
    pub fn display_name(&self) -> &str {
        if !self.adapter_id.is_empty() {
            &self.adapter_id
        } else {
            &self.adapter_file
        }
    }

    /// True when background KL drift is finite and within the default non-regression bounds.
    pub fn drift_ok(&self) -> bool {
        self.bg_kl_drift.mean.is_finite()
            && self.bg_kl_drift.mean <= 0.02
            && self.bg_kl_drift.max.is_finite()
            && self.bg_kl_drift.max <= 0.25
    }
}

/// Non-regression safety gate refusal returned by `POST /api/corridor/adapt` (HTTP 422).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdaptGateRefusal {
    #[serde(default)]
    pub ok: bool,
    #[serde(default)]
    pub promoted: bool,
    #[serde(default)]
    pub error: String,
    #[serde(default)]
    pub reasons: Vec<String>,
    #[serde(default)]
    pub before_metrics: Option<AdaptMetrics>,
    #[serde(default)]
    pub after_metrics: Option<AdaptMetrics>,
    #[serde(default)]
    pub bg_kl_drift: Option<BgKlDrift>,
}

impl AdaptGateRefusal {
    /// Concise refusal reason suitable for UI display.
    pub fn summary_reason(&self) -> String {
        if !self.reasons.is_empty() {
            self.reasons.join("; ")
        } else if !self.error.trim().is_empty() {
            self.error.trim().to_string()
        } else {
            "Local adaptation refused by non-regression safety gate".to_string()
        }
    }
}

/// Outcome of `POST /api/corridor/adapt`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum AdaptOutcome {
    Promoted(AdaptSuccess),
    GateRefused(AdaptGateRefusal),
}

/// Response from `GET /api/corridor/adapters`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdapterList {
    #[serde(default)]
    pub active: Option<String>,
    #[serde(default)]
    pub adapters: Vec<String>,
}

/// Alias for `AdapterList` matching the `GET /api/corridor/adapters` wire contract.
pub type AdapterListResponse = AdapterList;

/// Sanitize an arbitrary scan name or user label into a valid `corridor.server` adapter_name
/// matching `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$`.
pub fn sanitize_adapter_name(raw: &str) -> String {
    let stem = raw
        .trim()
        .trim_end_matches(".adapt.pt")
        .trim_end_matches(".laz")
        .trim_end_matches(".las")
        .trim_end_matches(".LAZ")
        .trim_end_matches(".LAS");
    let mut cleaned: String = stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '-'
            }
        })
        .collect();
    while cleaned.starts_with('-') || cleaned.starts_with('_') {
        cleaned.remove(0);
    }
    if cleaned.is_empty() {
        cleaned = "local-adapt".to_string();
    }
    if cleaned.len() > 64 {
        cleaned.truncate(64);
    }
    cleaned
}

/// Build inline `(receipt, qa_flags)` JSON objects from the current point cloud and Glass-Box QA
/// queue so `POST /api/corridor/adapt` can run directly from in-memory review decisions.
pub fn build_adapt_payload_from_qa(
    cloud: &PointCloud,
    qa: &QaQueue,
    model_version: &str,
) -> (Value, Value) {
    let (qa_pending, qa_accepted, qa_rejected) = qa.counts();
    let decisions: Vec<QaDecision> = qa
        .flags
        .iter()
        .map(|f| QaDecision {
            id: f.id.clone(),
            layer: f.layer.clone(),
            confidence: f.confidence,
            status: f.status,
        })
        .collect();
    let flagged: Vec<Value> = qa
        .flags
        .iter()
        .map(|f| {
            json!({
                "layer": f.layer,
                "kind": "point",
                "x": cloud.origin_world.x + f.pos_local[0] as f64,
                "y": cloud.origin_world.y + f.pos_local[1] as f64,
                "z": cloud.origin_world.z + f.pos_local[2] as f64,
                "confidence": f.confidence,
            })
        })
        .collect();

    let source_file = cloud
        .source_path
        .as_ref()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or(&cloud.name)
        .to_string();

    let receipt = json!({
        "tool": "PointCloudCraft",
        "version": env!("CARGO_PKG_VERSION"),
        "model_version": model_version,
        "source_file": source_file,
        "input_sha256": cloud.input_sha256,
        "origin_world": cloud.origin_world.to_array(),
        "parameters": {
            "dxf_format": DXF_FORMAT_LABEL,
            "is_demo": cloud.is_demo,
            "promote_suggest_layers": true,
        },
        "qa_pending": qa_pending,
        "qa_accepted": qa_accepted,
        "qa_rejected": qa_rejected,
        "qa_decisions": decisions,
    });
    let qa_flags = json!({ "flagged": flagged });
    (receipt, qa_flags)
}

/// Call `POST /api/corridor/adapt` strictly against the local engine (`cfg.local_url`).
/// Never touches `cfg.cloud_url` (zero cloud upload).
pub fn adapt_local(cfg: &NarrowAiConfig, req: &AdaptRequest) -> Result<AdaptOutcome> {
    let endpoint = cfg.local_url.trim_end_matches('/');
    let url = format!("{}/adapt", endpoint);
    validate_engine_url(&url, cfg.local_token.is_some())?;

    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(180)))
        .https_only(!is_loopback_url(&url))
        .max_redirects(0)
        .http_status_as_error(false)
        .build()
        .new_agent();

    let mut http_req = agent.post(&url).header("User-Agent", "pointcloudcraft/0.6");
    if let Some(tok) = &cfg.local_token {
        http_req = http_req.header("Authorization", format!("Bearer {}", tok));
    }

    let mut resp = http_req
        .send_json(req)
        .map_err(|e| PccError::InvalidData(format!("Local adaptation request failed: {}", e)))?;

    let status = resp.status().as_u16();
    let body_text = resp.body_mut().read_to_string().map_err(|e| {
        PccError::InvalidData(format!("Failed reading local adaptation response: {}", e))
    })?;

    match status {
        200 => {
            let parsed: AdaptSuccess = serde_json::from_str(&body_text).map_err(|e| {
                PccError::InvalidData(format!("Invalid 200 JSON from /adapt: {}", e))
            })?;
            Ok(AdaptOutcome::Promoted(parsed))
        }
        422 => {
            let parsed: AdaptGateRefusal = serde_json::from_str(&body_text).map_err(|e| {
                PccError::InvalidData(format!("Invalid 422 JSON from /adapt: {}", e))
            })?;
            Ok(AdaptOutcome::GateRefused(parsed))
        }
        code => {
            let detail = serde_json::from_str::<Value>(&body_text)
                .ok()
                .and_then(|v| v.get("error").and_then(|e| e.as_str()).map(String::from))
                .unwrap_or_else(|| body_text.trim().to_string());
            Err(PccError::InvalidData(format!(
                "Local adaptation failed (HTTP {}): {}",
                code, detail
            )))
        }
    }
}

/// Query `GET /api/corridor/adapters` on the local engine (`cfg.local_url`).
pub fn list_local_adapters(cfg: &NarrowAiConfig) -> Result<AdapterList> {
    let endpoint = cfg.local_url.trim_end_matches('/');
    let url = format!("{}/adapters", endpoint);
    validate_engine_url(&url, cfg.local_token.is_some())?;

    let agent = http_agent(Duration::from_secs(5), !is_loopback_url(&url), 0);
    let mut http_req = agent.get(&url).header("User-Agent", "pointcloudcraft/0.6");
    if let Some(tok) = &cfg.local_token {
        http_req = http_req.header("Authorization", format!("Bearer {}", tok));
    }
    let mut resp = http_req
        .call()
        .map_err(|e| PccError::InvalidData(format!("Failed to list local adapters: {}", e)))?;
    let list: AdapterList = resp
        .body_mut()
        .read_json()
        .map_err(|e| PccError::InvalidData(format!("Invalid JSON from /adapters: {}", e)))?;
    Ok(list)
}

/// Fetch active and available site adapters from `GET /api/corridor/adapters`.
pub fn fetch_local_adapters(cfg: &NarrowAiConfig) -> Result<AdapterListResponse> {
    list_local_adapters(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nilabs::{
        probe_engine_health, submit_narrow_ai_job, NarrowAiTarget, NarrowAiWorkflow,
    };
    use crate::QaStatus;
    use std::collections::BTreeMap;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;

    fn read_http_req(
        stream: &mut std::net::TcpStream,
    ) -> (String, BTreeMap<String, String>, Vec<u8>) {
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut req_line = String::new();
        reader.read_line(&mut req_line).unwrap();
        let mut headers = BTreeMap::new();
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
            reader.read_exact(&mut body).unwrap();
        }
        (req_line, headers, body)
    }

    fn send_http(stream: &mut std::net::TcpStream, status_line: &str, body: &[u8]) {
        let header = format!(
            "HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            status_line,
            body.len()
        );
        stream.write_all(header.as_bytes()).unwrap();
        stream.write_all(body).unwrap();
    }

    #[test]
    fn sanitize_adapter_name_enforces_server_regex() {
        assert_eq!(sanitize_adapter_name("corridor.laz"), "corridor");
        assert_eq!(sanitize_adapter_name("  __my scan 01.LAZ "), "my-scan-01");
        assert_eq!(sanitize_adapter_name("..."), "local-adapt");
        let long = "a".repeat(80);
        assert_eq!(sanitize_adapter_name(&long).len(), 64);
    }

    #[test]
    fn build_adapt_payload_shifts_qa_flags_to_world_f64() {
        let cloud = PointCloud::demo_corridor();
        let mut qa = QaQueue::demo_corridor_flags();
        qa.set_active_status(QaStatus::Accepted);
        qa.set_active_status(QaStatus::Rejected);

        let (receipt, qa_flags) = build_adapt_payload_from_qa(&cloud, &qa, "v5-test");
        assert_eq!(receipt["qa_accepted"], 1);
        assert_eq!(receipt["qa_rejected"], 1);
        assert_eq!(receipt["qa_decisions"].as_array().unwrap().len(), 3);
        let flagged = qa_flags["flagged"].as_array().unwrap();
        assert_eq!(flagged.len(), 3);
        let expected_x = cloud.origin_world.x + qa.flags[0].pos_local[0] as f64;
        assert!((flagged[0]["x"].as_f64().unwrap() - expected_x).abs() < 1e-4);
    }

    #[test]
    fn wire_contract_adapt_200_422_health_adapters_and_base_opt_out() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let base = format!("http://127.0.0.1:{}/api/corridor", port);

        let server = std::thread::spawn(move || {
            let mut active_adapter: Option<String> = None;
            // Expect 7 requests:
            // 1. GET /health (initial)
            // 2. POST /adapt (200 promoted)
            // 3. GET /health (after adapt)
            // 4. GET /adapters
            // 5. GET /health (preflight inside submit_narrow_ai_job)
            // 6. POST /jobs (verifies options.adapter == "none")
            // 7. POST /adapt (422 gate refusal)
            for _ in 0..7 {
                let (mut stream, _) = listener.accept().unwrap();
                let (req_line, headers, body) = read_http_req(&mut stream);

                if req_line.starts_with("GET /api/corridor/health ") {
                    let payload = json!({
                        "ok": true,
                        "mode": "local",
                        "engines": ["corridor"],
                        "receipt_schema": "nilabs-receipt/v1",
                        "model": "base-v5.pt",
                        "adapter": active_adapter,
                    });
                    send_http(&mut stream, "200 OK", payload.to_string().as_bytes());
                } else if req_line.starts_with("GET /api/corridor/adapters ") {
                    assert_eq!(
                        headers.get("authorization").map(String::as_str),
                        Some("Bearer local-secret-token")
                    );
                    let payload = json!({
                        "active": active_adapter,
                        "adapters": ["ci-wire-test.adapt.pt"],
                    });
                    send_http(&mut stream, "200 OK", payload.to_string().as_bytes());
                } else if req_line.starts_with("POST /api/corridor/adapt ") {
                    assert_eq!(
                        headers.get("authorization").map(String::as_str),
                        Some("Bearer local-secret-token")
                    );
                    let v: Value = serde_json::from_slice(&body).unwrap();
                    let name = v["adapter_name"].as_str().unwrap_or("adapt");
                    if name == "ci-wire-test" {
                        assert_eq!(v["job_id"], "abcdef0123456789abcdef01");
                        assert_eq!(v["activate"], true);
                        assert!(v["receipt"]["qa_decisions"].is_array());
                        assert!(v["qa_flags"]["flagged"].is_array());
                        active_adapter = Some("ci-wire-test.adapt.pt".to_string());
                        let payload = json!({
                            "ok": true,
                            "promoted": true,
                            "adapter_id": "ci-wire-test",
                            "adapter_file": "ci-wire-test.adapt.pt",
                            "adapter_path": "/tmp/adapters/ci-wire-test.adapt.pt",
                            "adapter_sha256": "aaa",
                            "base_model_sha256": "bbb",
                            "receipt_sha256": "ccc",
                            "active": true,
                            "n_accepted": 1,
                            "n_rejected": 1,
                            "layers": ["POLE"],
                            "before_metrics": {
                                "n_targets": 2,
                                "mean_margin": 0.42,
                                "verified_pos_mean_prob": 0.68,
                                "hard_neg_mean_prob": 0.66
                            },
                            "after_metrics": {
                                "n_targets": 2,
                                "mean_margin": 0.84,
                                "verified_pos_mean_prob": 0.86,
                                "hard_neg_mean_prob": 0.14,
                                "margin_gain": 0.42
                            },
                            "bg_kl_drift": {
                                "mean": 0.0014,
                                "max": 0.019,
                                "max_prob_shift": 0.031
                            }
                        });
                        send_http(&mut stream, "200 OK", payload.to_string().as_bytes());
                    } else {
                        let payload = json!({
                            "ok": false,
                            "promoted": false,
                            "error": "local adaptation gate rejected: bg_kl_drift.mean 0.041 > 0.02",
                            "reasons": ["bg_kl_drift.mean 0.041 > 0.02"],
                            "before_metrics": { "n_targets": 1, "mean_margin": 0.5 },
                            "after_metrics": { "n_targets": 1, "mean_margin": 0.501, "margin_gain": 0.001 },
                            "bg_kl_drift": { "mean": 0.041, "max": 0.31, "max_prob_shift": 0.29 }
                        });
                        send_http(
                            &mut stream,
                            "422 Unprocessable Entity",
                            payload.to_string().as_bytes(),
                        );
                    }
                } else if req_line.starts_with("POST /api/corridor/jobs ") {
                    assert_eq!(
                        headers.get("authorization").map(String::as_str),
                        Some("Bearer local-secret-token")
                    );
                    let v: Value = serde_json::from_slice(&body).unwrap();
                    assert_eq!(v["options"]["adapter"], "none");
                    let payload = json!({
                        "job_id": "111122223333444455556666",
                        "state": "pending_upload"
                    });
                    send_http(&mut stream, "201 Created", payload.to_string().as_bytes());
                } else {
                    panic!("unexpected request: {}", req_line);
                }
            }
        });

        let mut cfg = NarrowAiConfig {
            local_url: base.clone(),
            cloud_url: "https://cad.northidaholabs.com/api/corridor".to_string(),
            token: Some("nilc_cloud_must_not_leak".to_string()),
            local_token: Some("local-secret-token".to_string()),
            target: NarrowAiTarget::Local,
            adapter: None,
        };

        // 1. Initial /health shows no active adapter
        let h0 = probe_engine_health(&base, true);
        assert!(h0.reachable);
        assert_eq!(h0.active_adapter, None);

        // 2. POST /adapt -> 200 OK promoted
        let cloud = PointCloud::demo_corridor();
        let mut qa = QaQueue::demo_corridor_flags();
        qa.set_active_status(QaStatus::Accepted);
        qa.set_active_status(QaStatus::Rejected);
        let (receipt, qa_flags) = build_adapt_payload_from_qa(&cloud, &qa, "base-v5.pt");

        let ok_res = adapt_local(
            &cfg,
            &AdaptRequest {
                job_id: Some("abcdef0123456789abcdef01".to_string()),
                cloud_path: None,
                receipt: receipt.clone(),
                qa_flags: Some(qa_flags.clone()),
                adapter_name: Some("ci-wire-test".to_string()),
                activate: true,
            },
        )
        .unwrap();
        match ok_res {
            AdaptOutcome::Promoted(s) => {
                assert!(s.promoted);
                assert_eq!(s.display_name(), "ci-wire-test");
                assert_eq!(s.adapter_file, "ci-wire-test.adapt.pt");
                assert!((s.margin_gain() - 0.42).abs() < 1e-6);
                assert!(s.drift_ok());
            }
            other => panic!("expected Promoted, got {:?}", other),
        }

        // 3. /health now reports active_adapter = Some("ci-wire-test.adapt.pt")
        let h1 = probe_engine_health(&base, true);
        assert!(h1.reachable);
        assert_eq!(h1.active_adapter.as_deref(), Some("ci-wire-test.adapt.pt"));

        // 4. GET /adapters lists active + available adapters
        let list = list_local_adapters(&cfg).unwrap();
        assert_eq!(list.active.as_deref(), Some("ci-wire-test.adapt.pt"));
        assert_eq!(list.adapters, vec!["ci-wire-test.adapt.pt".to_string()]);

        // 5. POST /jobs with adapter = Some("none") passes options.adapter = "none"
        let tmp =
            std::env::temp_dir().join(format!("pcc_adapt_wire_optout_{}.laz", std::process::id()));
        std::fs::write(&tmp, b"LASF_TEST").unwrap();
        cfg.adapter = Some("none".to_string());
        let job_out = submit_narrow_ai_job(&cfg, NarrowAiWorkflow::Corridor, &tmp).unwrap();
        assert_eq!(job_out.job_id, "111122223333444455556666");
        let _ = std::fs::remove_file(&tmp);

        // 6. POST /adapt -> 422 GateRefused cleanly surfaced without erroring
        let refuse_res = adapt_local(
            &cfg,
            &AdaptRequest {
                job_id: Some("abcdef0123456789abcdef01".to_string()),
                cloud_path: None,
                receipt,
                qa_flags: Some(qa_flags),
                adapter_name: Some("ci-wire-fail".to_string()),
                activate: true,
            },
        )
        .unwrap();
        match refuse_res {
            AdaptOutcome::GateRefused(r) => {
                assert!(!r.promoted);
                assert!(r.summary_reason().contains("bg_kl_drift.mean"));
            }
            other => panic!("expected GateRefused, got {:?}", other),
        }

        server.join().unwrap();
    }
}
