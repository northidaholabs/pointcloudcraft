//! HTTP REST client for an external X9 Bridge service (`api/bridge-v1.openapi.yaml`).
//!
//! Strictly communicates over HTTP/JSON — never links or embeds AGPL bridge code.
//! Independent project, not affiliated with or endorsed by Trimble Inc.

use crate::{PccError, Result};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::time::Duration;

/// Default local X9 bridge base URL per `bridge-v1.openapi.yaml`.
pub const DEFAULT_X9_BRIDGE_URL: &str = "http://127.0.0.1:8795/v1";

/// Maximum `.tzf` download size accepted from the bridge (512 MiB).
const MAX_TZF_DOWNLOAD_BYTES: u64 = 512 * 1024 * 1024;

/// Configuration for connecting to an X9 bridge HTTP server.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct X9BridgeConfig {
    pub base_url: String,
    pub bearer_token: Option<String>,
    pub timeout_secs: u64,
}

impl Default for X9BridgeConfig {
    fn default() -> Self {
        Self {
            base_url: DEFAULT_X9_BRIDGE_URL.to_string(),
            bearer_token: None,
            timeout_secs: 15,
        }
    }
}

impl X9BridgeConfig {
    pub fn from_env() -> Self {
        let base_url = std::env::var("X9_BRIDGE_URL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| DEFAULT_X9_BRIDGE_URL.to_string());
        let bearer_token = std::env::var("X9_BRIDGE_TOKEN")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        Self {
            base_url,
            bearer_token,
            timeout_secs: 15,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct X9Health {
    #[serde(default)]
    pub ok: bool,
    #[serde(default)]
    pub version: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct X9BridgeInfo {
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub started_at: String,
    #[serde(default)]
    pub queue_length: u32,
    #[serde(default)]
    pub worker_ready: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct X9Leveling {
    #[serde(default)]
    pub state: String,
    #[serde(default)]
    pub compensator_on: bool,
    #[serde(default)]
    pub tilt_rad: Vec<f64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct X9ScannerInfo {
    #[serde(default)]
    pub connected: bool,
    #[serde(default)]
    pub busy: bool,
    #[serde(default)]
    pub current_job_id: Option<String>,
    #[serde(default)]
    pub battery_pct: Option<u8>,
    #[serde(default)]
    pub on_ac_power: Option<bool>,
    #[serde(default)]
    pub storage_free_bytes: Option<u64>,
    #[serde(default)]
    pub moved_since_last_scan: Option<bool>,
    #[serde(default)]
    pub leveling: Option<X9Leveling>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct X9Status {
    #[serde(default)]
    pub bridge: X9BridgeInfo,
    #[serde(default)]
    pub scanner: X9ScannerInfo,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct X9Project {
    #[serde(default)]
    pub project_id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub scan_count: Option<u32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct X9ScanSummary {
    #[serde(default)]
    pub scan_id: String,
    #[serde(default)]
    pub project_id: String,
    #[serde(default)]
    pub parent_scan_id: Option<String>,
    #[serde(default)]
    pub station: Option<u32>,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub mode: String,
    #[serde(default)]
    pub color: Option<bool>,
    #[serde(default)]
    pub point_count: Option<u64>,
    #[serde(default)]
    pub tzf_bytes: Option<u64>,
    #[serde(default)]
    pub created_at: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct X9StationChecks {
    #[serde(default)]
    pub surface_mm: Option<Vec<f64>>,
    #[serde(default)]
    pub free_space: Option<f64>,
    #[serde(default)]
    pub ground_mm: Option<f64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct X9RegisteredStation {
    #[serde(default)]
    pub station: u32,
    #[serde(default)]
    pub scan_id: String,
    #[serde(default)]
    pub placed: bool,
    #[serde(default)]
    pub turn_deg: Option<f64>,
    #[serde(default)]
    pub xyz_m: Option<Vec<f64>>,
    #[serde(default)]
    pub verdict: String,
    #[serde(default)]
    pub counts_for_coverage: bool,
    #[serde(default)]
    pub tied_to: Vec<u32>,
    #[serde(default)]
    pub checks: Option<X9StationChecks>,
    #[serde(default)]
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct X9RegistrationPair {
    #[serde(default)]
    pub stations: Vec<u32>,
    #[serde(default)]
    pub rms_mm: f64,
    #[serde(default)]
    pub matches: u32,
    #[serde(default)]
    pub left_mm: f64,
    #[serde(default)]
    pub outlier: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct X9Wall {
    #[serde(default)]
    pub wall_id: String,
    #[serde(default)]
    pub from: Vec<f64>,
    #[serde(default)]
    pub to: Vec<f64>,
    #[serde(default)]
    pub length_m: f64,
    #[serde(default)]
    pub z_m: Vec<f64>,
    #[serde(default)]
    pub seen_by: Vec<u32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct X9Registration {
    #[serde(default)]
    pub project_id: String,
    #[serde(default)]
    pub frame: String,
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub updated_at: Option<String>,
    #[serde(default)]
    pub registering_job_id: Option<String>,
    #[serde(default)]
    pub stations: Vec<X9RegisteredStation>,
    #[serde(default)]
    pub pairs: Vec<X9RegistrationPair>,
    #[serde(default)]
    pub pairs_tried: u32,
    #[serde(default)]
    pub walls: Vec<X9Wall>,
    #[serde(default)]
    pub plan_url: Option<String>,
}

impl X9Registration {
    /// Maximum registration pair error (in mm) across placed station pairs, if any.
    pub fn max_error_mm(&self) -> Option<f64> {
        let mut max_mm: Option<f64> = None;
        for pair in &self.pairs {
            let err = pair.rms_mm.max(pair.left_mm);
            if err.is_finite() {
                max_mm = Some(max_mm.map_or(err, |m| m.max(err)));
            }
        }
        if max_mm.is_some() {
            return max_mm;
        }
        for st in &self.stations {
            if let Some(checks) = &st.checks {
                if let Some(surf) = &checks.surface_mm {
                    for &v in surf {
                        if v.is_finite() {
                            max_mm = Some(max_mm.map_or(v, |m| m.max(v)));
                        }
                    }
                }
            }
        }
        max_mm
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct X9FaceCoverage {
    #[serde(default)]
    pub length_m: f64,
    #[serde(default)]
    pub seen_share: f64,
    #[serde(default)]
    pub covered: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct X9MissionTarget {
    #[serde(default)]
    pub target_id: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub note: Option<String>,
    #[serde(default)]
    pub geometry: Option<X9FaceCoverage>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct X9Mission {
    #[serde(default)]
    pub mission_id: String,
    #[serde(default)]
    pub project_id: String,
    #[serde(default)]
    pub goal: String,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub done_when: String,
    #[serde(default)]
    pub state: String,
    #[serde(default)]
    pub targets: Vec<X9MissionTarget>,
    #[serde(default)]
    pub ready_summary: Option<String>,
    #[serde(default)]
    pub signed_off_by: Option<String>,
    #[serde(default)]
    pub signed_off_at: Option<String>,
    #[serde(default)]
    pub confirmed_via: Option<String>,
}

impl X9Mission {
    /// Mean target coverage percentage (0..=100) across mission targets.
    pub fn coverage_pct(&self) -> f64 {
        if self.targets.is_empty() {
            return if self.state == "signed_off" || self.state == "ready" {
                100.0
            } else {
                0.0
            };
        }
        let mut sum = 0.0;
        for t in &self.targets {
            let share = if let Some(g) = &t.geometry {
                g.seen_share.clamp(0.0, 1.0)
            } else {
                match t.status.as_deref() {
                    Some("covered") | Some("measured") => 1.0,
                    _ => 0.0,
                }
            };
            sum += share;
        }
        (sum / self.targets.len() as f64) * 100.0
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct X9Landmark {
    #[serde(default)]
    pub xy_m: Vec<f64>,
    #[serde(default)]
    pub distance_m: f64,
    #[serde(default)]
    pub height_m: f64,
    #[serde(default)]
    pub footprint_m2: f64,
    #[serde(default)]
    pub shape: String,
    #[serde(default)]
    pub preview_px: Option<Vec<i32>>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct X9NextStationCandidate {
    #[serde(default)]
    pub rank: u32,
    #[serde(default)]
    pub xy_m: Vec<f64>,
    #[serde(default)]
    pub distance_m: f64,
    #[serde(default)]
    pub walk_m: f64,
    #[serde(default)]
    pub sees_hidden_m2: f64,
    #[serde(default)]
    pub shared_surface_m: f64,
    #[serde(default)]
    pub preview_px: Option<Vec<i32>>,
    #[serde(default)]
    pub landmark: Option<X9Landmark>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct X9NextStationPlan {
    #[serde(default)]
    pub scan_id: String,
    #[serde(default)]
    pub cell_m: f64,
    #[serde(default)]
    pub radius_m: f64,
    #[serde(default)]
    pub min_step_m: Option<f64>,
    #[serde(default)]
    pub hidden_m2: Option<f64>,
    #[serde(default)]
    pub still_hidden_m2: Option<f64>,
    #[serde(default)]
    pub spots_tried: Option<u32>,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub candidates: Vec<X9NextStationCandidate>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct X9NextStationMarker {
    pub x: i32,
    pub y: i32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct X9NextStationRequest {
    pub marker: X9NextStationMarker,
    pub note: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct X9NextStation {
    #[serde(default)]
    pub scan_id: String,
    #[serde(default)]
    pub project_id: String,
    #[serde(default)]
    pub station: Option<u32>,
    #[serde(default)]
    pub note: String,
    #[serde(default)]
    pub proposed_by: Option<String>,
    #[serde(default)]
    pub at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct X9ScanRequest {
    pub project_id: String,
    pub kind: String,
    pub mode: String,
    #[serde(default)]
    pub color: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct X9Job {
    #[serde(default)]
    pub job_id: String,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub state: String,
    #[serde(default)]
    pub phase: Option<String>,
    #[serde(default)]
    pub progress: Option<f64>,
    #[serde(default)]
    pub requested_by: Option<String>,
    #[serde(default)]
    pub created_at: Option<String>,
}

/// Normalize a bridge base URL + API path (appending `/v1` when omitted).
pub fn x9_endpoint_url(base_url: &str, path: &str) -> Result<String> {
    let trimmed = base_url.trim().trim_end_matches('/');
    let lower = trimmed.to_ascii_lowercase();
    if !lower.starts_with("http://") && !lower.starts_with("https://") {
        return Err(PccError::InvalidData(
            "X9 bridge URL must start with http:// or https://".into(),
        ));
    }
    let rel = if path.starts_with('/') {
        path.to_string()
    } else {
        format!("/{}", path)
    };
    if lower.ends_with("/v1") {
        Ok(format!("{}{}", trimmed, rel))
    } else {
        Ok(format!("{}/v1{}", trimmed, rel))
    }
}

fn build_agent(timeout_secs: u64) -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(timeout_secs.max(1))))
        .build()
        .new_agent()
}

fn get_json<T: serde::de::DeserializeOwned>(cfg: &X9BridgeConfig, path: &str) -> Result<T> {
    let url = x9_endpoint_url(&cfg.base_url, path)?;
    let agent = build_agent(cfg.timeout_secs);
    let mut req = agent.get(&url);
    if let Some(tok) = cfg.bearer_token.as_deref().filter(|t| !t.trim().is_empty()) {
        req = req.header("Authorization", &format!("Bearer {}", tok.trim()));
    }
    let mut resp = req.call().map_err(|e| {
        PccError::EngineUnavailable(format!("X9 bridge GET {} failed: {}", path, e))
    })?;
    resp.body_mut()
        .read_json::<T>()
        .map_err(|e| PccError::InvalidData(format!("X9 bridge JSON decode ({}): {}", path, e)))
}

fn post_json<B: Serialize, T: serde::de::DeserializeOwned>(
    cfg: &X9BridgeConfig,
    path: &str,
    body: &B,
) -> Result<T> {
    let url = x9_endpoint_url(&cfg.base_url, path)?;
    let agent = build_agent(cfg.timeout_secs);
    let mut req = agent.post(&url);
    if let Some(tok) = cfg.bearer_token.as_deref().filter(|t| !t.trim().is_empty()) {
        req = req.header("Authorization", &format!("Bearer {}", tok.trim()));
    }
    let mut resp = req.send_json(body).map_err(|e| {
        PccError::EngineUnavailable(format!("X9 bridge POST {} failed: {}", path, e))
    })?;
    resp.body_mut()
        .read_json::<T>()
        .map_err(|e| PccError::InvalidData(format!("X9 bridge JSON decode ({}): {}", path, e)))
}

fn put_json<B: Serialize, T: serde::de::DeserializeOwned>(
    cfg: &X9BridgeConfig,
    path: &str,
    body: &B,
) -> Result<T> {
    let url = x9_endpoint_url(&cfg.base_url, path)?;
    let agent = build_agent(cfg.timeout_secs);
    let mut req = agent.put(&url);
    if let Some(tok) = cfg.bearer_token.as_deref().filter(|t| !t.trim().is_empty()) {
        req = req.header("Authorization", &format!("Bearer {}", tok.trim()));
    }
    let mut resp = req.send_json(body).map_err(|e| {
        PccError::EngineUnavailable(format!("X9 bridge PUT {} failed: {}", path, e))
    })?;
    resp.body_mut()
        .read_json::<T>()
        .map_err(|e| PccError::InvalidData(format!("X9 bridge JSON decode ({}): {}", path, e)))
}

/// `GET /v1/health` — liveness probe (no auth required).
pub fn probe_x9_health(cfg: &X9BridgeConfig) -> Result<X9Health> {
    let url = x9_endpoint_url(&cfg.base_url, "/health")?;
    let agent = build_agent(cfg.timeout_secs.min(5));
    let mut resp = agent
        .get(&url)
        .call()
        .map_err(|e| PccError::EngineUnavailable(format!("X9 bridge unreachable: {}", e)))?;
    resp.body_mut()
        .read_json::<X9Health>()
        .map_err(|e| PccError::InvalidData(format!("Invalid X9 /health JSON: {}", e)))
}

/// `GET /v1/status` — bridge and scanner state.
pub fn fetch_x9_status(cfg: &X9BridgeConfig) -> Result<X9Status> {
    get_json(cfg, "/status")
}

/// `GET /v1/projects` — projects on the scanner.
pub fn fetch_x9_projects(cfg: &X9BridgeConfig) -> Result<Vec<X9Project>> {
    get_json(cfg, "/projects")
}

/// `GET /v1/scans[?project_id=...]` — scans, newest first.
pub fn fetch_x9_scans(
    cfg: &X9BridgeConfig,
    project_id: Option<&str>,
) -> Result<Vec<X9ScanSummary>> {
    match project_id.filter(|p| !p.trim().is_empty()) {
        Some(pid) => get_json(cfg, &format!("/scans?project_id={}", pid.trim())),
        None => get_json(cfg, "/scans"),
    }
}

/// `GET /v1/projects/{project_id}/registration` — registered stations & walls.
pub fn fetch_x9_registration(cfg: &X9BridgeConfig, project_id: &str) -> Result<X9Registration> {
    get_json(
        cfg,
        &format!("/projects/{}/registration", project_id.trim()),
    )
}

/// `GET /v1/projects/{project_id}/mission` — project mission & coverage targets.
pub fn fetch_x9_mission(cfg: &X9BridgeConfig, project_id: &str) -> Result<X9Mission> {
    get_json(cfg, &format!("/projects/{}/mission", project_id.trim()))
}

/// `GET /v1/scans/{scan_id}/next-station/plan` — next station candidate spots.
pub fn fetch_x9_next_station_plan(
    cfg: &X9BridgeConfig,
    scan_id: &str,
) -> Result<X9NextStationPlan> {
    get_json(cfg, &format!("/scans/{}/next-station/plan", scan_id.trim()))
}

/// `GET /v1/scans/{scan_id}/tzf` — raw `.tzf` bytes for a scan.
pub fn download_x9_scan_tzf(cfg: &X9BridgeConfig, scan_id: &str) -> Result<Vec<u8>> {
    let path = format!("/scans/{}/tzf", scan_id.trim());
    let url = x9_endpoint_url(&cfg.base_url, &path)?;
    let agent = build_agent(cfg.timeout_secs.max(60));
    let mut req = agent.get(&url);
    if let Some(tok) = cfg.bearer_token.as_deref().filter(|t| !t.trim().is_empty()) {
        req = req.header("Authorization", &format!("Bearer {}", tok.trim()));
    }
    let mut resp = req.call().map_err(|e| {
        PccError::EngineUnavailable(format!(
            "X9 bridge TZF download ({}) failed: {}",
            scan_id, e
        ))
    })?;
    resp.body_mut()
        .with_config()
        .limit(MAX_TZF_DOWNLOAD_BYTES)
        .read_to_vec()
        .map_err(|e| PccError::InvalidData(format!("X9 bridge TZF read failed: {}", e)))
}

/// `PUT /v1/scans/{scan_id}/next-station` — propose/approve the next tripod spot.
pub fn propose_x9_next_station(
    cfg: &X9BridgeConfig,
    scan_id: &str,
    req: &X9NextStationRequest,
) -> Result<X9NextStation> {
    put_json(cfg, &format!("/scans/{}/next-station", scan_id.trim()), req)
}

/// `POST /v1/scans` — queue a scan. **Strictly requires `human_approved == true`**
/// so autonomous callers can never fire the laser scanner without explicit human approval.
pub fn trigger_x9_scan(
    cfg: &X9BridgeConfig,
    req: &X9ScanRequest,
    human_approved: bool,
) -> Result<X9Job> {
    if !human_approved {
        return Err(PccError::InvalidData(
            "Refused to trigger X9 scan: explicit human approval (human_approved=true) is required"
                .into(),
        ));
    }
    post_json(cfg, "/scans", req)
}

/// `POST /v1/projects/{project_id}/mission/sign-off` — human operator signs off the mission.
pub fn sign_off_x9_mission(
    cfg: &X9BridgeConfig,
    project_id: &str,
    confirmed_via: Option<&str>,
    human_approved: bool,
) -> Result<X9Mission> {
    if !human_approved {
        return Err(PccError::InvalidData(
            "Refused to sign off X9 mission: explicit human approval is required".into(),
        ));
    }
    let body = match confirmed_via.filter(|s| !s.trim().is_empty()) {
        Some(via) => json!({ "confirmed_via": via }),
        None => json!({ "confirmed_via": "PointCloudCraft operator sign-off" }),
    };
    post_json(
        cfg,
        &format!("/projects/{}/mission/sign-off", project_id.trim()),
        &body,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    fn spawn_mock_x9_server(
        routes: Vec<(&'static str, &'static str, &'static str, Vec<u8>)>,
    ) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let count = routes.len();
        thread::spawn(move || {
            for _ in 0..count {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let mut buf = [0u8; 4096];
                let mut total = 0usize;
                let mut content_len = 0usize;
                let mut header_end: Option<usize> = None;
                while total < buf.len() {
                    let n = stream.read(&mut buf[total..]).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    total += n;
                    if header_end.is_none() {
                        if let Some(pos) = buf[..total].windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                            let hdr = String::from_utf8_lossy(&buf[..pos]);
                            for line in hdr.lines() {
                                if let Some(val) = line
                                    .strip_prefix("Content-Length:")
                                    .or_else(|| line.strip_prefix("content-length:"))
                                {
                                    content_len = val.trim().parse::<usize>().unwrap_or(0);
                                }
                            }
                        }
                    }
                    if let Some(he) = header_end {
                        if total >= he + content_len {
                            break;
                        }
                    }
                }
                let req_str = String::from_utf8_lossy(&buf[..total]);
                let first_line = req_str.lines().next().unwrap_or("");
                let mut parts = first_line.split_whitespace();
                let method = parts.next().unwrap_or("");
                let path = parts.next().unwrap_or("");

                let matched = routes
                    .iter()
                    .find(|(m, p, _, _)| *m == method && *p == path);
                if let Some((_, _, ctype, body)) = matched {
                    let header = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        ctype,
                        body.len()
                    );
                    let _ = stream.write_all(header.as_bytes());
                    let _ = stream.write_all(body);
                } else {
                    let body = b"{\"title\":\"not found\",\"status\":404,\"code\":\"not_found\"}";
                    let header = format!(
                        "HTTP/1.1 404 Not Found\r\nContent-Type: application/problem+json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(header.as_bytes());
                    let _ = stream.write_all(body);
                }
            }
        });
        format!("http://{}", addr)
    }

    #[test]
    fn endpoint_url_normalizes_with_or_without_v1() {
        assert_eq!(
            x9_endpoint_url("http://127.0.0.1:8795", "/health").unwrap(),
            "http://127.0.0.1:8795/v1/health"
        );
        assert_eq!(
            x9_endpoint_url("http://127.0.0.1:8795/v1/", "/status").unwrap(),
            "http://127.0.0.1:8795/v1/status"
        );
        assert!(x9_endpoint_url("ftp://127.0.0.1:8795", "/health").is_err());
    }

    #[test]
    fn trigger_scan_and_sign_off_refuse_without_human_approval() {
        let cfg = X9BridgeConfig::default();
        let req = X9ScanRequest {
            project_id: "proj-1".into(),
            kind: "full_dome".into(),
            mode: "STD_L0".into(),
            color: false,
            note: None,
        };
        let err = trigger_x9_scan(&cfg, &req, false).unwrap_err();
        assert!(err.to_string().contains("human approval"));

        let err_so = sign_off_x9_mission(&cfg, "proj-1", None, false).unwrap_err();
        assert!(err_so.to_string().contains("human approval"));
    }

    #[test]
    fn mock_http_client_reads_health_status_registration_plan_and_triggers_approved_scan() {
        let base = spawn_mock_x9_server(vec![
            (
                "GET",
                "/v1/health",
                "application/json",
                br#"{"ok":true,"version":"1.0.0-sim"}"#.to_vec(),
            ),
            (
                "GET",
                "/v1/status",
                "application/json",
                br#"{"bridge":{"version":"1.0.0-sim","started_at":"2026-12-26T00:00:00Z","queue_length":0},"scanner":{"connected":true,"busy":false,"battery_pct":84}}"#.to_vec(),
            ),
            (
                "GET",
                "/v1/projects/proj-1/registration",
                "application/json",
                br#"{"project_id":"proj-1","frame":"st1","summary":"2 stations","stations":[{"station":1,"scan_id":"s1","placed":true,"turn_deg":0.0,"xyz_m":[0.0,0.0,0.0],"verdict":"frame","counts_for_coverage":true},{"station":2,"scan_id":"s2","placed":true,"turn_deg":12.5,"xyz_m":[4.2,1.1,0.0],"verdict":"confirmed","counts_for_coverage":true}],"pairs":[{"stations":[1,2],"rms_mm":1.8,"matches":420,"left_mm":1.4,"outlier":false}]}"#.to_vec(),
            ),
            (
                "GET",
                "/v1/scans/s2/next-station/plan",
                "application/json",
                br#"{"scan_id":"s2","cell_m":0.2,"radius_m":25.0,"hidden_m2":18.5,"candidates":[{"rank":1,"xy_m":[6.0,-2.0],"distance_m":6.3,"walk_m":6.8,"sees_hidden_m2":12.4,"shared_surface_m":9.2,"preview_px":[410,220]}]}"#.to_vec(),
            ),
            (
                "POST",
                "/v1/scans",
                "application/json",
                br#"{"job_id":"job-99","kind":"scan","state":"queued"}"#.to_vec(),
            ),
        ]);

        let cfg = X9BridgeConfig {
            base_url: base,
            bearer_token: Some("op-token".into()),
            timeout_secs: 5,
        };

        let h = probe_x9_health(&cfg).unwrap();
        assert!(h.ok);
        assert_eq!(h.version, "1.0.0-sim");

        let st = fetch_x9_status(&cfg).unwrap();
        assert!(st.scanner.connected);
        assert_eq!(st.scanner.battery_pct, Some(84));

        let reg = fetch_x9_registration(&cfg, "proj-1").unwrap();
        assert_eq!(reg.stations.len(), 2);
        assert!((reg.max_error_mm().unwrap() - 1.8).abs() < 1e-6);

        let plan = fetch_x9_next_station_plan(&cfg, "s2").unwrap();
        assert_eq!(plan.candidates.len(), 1);
        assert_eq!(plan.candidates[0].rank, 1);

        let job = trigger_x9_scan(
            &cfg,
            &X9ScanRequest {
                project_id: "proj-1".into(),
                kind: "full_dome".into(),
                mode: "STD_L0".into(),
                color: false,
                note: Some("Station 3".into()),
            },
            true,
        )
        .unwrap();
        assert_eq!(job.job_id, "job-99");
        assert_eq!(job.state, "queued");
    }
}
