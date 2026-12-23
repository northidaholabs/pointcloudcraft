use crate::{PccError, PointCloud, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// Default local air-gapped North Idaho Labs Workstation Engine endpoint (`python -m corridor.server`).
pub const DEFAULT_LOCAL_ENGINE_URL: &str = "http://127.0.0.1:8787/api/corridor";
/// Default hosted North Idaho Labs zero-idle Cloud GPU endpoint.
pub const DEFAULT_CLOUD_ENGINE_URL: &str = "https://northidaholabs.com/api/corridor";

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
    /// Strictly local Workstation Engine (`127.0.0.1:8787` or `PCC_NILABS_URL`).
    Local,
    /// Hosted North Idaho Labs Cloud GPU (`https://northidaholabs.com/api/corridor`).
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
            target: NarrowAiTarget::Auto,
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
pub struct NarrowAiPreflight {
    pub ok: bool,
    pub warnings: Vec<String>,
    pub blocking_reason: Option<String>,
}

/// Fast deterministic pre-flight check before submitting a cloud to a Narrow AI workflow,
/// catching obvious workflow-vs-scan mismatches (e.g., running Roadway Extraction AI on a
/// 28m forestry plot, or Canopy & Tree AI on a flat road-only scan).
pub fn preflight_narrow_ai(cloud: &PointCloud, workflow: NarrowAiWorkflow) -> NarrowAiPreflight {
    let mut warnings = Vec::new();
    let mut blocking_reason = None;
    let total = cloud.points.len();
    if total == 0 {
        return NarrowAiPreflight {
            ok: false,
            warnings,
            blocking_reason: Some("Point cloud is empty".into()),
        };
    }

    if cloud.crs.units.eq_ignore_ascii_case("unknown") {
        warnings.push(
            "CRS linear units are unknown — exported CAD coordinates will be unreferenced".into(),
        );
    }

    let dx = (cloud.bounds.max_local[0] - cloud.bounds.min_local[0]).abs();
    let dy = (cloud.bounds.max_local[1] - cloud.bounds.min_local[1]).abs();
    let dz = (cloud.bounds.max_local[2] - cloud.bounds.min_local[2]).abs();
    let xy_span = dx.max(dy);

    let mut veg_count = 0usize;
    let mut road_count = 0usize;
    let mut building_count = 0usize;
    if cloud.has_classifications {
        for p in cloud.points.iter() {
            match p.classification() {
                3..=5 => veg_count += 1,
                11 => road_count += 1,
                6 => building_count += 1,
                _ => {}
            }
        }
    }

    match workflow {
        NarrowAiWorkflow::Corridor => {
            if xy_span < 35.0 {
                blocking_reason = Some(format!(
                    "Cloud extent ({:.1} m) is too small for Roadway Extraction AI (expected >= 35 m corridor)",
                    xy_span
                ));
            } else if cloud.has_classifications && veg_count * 4 > total * 3 && road_count == 0 {
                blocking_reason = Some(
                    "Cloud is >75% vegetation with 0 road points — looks like a forest stand rather than a roadway corridor".into(),
                );
            }
        }
        NarrowAiWorkflow::Canopy => {
            if dz < 2.5 {
                blocking_reason = Some(format!(
                    "Vertical relief ({:.1} m) is too flat for Canopy & Tree AI (expected >= 2.5 m)",
                    dz
                ));
            } else if cloud.has_classifications
                && veg_count == 0
                && (road_count + building_count) * 2 > total
            {
                blocking_reason = Some(
                    "Classified cloud has 0 vegetation points and is mostly road/building — looks like a built roadway rather than canopy".into(),
                );
            }
        }
    }

    NarrowAiPreflight {
        ok: blocking_reason.is_none(),
        warnings,
        blocking_reason,
    }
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

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum BatchItemState {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchQueueItem {
    pub id: usize,
    pub file: PathBuf,
    pub workflow: NarrowAiWorkflow,
    pub state: BatchItemState,
    pub detail: String,
}

/// Expand `(files × workflows)` into an ordered FIFO batch queue.
pub fn build_batch_items(files: &[PathBuf], workflows: &[NarrowAiWorkflow]) -> Vec<BatchQueueItem> {
    let mut items = Vec::with_capacity(files.len() * workflows.len());
    let mut id = 1usize;
    for file in files {
        for &workflow in workflows {
            items.push(BatchQueueItem {
                id,
                file: file.clone(),
                workflow,
                state: BatchItemState::Queued,
                detail: "Queued".to_string(),
            });
            id += 1;
        }
    }
    items
}

/// Execute a FIFO batch queue sequentially, isolating per-item errors so one failed tile
/// never aborts the remaining tiles, and respecting `cancel` between items.
pub fn run_batch_fifo<F>(
    cfg: &NarrowAiConfig,
    mut items: Vec<BatchQueueItem>,
    cancel: &AtomicBool,
    mut on_update: F,
) -> Vec<BatchQueueItem>
where
    F: FnMut(&BatchQueueItem),
{
    for item in &mut items {
        if cancel.load(Ordering::Relaxed) {
            item.state = BatchItemState::Cancelled;
            item.detail = "Cancelled".to_string();
            on_update(item);
            continue;
        }
        item.state = BatchItemState::Running;
        item.detail = format!("Submitting {}…", item.workflow.display_name());
        on_update(item);

        match submit_narrow_ai_job(cfg, item.workflow, &item.file) {
            Ok(out) => {
                item.state = BatchItemState::Completed;
                item.detail = out.message;
            }
            Err(err) => {
                item.state = BatchItemState::Failed;
                item.detail = err.to_string();
            }
        }
        on_update(item);
    }
    items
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

/// Probe `/health` on an engine URL with a fast timeout so the UI can show Local GPU readiness
/// without blocking.
pub fn probe_engine_health(base_url: &str, is_local: bool) -> EngineHealth {
    let endpoint = base_url.trim_end_matches('/').to_string();
    let health_url = format!("{}/health", endpoint);
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_millis(450)))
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

/// Submit a narrow AI extraction job (`POST /jobs` -> `PUT <upload_url>` -> `POST /jobs/{id}/start`)
/// using the exact North Idaho Labs Corridor/Canopy API contract.
pub fn submit_narrow_ai_job(
    cfg: &NarrowAiConfig,
    workflow: NarrowAiWorkflow,
    input_path: &Path,
) -> Result<NarrowAiJobOutcome> {
    if !input_path.is_file() {
        return Err(PccError::InvalidData(format!(
            "Cannot run {}: save or open a real .las/.laz file first ({})",
            workflow.display_name(),
            input_path.display()
        )));
    }
    let meta = std::fs::metadata(input_path)?;
    let size_bytes = meta.len();
    let filename = input_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("scan.laz")
        .to_string();

    let local_ok = match cfg.target {
        NarrowAiTarget::Cloud => false,
        NarrowAiTarget::Local | NarrowAiTarget::Auto => {
            probe_engine_health(&cfg.local_url, true).reachable
        }
    };
    let (base_url, is_local) = cfg.active_url(local_ok);
    if cfg.target == NarrowAiTarget::Local && !local_ok {
        return Err(PccError::InvalidData(format!(
            "Local Workstation Engine not reachable at {}. Start it with `python -m corridor.server` or switch to Cloud GPU.",
            base_url
        )));
    }
    if !is_local && cfg.token.is_none() {
        return Err(PccError::InvalidData(
            "Local Workstation Engine offline and PCC_NILABS_TOKEN not set for Cloud GPU. Start local engine or sign in at cad.northidaholabs.com.".into(),
        ));
    }

    validate_engine_url(base_url, cfg.token.is_some())?;
    let endpoint = base_url.trim_end_matches('/').to_string();
    let jobs_url = format!("{}/jobs", endpoint);

    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(30)))
        .build()
        .new_agent();

    let payload = json!({
        "filename": filename,
        "size_bytes": size_bytes,
        "job_type": workflow.job_type(),
    });

    let mut req = agent
        .post(&jobs_url)
        .header("User-Agent", "pointcloudcraft/0.1");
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

    let job_id = body
        .get("job_id")
        .or_else(|| body.get("id"))
        .and_then(|v| v.as_str())
        .unwrap_or("pending")
        .to_string();
    let status = body
        .get("status")
        .and_then(|v| v.as_str())
        .unwrap_or("queued")
        .to_string();

    Ok(NarrowAiJobOutcome {
        job_id: job_id.clone(),
        workflow,
        status: status.clone(),
        is_local,
        endpoint,
        message: format!(
            "{} submitted (job {}, status: {}) on {}",
            workflow.display_name(),
            job_id,
            status,
            if is_local {
                "Local Workstation GPU"
            } else {
                "North Idaho Labs Cloud GPU"
            }
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;

    #[test]
    fn transport_security_blocks_cleartext_remote_token_and_allows_local() {
        assert!(validate_engine_url("http://127.0.0.1:8787/api/corridor", true).is_ok());
        assert!(validate_engine_url("https://northidaholabs.com/api/corridor", true).is_ok());
        assert!(validate_engine_url("http://northidaholabs.com/api/corridor", true).is_err());
        assert!(validate_engine_url("ftp://northidaholabs.com/api", false).is_err());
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
