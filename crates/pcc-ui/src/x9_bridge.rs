//! Live X9 Bridge integration state, background polling workers, 3D multi-station `.tzf` sync,
//! and JSON-RPC handlers (`pcc.x9_status`, `pcc.x9_sync`).

use crate::PccApp;
use pcc_core::{
    build_point_cloud_from_world_points, decode_tzf_points_world, download_x9_scan_tzf,
    fetch_x9_mission, fetch_x9_next_station_plan, fetch_x9_projects, fetch_x9_registration,
    fetch_x9_scans, fetch_x9_status, probe_x9_health, propose_x9_next_station, sign_off_x9_mission,
    trigger_x9_scan, DxfPoint3d, PointCloud, QaFlag, QaQueue, QaStatus, X9BridgeConfig, X9Health,
    X9Mission, X9NextStationMarker, X9NextStationPlan, X9NextStationRequest, X9Project,
    X9Registration, X9ScanRequest, X9ScanSummary, X9Status, DEFAULT_X9_BRIDGE_URL,
};
use serde_json::{json, Value};
use std::sync::mpsc::{self, Receiver};
use std::time::Instant;

pub(crate) struct X9RefreshSnapshot {
    pub(crate) health: X9Health,
    pub(crate) status: X9Status,
    pub(crate) projects: Vec<X9Project>,
    pub(crate) selected_project_id: Option<String>,
    pub(crate) scans: Vec<X9ScanSummary>,
    pub(crate) registration: Option<X9Registration>,
    pub(crate) mission: Option<X9Mission>,
    pub(crate) next_plan: Option<X9NextStationPlan>,
}

pub(crate) struct X9SyncPayload {
    pub(crate) cloud: PointCloud,
    pub(crate) station_points: Vec<DxfPoint3d>,
    pub(crate) next_station_flags: Vec<QaFlag>,
    pub(crate) synced_stations: usize,
    pub(crate) elapsed_ms: u128,
}

pub(crate) struct X9ScannerState {
    pub(crate) show_window: bool,
    pub(crate) url_input: String,
    pub(crate) token_input: String,
    pub(crate) connected: bool,
    pub(crate) health: Option<X9Health>,
    pub(crate) status: Option<X9Status>,
    pub(crate) projects: Vec<X9Project>,
    pub(crate) selected_project_id: Option<String>,
    pub(crate) scans: Vec<X9ScanSummary>,
    pub(crate) registration: Option<X9Registration>,
    pub(crate) mission: Option<X9Mission>,
    pub(crate) next_plan: Option<X9NextStationPlan>,
    pub(crate) selected_scan_mode: String,
    pub(crate) confirm_trigger_scan: bool,
    pub(crate) confirm_sign_off: bool,
    pub(crate) status_message: String,
    pub(crate) last_error: Option<String>,
    pub(crate) last_synced_stations: usize,
    pub(crate) refresh_rx: Option<Receiver<Result<X9RefreshSnapshot, String>>>,
    pub(crate) sync_rx: Option<Receiver<Result<X9SyncPayload, String>>>,
    pub(crate) action_rx: Option<Receiver<Result<String, String>>>,
}

impl Default for X9ScannerState {
    fn default() -> Self {
        let env_cfg = X9BridgeConfig::from_env();
        Self {
            show_window: false,
            url_input: env_cfg.base_url,
            token_input: env_cfg.bearer_token.unwrap_or_default(),
            connected: false,
            health: None,
            status: None,
            projects: Vec::new(),
            selected_project_id: None,
            scans: Vec::new(),
            registration: None,
            mission: None,
            next_plan: None,
            selected_scan_mode: "STD_L0".to_string(),
            confirm_trigger_scan: false,
            confirm_sign_off: false,
            status_message: format!("Ready · Bridge URL {}", DEFAULT_X9_BRIDGE_URL),
            last_error: None,
            last_synced_stations: 0,
            refresh_rx: None,
            sync_rx: None,
            action_rx: None,
        }
    }
}

impl X9ScannerState {
    pub(crate) fn has_bg_work(&self) -> bool {
        self.refresh_rx.is_some() || self.sync_rx.is_some() || self.action_rx.is_some()
    }

    pub(crate) fn config(&self) -> X9BridgeConfig {
        let base_url = if self.url_input.trim().is_empty() {
            DEFAULT_X9_BRIDGE_URL.to_string()
        } else {
            self.url_input.trim().to_string()
        };
        let bearer_token = {
            let trimmed = self.token_input.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        };
        X9BridgeConfig {
            base_url,
            bearer_token,
            timeout_secs: 15,
        }
    }

    pub(crate) fn apply_refresh_snapshot(&mut self, snap: X9RefreshSnapshot) {
        self.connected = snap.health.ok;
        self.health = Some(snap.health);
        self.status = Some(snap.status);
        self.projects = snap.projects;
        self.selected_project_id = snap.selected_project_id;
        self.scans = snap.scans;
        self.registration = snap.registration;
        self.mission = snap.mission;
        self.next_plan = snap.next_plan;
        self.last_error = None;
        let station_count = self
            .registration
            .as_ref()
            .map(|r| r.stations.len())
            .unwrap_or(0);
        self.status_message = format!(
            "Connected · {} project(s), {} scan(s), {} registered station(s)",
            self.projects.len(),
            self.scans.len(),
            station_count
        );
    }

    pub(crate) fn latest_full_dome_scan_id(&self) -> Option<String> {
        self.scans
            .iter()
            .find(|s| s.kind == "full_dome")
            .or_else(|| self.scans.first())
            .map(|s| s.scan_id.clone())
    }
}

fn fetch_refresh_snapshot(
    cfg: &X9BridgeConfig,
    preferred_project_id: Option<&str>,
) -> Result<X9RefreshSnapshot, String> {
    let health = probe_x9_health(cfg).map_err(|e| e.to_string())?;
    let status = fetch_x9_status(cfg).map_err(|e| e.to_string())?;
    let projects = fetch_x9_projects(cfg).unwrap_or_default();
    let selected_project_id = preferred_project_id
        .and_then(|pid| {
            projects
                .iter()
                .find(|p| p.project_id == pid)
                .map(|p| p.project_id.clone())
        })
        .or_else(|| projects.first().map(|p| p.project_id.clone()));

    let scans = fetch_x9_scans(cfg, selected_project_id.as_deref()).unwrap_or_default();
    let registration = selected_project_id
        .as_deref()
        .and_then(|pid| fetch_x9_registration(cfg, pid).ok());
    let mission = selected_project_id
        .as_deref()
        .and_then(|pid| fetch_x9_mission(cfg, pid).ok());
    let latest_scan_id = scans
        .iter()
        .find(|s| s.kind == "full_dome")
        .or_else(|| scans.first())
        .map(|s| s.scan_id.clone());
    let next_plan = latest_scan_id
        .as_deref()
        .and_then(|sid| fetch_x9_next_station_plan(cfg, sid).ok());

    Ok(X9RefreshSnapshot {
        health,
        status,
        projects,
        selected_project_id,
        scans,
        registration,
        mission,
        next_plan,
    })
}

fn sync_stations_blocking(
    cfg: &X9BridgeConfig,
    project_id: Option<&str>,
    cached_reg: Option<&X9Registration>,
    cached_plan: Option<&X9NextStationPlan>,
) -> Result<X9SyncPayload, String> {
    let started = Instant::now();
    let reg = match cached_reg {
        Some(r) if !r.stations.is_empty() => Some(r.clone()),
        _ => project_id.and_then(|pid| fetch_x9_registration(cfg, pid).ok()),
    };

    // Build list of (station_num, scan_id, turn_deg, xyz_m) to download & merge.
    let mut targets: Vec<(u32, String, f64, [f64; 3])> = Vec::new();
    if let Some(r) = &reg {
        for st in &r.stations {
            if !st.placed || st.scan_id.is_empty() {
                continue;
            }
            let turn = st.turn_deg.unwrap_or(0.0);
            let xyz = match st.xyz_m.as_deref() {
                Some([x, y, z]) => [*x, *y, *z],
                _ => [0.0, 0.0, 0.0],
            };
            targets.push((st.station, st.scan_id.clone(), turn, xyz));
        }
    }

    if targets.is_empty() {
        let scans = fetch_x9_scans(cfg, project_id).map_err(|e| e.to_string())?;
        if let Some(first) = scans
            .iter()
            .find(|s| s.kind == "full_dome")
            .or_else(|| scans.first())
        {
            targets.push((
                first.station.unwrap_or(1),
                first.scan_id.clone(),
                0.0,
                [0.0, 0.0, 0.0],
            ));
        }
    }

    if targets.is_empty() {
        return Err("No scans available on the X9 bridge to sync".to_string());
    }

    let mut merged_world: Vec<([f64; 3], f32)> = Vec::new();
    let mut station_points: Vec<DxfPoint3d> = Vec::with_capacity(targets.len());
    let mut synced_stations = 0usize;

    for (station_num, scan_id, turn_deg, xyz_m) in &targets {
        let bytes = download_x9_scan_tzf(cfg, scan_id).map_err(|e| e.to_string())?;
        let pts = decode_tzf_points_world(bytes, *turn_deg, *xyz_m).map_err(|e| e.to_string())?;
        merged_world.extend(pts);
        station_points.push(DxfPoint3d {
            layer: format!("X9_STATION_{}", station_num),
            pos: *xyz_m,
        });
        synced_stations += 1;
    }

    let cloud_name = match project_id {
        Some(pid) => format!("X9 Live ({}, {} stn)", pid, synced_stations),
        None => format!("X9 Live ({} stn)", synced_stations),
    };
    let cloud = build_point_cloud_from_world_points(cloud_name, None, None, &merged_world)
        .map_err(|e| e.to_string())?;

    // Build 3D next-station tripod QA pins from the next-station plan (if available).
    let plan = match cached_plan {
        Some(p) => Some(p.clone()),
        None => targets
            .last()
            .and_then(|(_, sid, _, _)| fetch_x9_next_station_plan(cfg, sid).ok()),
    };
    let mut next_station_flags = Vec::new();
    if let Some(p) = plan {
        for cand in p.candidates.iter().take(3) {
            if cand.xy_m.len() >= 2 {
                let wx = cand.xy_m[0];
                let wy = cand.xy_m[1];
                let wz = cloud.bounds.min_world[2];
                let lx = (wx - cloud.origin_world.x) as f32;
                let ly = (wy - cloud.origin_world.y) as f32;
                let lz = (wz - cloud.origin_world.z) as f32;
                next_station_flags.push(QaFlag {
                    id: format!("X9-NEXT-{}", cand.rank),
                    layer: "X9_NEXT_STATION".to_string(),
                    reason: format!(
                        "Proposed next tripod #{} · {:.1} m walk · reveals {:.1} m² hidden",
                        cand.rank, cand.walk_m, cand.sees_hidden_m2
                    ),
                    confidence: 0.9,
                    pos_local: [lx, ly, lz + 1.5],
                    polyline_local: vec![[lx, ly, lz], [lx, ly, lz + 1.6]],
                    status: QaStatus::Pending,
                });
            }
        }
    }

    Ok(X9SyncPayload {
        cloud,
        station_points,
        next_station_flags,
        synced_stations,
        elapsed_ms: started.elapsed().as_millis(),
    })
}

impl PccApp {
    pub(crate) fn start_x9_refresh(&mut self) {
        if self.x9_scanner.refresh_rx.is_some() {
            return;
        }
        let cfg = self.x9_scanner.config();
        let preferred_proj = self.x9_scanner.selected_project_id.clone();
        let (tx, rx) = mpsc::channel();
        self.x9_scanner.refresh_rx = Some(rx);
        self.x9_scanner.status_message = format!("Connecting to {}…", cfg.base_url);
        self.x9_scanner.last_error = None;

        std::thread::spawn(move || {
            let outcome = fetch_refresh_snapshot(&cfg, preferred_proj.as_deref());
            if tx.send(outcome).is_err() {
                // UI closed before refresh completed.
            }
        });
    }

    pub(crate) fn start_x9_sync_to_3d(&mut self) {
        if self.x9_scanner.sync_rx.is_some() {
            return;
        }
        let cfg = self.x9_scanner.config();
        let project_id = self.x9_scanner.selected_project_id.clone();
        let cached_reg = self.x9_scanner.registration.clone();
        let cached_plan = self.x9_scanner.next_plan.clone();
        let (tx, rx) = mpsc::channel();
        self.x9_scanner.sync_rx = Some(rx);
        self.x9_scanner.status_message = "Downloading & decoding X9 .tzf stations…".into();
        self.x9_scanner.last_error = None;

        std::thread::spawn(move || {
            let outcome = sync_stations_blocking(
                &cfg,
                project_id.as_deref(),
                cached_reg.as_ref(),
                cached_plan.as_ref(),
            );
            if tx.send(outcome).is_err() {
                // UI closed before sync completed.
            }
        });
    }

    pub(crate) fn start_x9_approve_next_station(&mut self) {
        if self.x9_scanner.action_rx.is_some() {
            return;
        }
        let Some(plan) = self.x9_scanner.next_plan.clone() else {
            self.x9_scanner.last_error = Some("No next-station plan available yet".into());
            return;
        };
        let Some(cand) = plan.candidates.first() else {
            self.x9_scanner.last_error = Some("Next-station plan has no candidate spots".into());
            return;
        };
        let scan_id = if !plan.scan_id.is_empty() {
            plan.scan_id
        } else if let Some(sid) = self.x9_scanner.latest_full_dome_scan_id() {
            sid
        } else {
            self.x9_scanner.last_error =
                Some("No scan_id available for next-station proposal".into());
            return;
        };
        let (mx, my) = match cand.preview_px.as_deref() {
            Some([x, y]) => (*x, *y),
            _ => (0, 0),
        };
        let req = X9NextStationRequest {
            marker: X9NextStationMarker {
                x: mx,
                y: my,
                label: Some(format!("PCC Next #{}", cand.rank)),
            },
            note: format!(
                "Approved in PointCloudCraft: {:.1} m walk, reveals {:.1} m² hidden ground",
                cand.walk_m, cand.sees_hidden_m2
            ),
        };
        let cfg = self.x9_scanner.config();
        let (tx, rx) = mpsc::channel();
        self.x9_scanner.action_rx = Some(rx);
        self.x9_scanner.status_message = "Sending next-station approval…".into();

        std::thread::spawn(move || {
            let res = propose_x9_next_station(&cfg, &scan_id, &req)
                .map(|ns| format!("Approved next station on scan {}", ns.scan_id))
                .map_err(|e| e.to_string());
            if tx.send(res).is_err() {
                // UI closed.
            }
        });
    }

    pub(crate) fn start_x9_trigger_scan(&mut self, human_approved: bool) {
        if self.x9_scanner.action_rx.is_some() {
            return;
        }
        let Some(project_id) = self.x9_scanner.selected_project_id.clone() else {
            self.x9_scanner.last_error = Some("Select or connect a project before scanning".into());
            return;
        };
        let req = X9ScanRequest {
            project_id,
            kind: "full_dome".to_string(),
            mode: self.x9_scanner.selected_scan_mode.clone(),
            color: false,
            note: Some("Human-approved scan triggered from PointCloudCraft".to_string()),
        };
        let cfg = self.x9_scanner.config();
        let (tx, rx) = mpsc::channel();
        self.x9_scanner.action_rx = Some(rx);
        self.x9_scanner.confirm_trigger_scan = false;
        self.x9_scanner.status_message = "Queueing approved X9 scan…".into();

        std::thread::spawn(move || {
            let res = trigger_x9_scan(&cfg, &req, human_approved)
                .map(|job| format!("Queued scan job {} ({})", job.job_id, job.state))
                .map_err(|e| e.to_string());
            if tx.send(res).is_err() {
                // UI closed.
            }
        });
    }

    pub(crate) fn start_x9_sign_off(&mut self, human_approved: bool) {
        if self.x9_scanner.action_rx.is_some() {
            return;
        }
        let Some(project_id) = self.x9_scanner.selected_project_id.clone() else {
            self.x9_scanner.last_error = Some("No active project to sign off".into());
            return;
        };
        let cfg = self.x9_scanner.config();
        let (tx, rx) = mpsc::channel();
        self.x9_scanner.action_rx = Some(rx);
        self.x9_scanner.confirm_sign_off = false;
        self.x9_scanner.status_message = "Signing off X9 mission…".into();

        std::thread::spawn(move || {
            let res = sign_off_x9_mission(
                &cfg,
                &project_id,
                Some("PointCloudCraft 3D Cockpit"),
                human_approved,
            )
            .map(|m| format!("Mission {} signed off (state: {})", m.mission_id, m.state))
            .map_err(|e| e.to_string());
            if tx.send(res).is_err() {
                // UI closed.
            }
        });
    }

    pub(crate) fn apply_x9_sync_payload(&mut self, payload: X9SyncPayload) {
        let synced = payload.synced_stations;
        let pts_len = payload.cloud.points.len();
        self.apply_load_result(Ok(payload.cloud), payload.elapsed_ms);
        self.added_points = payload.station_points;
        if !payload.next_station_flags.is_empty() {
            self.qa_queue = QaQueue {
                flags: payload.next_station_flags,
                active_index: 0,
            };
        }
        self.refresh_lines();
        self.x9_scanner.last_synced_stations = synced;
        self.x9_scanner.last_error = None;
        self.x9_scanner.status_message = format!(
            "Synced {} station(s) ({} pts) + 3D markers into viewport",
            synced, pts_len
        );
        self.status_msg = self.x9_scanner.status_message.clone();
    }

    pub(crate) fn poll_x9_scanner(&mut self) {
        if let Some(rx) = &self.x9_scanner.refresh_rx {
            if let Ok(res) = rx.try_recv() {
                self.x9_scanner.refresh_rx = None;
                match res {
                    Ok(snap) => self.x9_scanner.apply_refresh_snapshot(snap),
                    Err(e) => {
                        self.x9_scanner.connected = false;
                        self.x9_scanner.last_error = Some(e.clone());
                        self.x9_scanner.status_message = format!("Bridge offline: {}", e);
                    }
                }
            }
        }

        if let Some(rx) = &self.x9_scanner.sync_rx {
            if let Ok(res) = rx.try_recv() {
                self.x9_scanner.sync_rx = None;
                match res {
                    Ok(payload) => self.apply_x9_sync_payload(payload),
                    Err(e) => {
                        self.x9_scanner.last_error = Some(e.clone());
                        self.x9_scanner.status_message = format!("Sync failed: {}", e);
                    }
                }
            }
        }

        if let Some(rx) = &self.x9_scanner.action_rx {
            if let Ok(res) = rx.try_recv() {
                self.x9_scanner.action_rx = None;
                match res {
                    Ok(msg) => {
                        self.x9_scanner.last_error = None;
                        self.x9_scanner.status_message = msg.clone();
                        self.status_msg = msg;
                        self.start_x9_refresh();
                    }
                    Err(e) => {
                        self.x9_scanner.last_error = Some(e.clone());
                        self.x9_scanner.status_message = format!("Action failed: {}", e);
                    }
                }
            }
        }
    }

    pub(crate) fn handle_rpc_x9_status(&mut self, id: Value, params: &Value) -> Option<Value> {
        if let Some(url) = params.get("bridge_url").and_then(|v| v.as_str()) {
            if !url.trim().is_empty() {
                self.x9_scanner.url_input = url.trim().to_string();
            }
        }
        if let Some(tok) = params.get("token").and_then(|v| v.as_str()) {
            self.x9_scanner.token_input = tok.trim().to_string();
        }
        if let Some(pid) = params.get("project_id").and_then(|v| v.as_str()) {
            if !pid.trim().is_empty() {
                self.x9_scanner.selected_project_id = Some(pid.trim().to_string());
            }
        }

        let do_refresh = params
            .get("refresh")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        if do_refresh {
            let cfg = self.x9_scanner.config();
            match fetch_refresh_snapshot(&cfg, self.x9_scanner.selected_project_id.as_deref()) {
                Ok(snap) => self.x9_scanner.apply_refresh_snapshot(snap),
                Err(e) => {
                    self.x9_scanner.connected = false;
                    self.x9_scanner.last_error = Some(e.clone());
                    self.x9_scanner.status_message = format!("Bridge offline: {}", e);
                }
            }
        }

        Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "connected": self.x9_scanner.connected,
                "bridge_url": self.x9_scanner.url_input,
                "show_x9_scanner": self.x9_scanner.show_window,
                "selected_project_id": self.x9_scanner.selected_project_id,
                "health": self.x9_scanner.health,
                "status": self.x9_scanner.status,
                "projects": self.x9_scanner.projects,
                "scans_count": self.x9_scanner.scans.len(),
                "registration": self.x9_scanner.registration,
                "mission": self.x9_scanner.mission,
                "next_plan": self.x9_scanner.next_plan,
                "last_synced_stations": self.x9_scanner.last_synced_stations,
                "last_error": self.x9_scanner.last_error,
            }
        }))
    }

    pub(crate) fn handle_rpc_x9_sync(&mut self, id: Value, params: &Value) -> Option<Value> {
        if let Some(url) = params.get("bridge_url").and_then(|v| v.as_str()) {
            if !url.trim().is_empty() {
                self.x9_scanner.url_input = url.trim().to_string();
            }
        }
        if let Some(tok) = params.get("token").and_then(|v| v.as_str()) {
            self.x9_scanner.token_input = tok.trim().to_string();
        }
        if let Some(pid) = params.get("project_id").and_then(|v| v.as_str()) {
            if !pid.trim().is_empty() {
                self.x9_scanner.selected_project_id = Some(pid.trim().to_string());
            }
        }
        let cfg = self.x9_scanner.config();
        let pid = self.x9_scanner.selected_project_id.clone();
        match sync_stations_blocking(
            &cfg,
            pid.as_deref(),
            self.x9_scanner.registration.as_ref(),
            self.x9_scanner.next_plan.as_ref(),
        ) {
            Ok(payload) => {
                let synced = payload.synced_stations;
                let pts = payload.cloud.points.len();
                let markers = payload.station_points.len();
                let next_pins = payload.next_station_flags.len();
                self.apply_x9_sync_payload(payload);
                self.agent_toast = Some((
                    format!("Synced {} X9 station(s) ({} pts)", synced, pts),
                    Instant::now(),
                ));
                Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "synced": true,
                        "synced_stations": synced,
                        "point_count": pts,
                        "station_markers": markers,
                        "next_station_pins": next_pins,
                        "cloud_name": self.cloud.name,
                    }
                }))
            }
            Err(msg) => Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32000, "message": msg }
            })),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;

    #[test]
    fn rpc_x9_status_without_refresh_returns_default_state() {
        let mut app = test_app(false);
        let resp = app
            .handle_control_rpc(
                json!(1),
                "pcc.x9_status",
                &json!({ "refresh": false, "bridge_url": "http://127.0.0.1:8795/v1" }),
            )
            .unwrap();
        assert_eq!(resp["result"]["connected"], false);
        assert_eq!(resp["result"]["bridge_url"], "http://127.0.0.1:8795/v1");
        assert_eq!(resp["result"]["show_x9_scanner"], false);
    }
}
