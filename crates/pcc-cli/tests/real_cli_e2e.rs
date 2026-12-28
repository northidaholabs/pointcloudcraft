use pcc_core::{parse_control_line, write_control_token_to_path, MAX_CONTROL_LINE_BYTES};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const CDA_3DEP_LAZ: &str =
    "/home/jim/Projects/northidaholabs/infrastructure/runs/idaho-3dep/cda-road-crop-500x200.laz";

fn pcc_bin() -> &'static str {
    env!("CARGO_BIN_EXE_pcc")
}

fn resolve_real_laz_fixture() -> Option<PathBuf> {
    if let Ok(raw) = std::env::var("PCC_REAL_LAZ") {
        let p = PathBuf::from(raw.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let default_path = PathBuf::from(CDA_3DEP_LAZ);
    if default_path.is_file() {
        Some(default_path)
    } else {
        None
    }
}

#[test]
fn pcc_ctl_cli_roundtrips_ping_state_open_and_audit_over_loopback() {
    let runtime_dir = std::env::temp_dir().join(format!("pcc_cli_ctl_e2e_{}", std::process::id()));
    std::fs::create_dir_all(&runtime_dir).expect("create temp runtime dir");
    let token_path = runtime_dir.join("pointcloudcraft.token");
    let token = write_control_token_to_path(&token_path).expect("write control token");

    let listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0))).expect("bind loopback");
    let port = listener.local_addr().expect("local_addr").port();
    let seen_methods: Arc<Mutex<Vec<(String, Value)>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_clone = Arc::clone(&seen_methods);
    let token_server = token.clone();

    // Handle exactly 5 sequential CLI invocations and exit cleanly.
    let server = std::thread::spawn(move || {
        for _ in 0..5 {
            let (stream, _) = listener.accept().expect("accept");
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .expect("read timeout");
            stream
                .set_write_timeout(Some(Duration::from_secs(5)))
                .expect("write timeout");
            let mut writer = stream.try_clone().expect("clone stream");
            let mut reader = BufReader::new(stream.take(MAX_CONTROL_LINE_BYTES as u64));
            let mut line = String::new();
            reader.read_line(&mut line).expect("read request");

            let resp = match parse_control_line(&line, &token_server) {
                Ok((id, method, params)) => {
                    seen_clone
                        .lock()
                        .expect("lock seen")
                        .push((method.clone(), params.clone()));
                    let result = match method.as_str() {
                        "pcc.ping" => json!({ "status": "ok", "control_port": port }),
                        "pcc.state" => json!({ "cloud_name": "demo", "point_count": 135_000 }),
                        "pcc.open" => {
                            if params.get("demo").and_then(|v| v.as_bool()) == Some(true) {
                                json!({ "opened": "demo" })
                            } else {
                                json!({ "loading": params["path"] })
                            }
                        }
                        "pcc.audit" => {
                            json!({ "meets_uav_15_spec": true, "mean_density_per_sq_m": 120.5 })
                        }
                        other => {
                            let err = json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "error": { "code": -32601, "message": format!("Method not found: {}", other) }
                            });
                            writeln!(writer, "{}", err).expect("write err");
                            writer.flush().expect("flush");
                            continue;
                        }
                    };
                    json!({ "jsonrpc": "2.0", "id": id, "result": result })
                }
                Err(err_resp) => err_resp,
            };
            writeln!(writer, "{}", resp).expect("write resp");
            writer.flush().expect("flush");
        }
    });

    let run_ctl = |args: &[&str]| -> Value {
        let out = Command::new(pcc_bin())
            .args(args)
            .env("XDG_RUNTIME_DIR", &runtime_dir)
            .env("PCC_CONTROL_PORT", port.to_string())
            .output()
            .expect("spawn pcc ctl");
        assert!(
            out.status.success(),
            "pcc {:?} failed (status={:?})\nstdout: {}\nstderr: {}",
            args,
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
            panic!(
                "pcc {:?} emitted invalid JSON: {}\nstdout: {}",
                args,
                e,
                String::from_utf8_lossy(&out.stdout)
            )
        })
    };

    let ping = run_ctl(&["ctl", "ping"]);
    assert_eq!(ping["status"], "ok");

    let state = run_ctl(&["ctl", "state"]);
    assert_eq!(state["point_count"], 135_000);

    let open_file = run_ctl(&["ctl", "open", "/tmp/corridor.laz"]);
    assert_eq!(open_file["loading"], "/tmp/corridor.laz");

    let open_demo = run_ctl(&["ctl", "open", "demo"]);
    assert_eq!(open_demo["opened"], "demo");

    let audit = run_ctl(&["ctl", "pcc.audit"]);
    assert_eq!(audit["meets_uav_15_spec"], true);

    server.join().expect("server thread join");

    let seen = seen_methods.lock().expect("lock seen");
    let methods: Vec<&str> = seen.iter().map(|(m, _)| m.as_str()).collect();
    assert_eq!(
        methods,
        vec!["pcc.ping", "pcc.state", "pcc.open", "pcc.open", "pcc.audit"]
    );

    let _ = std::fs::remove_file(&token_path);
    let _ = std::fs::remove_dir(&runtime_dir);
}

#[test]
fn pcc_inspect_audit_and_mcp_work_on_real_laz() {
    let Some(path) = resolve_real_laz_fixture() else {
        eprintln!(
            "[skip] Real .laz fixture not present at {} (and PCC_REAL_LAZ unset)",
            CDA_3DEP_LAZ
        );
        return;
    };
    let path_str = path.to_string_lossy().to_string();

    // 1. `pcc inspect <real.laz>`
    let t_insp = Instant::now();
    let inspect_out = Command::new(pcc_bin())
        .args(["inspect", &path_str])
        .output()
        .expect("run pcc inspect");
    assert!(
        inspect_out.status.success(),
        "pcc inspect failed: {}",
        String::from_utf8_lossy(&inspect_out.stderr)
    );
    let inspect_json: Value =
        serde_json::from_slice(&inspect_out.stdout).expect("parse pcc inspect JSON");
    let point_count = inspect_json["point_count"]
        .as_u64()
        .expect("point_count u64");
    assert!(point_count > 0, "expected non-zero point_count");
    let origin = inspect_json["origin_world"]
        .as_array()
        .expect("origin_world array");
    assert_eq!(origin.len(), 3);
    for coord in origin {
        assert!(coord.as_f64().expect("f64 coord").is_finite());
    }
    let inspect_ms = t_insp.elapsed().as_millis();

    // 2. `pcc audit <real.laz>`
    let t_audit = Instant::now();
    let audit_out = Command::new(pcc_bin())
        .args(["audit", &path_str])
        .output()
        .expect("run pcc audit");
    assert!(
        audit_out.status.success(),
        "pcc audit failed: {}",
        String::from_utf8_lossy(&audit_out.stderr)
    );
    let audit_json: Value =
        serde_json::from_slice(&audit_out.stdout).expect("parse pcc audit JSON");
    assert_eq!(audit_json["point_count"].as_u64(), Some(point_count));
    let mean_density = audit_json["mean_density_per_sq_m"]
        .as_f64()
        .expect("mean_density_per_sq_m");
    let p10_density = audit_json["p10_density_per_sq_m"]
        .as_f64()
        .expect("p10_density_per_sq_m");
    assert!(mean_density.is_finite() && mean_density > 0.0);
    assert!(p10_density.is_finite() && p10_density > 0.0);
    let audit_ms = t_audit.elapsed().as_millis();

    // 3. `pcc mcp` over real stdio JSON-RPC (initialize + pcc_inspect_cloud + pcc_audit_scan)
    let t_mcp = Instant::now();
    let mut child = Command::new(pcc_bin())
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn pcc mcp");

    {
        let stdin = child.stdin.as_mut().expect("mcp stdin");
        let reqs = [
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {}
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "pcc_inspect_cloud",
                    "arguments": { "path": path_str }
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "pcc_audit_scan",
                    "arguments": { "path": path_str }
                }
            }),
        ];
        for r in &reqs {
            writeln!(stdin, "{}", r).expect("write mcp req");
        }
        stdin.flush().expect("flush mcp stdin");
    }

    let mcp_out = child.wait_with_output().expect("wait pcc mcp");
    assert!(
        mcp_out.status.success(),
        "pcc mcp failed: {}",
        String::from_utf8_lossy(&mcp_out.stderr)
    );
    let stdout_str = String::from_utf8(mcp_out.stdout).expect("utf8 mcp stdout");
    let lines: Vec<&str> = stdout_str
        .lines()
        .filter(|l| !l.trim().is_empty())
        .collect();
    assert_eq!(lines.len(), 3, "expected 3 JSON-RPC responses from pcc mcp");

    let init_resp: Value = serde_json::from_str(lines[0]).expect("parse init resp");
    assert_eq!(init_resp["id"], 1);
    assert_eq!(init_resp["result"]["serverInfo"]["name"], "pointcloudcraft");

    let insp_resp: Value = serde_json::from_str(lines[1]).expect("parse mcp inspect resp");
    assert_eq!(insp_resp["id"], 2);
    assert!(insp_resp["result"]["isError"].is_null());
    let mcp_insp_text = insp_resp["result"]["content"][0]["text"]
        .as_str()
        .expect("mcp inspect text");
    let mcp_insp_val: Value = serde_json::from_str(mcp_insp_text).expect("parse mcp inspect JSON");
    assert_eq!(mcp_insp_val["point_count"].as_u64(), Some(point_count));

    let aud_resp: Value = serde_json::from_str(lines[2]).expect("parse mcp audit resp");
    assert_eq!(aud_resp["id"], 3);
    assert!(aud_resp["result"]["isError"].is_null());
    let mcp_aud_text = aud_resp["result"]["content"][0]["text"]
        .as_str()
        .expect("mcp audit text");
    let mcp_aud_val: Value = serde_json::from_str(mcp_aud_text).expect("parse mcp audit JSON");
    assert_eq!(mcp_aud_val["point_count"].as_u64(), Some(point_count));
    assert!(mcp_aud_val["mean_density_per_sq_m"].as_f64().unwrap_or(0.0) > 0.0);

    eprintln!(
        "[real_cli_e2e] path={} pts={} mean={:.2} pts/m2 p10={:.2} pts/m2 inspect_ms={} audit_ms={} mcp_ms={}",
        path.display(),
        point_count,
        mean_density,
        p10_density,
        inspect_ms,
        audit_ms,
        t_mcp.elapsed().as_millis()
    );
}

#[test]
fn pcc_batch_accepts_help_advertised_workflow_aliases() {
    let help_out = Command::new(pcc_bin())
        .args(["batch", "--help"])
        .output()
        .expect("run pcc batch --help");
    assert!(
        help_out.status.success(),
        "pcc batch --help failed: {}",
        String::from_utf8_lossy(&help_out.stderr)
    );
    let help_text = String::from_utf8_lossy(&help_out.stdout);
    assert!(
        help_text.contains("roadway|corridor"),
        "expected roadway|corridor in batch --help:\n{}",
        help_text
    );
    assert!(
        help_text.contains("canopy|trees"),
        "expected canopy|trees in batch --help:\n{}",
        help_text
    );

    let missing_file = std::env::temp_dir()
        .join(format!(
            "pcc_batch_alias_nonexistent_{}.laz",
            std::process::id()
        ))
        .to_string_lossy()
        .to_string();

    let out = Command::new(pcc_bin())
        .args([
            "batch",
            "-w",
            "roadway",
            "-w",
            "trees",
            &missing_file,
            "--target",
            "local",
        ])
        .env("PCC_NILABS_LOCAL_URL", "http://127.0.0.1:1")
        .output()
        .expect("run pcc batch with roadway and trees");
    assert!(
        out.status.success(),
        "pcc batch -w roadway -w trees failed (status={:?})\nstdout: {}\nstderr: {}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let parsed: Value = serde_json::from_slice(&out.stdout).expect("parse batch JSON output");
    assert_eq!(parsed["total"], 2);
    assert_eq!(parsed["items"][0]["workflow"], "corridor");
    assert_eq!(parsed["items"][1]["workflow"], "canopy");

    let dedup_out = Command::new(pcc_bin())
        .args([
            "batch",
            "-w",
            "roadway",
            "-w",
            "corridor",
            &missing_file,
            "--target",
            "local",
        ])
        .env("PCC_NILABS_LOCAL_URL", "http://127.0.0.1:1")
        .output()
        .expect("run pcc batch with duplicate roadway and corridor");
    assert!(
        dedup_out.status.success(),
        "pcc batch -w roadway -w corridor failed (status={:?})\nstdout: {}\nstderr: {}",
        dedup_out.status,
        String::from_utf8_lossy(&dedup_out.stdout),
        String::from_utf8_lossy(&dedup_out.stderr)
    );
    let dedup_parsed: Value =
        serde_json::from_slice(&dedup_out.stdout).expect("parse dedup batch JSON output");
    assert_eq!(dedup_parsed["total"], 1);
    assert_eq!(dedup_parsed["items"][0]["workflow"], "corridor");

    let bogus_out = Command::new(pcc_bin())
        .args(["batch", "-w", "bogus", &missing_file, "--target", "local"])
        .env("PCC_NILABS_LOCAL_URL", "http://127.0.0.1:1")
        .output()
        .expect("run pcc batch with bogus workflow");
    assert!(!bogus_out.status.success());
    let bogus_stderr = String::from_utf8_lossy(&bogus_out.stderr);
    assert!(
        bogus_stderr.contains("Unknown workflow 'bogus'"),
        "expected Unknown workflow 'bogus' in stderr, got:\n{}",
        bogus_stderr
    );
}
