use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn pcc_bin() -> &'static str {
    env!("CARGO_BIN_EXE_pcc")
}

/// Spawn `pcc mcp` in an isolated environment (no live desktop token, unused port, no cloud token),
/// send newline-delimited JSON-RPC messages over stdin, and collect parsed JSON responses from stdout.
fn run_mcp_session(raw_lines: &[String], extra_env: &[(&str, &str)]) -> Vec<Value> {
    let isolated_runtime = std::env::temp_dir().join(format!(
        "pcc_mcp_e2e_rt_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&isolated_runtime).expect("create isolated runtime dir");

    let mut cmd = Command::new(pcc_bin());
    cmd.arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("XDG_RUNTIME_DIR", &isolated_runtime)
        .env("PCC_CONTROL_PORT", "19999")
        .env_remove("NILABS_CLOUD_TOKEN")
        .env_remove("PCC_CLOUD_TOKEN")
        .env_remove("PCC_MODEL_DIR");
    for (k, v) in extra_env {
        cmd.env(k, v);
    }

    let mut child = cmd.spawn().expect("spawn pcc mcp");
    {
        let stdin = child.stdin.as_mut().expect("mcp stdin");
        for line in raw_lines {
            writeln!(stdin, "{}", line).expect("write mcp line");
        }
        stdin.flush().expect("flush mcp stdin");
    }

    let out = child.wait_with_output().expect("wait pcc mcp");
    std::fs::remove_dir_all(&isolated_runtime).ok();
    assert!(
        out.status.success(),
        "pcc mcp exited with {:?}\nstderr: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );

    let stdout_str = String::from_utf8(out.stdout).expect("utf8 stdout");
    stdout_str
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            serde_json::from_str::<Value>(l)
                .unwrap_or_else(|e| panic!("invalid JSON line from pcc mcp: {} -> {}", e, l))
        })
        .collect()
}

fn write_synthetic_epsg2243_usft_las(path: &Path) -> ([f64; 3], [f64; 3], usize) {
    // Idaho West State Plane (EPSG:2243), US Survey Feet (GeoKey 3076 = 9003).
    let ox = 2_450_123.456_f64;
    let oy = 1_980_654.321_f64;
    let oz = 2_150.250_f64;

    let mut builder = las::Builder::from((1, 2));
    builder.point_format = las::point::Format::new(0).expect("LAS point format 0");
    builder.transforms = las::Vector {
        x: las::Transform {
            scale: 0.001,
            offset: ox,
        },
        y: las::Transform {
            scale: 0.001,
            offset: oy,
        },
        z: las::Transform {
            scale: 0.001,
            offset: oz,
        },
    };
    // GeoKeyDirectoryTag: header (1, 1, 0, 2 keys), 3072 -> 2243 (EPSG:2243), 3076 -> 9003 (US Survey Foot).
    let shorts: [u16; 12] = [1, 1, 0, 2, 3072, 0, 1, 2243, 3076, 0, 1, 9003];
    let mut vlr_data = Vec::with_capacity(shorts.len() * 2);
    for s in shorts {
        vlr_data.extend_from_slice(&s.to_le_bytes());
    }
    builder.vlrs.push(las::Vlr {
        user_id: "LASF_Projection".into(),
        record_id: 34735,
        description: "GeoKeyDirectoryTag".into(),
        data: vlr_data,
    });

    let header = builder.into_header().expect("LAS header");
    let nx = 20usize;
    let ny = 20usize;
    let step = 0.5_f64; // 0.5 US Survey Feet spacing (~10 ft x 10 ft patch)
    let mut writer = las::Writer::from_path(path, header).expect("LAS writer");
    for ix in 0..nx {
        for iy in 0..ny {
            let pt = las::Point {
                x: ox + ix as f64 * step,
                y: oy + iy as f64 * step,
                z: oz + (ix as f64) * 0.02,
                intensity: 180,
                classification: las::point::Classification::Ground,
                ..Default::default()
            };
            writer.write_point(pt).expect("write LAS point");
        }
    }
    writer.close().expect("close LAS writer");

    let min_world = [ox, oy, oz];
    let max_world = [
        ox + (nx - 1) as f64 * step,
        oy + (ny - 1) as f64 * step,
        oz + (nx - 1) as f64 * 0.02,
    ];
    (min_world, max_world, nx * ny)
}

#[test]
fn mcp_initialize_and_tools_list_register_all_23_tools_with_valid_schemas() {
    let reqs = vec![
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }).to_string(),
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }).to_string(),
        json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {} }).to_string(),
    ];

    let resps = run_mcp_session(&reqs, &[]);
    // Notification must produce no response -> exactly 2 responses.
    assert_eq!(resps.len(), 2);

    assert_eq!(resps[0]["id"], 1);
    assert_eq!(resps[0]["result"]["serverInfo"]["name"], "pointcloudcraft");
    assert_eq!(resps[0]["result"]["protocolVersion"], "2024-11-05");

    assert_eq!(resps[1]["id"], 2);
    let tools = resps[1]["result"]["tools"].as_array().expect("tools array");
    assert_eq!(tools.len(), 67, "expected exactly 67 MCP tools");

    let expected: BTreeSet<&str> = [
        "pcc_inspect_cloud",
        "pcc_audit_scan",
        "pcc_live_state",
        "pcc_live_audit",
        "pcc_live_open",
        "pcc_append_clouds",
        "pcc_live_view",
        "pcc_live_screenshot",
        "pcc_extract",
        "pcc_run_narrow_ai",
        "pcc_batch_submit",
        "pcc_batch_status",
        "pcc_load_overlay",
        "pcc_measure",
        "pcc_draft_polyline",
        "pcc_profile_section",
        "pcc_save_workspace",
        "pcc_load_workspace",
        "pcc_review_feature",
        "pcc_edit_feature",
        "pcc_fence_edit",
        "pcc_adapt_local",
        "pcc_extract_native",
        "pcc_live_ui",
        "pcc_x9_status",
        "pcc_x9_sync",
        "pcc_export_survey",
        "pcc_load_gcp",
        "pcc_build_surface",
        "pcc_report_bug",
        "pcc_set_units",
        "pcc_classify_ground",
        "pcc_align",
        "pcc_volume",
        "pcc_diff",
        "pcc_alignment",
        "pcc_template_step",
        "pcc_clearance",
        "pcc_export_raster",
        "pcc_subsample",
        "pcc_crop_box",
        "pcc_segment",
        "pcc_export_ifc",
        "pcc_load_mesh",
        "pcc_diff_mesh",
        "pcc_export_bcf",
        "pcc_ifc_audit",
        "pcc_ifc_fix",
        "pcc_export_sim",
        "pcc_scene_list",
        "pcc_scene_select",
        "pcc_scene_mutate",
        "pcc_scene_merge",
        "pcc_scene_transform",
        "pcc_scalar_list",
        "pcc_scalar_display",
        "pcc_scalar_filter",
        "pcc_scalar_calc",
        "pcc_get_camera",
        "pcc_set_camera",
        "pcc_list_viewpoints",
        "pcc_add_viewpoint",
        "pcc_update_viewpoint",
        "pcc_delete_viewpoint",
        "pcc_play_camera_path",
        "pcc_stop_camera_path",
        "pcc_export_flythrough",
    ]
    .into_iter()
    .collect();

    let mut actual = BTreeSet::new();
    for tool in tools {
        let name = tool["name"].as_str().expect("tool name string");
        assert!(
            !tool["description"].as_str().unwrap_or("").trim().is_empty(),
            "tool {} missing description",
            name
        );
        let schema = tool["inputSchema"]
            .as_object()
            .unwrap_or_else(|| panic!("tool {} missing inputSchema object", name));
        assert_eq!(
            schema.get("type").and_then(|v| v.as_str()),
            Some("object"),
            "tool {} inputSchema.type must be 'object'",
            name
        );
        assert!(
            schema
                .get("properties")
                .and_then(|v| v.as_object())
                .is_some(),
            "tool {} inputSchema.properties must be an object",
            name
        );
        actual.insert(name);
    }

    assert_eq!(actual, expected);
}

#[test]
fn mcp_headless_inspect_and_audit_detect_us_survey_feet_epsg2243_and_f64_bounds() {
    let las_path =
        std::env::temp_dir().join(format!("pcc_mcp_e2e_epsg2243_{}.las", std::process::id()));
    let (min_w, max_w, expected_pts) = write_synthetic_epsg2243_usft_las(&las_path);
    let las_str = las_path.to_string_lossy().to_string();

    let reqs = vec![
        json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "pcc_inspect_cloud",
                "arguments": { "path": las_str }
            }
        })
        .to_string(),
        json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "pcc_audit_scan",
                "arguments": { "path": las_str }
            }
        })
        .to_string(),
    ];

    let resps = run_mcp_session(&reqs, &[]);
    std::fs::remove_file(&las_path).ok();
    assert_eq!(resps.len(), 2);

    // 1. Inspect result checks: EPSG:2243, us-ft, exact f64 world bounds.
    assert!(resps[0]["result"]["isError"].is_null());
    let insp_text = resps[0]["result"]["content"][0]["text"]
        .as_str()
        .expect("inspect text");
    let insp: Value = serde_json::from_str(insp_text).expect("inspect JSON");
    assert_eq!(insp["point_count"].as_u64(), Some(expected_pts as u64));
    assert_eq!(insp["crs"]["label"], "EPSG:2243");
    assert_eq!(insp["crs"]["units"], "us-ft");

    let min_arr = insp["bounds"]["min_world"]
        .as_array()
        .expect("bounds.min_world array");
    let max_arr = insp["bounds"]["max_world"]
        .as_array()
        .expect("bounds.max_world array");
    for i in 0..3 {
        let got_min = min_arr[i].as_f64().expect("f64 min_world");
        let got_max = max_arr[i].as_f64().expect("f64 max_world");
        assert!(
            (got_min - min_w[i]).abs() < 0.01,
            "min_world[{}] mismatch: got {}, expected {}",
            i,
            got_min,
            min_w[i]
        );
        assert!(
            (got_max - max_w[i]).abs() < 0.01,
            "max_world[{}] mismatch: got {}, expected {}",
            i,
            got_max,
            max_w[i]
        );
    }

    // 2. Audit result checks: point_count matches and density is finite & positive.
    assert!(resps[1]["result"]["isError"].is_null());
    let aud_text = resps[1]["result"]["content"][0]["text"]
        .as_str()
        .expect("audit text");
    let aud: Value = serde_json::from_str(aud_text).expect("audit JSON");
    assert_eq!(aud["point_count"].as_u64(), Some(expected_pts as u64));
    assert_eq!(aud["crs_units"], "us-ft");
    assert!(aud["mean_density_per_sq_m"].as_f64().unwrap_or(0.0) > 0.0);
}

#[test]
fn mcp_guardrail_air_gap_fails_closed_without_live_server_or_cloud_opt_in() {
    let las_path =
        std::env::temp_dir().join(format!("pcc_mcp_e2e_airgap_{}.las", std::process::id()));
    write_synthetic_epsg2243_usft_las(&las_path);
    let las_str = las_path.to_string_lossy().to_string();

    let reqs = vec![
        json!({
            "jsonrpc": "2.0",
            "id": 20,
            "method": "tools/call",
            "params": {
                "name": "pcc_run_narrow_ai",
                "arguments": { "workflow": "corridor" }
            }
        })
        .to_string(),
        json!({
            "jsonrpc": "2.0",
            "id": 21,
            "method": "tools/call",
            "params": {
                "name": "pcc_extract",
                "arguments": { "workflow": "corridor" }
            }
        })
        .to_string(),
        json!({
            "jsonrpc": "2.0",
            "id": 22,
            "method": "tools/call",
            "params": {
                "name": "pcc_extract_native",
                "arguments": {
                    "path": las_str,
                    "model_dir": "/tmp/pcc_nonexistent_model_dir_airgap_test"
                }
            }
        })
        .to_string(),
    ];

    let resps = run_mcp_session(&reqs, &[]);
    std::fs::remove_file(&las_path).ok();
    assert_eq!(resps.len(), 3);

    for (idx, resp) in resps.iter().enumerate() {
        assert_eq!(
            resp["result"]["isError"],
            json!(true),
            "guardrail call {} must fail closed with isError:true: {}",
            idx,
            resp
        );
        let msg = resp["result"]["content"][0]["text"].as_str().unwrap_or("");
        assert!(
            !msg.trim().is_empty(),
            "guardrail call {} must include actionable error text",
            idx
        );
    }
}

#[test]
fn guardrail_demo_export_receipt_preserves_provenance_and_never_claims_sealed_survey() {
    let out_dxf: PathBuf = std::env::temp_dir().join(format!(
        "pcc_mcp_e2e_demo_export_{}.dxf",
        std::process::id()
    ));
    let receipt_path = out_dxf.with_extension("receipt.json");
    std::fs::remove_file(&out_dxf).ok();
    std::fs::remove_file(&receipt_path).ok();

    let out = Command::new(pcc_bin())
        .args(["demo-export", "--out", &out_dxf.to_string_lossy()])
        .output()
        .expect("run pcc demo-export");
    assert!(
        out.status.success(),
        "pcc demo-export failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let receipt_raw = std::fs::read_to_string(&receipt_path).expect("read receipt.json");
    std::fs::remove_file(&out_dxf).ok();
    std::fs::remove_file(&receipt_path).ok();

    assert!(
        !receipt_raw.to_ascii_lowercase().contains("sealed"),
        "receipt must never claim a sealed survey: {}",
        receipt_raw
    );

    let receipt: Value = serde_json::from_str(&receipt_raw).expect("parse receipt JSON");
    assert_eq!(receipt["tool"], "PointCloudCraft");
    assert!(!receipt["version"].as_str().unwrap_or("").is_empty());
    assert!(!receipt["model_version"].as_str().unwrap_or("").is_empty());
    let sha = receipt["output_sha256"].as_str().unwrap_or("");
    assert_eq!(sha.len(), 64, "output_sha256 must be 64 hex chars");
    assert!(sha.chars().all(|c| c.is_ascii_hexdigit()));
    assert!(receipt["crs"].is_object());
    assert_eq!(receipt["origin_world"].as_array().map(|a| a.len()), Some(3));
    assert!(receipt["qa_decisions"].is_array());
}

#[test]
fn mcp_protocol_robustness_handles_unknown_tools_bad_args_and_notifications() {
    let reqs = vec![
        // Notifications must produce zero output.
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }).to_string(),
        json!({ "jsonrpc": "2.0", "method": "notifications/cancelled" }).to_string(),
        // Unknown tool -> -32601.
        json!({
            "jsonrpc": "2.0",
            "id": 101,
            "method": "tools/call",
            "params": { "name": "pcc_does_not_exist", "arguments": {} }
        })
        .to_string(),
        // Missing params -> -32602.
        json!({ "jsonrpc": "2.0", "id": 102, "method": "tools/call" }).to_string(),
        // Invalid arguments type -> -32602.
        json!({
            "jsonrpc": "2.0",
            "id": 103,
            "method": "tools/call",
            "params": { "name": "pcc_extract_native", "arguments": { "live": "yes" } }
        })
        .to_string(),
        // Invalid JSON -> -32700.
        "{not valid json".to_string(),
        // Non-object request -> -32600.
        "[]".to_string(),
    ];

    let resps = run_mcp_session(&reqs, &[]);
    assert_eq!(resps.len(), 5, "notifications must not emit responses");

    assert_eq!(resps[0]["id"], 101);
    assert_eq!(resps[0]["error"]["code"], -32601);

    assert_eq!(resps[1]["id"], 102);
    assert_eq!(resps[1]["error"]["code"], -32602);

    assert_eq!(resps[2]["id"], 103);
    assert_eq!(resps[2]["error"]["code"], -32602);

    assert!(resps[3]["id"].is_null());
    assert_eq!(resps[3]["error"]["code"], -32700);

    assert!(resps[4]["id"].is_null());
    assert_eq!(resps[4]["error"]["code"], -32600);
}

#[test]
fn mcp_report_bug_stdio_e2e_writes_redacted_bundle() {
    let dir = std::env::temp_dir().join(format!("pcc_mcp_report_bug_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create tmp dir");
    let reqs = vec![
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }).to_string(),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "pcc_report_bug",
                "arguments": {
                    "title": "Stdio E2E bug on /home/alice/site.laz",
                    "description": "Saw token nilc_abc999 during pcc_extract_native call",
                    "component": "mcp",
                    "severity": "medium",
                    "command_or_tool": "pcc_extract_native",
                    "reporter_agent": "antigravity",
                    "out": dir.display().to_string(),
                    "submit": false
                }
            }
        })
        .to_string(),
    ];

    let resps = run_mcp_session(&reqs, &[]);
    assert_eq!(resps.len(), 2);
    assert_eq!(resps[1]["id"], 2);
    assert!(resps[1]["result"]["isError"].is_null());
    let text = resps[1]["result"]["content"][0]["text"]
        .as_str()
        .expect("text content");
    let parsed: Value = serde_json::from_str(text).expect("json payload");
    assert_eq!(parsed["ok"], true);
    assert_eq!(parsed["submitted"], false);
    let saved_path = PathBuf::from(parsed["local_path"].as_str().expect("local_path"));
    let saved = std::fs::read_to_string(&saved_path).expect("saved bug report");
    assert!(!saved.contains("/home/alice"));
    assert!(!saved.contains("site.laz"));
    assert!(!saved.contains("nilc_abc999"));
    assert!(saved.contains("pcc.bug_report.v1"));
    assert!(saved.contains("\"raw_cloud_included\": false"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mcp_tools_list_advertises_profile_measure_params() {
    let reqs = vec![
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }).to_string(),
        json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {} }).to_string(),
    ];
    let resps = run_mcp_session(&reqs, &[]);
    let tools = resps[1]["result"]["tools"].as_array().expect("tools array");
    let measure = tools
        .iter()
        .find(|t| t["name"] == "pcc_measure")
        .expect("pcc_measure present");
    let props = measure["inputSchema"]["properties"]
        .as_object()
        .expect("properties object");
    for key in [
        "profile_slice",
        "profile_p1",
        "profile_p2",
        "snap_dxf",
        "clear_profile_measure",
    ] {
        assert!(props.contains_key(key), "pcc_measure missing {}", key);
    }
}

#[test]
fn mcp_tools_list_advertises_practitioner_view_params() {
    let reqs = vec![
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }).to_string(),
        json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {} }).to_string(),
    ];
    let resps = run_mcp_session(&reqs, &[]);
    let tools = resps[1]["result"]["tools"].as_array().expect("tools array");
    let view = tools
        .iter()
        .find(|t| t["name"] == "pcc_live_view")
        .expect("pcc_live_view present");
    let props = view["inputSchema"]["properties"]
        .as_object()
        .expect("properties object");
    for key in [
        "orthographic",
        "intensity_colormap",
        "ground_road_preset",
        "hide_noise",
        "sor_filter",
    ] {
        assert!(props.contains_key(key), "pcc_live_view missing {}", key);
    }
    assert_eq!(props["orthographic"]["type"], "boolean");
    assert_eq!(props["ground_road_preset"]["type"], "boolean");
    assert_eq!(props["hide_noise"]["type"], "boolean");
    assert_eq!(props["sor_filter"]["type"], "boolean");
    assert_eq!(
        props["intensity_colormap"]["enum"],
        json!(["grayscale", "paint", "ironbow"])
    );
    assert!(props["camera"]["description"]
        .as_str()
        .unwrap_or("")
        .contains("top_ortho"));
}

#[test]
fn mcp_tools_list_advertises_inline_qa_edit_actions() {
    let reqs = vec![
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }).to_string(),
        json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {} }).to_string(),
    ];
    let resps = run_mcp_session(&reqs, &[]);
    let tools = resps[1]["result"]["tools"].as_array().expect("tools array");
    let edit = tools
        .iter()
        .find(|t| t["name"] == "pcc_edit_feature")
        .expect("pcc_edit_feature present");
    let props = edit["inputSchema"]["properties"]
        .as_object()
        .expect("properties object");
    for key in ["point_idx", "flag_id", "flag_idx", "pos_local", "pos_world"] {
        assert!(props.contains_key(key), "pcc_edit_feature missing {}", key);
    }
    let desc = props["action"]["description"].as_str().unwrap_or("");
    for act in [
        "move_point",
        "reclassify_point",
        "move_qa_flag",
        "reclassify_qa_flag",
        "move_qa_vertex",
    ] {
        assert!(desc.contains(act), "action description missing {}", act);
    }
}

#[test]
fn mcp_append_clouds_e2e_wire_parity_and_error_constant() {
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;

    let runtime_dir = std::env::temp_dir().join(format!(
        "pcc_mcp_append_e2e_rt_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let _ = std::fs::remove_dir_all(&runtime_dir);
    std::fs::create_dir_all(&runtime_dir).expect("create runtime dir");

    let token_path = runtime_dir.join("pointcloudcraft.token");
    let token = pcc_core::control::write_control_token_to_path(&token_path).expect("write token");
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().expect("local addr").port();

    let server_token = token.clone();
    let handle = std::thread::spawn(move || {
        let mut received = Vec::new();
        for idx in 0..2 {
            let (stream, _) = listener.accept().expect("accept");
            let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
            let mut line = String::new();
            reader.read_line(&mut line).expect("read rpc");
            let (id, method, params) =
                pcc_core::parse_control_line(&line, &server_token).expect("valid control line");
            assert_eq!(method, "pcc.append_clouds");
            received.push(params.clone());

            let resp = if idx == 0 {
                assert_eq!(params["paths"], json!([]));
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32602, "message": pcc_core::ERR_APPEND_EMPTY_PATHS }
                })
            } else {
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": { "appended": 2, "tile_count": 3, "point_count": 420 }
                })
            };
            let mut writer = stream;
            writeln!(writer, "{}", resp).expect("write rpc resp");
            writer.flush().expect("flush rpc resp");
        }
        received
    });

    let port_str = port.to_string();
    let rt_str = runtime_dir.to_string_lossy().to_string();
    let reqs = vec![
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": { "name": "pcc_append_clouds", "arguments": { "paths": [] } }
        })
        .to_string(),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "pcc_append_clouds",
                "arguments": { "paths": ["/tmp/tile_a.laz", "/tmp/tile_b.laz"] }
            }
        })
        .to_string(),
    ];

    let mut cmd = Command::new(pcc_bin());
    cmd.arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("XDG_RUNTIME_DIR", &rt_str)
        .env("PCC_CONTROL_PORT", &port_str);
    let mut child = cmd.spawn().expect("spawn pcc mcp");
    {
        let stdin = child.stdin.as_mut().expect("stdin");
        for line in &reqs {
            writeln!(stdin, "{}", line).expect("write line");
        }
        stdin.flush().expect("flush");
    }
    let out = child.wait_with_output().expect("wait");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let resps: Vec<Value> = String::from_utf8(out.stdout)
        .expect("utf8")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("json"))
        .collect();

    let received = handle.join().expect("server thread");
    assert_eq!(received.len(), 2);
    assert_eq!(
        received[1]["paths"],
        json!(["/tmp/tile_a.laz", "/tmp/tile_b.laz"])
    );

    assert_eq!(resps.len(), 2);
    assert_eq!(resps[0]["result"]["isError"], json!(true));
    assert!(resps[0]["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or("")
        .contains(pcc_core::ERR_APPEND_EMPTY_PATHS));

    assert!(resps[1]["result"]["isError"].is_null());
    let ok_payload: Value = serde_json::from_str(
        resps[1]["result"]["content"][0]["text"]
            .as_str()
            .expect("ok text"),
    )
    .expect("ok json");
    assert_eq!(ok_payload["appended"], 2);
    assert_eq!(ok_payload["tile_count"], 3);
    assert_eq!(ok_payload["point_count"], 420);

    let _ = std::fs::remove_dir_all(&runtime_dir);
}

#[test]
fn mcp_draft_polyline_closed_short_surfaces_error() {
    use std::io::BufRead;
    use std::net::TcpListener;

    let runtime_dir = std::env::temp_dir().join(format!(
        "pcc_mcp_draft_closed_rt_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&runtime_dir).expect("create runtime dir");
    let token = "test-draft-closed-token-0123456789abcdef";
    std::fs::write(runtime_dir.join("pointcloudcraft.token"), token).expect("write token");

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock control socket");
    let port = listener.local_addr().expect("local addr").port();
    let server = std::thread::spawn(move || {
        let mut captured = Vec::new();
        let mut drafted_count = 0usize;
        for _ in 0..2 {
            let (stream, _) = listener.accept().expect("accept control conn");
            let mut reader = std::io::BufReader::new(stream.try_clone().expect("clone stream"));
            let mut writer = stream;
            let mut line = String::new();
            reader.read_line(&mut line).expect("read rpc line");
            let req: Value = serde_json::from_str(&line).expect("parse rpc req");
            assert_eq!(req["token"], token);
            assert_eq!(req["method"], "pcc.draft");
            let params = req["params"].clone();
            let closed = params["closed"].as_bool().unwrap_or(false);
            let verts = params["vertices"].as_array().cloned().unwrap_or_default();
            let resp = if closed && verts.len() < 3 {
                json!({
                    "jsonrpc": "2.0",
                    "id": req["id"],
                    "error": {
                        "code": -32602,
                        "message": pcc_core::CLOSED_POLYGON_MIN_VERTS_ERR
                    }
                })
            } else {
                drafted_count += 1;
                let pts: Vec<[f64; 3]> = verts
                    .iter()
                    .filter_map(|v| {
                        let a = v.as_array()?;
                        Some([a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?])
                    })
                    .collect();
                let mut result = json!({
                    "added": true,
                    "layer": params["layer"],
                    "closed": closed,
                    "vertex_count": verts.len(),
                    "drafted_count": drafted_count
                });
                if closed {
                    result["area_2d"] = json!(pcc_core::polygon_area_2d(&pts));
                }
                json!({
                    "jsonrpc": "2.0",
                    "id": req["id"],
                    "result": result
                })
            };
            captured.push(params);
            writeln!(writer, "{}", resp).expect("write rpc resp");
            writer.flush().expect("flush rpc resp");
        }
        captured
    });

    let mut cmd = Command::new(pcc_bin());
    cmd.arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("XDG_RUNTIME_DIR", &runtime_dir)
        .env("PCC_CONTROL_PORT", port.to_string());
    let mut child = cmd.spawn().expect("spawn pcc mcp");
    {
        let stdin = child.stdin.as_mut().expect("mcp stdin");
        writeln!(
            stdin,
            "{}",
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "pcc_draft_polyline",
                    "arguments": {
                        "layer": "BUILDING_PAD",
                        "vertices": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
                        "closed": true
                    }
                }
            })
        )
        .expect("write short closed req");
        writeln!(
            stdin,
            "{}",
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "pcc_draft_polyline",
                    "arguments": {
                        "layer": "BUILDING_PAD",
                        "vertices": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 5.0, 0.0]],
                        "closed": true
                    }
                }
            })
        )
        .expect("write valid closed req");
        stdin.flush().expect("flush mcp stdin");
    }

    let out = child.wait_with_output().expect("wait pcc mcp");
    let captured = server.join().expect("mock server thread");
    std::fs::remove_dir_all(&runtime_dir).ok();
    assert!(out.status.success());

    let stdout_str = String::from_utf8(out.stdout).expect("utf8 stdout");
    let resps: Vec<Value> = stdout_str
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("parse mcp resp"))
        .collect();
    assert_eq!(resps.len(), 2);
    assert_eq!(captured.len(), 2);
    assert_eq!(captured[0]["closed"], true);
    assert_eq!(captured[0]["layer"], "BUILDING_PAD");
    assert_eq!(captured[0]["vertices"].as_array().map(Vec::len), Some(2));
    assert_eq!(captured[1]["closed"], true);
    assert_eq!(captured[1]["layer"], "BUILDING_PAD");
    assert_eq!(captured[1]["vertices"].as_array().map(Vec::len), Some(3));

    assert_eq!(resps[0]["result"]["isError"], true);
    assert!(resps[0]["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or("")
        .contains(pcc_core::CLOSED_POLYGON_MIN_VERTS_ERR));
    assert!(resps[1]["result"]["isError"].is_null());
    let payload: Value =
        serde_json::from_str(resps[1]["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(payload["added"], true);
    assert_eq!(payload["closed"], true);
    assert_eq!(payload["layer"], "BUILDING_PAD");
    assert_eq!(payload["vertex_count"], 3);
    assert_eq!(payload["drafted_count"], 1);
    assert!((payload["area_2d"].as_f64().unwrap() - 25.0).abs() < 1e-9);
}

#[test]
fn cli_export_laz_csv_geojson_and_mcp_export_survey_e2e() {
    let dir = std::env::temp_dir().join(format!("pcc_cli_export_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create tmp dir");

    let las_in = dir.join("input_epsg2243.las");
    let (_, _, expected_pts) = write_synthetic_epsg2243_usft_las(&las_in);

    let dxf_in = dir.join("overlay.dxf");
    let mut doc = pcc_core::DxfDocument::default();
    doc.add_point("POLE", [2_450_125.0, 1_980_655.0, 2_150.5])
        .expect("add point");
    doc.add_polyline(
        "BLDG",
        vec![
            [2_450_123.0, 1_980_654.0, 2_150.0],
            [2_450_128.0, 1_980_654.0, 2_150.0],
            [2_450_128.0, 1_980_659.0, 2_150.0],
        ],
        true,
    )
    .expect("add closed poly");
    doc.write_dxf(&dxf_in).expect("write dxf");

    // 1. CLI `pcc export` -> LAZ
    let laz_out = dir.join("out.laz");
    let out = Command::new(pcc_bin())
        .args([
            "export",
            &las_in.to_string_lossy(),
            "--out",
            &laz_out.to_string_lossy(),
            "--format",
            "laz",
        ])
        .output()
        .expect("pcc export laz");
    assert!(
        out.status.success(),
        "pcc export laz failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let summary: Value = serde_json::from_slice(&out.stdout).expect("laz summary json");
    assert_eq!(summary["exported"], true);
    assert!(summary.get("disclaimer").is_none());
    assert_eq!(summary["format"], "laz");
    assert_eq!(summary["count"].as_u64(), Some(expected_pts as u64));
    let laz_receipt = pcc_core::receipt_path_for_export(&laz_out);
    assert!(laz_receipt.is_file());
    assert!(pcc_core::Receipt::verify_file_for_dxf(&laz_receipt, &laz_out).is_ok());

    // 2. CLI `pcc export` -> PNEZD CSV defaults to include_polyline_vertices = true (matches RPC/GUI/MCP)
    let csv_out = dir.join("out_pnezd.csv");
    let out = Command::new(pcc_bin())
        .args([
            "export",
            &las_in.to_string_lossy(),
            "--out",
            &csv_out.to_string_lossy(),
            "--format",
            "csv_pnezd",
            "--dxf",
            &dxf_in.to_string_lossy(),
        ])
        .output()
        .expect("pcc export csv_pnezd");
    assert!(
        out.status.success(),
        "pcc export csv_pnezd failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let csv_txt = std::fs::read_to_string(&csv_out).expect("read csv");
    let lines: Vec<&str> = csv_txt.lines().collect();
    assert_eq!(lines[0], "Point,Northing,Easting,Elevation,Description");
    assert_eq!(lines.len(), 5); // header + 1 point + 3 vertices (matches RPC default!)
    let csv_summary: Value = serde_json::from_slice(&out.stdout).expect("csv summary json");
    assert_eq!(csv_summary["count"].as_u64(), Some(4));

    // Verify receipt records overlay DXF source path and SHA-256.
    let csv_receipt_path = pcc_core::receipt_path_for_export(&csv_out);
    let csv_receipt = pcc_core::Receipt::verify_file_for_dxf(&csv_receipt_path, &csv_out)
        .expect("verify csv receipt");
    assert_eq!(csv_receipt.export_format.as_deref(), Some("csv_pnezd"));
    assert_eq!(csv_receipt.export_scope.as_deref(), Some("overlay_dxf"));
    assert_eq!(
        csv_receipt.overlay_source_file.as_deref(),
        Some(dxf_in.to_string_lossy().as_ref())
    );
    let expected_dxf_sha = pcc_core::qa::sha256_file(&dxf_in).expect("sha256 dxf");
    assert_eq!(
        csv_receipt.overlay_sha256.as_deref(),
        Some(expected_dxf_sha.as_str())
    );

    // 2b. CLI `--no-polyline-vertices` opts out cleanly (exports only standalone points).
    let csv_no_pl = dir.join("out_pnezd_no_pl.csv");
    let out = Command::new(pcc_bin())
        .args([
            "export",
            &las_in.to_string_lossy(),
            "--out",
            &csv_no_pl.to_string_lossy(),
            "--format",
            "csv_pnezd",
            "--dxf",
            &dxf_in.to_string_lossy(),
            "--no-polyline-vertices",
        ])
        .output()
        .expect("pcc export csv_pnezd --no-polyline-vertices");
    assert!(
        out.status.success(),
        "pcc export --no-polyline-vertices failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let csv_no_pl_txt = std::fs::read_to_string(&csv_no_pl).expect("read csv_no_pl");
    assert_eq!(csv_no_pl_txt.lines().count(), 2); // header + 1 point

    // 2c. Class-masked LAZ receipt records actual exported point count (not full cloud count).
    let las_mixed = dir.join("mixed_classes.las");
    {
        let mut builder = las::Builder::from((1, 4));
        builder.point_format = las::point::Format::new(6).expect("format 6");
        let header = builder.into_header().expect("header");
        let mut writer = las::Writer::from_path(&las_mixed, header).expect("writer");
        for (i, cls) in [
            las::point::Classification::Ground,
            las::point::Classification::Ground,
            las::point::Classification::HighVegetation,
            las::point::Classification::Building,
            las::point::Classification::Unclassified,
        ]
        .into_iter()
        .enumerate()
        {
            writer
                .write_point(las::Point {
                    x: i as f64,
                    y: 0.0,
                    z: 0.0,
                    classification: cls,
                    gps_time: Some(0.0),
                    ..Default::default()
                })
                .expect("write pt");
        }
        writer.close().expect("close writer");
    }
    let masked_laz = dir.join("ground_only.laz");
    let ground_mask = (1u32 << 2).to_string();
    let out = Command::new(pcc_bin())
        .args([
            "export",
            &las_mixed.to_string_lossy(),
            "--out",
            &masked_laz.to_string_lossy(),
            "--format",
            "laz",
            "--class-mask",
            &ground_mask,
        ])
        .output()
        .expect("pcc export masked laz");
    assert!(
        out.status.success(),
        "pcc export masked laz failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let masked_rec_path = pcc_core::receipt_path_for_export(&masked_laz);
    let masked_rec = pcc_core::Receipt::verify_file_for_dxf(&masked_rec_path, &masked_laz)
        .expect("verify masked laz receipt");
    assert_eq!(masked_rec.exported_point_count, Some(2));
    assert_eq!(masked_rec.export_scope.as_deref(), Some("class_masked"));
    assert_eq!(masked_rec.class_mask, Some(1u32 << 2));

    // 3. CLI `pcc export` -> GeoJSON with closed Polygon ring
    let gj_out = dir.join("out.geojson");
    let out = Command::new(pcc_bin())
        .args([
            "export",
            &las_in.to_string_lossy(),
            "--out",
            &gj_out.to_string_lossy(),
            "--format",
            "geojson",
            "--dxf",
            &dxf_in.to_string_lossy(),
        ])
        .output()
        .expect("pcc export geojson");
    assert!(
        out.status.success(),
        "pcc export geojson failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let gj: Value =
        serde_json::from_str(&std::fs::read_to_string(&gj_out).expect("read geojson")).unwrap();
    assert_eq!(gj["type"], "FeatureCollection");
    let feats = gj["features"].as_array().expect("features");
    assert_eq!(feats.len(), 2);
    assert_eq!(feats[1]["geometry"]["type"], "Polygon");
    let ring = feats[1]["geometry"]["coordinates"][0]
        .as_array()
        .expect("ring");
    assert_eq!(ring.len(), 4);
    assert_eq!(ring[0], ring[3]);

    // 4. MCP `pcc_export_survey` fails closed cleanly when no live window is running.
    let resps = run_mcp_session(
        &[json!({
            "jsonrpc": "2.0",
            "id": 77,
            "method": "tools/call",
            "params": {
                "name": "pcc_export_survey",
                "arguments": {
                    "format": "laz",
                    "path": laz_out.to_string_lossy()
                }
            }
        })
        .to_string()],
        &[],
    );
    assert_eq!(resps.len(), 1);
    assert_eq!(resps[0]["id"], 77);
    assert_eq!(resps[0]["result"]["isError"], json!(true));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_export_rejects_format_extension_mismatch() {
    let dir = std::env::temp_dir().join(format!("pcc_cli_export_bad_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create tmp dir");

    let las_in = dir.join("input_epsg2243.las");
    write_synthetic_epsg2243_usft_las(&las_in);

    // Mismatched format/extension pairs and missing extension must fail before creating files.
    for (fmt, name) in [
        ("laz", "bad.csv"),
        ("las", "bad.laz"),
        ("csv_pnezd", "bad.txt"),
        ("csv_penzd", "bad.geojson"),
        ("geojson", "bad.csv"),
        ("dxf", "bad.laz"),
        ("laz", "no_extension"),
    ] {
        let out_path = dir.join(name);
        let out = Command::new(pcc_bin())
            .args([
                "export",
                &las_in.to_string_lossy(),
                "--out",
                &out_path.to_string_lossy(),
                "--format",
                fmt,
            ])
            .output()
            .expect("run pcc export mismatch");
        assert!(
            !out.status.success(),
            "CLI should reject format={} out={}",
            fmt,
            name
        );
        assert!(
            !out_path.exists(),
            "CLI must not create mismatched output {}",
            name
        );
    }

    // Control characters in output path must be rejected.
    let bad_ctrl = format!("{}/bad\nname.laz", dir.to_string_lossy());
    let out = Command::new(pcc_bin())
        .args([
            "export",
            &las_in.to_string_lossy(),
            "--out",
            &bad_ctrl,
            "--format",
            "laz",
        ])
        .output()
        .expect("run pcc export control char");
    assert!(!out.status.success());

    // Symlink target must be rejected without touching the symlink destination.
    #[cfg(unix)]
    {
        let target = dir.join("real.laz");
        std::fs::write(&target, b"untouched").expect("write target");
        let link = dir.join("link.laz");
        std::os::unix::fs::symlink(&target, &link).expect("create symlink");
        let out = Command::new(pcc_bin())
            .args([
                "export",
                &las_in.to_string_lossy(),
                "--out",
                &link.to_string_lossy(),
                "--format",
                "laz",
            ])
            .output()
            .expect("run pcc export symlink");
        assert!(!out.status.success());
        assert_eq!(std::fs::read(&target).expect("read target"), b"untouched");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_export_empty_doc_without_dxf_errors() {
    let dir = std::env::temp_dir().join(format!("pcc_cli_export_empty_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create tmp dir");

    let las_in = dir.join("input_epsg2243.las");
    write_synthetic_epsg2243_usft_las(&las_in);

    for (fmt, name) in [
        ("csv_pnezd", "empty_pnezd.csv"),
        ("csv_penzd", "empty_penzd.csv"),
        ("geojson", "empty.geojson"),
        ("dxf", "empty.dxf"),
    ] {
        let out_path = dir.join(name);
        let out = Command::new(pcc_bin())
            .args([
                "export",
                &las_in.to_string_lossy(),
                "--out",
                &out_path.to_string_lossy(),
                "--format",
                fmt,
            ])
            .output()
            .expect("run pcc export empty doc");
        assert!(
            !out.status.success(),
            "CLI should fail for empty {} export without --dxf",
            fmt
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("0 points and 0 polylines"),
            "unexpected stderr for {}: {}",
            fmt,
            stderr
        );
        assert!(
            !out_path.exists(),
            "empty deliverable should not be written for {}",
            fmt
        );
        assert!(
            !pcc_core::receipt_path_for_export(&out_path).exists(),
            "receipt should not be written for empty {}",
            fmt
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mcp_profile_section_tool_routes_and_fails_closed_without_live_window() {
    let reqs = vec![
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }).to_string(),
        json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {} }).to_string(),
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "pcc_profile_section",
                "arguments": {
                    "coord_space": "world",
                    "p1": [500000.0, 4500000.0],
                    "p2": [500010.0, 4500010.0],
                    "depth": 3.0
                }
            }
        })
        .to_string(),
    ];
    let resps = run_mcp_session(&reqs, &[]);
    assert_eq!(resps.len(), 3);
    let tools = resps[1]["result"]["tools"].as_array().expect("tools array");
    let tool = tools
        .iter()
        .find(|t| t["name"] == "pcc_profile_section")
        .expect("pcc_profile_section tool");
    assert!(tool["description"]
        .as_str()
        .unwrap_or("")
        .contains("coord_space"));
    assert_eq!(
        tool["inputSchema"]["properties"]["coord_space"]["enum"],
        json!(["world", "local"])
    );
    assert_eq!(resps[2]["id"], 3);
    assert_eq!(resps[2]["result"]["isError"], json!(true));
    let msg = resps[2]["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or("");
    assert!(!msg.trim().is_empty());
}

#[test]
fn cli_gcp_check_computes_residuals_exports_reports_and_rejects_bad_paths() {
    let dir = std::env::temp_dir().join(format!("pcc_cli_gcp_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let las_path = dir.join("site.las");
    let (min_w, _max_w, _pts) = write_synthetic_epsg2243_usft_las(&las_path);

    // At (min_w[0] + 2.0, min_w[1] + 2.0), synthetic surface z is min_w[2] + 4 * 0.02 = min_w[2] + 0.08.
    // Putting GCP check-shot Z = min_w[2] + 0.03 yields exact dz = +0.05.
    let gcp_csv = dir.join("checkshots.csv");
    std::fs::write(
        &gcp_csv,
        format!(
            "id,easting,northing,z,desc\nCS-1,{:.3},{:.3},{:.3},Check A\nCS-2,{:.3},{:.3},{:.3},Check B\n",
            min_w[0] + 2.0,
            min_w[1] + 2.0,
            min_w[2] + 0.03,
            min_w[0] + 2.0,
            min_w[1] + 5.0,
            min_w[2] + 0.03
        ),
    )
    .unwrap();

    let out_csv = dir.join("residuals_out");
    let out_json = dir.join("residuals_out");
    let out = Command::new(pcc_bin())
        .args([
            "gcp-check",
            &las_path.to_string_lossy(),
            "--gcp",
            &gcp_csv.to_string_lossy(),
            "--order",
            "auto",
            "--radius",
            "0.2",
            "--tolerance",
            "0.05",
            "--out-csv",
            &out_csv.to_string_lossy(),
            "--out-json",
            &out_json.to_string_lossy(),
        ])
        .output()
        .expect("run pcc gcp-check");
    assert!(
        out.status.success(),
        "pcc gcp-check failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report: Value = serde_json::from_slice(&out.stdout).expect("parse gcp-check JSON");
    assert!(report.get("disclaimer").is_none());
    assert_eq!(report["summary"]["count"], 2);
    assert_eq!(report["summary"]["matched"], 2);
    let mean_dz = report["summary"]["mean_dz"].as_f64().unwrap();
    let std_dz = report["summary"]["std_dz"].as_f64().unwrap();
    let rmse_z = report["summary"]["rmse_z"].as_f64().unwrap();
    let nssda = report["summary"]["nssda_95_z"].as_f64().unwrap();
    assert!((mean_dz - 0.05).abs() < 1e-3, "mean_dz={mean_dz}");
    assert!(std_dz.abs() < 1e-3, "std_dz={std_dz}");
    assert!((rmse_z - 0.05).abs() < 1e-3, "rmse_z={rmse_z}");
    assert!((nssda - 0.098).abs() < 2e-3, "nssda={nssda}");
    assert!(dir.join("residuals_out.csv").is_file());
    assert!(dir.join("residuals_out.json").is_file());

    // Invalid extension must fail cleanly with shared error constant.
    let bad = Command::new(pcc_bin())
        .args([
            "gcp-check",
            &las_path.to_string_lossy(),
            "--gcp",
            &dir.join("bad.json").to_string_lossy(),
        ])
        .output()
        .expect("run bad gcp-check");
    assert!(!bad.status.success());
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(
        stderr.contains(pcc_core::GCP_ERR_INPUT_EXT),
        "expected shared error constant in stderr, got: {}",
        stderr
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mcp_load_gcp_wires_exact_rpc_method_params_and_shared_errors() {
    use std::io::{BufRead, BufReader};
    use std::net::{SocketAddr, TcpListener};

    let rt_dir = std::env::temp_dir().join(format!("pcc_mcp_gcp_rt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&rt_dir);
    std::fs::create_dir_all(&rt_dir).unwrap();
    let token_path = rt_dir.join("pointcloudcraft.token");
    std::fs::write(&token_path, "gcp-wire-test-token").unwrap();

    let listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0))).unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = std::thread::spawn(move || {
        let mut seen = Vec::new();
        for stream in listener.incoming().take(2) {
            let mut stream = stream.unwrap();
            let mut line = String::new();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            reader.read_line(&mut line).unwrap();
            let req: Value = serde_json::from_str(&line).unwrap();
            assert_eq!(req["method"], "pcc.load_gcp");
            assert_eq!(req["token"], "gcp-wire-test-token");
            let path = req["params"]["path"].as_str().unwrap().to_string();
            let resp = if path.ends_with(".csv") {
                json!({
                    "jsonrpc": "2.0",
                    "id": req["id"],
                    "result": {
                        "loaded": true,
                        "path": path,
                        "summary": { "count": 1, "matched": 1, "mean_dz": 0.05, "rmse_z": 0.05, "nssda_95_z": 0.098 }
                    }
                })
            } else {
                json!({
                    "jsonrpc": "2.0",
                    "id": req["id"],
                    "error": { "code": -32602, "message": pcc_core::GCP_ERR_INPUT_EXT }
                })
            };
            seen.push(req);
            writeln!(stream, "{}", resp).unwrap();
            stream.flush().unwrap();
        }
        seen
    });

    let reqs = vec![
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "pcc_load_gcp",
                "arguments": {
                    "path": "/tmp/checkshots.csv",
                    "order": "penzd",
                    "search_radius": 0.75,
                    "tolerance": 0.04
                }
            }
        })
        .to_string(),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "pcc_load_gcp",
                "arguments": { "path": "/tmp/checkshots.json" }
            }
        })
        .to_string(),
    ];

    let port_str = port.to_string();
    let rt_str = rt_dir.display().to_string();
    let mut cmd = Command::new(pcc_bin());
    cmd.arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("XDG_RUNTIME_DIR", &rt_str)
        .env("PCC_CONTROL_PORT", &port_str);
    let mut child = cmd.spawn().unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        for l in &reqs {
            writeln!(stdin, "{}", l).unwrap();
        }
        stdin.flush().unwrap();
    }
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let seen = server.join().unwrap();
    let _ = std::fs::remove_dir_all(&rt_dir);

    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0]["params"]["order"], "penzd");
    assert_eq!(seen[0]["params"]["search_radius"], 0.75);
    assert_eq!(seen[0]["params"]["tolerance"], 0.04);

    let resps: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(resps.len(), 2);
    assert!(resps[0]["result"]["isError"].is_null());
    assert!(resps[0]["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("\"nssda_95_z\": 0.098"));
    assert_eq!(resps[1]["result"]["isError"], json!(true));
    assert!(resps[1]["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains(pcc_core::GCP_ERR_INPUT_EXT));
}

#[test]
fn cli_gcp_check_class_mask_and_ground_only_filter_high_veg() {
    let dir = std::env::temp_dir().join(format!("pcc_cli_gcp_mask_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let ox = 500_000.0_f64;
    let oy = 4_500_000.0_f64;
    let oz = 600.0_f64;
    let las_path = dir.join("veg_site.las");

    let mut builder = las::Builder::from((1, 2));
    builder.point_format = las::point::Format::new(0).expect("LAS point format 0");
    builder.transforms = las::Vector {
        x: las::Transform {
            scale: 0.001,
            offset: ox,
        },
        y: las::Transform {
            scale: 0.001,
            offset: oy,
        },
        z: las::Transform {
            scale: 0.001,
            offset: oz,
        },
    };
    let header = builder.into_header().expect("LAS header");
    let mut writer = las::Writer::from_path(&las_path, header).expect("LAS writer");

    // 1 Ground point (Class 2) at z = oz, and 3 High Vegetation points (Class 5) at z = oz + 5.0
    // so the unfiltered median is oz + 5.0 while the masked median is oz.
    let mut add_pt = |dx: f64, dy: f64, dz: f64, cls: u8| {
        let p = las::Point {
            x: ox + dx,
            y: oy + dy,
            z: oz + dz,
            classification: las::point::Classification::new(cls).expect("valid ASPRS class"),
            ..Default::default()
        };
        writer.write_point(p).expect("write LAS point");
    };
    add_pt(2.0, 2.0, 0.0, 2);
    add_pt(2.01, 2.0, 5.0, 5);
    add_pt(1.99, 2.0, 5.0, 5);
    add_pt(2.0, 2.01, 5.0, 5);
    writer.close().expect("close LAS writer");

    let gcp_csv = dir.join("check.csv");
    std::fs::write(
        &gcp_csv,
        format!(
            "id,easting,northing,z,desc\nC1,{:.3},{:.3},{:.3},GroundShot\n",
            ox + 2.0,
            oy + 2.0,
            oz
        ),
    )
    .unwrap();
    let expected_sha = pcc_core::sha256_file(&gcp_csv).unwrap();

    // Unfiltered default (u32::MAX) hits the 3 High Vegetation points -> cloud_z ~= oz + 5.0.
    let all_out = Command::new(pcc_bin())
        .args([
            "gcp-check",
            &las_path.to_string_lossy(),
            "--gcp",
            &gcp_csv.to_string_lossy(),
            "--radius",
            "0.5",
        ])
        .output()
        .expect("run unfiltered gcp-check");
    assert!(
        all_out.status.success(),
        "{}",
        String::from_utf8_lossy(&all_out.stderr)
    );
    let all_rep: Value = serde_json::from_slice(&all_out.stdout).unwrap();
    let all_z = all_rep["residuals"][0]["cloud_z"].as_f64().unwrap();
    assert!(
        (all_z - (oz + 5.0)).abs() < 1e-2,
        "expected high-veg cloud_z, got {all_z}"
    );
    assert_eq!(all_rep["summary"]["class_mask"], u32::MAX);
    assert_eq!(all_rep["summary"]["source_sha256"], expected_sha);
    assert_eq!(all_rep["summary"]["coord_order"], "auto");

    // --ground-only restricts to ASPRS Ground (2) + Road Surface (11) -> cloud_z ~= oz.
    let gnd_out = Command::new(pcc_bin())
        .args([
            "gcp-check",
            &las_path.to_string_lossy(),
            "--gcp",
            &gcp_csv.to_string_lossy(),
            "--radius",
            "0.5",
            "--ground-only",
        ])
        .output()
        .expect("run --ground-only gcp-check");
    assert!(
        gnd_out.status.success(),
        "{}",
        String::from_utf8_lossy(&gnd_out.stderr)
    );
    let gnd_rep: Value = serde_json::from_slice(&gnd_out.stdout).unwrap();
    let gnd_z = gnd_rep["residuals"][0]["cloud_z"].as_f64().unwrap();
    assert!(
        (gnd_z - oz).abs() < 1e-2,
        "expected ground cloud_z, got {gnd_z}"
    );
    assert_eq!(gnd_rep["summary"]["class_mask"], (1u32 << 2) | (1u32 << 11));

    // Explicit --class-mask 4 (Class 2 only) also excludes Class 5 high vegetation.
    let mask_out = Command::new(pcc_bin())
        .args([
            "gcp-check",
            &las_path.to_string_lossy(),
            "--gcp",
            &gcp_csv.to_string_lossy(),
            "--radius",
            "0.5",
            "--class-mask",
            "4",
        ])
        .output()
        .expect("run --class-mask gcp-check");
    assert!(
        mask_out.status.success(),
        "{}",
        String::from_utf8_lossy(&mask_out.stderr)
    );
    let mask_rep: Value = serde_json::from_slice(&mask_out.stdout).unwrap();
    let mask_z = mask_rep["residuals"][0]["cloud_z"].as_f64().unwrap();
    assert!(
        (mask_z - oz).abs() < 1e-2,
        "expected masked cloud_z, got {mask_z}"
    );
    assert_eq!(mask_rep["summary"]["class_mask"], 4);

    // Passing both --ground-only and --class-mask fails cleanly.
    let conflict = Command::new(pcc_bin())
        .args([
            "gcp-check",
            &las_path.to_string_lossy(),
            "--gcp",
            &gcp_csv.to_string_lossy(),
            "--ground-only",
            "--class-mask",
            "4",
        ])
        .output()
        .expect("run conflicting flags");
    assert!(!conflict.status.success());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mcp_set_units_e2e_forwards_rpc_and_surfaces_errors() {
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;

    let rt_dir = std::env::temp_dir().join(format!(
        "pcc_mcp_set_units_rt_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&rt_dir).expect("create runtime dir");
    let token_path = rt_dir.join("pointcloudcraft.token");
    let token = pcc_core::write_control_token_to_path(&token_path).expect("write token");

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock control port");
    let port = listener.local_addr().expect("local addr").port();

    // Pure forwarding/echo mock: does NOT reimplement pcc.set_units validation logic.
    // Real validation against ERR_INVALID_EXPORT_UNITS / ERR_INVALID_SOURCE_UNITS is
    // verified directly against PccApp::handle_control_rpc in pcc-ui unit tests.
    let server = std::thread::spawn(move || {
        let mut seen = Vec::new();
        for idx in 0..2 {
            let (mut stream, _) = listener.accept().expect("accept client");
            let mut line = String::new();
            BufReader::new(&stream)
                .read_line(&mut line)
                .expect("read rpc line");
            let req: Value = serde_json::from_str(&line).expect("parse rpc req");
            assert_eq!(req["token"].as_str(), Some(token.as_str()));
            let method = req["method"].as_str().unwrap_or("").to_string();
            let params = req["params"].clone();
            seen.push((method.clone(), params.clone()));

            let resp = if idx == 0 {
                json!({
                    "jsonrpc": "2.0",
                    "id": req["id"],
                    "result": {
                        "echoed_method": method,
                        "echoed_params": params
                    }
                })
            } else {
                json!({
                    "jsonrpc": "2.0",
                    "id": req["id"],
                    "error": {
                        "code": -32602,
                        "message": pcc_core::ERR_INVALID_EXPORT_UNITS
                    }
                })
            };
            writeln!(stream, "{resp}").expect("write rpc resp");
            stream.flush().expect("flush rpc resp");
        }
        seen
    });

    let mut cmd = Command::new(pcc_bin());
    cmd.arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("XDG_RUNTIME_DIR", &rt_dir)
        .env("PCC_CONTROL_PORT", port.to_string());
    let mut child = cmd.spawn().expect("spawn pcc mcp");
    {
        let stdin = child.stdin.as_mut().expect("mcp stdin");
        writeln!(
            stdin,
            "{}",
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "pcc_set_units",
                    "arguments": {
                        "source_units": "us_ft",
                        "export_units": "meters",
                        "crs_label": "EPSG:2243"
                    }
                }
            })
        )
        .expect("write valid call");
        writeln!(
            stdin,
            "{}",
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "pcc_set_units",
                    "arguments": { "export_units": "invalid_unit" }
                }
            })
        )
        .expect("write error-forwarding call");
        stdin.flush().expect("flush");
    }

    let out = child.wait_with_output().expect("wait pcc mcp");
    let seen = server.join().expect("mock server thread");
    drop(std::fs::remove_dir_all(&rt_dir));
    assert!(out.status.success());
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0].0, "pcc.set_units");
    assert_eq!(
        seen[0].1,
        json!({
            "source_units": "us_ft",
            "export_units": "meters",
            "crs_label": "EPSG:2243"
        })
    );
    assert_eq!(seen[1].0, "pcc.set_units");
    assert_eq!(seen[1].1, json!({ "export_units": "invalid_unit" }));

    let resps: Vec<Value> = String::from_utf8(out.stdout)
        .expect("utf8")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("json"))
        .collect();
    assert_eq!(resps.len(), 2);

    assert!(resps[0]["result"]["isError"].is_null());
    let ok_payload: Value =
        serde_json::from_str(resps[0]["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(ok_payload["echoed_method"], "pcc.set_units");
    assert_eq!(ok_payload["echoed_params"], seen[0].1);

    assert_eq!(resps[1]["result"]["isError"], true);
    let err_text = resps[1]["result"]["content"][0]["text"].as_str().unwrap();
    assert!(
        err_text.contains(pcc_core::ERR_INVALID_EXPORT_UNITS),
        "unexpected error text: {err_text}"
    );
}

#[test]
fn mcp_set_units_schema_keys_match_handler_contract() {
    let reqs = vec![
        json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {} }).to_string(),
    ];
    let resps = run_mcp_session(&reqs, &[]);
    assert_eq!(resps.len(), 1);
    let tools = resps[0]["result"]["tools"].as_array().expect("tools array");
    let tool = tools
        .iter()
        .find(|t| t["name"] == "pcc_set_units")
        .expect("pcc_set_units in tools/list");
    let schema_keys: BTreeSet<&str> = tool["inputSchema"]["properties"]
        .as_object()
        .expect("inputSchema.properties object")
        .keys()
        .map(String::as_str)
        .collect();
    let expected_keys: BTreeSet<&str> = pcc_core::SET_UNITS_PARAM_KEYS.into_iter().collect();
    assert_eq!(
        schema_keys, expected_keys,
        "pcc_set_units schema keys must match handle_rpc_set_units keys"
    );
}

#[test]
fn mcp_fence_edit_forwards_rpc_and_surfaces_shared_validation_errors() {
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;

    let rt_dir = std::env::temp_dir().join(format!(
        "pcc_mcp_fence_rt_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&rt_dir).expect("create isolated runtime dir");
    let token_path = rt_dir.join("pointcloudcraft.token");
    let token = pcc_core::write_control_token_to_path(&token_path).expect("write control token");

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock control server");
    let port = listener.local_addr().expect("mock addr").port();
    let token_expected = token.clone();

    let server_thread = std::thread::spawn(move || {
        let mut seen = Vec::new();
        for _ in 0..2 {
            let (stream, _) = listener.accept().expect("accept control conn");
            let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
            let mut writer = stream;
            let mut line = String::new();
            reader.read_line(&mut line).expect("read rpc line");
            let req: Value = serde_json::from_str(&line).expect("parse rpc req");
            assert_eq!(req["token"].as_str(), Some(token_expected.as_str()));
            assert_eq!(req["method"].as_str(), Some("pcc.fence_edit"));
            let params = req["params"].clone();
            let id = req["id"].clone();
            let resp = if params["polygon_xy"]
                .as_array()
                .map(|a| a.len())
                .unwrap_or(0)
                < 3
            {
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32602, "message": pcc_core::ERR_FENCE_TOO_FEW_VERTICES }
                })
            } else {
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "action": params["action"],
                        "target_class": params["target_class"],
                        "affected_count": 4,
                        "undo_depth": 1
                    }
                })
            };
            seen.push(params);
            writeln!(writer, "{}", resp).expect("write rpc resp");
            writer.flush().expect("flush rpc resp");
        }
        seen
    });

    let mut cmd = Command::new(pcc_bin());
    cmd.arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("XDG_RUNTIME_DIR", &rt_dir)
        .env("PCC_CONTROL_PORT", port.to_string());
    let mut child = cmd.spawn().expect("spawn pcc mcp");
    let over_cap_poly: Vec<[f64; 2]> = (0..=pcc_core::MAX_FENCE_VERTICES)
        .map(|i| [i as f64 * 0.01, (i % 2) as f64])
        .collect();
    let reqs = [
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "pcc_fence_edit",
                "arguments": {
                    "action": "reclassify",
                    "target_class": 11,
                    "polygon_xy": [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "pcc_fence_edit",
                "arguments": {
                    "action": "hide_inside",
                    "polygon_xy": [[0.0, 0.0], [1.0, 0.0]]
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "pcc_fence_edit",
                "arguments": {
                    "action": "hide_inside",
                    "polygon_xy": over_cap_poly
                }
            }
        }),
    ];
    {
        let stdin = child.stdin.as_mut().expect("stdin");
        for r in &reqs {
            writeln!(stdin, "{}", r).expect("write mcp line");
        }
        stdin.flush().expect("flush stdin");
    }
    let out = child.wait_with_output().expect("wait pcc mcp");
    let seen = server_thread.join().expect("server thread join");
    let _ = std::fs::remove_dir_all(&rt_dir);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let resps: Vec<Value> = String::from_utf8(out.stdout)
        .expect("utf8")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("json resp"))
        .collect();
    assert_eq!(resps.len(), 3);
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0]["action"], "reclassify");
    assert_eq!(seen[0]["target_class"], 11);
    assert!(resps[0]["result"]["isError"].is_null());
    let ok_payload: Value = serde_json::from_str(
        resps[0]["result"]["content"][0]["text"]
            .as_str()
            .expect("text"),
    )
    .expect("json");
    assert_eq!(ok_payload["affected_count"], 4);

    assert_eq!(resps[1]["result"]["isError"], json!(true));
    assert!(resps[1]["result"]["content"][0]["text"]
        .as_str()
        .expect("err text")
        .contains(pcc_core::ERR_FENCE_TOO_FEW_VERTICES));

    assert_eq!(resps[2]["result"]["isError"], json!(true));
    assert!(resps[2]["result"]["content"][0]["text"]
        .as_str()
        .expect("over-cap err text")
        .contains(pcc_core::ERR_TOO_MANY_FENCE_VERTICES));
}

#[test]
fn cli_surface_exports_landxml_and_dxf_and_rejects_bad_params() {
    let dir = std::env::temp_dir().join(format!("pcc_cli_surface_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create tmp dir");

    // Write a sloped-plane LAS file spanning z in [100.0, 101.9] (10x20 grid, 1.0 m spacing).
    let las_path = dir.join("slope.las");
    let mut builder = las::Builder::from((1, 2));
    builder.point_format = las::point::Format::new(0).expect("LAS point format 0");
    builder.transforms = las::Vector {
        x: las::Transform {
            scale: 0.001,
            offset: 500_000.0,
        },
        y: las::Transform {
            scale: 0.001,
            offset: 4_500_000.0,
        },
        z: las::Transform {
            scale: 0.001,
            offset: 100.0,
        },
    };
    let mut writer =
        las::Writer::from_path(&las_path, builder.into_header().expect("header")).expect("writer");
    for ix in 0..20 {
        for iy in 0..10 {
            writer
                .write_point(las::Point {
                    x: 500_000.0 + ix as f64,
                    y: 4_500_000.0 + iy as f64,
                    z: 100.0 + ix as f64 * 0.1,
                    intensity: 150,
                    classification: las::point::Classification::Ground,
                    ..Default::default()
                })
                .expect("write point");
        }
    }
    writer.close().expect("close LAS");

    let out_xml = dir.join("dtm.xml");
    let out_dxf = dir.join("contours.dxf");
    let out = Command::new(pcc_bin())
        .args([
            "surface",
            &las_path.to_string_lossy(),
            "--cell-size",
            "1.0",
            "--contour-interval",
            "0.5",
            "--major-every",
            "2",
            "--ground-only",
            "--out-landxml",
            &out_xml.to_string_lossy(),
            "--out-dxf",
            &out_dxf.to_string_lossy(),
        ])
        .output()
        .expect("run pcc surface");
    assert!(
        out.status.success(),
        "pcc surface failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let summary: Value = serde_json::from_slice(&out.stdout).expect("surface summary JSON");
    assert!(summary.get("disclaimer").is_none());
    assert_eq!(summary["node_count"], 200);
    assert_eq!(summary["face_count"], 19 * 9 * 2);
    assert_eq!(summary["contour_count"], 3);

    let xml = std::fs::read_to_string(&out_xml).expect("read LandXML");
    assert!(xml.contains("version=\"1.2\""));
    assert!(xml.contains("<Surface name=\"PCC_DTM\">"));
    assert!(xml.contains("<P id=\"1\">"));
    assert!(xml.contains("<F>"));
    assert!(!xml.to_ascii_lowercase().contains("sealed survey"));
    assert!(!xml.to_ascii_lowercase().contains("drafting aid"));
    let dxf = std::fs::read_to_string(&out_dxf).expect("read DXF");
    assert!(dxf.contains("CONTOUR_MAJOR"));
    assert!(dxf.contains("CONTOUR_MINOR"));
    assert!(!dxf.to_ascii_lowercase().contains("sealed survey"));
    assert!(!dxf.to_ascii_lowercase().contains("drafting aid"));

    // Invalid cell_size / zero contour_interval / mismatched extension must fail cleanly.
    let bad_cell = Command::new(pcc_bin())
        .args(["surface", &las_path.to_string_lossy(), "--cell-size", "0"])
        .output()
        .expect("run bad cell");
    assert!(!bad_cell.status.success());
    assert!(
        String::from_utf8_lossy(&bad_cell.stderr).contains(pcc_core::SURFACE_ERR_INVALID_CELL_SIZE)
    );

    let bad_int = Command::new(pcc_bin())
        .args([
            "surface",
            &las_path.to_string_lossy(),
            "--contour-interval",
            "0",
        ])
        .output()
        .expect("run bad interval");
    assert!(!bad_int.status.success());
    assert!(String::from_utf8_lossy(&bad_int.stderr)
        .contains(pcc_core::SURFACE_ERR_INVALID_CONTOUR_INTERVAL));

    let bad_ext = Command::new(pcc_bin())
        .args([
            "surface",
            &las_path.to_string_lossy(),
            "--out-landxml",
            &dir.join("wrong.txt").to_string_lossy(),
        ])
        .output()
        .expect("run bad ext");
    assert!(!bad_ext.status.success());
    assert!(
        String::from_utf8_lossy(&bad_ext.stderr).contains(pcc_core::SURFACE_ERR_INVALID_OUT_PATH)
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mcp_build_surface_proxies_to_pcc_build_surface_rpc() {
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;

    let isolated_runtime =
        std::env::temp_dir().join(format!("pcc_mcp_surface_rt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&isolated_runtime);
    std::fs::create_dir_all(&isolated_runtime).expect("create runtime dir");
    let token_path = isolated_runtime.join("pointcloudcraft.token");
    let token = pcc_core::write_control_token_to_path(&token_path).expect("write token");

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().expect("local addr").port();
    let token_srv = token.clone();
    let server = std::thread::spawn(move || {
        for _ in 0..2 {
            let (mut stream, _) = listener.accept().expect("accept");
            let mut line = String::new();
            BufReader::new(stream.try_clone().expect("clone"))
                .read_line(&mut line)
                .expect("read rpc line");
            let (id, method, params) =
                pcc_core::parse_control_line(&line, &token_srv).expect("parse rpc line");
            assert_eq!(method, "pcc.build_surface");
            let resp = if params.get("cell_size").and_then(|v| v.as_f64()) == Some(0.0) {
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32602, "message": pcc_core::SURFACE_ERR_INVALID_CELL_SIZE }
                })
            } else {
                assert_eq!(params["cell_size"], 2.0);
                assert_eq!(params["contour_interval"], 0.5);
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "node_count": 42,
                        "face_count": 60,
                        "contour_count": 3,
                        "show_overlay": true
                    }
                })
            };
            writeln!(stream, "{}", resp).expect("write rpc resp");
            stream.flush().expect("flush rpc resp");
        }
    });

    let reqs = vec![
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "pcc_build_surface",
                "arguments": { "cell_size": 2.0, "contour_interval": 0.5 }
            }
        })
        .to_string(),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "pcc_build_surface",
                "arguments": { "cell_size": 0.0, "contour_interval": 0.5 }
            }
        })
        .to_string(),
    ];

    let mut cmd = Command::new(pcc_bin());
    cmd.arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("XDG_RUNTIME_DIR", &isolated_runtime)
        .env("PCC_CONTROL_PORT", port.to_string());
    let mut child = cmd.spawn().expect("spawn pcc mcp");
    {
        let stdin = child.stdin.as_mut().expect("stdin");
        for l in &reqs {
            writeln!(stdin, "{}", l).expect("write");
        }
        stdin.flush().expect("flush");
    }
    let out = child.wait_with_output().expect("wait");
    server.join().expect("server thread");
    let _ = std::fs::remove_dir_all(&isolated_runtime);
    assert!(out.status.success());

    let resps: Vec<Value> = String::from_utf8(out.stdout)
        .expect("utf8")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("json"))
        .collect();
    assert_eq!(resps.len(), 2);
    assert!(resps[0]["result"]["isError"].is_null());
    let body: Value = serde_json::from_str(
        resps[0]["result"]["content"][0]["text"]
            .as_str()
            .expect("text"),
    )
    .expect("result json");
    assert_eq!(body["face_count"], 60);
    assert_eq!(resps[1]["result"]["isError"], json!(true));
    assert_eq!(
        resps[1]["result"]["content"][0]["text"],
        format!(
            "Invalid spatial data: {}",
            pcc_core::SURFACE_ERR_INVALID_CELL_SIZE
        )
    );
}
