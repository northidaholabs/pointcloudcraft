//! End-to-end CLI and MCP integration tests for PointCloudCraft v1.3 PR 1
//! (`pcc merge`, `pcc transform`, and `pcc_scene_*` MCP tools).

use serde_json::{json, Value};
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

fn pcc_bin() -> &'static str {
    env!("CARGO_BIN_EXE_pcc")
}

fn write_las(path: &Path, scale: f64, offset: [f64; 3], pts: &[[f64; 3]]) {
    let mut builder = las::Builder::from((1, 4));
    builder.point_format = las::point::Format::new(7).unwrap();
    builder.transforms = las::Vector {
        x: las::Transform {
            scale,
            offset: offset[0],
        },
        y: las::Transform {
            scale,
            offset: offset[1],
        },
        z: las::Transform {
            scale,
            offset: offset[2],
        },
    };
    let header = builder.into_header().unwrap();
    let mut writer = las::Writer::from_path(path, header).unwrap();
    for p in pts {
        writer
            .write_point(las::Point {
                x: p[0],
                y: p[1],
                z: p[2],
                color: Some(las::Color::new(100, 150, 200)),
                gps_time: Some(0.0),
                ..Default::default()
            })
            .unwrap();
    }
    writer.close().unwrap();
}

fn mcp_roundtrip(requests: &[Value]) -> Vec<Value> {
    let mut child = Command::new(pcc_bin())
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn pcc mcp");
    {
        let stdin = child.stdin.as_mut().unwrap();
        for r in requests {
            writeln!(stdin, "{}", serde_json::to_string(r).unwrap()).unwrap();
        }
    }
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

#[test]
fn cli_merge_and_transform_roundtrip_and_receipt() {
    let dir = std::env::temp_dir().join(format!("pcc_v13_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let a = dir.join("a.las");
    let b = dir.join("b.las");
    let merged = dir.join("merged.las");
    let xformed = dir.join("xformed.las");
    write_las(
        &a,
        0.001,
        [500_000.0, 5_000_000.0, 600.0],
        &[[500_001.0, 5_000_002.0, 601.0]],
    );
    write_las(
        &b,
        0.001,
        [500_000.0, 5_000_000.0, 600.0],
        &[[500_010.0, 5_000_020.0, 605.0]],
    );

    let merge_out = Command::new(pcc_bin())
        .args([
            "merge",
            a.to_str().unwrap(),
            b.to_str().unwrap(),
            "--out",
            merged.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        merge_out.status.success(),
        "pcc merge failed: {}",
        String::from_utf8_lossy(&merge_out.stderr)
    );
    let rep: Value = serde_json::from_slice(&merge_out.stdout).unwrap();
    assert_eq!(rep["point_count"], 2);
    assert_eq!(rep["exact_grid_preserved"], true);
    assert!(std::path::PathBuf::from(rep["receipt_path"].as_str().unwrap()).exists());

    // Transform with translation + reject projective bottom row
    let bad = Command::new(pcc_bin())
        .args([
            "transform",
            merged.to_str().unwrap(),
            "--out",
            xformed.to_str().unwrap(),
            "--matrix",
            "1 0 0 0  0 1 0 0  0 0 1 0  0 0 0.5 1",
        ])
        .output()
        .unwrap();
    assert!(!bad.status.success());

    let good = Command::new(pcc_bin())
        .args([
            "transform",
            merged.to_str().unwrap(),
            "--out",
            xformed.to_str().unwrap(),
            "--matrix",
            "1 0 0 10  0 1 0 20  0 0 1 5  0 0 0 1",
        ])
        .output()
        .unwrap();
    assert!(
        good.status.success(),
        "pcc transform failed: {}",
        String::from_utf8_lossy(&good.stderr)
    );
    let mut r = las::Reader::from_path(&xformed).unwrap();
    let pts: Vec<_> = r.points().map(|p| p.unwrap()).collect();
    assert_eq!(pts.len(), 2);
    assert!((pts[0].x - 500_011.0).abs() < 0.002);
    assert!((pts[0].y - 5_000_022.0).abs() < 0.002);
    assert!((pts[0].z - 606.0).abs() < 0.002);

    // MCP tools/list & headless pcc_scene_merge / pcc_scene_transform
    let mcp_out = dir.join("mcp_merged.las");
    let mcp_xform = dir.join("mcp_xform.las");
    let replies = mcp_roundtrip(&[
        json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {} }),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "pcc_scene_merge",
                "arguments": {
                    "paths": [a, b],
                    "out": mcp_out
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "pcc_scene_transform",
                "arguments": {
                    "path": mcp_out,
                    "out": mcp_xform,
                    "matrix": [[1,0,0,1],[0,1,0,2],[0,0,1,3],[0,0,0,1]]
                }
            }
        }),
    ]);
    let tools = replies[0]["result"]["tools"].as_array().unwrap();
    for expected in [
        "pcc_scene_list",
        "pcc_scene_select",
        "pcc_scene_mutate",
        "pcc_scene_merge",
        "pcc_scene_transform",
    ] {
        assert!(
            tools.iter().any(|t| t["name"] == expected),
            "missing MCP tool: {expected}"
        );
    }
    assert!(replies[1]["result"]["isError"] != true, "{}", replies[1]);
    assert!(replies[2]["result"]["isError"] != true, "{}", replies[2]);
    assert!(mcp_xform.exists());
    let _ = std::fs::remove_dir_all(&dir);
}
