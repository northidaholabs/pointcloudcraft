use serde_json::{json, Value};
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

fn pcc_bin() -> &'static str {
    env!("CARGO_BIN_EXE_pcc")
}

fn write_test_sim_las(path: &Path) {
    let mut builder = las::Builder::from((1, 2));
    builder.point_format = las::point::Format::new(0).unwrap();
    builder.transforms = las::Vector {
        x: las::Transform {
            scale: 0.001,
            offset: 500_000.0,
        },
        y: las::Transform {
            scale: 0.001,
            offset: 5_200_000.0,
        },
        z: las::Transform {
            scale: 0.001,
            offset: 650.0,
        },
    };
    let header = builder.into_header().unwrap();
    let mut writer = las::Writer::from_path(path, header).unwrap();
    for (dx, dy, dz, cls) in [
        (0.25, 0.25, 0.0, 2u8),
        (1.25, 0.25, 0.0, 2u8),
        (1.75, 1.75, 0.0, 2u8),
        (1.25, 0.25, 1.0, 1u8),  // column
        (0.25, 0.25, 2.8, 1u8),  // overhead beam (ignored)
        (1.75, 1.75, 1.0, 7u8),  // low noise (excluded)
        (1.75, 1.75, 1.4, 18u8), // high noise (excluded)
    ] {
        writer
            .write_point(las::Point {
                x: 500_000.0 + dx,
                y: 5_200_000.0 + dy,
                z: 650.0 + dz,
                classification: las::point::Classification::new(cls).unwrap(),
                ..Default::default()
            })
            .unwrap();
    }
    writer.close().unwrap();
}

fn run_mcp_lines(lines: &[String]) -> Vec<Value> {
    let rt = std::env::temp_dir().join(format!("pcc_v14_pr4_rt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&rt);
    std::fs::create_dir_all(&rt).unwrap();
    let mut child = Command::new(pcc_bin())
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("XDG_RUNTIME_DIR", &rt)
        .env("PCC_CONTROL_PORT", "19996")
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        for l in lines {
            writeln!(stdin, "{l}").unwrap();
        }
        stdin.flush().unwrap();
    }
    let out = child.wait_with_output().unwrap();
    let _ = std::fs::remove_dir_all(&rt);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

#[test]
fn cli_and_mcp_export_sim_pack_e2e() {
    let dir = std::env::temp_dir().join(format!("pcc_v14_sim_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let las_path = dir.join("site.las");
    let out_cli = dir.join("pack_cli");
    let out_mcp = dir.join("pack_mcp");
    write_test_sim_las(&las_path);

    let out = Command::new(pcc_bin())
        .args([
            "export-sim",
            "--out-dir",
            out_cli.to_str().unwrap(),
            "--cloud",
            las_path.to_str().unwrap(),
            "--resolution",
            "0.5",
            "--z-min",
            "0.15",
            "--z-max",
            "2.0",
            "--anchor-voxel",
            "0.1",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let summary: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(summary["anchor_point_count"], 5);
    assert!(out_cli.join("scene.usda").is_file());
    assert!(out_cli.join("scene.glb").is_file());
    assert!(out_cli.join("map.pgm").is_file());
    assert!(out_cli.join("map.yaml").is_file());
    assert!(out_cli.join("anchor_static.laz").is_file());
    assert!(out_cli.join("sim_manifest.json").is_file());
    assert!(out_cli.join("receipt.json").is_file());
    let usda = std::fs::read_to_string(out_cli.join("scene.usda")).unwrap();
    assert!(usda.contains("UsdPhysics.CollisionAPI"));
    let yaml = std::fs::read_to_string(out_cli.join("map.yaml")).unwrap();
    assert!(yaml.contains("resolution: 0.500000"));

    let resps = run_mcp_lines(&[
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}).to_string(),
        json!({
            "jsonrpc":"2.0","id":2,"method":"tools/call",
            "params":{"name":"pcc_export_sim","arguments":{
                "out_dir": out_mcp.to_str().unwrap(),
                "cloud": las_path.to_str().unwrap(),
                "resolution": 0.5,
                "floor_z": "650.0"
            }}
        })
        .to_string(),
    ]);
    assert_eq!(resps.len(), 2);
    let mcp_sum: Value =
        serde_json::from_str(resps[1]["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(mcp_sum["nav2_maps"].as_array().unwrap().len(), 1);
    assert!(out_mcp.join("map_floor_0.pgm").is_file());
    assert!(out_mcp.join("scene.usda").is_file());

    let _ = std::fs::remove_dir_all(&dir);
}
