//! End-to-end CLI and MCP tests for crop and segment.

use pcc_core::{export_cloud_las_laz, CloudPointGpu, PointCloud};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;

fn pcc_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_pcc"))
}

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "pcc_crop_e2e_{}_{}_{}",
        label,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_sample_laz(path: &Path) {
    let origin_shift = |x: f32, y: f32, z: f32, i: u16, rgb: [u8; 4], cls: u8| {
        CloudPointGpu::from_raw_intensity([x, y, z], i, rgb, cls)
    };
    let mut cloud = PointCloud::demo_corridor();
    cloud.origin_world.x = 1000.0;
    cloud.origin_world.y = 2000.0;
    cloud.origin_world.z = 50.0;
    cloud.is_demo = false;
    cloud.has_rgb = true;
    cloud.has_classifications = true;
    cloud.points = Arc::new(vec![
        origin_shift(0.0, 0.0, 1.0, 1000, [10, 20, 30, 255], 2),
        origin_shift(2.0, 0.0, 1.0, 2000, [40, 50, 60, 255], 11),
        origin_shift(0.0, 2.0, 1.5, 3000, [70, 80, 90, 255], 5),
        origin_shift(8.0, 8.0, 3.0, 4000, [100, 110, 120, 255], 6),
    ]);
    pcc_core::recompute_cloud_bounds(&mut cloud);
    export_cloud_las_laz(&cloud, path, u32::MAX, None).unwrap();
}

fn call_mcp(requests: &[Value]) -> Vec<Value> {
    let mut child = Command::new(pcc_bin())
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn pcc mcp");
    {
        let mut stdin = child.stdin.take().unwrap();
        for req in requests {
            writeln!(stdin, "{req}").unwrap();
        }
        stdin.flush().unwrap();
    }
    let stdout = child.stdout.take().unwrap();
    let mut out = Vec::new();
    for line in BufReader::new(stdout).lines() {
        let line = line.unwrap();
        if !line.trim().is_empty() {
            out.push(serde_json::from_str(&line).unwrap());
        }
    }
    let status = child.wait().unwrap();
    assert!(status.success(), "pcc mcp exited with {status}");
    out
}

#[test]
fn cli_crop_aabb_and_segment_polygon_write_new_laz() {
    let dir = temp_dir("cli");
    let input = dir.join("in.laz");
    write_sample_laz(&input);
    let crop_out = dir.join("crop.laz");
    let status = Command::new(pcc_bin())
        .args([
            "crop",
            "--in",
            input.to_str().unwrap(),
            "--out",
            crop_out.to_str().unwrap(),
            "--min",
            "999.5,1999.5,50.5",
            "--max",
            "1003.0,2003.0,52.0",
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let cropped = PointCloud::from_las_path(&crop_out).unwrap();
    assert_eq!(cropped.points.len(), 3);
    assert!(cropped.has_rgb);
    let mut classes: Vec<u8> = cropped.points.iter().map(|p| p.classification()).collect();
    classes.sort_unstable();
    assert_eq!(classes, vec![2, 5, 11]);

    let poly = dir.join("poly.json");
    std::fs::write(
        &poly,
        "[[999.0,1999.0],[1003.0,1999.0],[1003.0,2003.0],[999.0,2003.0]]",
    )
    .unwrap();
    let seg_out = dir.join("seg.laz");
    let status = Command::new(pcc_bin())
        .args([
            "segment",
            "--in",
            input.to_str().unwrap(),
            "--out",
            seg_out.to_str().unwrap(),
            "--polygon",
            poly.to_str().unwrap(),
            "--keep",
            "outside",
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let segmented = PointCloud::from_las_path(&seg_out).unwrap();
    assert_eq!(segmented.points.len(), 1);
    assert_eq!(segmented.points[0].classification(), 6);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mcp_headless_crop_and_segment_tools() {
    let dir = temp_dir("mcp");
    let input = dir.join("in.laz");
    write_sample_laz(&input);
    let crop_out = dir.join("crop.laz");
    let seg_out = dir.join("seg.laz");
    let responses = call_mcp(&[
        json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}),
        json!({
            "jsonrpc":"2.0","id":2,"method":"tools/call",
            "params":{
                "name":"pcc_crop_box",
                "arguments":{
                    "path": input.to_string_lossy(),
                    "out": crop_out.to_string_lossy(),
                    "min": [999.5, 1999.5, 50.5],
                    "max": [1003.0, 2003.0, 52.0]
                }
            }
        }),
        json!({
            "jsonrpc":"2.0","id":3,"method":"tools/call",
            "params":{
                "name":"pcc_segment",
                "arguments":{
                    "path": input.to_string_lossy(),
                    "out": seg_out.to_string_lossy(),
                    "polygon_xy": [[999.0,1999.0],[1003.0,1999.0],[1003.0,2003.0],[999.0,2003.0]],
                    "keep": "inside"
                }
            }
        }),
    ]);
    let tools = responses[0]["result"]["tools"].as_array().unwrap();
    assert!(tools.iter().any(|t| t["name"] == "pcc_crop_box"));
    assert!(tools.iter().any(|t| t["name"] == "pcc_segment"));
    assert_ne!(responses[1]["result"]["isError"], true, "{}", responses[1]);
    assert_ne!(responses[2]["result"]["isError"], true, "{}", responses[2]);
    assert_eq!(
        PointCloud::from_las_path(&crop_out).unwrap().points.len(),
        3
    );
    assert_eq!(PointCloud::from_las_path(&seg_out).unwrap().points.len(), 3);
    let _ = std::fs::remove_dir_all(&dir);
}
