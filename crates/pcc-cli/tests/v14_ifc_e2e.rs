use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("pcc_v14_ifc_e2e_{}_{}", tag, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_synthetic_xyz(path: &std::path::Path) {
    let mut text = String::new();
    for ix in 0..8 {
        for iy in 0..8 {
            let x = 500_000.0 + ix as f64 * 1.5;
            let y = 5_100_000.0 + iy as f64 * 1.5;
            let z = 750.0 + 0.02 * ix as f64 + 0.01 * iy as f64;
            text.push_str(&format!("{:.3} {:.3} {:.3}\n", x, y, z));
        }
    }
    std::fs::write(path, text).unwrap();
}

fn write_synthetic_dxf(path: &std::path::Path) {
    let doc = pcc_core::DxfDocument {
        polylines: vec![pcc_core::DxfPolyline3d {
            layer: "CURB".into(),
            vertices: vec![
                [500_000.0, 5_100_000.0, 750.1],
                [500_010.0, 5_100_000.0, 750.3],
            ],
            closed: false,
        }],
        points: vec![pcc_core::DxfPoint3d {
            layer: "POLE".into(),
            pos: [500_004.0, 5_100_003.0, 750.2],
        }],
        header_comment: None,
    };
    doc.write_dxf(path).unwrap();
}

#[test]
fn cli_export_ifc_writes_valid_step_and_receipt() {
    let dir = temp_dir("cli");
    let dxf_path = dir.join("features.dxf");
    let xml_path = dir.join("surface.xml");
    let out_ifc = dir.join("corridor.ifc");
    write_synthetic_dxf(&dxf_path);

    let surf = pcc_core::BareEarthSurface {
        origin_world: [500_000.0, 5_100_000.0, 750.0],
        nodes: vec![
            [500_000.0, 5_100_000.0, 750.0],
            [500_010.0, 5_100_000.0, 750.2],
            [500_000.0, 5_100_010.0, 750.1],
            [500_010.0, 5_100_010.0, 750.4],
        ],
        faces: vec![[0, 1, 2], [1, 3, 2]],
        contours: Vec::new(),
        z_min: 750.0,
        z_max: 750.4,
    };
    let crs = pcc_core::CrsInfo {
        label: "EPSG:26911".into(),
        units: "m".into(),
        ..Default::default()
    };
    pcc_core::write_landxml_1_2(&surf, &crs, &xml_path).unwrap();

    let bin = env!("CARGO_BIN_EXE_pcc");
    let output = Command::new(bin)
        .args([
            "export-ifc",
            "--out",
            out_ifc.to_str().unwrap(),
            "--dxf",
            dxf_path.to_str().unwrap(),
            "--surface-xml",
            xml_path.to_str().unwrap(),
            "--project-name",
            "CLI Test Corridor",
            "--crs",
            "EPSG:26911",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summary: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(summary["ifc_schema"], "IFC4X3_ADD2");
    assert_eq!(summary["surface_vertices"], 4);
    assert_eq!(summary["surface_faces"], 2);
    assert_eq!(summary["feature_count"], 2);

    let step = std::fs::read_to_string(&out_ifc).unwrap();
    assert!(step.contains("FILE_SCHEMA(('IFC4X3_ADD2'));"));
    assert!(step.contains("IFCTRIANGULATEDFACESET("));
    assert!(step.contains("IFCMAPCONVERSION("));
    assert!(step.contains("IFCKERB("));

    let receipt_path = PathBuf::from(summary["receipt_path"].as_str().unwrap());
    let receipt: Value = serde_json::from_slice(&std::fs::read(&receipt_path).unwrap()).unwrap();
    assert_eq!(receipt["schema"], "pcc.ifc_receipt.v1");
    assert_eq!(receipt["ifc_schema"], "IFC4X3_ADD2");
    assert_eq!(receipt["output_sha256"], summary["sha256"]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mcp_exposes_and_executes_pcc_export_ifc() {
    let dir = temp_dir("mcp");
    let xyz_path = dir.join("scan.xyz");
    let dxf_path = dir.join("features.dxf");
    let out_ifc = dir.join("mcp_out.ifc");
    write_synthetic_xyz(&xyz_path);
    write_synthetic_dxf(&dxf_path);

    let bin = env!("CARGO_BIN_EXE_pcc");
    let mut child = Command::new(bin)
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let mut reader = BufReader::new(stdout);

    let mut send = |req: Value| -> Value {
        writeln!(stdin, "{}", serde_json::to_string(&req).unwrap()).unwrap();
        stdin.flush().unwrap();
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        serde_json::from_str(&line).unwrap()
    };

    let init = send(json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {}
    }));
    assert_eq!(init["result"]["serverInfo"]["name"], "pointcloudcraft");

    let list = send(json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/list",
        "params": {}
    }));
    let tools = list["result"]["tools"].as_array().unwrap();
    assert!(tools.iter().any(|t| t["name"] == "pcc_export_ifc"));

    let call = send(json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "pcc_export_ifc",
            "arguments": {
                "out": out_ifc.to_str().unwrap(),
                "dxf": dxf_path.to_str().unwrap(),
                "facility": "road",
                "project_name": "MCP Corridor"
            }
        }
    }));
    assert!(call["error"].is_null(), "unexpected error: {}", call);
    let content_text = call["result"]["content"][0]["text"].as_str().unwrap();
    let payload: Value = serde_json::from_str(content_text).unwrap();
    assert_eq!(payload["ifc_schema"], "IFC4X3_ADD2");
    assert_eq!(payload["feature_count"], 2);
    assert!(out_ifc.is_file());

    drop(stdin);
    let _ = child.wait();
    let _ = std::fs::remove_dir_all(&dir);
}
