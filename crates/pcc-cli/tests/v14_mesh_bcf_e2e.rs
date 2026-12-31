use serde_json::{json, Value};
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

fn pcc_bin() -> &'static str {
    env!("CARGO_BIN_EXE_pcc")
}

fn write_test_las(path: &Path) {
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
    for (dx, dy, dz) in [
        (0.5, 0.5, 0.01),
        (1.0, 0.5, 0.14),
        (0.5, 1.0, -0.02),
        (1.5, 1.5, -0.11),
    ] {
        writer
            .write_point(las::Point {
                x: 500_000.0 + dx,
                y: 5_200_000.0 + dy,
                z: 650.0 + dz,
                intensity: 100,
                ..Default::default()
            })
            .unwrap();
    }
    writer.close().unwrap();
}

fn write_test_explicit_ifc(path: &Path) {
    let ifc = r#"ISO-10303-21;
HEADER;
FILE_SCHEMA(('IFC4X3_ADD2'));
ENDSEC;
DATA;
#1=IFCCARTESIANPOINT((0.,0.,0.));
#2=IFCDIRECTION((0.,0.,1.));
#3=IFCDIRECTION((1.,0.,0.));
#4=IFCAXIS2PLACEMENT3D(#1,#2,#3);
#5=IFCLOCALPLACEMENT($,#4);
#6=IFCMAPCONVERSION(#10,#11,500000.,5200000.,650.,1.,0.,1.);
#20=IFCCARTESIANPOINTLIST3D(((0.,0.,0.),(3.,0.,0.),(3.,3.,0.),(0.,3.,0.)));
#21=IFCTRIANGULATEDFACESET(#20,$,.T.,((1,2,3),(1,3,4)),$);
#22=IFCSHAPEREPRESENTATION(#12,'Body','Tessellation',(#21));
#23=IFCPRODUCTDEFINITIONSHAPE($,$,(#22));
#24=IFCSLAB('1111111111111111111111',$,'BridgeDeck',$,$,#5,#23,$);
#30=IFCEXTRUDEDAREASOLID(#31,#4,#2,2.5);
#32=IFCSHAPEREPRESENTATION(#12,'Body','SweptSolid',(#30));
#33=IFCPRODUCTDEFINITIONSHAPE($,$,(#32));
#34=IFCCOLUMN('2222222222222222222222',$,'ImplicitPier',$,$,#5,#33,$);
ENDSEC;
END-ISO-10303-21;
"#;
    std::fs::write(path, ifc).unwrap();
}

fn run_mcp_lines(lines: &[String]) -> Vec<Value> {
    let rt = std::env::temp_dir().join(format!("pcc_v14_pr2_rt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&rt);
    std::fs::create_dir_all(&rt).unwrap();
    let mut child = Command::new(pcc_bin())
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("XDG_RUNTIME_DIR", &rt)
        .env("PCC_CONTROL_PORT", "19998")
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        for l in lines {
            writeln!(stdin, "{}", l).unwrap();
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
fn cli_and_mcp_mesh_diff_and_bcf_export_e2e() {
    let dir = std::env::temp_dir().join(format!("pcc_v14_mesh_bcf_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let las_path = dir.join("scan.las");
    let ifc_path = dir.join("design.ifc");
    let bcf_path = dir.join("issues.bcfzip");
    let json_out = dir.join("diff_report.json");
    write_test_las(&las_path);
    write_test_explicit_ifc(&ifc_path);

    // 1. CLI: pcc diff --mesh design.ifc --bcf-out issues.bcfzip
    let out = Command::new(pcc_bin())
        .args([
            "diff",
            las_path.to_str().unwrap(),
            "--mesh",
            ifc_path.to_str().unwrap(),
            "--tolerance",
            "0.05",
            "--bcf-out",
            bcf_path.to_str().unwrap(),
            "--bcf-version",
            "3.0",
            "--out-json",
            json_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "pcc diff --mesh failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let diff_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(diff_json["summary"]["matched_count"], 4);
    assert_eq!(diff_json["summary"]["within_tolerance_count"], 2);
    assert_eq!(diff_json["summary"]["above_tolerance_count"], 1);
    assert_eq!(diff_json["summary"]["below_tolerance_count"], 1);
    assert_eq!(
        diff_json["summary"]["element_stats"][0]["guid"],
        "1111111111111111111111"
    );
    assert_eq!(
        diff_json["summary"]["mesh_warnings"][0]["code"],
        "unsupported_implicit_ifc_solids_skipped"
    );
    assert_eq!(diff_json["bcf"]["version"], "3.0");
    assert_eq!(diff_json["bcf"]["topic_count"], 1);
    assert!(bcf_path.exists());
    assert!(json_out.exists());

    // 2. CLI: pcc export-bcf
    let bcf2 = dir.join("issues_v21.bcfzip");
    let exp_out = Command::new(pcc_bin())
        .args([
            "export-bcf",
            "--out",
            bcf2.to_str().unwrap(),
            "--cloud",
            las_path.to_str().unwrap(),
            "--mesh",
            ifc_path.to_str().unwrap(),
            "--version",
            "2.1",
            "--tolerance",
            "0.05",
        ])
        .output()
        .unwrap();
    assert!(
        exp_out.status.success(),
        "pcc export-bcf failed: {}",
        String::from_utf8_lossy(&exp_out.stderr)
    );
    let exp_json: Value = serde_json::from_slice(&exp_out.stdout).unwrap();
    assert_eq!(exp_json["bcf"]["version"], "2.1");
    assert!(bcf2.exists());

    // 3. MCP stdio: pcc_load_mesh, pcc_diff_mesh, pcc_export_bcf
    let bcf_mcp = dir.join("mcp.bcfzip");
    let reqs = vec![
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}).to_string(),
        json!({
            "jsonrpc":"2.0","id":2,"method":"tools/call",
            "params":{"name":"pcc_load_mesh","arguments":{"path": ifc_path.to_str().unwrap()}}
        })
        .to_string(),
        json!({
            "jsonrpc":"2.0","id":3,"method":"tools/call",
            "params":{"name":"pcc_diff_mesh","arguments":{
                "cloud": las_path.to_str().unwrap(),
                "mesh": ifc_path.to_str().unwrap(),
                "tolerance": 0.05,
                "bcf_out": bcf_mcp.to_str().unwrap(),
                "bcf_version": "3.0"
            }}
        })
        .to_string(),
        json!({
            "jsonrpc":"2.0","id":4,"method":"tools/call",
            "params":{"name":"pcc_export_bcf","arguments":{
                "out": dir.join("mcp2.bcfzip").to_str().unwrap(),
                "cloud": las_path.to_str().unwrap(),
                "mesh": ifc_path.to_str().unwrap(),
                "version": "2.1"
            }}
        })
        .to_string(),
    ];
    let resps = run_mcp_lines(&reqs);
    assert_eq!(resps.len(), 4);
    let load_txt: Value =
        serde_json::from_str(resps[1]["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(load_txt["format"], "ifc");
    assert_eq!(
        load_txt["warnings"][0]["code"],
        "unsupported_implicit_ifc_solids_skipped"
    );

    let diff_txt: Value =
        serde_json::from_str(resps[2]["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(diff_txt["summary"]["matched_count"], 4);
    assert!(bcf_mcp.exists());

    let bcf_txt: Value =
        serde_json::from_str(resps[3]["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(bcf_txt["bcf"]["version"], "2.1");

    let _ = std::fs::remove_dir_all(&dir);
}
