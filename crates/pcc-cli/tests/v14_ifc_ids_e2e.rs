use serde_json::{json, Value};
use std::io::Write;
use std::process::{Command, Stdio};

fn pcc_bin() -> &'static str {
    env!("CARGO_BIN_EXE_pcc")
}

fn run_mcp_lines(lines: &[String]) -> Vec<Value> {
    let rt = std::env::temp_dir().join(format!("pcc_v14_pr3_rt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&rt);
    std::fs::create_dir_all(&rt).unwrap();
    let mut child = Command::new(pcc_bin())
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("XDG_RUNTIME_DIR", &rt)
        .env("PCC_CONTROL_PORT", "19997")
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
fn cli_and_mcp_ifc_audit_and_non_destructive_fix_e2e() {
    let dir = std::env::temp_dir().join(format!("pcc_v14_ifc_ids_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let ifc = dir.join("broken.ifc");
    let ids = dir.join("mandate.ids");
    let fixed = dir.join("fixed.ifc");
    let html = dir.join("report.html");
    let bcf = dir.join("issues.bcfzip");
    let patch_json = dir.join("patch.json");
    let pset_csv = dir.join("fills.csv");

    let geom_line = "#20=IFCCARTESIANPOINTLIST3D(((0.,0.,0.),(3.,0.,0.),(0.,3.,0.)));";
    let face_line = "#21=IFCTRIANGULATEDFACESET(#20,$,.T.,((1,2,3)),$);";
    std::fs::write(
        &ifc,
        format!(
            "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4X3_ADD2'));\nENDSEC;\nDATA;\n\
             #1=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);\n\
             #2=IFCUNITASSIGNMENT((#1));\n\
             #10=IFCSITE('0000000000000000000001',$,'Site',$,$,$,$,$,.ELEMENT.,$,$,$,$,$);\n\
             {geom_line}\n{face_line}\n\
             #24=IFCSLAB('1111111111111111111111',$,'DeckA',$,$,$,$,$,.FLOOR.);\n\
             #25=IFCSLAB('1111111111111111111111',$,'DeckB',$,$,$,$,$,.FLOOR.);\n\
             #26=IFCRELCONTAINEDINSPATIALSTRUCTURE('9999999999999999999991',$,$,$,(#24,#25),#10);\n\
             ENDSEC;\nEND-ISO-10303-21;\n"
        ),
    )
    .unwrap();
    std::fs::write(
        &ids,
        r#"<ids:ids xmlns:ids="http://standards.buildingsmart.org/IDS">
          <ids:info><ids:title>Mandate</ids:title></ids:info>
          <ids:specifications>
            <ids:specification name="Slab QA Status" ifcVersion="IFC4X3_ADD2">
              <ids:applicability>
                <ids:entity><ids:name><ids:simpleValue>IFCSLAB</ids:simpleValue></ids:name></ids:entity>
              </ids:applicability>
              <ids:requirements>
                <ids:property><ids:propertySet><ids:simpleValue>Pset_PccAudit</ids:simpleValue></ids:propertySet><ids:baseName><ids:simpleValue>Reviewed</ids:simpleValue></ids:baseName><ids:value><ids:simpleValue>Yes</ids:simpleValue></ids:value></ids:property>
              </ids:requirements>
            </ids:specification>
          </ids:specifications>
        </ids:ids>"#,
    )
    .unwrap();
    std::fs::write(
        &pset_csv,
        "target,pset_name,prop_name,value\nIFCSLAB,Pset_PccAudit,Reviewed,Yes\n",
    )
    .unwrap();

    // 1. CLI: pcc ifc-audit should FAIL and emit HTML + BCF
    let out = Command::new(pcc_bin())
        .args([
            "ifc-audit",
            ifc.to_str().unwrap(),
            "--ids",
            ids.to_str().unwrap(),
            "--out-html",
            html.to_str().unwrap(),
            "--bcf-out",
            bcf.to_str().unwrap(),
            "--bcf-version",
            "3.0",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let rep: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(rep["schema"], "pcc.ifc_audit.v1");
    assert_eq!(rep["passed"], false);
    assert_eq!(rep["ids_results"][0]["failed_count"], 2);
    assert!(html.exists());
    assert!(bcf.exists());

    // 2. CLI: pcc ifc-fix repairs GUIDs, injects CRS, fills Pset_PccAudit, preserves geometry
    let fix_out = Command::new(pcc_bin())
        .args([
            "ifc-fix",
            ifc.to_str().unwrap(),
            "--out",
            fixed.to_str().unwrap(),
            "--fix-guids",
            "--crs",
            "EPSG:26911",
            "--origin",
            "500000,5200000,650",
            "--pset-csv",
            pset_csv.to_str().unwrap(),
            "--patch-log",
            patch_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        fix_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&fix_out.stderr)
    );
    let fixed_txt = std::fs::read_to_string(&fixed).unwrap();
    assert!(fixed_txt.contains(geom_line));
    assert!(fixed_txt.contains(face_line));
    let patch: Value = serde_json::from_slice(&std::fs::read(&patch_json).unwrap()).unwrap();
    assert_eq!(patch["schema"], "pcc.ifc_fix_patch.v1");
    assert_eq!(patch["guid_map"].as_array().unwrap().len(), 1);
    assert_eq!(patch["geometry_entities_untouched"], true);

    // 3. Re-audit via MCP stdio should PASS
    let resps = run_mcp_lines(&[
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}).to_string(),
        json!({
            "jsonrpc":"2.0","id":2,"method":"tools/call",
            "params":{"name":"pcc_ifc_audit","arguments":{
                "ifc": fixed.to_str().unwrap(),
                "ids": ids.to_str().unwrap(),
                "expected_unit": "m"
            }}
        })
        .to_string(),
    ]);
    assert_eq!(resps.len(), 2);
    let mcp_rep: Value =
        serde_json::from_str(resps[1]["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(mcp_rep["passed"], true, "unexpected failure: {mcp_rep}");

    let _ = std::fs::remove_dir_all(&dir);
}
