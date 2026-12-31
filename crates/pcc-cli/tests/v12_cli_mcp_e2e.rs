//! End-to-end CLI and stdio MCP tests for PointCloudCraft v1.2 Survey Engineering Layer.

use pcc_core::{CloudPointGpu, PointCloud};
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
        "pcc_v12_e2e_{}_{}_{}",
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

fn write_synthetic_unclassified_laz(path: &Path) {
    let mut cloud = PointCloud::demo_corridor();
    let mut pts = Vec::new();
    // Sloped ground + raised block + wall corner (all unclassified class 1).
    for ix in 0..24 {
        for iy in 0..16 {
            let x = ix as f32 * 0.5;
            let y = iy as f32 * 0.5;
            let z = 0.04 * x;
            pts.push(CloudPointGpu::new([x, y, z], 0.5, [120, 110, 95, 255], 1));
        }
    }
    for ix in 6..12 {
        for iy in 4..10 {
            let x = ix as f32 * 0.5;
            let y = iy as f32 * 0.5;
            pts.push(CloudPointGpu::new(
                [x, y, 0.04 * x + 5.0],
                0.7,
                [180, 90, 80, 255],
                1,
            ));
        }
    }
    // Vertical wall for ICP constraint
    for ix in 0..16 {
        for iz in 1..6 {
            pts.push(CloudPointGpu::new(
                [ix as f32 * 0.5, 0.0, iz as f32 * 0.4],
                0.6,
                [160, 160, 160, 255],
                1,
            ));
        }
    }
    cloud.origin_world.x = 500_000.0;
    cloud.origin_world.y = 5_200_000.0;
    cloud.origin_world.z = 600.0;
    cloud.is_demo = false;
    cloud.has_classifications = false;
    cloud.points = Arc::new(pts);
    pcc_core::export_cloud_las_laz(&cloud, path, u32::MAX, None).unwrap();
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
    let lines: Vec<Value> = BufReader::new(stdout)
        .lines()
        .map(|l| serde_json::from_str(&l.unwrap()).unwrap())
        .collect();
    let status = child.wait().unwrap();
    assert!(status.success(), "pcc mcp exited with {status}");
    lines
}

#[test]
fn cli_classify_ground_and_align_end_to_end() {
    let dir = temp_dir("pr1_cli");
    let raw_laz = dir.join("raw.laz");
    write_synthetic_unclassified_laz(&raw_laz);

    let gnd_laz = dir.join("classified.laz");
    let out = Command::new(pcc_bin())
        .args([
            "classify-ground",
            &raw_laz.to_string_lossy(),
            "--out",
            &gnd_laz.to_string_lossy(),
            "--cloth-res",
            "1.0",
            "--threshold",
            "0.4",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "classify-ground failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json_out: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(json_out["result"]["ground_count"].as_u64().unwrap() > 300);
    assert!(json_out["result"]["non_ground_count"].as_u64().unwrap() > 50);
    let rec_path = pcc_core::receipt_path_for_export(&gnd_laz);
    assert!(rec_path.is_file());

    // Ground check-shots sit on the sloped pavement, away from the +5 m roof block.
    // z_ground = 600.0 + 0.04 * local_x, then a +0.22 m cloud bias.
    let gcp_csv = dir.join("gcps.csv");
    std::fs::write(
        &gcp_csv,
        "id,easting,northing,z,desc\nCP1,500001.0,5200001.0,599.82,BM\nCP2,500002.0,5200006.0,599.86,BM\n",
    )
    .unwrap();
    let aligned_laz = dir.join("aligned.laz");
    let aout = Command::new(pcc_bin())
        .args([
            "align",
            &gnd_laz.to_string_lossy(),
            "--out",
            &aligned_laz.to_string_lossy(),
            "--gcp",
            &gcp_csv.to_string_lossy(),
            "--ground-only",
        ])
        .output()
        .unwrap();
    assert!(
        aout.status.success(),
        "pcc align failed: {}",
        String::from_utf8_lossy(&aout.stderr)
    );
    let aligned_json: Value = serde_json::from_slice(&aout.stdout).unwrap();
    assert_eq!(
        aligned_json["report"]["provenance"]["method"],
        "vertical_datum_shift"
    );
    let after_rmse = aligned_json["report"]["provenance"]["after_rmse_z"]
        .as_f64()
        .unwrap();
    let before_rmse = aligned_json["report"]["provenance"]["before_rmse_z"]
        .as_f64()
        .unwrap();
    assert!(after_rmse < before_rmse);
    assert!(
        after_rmse < 0.05,
        "ground-only GCP align should remove the vertical bias, after_rmse_z={after_rmse}"
    );

    let arec_raw =
        std::fs::read_to_string(pcc_core::receipt_path_for_export(&aligned_laz)).unwrap();
    let arec: Value = serde_json::from_str(&arec_raw).unwrap();
    assert_eq!(arec["registration"]["method"], "vertical_datum_shift");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_align_gcp_ground_only_ignores_roof_returns() {
    let dir = temp_dir("gcp_roof");
    let raw_laz = dir.join("raw.laz");
    write_synthetic_unclassified_laz(&raw_laz);
    let gnd_laz = dir.join("classified.laz");
    let gout = Command::new(pcc_bin())
        .args([
            "classify-ground",
            &raw_laz.to_string_lossy(),
            "--out",
            &gnd_laz.to_string_lossy(),
            "--cloth-res",
            "1.0",
            "--threshold",
            "0.4",
        ])
        .output()
        .unwrap();
    assert!(
        gout.status.success(),
        "classify-ground failed: {}",
        String::from_utf8_lossy(&gout.stderr)
    );

    // CP2 sits under the raised block. All-class median Z is pulled toward the roof.
    let gcp_csv = dir.join("gcps.csv");
    std::fs::write(
        &gcp_csv,
        "id,easting,northing,z,desc\nCP1,500001.0,5200001.0,599.82,BM\nCP2,500005.0,5200004.0,599.98,BM\n",
    )
    .unwrap();

    let mixed = Command::new(pcc_bin())
        .args([
            "align",
            &gnd_laz.to_string_lossy(),
            "--out",
            &dir.join("mixed.laz").to_string_lossy(),
            "--gcp",
            &gcp_csv.to_string_lossy(),
        ])
        .output()
        .unwrap();
    assert!(mixed.status.success());
    let mixed_json: Value = serde_json::from_slice(&mixed.stdout).unwrap();
    let mixed_after = mixed_json["report"]["provenance"]["after_rmse_z"]
        .as_f64()
        .unwrap();
    assert!(
        mixed_after > 0.5,
        "all-class GCP sampling should keep a large residual under the roof, got {mixed_after}"
    );

    let ground = Command::new(pcc_bin())
        .args([
            "align",
            &gnd_laz.to_string_lossy(),
            "--out",
            &dir.join("ground.laz").to_string_lossy(),
            "--gcp",
            &gcp_csv.to_string_lossy(),
            "--ground-only",
        ])
        .output()
        .unwrap();
    assert!(
        ground.status.success(),
        "ground-only align failed: {}",
        String::from_utf8_lossy(&ground.stderr)
    );
    let ground_json: Value = serde_json::from_slice(&ground.stdout).unwrap();
    let ground_after = ground_json["report"]["provenance"]["after_rmse_z"]
        .as_f64()
        .unwrap();
    assert!(
        ground_after < 0.08,
        "ground-only GCP align should ignore roof returns, after_rmse_z={ground_after}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_helmert_icp_landxml_and_c2s_end_to_end() {
    let dir = temp_dir("helmert_icp_c2s");
    let raw_laz = dir.join("raw.laz");
    write_synthetic_unclassified_laz(&raw_laz);

    let pairs = dir.join("pairs.csv");
    std::fs::write(
        &pairs,
        "id,sx,sy,sz,tx,ty,tz\n\
         A,500000.0,5200000.0,600.0,500001.25,5200002.0,600.35\n\
         B,500008.0,5200000.0,600.32,500009.25,5200002.0,600.67\n\
         C,500000.0,5200006.0,600.0,500001.25,5200008.0,600.35\n\
         D,500008.0,5200006.0,600.32,500009.25,5200008.0,600.67\n",
    )
    .unwrap();
    let helmert_laz = dir.join("helmert.laz");
    let hout = Command::new(pcc_bin())
        .args([
            "align",
            &raw_laz.to_string_lossy(),
            "--out",
            &helmert_laz.to_string_lossy(),
            "--correspondences",
            &pairs.to_string_lossy(),
        ])
        .output()
        .unwrap();
    assert!(
        hout.status.success(),
        "Helmert align failed: {}",
        String::from_utf8_lossy(&hout.stderr)
    );
    let hj: Value = serde_json::from_slice(&hout.stdout).unwrap();
    assert_eq!(hj["report"]["provenance"]["method"], "rigid_3d_6param");
    assert!(hj["report"]["provenance"]["after_rmse"].as_f64().unwrap() < 1e-6);

    let shifted = dir.join("shifted.laz");
    let sout = Command::new(pcc_bin())
        .args([
            "align",
            &raw_laz.to_string_lossy(),
            "--out",
            &shifted.to_string_lossy(),
            "--dz",
            "0.18",
        ])
        .output()
        .unwrap();
    assert!(sout.status.success());
    let icp_laz = dir.join("icp.laz");
    let iout = Command::new(pcc_bin())
        .args([
            "align",
            &shifted.to_string_lossy(),
            "--out",
            &icp_laz.to_string_lossy(),
            "--reference",
            &raw_laz.to_string_lossy(),
            "--voxel-size",
            "0.25",
            "--max-dist",
            "1.0",
            "--max-iter",
            "40",
        ])
        .output()
        .unwrap();
    assert!(
        iout.status.success(),
        "ICP align failed: {}",
        String::from_utf8_lossy(&iout.stderr)
    );
    let ij: Value = serde_json::from_slice(&iout.stdout).unwrap();
    assert_eq!(ij["report"]["provenance"]["method"], "icp_point_to_plane");
    let before = ij["report"]["provenance"]["before_rmse"].as_f64().unwrap();
    let after = ij["report"]["provenance"]["after_rmse"].as_f64().unwrap();
    assert!(after < before, "ICP after_rmse {after} !< before {before}");
    assert!(after < 0.05, "ICP after_rmse {after} too large");

    let surf = dir.join("surface.xml");
    std::fs::write(
        &surf,
        r#"<?xml version="1.0"?>
<LandXML xmlns="http://www.landxml.org/schema/LandXML-1.2" version="1.2">
  <Surfaces><Surface name="SMOKE"><Definition surfType="TIN"><Pnts>
    <P id="1">5200000.000000 500000.000000 600.000000</P>
    <P id="2">5200000.000000 500012.000000 600.000000</P>
    <P id="3">5200008.000000 500012.000000 600.000000</P>
    <P id="4">5200008.000000 500000.000000 600.000000</P>
  </Pnts><Faces>
    <F>1 2 3</F>
    <F>1 3 4</F>
  </Faces></Definition></Surface></Surfaces>
</LandXML>
"#,
    )
    .unwrap();
    let c2s = Command::new(pcc_bin())
        .args([
            "diff",
            &raw_laz.to_string_lossy(),
            "--reference",
            &surf.to_string_lossy(),
            "--mode",
            "c2s_dz",
            "--tolerance",
            "0.05",
        ])
        .output()
        .unwrap();
    assert!(
        c2s.status.success(),
        "C2S diff failed: {}",
        String::from_utf8_lossy(&c2s.stderr)
    );
    let cj: Value = serde_json::from_slice(&c2s.stdout).unwrap();
    assert!(cj["summary"]["matched_count"].as_u64().unwrap() > 100);

    let poly = dir.join("poly.json");
    std::fs::write(
        &poly,
        "[[500001,5200001],[500008,5200001],[500008,5200006],[500001,5200006]]",
    )
    .unwrap();
    let vout = Command::new(pcc_bin())
        .args([
            "volume",
            &raw_laz.to_string_lossy(),
            "--polygon",
            &poly.to_string_lossy(),
            "--reference",
            &surf.to_string_lossy(),
            "--cell-size",
            "0.5",
        ])
        .output()
        .unwrap();
    assert!(
        vout.status.success(),
        "LandXML volume failed: {}",
        String::from_utf8_lossy(&vout.stderr)
    );
    let vj: Value = serde_json::from_slice(&vout.stdout).unwrap();
    assert!(vj["fill_m3"].as_f64().unwrap() > 1.0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mcp_v12_pr1_tools_list_and_headless_calls() {
    let dir = temp_dir("pr1_mcp");
    let raw_laz = dir.join("raw.laz");
    let gnd_laz = dir.join("gnd.laz");
    let aligned_laz = dir.join("aligned.laz");
    write_synthetic_unclassified_laz(&raw_laz);

    let responses = call_mcp(&[
        json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}),
        json!({
            "jsonrpc":"2.0","id":2,"method":"tools/call",
            "params":{
                "name":"pcc_classify_ground",
                "arguments":{
                    "path": raw_laz.to_string_lossy(),
                    "out": gnd_laz.to_string_lossy(),
                    "cloth_resolution": 1.0,
                    "class_threshold": 0.4
                }
            }
        }),
        json!({
            "jsonrpc":"2.0","id":3,"method":"tools/call",
            "params":{
                "name":"pcc_align",
                "arguments":{
                    "path": gnd_laz.to_string_lossy(),
                    "out": aligned_laz.to_string_lossy(),
                    "dz": -0.25
                }
            }
        }),
    ]);

    let tools = responses[0]["result"]["tools"].as_array().unwrap();
    let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert!(names.contains(&"pcc_classify_ground"));
    assert!(names.contains(&"pcc_align"));
    assert_ne!(responses[1]["result"]["isError"], true, "{}", responses[1]);
    assert_ne!(responses[2]["result"]["isError"], true, "{}", responses[2]);
    assert!(gnd_laz.is_file());
    assert!(aligned_laz.is_file());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_and_mcp_volume_and_diff_end_to_end() {
    let dir = temp_dir("pr2_vol_diff");
    let raw_laz = dir.join("raw.laz");
    let shifted_laz = dir.join("shifted.laz");
    write_synthetic_unclassified_laz(&raw_laz);

    // Build shifted epoch (+0.15 m Z)
    let out_shift = Command::new(pcc_bin())
        .args([
            "align",
            &raw_laz.to_string_lossy(),
            "--out",
            &shifted_laz.to_string_lossy(),
            "--dz",
            "0.15",
        ])
        .output()
        .unwrap();
    assert!(out_shift.status.success());

    let poly_json = dir.join("poly.json");
    std::fs::write(
        &poly_json,
        "[[500001,5200001],[500008,5200001],[500008,5200006],[500001,5200006]]",
    )
    .unwrap();
    let v_csv = dir.join("vol.csv");
    let v_json = dir.join("vol.json");
    let v_dxf = dir.join("vol.dxf");
    let vout = Command::new(pcc_bin())
        .args([
            "volume",
            &raw_laz.to_string_lossy(),
            "--polygon",
            &poly_json.to_string_lossy(),
            "--datum-z",
            "600.0",
            "--cell-size",
            "0.5",
            "--out-csv",
            &v_csv.to_string_lossy(),
            "--out-json",
            &v_json.to_string_lossy(),
            "--out-dxf",
            &v_dxf.to_string_lossy(),
        ])
        .output()
        .unwrap();
    assert!(
        vout.status.success(),
        "pcc volume failed: {}",
        String::from_utf8_lossy(&vout.stderr)
    );
    let vj: Value = serde_json::from_slice(&vout.stdout).unwrap();
    assert!(vj["fill_m3"].as_f64().unwrap() > 10.0);
    assert!(v_csv.is_file() && v_json.is_file() && v_dxf.is_file());

    let d_csv = dir.join("diff.csv");
    let d_json = dir.join("diff.json");
    let dout = Command::new(pcc_bin())
        .args([
            "diff",
            &shifted_laz.to_string_lossy(),
            "--reference",
            &raw_laz.to_string_lossy(),
            "--tolerance",
            "0.05",
            "--out-csv",
            &d_csv.to_string_lossy(),
            "--out-json",
            &d_json.to_string_lossy(),
        ])
        .output()
        .unwrap();
    assert!(
        dout.status.success(),
        "pcc diff failed: {}",
        String::from_utf8_lossy(&dout.stderr)
    );
    let dj: Value = serde_json::from_slice(&dout.stdout).unwrap();
    assert!((dj["summary"]["p50"].as_f64().unwrap() - 0.15).abs() < 0.02);
    assert!(d_csv.is_file() && d_json.is_file());

    let resps = call_mcp(&[
        json!({
            "jsonrpc":"2.0","id":1,"method":"tools/call",
            "params":{
                "name":"pcc_volume",
                "arguments":{
                    "path": raw_laz.to_string_lossy(),
                    "polygon_file": poly_json.to_string_lossy(),
                    "datum_z": 600.0,
                    "cell_size": 0.5
                }
            }
        }),
        json!({
            "jsonrpc":"2.0","id":2,"method":"tools/call",
            "params":{
                "name":"pcc_diff",
                "arguments":{
                    "path": shifted_laz.to_string_lossy(),
                    "reference": raw_laz.to_string_lossy(),
                    "tolerance": 0.05
                }
            }
        }),
    ]);
    assert_ne!(resps[0]["result"]["isError"], true, "{}", resps[0]);
    assert_ne!(resps[1]["result"]["isError"], true, "{}", resps[1]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_and_mcp_alignment_and_template_step_end_to_end() {
    let dir = temp_dir("pr3_corridor");
    let raw_laz = dir.join("raw.laz");
    write_synthetic_unclassified_laz(&raw_laz);
    let cl_xml = dir.join("cl.xml");
    std::fs::write(
        &cl_xml,
        "<LandXML><Alignments><Alignment name=\"MAIN\" staStart=\"1000.0\"><CoordGeom><Line><Start>5200001.0 500000.5</Start><End>5200001.0 500011.0</End></Line></CoordGeom></Alignment></Alignments></LandXML>",
    )
    .unwrap();
    let xs_dxf = dir.join("xs.dxf");
    let out = Command::new(pcc_bin())
        .args([
            "alignment",
            &cl_xml.to_string_lossy(),
            "--cloud",
            &raw_laz.to_string_lossy(),
            "--step",
            "5.0",
            "--out-xs-dxf",
            &xs_dxf.to_string_lossy(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let alj: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(alj["name"], "MAIN");
    assert!(xs_dxf.is_file());

    let sta_csv = dir.join("sta_off.csv");
    let tout = Command::new(pcc_bin())
        .args([
            "template-step",
            &raw_laz.to_string_lossy(),
            "--alignment",
            &cl_xml.to_string_lossy(),
            "--edge-offset",
            "3.0",
            "--step",
            "2.0",
            "--out-csv",
            &sta_csv.to_string_lossy(),
        ])
        .output()
        .unwrap();
    assert!(
        tout.status.success(),
        "{}",
        String::from_utf8_lossy(&tout.stderr)
    );
    let tj: Value = serde_json::from_slice(&tout.stdout).unwrap();
    assert!(tj["total_samples"].as_u64().unwrap() >= 1);
    assert!(sta_csv.is_file());

    let resps = call_mcp(&[
        json!({
            "jsonrpc":"2.0","id":1,"method":"tools/call",
            "params":{ "name":"pcc_alignment", "arguments":{ "path": cl_xml.to_string_lossy() } }
        }),
        json!({
            "jsonrpc":"2.0","id":2,"method":"tools/call",
            "params":{ "name":"pcc_template_step", "arguments":{ "path": raw_laz.to_string_lossy(), "alignment": cl_xml.to_string_lossy(), "edge_offset": 3.0 } }
        }),
    ]);
    assert_ne!(resps[0]["result"]["isError"], true, "{}", resps[0]);
    assert_ne!(resps[1]["result"]["isError"], true, "{}", resps[1]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_and_mcp_clearance_and_raster_end_to_end() {
    let dir = temp_dir("pr4_clearance_raster");
    let raw_laz = dir.join("raw.laz");
    write_synthetic_unclassified_laz(&raw_laz);
    let cl_xml = dir.join("cl.xml");
    std::fs::write(
        &cl_xml,
        "<LandXML><Alignments><Alignment name=\"MAIN\" staStart=\"100.0\"><CoordGeom><Line><Start>5200001.0 500000.5</Start><End>5200001.0 500011.0</End></Line></CoordGeom></Alignment></Alignments></LandXML>",
    )
    .unwrap();

    let clr_csv = dir.join("clr.csv");
    let clr_dxf = dir.join("clr.dxf");
    let cout = Command::new(pcc_bin())
        .args([
            "clearance",
            &raw_laz.to_string_lossy(),
            "--alignment",
            &cl_xml.to_string_lossy(),
            "--mode",
            "vertical",
            "--threshold",
            "6.0",
            "--step",
            "2.0",
            "--out-csv",
            &clr_csv.to_string_lossy(),
            "--out-dxf",
            &clr_dxf.to_string_lossy(),
        ])
        .output()
        .unwrap();
    assert!(
        cout.status.success(),
        "pcc clearance failed: {}",
        String::from_utf8_lossy(&cout.stderr)
    );
    let cj: Value = serde_json::from_slice(&cout.stdout).unwrap();
    assert!(cj["violation_count"].as_u64().unwrap() >= 1);
    assert!(clr_csv.is_file() && clr_dxf.is_file());
    assert!(pcc_core::receipt_path_for_export(&clr_dxf).is_file());

    let tif_out = dir.join("chm.tif");
    let rout = Command::new(pcc_bin())
        .args([
            "raster",
            &raw_laz.to_string_lossy(),
            "--out",
            &tif_out.to_string_lossy(),
            "--product",
            "chm",
            "--cell-size",
            "0.5",
        ])
        .output()
        .unwrap();
    assert!(
        rout.status.success(),
        "pcc raster failed: {}",
        String::from_utf8_lossy(&rout.stderr)
    );
    let rj: Value = serde_json::from_slice(&rout.stdout).unwrap();
    assert_eq!(rj["product"], "chm");
    assert!(tif_out.is_file());
    assert!(tif_out.with_extension("tfw").is_file());
    assert!(pcc_core::receipt_path_for_export(&tif_out).is_file());

    let mcp_tif = dir.join("dsm_mcp.tif");
    let resps = call_mcp(&[
        json!({
            "jsonrpc":"2.0","id":1,"method":"tools/call",
            "params":{
                "name":"pcc_clearance",
                "arguments":{
                    "path": raw_laz.to_string_lossy(),
                    "alignment": cl_xml.to_string_lossy(),
                    "mode": "vertical",
                    "threshold": 6.0
                }
            }
        }),
        json!({
            "jsonrpc":"2.0","id":2,"method":"tools/call",
            "params":{
                "name":"pcc_export_raster",
                "arguments":{
                    "path": raw_laz.to_string_lossy(),
                    "out": mcp_tif.to_string_lossy(),
                    "product": "hillshade",
                    "cell_size": 0.5
                }
            }
        }),
    ]);
    assert_ne!(resps[0]["result"]["isError"], true, "{}", resps[0]);
    assert_ne!(resps[1]["result"]["isError"], true, "{}", resps[1]);
    assert!(mcp_tif.is_file() && mcp_tif.with_extension("tfw").is_file());

    let _ = std::fs::remove_dir_all(&dir);
}
