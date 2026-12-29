use e57::{E57Writer, Quaternion, Record, RecordValue, Transform, Translation};
use serde_json::Value;
use std::path::PathBuf;
use std::process::Command;

fn pcc_bin() -> &'static str {
    env!("CARGO_BIN_EXE_pcc")
}

fn write_synthetic_e57_fixture() -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "pcc_cli_e2e_{}_{}.e57",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    let mut writer = E57Writer::from_file(&path, "cli-e2e-root").expect("create e57 writer");

    // Scan 1: 5x5 grid with RGB (u8) + intensity (u16), identity pose
    let proto = vec![
        Record::CARTESIAN_X_F64,
        Record::CARTESIAN_Y_F64,
        Record::CARTESIAN_Z_F64,
        Record::COLOR_RED_U8,
        Record::COLOR_GREEN_U8,
        Record::COLOR_BLUE_U8,
        Record::INTENSITY_U16,
    ];
    let mut pc1 = writer
        .add_pointcloud("cli-e2e-scan-1", proto.clone())
        .expect("add scan 1");
    pc1.set_name(Some("station_1".into()));
    for ix in 0..5 {
        for iy in 0..5 {
            pc1.add_point(vec![
                RecordValue::Double(ix as f64 * 0.25),
                RecordValue::Double(iy as f64 * 0.25),
                RecordValue::Double((ix + iy) as f64 * 0.05),
                RecordValue::Integer((ix * 50) as i64),
                RecordValue::Integer((iy * 50) as i64),
                RecordValue::Integer(180),
                RecordValue::Integer((ix * 10_000 + iy * 2_000) as i64),
            ])
            .expect("add point scan 1");
        }
    }
    pc1.finalize().expect("finalize scan 1");

    // Scan 2: 5x5 grid rotated 90 deg around Z and shifted by +2.0m X
    let mut pc2 = writer
        .add_pointcloud("cli-e2e-scan-2", proto)
        .expect("add scan 2");
    pc2.set_name(Some("station_2".into()));
    let half = std::f64::consts::FRAC_1_SQRT_2;
    pc2.set_transform(Some(Transform {
        rotation: Quaternion {
            w: half,
            x: 0.0,
            y: 0.0,
            z: half,
        },
        translation: Translation {
            x: 2.0,
            y: 0.0,
            z: 0.0,
        },
    }));
    for ix in 0..5 {
        for iy in 0..5 {
            pc2.add_point(vec![
                RecordValue::Double(ix as f64 * 0.25),
                RecordValue::Double(iy as f64 * 0.25),
                RecordValue::Double(0.1),
                RecordValue::Integer(200),
                RecordValue::Integer(100),
                RecordValue::Integer(50),
                RecordValue::Integer(32_768),
            ])
            .expect("add point scan 2");
        }
    }
    pc2.finalize().expect("finalize scan 2");
    writer.finalize().expect("finalize e57");
    path
}

#[test]
fn pcc_inspect_and_audit_succeed_on_generated_e57() {
    let path = write_synthetic_e57_fixture();
    let path_str = path.to_string_lossy().to_string();

    let inspect_out = Command::new(pcc_bin())
        .args(["inspect", &path_str])
        .output()
        .expect("run pcc inspect on e57");
    assert!(
        inspect_out.status.success(),
        "pcc inspect failed: {}",
        String::from_utf8_lossy(&inspect_out.stderr)
    );
    let inspect_json: Value =
        serde_json::from_slice(&inspect_out.stdout).expect("parse inspect json");
    assert_eq!(inspect_json["point_count"].as_u64(), Some(50));
    assert_eq!(inspect_json["crs"]["units"].as_str(), Some("m"));
    let min_w = inspect_json["bounds"]["min_world"]
        .as_array()
        .expect("min_world array");
    let max_w = inspect_json["bounds"]["max_world"]
        .as_array()
        .expect("max_world array");
    // Scan 2 rotates (0..1, 0..1) +90 deg Z -> (-1..0, 0..1), shifted +2 X -> (1..2, 0..1).
    assert!(min_w[0].as_f64().expect("min x") <= 0.01);
    assert!(max_w[0].as_f64().expect("max x") >= 1.99);

    let audit_out = Command::new(pcc_bin())
        .args(["audit", &path_str])
        .output()
        .expect("run pcc audit on e57");
    assert!(
        audit_out.status.success(),
        "pcc audit failed: {}",
        String::from_utf8_lossy(&audit_out.stderr)
    );
    let audit_json: Value = serde_json::from_slice(&audit_out.stdout).expect("parse audit json");
    assert_eq!(audit_json["point_count"].as_u64(), Some(50));
    assert_eq!(audit_json["crs_units"].as_str(), Some("m"));
    assert!(audit_json["crs_warning"].is_null());
    assert!(audit_json["mean_density_per_sq_m"].as_f64().unwrap_or(0.0) > 0.0);

    std::fs::remove_file(&path).ok();
}
