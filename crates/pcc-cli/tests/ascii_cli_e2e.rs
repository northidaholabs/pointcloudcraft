use serde_json::Value;
use std::path::PathBuf;
use std::process::Command;

fn pcc_bin() -> &'static str {
    env!("CARGO_BIN_EXE_pcc")
}

fn write_xyz_fixture() -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "pcc_cli_ascii_{}_{}.xyz",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    std::fs::write(
        &path,
        "X Y Z Intensity Classification\n500000.0 4800000.0 650.0 10 2\n500010.0 4800004.0 651.0 20 2\n500020.0 4800008.0 652.0 30 11\n",
    )
    .expect("write xyz");
    path
}

#[test]
fn pcc_inspect_and_audit_succeed_on_ascii_xyz() {
    let path = write_xyz_fixture();
    let path_str = path.to_string_lossy().to_string();

    let inspect_out = Command::new(pcc_bin())
        .args(["inspect", &path_str])
        .output()
        .expect("run pcc inspect on xyz");
    assert!(
        inspect_out.status.success(),
        "pcc inspect failed: {}",
        String::from_utf8_lossy(&inspect_out.stderr)
    );
    let inspect_json: Value =
        serde_json::from_slice(&inspect_out.stdout).expect("parse inspect json");
    assert_eq!(inspect_json["point_count"].as_u64(), Some(3));

    let audit_out = Command::new(pcc_bin())
        .args(["audit", &path_str])
        .output()
        .expect("run pcc audit on xyz");
    assert!(
        audit_out.status.success(),
        "pcc audit failed: {}",
        String::from_utf8_lossy(&audit_out.stderr)
    );

    let _ = std::fs::remove_file(&path);
}
