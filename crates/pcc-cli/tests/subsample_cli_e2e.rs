use std::path::PathBuf;
use std::process::Command;

fn pcc_bin() -> &'static str {
    env!("CARGO_BIN_EXE_pcc")
}

fn write_fixture(path: &PathBuf) {
    let mut builder = las::Builder::from((1, 4));
    let mut fmt = las::point::Format::new(3).unwrap();
    fmt.is_compressed = false;
    builder.point_format = fmt;
    builder.transforms = las::Vector {
        x: las::Transform {
            scale: 0.001,
            offset: 0.0,
        },
        y: las::Transform {
            scale: 0.001,
            offset: 0.0,
        },
        z: las::Transform {
            scale: 0.001,
            offset: 0.0,
        },
    };
    let header = builder.into_header().unwrap();
    let mut writer = las::Writer::from_path(path, header).unwrap();
    for i in 0..80u32 {
        writer
            .write_point(las::Point {
                x: (i % 10) as f64 * 0.2,
                y: (i / 10) as f64 * 0.2,
                z: 2.0,
                intensity: 400 + i as u16,
                classification: las::point::Classification::new(2).unwrap(),
                gps_time: Some(20.0 + i as f64),
                color: Some(las::Color {
                    red: 100,
                    green: 110,
                    blue: 120,
                }),
                ..Default::default()
            })
            .unwrap();
    }
    writer.close().unwrap();
}

#[test]
fn pcc_subsample_cli_writes_new_cloud_and_leaves_source_bytes() {
    let dir = std::env::temp_dir().join(format!("pcc_subsample_cli_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let src = dir.join("src.las");
    let out = dir.join("out.laz");
    write_fixture(&src);
    let before = std::fs::read(&src).unwrap();

    let output = Command::new(pcc_bin())
        .args([
            "subsample",
            src.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--method",
            "voxel",
            "--voxel-size",
            "0.4",
        ])
        .output()
        .expect("run pcc subsample");
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("\"ok\": true"));
    assert!(stdout.contains("\"source_unchanged\": true"));
    assert_eq!(std::fs::read(&src).unwrap(), before);
    assert!(out.is_file());

    let mut reader = las::Reader::from_path(&out).unwrap();
    let pts: Vec<_> = reader.points().map(|p| p.unwrap()).collect();
    assert!(!pts.is_empty());
    assert!(pts.len() < 80);
    assert!(pts.iter().all(|p| p.gps_time.unwrap_or(0.0) >= 20.0));
    assert!(pts.iter().all(|p| u8::from(p.classification) == 2));

    let _ = std::fs::remove_dir_all(&dir);
}
