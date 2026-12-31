use pcc_core::PointCloud;
use std::io::{BufWriter, Write};
use std::time::Instant;

/// Synthetic 10M-line ASCII load. Ignored in normal CI because it writes a large
/// temporary file and is meant for local performance checks.
#[test]
#[ignore]
fn ascii_10m_line_synthetic_perf() {
    let path = std::env::temp_dir().join(format!("pcc_ascii_10m_{}.xyz", std::process::id()));
    {
        let file = std::fs::File::create(&path).expect("create 10m xyz");
        let mut writer = BufWriter::with_capacity(1024 * 1024, file);
        for i in 0..10_000_000u32 {
            let x = 500_000.0 + (i % 1000) as f64 * 0.1;
            let y = 4_800_000.0 + (i / 1000) as f64 * 0.1;
            let z = 650.0 + (i % 50) as f64 * 0.01;
            writeln!(writer, "{x:.3} {y:.3} {z:.3}").expect("write point");
        }
        writer.flush().expect("flush 10m xyz");
    }
    let started = Instant::now();
    let cloud = PointCloud::from_las_path(&path).expect("load 10m xyz");
    let elapsed = started.elapsed();
    assert_eq!(cloud.points.len(), 10_000_000);
    eprintln!(
        "ascii_10m_line_synthetic_perf: loaded {} points in {:.2}s",
        cloud.points.len(),
        elapsed.as_secs_f64()
    );
    let _ = std::fs::remove_file(&path);
}
