use pcc_core::{audit_scan, DxfDocument, LoadStreamEvent, PointCloud, QaQueue, Receipt};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::mpsc;
use std::time::Instant;

const CDA_3DEP_LAZ: &str =
    "/home/jim/Projects/northidaholabs/infrastructure/runs/idaho-3dep/cda-road-crop-500x200.laz";
const BOREAS_MLS_LAZ: &str =
    "/home/jim/Projects/northidaholabs/infrastructure/runs/boreas/boreas-2021-04-08-12-44-corridor-200m.laz";

fn assert_all_finite_f64(vals: &[f64], label: &str) {
    for (i, &v) in vals.iter().enumerate() {
        assert!(v.is_finite(), "{}[{}] is not finite: {}", label, i, v);
    }
}

fn assert_all_finite_f32(vals: &[f32], label: &str) {
    for (i, &v) in vals.iter().enumerate() {
        assert!(v.is_finite(), "{}[{}] is not finite: {}", label, i, v);
    }
}

fn run_real_laz_e2e_checks(
    label: &str,
    path: &Path,
    min_expected_density_sqm: f64,
    expect_projected_origin: bool,
) -> PointCloud {
    let t0 = Instant::now();
    let cancel = AtomicBool::new(false);
    let cloud = PointCloud::from_las_path_cancellable(path, &cancel)
        .unwrap_or_else(|e| panic!("[{}] failed to load {}: {}", label, path.display(), e));
    let load_ms = t0.elapsed().as_millis();

    assert!(
        !cloud.points.is_empty(),
        "[{}] expected non-zero points",
        label
    );
    assert!(
        !cloud.is_demo,
        "[{}] real .laz must not be flagged demo",
        label
    );
    assert_eq!(cloud.source_path.as_deref(), Some(path));

    let sha = cloud
        .input_sha256
        .as_deref()
        .expect("real .laz load must populate input_sha256");
    assert_eq!(sha.len(), 64, "[{}] expected 64-char hex SHA-256", label);
    assert!(
        sha.chars().all(|c| c.is_ascii_hexdigit()),
        "[{}] invalid SHA-256 characters",
        label
    );

    // World & local bounds must be finite and ordered, with State Plane / UTM f64 precision preserved.
    let origin = cloud.origin_world.to_array();
    assert_all_finite_f64(&origin, "origin_world");
    assert_all_finite_f64(&cloud.bounds.min_world, "min_world");
    assert_all_finite_f64(&cloud.bounds.max_world, "max_world");
    assert_all_finite_f32(&cloud.bounds.min_local, "min_local");
    assert_all_finite_f32(&cloud.bounds.max_local, "max_local");

    for (axis, &orig) in origin.iter().enumerate() {
        assert!(
            cloud.bounds.min_world[axis] <= cloud.bounds.max_world[axis],
            "[{}] min_world[{}] > max_world[{}]",
            label,
            axis,
            axis
        );
        assert!(
            cloud.bounds.min_local[axis] <= cloud.bounds.max_local[axis],
            "[{}] min_local[{}] > max_local[{}]",
            label,
            axis,
            axis
        );
        let reconstructed_min = orig + cloud.bounds.min_local[axis] as f64;
        let reconstructed_max = orig + cloud.bounds.max_local[axis] as f64;
        assert!(
            (reconstructed_min - cloud.bounds.min_world[axis]).abs() < 1e-2,
            "[{}] world/local min mismatch on axis {}: {} vs {}",
            label,
            axis,
            reconstructed_min,
            cloud.bounds.min_world[axis]
        );
        assert!(
            (reconstructed_max - cloud.bounds.max_world[axis]).abs() < 1e-2,
            "[{}] world/local max mismatch on axis {}: {} vs {}",
            label,
            axis,
            reconstructed_max,
            cloud.bounds.max_world[axis]
        );
    }
    if expect_projected_origin {
        assert!(
            origin[0].abs() > 1_000.0 || origin[1].abs() > 1_000.0,
            "[{}] expected projected State Plane / UTM world origin, got {:?}",
            label,
            origin
        );
    }

    // Deterministic quality audit.
    let t_audit = Instant::now();
    let audit = audit_scan(&cloud);
    let audit_ms = t_audit.elapsed().as_millis();
    assert_eq!(audit.point_count, cloud.points.len());
    assert!(audit.occupied_cells_1u > 0);
    assert!(
        audit.mean_density_per_sq_m.is_finite()
            && audit.mean_density_per_sq_m >= min_expected_density_sqm,
        "[{}] unexpected mean_density_per_sq_m: {}",
        label,
        audit.mean_density_per_sq_m
    );
    assert!(
        audit.p10_density_per_sq_m.is_finite() && audit.p10_density_per_sq_m > 0.0,
        "[{}] unexpected p10_density_per_sq_m: {}",
        label,
        audit.p10_density_per_sq_m
    );

    // R12 DXF export + round-trip re-parse preserving sub-millimeter f64 world coordinates.
    let o = cloud.origin_world;
    let expected_verts = vec![
        [o.x + 12.3456, o.y - 7.8901, o.z + 0.4321],
        [o.x + 25.6789, o.y + 3.2104, o.z - 0.1234],
        [o.x + 41.0005, o.y + 11.5555, o.z + 1.0008],
    ];
    let expected_pt = [o.x - 4.3219, o.y + 8.7654, o.z + 2.1112];

    let mut dxf_doc = DxfDocument::default();
    dxf_doc
        .add_polyline("CORRIDOR_CL", expected_verts.clone(), false)
        .expect("add_polyline");
    dxf_doc.add_point("POLE", expected_pt).expect("add_point");

    let unique = format!(
        "pcc_real_e2e_{}_{}",
        label.replace(|c: char| !c.is_ascii_alphanumeric(), "_"),
        std::process::id()
    );
    let dxf_path = std::env::temp_dir().join(format!("{}.dxf", unique));
    let receipt_path = std::env::temp_dir().join(format!("{}.receipt.json", unique));

    dxf_doc.write_dxf(&dxf_path).expect("write_dxf");
    let parsed = DxfDocument::from_dxf_path(&dxf_path).expect("from_dxf_path");
    assert_eq!(parsed.polylines.len(), 1);
    assert_eq!(parsed.polylines[0].layer, "CORRIDOR_CL");
    assert_eq!(parsed.polylines[0].vertices.len(), expected_verts.len());
    for (got, exp) in parsed.polylines[0].vertices.iter().zip(&expected_verts) {
        for axis in 0..3 {
            assert!(
                (got[axis] - exp[axis]).abs() < 1e-4,
                "[{}] DXF polyline f64 drift on axis {}: got={}, exp={}",
                label,
                axis,
                got[axis],
                exp[axis]
            );
        }
    }
    assert_eq!(parsed.points.len(), 1);
    assert_eq!(parsed.points[0].layer, "POLE");
    for (axis, (&got, &exp)) in parsed.points[0]
        .pos
        .iter()
        .zip(expected_pt.iter())
        .enumerate()
    {
        assert!(
            (got - exp).abs() < 1e-4,
            "[{}] DXF point f64 drift on axis {}: got={}, exp={}",
            label,
            axis,
            got,
            exp
        );
    }

    // Cryptographic receipt write + verify against the real .laz SHA-256.
    let qa = QaQueue::default();
    let written_receipt = Receipt::build_and_write_with_model(
        &cloud,
        &dxf_path,
        &qa,
        &receipt_path,
        "real-laz-e2e-v1",
    )
    .expect("build_and_write_with_model");
    let verified = Receipt::verify_file(&receipt_path).expect("verify_file");
    assert_eq!(verified.input_sha256.as_deref(), Some(sha));
    assert_eq!(verified.output_sha256, written_receipt.output_sha256);
    assert_eq!(verified.output_sha256.len(), 64);
    assert_eq!(verified.model_version, "real-laz-e2e-v1");
    assert_eq!(verified.origin_world, origin);

    let _ = std::fs::remove_file(&dxf_path);
    let _ = std::fs::remove_file(&receipt_path);

    eprintln!(
        "[real_laz_e2e:{}] pts={} load_ms={} audit_ms={} mean={:.2} pts/m2 p10={:.2} pts/m2 crs='{}' ({}) sha256={}..",
        label,
        cloud.points.len(),
        load_ms,
        audit_ms,
        audit.mean_density_per_sq_m,
        audit.p10_density_per_sq_m,
        audit.crs_label,
        audit.crs_units,
        &sha[..12]
    );

    cloud
}

#[test]
fn real_cda_3dep_laz_streaming_audit_dxf_and_receipt_e2e() {
    let path = Path::new(CDA_3DEP_LAZ);
    if !path.is_file() {
        eprintln!("[skip] CdA 3DEP fixture not present at {}", path.display());
        return;
    }

    let cloud = run_real_laz_e2e_checks("cda_3dep", path, 1.0, true);

    // Also exercise progressive streaming load on the real 18 MB 3DEP .laz.
    let t_stream = Instant::now();
    let cancel = AtomicBool::new(false);
    let (tx, rx) = mpsc::channel();
    PointCloud::stream_from_las_path(path, &cancel, &tx);
    drop(tx);

    let mut saw_header = false;
    let mut chunk_count = 0usize;
    let mut streamed_pts = 0usize;
    let mut finished_sha = None;

    for ev in rx {
        match ev {
            LoadStreamEvent::Header {
                expected_points,
                origin_world,
                ..
            } => {
                saw_header = true;
                assert!(expected_points > 0);
                assert_all_finite_f64(&origin_world.to_array(), "stream.origin_world");
            }
            LoadStreamEvent::Chunk { points, .. } => {
                chunk_count += 1;
                streamed_pts += points.len();
            }
            LoadStreamEvent::Finished {
                input_sha256,
                bounds,
                ..
            } => {
                assert_all_finite_f64(&bounds.min_world, "stream.min_world");
                assert_all_finite_f64(&bounds.max_world, "stream.max_world");
                finished_sha = Some(input_sha256);
            }
            LoadStreamEvent::Error(e) => panic!("streaming load failed: {}", e),
        }
    }

    assert!(saw_header, "streaming load must emit Header");
    assert!(chunk_count > 0, "streaming load must emit >= 1 Chunk");
    assert_eq!(streamed_pts, cloud.points.len());
    assert_eq!(finished_sha, cloud.input_sha256);
    eprintln!(
        "[real_laz_e2e:cda_3dep_stream] chunks={} pts={} stream_ms={}",
        chunk_count,
        streamed_pts,
        t_stream.elapsed().as_millis()
    );
}

#[test]
fn real_boreas_mls_laz_audit_dxf_and_receipt_e2e() {
    let path = Path::new(BOREAS_MLS_LAZ);
    if !path.is_file() {
        eprintln!(
            "[skip] Boreas MLS fixture not present at {}",
            path.display()
        );
        return;
    }

    let _cloud = run_real_laz_e2e_checks("boreas_mls", path, 50.0, false);
}

#[test]
fn real_env_override_laz_e2e() {
    let Ok(raw) = std::env::var("PCC_REAL_LAZ") else {
        eprintln!("[skip] PCC_REAL_LAZ env var not set");
        return;
    };
    let path = PathBuf::from(raw.trim());
    if !path.is_file() {
        eprintln!("[skip] PCC_REAL_LAZ path not found: {}", path.display());
        return;
    }
    let _cloud = run_real_laz_e2e_checks("env_override", &path, 0.1, false);
}
