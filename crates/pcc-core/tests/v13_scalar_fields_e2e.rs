//! Integration & round-trip tests for v1.3 PR 2a lossless 10-variant `ScalarField` engine.

use glam::DVec3;
use pcc_core::{
    apply_scalar_op, attach_diff_scalar_field, bake_scalar_rgb, compute_cloud_diff,
    export_cloud_ascii_with_scalars, export_cloud_las_laz_with_scalars,
    export_cloud_ply_with_scalars, extract_las_scalar_fields, is_valid_at,
    load_ascii_scalar_fields, load_ascii_scalar_fields_with_mapping, merge_clouds,
    parse_las_extra_bytes_vlr, split_cloud, subsample_point_cloud, subset_cloud, AsciiColumnRole,
    AsciiDelimiter, AsciiMapping, CloudBounds, CloudPointGpu, CrsInfo, DiffMode, DiffParams,
    MergeOptions, PointCloud, ScalarColormap, ScalarExportOptions, ScalarField, ScalarOp,
    ScalarValues, SubsampleMethod, SCALAR_NODATA_U32,
};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("pcc_sf_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn eb_record(
    len_if_opaque: u16,
    data_type: u8,
    options: u8,
    name: &str,
    scale: Option<f64>,
    offset: Option<f64>,
) -> Vec<u8> {
    let mut rec = vec![0u8; 192];
    rec[2] = data_type;
    let mut o = if data_type == 0 {
        // ASPRS LAS 1.4 R15 Table 25: undocumented `data_type == 0` stores byte length in `options`.
        len_if_opaque as u8
    } else {
        options
    };
    if scale.is_some() {
        o |= 0x08;
    }
    if offset.is_some() {
        o |= 0x10;
    }
    rec[3] = o;
    let nb = name.as_bytes();
    rec[4..4 + nb.len().min(32)].copy_from_slice(&nb[..nb.len().min(32)]);
    if let Some(sc) = scale {
        rec[112..120].copy_from_slice(&sc.to_le_bytes());
    }
    if let Some(of) = offset {
        rec[136..144].copy_from_slice(&of.to_le_bytes());
    }
    rec
}

fn simple_cloud(name: &str, xs: &[f32]) -> PointCloud {
    let pts: Vec<CloudPointGpu> = xs
        .iter()
        .map(|&x| CloudPointGpu::new([x, 0.0, 0.0], 0.5, [100, 120, 140, 255], 1))
        .collect();
    let max_x = xs.iter().copied().fold(0.0f32, f32::max);
    let min_x = xs.iter().copied().fold(0.0f32, f32::min);
    PointCloud {
        id: pcc_core::next_cloud_id(),
        source_path: None,
        input_sha256: None,
        name: name.into(),
        is_demo: false,
        origin_world: DVec3::new(1000.0, 2000.0, 50.0),
        bounds: CloudBounds {
            min_world: [1000.0 + min_x as f64, 2000.0, 50.0],
            max_world: [1000.0 + max_x as f64, 2000.0, 50.0],
            min_local: [min_x, 0.0, 0.0],
            max_local: [max_x, 0.0, 0.0],
        },
        crs: CrsInfo {
            label: "EPSG:26911".into(),
            units: "m".into(),
            wkt: None,
        },
        has_rgb: true,
        has_classifications: false,
        points: Arc::new(pts),
        registration: None,
        scalar_fields: BTreeMap::new(),
        active_scalar_field: None,
        opaque_extra_bytes: None,
        las_roundtrip: None,
    }
}

#[test]
fn las_uint8_and_opaque_data_type_0_roundtrip_byte_identical() {
    let dir = tmp_dir("u8_opaque");
    let src = dir.join("src.las");
    let dst = dir.join("dst.las");

    let mut builder = las::Builder::from((1, 4));
    let mut pf = las::point::Format::new(7).unwrap();
    pf.extra_bytes = 4; // 3 opaque + 1 uint8
    builder.point_format = pf;
    builder.transforms = las::Vector {
        x: las::Transform {
            scale: 0.001,
            offset: 1000.0,
        },
        y: las::Transform {
            scale: 0.001,
            offset: 2000.0,
        },
        z: las::Transform {
            scale: 0.001,
            offset: 50.0,
        },
    };
    let mut vlr_data = Vec::new();
    vlr_data.extend_from_slice(&eb_record(3, 0, 0, "vendor_blob", None, None));
    vlr_data.extend_from_slice(&eb_record(0, 1, 0, "flag_u8", None, None));
    builder.vlrs.push(las::Vlr {
        user_id: "LASF_Spec".into(),
        record_id: 4,
        description: "Extra Bytes".into(),
        data: vlr_data.clone(),
    });
    let mut writer = las::Writer::from_path(&src, builder.into_header().unwrap()).unwrap();
    let expected_extra = vec![vec![0xDE, 0xAD, 0xBE, 7], vec![0xCA, 0xFE, 0xBA, 250]];
    for (i, eb) in expected_extra.iter().enumerate() {
        writer
            .write_point(las::Point {
                x: 1000.0 + i as f64,
                y: 2000.0,
                z: 50.0,
                color: Some(las::Color::new(1000, 2000, 3000)),
                gps_time: Some(0.0),
                extra_bytes: eb.clone(),
                ..Default::default()
            })
            .unwrap();
    }
    writer.close().unwrap();

    let cloud = PointCloud::from_las_path(&src).unwrap();
    assert_eq!(
        cloud.opaque_extra_bytes.as_ref().unwrap().bytes_per_point,
        3
    );
    assert!(matches!(
        cloud.scalar_fields.get("flag_u8").unwrap().values,
        ScalarValues::U8(_)
    ));

    export_cloud_las_laz_with_scalars(
        &cloud,
        &dst,
        u32::MAX,
        None,
        &ScalarExportOptions::default(),
    )
    .unwrap();

    let mut reader = las::Reader::from_path(&dst).unwrap();
    let out_descs = parse_las_extra_bytes_vlr(reader.header());
    assert_eq!(out_descs.len(), 2);
    assert_eq!(out_descs[0].data_type, 0);
    assert_eq!(out_descs[0].raw_record, vlr_data[0..192]);
    assert_eq!(out_descs[1].data_type, 1);
    assert_eq!(out_descs[1].name, "flag_u8");
    let got_extra: Vec<Vec<u8>> = reader.points().map(|p| p.unwrap().extra_bytes).collect();
    assert_eq!(got_extra, expected_extra);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn u16_depth_scale_mismatch_fails_closed_then_reconciles_to_f64() {
    let mut a = simple_cloud("a", &[0.0, 1.0]);
    let mut b = simple_cloud("b", &[2.0, 3.0]);
    a.scalar_fields.insert(
        "depth".into(),
        ScalarField::new(
            "depth",
            ScalarValues::U16(Arc::new(vec![100, 200])),
            None,
            Some(0.01),
            Some(0.0),
            Some("m".into()),
        )
        .unwrap(),
    );
    b.scalar_fields.insert(
        "depth".into(),
        ScalarField::new(
            "depth",
            ScalarValues::U16(Arc::new(vec![1500, 2500])),
            None,
            Some(0.001),
            Some(0.0),
            Some("m".into()),
        )
        .unwrap(),
    );

    let err = merge_clouds(&[&a, &b], MergeOptions::default()).unwrap_err();
    assert!(
        err.to_string().contains("allow-lossy-scalar-widen"),
        "{err}"
    );

    let (merged, rep) = merge_clouds(
        &[&a, &b],
        MergeOptions {
            name: "m".into(),
            allow_coarse_origin: false,
            allow_mixed_crs: false,
            allow_lossy_scalar_widen: true,
        },
    )
    .unwrap();
    assert!(rep
        .warnings
        .iter()
        .any(|w| w.starts_with("scalar_scale_reconciled_to_f64:")));
    let df = merged.scalar_fields.get("depth").unwrap();
    assert!(matches!(df.values, ScalarValues::F64(_)));
    let vals: Vec<f64> = (0..4).map(|i| df.physical_value(i).unwrap()).collect();
    assert!((vals[0] - 1.0).abs() < 1e-12);
    assert!((vals[1] - 2.0).abs() < 1e-12);
    assert!((vals[2] - 1.5).abs() < 1e-12);
    assert!((vals[3] - 2.5).abs() < 1e-12);
}

#[test]
fn lossless_u64_partial_merge_and_collision_roundtrip_las_ply_ascii() {
    let dir = tmp_dir("u64_rt");
    let big = (1u64 << 60) + 1;
    let mut a = simple_cloud("a", &[0.0, 1.0]);
    let b = simple_cloud("b", &[2.0]);

    for (tag, second_val, expect_companion) in
        [("nodata", big + 5, false), ("collide", u64::MAX, true)]
    {
        a.scalar_fields.insert(
            "id".into(),
            ScalarField::new(
                "id",
                ScalarValues::U64(Arc::new(vec![big, second_val])),
                None,
                None,
                None,
                None,
            )
            .unwrap(),
        );
        let (merged, rep) = merge_clouds(&[&a, &b], MergeOptions::default()).unwrap();
        assert!(rep
            .warnings
            .iter()
            .any(|w| w.starts_with("partial_scalar_field_masked:")));
        let mf = merged.scalar_fields.get("id").unwrap();
        assert!(matches!(mf.values, ScalarValues::U64(_)));
        assert_eq!(mf.valid_count, 2);

        // LAS 1.4 round-trip (no_data_bit or companion id_valid on u64::MAX collision)
        let las_p = dir.join(format!("{tag}.las"));
        export_cloud_las_laz_with_scalars(
            &merged,
            &las_p,
            u32::MAX,
            None,
            &ScalarExportOptions::default(),
        )
        .unwrap();
        let re_las = PointCloud::from_las_path(&las_p).unwrap();
        let rlas_f = re_las.scalar_fields.get("id").unwrap();
        let ScalarValues::U64(ref vals) = rlas_f.values else {
            panic!("expected U64 after LAS roundtrip");
        };
        assert_eq!(vals[0], big);
        assert_eq!(vals[1], second_val);
        assert!(is_valid_at(
            rlas_f.valid_mask.as_deref().map(Vec::as_slice),
            0
        ));
        assert!(is_valid_at(
            rlas_f.valid_mask.as_deref().map(Vec::as_slice),
            1
        ));
        assert!(!is_valid_at(
            rlas_f.valid_mask.as_deref().map(Vec::as_slice),
            2
        ));
        assert_eq!(rlas_f.valid_count, 2);
        let reader = las::Reader::from_path(&las_p).unwrap();
        let descs = parse_las_extra_bytes_vlr(reader.header());
        assert_eq!(
            descs.iter().any(|d| d.name == "id_valid"),
            expect_companion,
            "tag={tag}"
        );

        // PLY round-trip (companion id_valid)
        let ply_p = dir.join(format!("{tag}.ply"));
        export_cloud_ply_with_scalars(&merged, &ply_p, &ScalarExportOptions::default()).unwrap();
        let re_ply = PointCloud::from_las_path(&ply_p).unwrap();
        let rply_f = re_ply.scalar_fields.get("id").unwrap();
        let ScalarValues::U64(ref pvals) = rply_f.values else {
            panic!("expected U64 after PLY roundtrip");
        };
        assert_eq!(pvals[0], big);
        assert_eq!(pvals[1], second_val);
        assert_eq!(rply_f.valid_count, 2);
        assert!(!is_valid_at(
            rply_f.valid_mask.as_deref().map(Vec::as_slice),
            2
        ));

        // ASCII round-trip (companion id_valid)
        let asc_p = dir.join(format!("{tag}.txt"));
        export_cloud_ascii_with_scalars(&merged, &asc_p, &ScalarExportOptions::default()).unwrap();
        let asc_fields = load_ascii_scalar_fields(&asc_p, true).unwrap();
        let rasc_f = asc_fields.get("id").unwrap();
        let ScalarValues::U64(ref avals) = rasc_f.values else {
            panic!("expected U64 after ASCII roundtrip");
        };
        assert_eq!(avals[0], big);
        assert_eq!(avals[1], second_val);
        assert_eq!(rasc_f.valid_count, 2);
        assert!(!is_valid_at(
            rasc_f.valid_mask.as_deref().map(Vec::as_slice),
            2
        ));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn f64_bit_exact_stats_nodata_aux_u32_and_name_limit() {
    let dir = tmp_dir("f64_ops");
    let mut c = simple_cloud("c", &[0.0, 1.0, 2.0]);
    let exact = 1_234_567_890.123_456_f64;
    c.scalar_fields.insert(
        "gps_exact".into(),
        ScalarField::new(
            "gps_exact",
            ScalarValues::F64(Arc::new(vec![exact, f64::NAN, exact + 0.5])),
            None,
            None,
            None,
            Some("s".into()),
        )
        .unwrap(),
    );
    let sf = c.scalar_fields.get("gps_exact").unwrap();
    assert_eq!(sf.valid_count, 2);
    assert!((sf.min - exact).abs() < 1e-12);
    assert!((sf.max - (exact + 0.5)).abs() < 1e-12);
    let hist = sf.histogram(4);
    assert_eq!(hist.invalid_count, 1);
    assert_eq!(hist.counts.iter().sum::<usize>(), 2);
    let aux = sf.encode_aux_u32();
    assert_eq!(aux[1], SCALAR_NODATA_U32);
    assert_ne!(aux[0], SCALAR_NODATA_U32);

    let las_p = dir.join("f64.las");
    export_cloud_las_laz_with_scalars(&c, &las_p, u32::MAX, None, &ScalarExportOptions::default())
        .unwrap();
    let re = PointCloud::from_las_path(&las_p).unwrap();
    let ScalarValues::F64(ref vals) = re.scalar_fields.get("gps_exact").unwrap().values else {
        panic!("expected F64");
    };
    assert_eq!(vals[0].to_bits(), exact.to_bits());
    assert_eq!(vals[2].to_bits(), (exact + 0.5).to_bits());
    assert!(vals[1].is_nan());

    // 32-byte LAS Extra Bytes name limit rejected fail-closed
    c.scalar_fields.insert(
        "a_very_long_scalar_field_name_over_32_bytes".into(),
        ScalarField::new(
            "a_very_long_scalar_field_name_over_32_bytes",
            ScalarValues::U8(Arc::new(vec![1, 2, 3])),
            None,
            None,
            None,
            None,
        )
        .unwrap(),
    );
    let err = export_cloud_las_laz_with_scalars(
        &c,
        &dir.join("bad.las"),
        u32::MAX,
        None,
        &ScalarExportOptions::default(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("32-byte"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn widening_slicing_subsample_scalar_op_diff_and_bake_rgb() {
    let mut a = simple_cloud("a", &[0.0, 1.0]);
    let mut b = simple_cloud("b", &[2.0, 3.0]);
    a.scalar_fields.insert(
        "w".into(),
        ScalarField::new(
            "w",
            ScalarValues::U8(Arc::new(vec![10, 20])),
            None,
            None,
            None,
            None,
        )
        .unwrap(),
    );
    b.scalar_fields.insert(
        "w".into(),
        ScalarField::new(
            "w",
            ScalarValues::U16(Arc::new(vec![300, 400])),
            None,
            None,
            None,
            None,
        )
        .unwrap(),
    );
    let (widened, _) = merge_clouds(&[&a, &b], MergeOptions::default()).unwrap();
    assert!(matches!(
        widened.scalar_fields.get("w").unwrap().values,
        ScalarValues::U16(_)
    ));

    // Incompatible U8 + F32 rejected without opt-in
    let mut c_flt = simple_cloud("f", &[4.0]);
    c_flt.scalar_fields.insert(
        "w".into(),
        ScalarField::new(
            "w",
            ScalarValues::F32(Arc::new(vec![1.5])),
            None,
            None,
            None,
            None,
        )
        .unwrap(),
    );
    assert!(merge_clouds(&[&a, &c_flt], MergeOptions::default()).is_err());

    // ScalarOp
    let scaled = apply_scalar_op(&widened, "w", ScalarOp::Scale(2.0), "w2").unwrap();
    assert_eq!(scaled.physical_value(2), Some(600.0));

    // Subset, split, subsample preserve length 1:1
    let sub = subset_cloud(&widened, &[true, false, true, false], "sub").unwrap();
    assert_eq!(sub.scalar_fields.get("w").unwrap().values.len(), 2);
    assert_eq!(
        sub.scalar_fields.get("w").unwrap().physical_value(1),
        Some(300.0)
    );
    let (rem, ext) = split_cloud(&widened, &[false, true, false, true], "ext").unwrap();
    assert_eq!(rem.scalar_fields.get("w").unwrap().values.len(), 2);
    assert_eq!(
        ext.scalar_fields.get("w").unwrap().physical_value(0),
        Some(20.0)
    );
    let (ds, _) =
        subsample_point_cloud(&widened, SubsampleMethod::RandomCount { count: 2, seed: 7 })
            .unwrap();
    assert_eq!(ds.scalar_fields.get("w").unwrap().values.len(), 2);

    // Non-mutating attach_diff_scalar_field + opt-in bake_scalar_rgb
    let mut target = simple_cloud("tgt", &[0.0, 1.0]);
    let before_rgba: Vec<[u8; 4]> = target.points.iter().map(|p| p.rgba).collect();
    let ref_cloud = simple_cloud("ref", &[0.0, 1.0]);
    let diff = compute_cloud_diff(
        &target,
        &ref_cloud,
        &DiffParams {
            mode: DiffMode::CloudToCloudDz,
            ..Default::default()
        },
    )
    .unwrap();
    attach_diff_scalar_field(&mut target, &diff).unwrap();
    assert_eq!(target.active_scalar_field.as_deref(), Some("diff_delta"));
    assert!(target.scalar_fields.contains_key("diff_delta"));
    let after_rgba: Vec<[u8; 4]> = target.points.iter().map(|p| p.rgba).collect();
    assert_eq!(before_rgba, after_rgba, "display diff must not mutate RGB");

    let baked =
        bake_scalar_rgb(&target, "diff_delta", ScalarColormap::Diverging, -0.5, 0.5).unwrap();
    assert_ne!(baked.points[0].rgba, before_rgba[0]);
}

#[test]
fn partial_float_merge_las_ply_roundtrip_keeps_rows_invalid() {
    let dir = tmp_dir("partial_f32");
    let mut a = simple_cloud("a", &[0.0, 1.0]);
    let b = simple_cloud("b", &[2.0, 3.0]);
    a.scalar_fields.insert(
        "d".into(),
        ScalarField::new(
            "d",
            ScalarValues::F32(Arc::new(vec![1.25, -2.5])),
            None,
            None,
            None,
            None,
        )
        .unwrap(),
    );
    let (merged, rep) = merge_clouds(&[&a, &b], MergeOptions::default()).unwrap();
    assert!(rep
        .warnings
        .iter()
        .any(|w| w.starts_with("partial_scalar_field_masked:")));
    assert_eq!(merged.scalar_fields["d"].valid_count, 2);

    // LAS round-trip
    let las_p = dir.join("partial_f32.las");
    export_cloud_las_laz_with_scalars(
        &merged,
        &las_p,
        u32::MAX,
        None,
        &ScalarExportOptions::default(),
    )
    .unwrap();
    let re_las = PointCloud::from_las_path(&las_p).unwrap();
    let lf = &re_las.scalar_fields["d"];
    assert_eq!(lf.valid_count, 2);
    let ScalarValues::F32(ref lvals) = lf.values else {
        panic!("expected F32 after LAS roundtrip");
    };
    assert_eq!(lvals[0], 1.25);
    assert_eq!(lvals[1], -2.5);
    assert!(lvals[2].is_nan(), "row 2 should be NaN, got {}", lvals[2]);
    assert!(lvals[3].is_nan(), "row 3 should be NaN, got {}", lvals[3]);
    assert!(!is_valid_at(lf.valid_mask.as_deref().map(Vec::as_slice), 2));
    assert!(!is_valid_at(lf.valid_mask.as_deref().map(Vec::as_slice), 3));

    // PLY round-trip
    let ply_p = dir.join("partial_f32.ply");
    export_cloud_ply_with_scalars(&merged, &ply_p, &ScalarExportOptions::default()).unwrap();
    let re_ply = PointCloud::from_las_path(&ply_p).unwrap();
    let pf = &re_ply.scalar_fields["d"];
    assert_eq!(pf.valid_count, 2);
    let ScalarValues::F32(ref pvals) = pf.values else {
        panic!("expected F32 after PLY roundtrip");
    };
    assert_eq!(pvals[0], 1.25);
    assert_eq!(pvals[1], -2.5);
    assert!(pvals[2].is_nan(), "row 2 should be NaN, got {}", pvals[2]);
    assert!(pvals[3].is_nan(), "row 3 should be NaN, got {}", pvals[3]);
    assert!(!is_valid_at(pf.valid_mask.as_deref().map(Vec::as_slice), 2));
    assert!(!is_valid_at(pf.valid_mask.as_deref().map(Vec::as_slice), 3));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn las_interleaved_extra_bytes_vlr_order_options_and_gps_time_roundtrip_byte_identical() {
    let dir = tmp_dir("las_interleaved");
    let src = dir.join("src.las");
    let dst = dir.join("dst.las");

    let mut builder = las::Builder::from((1, 4));
    let mut pf = las::point::Format::new(7).unwrap();
    pf.extra_bytes = 6; // 1 (z_u8) + 3 (opaque) + 2 (a_i16)
    builder.point_format = pf;
    builder.transforms = las::Vector {
        x: las::Transform {
            scale: 0.0005,
            offset: 1000.0,
        },
        y: las::Transform {
            scale: 0.0005,
            offset: 2000.0,
        },
        z: las::Transform {
            scale: 0.0005,
            offset: 50.0,
        },
    };
    let mut z_rec = eb_record(0, 1, 0, "z_u8", None, None);
    z_rec[160..169].copy_from_slice(b"z flag ds");
    let op_rec = eb_record(3, 0, 0, "vendor_mid", None, None);
    let mut a_rec = eb_record(0, 4, 0x02 | 0x04, "a_i16", None, None);
    a_rec[64..72].copy_from_slice(&(-50i64).to_le_bytes()); // min
    a_rec[88..96].copy_from_slice(&(120i64).to_le_bytes()); // max
    a_rec[160..171].copy_from_slice(b"angle i16 d");

    let mut vlr_data = Vec::new();
    vlr_data.extend_from_slice(&z_rec);
    vlr_data.extend_from_slice(&op_rec);
    vlr_data.extend_from_slice(&a_rec);
    builder.vlrs.push(las::Vlr {
        user_id: "LASF_Spec".into(),
        record_id: 4,
        description: "Extra Bytes".into(),
        data: vlr_data.clone(),
    });

    let mut writer = las::Writer::from_path(&src, builder.into_header().unwrap()).unwrap();
    let expected_extra = vec![
        vec![
            9,
            0xDE,
            0xAD,
            0xBE,
            (-12i16).to_le_bytes()[0],
            (-12i16).to_le_bytes()[1],
        ],
        vec![
            200,
            0xCA,
            0xFE,
            0xBA,
            120i16.to_le_bytes()[0],
            120i16.to_le_bytes()[1],
        ],
    ];
    let expected_gps = [123456.789_f64, 123457.25_f64];
    for (i, eb) in expected_extra.iter().enumerate() {
        writer
            .write_point(las::Point {
                x: 1000.0 + i as f64 * 0.5,
                y: 2000.0,
                z: 50.0,
                color: Some(las::Color::new(1000, 2000, 3000)),
                gps_time: Some(expected_gps[i]),
                extra_bytes: eb.clone(),
                ..Default::default()
            })
            .unwrap();
    }
    writer.close().unwrap();

    let cloud = PointCloud::from_las_path(&src).unwrap();
    export_cloud_las_laz_with_scalars(
        &cloud,
        &dst,
        u32::MAX,
        None,
        &ScalarExportOptions::default(),
    )
    .unwrap();

    let mut reader = las::Reader::from_path(&dst).unwrap();
    assert_eq!(reader.header().transforms().x.scale, 0.0005);
    let out_descs = parse_las_extra_bytes_vlr(reader.header());
    assert_eq!(out_descs.len(), 3);
    assert_eq!(out_descs[0].raw_record, z_rec);
    assert_eq!(out_descs[1].raw_record, op_rec);
    assert_eq!(out_descs[2].raw_record, a_rec);
    let pts: Vec<las::Point> = reader.points().map(|p| p.unwrap()).collect();
    let got_extra: Vec<Vec<u8>> = pts.iter().map(|p| p.extra_bytes.clone()).collect();
    let got_gps: Vec<f64> = pts.iter().map(|p| p.gps_time.unwrap()).collect();
    assert_eq!(got_extra, expected_extra);
    assert_eq!(got_gps, expected_gps);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ascii_scalar_fields_honor_mapping_and_warn_on_bad_line() {
    let dir = tmp_dir("ascii_map_bad");
    let p = dir.join("survey.txt");
    std::fs::write(
        &p,
        "E N H dist\n10.0 20.0 30.0 1.5\nnot_a_valid_row\n11.0 21.0 31.0 2.5\n",
    )
    .unwrap();
    let mapping = AsciiMapping {
        delimiter: AsciiDelimiter::Whitespace,
        skip_lines: 1,
        has_header: true,
        decimal_comma: false,
        columns: vec![
            AsciiColumnRole::X,
            AsciiColumnRole::Y,
            AsciiColumnRole::Z,
            AsciiColumnRole::Ignore,
        ],
    };
    let (fields, warnings) =
        load_ascii_scalar_fields_with_mapping(&p, Some(&mapping), true).unwrap();
    assert_eq!(
        fields.len(),
        1,
        "expected only dist, got {:?}",
        fields.keys()
    );
    let dist = fields.get("dist").unwrap();
    assert_eq!(dist.values.len(), 2);
    assert_eq!(dist.physical_value(0), Some(1.5));
    assert_eq!(dist.physical_value(1), Some(2.5));
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("malformed_ascii_row_skipped")),
        "expected warning, got {warnings:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn merge_with_opaque_warns_and_duplicate_las_names_fail_closed() {
    let dir = tmp_dir("opaque_dup");
    let src = dir.join("op.las");
    let mut builder = las::Builder::from((1, 4));
    let mut pf = las::point::Format::new(7).unwrap();
    pf.extra_bytes = 2;
    builder.point_format = pf;
    builder.vlrs.push(las::Vlr {
        user_id: "LASF_Spec".into(),
        record_id: 4,
        description: "Extra Bytes".into(),
        data: eb_record(2, 0, 0, "opaque_blob", None, None),
    });
    let mut writer = las::Writer::from_path(&src, builder.into_header().unwrap()).unwrap();
    writer
        .write_point(las::Point {
            x: 1000.0,
            y: 2000.0,
            z: 50.0,
            color: Some(las::Color::new(1000, 2000, 3000)),
            gps_time: Some(0.0),
            extra_bytes: vec![0xAA, 0xBB],
            ..Default::default()
        })
        .unwrap();
    writer.close().unwrap();

    let a = PointCloud::from_las_path(&src).unwrap();
    let mut b = simple_cloud("b", &[1.0]);
    b.crs = a.crs.clone();
    let (_merged, rep) = merge_clouds(&[&a, &b], MergeOptions::default()).unwrap();
    assert!(
        rep.warnings
            .iter()
            .any(|w| w.starts_with("opaque_extra_bytes_dropped:")),
        "expected opaque drop warning, got {:?}",
        rep.warnings
    );

    // Duplicate Extra Bytes names fail closed
    let mut dup_vlr = Vec::new();
    dup_vlr.extend_from_slice(&eb_record(0, 1, 0, "dup", None, None));
    dup_vlr.extend_from_slice(&eb_record(0, 1, 0, "dup", None, None));
    let mut dup_builder = las::Builder::from((1, 4));
    let mut dup_pf = las::point::Format::new(7).unwrap();
    dup_pf.extra_bytes = 2;
    dup_builder.point_format = dup_pf;
    dup_builder.vlrs.push(las::Vlr {
        user_id: "LASF_Spec".into(),
        record_id: 4,
        description: "Extra Bytes".into(),
        data: dup_vlr,
    });
    let dup_hdr = dup_builder.into_header().unwrap();
    let descs = parse_las_extra_bytes_vlr(&dup_hdr);
    let err = extract_las_scalar_fields(&descs, &[1, 2], 2, true).unwrap_err();
    assert!(
        err.to_string().contains("Duplicate"),
        "expected duplicate name error, got {err}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

fn read_raw_las_point_bytes(path: &std::path::Path) -> (usize, Vec<u8>) {
    let bytes = std::fs::read(path).unwrap();
    let offset = u32::from_le_bytes(bytes[96..100].try_into().unwrap()) as usize;
    let rec_len = u16::from_le_bytes(bytes[105..107].try_into().unwrap()) as usize;
    let count_legacy = u32::from_le_bytes(bytes[107..111].try_into().unwrap()) as usize;
    let count_64 = u64::from_le_bytes(bytes[247..255].try_into().unwrap()) as usize;
    let n = if count_64 > 0 { count_64 } else { count_legacy };
    (rec_len, bytes[offset..offset + n * rec_len].to_vec())
}

#[test]
fn las_full_point_record_bytes_roundtrip_byte_identical() {
    let dir = tmp_dir("las_raw_pts");
    let src = dir.join("src.las");
    let dst = dir.join("dst.las");

    let mut builder = las::Builder::from((1, 4));
    let mut pf = las::point::Format::new(7).unwrap();
    pf.extra_bytes = 2;
    builder.point_format = pf;
    builder.transforms = las::Vector {
        x: las::Transform {
            scale: 0.001,
            offset: 1000.0,
        },
        y: las::Transform {
            scale: 0.001,
            offset: 2000.0,
        },
        z: las::Transform {
            scale: 0.001,
            offset: 50.0,
        },
    };
    builder.vlrs.push(las::Vlr {
        user_id: "LASF_Spec".into(),
        record_id: 4,
        description: "Extra Bytes".into(),
        data: eb_record(0, 3, 0, "tag_u16", None, None),
    });
    let mut writer = las::Writer::from_path(&src, builder.into_header().unwrap()).unwrap();
    writer
        .write_point(las::Point {
            x: 1001.25,
            y: 2002.5,
            z: 51.125,
            intensity: 4321,
            return_number: 2,
            number_of_returns: 3,
            scan_direction: las::point::ScanDirection::LeftToRight,
            is_edge_of_flight_line: true,
            classification: las::point::Classification::Ground,
            is_synthetic: true,
            is_key_point: true,
            is_withheld: true,
            is_overlap: true,
            scanner_channel: 2,
            scan_angle: -12.0,
            user_data: 7,
            point_source_id: 42,
            gps_time: Some(123456.789),
            color: Some(las::Color::new(1000, 2000, 3000)),
            extra_bytes: 0xBEEFu16.to_le_bytes().to_vec(),
            ..Default::default()
        })
        .unwrap();
    writer.close().unwrap();

    let cloud = PointCloud::from_las_path(&src).unwrap();
    export_cloud_las_laz_with_scalars(
        &cloud,
        &dst,
        u32::MAX,
        None,
        &ScalarExportOptions::default(),
    )
    .unwrap();

    let (src_len, src_raw) = read_raw_las_point_bytes(&src);
    let (dst_len, dst_raw) = read_raw_las_point_bytes(&dst);
    assert_eq!(src_len, dst_len);
    assert_eq!(
        src_raw, dst_raw,
        "raw LAS point record bytes must be identical"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn export_name_collisions_and_header_injection_rejected() {
    let dir = tmp_dir("name_guards");
    let mut c = simple_cloud("c", &[0.0, 1.0]);
    c.scalar_fields.insert(
        "a".into(),
        ScalarField::new(
            "a",
            ScalarValues::U8(Arc::new(vec![1, 2])),
            None,
            None,
            None,
            None,
        )
        .unwrap(),
    );
    c.scalar_fields.insert(
        "b".into(),
        ScalarField::new(
            "b",
            ScalarValues::U8(Arc::new(vec![3, 4])),
            None,
            None,
            None,
            None,
        )
        .unwrap(),
    );
    let mut rename = BTreeMap::new();
    rename.insert("a".into(), "b".into());
    let rename_opts = ScalarExportOptions {
        rename_scalars: rename,
        ..Default::default()
    };
    assert!(export_cloud_las_laz_with_scalars(
        &c,
        &dir.join("dup.las"),
        u32::MAX,
        None,
        &rename_opts
    )
    .is_err());
    assert!(export_cloud_ply_with_scalars(&c, &dir.join("dup.ply"), &rename_opts).is_err());
    assert!(export_cloud_ascii_with_scalars(&c, &dir.join("dup.txt"), &rename_opts).is_err());

    // Masked U64 `id` (collides with u64::MAX -> needs `id_valid`) + non-U8 `id_valid`
    let mut m = simple_cloud("m", &[0.0, 1.0]);
    m.scalar_fields.insert(
        "id".into(),
        ScalarField::new(
            "id",
            ScalarValues::U64(Arc::new(vec![u64::MAX, 0])),
            Some(Arc::new(vec![0b01])),
            None,
            None,
            None,
        )
        .unwrap(),
    );
    m.scalar_fields.insert(
        "id_valid".into(),
        ScalarField::new(
            "id_valid",
            ScalarValues::U16(Arc::new(vec![7, 8])),
            None,
            None,
            None,
            None,
        )
        .unwrap(),
    );
    let def = ScalarExportOptions::default();
    assert!(
        export_cloud_las_laz_with_scalars(&m, &dir.join("col.las"), u32::MAX, None, &def).is_err()
    );
    assert!(export_cloud_ply_with_scalars(&m, &dir.join("col.ply"), &def).is_err());
    assert!(export_cloud_ascii_with_scalars(&m, &dir.join("col.txt"), &def).is_err());

    // Header injection / whitespace in PLY and ASCII export
    let mut inj = simple_cloud("inj", &[0.0]);
    inj.scalar_fields.insert(
        "foo bar\nproperty".into(),
        ScalarField::new(
            "foo bar\nproperty",
            ScalarValues::F32(Arc::new(vec![1.0])),
            None,
            None,
            None,
            None,
        )
        .unwrap(),
    );
    assert!(export_cloud_ply_with_scalars(&inj, &dir.join("inj.ply"), &def).is_err());
    assert!(export_cloud_ascii_with_scalars(&inj, &dir.join("inj.txt"), &def).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bake_rgb_missing_field_fails_closed() {
    let dir = tmp_dir("bake_missing");
    let c = simple_cloud("c", &[0.0, 1.0]);
    let opts = ScalarExportOptions {
        bake_rgb: Some(("nope".into(), ScalarColormap::Viridis, 0.0, 1.0)),
        ..Default::default()
    };
    let err = export_cloud_las_laz_with_scalars(&c, &dir.join("out.las"), u32::MAX, None, &opts)
        .unwrap_err();
    assert!(err.to_string().contains("nope"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ascii_skip_lines_2_with_bad_row_succeeds_and_surfaces_warnings() {
    let dir = tmp_dir("ascii_skip2");
    let p_cell = dir.join("skip2_cell.txt");
    std::fs::write(
        &p_cell,
        "Survey Export v1\nE N H dist\n10.0 20.0 30.0 1.5\n11.0 21.0 31.0 bad_scalar\n",
    )
    .unwrap();
    let mapping = AsciiMapping {
        delimiter: AsciiDelimiter::Whitespace,
        skip_lines: 2,
        has_header: true,
        decimal_comma: false,
        columns: vec![
            AsciiColumnRole::X,
            AsciiColumnRole::Y,
            AsciiColumnRole::Z,
            AsciiColumnRole::Ignore,
        ],
    };
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let (cloud, warnings) =
        pcc_core::ascii_io::load_ascii_path_with_mapping_and_warnings(&p_cell, &mapping, &cancel)
            .unwrap();
    assert_eq!(cloud.points.len(), 2);
    assert_eq!(cloud.scalar_fields.len(), 1);
    assert_eq!(cloud.scalar_fields["dist"].valid_count, 1);
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("malformed_scalar_value_masked")),
        "expected warning, got {warnings:?}"
    );

    // Scalar-only reader with skip_lines=2 and a malformed XYZ row aligns & warns
    let p_row = dir.join("skip2_row.txt");
    std::fs::write(
        &p_row,
        "Survey Export v1\nE N H dist\n10.0 20.0 30.0 1.5\nnot_a_row\n11.0 21.0 31.0 2.5\n",
    )
    .unwrap();
    let (fields, row_warnings) =
        load_ascii_scalar_fields_with_mapping(&p_row, Some(&mapping), true).unwrap();
    assert_eq!(fields.len(), 1);
    assert_eq!(fields["dist"].values.len(), 2);
    assert!(
        row_warnings
            .iter()
            .any(|w| w.contains("malformed_ascii_row_skipped")),
        "expected warning, got {row_warnings:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn no_extra_bytes_gps_las_allocates_no_point_attrs() {
    let dir = tmp_dir("no_eb_ram");
    let src = dir.join("plain_gps.las");
    let mut builder = las::Builder::from((1, 4));
    builder.point_format = las::point::Format::new(7).unwrap();
    let mut writer = las::Writer::from_path(&src, builder.into_header().unwrap()).unwrap();
    writer
        .write_point(las::Point {
            x: 100.0,
            y: 200.0,
            z: 10.0,
            gps_time: Some(5000.0),
            color: Some(las::Color::new(100, 200, 300)),
            ..Default::default()
        })
        .unwrap();
    writer.close().unwrap();

    let cloud = PointCloud::from_las_path(&src).unwrap();
    assert!(
        cloud
            .las_roundtrip
            .as_ref()
            .and_then(|m| m.point_attrs.as_ref())
            .is_none(),
        "GPS-bearing LAS without Extra Bytes must not retain per-point LasPointAttrs"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn las_extra_bytes_layout_mismatch_fails_closed() {
    let dir = tmp_dir("eb_mismatch");
    for (tag, extra_bytes, vlr_rec, expected_msg) in [
        (
            "overrun",
            4u16,
            eb_record(0, 7, 0, "too_wide_u64", None, None),
            "does not match point_format.extra_bytes",
        ),
        (
            "trailing",
            6u16,
            eb_record(0, 5, 0, "u32_short", None, None),
            "does not match point_format.extra_bytes",
        ),
        (
            "unknown_dt31",
            4u16,
            eb_record(0, 31, 0, "future_dt", None, None),
            "Unsupported LAS Extra Bytes data_type 31",
        ),
    ] {
        let src = dir.join(format!("{tag}.las"));
        let mut builder = las::Builder::from((1, 4));
        let mut pf = las::point::Format::new(7).unwrap();
        pf.extra_bytes = extra_bytes;
        builder.point_format = pf;
        builder.vlrs.push(las::Vlr {
            user_id: "LASF_Spec".into(),
            record_id: 4,
            description: "Extra Bytes".into(),
            data: vlr_rec,
        });
        let mut writer = las::Writer::from_path(&src, builder.into_header().unwrap()).unwrap();
        writer
            .write_point(las::Point {
                x: 100.0,
                y: 200.0,
                z: 10.0,
                gps_time: Some(1.0),
                color: Some(las::Color::new(100, 200, 300)),
                extra_bytes: vec![0x11; extra_bytes as usize],
                ..Default::default()
            })
            .unwrap();
        writer.close().unwrap();

        // Low-level strict decoder fails closed
        let reader = las::Reader::from_path(&src).unwrap();
        let descs = parse_las_extra_bytes_vlr(reader.header());
        let raw_eb = vec![0x11u8; extra_bytes as usize];
        let err =
            extract_las_scalar_fields(&descs, &raw_eb, extra_bytes as usize, true).unwrap_err();
        assert!(
            err.to_string().contains(expected_msg),
            "tag={tag}: unexpected err {err}"
        );

        // High-level PointCloud::from_las_path degrades gracefully (loads XYZ + records warning)
        let cloud = PointCloud::from_las_path(&src).unwrap();
        assert_eq!(cloud.points.len(), 1);
        assert!(cloud.scalar_fields.is_empty());
        let warns = &cloud.las_roundtrip.as_ref().unwrap().extra_bytes_warnings;
        assert!(
            warns
                .iter()
                .any(|w| w.starts_with("las_extra_bytes_ignored:") && w.contains(expected_msg)),
            "tag={tag}: expected warning containing {expected_msg:?}, got {warns:?}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn las_multichannel_data_type_13_and_opaque_roundtrip_byte_identical() {
    let dir = tmp_dir("dt13_opaque");
    let src = dir.join("src.las");
    let dst = dir.join("dst.las");

    // data_type 13 = 2 x u16 (4 bytes) per ASPRS LAS 1.4 Table 24, followed by spec-conformant
    // 2-byte opaque block (options=2).
    let dt13_rec = eb_record(0, 13, 0, "vec2u16", None, None);
    let op_rec = eb_record(2, 0, 0, "vendor_opt", None, None);
    assert_eq!(op_rec[0..2], [0, 0]);
    assert_eq!(op_rec[3], 2);
    let mut vlr_data = Vec::new();
    vlr_data.extend_from_slice(&dt13_rec);
    vlr_data.extend_from_slice(&op_rec);

    let mut builder = las::Builder::from((1, 4));
    let mut pf = las::point::Format::new(7).unwrap();
    pf.extra_bytes = 6;
    builder.point_format = pf;
    builder.transforms = las::Vector {
        x: las::Transform {
            scale: 0.001,
            offset: 1000.0,
        },
        y: las::Transform {
            scale: 0.001,
            offset: 2000.0,
        },
        z: las::Transform {
            scale: 0.001,
            offset: 50.0,
        },
    };
    builder.vlrs.push(las::Vlr {
        user_id: "LASF_Spec".into(),
        record_id: 4,
        description: "Extra Bytes".into(),
        data: vlr_data.clone(),
    });
    let mut writer = las::Writer::from_path(&src, builder.into_header().unwrap()).unwrap();
    writer
        .write_point(las::Point {
            x: 1001.0,
            y: 2002.0,
            z: 51.0,
            intensity: 500,
            gps_time: Some(42.5),
            color: Some(las::Color::new(100, 200, 300)),
            extra_bytes: vec![11, 22, 33, 44, 0xDE, 0xAD],
            ..Default::default()
        })
        .unwrap();
    writer.close().unwrap();

    let cloud = PointCloud::from_las_path(&src).unwrap();
    assert_eq!(cloud.scalar_fields.len(), 2);
    export_cloud_las_laz_with_scalars(
        &cloud,
        &dst,
        u32::MAX,
        None,
        &ScalarExportOptions::default(),
    )
    .unwrap();

    let reader = las::Reader::from_path(&dst).unwrap();
    let out_vlr = reader
        .header()
        .vlrs()
        .iter()
        .find(|v| v.user_id.eq_ignore_ascii_case("LASF_Spec") && v.record_id == 4)
        .unwrap();
    assert_eq!(out_vlr.data, vlr_data, "VLR bytes must match identically");
    let (src_len, src_raw) = read_raw_las_point_bytes(&src);
    let (dst_len, dst_raw) = read_raw_las_point_bytes(&dst);
    assert_eq!(src_len, dst_len);
    assert_eq!(src_raw, dst_raw, "raw point record bytes must match");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn export_rejects_stale_scalar_and_opaque_lengths() {
    let dir = tmp_dir("stale_len");
    let mut c = simple_cloud("stale", &[0.0, 1.0]);
    c.scalar_fields.insert(
        "s".into(),
        ScalarField::new(
            "s",
            ScalarValues::U8(Arc::new(vec![1])), // len 1 != 2 points
            None,
            None,
            None,
            None,
        )
        .unwrap(),
    );
    let def = ScalarExportOptions::default();
    assert!(
        export_cloud_las_laz_with_scalars(&c, &dir.join("s.las"), u32::MAX, None, &def).is_err()
    );
    assert!(export_cloud_ply_with_scalars(&c, &dir.join("s.ply"), &def).is_err());
    assert!(export_cloud_ascii_with_scalars(&c, &dir.join("s.txt"), &def).is_err());

    let mut op_c = simple_cloud("stale_op", &[0.0, 1.0]);
    op_c.opaque_extra_bytes = Some(pcc_core::OpaqueExtraBytes {
        bytes_per_point: 3,
        data: Arc::new(vec![1, 2, 3]), // 3 != 2 * 3
        raw_vlr_record: eb_record(3, 0, 0, "op", None, None),
    });
    assert!(
        export_cloud_las_laz_with_scalars(&op_c, &dir.join("o.las"), u32::MAX, None, &def).is_err()
    );
    assert!(export_cloud_ply_with_scalars(&op_c, &dir.join("o.ply"), &def).is_err());
    assert!(export_cloud_ascii_with_scalars(&op_c, &dir.join("o.txt"), &def).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn text_import_masks_bad_cells_without_demoting_u64_or_corrupting_ply_int() {
    let dir = tmp_dir("text_mask_lossless");
    let big1 = (1u64 << 60) + 1;
    let big2 = (1u64 << 60) + 2;

    // ASCII: short row missing `id` must NOT demote U64 to F64
    let asc_p = dir.join("u64_short.txt");
    std::fs::write(
        &asc_p,
        format!("x y z id\n0 0 0 {big1}\n1 0 0\n2 0 0 {big2}\n"),
    )
    .unwrap();
    let (fields, warnings) = load_ascii_scalar_fields_with_mapping(&asc_p, None, true).unwrap();
    let idf = &fields["id"];
    let ScalarValues::U64(ref vals) = idf.values else {
        panic!(
            "expected U64 preserved without F64 demotion, got {:?}",
            idf.values.type_name()
        );
    };
    assert_eq!(vals[0], big1);
    assert_eq!(vals[2], big2);
    assert_eq!(idf.valid_count, 2);
    assert!(!is_valid_at(
        idf.valid_mask.as_deref().map(Vec::as_slice),
        1
    ));
    assert!(warnings
        .iter()
        .any(|w| w.contains("malformed_scalar_value_masked")));

    // ASCII PLY: bad int cell `"oops"` must be marked invalid, NOT valid 0
    let ply_p = dir.join("bad_int.ply");
    std::fs::write(
        &ply_p,
        "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nproperty int32 cls_ext\nend_header\n0 0 0 5\n1 0 0 oops\n2 0 0 9\n",
    )
    .unwrap();
    let ply_cloud = PointCloud::from_las_path(&ply_p).unwrap();
    let pf = &ply_cloud.scalar_fields["cls_ext"];
    assert_eq!(pf.valid_count, 2);
    assert!(is_valid_at(pf.valid_mask.as_deref().map(Vec::as_slice), 0));
    assert!(!is_valid_at(pf.valid_mask.as_deref().map(Vec::as_slice), 1));
    assert!(is_valid_at(pf.valid_mask.as_deref().map(Vec::as_slice), 2));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ascii_scalar_reader_uses_same_row_validation_as_xyz_loader() {
    let dir = tmp_dir("ascii_unified_row");
    let p = dir.join("unified.txt");
    std::fs::write(
        &p,
        "Preamble\nE N H intensity dist\n10 20 30 100 1.5\nbad_x 20 30 100 9.9\n11 21 31 bad_int 8.8\n12 22 32 200 2.5\n",
    )
    .unwrap();
    let mapping = AsciiMapping {
        delimiter: AsciiDelimiter::Whitespace,
        skip_lines: 2,
        has_header: true,
        decimal_comma: false,
        columns: vec![
            AsciiColumnRole::X,
            AsciiColumnRole::Y,
            AsciiColumnRole::Z,
            AsciiColumnRole::Intensity,
            AsciiColumnRole::Ignore,
        ],
    };
    let (fields, warnings) =
        load_ascii_scalar_fields_with_mapping(&p, Some(&mapping), true).unwrap();
    assert_eq!(fields.len(), 1);
    let dist = &fields["dist"];
    assert_eq!(dist.values.len(), 2);
    assert_eq!(dist.physical_value(0), Some(1.5));
    assert_eq!(dist.physical_value(1), Some(2.5));
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("malformed_ascii_row_skipped: 2")),
        "expected 2 skipped rows warning, got {warnings:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn las_unnamed_typed_descriptor_roundtrips_byte_identical() {
    let dir = tmp_dir("unnamed_eb");
    let src = dir.join("src.las");
    let dst = dir.join("dst.las");

    let unnamed_u16 = eb_record(0, 3, 0, "", None, None);
    let mut builder = las::Builder::from((1, 4));
    let mut pf = las::point::Format::new(7).unwrap();
    pf.extra_bytes = 2;
    builder.point_format = pf;
    builder.transforms = las::Vector {
        x: las::Transform {
            scale: 0.001,
            offset: 100.0,
        },
        y: las::Transform {
            scale: 0.001,
            offset: 200.0,
        },
        z: las::Transform {
            scale: 0.001,
            offset: 10.0,
        },
    };
    builder.vlrs.push(las::Vlr {
        user_id: "LASF_Spec".into(),
        record_id: 4,
        description: "Extra Bytes".into(),
        data: unnamed_u16.clone(),
    });
    let mut writer = las::Writer::from_path(&src, builder.into_header().unwrap()).unwrap();
    writer
        .write_point(las::Point {
            x: 101.0,
            y: 202.0,
            z: 11.0,
            intensity: 90,
            gps_time: Some(5.0),
            color: Some(las::Color::new(10, 20, 30)),
            extra_bytes: 0x1234u16.to_le_bytes().to_vec(),
            ..Default::default()
        })
        .unwrap();
    writer.close().unwrap();

    let cloud = PointCloud::from_las_path(&src).unwrap();
    assert!(cloud.scalar_fields.is_empty());
    assert_eq!(
        cloud.opaque_extra_bytes.as_ref().unwrap().bytes_per_point,
        2
    );
    export_cloud_las_laz_with_scalars(
        &cloud,
        &dst,
        u32::MAX,
        None,
        &ScalarExportOptions::default(),
    )
    .unwrap();

    let reader = las::Reader::from_path(&dst).unwrap();
    let out_vlr = reader
        .header()
        .vlrs()
        .iter()
        .find(|v| v.user_id.eq_ignore_ascii_case("LASF_Spec") && v.record_id == 4)
        .unwrap();
    assert_eq!(out_vlr.data, unnamed_u16);
    let (src_len, src_raw) = read_raw_las_point_bytes(&src);
    let (dst_len, dst_raw) = read_raw_las_point_bytes(&dst);
    assert_eq!(src_len, dst_len);
    assert_eq!(src_raw, dst_raw);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mask_fill_out_of_range_fails_closed() {
    let dir = tmp_dir("mask_fill_oob");
    let mut c = simple_cloud("c", &[0.0, 1.0]);
    c.scalar_fields.insert(
        "flag".into(),
        ScalarField::new(
            "flag",
            ScalarValues::U8(Arc::new(vec![10, 0])),
            Some(Arc::new(vec![0b01])),
            None,
            None,
            None,
        )
        .unwrap(),
    );
    for bad in [300i128, -1i128] {
        let opts = ScalarExportOptions {
            mask_fill: Some(bad),
            ..Default::default()
        };
        assert!(
            export_cloud_las_laz_with_scalars(&c, &dir.join("out.las"), u32::MAX, None, &opts)
                .is_err()
        );
        assert!(export_cloud_ply_with_scalars(&c, &dir.join("out.ply"), &opts).is_err());
        assert!(export_cloud_ascii_with_scalars(&c, &dir.join("out.txt"), &opts).is_err());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn merge_scalar_fields_rejects_mixed_units() {
    let mut a = simple_cloud("a", &[0.0, 1.0]);
    let mut b = simple_cloud("b", &[2.0, 3.0]);
    a.scalar_fields.insert(
        "depth".into(),
        ScalarField::new(
            "depth",
            ScalarValues::F32(Arc::new(vec![1.0, 2.0])),
            None,
            None,
            None,
            Some("m".into()),
        )
        .unwrap(),
    );
    b.scalar_fields.insert(
        "depth".into(),
        ScalarField::new(
            "depth",
            ScalarValues::F32(Arc::new(vec![3.0, 4.0])),
            None,
            None,
            None,
            Some("us-ft".into()),
        )
        .unwrap(),
    );
    let err = merge_clouds(
        &[&a, &b],
        MergeOptions {
            name: "m".into(),
            allow_coarse_origin: false,
            allow_mixed_crs: false,
            allow_lossy_scalar_widen: true,
        },
    )
    .unwrap_err();
    assert!(err.to_string().contains("differing units"), "{err}");
}

#[test]
fn las_third_party_named_valid_u8_column_roundtrips_byte_identical() {
    let dir = tmp_dir("third_party_valid");
    let src = dir.join("src.las");
    let dst = dir.join("dst.las");

    let mut vlr_data = Vec::new();
    vlr_data.extend_from_slice(&eb_record(0, 3, 0, "q", None, None));
    vlr_data.extend_from_slice(&eb_record(0, 1, 0, "q_valid", None, None));
    let mut builder = las::Builder::from((1, 4));
    let mut pf = las::point::Format::new(7).unwrap();
    pf.extra_bytes = 3;
    builder.point_format = pf;
    builder.transforms = las::Vector {
        x: las::Transform {
            scale: 0.001,
            offset: 100.0,
        },
        y: las::Transform {
            scale: 0.001,
            offset: 200.0,
        },
        z: las::Transform {
            scale: 0.001,
            offset: 10.0,
        },
    };
    builder.vlrs.push(las::Vlr {
        user_id: "LASF_Spec".into(),
        record_id: 4,
        description: "Extra Bytes".into(),
        data: vlr_data.clone(),
    });
    let mut writer = las::Writer::from_path(&src, builder.into_header().unwrap()).unwrap();
    for (i, qv) in [(100u16, 0u8), (200u16, 1u8)] {
        let mut eb = i.to_le_bytes().to_vec();
        eb.push(qv);
        writer
            .write_point(las::Point {
                x: 100.0 + f64::from(i) * 0.001,
                y: 200.0,
                z: 10.0,
                gps_time: Some(1.0),
                color: Some(las::Color::new(10, 20, 30)),
                extra_bytes: eb,
                ..Default::default()
            })
            .unwrap();
    }
    writer.close().unwrap();

    let cloud = PointCloud::from_las_path(&src).unwrap();
    assert!(cloud.scalar_fields.contains_key("q"), "expected field q");
    assert!(
        cloud.scalar_fields.contains_key("q_valid"),
        "third-party q_valid column must not be consumed as valid_mask"
    );
    export_cloud_las_laz_with_scalars(
        &cloud,
        &dst,
        u32::MAX,
        None,
        &ScalarExportOptions::default(),
    )
    .unwrap();
    let reader = las::Reader::from_path(&dst).unwrap();
    let out_vlr = reader
        .header()
        .vlrs()
        .iter()
        .find(|v| v.user_id.eq_ignore_ascii_case("LASF_Spec") && v.record_id == 4)
        .unwrap();
    assert_eq!(out_vlr.data, vlr_data);
    let (src_len, src_raw) = read_raw_las_point_bytes(&src);
    let (dst_len, dst_raw) = read_raw_las_point_bytes(&dst);
    assert_eq!(src_len, dst_len);
    assert_eq!(src_raw, dst_raw);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn las_waveform_format_9_with_extra_bytes_exports_cleanly() {
    let dir = tmp_dir("waveform_f9");
    let src = dir.join("wf.las");
    let dst = dir.join("out.las");

    let mut builder = las::Builder::from((1, 4));
    let mut pf = las::point::Format::new(9).unwrap();
    pf.extra_bytes = 2;
    builder.point_format = pf;
    builder.vlrs.push(las::Vlr {
        user_id: "LASF_Spec".into(),
        record_id: 4,
        description: "Extra Bytes".into(),
        data: eb_record(0, 3, 0, "tag", None, None),
    });
    let mut writer = las::Writer::from_path(&src, builder.into_header().unwrap()).unwrap();
    writer
        .write_point(las::Point {
            x: 10.0,
            y: 20.0,
            z: 30.0,
            gps_time: Some(5.0),
            waveform: Some(las::raw::point::Waveform::default()),
            extra_bytes: 77u16.to_le_bytes().to_vec(),
            ..Default::default()
        })
        .unwrap();
    writer.close().unwrap();

    let cloud = PointCloud::from_las_path(&src).unwrap();
    let rep = export_cloud_las_laz_with_scalars(
        &cloud,
        &dst,
        u32::MAX,
        None,
        &ScalarExportOptions::default(),
    )
    .unwrap();
    assert!(
        rep.warnings
            .iter()
            .any(|w| w.starts_with("las_waveform_dropped:")),
        "expected waveform fallback warning, got {:?}",
        rep.warnings
    );
    let re = PointCloud::from_las_path(&dst).unwrap();
    assert_eq!(re.scalar_fields["tag"].physical_value(0), Some(77.0));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn las_recolor_then_export_and_gps_without_eb_rules() {
    let dir = tmp_dir("recolor_and_gps");

    // (a) Recoloring an Extra-Bytes cloud in memory must persist on export (not load-time color16)
    let src_eb = dir.join("eb.las");
    let dst_eb = dir.join("eb_out.las");
    let mut builder = las::Builder::from((1, 4));
    let mut pf = las::point::Format::new(7).unwrap();
    pf.extra_bytes = 1;
    builder.point_format = pf;
    builder.vlrs.push(las::Vlr {
        user_id: "LASF_Spec".into(),
        record_id: 4,
        description: "Extra Bytes".into(),
        data: eb_record(0, 1, 0, "f", None, None),
    });
    let mut writer = las::Writer::from_path(&src_eb, builder.into_header().unwrap()).unwrap();
    writer
        .write_point(las::Point {
            x: 10.0,
            y: 20.0,
            z: 30.0,
            gps_time: Some(2.0),
            color: Some(las::Color::new(1000, 2000, 3000)),
            extra_bytes: vec![5],
            ..Default::default()
        })
        .unwrap();
    writer.close().unwrap();

    let mut cloud = PointCloud::from_las_path(&src_eb).unwrap();
    let mut pts = (*cloud.points).clone();
    pts[0].rgba = [255, 0, 128, 255];
    cloud.points = Arc::new(pts);
    export_cloud_las_laz_with_scalars(
        &cloud,
        &dst_eb,
        u32::MAX,
        None,
        &ScalarExportOptions::default(),
    )
    .unwrap();
    let mut reader = las::Reader::from_path(&dst_eb).unwrap();
    let out_pt = reader.points().next().unwrap().unwrap();
    let out_col = out_pt.color.unwrap();
    assert_eq!(out_col.red, 255 * 257);
    assert_eq!(out_col.green, 0);
    assert_eq!(out_col.blue, 128 * 257);

    // (b) GPS-bearing format-3 LAS without Extra Bytes exports as standard LAS 1.4 format 7
    let src_no_eb = dir.join("no_eb_f3.las");
    let dst_no_eb = dir.join("no_eb_out.las");
    let mut b3 = las::Builder::from((1, 2));
    b3.point_format = las::point::Format::new(3).unwrap();
    let mut w3 = las::Writer::from_path(&src_no_eb, b3.into_header().unwrap()).unwrap();
    w3.write_point(las::Point {
        x: 10.0,
        y: 20.0,
        z: 30.0,
        gps_time: Some(99.0),
        color: Some(las::Color::new(100, 200, 300)),
        ..Default::default()
    })
    .unwrap();
    w3.close().unwrap();

    let c3 = PointCloud::from_las_path(&src_no_eb).unwrap();
    assert!(c3.las_roundtrip.as_ref().unwrap().point_attrs.is_none());
    export_cloud_las_laz_with_scalars(
        &c3,
        &dst_no_eb,
        u32::MAX,
        None,
        &ScalarExportOptions::default(),
    )
    .unwrap();
    let r3 = las::Reader::from_path(&dst_no_eb).unwrap();
    assert_eq!(r3.header().point_format().to_u8().unwrap(), 7);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ascii_u64_above_2_53_followed_by_float_emits_widening_warning() {
    let dir = tmp_dir("ascii_u64_widen");
    let p = dir.join("widen.txt");
    let big = (1u64 << 60) + 1;
    std::fs::write(&p, format!("x y z id\n0 0 0 {big}\n1 0 0 1.5\n")).unwrap();
    let (fields, warnings) = load_ascii_scalar_fields_with_mapping(&p, None, true).unwrap();
    assert!(matches!(fields["id"].values, ScalarValues::F64(_)));
    assert!(
        warnings
            .iter()
            .any(|w| w.starts_with("scalar_type_widened_to_f64: id")),
        "expected widening warning, got {warnings:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn las_nan_extra_bytes_scale_degrades_gracefully_with_warning() {
    let dir = tmp_dir("eb_nan_scale");
    let src = dir.join("nan_scale.las");
    let mut builder = las::Builder::from((1, 4));
    let mut pf = las::point::Format::new(7).unwrap();
    pf.extra_bytes = 2;
    builder.point_format = pf;
    builder.vlrs.push(las::Vlr {
        user_id: "LASF_Spec".into(),
        record_id: 4,
        description: "Extra Bytes".into(),
        data: eb_record(0, 3, 0x08, "bad_scale", Some(f64::NAN), None),
    });
    let mut writer = las::Writer::from_path(&src, builder.into_header().unwrap()).unwrap();
    writer
        .write_point(las::Point {
            x: 10.0,
            y: 20.0,
            z: 30.0,
            gps_time: Some(1.0),
            color: Some(las::Color::new(10, 20, 30)),
            extra_bytes: vec![1, 2],
            ..Default::default()
        })
        .unwrap();
    writer.close().unwrap();

    let cloud = PointCloud::from_las_path(&src).unwrap();
    assert_eq!(cloud.points.len(), 1);
    assert!(cloud.scalar_fields.is_empty());
    let warns = &cloud.las_roundtrip.as_ref().unwrap().extra_bytes_warnings;
    assert!(
        warns
            .iter()
            .any(|w| w.starts_with("las_extra_bytes_ignored:") && w.contains("non-finite")),
        "expected non-finite scale warning, got {warns:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn text_export_reserved_names_symmetric_with_import() {
    let dir = tmp_dir("reserved_sym");
    let mut c = simple_cloud("c", &[0.0, 1.0]);
    for name in ["intensity", "r", "Classification"] {
        c.scalar_fields.insert(
            name.into(),
            ScalarField::new(
                name,
                ScalarValues::U8(Arc::new(vec![1, 2])),
                None,
                None,
                None,
                None,
            )
            .unwrap(),
        );
    }
    let def = ScalarExportOptions::default();
    assert!(export_cloud_ascii_with_scalars(&c, &dir.join("res.txt"), &def).is_err());
    assert!(export_cloud_ply_with_scalars(&c, &dir.join("res.ply"), &def).is_err());

    c.scalar_fields.remove("r");
    let ply_p = dir.join("ok.ply");
    export_cloud_ply_with_scalars(&c, &ply_p, &def).unwrap();
    let re = PointCloud::from_las_path(&ply_p).unwrap();
    assert!(re.scalar_fields.contains_key("intensity"));
    assert!(re.scalar_fields.contains_key("Classification"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn stale_sidecar_lengths_fail_closed_in_merge_subset_and_subsample() {
    let mut stale = simple_cloud("stale", &[0.0, 1.0]);
    stale.scalar_fields.insert(
        "s".into(),
        ScalarField::new(
            "s",
            ScalarValues::U8(Arc::new(vec![42])), // len 1 != 2 points
            None,
            None,
            None,
            None,
        )
        .unwrap(),
    );
    let other = simple_cloud("other", &[2.0]);
    assert!(merge_clouds(&[&stale, &other], MergeOptions::default()).is_err());
    assert!(subset_cloud(&stale, &[true, false], "sub").is_err());
    assert!(
        subsample_point_cloud(&stale, SubsampleMethod::RandomCount { count: 1, seed: 1 }).is_err()
    );
}

#[test]
fn apply_scalar_op_rejects_mixed_units() {
    let mut c = simple_cloud("c", &[0.0, 1.0]);
    c.scalar_fields.insert(
        "a".into(),
        ScalarField::new(
            "a",
            ScalarValues::F32(Arc::new(vec![1.0, 2.0])),
            None,
            None,
            None,
            Some("m".into()),
        )
        .unwrap(),
    );
    c.scalar_fields.insert(
        "b".into(),
        ScalarField::new(
            "b",
            ScalarValues::F32(Arc::new(vec![3.0, 4.0])),
            None,
            None,
            None,
            Some("us-ft".into()),
        )
        .unwrap(),
    );
    let err = apply_scalar_op(&c, "a", ScalarOp::AddField("b".into()), "sum").unwrap_err();
    assert!(err.to_string().contains("differing units"), "{err}");
}

#[test]
fn ascii_roundtrip_integral_f32_preserves_float_type() {
    let dir = tmp_dir("ascii_f32_int");
    let mut c = simple_cloud("c", &[0.0, 1.0]);
    c.scalar_fields.insert(
        "fv".into(),
        ScalarField::new(
            "fv",
            ScalarValues::F32(Arc::new(vec![1.0, 2.0])),
            None,
            None,
            None,
            None,
        )
        .unwrap(),
    );
    let p = dir.join("fv.txt");
    export_cloud_ascii_with_scalars(&c, &p, &ScalarExportOptions::default()).unwrap();
    let fields = load_ascii_scalar_fields(&p, true).unwrap();
    assert!(
        fields["fv"].values.is_float(),
        "expected float type preserved, got {}",
        fields["fv"].values.type_name()
    );
    let _ = std::fs::remove_dir_all(&dir);
}
