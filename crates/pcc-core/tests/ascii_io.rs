use pcc_core::ascii_io::{load_ascii_path_with_mapping, peek_ascii_cloud, save_last_ascii_mapping};
use pcc_core::ascii_parse::{
    comma_delimiter_looks_like_decimal_comma, parse_ascii_f64, AsciiColumnRole, AsciiDelimiter,
    AsciiMapping, ERR_COMMA_DECIMAL_WITH_COMMA_DELIMITER,
};
use pcc_core::PointCloud;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

fn unique_tmp(name: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("pcc_ascii_{}_{}_{}", std::process::id(), n, name))
}

fn write_tmp(name: &str, body: &str) -> PathBuf {
    let path = unique_tmp(name);
    std::fs::write(&path, body).expect("write ascii fixture");
    path
}

#[test]
fn loads_space_delimited_xyz_with_header_and_comments() {
    let path = write_tmp(
        "header.xyz",
        "# exported cloud\nX Y Z Intensity\n500000.125 4800000.500 650.250 12\n500010.000 4800005.000 652.000 40\n",
    );
    let cloud = PointCloud::from_las_path(&path).expect("load xyz");
    assert_eq!(cloud.points.len(), 2);
    assert!((cloud.origin_world.x - 500005.0625).abs() < 1e-6);
    let p0 = cloud.points[0];
    let world_x = cloud.origin_world.x + p0.pos[0] as f64;
    assert!((world_x - 500000.125).abs() < 1e-3);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn loads_csv_rgb_and_pts_count_header() {
    let csv = write_tmp(
        "rgb.csv",
        "x,y,z,r,g,b\n1.0,2.0,3.0,255,0,0\n4.0,5.0,6.0,0,255,0\n",
    );
    let cloud = PointCloud::from_las_path(&csv).expect("load csv");
    assert_eq!(cloud.points.len(), 2);
    assert!(cloud.has_rgb);
    assert_eq!(cloud.points[0].rgba[0], 255);
    let _ = std::fs::remove_file(&csv);

    let pts = write_tmp(
        "scan.pts",
        "2\n10.0 20.0 30.0 100 255 128 64\n11.0 21.0 31.0 200 0 0 255\n",
    );
    let cloud = PointCloud::from_las_path(&pts).expect("load pts");
    assert_eq!(cloud.points.len(), 2);
    assert!(cloud.has_rgb);
    let _ = std::fs::remove_file(&pts);
}

#[test]
fn malformed_ascii_line_returns_clear_error() {
    let path = write_tmp("bad.xyz", "1.0 2.0 3.0\nnot_a_number 2.0 3.0\n");
    let err = PointCloud::from_las_path(&path).unwrap_err().to_string();
    assert!(
        err.contains("Malformed ASCII line 2"),
        "unexpected error: {err}"
    );
    let _ = std::fs::remove_file(&path);

    let short = write_tmp("short.xyz", "1.0 2.0 3.0\n4.0 5.0\n");
    let err = PointCloud::from_las_path(&short).unwrap_err().to_string();
    assert!(
        err.contains("too few columns") || err.contains("Malformed ASCII line 2"),
        "unexpected error: {err}"
    );
    let _ = std::fs::remove_file(&short);
}

#[test]
fn semicolon_file_detects_locale_decimal_commas() {
    let path = write_tmp(
        "locale.xyz",
        "500000,125;4800000,500;650,250\n500010,000;4800005,000;652,000\n",
    );
    let peek = peek_ascii_cloud(&path).expect("peek locale");
    assert_eq!(peek.mapping.delimiter, AsciiDelimiter::Semicolon);
    assert!(peek.mapping.decimal_comma);
    let cloud = PointCloud::from_las_path(&path).expect("load locale xyz");
    assert_eq!(cloud.points.len(), 2);
    let world_x = cloud.origin_world.x + cloud.points[0].pos[0] as f64;
    assert!((world_x - 500000.125).abs() < 1e-3);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn comma_delimiter_with_locale_decimals_is_rejected_clearly() {
    let line = "500000,125,4800000,500,650,250";
    assert!(comma_delimiter_looks_like_decimal_comma(line));
    let path = write_tmp(
        "ambiguous.csv",
        &format!("{line}\n500010,000,4800005,000,652,000\n"),
    );
    let err = peek_ascii_cloud(&path).unwrap_err().to_string();
    assert!(
        err.contains("comma decimal separators"),
        "unexpected error: {err}"
    );
    assert!(err.contains(ERR_COMMA_DECIMAL_WITH_COMMA_DELIMITER) || err.contains("'.' decimals"));
    let load_err = PointCloud::from_las_path(&path).unwrap_err().to_string();
    assert!(load_err.contains("comma decimal separators"));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn parse_ascii_f64_rejects_mixed_separators() {
    assert!(parse_ascii_f64("1.234,5", true).is_err());
    assert!((parse_ascii_f64("1,25", true).unwrap() - 1.25).abs() < 1e-12);
    assert!(parse_ascii_f64("1,25", false).is_err());
}

#[test]
fn explicit_mapping_reads_classification_column() {
    let path = write_tmp("class.txt", "1 2 3 2\n4 5 6 11\n");
    let mapping = AsciiMapping {
        delimiter: AsciiDelimiter::Whitespace,
        skip_lines: 0,
        has_header: false,
        decimal_comma: false,
        columns: vec![
            AsciiColumnRole::X,
            AsciiColumnRole::Y,
            AsciiColumnRole::Z,
            AsciiColumnRole::Classification,
        ],
    };
    let cancel = AtomicBool::new(false);
    let cloud = load_ascii_path_with_mapping(&path, &mapping, &cancel).expect("mapped load");
    assert!(cloud.has_classifications);
    assert_eq!(cloud.points[0].classification(), 2);
    assert_eq!(cloud.points[1].classification(), 11);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn last_mapping_round_trip_persists_column_roles() {
    let map_path = unique_tmp("ascii_mapping.json");
    std::env::set_var("PCC_ASCII_MAPPING_PATH", &map_path);
    let mapping = AsciiMapping {
        delimiter: AsciiDelimiter::Comma,
        skip_lines: 1,
        has_header: true,
        decimal_comma: false,
        columns: vec![
            AsciiColumnRole::X,
            AsciiColumnRole::Y,
            AsciiColumnRole::Z,
            AsciiColumnRole::Intensity,
        ],
    };
    save_last_ascii_mapping(&mapping).expect("save mapping");
    let loaded = pcc_core::ascii_io::load_last_ascii_mapping().expect("load mapping");
    assert_eq!(loaded.columns, mapping.columns);
    let _ = std::fs::remove_file(&map_path);
    std::env::remove_var("PCC_ASCII_MAPPING_PATH");
}

#[test]
fn tab_and_asc_extensions_are_accepted() {
    let path = write_tmp("cloud.asc", "1\t2\t3\n4\t5\t6\n");
    let cloud = PointCloud::from_las_path(&path).expect("load asc");
    assert_eq!(cloud.points.len(), 2);
    let _ = std::fs::remove_file(&path);
}
