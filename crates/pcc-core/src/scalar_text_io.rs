//! PLY and ASCII lossless scalar-field export/import helpers.

use crate::export::{create_sibling_tmp, remove_tmp_best_effort, rename_or_cleanup};
use crate::scalar_field::{is_valid_at, ScalarField, ScalarValues};
use crate::scalar_io::{
    attach_paired_valid_masks, push_scalar_le, ScalarExportOptions, ScalarExportReport,
};
use crate::{PointCloud, Result};
use std::collections::BTreeMap;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

fn ply_type_name(sv: &ScalarValues) -> &'static str {
    match sv {
        ScalarValues::I8(_) => "int8",
        ScalarValues::U8(_) => "uint8",
        ScalarValues::I16(_) => "int16",
        ScalarValues::U16(_) => "uint16",
        ScalarValues::I32(_) => "int32",
        ScalarValues::U32(_) => "uint32",
        ScalarValues::I64(_) => "int64",
        ScalarValues::U64(_) => "uint64",
        ScalarValues::F32(_) => "float32",
        ScalarValues::F64(_) => "float64",
    }
}

/// Export `cloud` atomically to binary little-endian PLY with lossless companion `<name>_valid`.
pub fn export_cloud_ply_with_scalars(
    cloud: &PointCloud,
    out_path: &Path,
    opts: &ScalarExportOptions,
) -> Result<ScalarExportReport> {
    let mut warnings = Vec::new();
    if cloud.opaque_extra_bytes.is_some() {
        warnings.push("opaque_extra_bytes_skipped: PLY does not support LAS data_type 0".into());
    }
    let n = cloud.points.len();
    let (tmp_path, file) = create_sibling_tmp(out_path)?;
    let mut w = BufWriter::new(file);
    let mut header = format!(
        "ply\nformat binary_little_endian 1.0\nelement vertex {n}\nproperty double x\nproperty double y\nproperty double z\n"
    );
    if cloud.has_rgb {
        header.push_str("property uchar red\nproperty uchar green\nproperty uchar blue\n");
    }
    let mut cols: Vec<(&ScalarField, bool)> = Vec::new();
    for f in cloud.scalar_fields.values() {
        let oname = opts
            .rename_scalars
            .get(&f.name)
            .map(String::as_str)
            .unwrap_or(&f.name);
        let need_valid = !f.values.is_float() && !f.is_fully_valid() && opts.mask_fill.is_none();
        if !f.values.is_float() && !f.is_fully_valid() && opts.mask_fill.is_some() {
            warnings.push(format!("mask_flattened: {oname}"));
        }
        let ty = if f.scale.is_some() || f.offset.is_some() {
            "float64"
        } else {
            ply_type_name(&f.values)
        };
        header.push_str(&format!("property {ty} {oname}\n"));
        if need_valid {
            header.push_str(&format!("property uint8 {oname}_valid\n"));
        }
        cols.push((f, need_valid));
    }
    header.push_str("end_header\n");
    let res: Result<()> = (|| {
        w.write_all(header.as_bytes())?;
        let origin = cloud.origin_world;
        let mut buf = Vec::new();
        for (i, pt) in cloud.points.iter().enumerate() {
            buf.clear();
            buf.extend_from_slice(&(origin.x + pt.pos[0] as f64).to_le_bytes());
            buf.extend_from_slice(&(origin.y + pt.pos[1] as f64).to_le_bytes());
            buf.extend_from_slice(&(origin.z + pt.pos[2] as f64).to_le_bytes());
            if cloud.has_rgb {
                buf.extend_from_slice(&pt.rgba[0..3]);
            }
            for &(f, need_valid) in &cols {
                let invalid = !is_valid_at(f.valid_mask.as_deref().map(Vec::as_slice), i);
                if f.scale.is_some() || f.offset.is_some() {
                    let v = f.physical_value(i).unwrap_or(f64::NAN);
                    buf.extend_from_slice(&v.to_le_bytes());
                } else {
                    let fill = if need_valid { Some(0) } else { opts.mask_fill };
                    push_scalar_le(&mut buf, &f.values, i, invalid, &[0; 8], fill);
                }
                if need_valid {
                    buf.push(if invalid { 0 } else { 1 });
                }
            }
            w.write_all(&buf)?;
        }
        w.flush()?;
        Ok(())
    })();
    drop(w);
    if let Err(e) = res {
        remove_tmp_best_effort(&tmp_path);
        return Err(e);
    }
    rename_or_cleanup(&tmp_path, out_path)?;
    Ok(ScalarExportReport {
        point_count: n,
        warnings,
    })
}

/// Export `cloud` atomically to space-delimited ASCII with header & `<name>_valid` columns.
pub fn export_cloud_ascii_with_scalars(
    cloud: &PointCloud,
    out_path: &Path,
    opts: &ScalarExportOptions,
) -> Result<ScalarExportReport> {
    let mut warnings = Vec::new();
    if cloud.opaque_extra_bytes.is_some() {
        warnings.push("opaque_extra_bytes_skipped: ASCII does not support LAS data_type 0".into());
    }
    let n = cloud.points.len();
    let (tmp_path, file) = create_sibling_tmp(out_path)?;
    let mut w = BufWriter::new(file);
    let mut cols: Vec<(&ScalarField, bool)> = Vec::new();
    let mut hdr = String::from("x y z");
    for f in cloud.scalar_fields.values() {
        let oname = opts
            .rename_scalars
            .get(&f.name)
            .map(String::as_str)
            .unwrap_or(&f.name);
        let need_valid = !f.values.is_float() && !f.is_fully_valid() && opts.mask_fill.is_none();
        if !f.values.is_float() && !f.is_fully_valid() && opts.mask_fill.is_some() {
            warnings.push(format!("mask_flattened: {oname}"));
        }
        hdr.push(' ');
        hdr.push_str(oname);
        if need_valid {
            hdr.push(' ');
            hdr.push_str(oname);
            hdr.push_str("_valid");
        }
        cols.push((f, need_valid));
    }
    hdr.push('\n');
    let res: Result<()> = (|| {
        w.write_all(hdr.as_bytes())?;
        let origin = cloud.origin_world;
        for (i, pt) in cloud.points.iter().enumerate() {
            write!(
                w,
                "{:.6} {:.6} {:.6}",
                origin.x + pt.pos[0] as f64,
                origin.y + pt.pos[1] as f64,
                origin.z + pt.pos[2] as f64
            )?;
            for &(f, need_valid) in &cols {
                let invalid = !is_valid_at(f.valid_mask.as_deref().map(Vec::as_slice), i);
                if f.scale.is_some() || f.offset.is_some() {
                    match f.physical_value(i) {
                        Some(v) => write!(w, " {v}")?,
                        None => write!(w, " NaN")?,
                    }
                } else if invalid {
                    if let Some(mf) = opts.mask_fill {
                        write!(w, " {mf}")?;
                    } else if f.values.is_float() {
                        write!(w, " NaN")?;
                    } else {
                        write!(w, " 0")?;
                    }
                } else {
                    match &f.values {
                        ScalarValues::I8(v) => write!(w, " {}", v[i])?,
                        ScalarValues::U8(v) => write!(w, " {}", v[i])?,
                        ScalarValues::I16(v) => write!(w, " {}", v[i])?,
                        ScalarValues::U16(v) => write!(w, " {}", v[i])?,
                        ScalarValues::I32(v) => write!(w, " {}", v[i])?,
                        ScalarValues::U32(v) => write!(w, " {}", v[i])?,
                        ScalarValues::I64(v) => write!(w, " {}", v[i])?,
                        ScalarValues::U64(v) => write!(w, " {}", v[i])?,
                        ScalarValues::F32(v) => write!(w, " {}", v[i])?,
                        ScalarValues::F64(v) => write!(w, " {}", v[i])?,
                    }
                }
                if need_valid {
                    write!(w, " {}", if invalid { 0 } else { 1 })?;
                }
            }
            writeln!(w)?;
        }
        w.flush()?;
        Ok(())
    })();
    drop(w);
    if let Err(e) = res {
        remove_tmp_best_effort(&tmp_path);
        return Err(e);
    }
    rename_or_cleanup(&tmp_path, out_path)?;
    Ok(ScalarExportReport {
        point_count: n,
        warnings,
    })
}

/// Parse an ASCII file exported with `export_cloud_ascii_with_scalars` (or any custom headered
/// whitespace/comma table) into typed `ScalarField`s preserving full `u64`/`i64`/`f64` precision.
pub fn load_ascii_scalar_fields(
    path: &Path,
    auto_valid_mask: bool,
) -> Result<BTreeMap<String, ScalarField>> {
    let raw = std::fs::read_to_string(path)?;
    let mut lines = raw
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with('#'));
    let Some(hdr_line) = lines.next() else {
        return Ok(BTreeMap::new());
    };
    let headers: Vec<String> = hdr_line
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect();
    let skip_names = [
        "x",
        "y",
        "z",
        "red",
        "green",
        "blue",
        "r",
        "g",
        "b",
        "intensity",
        "classification",
    ];
    let extra_cols: Vec<(usize, String)> = headers
        .iter()
        .enumerate()
        .filter(|(_, h)| !skip_names.contains(&h.to_ascii_lowercase().as_str()))
        .map(|(i, h)| (i, h.clone()))
        .collect();
    if extra_cols.is_empty() {
        return Ok(BTreeMap::new());
    }
    let mut cols: Vec<Vec<String>> = vec![Vec::new(); extra_cols.len()];
    for line in lines {
        let toks: Vec<&str> = line
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|s| !s.is_empty())
            .collect();
        for (ci, &(col_idx, _)) in extra_cols.iter().enumerate() {
            cols[ci].push(toks.get(col_idx).copied().unwrap_or("").to_string());
        }
    }
    let mut out = BTreeMap::new();
    for (ci, (_, name)) in extra_cols.into_iter().enumerate() {
        let vals = &cols[ci];
        let sv = if name.ends_with("_valid") && vals.iter().all(|s| s == "0" || s == "1") {
            ScalarValues::U8(Arc::new(
                vals.iter().map(|s| s.parse::<u8>().unwrap_or(0)).collect(),
            ))
        } else if vals.iter().all(|s| s.parse::<u64>().is_ok()) {
            ScalarValues::U64(Arc::new(
                vals.iter().map(|s| s.parse::<u64>().unwrap_or(0)).collect(),
            ))
        } else if vals.iter().all(|s| s.parse::<i64>().is_ok()) {
            ScalarValues::I64(Arc::new(
                vals.iter().map(|s| s.parse::<i64>().unwrap_or(0)).collect(),
            ))
        } else {
            ScalarValues::F64(Arc::new(
                vals.iter()
                    .map(|s| s.parse::<f64>().unwrap_or(f64::NAN))
                    .collect(),
            ))
        };
        out.insert(
            name.clone(),
            ScalarField::new(name, sv, None, None, None, None)?,
        );
    }
    if auto_valid_mask {
        attach_paired_valid_masks(&mut out);
    }
    Ok(out)
}
