//! PLY and ASCII lossless scalar-field export/import helpers.

use crate::ascii_parse::{
    is_comment_or_empty, parse_ascii_f64, split_ascii_line, AsciiColumnRole, AsciiDelimiter,
    AsciiMapping,
};
use crate::export::{create_sibling_tmp, remove_tmp_best_effort, rename_or_cleanup};
use crate::scalar_field::{is_valid_at, set_valid_bit, ScalarField, ScalarValues};
use crate::scalar_io::{push_scalar_le, ScalarExportOptions, ScalarExportReport};
use crate::scalar_las_vlr::{
    validate_cloud_sidecar_lengths, validate_mask_fill, validate_text_scalar_name,
};
use crate::{PccError, PointCloud, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

/// Re-attach companion `<name>_valid` (`U8`, values strictly in `{0, 1}`) columns as `valid_mask`.
pub fn attach_paired_valid_masks(fields: &mut BTreeMap<String, ScalarField>) {
    let candidates: Vec<(String, String)> = fields
        .keys()
        .filter_map(|k| {
            let base = k.strip_suffix("_valid")?;
            if fields.contains_key(base) {
                if let Some(ScalarValues::U8(v)) = fields.get(k).map(|f| &f.values) {
                    if v.iter().all(|&b| b <= 1) {
                        return Some((base.to_string(), k.clone()));
                    }
                }
            }
            None
        })
        .collect();
    for (base, vkey) in candidates {
        let Some(vf) = fields.remove(&vkey) else {
            continue;
        };
        let ScalarValues::U8(vbytes) = vf.values else {
            continue;
        };
        let Some(bf) = fields.remove(&base) else {
            continue;
        };
        let n = bf.values.len();
        if vbytes.len() != n {
            fields.insert(base, bf);
            continue;
        }
        let mut mask = vec![0u8; n.div_ceil(8)];
        let mut any_invalid = false;
        for (i, &flag) in vbytes.iter().enumerate() {
            if flag == 1 {
                set_valid_bit(&mut mask, i, true);
            } else {
                any_invalid = true;
            }
        }
        let vm = any_invalid.then(|| Arc::new(mask));
        if let Ok(rebuilt) = ScalarField::new(bf.name, bf.values, vm, bf.scale, bf.offset, bf.unit)
        {
            fields.insert(base, rebuilt);
        }
    }
}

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

fn write_ascii_float(w: &mut impl Write, v: f64) -> std::io::Result<()> {
    if !v.is_finite() {
        return write!(w, " NaN");
    }
    let s = format!("{v}");
    if s.contains(['.', 'e', 'E']) {
        write!(w, " {s}")
    } else {
        write!(w, " {s}.0")
    }
}

/// Export `cloud` atomically to binary little-endian PLY with lossless companion `<name>_valid`.
pub fn export_cloud_ply_with_scalars(
    cloud: &PointCloud,
    out_path: &Path,
    opts: &ScalarExportOptions,
) -> Result<ScalarExportReport> {
    validate_cloud_sidecar_lengths(cloud)?;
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
    let mut used_names: BTreeSet<String> = ["x", "y", "z", "red", "green", "blue", "r", "g", "b"]
        .into_iter()
        .map(String::from)
        .collect();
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
        validate_text_scalar_name(oname)?;
        if !used_names.insert(oname.to_string()) {
            return Err(PccError::InvalidData(format!(
                "Duplicate or reserved PLY scalar field name '{oname}'"
            )));
        }
        let need_valid = !f.values.is_float() && !f.is_fully_valid() && opts.mask_fill.is_none();
        if !f.values.is_float() && !f.is_fully_valid() {
            if let Some(mf) = opts.mask_fill {
                validate_mask_fill(&f.values, mf, oname)?;
                warnings.push(format!("mask_flattened: {oname}"));
            }
        }
        let ty = if f.scale.is_some() || f.offset.is_some() {
            "float64"
        } else {
            ply_type_name(&f.values)
        };
        header.push_str(&format!("property {ty} {oname}\n"));
        if need_valid {
            let vname = format!("{oname}_valid");
            validate_text_scalar_name(&vname)?;
            if !used_names.insert(vname.clone()) {
                return Err(PccError::InvalidData(format!(
                    "Generated companion field '{vname}' collides with an existing PLY property"
                )));
            }
            header.push_str(&format!("property uint8 {vname}\n"));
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
    validate_cloud_sidecar_lengths(cloud)?;
    let mut warnings = Vec::new();
    if cloud.opaque_extra_bytes.is_some() {
        warnings.push("opaque_extra_bytes_skipped: ASCII does not support LAS data_type 0".into());
    }
    let n = cloud.points.len();
    let (tmp_path, file) = create_sibling_tmp(out_path)?;
    let mut w = BufWriter::new(file);
    let mut used_names: BTreeSet<String> = [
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
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let mut cols: Vec<(&ScalarField, bool)> = Vec::new();
    let mut hdr = String::from("x y z");
    for f in cloud.scalar_fields.values() {
        let oname = opts
            .rename_scalars
            .get(&f.name)
            .map(String::as_str)
            .unwrap_or(&f.name);
        validate_text_scalar_name(oname)?;
        if !used_names.insert(oname.to_ascii_lowercase()) {
            return Err(PccError::InvalidData(format!(
                "Duplicate or reserved ASCII scalar field name '{oname}'"
            )));
        }
        let need_valid = !f.values.is_float() && !f.is_fully_valid() && opts.mask_fill.is_none();
        if !f.values.is_float() && !f.is_fully_valid() {
            if let Some(mf) = opts.mask_fill {
                validate_mask_fill(&f.values, mf, oname)?;
                warnings.push(format!("mask_flattened: {oname}"));
            }
        }
        hdr.push(' ');
        hdr.push_str(oname);
        if need_valid {
            let vname = format!("{oname}_valid");
            validate_text_scalar_name(&vname)?;
            if !used_names.insert(vname.to_ascii_lowercase()) {
                return Err(PccError::InvalidData(format!(
                    "Generated companion field '{vname}' collides with an existing ASCII column"
                )));
            }
            hdr.push(' ');
            hdr.push_str(&vname);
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
                        Some(v) => write_ascii_float(&mut w, v)?,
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
                        ScalarValues::F32(v) => write_ascii_float(&mut w, f64::from(v[i]))?,
                        ScalarValues::F64(v) => write_ascii_float(&mut w, v[i])?,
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

struct ColAccum {
    kind: ColKind,
    mask: Vec<u8>,
    any_invalid: bool,
    widened_lossy_f64: bool,
    count: usize,
}

enum ColKind {
    U64 { vals: Vec<u64>, all_zero_one: bool },
    I64(Vec<i64>),
    F64(Vec<f64>),
}

impl ColAccum {
    fn new() -> Self {
        Self {
            kind: ColKind::U64 {
                vals: Vec::new(),
                all_zero_one: true,
            },
            mask: Vec::new(),
            any_invalid: false,
            widened_lossy_f64: false,
            count: 0,
        }
    }

    fn record_slot(&mut self, valid: bool) {
        let idx = self.count;
        self.count += 1;
        if idx.is_multiple_of(8) {
            self.mask.push(0);
        }
        if valid {
            set_valid_bit(&mut self.mask, idx, true);
        } else {
            self.any_invalid = true;
        }
    }

    fn push_str(&mut self, s: &str, decimal_comma: bool) -> bool {
        let trimmed = s.trim();
        let ok = match &mut self.kind {
            ColKind::U64 { vals, all_zero_one } => {
                if let Ok(u) = trimmed.parse::<u64>() {
                    if u > 1 {
                        *all_zero_one = false;
                    }
                    vals.push(u);
                    true
                } else if let Ok(iv) = trimmed.parse::<i64>() {
                    if vals.iter().all(|&u| u <= i64::MAX as u64) {
                        let mut out: Vec<i64> = vals.iter().map(|&u| u as i64).collect();
                        out.push(iv);
                        self.kind = ColKind::I64(out);
                        true
                    } else {
                        // Preserve existing > i64::MAX u64 values losslessly; mask this row instead.
                        vals.push(0);
                        false
                    }
                } else if let Ok(fv) = parse_ascii_f64(trimmed, decimal_comma) {
                    if fv.is_finite() {
                        if vals.iter().any(|&u| u > (1u64 << 53)) {
                            self.widened_lossy_f64 = true;
                        }
                        let mut out: Vec<f64> = vals.iter().map(|&u| u as f64).collect();
                        out.push(fv);
                        self.kind = ColKind::F64(out);
                        true
                    } else {
                        vals.push(0);
                        false
                    }
                } else {
                    // Missing/unparseable cell: keep U64 intact and mask this row invalid.
                    vals.push(0);
                    false
                }
            }
            ColKind::I64(vals) => {
                if let Ok(iv) = trimmed.parse::<i64>() {
                    vals.push(iv);
                    true
                } else if let Ok(fv) = parse_ascii_f64(trimmed, decimal_comma) {
                    if fv.is_finite() {
                        if vals.iter().any(|&i| i.unsigned_abs() > (1u64 << 53)) {
                            self.widened_lossy_f64 = true;
                        }
                        let mut out: Vec<f64> = vals.iter().map(|&i| i as f64).collect();
                        out.push(fv);
                        self.kind = ColKind::F64(out);
                        true
                    } else {
                        vals.push(0);
                        false
                    }
                } else {
                    vals.push(0);
                    false
                }
            }
            ColKind::F64(vals) => {
                let (fv, ok) = parse_opt_f64(trimmed, decimal_comma);
                vals.push(fv);
                ok && fv.is_finite()
            }
        };
        self.record_slot(ok);
        ok
    }

    fn push_missing(&mut self) {
        match &mut self.kind {
            ColKind::U64 { vals, .. } => vals.push(0),
            ColKind::I64(vals) => vals.push(0),
            ColKind::F64(vals) => vals.push(f64::NAN),
        }
        self.record_slot(false);
    }

    fn into_parts(self, name: &str) -> (ScalarValues, Option<Arc<Vec<u8>>>) {
        let sv = match self.kind {
            ColKind::U64 { vals, all_zero_one } => {
                if name.ends_with("_valid") && all_zero_one && !self.any_invalid {
                    ScalarValues::U8(Arc::new(vals.into_iter().map(|u| u as u8).collect()))
                } else {
                    ScalarValues::U64(Arc::new(vals))
                }
            }
            ColKind::I64(vals) => ScalarValues::I64(Arc::new(vals)),
            ColKind::F64(vals) => ScalarValues::F64(Arc::new(vals)),
        };
        let vm = self.any_invalid.then(|| Arc::new(self.mask));
        (sv, vm)
    }
}

fn parse_opt_f64(token: &str, decimal_comma: bool) -> (f64, bool) {
    if token.is_empty() {
        return (f64::NAN, false);
    }
    if token.eq_ignore_ascii_case("nan") {
        return (f64::NAN, true);
    }
    match parse_ascii_f64(token, decimal_comma) {
        Ok(v) => (v, true),
        Err(_) => (f64::NAN, false),
    }
}

/// Stream an ASCII file exported with `export_cloud_ascii_with_scalars` (or any custom headered
/// whitespace/comma table) into typed `ScalarField`s without buffering raw strings in memory.
pub fn load_ascii_scalar_fields(
    path: &Path,
    auto_valid_mask: bool,
) -> Result<BTreeMap<String, ScalarField>> {
    let (fields, _) = load_ascii_scalar_fields_with_mapping(path, None, auto_valid_mask)?;
    Ok(fields)
}

/// Streaming headered ASCII scalar-field reader honoring an explicit `AsciiMapping`.
/// Mapped coordinate/color/intensity/classification columns are excluded, and malformed rows or
/// scalar cells produce structured warnings instead of dropping all scalar fields.
pub fn load_ascii_scalar_fields_with_mapping(
    path: &Path,
    mapping: Option<&AsciiMapping>,
    auto_valid_mask: bool,
) -> Result<(BTreeMap<String, ScalarField>, Vec<String>)> {
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(64 * 1024, file);
    let mut warnings = Vec::new();
    let delimiter = mapping.map(|m| m.delimiter);
    let decimal_comma = mapping.is_some_and(|m| m.decimal_comma);
    let skip_lines = mapping.map(|m| m.skip_lines).unwrap_or(0);

    let mut headers: Vec<String> = Vec::new();
    let mut extra_cols: Vec<(usize, String)> = Vec::new();
    let mut accums: Vec<ColAccum> = Vec::new();
    let mut bad_cells: Vec<usize> = Vec::new();
    let mut skipped_rows = 0usize;
    let mut line_no = 0usize;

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
    let split_line = |line: &str| -> Vec<String> {
        match delimiter {
            Some(d) => split_ascii_line(line, d),
            None => line
                .split(|c: char| c.is_whitespace() || c == ',')
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect(),
        }
    };

    let hdr_is_explicit = mapping.is_some_and(|m| m.has_header && m.skip_lines > 0);
    for line_res in reader.lines() {
        line_no += 1;
        let line = line_res?;
        if hdr_is_explicit && line_no < skip_lines {
            continue;
        }
        if is_comment_or_empty(&line) {
            continue;
        }
        if headers.is_empty() {
            headers = split_line(&line);
            extra_cols = headers
                .iter()
                .enumerate()
                .filter(|(i, h)| {
                    if let Some(m) = mapping {
                        if let Some(role) = m.columns.get(*i) {
                            if *role != AsciiColumnRole::Ignore {
                                return false;
                            }
                        }
                        true
                    } else {
                        !skip_names.contains(&h.to_ascii_lowercase().as_str())
                    }
                })
                .map(|(i, h)| (i, h.clone()))
                .collect();
            accums = (0..extra_cols.len()).map(|_| ColAccum::new()).collect();
            bad_cells = vec![0; extra_cols.len()];
            if extra_cols.is_empty() {
                return Ok((BTreeMap::new(), warnings));
            }
            continue;
        }
        if mapping.is_some() && line_no <= skip_lines {
            continue;
        }
        let toks = match delimiter {
            Some(AsciiDelimiter::Comma) => line.split(',').map(str::trim).collect::<Vec<&str>>(),
            Some(AsciiDelimiter::Semicolon) => {
                line.split(';').map(str::trim).collect::<Vec<&str>>()
            }
            Some(AsciiDelimiter::Tab) => line.split('\t').map(str::trim).collect::<Vec<&str>>(),
            Some(AsciiDelimiter::Whitespace) => line.split_whitespace().collect::<Vec<&str>>(),
            None => line
                .split(|c: char| c.is_whitespace() || c == ',')
                .filter(|s| !s.is_empty())
                .collect::<Vec<&str>>(),
        };
        if let Some(m) = mapping {
            if crate::ascii_io::parse_mapped_row(&line, m, line_no).is_err() {
                skipped_rows += 1;
                continue;
            }
        }
        for (ci, &(col_idx, _)) in extra_cols.iter().enumerate() {
            match toks.get(col_idx) {
                Some(tok) => {
                    if !accums[ci].push_str(tok, decimal_comma) {
                        bad_cells[ci] += 1;
                    }
                }
                None => {
                    accums[ci].push_missing();
                    bad_cells[ci] += 1;
                }
            }
        }
    }

    if skipped_rows > 0 {
        warnings.push(format!(
            "malformed_ascii_row_skipped: {skipped_rows} row(s) skipped while loading scalar fields"
        ));
    }
    let mut out = BTreeMap::new();
    for ((_, name), (acc, bad)) in extra_cols
        .into_iter()
        .zip(accums.into_iter().zip(bad_cells))
    {
        if bad > 0 {
            warnings.push(format!(
                "malformed_scalar_value_masked: {name} ({bad} row(s))"
            ));
        }
        if acc.widened_lossy_f64 {
            warnings.push(format!("scalar_type_widened_to_f64: {name}"));
        }
        let (sv, vm) = acc.into_parts(&name);
        out.insert(
            name.clone(),
            ScalarField::new(name, sv, vm, None, None, None)?,
        );
    }
    if auto_valid_mask {
        attach_paired_valid_masks(&mut out);
    }
    Ok((out, warnings))
}
