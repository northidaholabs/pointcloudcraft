//! Lossless LAS 1.4 Extra Bytes (`data_type 0..=10`), PLY, and ASCII scalar-field I/O.

use crate::export::{
    create_sibling_tmp, point_matches_filters, remove_tmp_best_effort, rename_or_cleanup,
    validate_slice_bounds,
};
use crate::scalar_field::{
    is_valid_at, set_valid_bit, OpaqueExtraBytes, ScalarColormap, ScalarField, ScalarValues,
    MAX_LAS_EXTRA_NAME_BYTES,
};
use crate::{PccError, PointCloud, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::BufWriter;
use std::path::Path;
use std::sync::Arc;

const EXTRA_BYTES_REC_LEN: usize = 192;

/// Parsed LAS 1.4 Extra Bytes VLR descriptor (192 bytes per dimension).
#[derive(Debug, Clone)]
pub struct LasExtraByteDesc {
    pub data_type: u8,
    pub options: u8,
    pub name: String,
    pub byte_offset: usize,
    pub byte_len: usize,
    pub no_data_raw: [u8; 8],
    pub scale: Option<f64>,
    pub offset: Option<f64>,
    pub raw_record: Vec<u8>,
}

/// Options for scalar-aware LAS/LAZ/PLY/ASCII exports.
#[derive(Debug, Clone, Default)]
pub struct ScalarExportOptions {
    pub rename_scalars: BTreeMap<String, String>,
    pub mask_fill: Option<i128>,
    pub bake_rgb: Option<(String, ScalarColormap, f64, f64)>,
}

/// Report returned by scalar-aware exporters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScalarExportReport {
    pub point_count: usize,
    pub warnings: Vec<String>,
}

fn scalar_type_size(data_type: u8) -> usize {
    match data_type {
        1 | 2 => 1,
        3 | 4 => 2,
        5 | 6 | 9 => 4,
        7 | 8 | 10 => 8,
        _ => 0,
    }
}

fn parse_c_str(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).trim().to_string()
}

/// Parse `LASF_Spec` record_id 4 Extra Bytes descriptors from a LAS header.
pub fn parse_las_extra_bytes_vlr(header: &las::Header) -> Vec<LasExtraByteDesc> {
    let mut out = Vec::new();
    let mut byte_offset = 0usize;
    for vlr in header.vlrs().iter().chain(header.evlrs().iter()) {
        if !(vlr.user_id.eq_ignore_ascii_case("LASF_Spec") && vlr.record_id == 4) {
            continue;
        }
        let n_recs = vlr.data.len() / EXTRA_BYTES_REC_LEN;
        for r in 0..n_recs {
            let start = r * EXTRA_BYTES_REC_LEN;
            let rec = &vlr.data[start..start + EXTRA_BYTES_REC_LEN];
            let data_type = rec[2];
            let options = rec[3];
            let name = parse_c_str(&rec[4..36]);
            if data_type == 0 {
                let len = u16::from_le_bytes([rec[0], rec[1]]) as usize;
                let byte_len = if len > 0 {
                    len
                } else {
                    (options as usize).max(1)
                };
                out.push(LasExtraByteDesc {
                    data_type: 0,
                    options,
                    name,
                    byte_offset,
                    byte_len,
                    no_data_raw: [0; 8],
                    scale: None,
                    offset: None,
                    raw_record: rec.to_vec(),
                });
                byte_offset += byte_len;
                continue;
            }
            let elem_sz = scalar_type_size(data_type);
            if elem_sz > 0 {
                let no_data_raw: [u8; 8] = rec[40..48].try_into().unwrap_or([0; 8]);
                let scale = if (options & 0x08) != 0 {
                    Some(f64::from_le_bytes(
                        rec[112..120].try_into().unwrap_or([0; 8]),
                    ))
                } else {
                    None
                };
                let offset = if (options & 0x10) != 0 {
                    Some(f64::from_le_bytes(
                        rec[136..144].try_into().unwrap_or([0; 8]),
                    ))
                } else {
                    None
                };
                out.push(LasExtraByteDesc {
                    data_type,
                    options,
                    name,
                    byte_offset,
                    byte_len: elem_sz,
                    no_data_raw,
                    scale,
                    offset,
                    raw_record: rec.to_vec(),
                });
                byte_offset += elem_sz;
            } else if (11..=30).contains(&data_type) {
                let base_idx = (data_type - 11) % 10 + 1;
                let channels = (data_type - 11) / 10 + 2;
                let sz = scalar_type_size(base_idx);
                for ch in 0..channels {
                    let ch_name = format!("{name}_{ch}");
                    let mut no_data_raw = [0u8; 8];
                    let nd_off = 40 + (ch as usize) * 8;
                    if nd_off + 8 <= rec.len() {
                        no_data_raw.copy_from_slice(&rec[nd_off..nd_off + 8]);
                    }
                    let sc_off = 112 + (ch as usize) * 8;
                    let scale = ((options & 0x08) != 0 && sc_off + 8 <= rec.len()).then(|| {
                        f64::from_le_bytes(rec[sc_off..sc_off + 8].try_into().unwrap_or([0; 8]))
                    });
                    let of_off = 136 + (ch as usize) * 8;
                    let offset = ((options & 0x10) != 0 && of_off + 8 <= rec.len()).then(|| {
                        f64::from_le_bytes(rec[of_off..of_off + 8].try_into().unwrap_or([0; 8]))
                    });
                    out.push(LasExtraByteDesc {
                        data_type: base_idx,
                        options,
                        name: ch_name,
                        byte_offset,
                        byte_len: sz,
                        no_data_raw,
                        scale,
                        offset,
                        raw_record: rec.to_vec(),
                    });
                    byte_offset += sz;
                }
            }
        }
    }
    out
}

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

/// Decode raw LAS Extra Bytes point slices into lossless `ScalarField`s + `OpaqueExtraBytes`.
pub fn extract_las_scalar_fields(
    descs: &[LasExtraByteDesc],
    raw_rows: &[Vec<u8>],
    auto_valid_mask: bool,
) -> Result<(BTreeMap<String, ScalarField>, Option<OpaqueExtraBytes>)> {
    let n = raw_rows.len();
    let mut fields = BTreeMap::new();
    let mut opaque_data = Vec::new();
    let mut opaque_vlr = Vec::new();
    let mut opaque_bpp = 0usize;

    let opaque_descs: Vec<&LasExtraByteDesc> = descs.iter().filter(|d| d.data_type == 0).collect();
    if !opaque_descs.is_empty() {
        for d in &opaque_descs {
            opaque_bpp += d.byte_len;
            opaque_vlr.extend_from_slice(&d.raw_record);
        }
        opaque_data.reserve(n * opaque_bpp);
        for row in raw_rows {
            for d in &opaque_descs {
                if d.byte_offset + d.byte_len <= row.len() {
                    opaque_data.extend_from_slice(&row[d.byte_offset..d.byte_offset + d.byte_len]);
                } else {
                    opaque_data.extend(std::iter::repeat_n(0u8, d.byte_len));
                }
            }
        }
    }

    for d in descs {
        if d.data_type == 0 || d.name.is_empty() {
            continue;
        }
        let has_nd = (d.options & 0x01) != 0;
        let off = d.byte_offset;
        let mut mask = vec![0u8; n.div_ceil(8)];
        let mut any_invalid = false;
        macro_rules! read_col {
            ($ty:ty, $variant:ident, $from_le:expr, $nd_val:expr) => {{
                let mut col = Vec::with_capacity(n);
                let sz = std::mem::size_of::<$ty>();
                for (i, row) in raw_rows.iter().enumerate() {
                    let v: $ty = if off + sz <= row.len() {
                        $from_le(&row[off..off + sz])
                    } else {
                        Default::default()
                    };
                    if has_nd && v == $nd_val {
                        any_invalid = true;
                    } else {
                        set_valid_bit(&mut mask, i, true);
                    }
                    col.push(v);
                }
                ScalarValues::$variant(Arc::new(col))
            }};
        }
        let values = match d.data_type {
            1 => read_col!(u8, U8, |b: &[u8]| b[0], d.no_data_raw[0]),
            2 => read_col!(i8, I8, |b: &[u8]| b[0] as i8, d.no_data_raw[0] as i8),
            3 => read_col!(
                u16,
                U16,
                |b: &[u8]| u16::from_le_bytes(b.try_into().unwrap_or([0; 2])),
                u16::from_le_bytes(d.no_data_raw[0..2].try_into().unwrap_or([0; 2]))
            ),
            4 => read_col!(
                i16,
                I16,
                |b: &[u8]| i16::from_le_bytes(b.try_into().unwrap_or([0; 2])),
                i16::from_le_bytes(d.no_data_raw[0..2].try_into().unwrap_or([0; 2]))
            ),
            5 => read_col!(
                u32,
                U32,
                |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap_or([0; 4])),
                u32::from_le_bytes(d.no_data_raw[0..4].try_into().unwrap_or([0; 4]))
            ),
            6 => read_col!(
                i32,
                I32,
                |b: &[u8]| i32::from_le_bytes(b.try_into().unwrap_or([0; 4])),
                i32::from_le_bytes(d.no_data_raw[0..4].try_into().unwrap_or([0; 4]))
            ),
            7 => read_col!(
                u64,
                U64,
                |b: &[u8]| u64::from_le_bytes(b.try_into().unwrap_or([0; 8])),
                u64::from_le_bytes(d.no_data_raw)
            ),
            8 => read_col!(
                i64,
                I64,
                |b: &[u8]| i64::from_le_bytes(b.try_into().unwrap_or([0; 8])),
                i64::from_le_bytes(d.no_data_raw)
            ),
            9 => {
                let mut col = Vec::with_capacity(n);
                let nd = f32::from_le_bytes(d.no_data_raw[0..4].try_into().unwrap_or([0; 4]));
                for (i, row) in raw_rows.iter().enumerate() {
                    let v = if off + 4 <= row.len() {
                        f32::from_le_bytes(row[off..off + 4].try_into().unwrap_or([0; 4]))
                    } else {
                        f32::NAN
                    };
                    if !v.is_finite() || (has_nd && v.to_bits() == nd.to_bits()) {
                        any_invalid = true;
                    } else {
                        set_valid_bit(&mut mask, i, true);
                    }
                    col.push(v);
                }
                ScalarValues::F32(Arc::new(col))
            }
            10 => {
                let mut col = Vec::with_capacity(n);
                let nd = f64::from_le_bytes(d.no_data_raw);
                for (i, row) in raw_rows.iter().enumerate() {
                    let v = if off + 8 <= row.len() {
                        f64::from_le_bytes(row[off..off + 8].try_into().unwrap_or([0; 8]))
                    } else {
                        f64::NAN
                    };
                    if !v.is_finite() || (has_nd && v.to_bits() == nd.to_bits()) {
                        any_invalid = true;
                    } else {
                        set_valid_bit(&mut mask, i, true);
                    }
                    col.push(v);
                }
                ScalarValues::F64(Arc::new(col))
            }
            _ => continue,
        };
        let vm = any_invalid.then(|| Arc::new(mask));
        let sf = ScalarField::new(d.name.clone(), values, vm, d.scale, d.offset, None)?;
        fields.insert(d.name.clone(), sf);
    }

    if auto_valid_mask {
        attach_paired_valid_masks(&mut fields);
    }

    let opaque = (opaque_bpp > 0).then(|| OpaqueExtraBytes {
        bytes_per_point: opaque_bpp,
        data: Arc::new(opaque_data),
        raw_vlr_record: opaque_vlr,
    });
    Ok((fields, opaque))
}

fn check_las_name(name: &str) -> Result<()> {
    if name.len() > MAX_LAS_EXTRA_NAME_BYTES {
        return Err(PccError::InvalidData(format!(
            "Scalar field name '{name}' ({} bytes) exceeds LAS 1.4 Extra Bytes 32-byte limit. Pass --rename-scalar <old>=<new> or --mask-fill <int>.",
            name.len()
        )));
    }
    Ok(())
}

fn build_eb_record(
    data_type: u8,
    options: u8,
    name: &str,
    no_data_raw: [u8; 8],
    scale: Option<f64>,
    offset: Option<f64>,
) -> Vec<u8> {
    let mut rec = vec![0u8; EXTRA_BYTES_REC_LEN];
    rec[2] = data_type;
    let mut opts = options;
    if scale.is_some() {
        opts |= 0x08;
    }
    if offset.is_some() {
        opts |= 0x10;
    }
    rec[3] = opts;
    let nb = name.as_bytes();
    let copy_n = nb.len().min(32);
    rec[4..4 + copy_n].copy_from_slice(&nb[..copy_n]);
    rec[40..48].copy_from_slice(&no_data_raw);
    if let Some(sc) = scale {
        rec[112..120].copy_from_slice(&sc.to_le_bytes());
    }
    if let Some(of) = offset {
        rec[136..144].copy_from_slice(&of.to_le_bytes());
    }
    rec
}

fn canonical_sentinel_bytes(
    sv: &ScalarValues,
    indices: &[usize],
    vm: Option<&[u8]>,
) -> Option<[u8; 8]> {
    macro_rules! check_int {
        ($v:expr, $sent:expr) => {{
            let collides = indices
                .iter()
                .any(|&i| is_valid_at(vm, i) && $v[i] == $sent);
            if collides {
                None
            } else {
                let mut b = [0u8; 8];
                let sb = ($sent).to_le_bytes();
                b[..sb.len()].copy_from_slice(&sb);
                Some(b)
            }
        }};
    }
    match sv {
        ScalarValues::U8(v) => check_int!(v, u8::MAX),
        ScalarValues::I8(v) => check_int!(v, i8::MIN),
        ScalarValues::U16(v) => check_int!(v, u16::MAX),
        ScalarValues::I16(v) => check_int!(v, i16::MIN),
        ScalarValues::U32(v) => check_int!(v, u32::MAX),
        ScalarValues::I32(v) => check_int!(v, i32::MIN),
        ScalarValues::U64(v) => check_int!(v, u64::MAX),
        ScalarValues::I64(v) => check_int!(v, i64::MIN),
        ScalarValues::F32(_) | ScalarValues::F64(_) => None,
    }
}

pub(crate) fn push_scalar_le(
    dst: &mut Vec<u8>,
    sv: &ScalarValues,
    idx: usize,
    invalid: bool,
    nd_raw: &[u8; 8],
    fill: Option<i128>,
) {
    if invalid {
        if let Some(fv) = fill {
            match sv {
                ScalarValues::U8(_) => dst.push(fv as u8),
                ScalarValues::I8(_) => dst.push((fv as i8) as u8),
                ScalarValues::U16(_) => dst.extend_from_slice(&(fv as u16).to_le_bytes()),
                ScalarValues::I16(_) => dst.extend_from_slice(&(fv as i16).to_le_bytes()),
                ScalarValues::U32(_) => dst.extend_from_slice(&(fv as u32).to_le_bytes()),
                ScalarValues::I32(_) => dst.extend_from_slice(&(fv as i32).to_le_bytes()),
                ScalarValues::U64(_) => dst.extend_from_slice(&(fv as u64).to_le_bytes()),
                ScalarValues::I64(_) => dst.extend_from_slice(&(fv as i64).to_le_bytes()),
                ScalarValues::F32(_) => dst.extend_from_slice(&f32::NAN.to_le_bytes()),
                ScalarValues::F64(_) => dst.extend_from_slice(&f64::NAN.to_le_bytes()),
            }
        } else {
            let sz = sv.elem_size();
            dst.extend_from_slice(&nd_raw[..sz]);
        }
        return;
    }
    match sv {
        ScalarValues::U8(v) => dst.push(v[idx]),
        ScalarValues::I8(v) => dst.push(v[idx] as u8),
        ScalarValues::U16(v) => dst.extend_from_slice(&v[idx].to_le_bytes()),
        ScalarValues::I16(v) => dst.extend_from_slice(&v[idx].to_le_bytes()),
        ScalarValues::U32(v) => dst.extend_from_slice(&v[idx].to_le_bytes()),
        ScalarValues::I32(v) => dst.extend_from_slice(&v[idx].to_le_bytes()),
        ScalarValues::U64(v) => dst.extend_from_slice(&v[idx].to_le_bytes()),
        ScalarValues::I64(v) => dst.extend_from_slice(&v[idx].to_le_bytes()),
        ScalarValues::F32(v) => dst.extend_from_slice(&v[idx].to_le_bytes()),
        ScalarValues::F64(v) => dst.extend_from_slice(&v[idx].to_le_bytes()),
    }
}

enum LasFieldPlan<'a> {
    Scalar {
        field: &'a ScalarField,
        nd_raw: [u8; 8],
        fill: Option<i128>,
        companion_valid: bool,
    },
}

/// Export `cloud` atomically to LAS 1.4 / LAZ preserving all 10 `ScalarValues` variants,
/// lossless `no_data_bit` or `<name>_valid` fallback masks, and opaque `data_type 0` blocks.
pub fn export_cloud_las_laz_with_scalars(
    cloud: &PointCloud,
    out_path: &Path,
    class_mask: u32,
    slice_bounds: Option<([f32; 3], [f32; 3])>,
    opts: &ScalarExportOptions,
) -> Result<ScalarExportReport> {
    let ext = out_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let is_laz = match ext.as_str() {
        "laz" => true,
        "las" => false,
        _ => {
            return Err(PccError::InvalidData(format!(
                "Invalid LAS/LAZ export extension '{ext}'"
            )));
        }
    };
    validate_slice_bounds(slice_bounds)?;
    let origin = cloud.origin_world;
    let mut kept = Vec::new();
    let mut min_w = [f64::INFINITY; 3];
    let mut max_w = [f64::NEG_INFINITY; 3];
    for (i, pt) in cloud.points.iter().enumerate() {
        if !point_matches_filters(pt.pos, pt.classification(), class_mask, slice_bounds) {
            continue;
        }
        let w = [
            origin.x + pt.pos[0] as f64,
            origin.y + pt.pos[1] as f64,
            origin.z + pt.pos[2] as f64,
        ];
        for k in 0..3 {
            min_w[k] = min_w[k].min(w[k]);
            max_w[k] = max_w[k].max(w[k]);
        }
        kept.push(i);
    }
    if kept.is_empty() {
        return Err(PccError::InvalidData(
            "No points match the current class mask / slice filter".into(),
        ));
    }

    let mut warnings = Vec::new();
    let mut vlr_data = Vec::new();
    let mut extra_len = 0usize;
    if let Some(op) = &cloud.opaque_extra_bytes {
        vlr_data.extend_from_slice(&op.raw_vlr_record);
        extra_len += op.bytes_per_point;
    }

    let mut plans = Vec::new();
    for field in cloud.scalar_fields.values() {
        let out_name = opts
            .rename_scalars
            .get(&field.name)
            .map(String::as_str)
            .unwrap_or(&field.name);
        check_las_name(out_name)?;
        let vm = field.valid_mask.as_deref().map(Vec::as_slice);
        let has_invalid = vm.is_some() && kept.iter().any(|&i| !is_valid_at(vm, i));
        let (options, nd_raw, fill, companion_valid) = if !has_invalid || field.values.is_float() {
            (0u8, [0u8; 8], None, false)
        } else if let Some(mf) = opts.mask_fill {
            warnings.push(format!("mask_flattened: {out_name}"));
            (0u8, [0u8; 8], Some(mf), false)
        } else if let Some(sb) = canonical_sentinel_bytes(&field.values, &kept, vm) {
            (0x01u8, sb, None, false)
        } else {
            let vname = format!("{out_name}_valid");
            check_las_name(&vname)?;
            (0u8, [0u8; 8], Some(0), true)
        };
        vlr_data.extend_from_slice(&build_eb_record(
            field.values.las_data_type(),
            options,
            out_name,
            nd_raw,
            field.scale,
            field.offset,
        ));
        extra_len += field.values.elem_size();
        if companion_valid {
            let vname = format!("{out_name}_valid");
            vlr_data.extend_from_slice(&build_eb_record(1, 0, &vname, [0; 8], None, None));
            extra_len += 1;
        }
        plans.push(LasFieldPlan::Scalar {
            field,
            nd_raw,
            fill,
            companion_valid,
        });
    }

    let offset = [
        (min_w[0] + max_w[0]) * 0.5,
        (min_w[1] + max_w[1]) * 0.5,
        (min_w[2] + max_w[2]) * 0.5,
    ];
    let max_half = ((max_w[0] - min_w[0]) * 0.5)
        .max((max_w[1] - min_w[1]) * 0.5)
        .max((max_w[2] - min_w[2]) * 0.5);
    let scale = if max_half <= 2_000_000.0 {
        0.001
    } else {
        (max_half / 2_000_000_000.0).max(0.001)
    };
    let bake_field = opts
        .bake_rgb
        .as_ref()
        .and_then(|(n, cm, lo, hi)| cloud.scalar_fields.get(n).map(|f| (f, *cm, *lo, *hi)));
    let write_rgb = cloud.has_rgb || bake_field.is_some();

    let mut builder = las::Builder::from((1, 4));
    let mut pf = las::point::Format::new(if write_rgb { 7 } else { 6 })?;
    pf.is_compressed = is_laz;
    pf.extra_bytes = u16::try_from(extra_len).map_err(|_| {
        PccError::InvalidData("Combined Extra Bytes exceed LAS u16 record limit".into())
    })?;
    builder.point_format = pf;
    builder.transforms = las::Vector {
        x: las::Transform {
            scale,
            offset: offset[0],
        },
        y: las::Transform {
            scale,
            offset: offset[1],
        },
        z: las::Transform {
            scale,
            offset: offset[2],
        },
    };
    builder.generating_software = "PointCloudCraft".into();
    builder.has_wkt_crs = true;
    if let Some(wkt) = cloud.crs.wkt.as_deref().filter(|w| !w.trim().is_empty()) {
        let mut data = wkt.as_bytes().to_vec();
        data.push(0);
        let vlr = las::Vlr {
            user_id: "LASF_Projection".into(),
            record_id: 2112,
            description: "OGC WKT".into(),
            data,
        };
        if vlr.data.len() > u16::MAX as usize {
            builder.evlrs.push(vlr);
        } else {
            builder.vlrs.push(vlr);
        }
    }
    if !vlr_data.is_empty() {
        let vlr = las::Vlr {
            user_id: "LASF_Spec".into(),
            record_id: 4,
            description: "Extra Bytes".into(),
            data: vlr_data,
        };
        if vlr.data.len() > u16::MAX as usize {
            builder.evlrs.push(vlr);
        } else {
            builder.vlrs.push(vlr);
        }
    }

    let header = builder.into_header()?;
    let (tmp_path, file) = create_sibling_tmp(out_path)?;
    let mut writer = match las::Writer::new(BufWriter::new(file), header) {
        Ok(w) => w,
        Err(e) => {
            remove_tmp_best_effort(&tmp_path);
            return Err(e.into());
        }
    };
    let write_res: Result<()> = (|| {
        for &i in &kept {
            let pt = &cloud.points[i];
            let rgba = if let Some((bf, cm, lo, hi)) = bake_field {
                let span = (hi - lo).max(1e-12);
                match bf.physical_value(i) {
                    Some(v) => cm.sample_rgba(((v - lo) / span) as f32),
                    None => [80, 84, 92, 255],
                }
            } else {
                pt.rgba
            };
            let mut extra = Vec::with_capacity(extra_len);
            if let Some(op) = &cloud.opaque_extra_bytes {
                let s = i * op.bytes_per_point;
                extra.extend_from_slice(&op.data[s..s + op.bytes_per_point]);
            }
            for plan in &plans {
                let LasFieldPlan::Scalar {
                    field,
                    nd_raw,
                    fill,
                    companion_valid,
                } = plan;
                let invalid = !is_valid_at(field.valid_mask.as_deref().map(Vec::as_slice), i);
                push_scalar_le(&mut extra, &field.values, i, invalid, nd_raw, *fill);
                if *companion_valid {
                    extra.push(if invalid { 0 } else { 1 });
                }
            }
            let lpt = las::Point {
                x: origin.x + pt.pos[0] as f64,
                y: origin.y + pt.pos[1] as f64,
                z: origin.z + pt.pos[2] as f64,
                intensity: pt.raw_intensity(),
                classification: las::point::Classification::new(pt.classification())
                    .unwrap_or(las::point::Classification::Unclassified),
                color: write_rgb.then(|| {
                    las::Color::new(
                        (rgba[0] as u16) * 257,
                        (rgba[1] as u16) * 257,
                        (rgba[2] as u16) * 257,
                    )
                }),
                gps_time: Some(0.0),
                extra_bytes: extra,
                ..Default::default()
            };
            writer.write_point(lpt)?;
        }
        writer.close()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        drop(writer);
        remove_tmp_best_effort(&tmp_path);
        return Err(e);
    }
    rename_or_cleanup(&tmp_path, out_path)?;
    Ok(ScalarExportReport {
        point_count: kept.len(),
        warnings,
    })
}

pub use crate::scalar_text_io::{
    export_cloud_ascii_with_scalars, export_cloud_ply_with_scalars, load_ascii_scalar_fields,
};
