//! LAS 1.4 Extra Bytes VLR descriptor parsing and byte-identical round-trip checks.

use crate::scalar_field::{is_valid_at, ScalarField};
use crate::scalar_io::{push_scalar_le, ScalarExportOptions};
use crate::PointCloud;

pub(crate) const EXTRA_BYTES_REC_LEN: usize = 192;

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
    pub emit_vlr: bool,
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
                    emit_vlr: true,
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
                    emit_vlr: true,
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
                        emit_vlr: ch == 0,
                    });
                    byte_offset += sz;
                }
            }
        }
    }
    out
}

pub(crate) fn can_reuse_scalar_slot(
    field_name: &str,
    raw_rec: &[u8; EXTRA_BYTES_REC_LEN],
    field: &ScalarField,
    kept: &[usize],
    opts: &ScalarExportOptions,
) -> bool {
    if opts.mask_fill.is_some() || opts.rename_scalars.contains_key(field_name) {
        return false;
    }
    let dt = raw_rec[2];
    let rec_opts = raw_rec[3];
    let rec_sc = ((rec_opts & 0x08) != 0)
        .then(|| f64::from_le_bytes(raw_rec[112..120].try_into().unwrap_or([0; 8])));
    let rec_of = ((rec_opts & 0x10) != 0)
        .then(|| f64::from_le_bytes(raw_rec[136..144].try_into().unwrap_or([0; 8])));
    if field.values.las_data_type() != dt
        || field.scale.map(f64::to_bits) != rec_sc.map(f64::to_bits)
        || field.offset.map(f64::to_bits) != rec_of.map(f64::to_bits)
    {
        return false;
    }
    let vm = field.valid_mask.as_deref().map(Vec::as_slice);
    let has_invalid = vm.is_some() && kept.iter().any(|&i| !is_valid_at(vm, i));
    if !has_invalid {
        return true;
    }
    if field.values.is_float() {
        let has_nd = (rec_opts & 0x01) != 0;
        let nd_raw: [u8; 8] = raw_rec[40..48].try_into().unwrap_or([0; 8]);
        return kept.iter().all(|&i| {
            if is_valid_at(vm, i) {
                return true;
            }
            match &field.values {
                crate::scalar_field::ScalarValues::F32(v) => {
                    !v[i].is_finite() || (has_nd && v[i].to_le_bytes() == nd_raw[0..4])
                }
                crate::scalar_field::ScalarValues::F64(v) => {
                    !v[i].is_finite() || (has_nd && v[i].to_le_bytes() == nd_raw)
                }
                _ => false,
            }
        });
    }
    (rec_opts & 0x01) != 0 && {
        let nd_raw: [u8; 8] = raw_rec[40..48].try_into().unwrap_or([0; 8]);
        kept.iter().all(|&i| {
            let mut b = Vec::with_capacity(8);
            push_scalar_le(&mut b, &field.values, i, false, &[0; 8], None);
            let eq = b.as_slice() == &nd_raw[..b.len()];
            if is_valid_at(vm, i) {
                !eq
            } else {
                eq
            }
        })
    }
}

pub(crate) fn transforms_fit_kept(cloud: &PointCloud, kept: &[usize], t: &[(f64, f64); 3]) -> bool {
    let o = cloud.origin_world;
    t.iter().all(|&(s, _)| s.is_finite() && s > 0.0)
        && kept.iter().all(|&i| {
            let p = &cloud.points[i].pos;
            let w = [o.x + p[0] as f64, o.y + p[1] as f64, o.z + p[2] as f64];
            (0..3).all(|k| {
                let q = ((w[k] - t[k].1) / t[k].0).round();
                q >= i32::MIN as f64 && q <= i32::MAX as f64
            })
        })
}
