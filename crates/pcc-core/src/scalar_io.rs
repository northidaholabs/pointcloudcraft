//! Lossless LAS 1.4 Extra Bytes (`data_type 0..=10`), PLY, and ASCII scalar-field I/O.

use crate::export::{
    create_sibling_tmp, point_matches_filters, remove_tmp_best_effort, rename_or_cleanup,
    validate_slice_bounds,
};
use crate::scalar_field::{
    is_valid_at, LasLayoutSlot, OpaqueExtraBytes, ScalarColormap, ScalarField, ScalarValues,
};
use crate::{PccError, PointCloud, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::io::BufWriter;
use std::path::Path;

use crate::scalar_las_vlr::{
    can_reuse_scalar_slot, transforms_fit_kept, validate_cloud_sidecar_lengths, validate_las_name,
    validate_mask_fill, EXTRA_BYTES_REC_LEN,
};
pub use crate::scalar_las_vlr::{
    parse_las_extra_bytes_vlr, LasExtraByteDesc, LasExtraChunkDecoder, LasPointAttrs,
};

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

pub type ExtractedLasScalars = (
    BTreeMap<String, ScalarField>,
    Option<OpaqueExtraBytes>,
    Vec<LasLayoutSlot>,
);

/// Decode contiguous raw LAS Extra Bytes (`row_stride` bytes/pt) into lossless
/// `ScalarField`s, `OpaqueExtraBytes`, and original descriptor layout via `LasExtraChunkDecoder`.
pub fn extract_las_scalar_fields(
    descs: &[LasExtraByteDesc],
    raw_extra_bytes: &[u8],
    row_stride: usize,
    auto_valid_mask: bool,
) -> Result<ExtractedLasScalars> {
    let n = raw_extra_bytes.len().checked_div(row_stride).unwrap_or(0);
    let mut dec = LasExtraChunkDecoder::new(descs, row_stride, n)?;
    dec.push_rows((0..n).map(|i| &raw_extra_bytes[i * row_stride..(i + 1) * row_stride]));
    dec.finish(auto_valid_mask)
}

fn check_las_name(name: &str) -> Result<()> {
    validate_las_name(name)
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
        if matches!(sv, ScalarValues::F32(_)) {
            dst.extend_from_slice(&f32::NAN.to_le_bytes());
        } else if matches!(sv, ScalarValues::F64(_)) {
            dst.extend_from_slice(&f64::NAN.to_le_bytes());
        } else if let Some(fv) = fill {
            match sv {
                ScalarValues::U8(_) => dst.push(fv as u8),
                ScalarValues::I8(_) => dst.push((fv as i8) as u8),
                ScalarValues::U16(_) => dst.extend_from_slice(&(fv as u16).to_le_bytes()),
                ScalarValues::I16(_) => dst.extend_from_slice(&(fv as i16).to_le_bytes()),
                ScalarValues::U32(_) => dst.extend_from_slice(&(fv as u32).to_le_bytes()),
                ScalarValues::I32(_) => dst.extend_from_slice(&(fv as i32).to_le_bytes()),
                ScalarValues::U64(_) => dst.extend_from_slice(&(fv as u64).to_le_bytes()),
                ScalarValues::I64(_) => dst.extend_from_slice(&(fv as i64).to_le_bytes()),
                ScalarValues::F32(_) | ScalarValues::F64(_) => unreachable!(),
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
    Opaque {
        opaque_offset: usize,
        byte_len: usize,
    },
    RawScalar {
        field: &'a ScalarField,
    },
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
    validate_cloud_sidecar_lengths(cloud)?;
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
    let mut plans = Vec::new();
    let mut emitted_names = BTreeSet::new();
    let mut used_out_names = BTreeSet::new();

    if let Some(m) = &cloud.las_roundtrip {
        let layout_ok = m.extra_layout.iter().all(|slot| match slot {
            LasLayoutSlot::Opaque {
                opaque_offset,
                byte_len,
                ..
            } => cloud
                .opaque_extra_bytes
                .as_ref()
                .is_some_and(|op| opaque_offset + byte_len <= op.bytes_per_point),
            LasLayoutSlot::Scalar {
                field_name,
                raw_record,
                channel,
                ..
            } => cloud.scalar_fields.get(field_name).is_some_and(|f| {
                can_reuse_scalar_slot(field_name, raw_record, *channel, f, &kept, opts)
            }),
        });
        if layout_ok {
            for slot in &m.extra_layout {
                match slot {
                    LasLayoutSlot::Opaque {
                        raw_record,
                        opaque_offset,
                        byte_len,
                    } => {
                        vlr_data.extend_from_slice(raw_record);
                        extra_len += byte_len;
                        plans.push(LasFieldPlan::Opaque {
                            opaque_offset: *opaque_offset,
                            byte_len: *byte_len,
                        });
                    }
                    LasLayoutSlot::Scalar {
                        field_name,
                        raw_record,
                        byte_len,
                        emit_vlr,
                        ..
                    } => {
                        if *emit_vlr {
                            vlr_data.extend_from_slice(raw_record);
                        }
                        extra_len += byte_len;
                        emitted_names.insert(field_name.as_str());
                        used_out_names.insert(field_name.clone());
                        plans.push(LasFieldPlan::RawScalar {
                            field: &cloud.scalar_fields[field_name],
                        });
                    }
                }
            }
        }
    }
    if plans.is_empty() {
        if let Some(op) = &cloud.opaque_extra_bytes {
            vlr_data.extend_from_slice(&op.raw_vlr_record);
            extra_len += op.bytes_per_point;
            plans.push(LasFieldPlan::Opaque {
                opaque_offset: 0,
                byte_len: op.bytes_per_point,
            });
        }
    }

    for field in cloud.scalar_fields.values() {
        if emitted_names.contains(field.name.as_str()) {
            continue;
        }
        let out_name = opts
            .rename_scalars
            .get(&field.name)
            .map(String::as_str)
            .unwrap_or(&field.name);
        check_las_name(out_name)?;
        if !used_out_names.insert(out_name.to_string()) {
            return Err(PccError::InvalidData(format!(
                "Duplicate exported scalar field name '{out_name}'"
            )));
        }
        let vm = field.valid_mask.as_deref().map(Vec::as_slice);
        let has_invalid = vm.is_some() && kept.iter().any(|&i| !is_valid_at(vm, i));
        let (options, nd_raw, fill, companion_valid) = if !has_invalid || field.values.is_float() {
            (0u8, [0u8; 8], None, false)
        } else if let Some(mf) = opts.mask_fill {
            validate_mask_fill(&field.values, mf, out_name)?;
            warnings.push(format!("mask_flattened: {out_name}"));
            (0u8, [0u8; 8], Some(mf), false)
        } else if let Some(sb) = canonical_sentinel_bytes(&field.values, &kept, vm) {
            (0x01u8, sb, None, false)
        } else {
            let vname = format!("{out_name}_valid");
            check_las_name(&vname)?;
            if !used_out_names.insert(vname.clone()) {
                return Err(PccError::InvalidData(format!(
                    "Generated companion field '{vname}' collides with an existing exported scalar field"
                )));
            }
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
    let bake_field = match &opts.bake_rgb {
        Some((n, cm, lo, hi)) => {
            let f = cloud.scalar_fields.get(n).ok_or_else(|| {
                PccError::InvalidData(format!(
                    "Cannot bake RGB: scalar field '{n}' not found on cloud"
                ))
            })?;
            Some((f, *cm, *lo, *hi))
        }
        None => None,
    };
    let need_rgb = cloud.has_rgb || bake_field.is_some();
    let (ver, fmt_id, transforms, attrs_src) = if let Some(m) = &cloud.las_roundtrip {
        let orig_has_color = las::point::Format::new(m.point_format_id)
            .map(|f| f.has_color)
            .unwrap_or(false);
        let (v, fid) = if bake_field.is_some() && !orig_has_color {
            ((1, 4), 7)
        } else {
            (m.version, m.point_format_id)
        };
        let t = if transforms_fit_kept(cloud, &kept, &m.transforms) {
            m.transforms
        } else {
            [(scale, offset[0]), (scale, offset[1]), (scale, offset[2])]
        };
        (
            v,
            fid,
            t,
            m.point_attrs
                .as_ref()
                .filter(|a| a.returns.len() == cloud.points.len()),
        )
    } else {
        (
            (1, 4),
            if need_rgb { 7 } else { 6 },
            [(scale, offset[0]), (scale, offset[1]), (scale, offset[2])],
            None,
        )
    };

    let mut builder = las::Builder::from(ver);
    let mut pf = las::point::Format::new(fmt_id)?;
    let write_rgb = pf.has_color;
    let write_gps = pf.has_gps_time;
    pf.is_compressed = is_laz;
    pf.extra_bytes = u16::try_from(extra_len).map_err(|_| {
        PccError::InvalidData("Combined Extra Bytes exceed LAS u16 record limit".into())
    })?;
    builder.point_format = pf;
    builder.transforms = las::Vector {
        x: las::Transform {
            scale: transforms[0].0,
            offset: transforms[0].1,
        },
        y: las::Transform {
            scale: transforms[1].0,
            offset: transforms[1].1,
        },
        z: las::Transform {
            scale: transforms[2].0,
            offset: transforms[2].1,
        },
    };
    builder.generating_software = "PointCloudCraft".into();
    let supports_evlr = ver >= (1, 4);
    builder.has_wkt_crs = supports_evlr && fmt_id >= 6;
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
            if !supports_evlr {
                return Err(PccError::InvalidData(
                    "OGC WKT VLR exceeds u16 limit on LAS < 1.4".into(),
                ));
            }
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
            if !supports_evlr {
                return Err(PccError::InvalidData(
                    "Extra Bytes VLR exceeds u16 limit on LAS < 1.4".into(),
                ));
            }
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
            for plan in &plans {
                match plan {
                    LasFieldPlan::Opaque {
                        opaque_offset,
                        byte_len,
                    } => {
                        if let Some(op) = &cloud.opaque_extra_bytes {
                            let s = i * op.bytes_per_point + opaque_offset;
                            extra.extend_from_slice(&op.data[s..s + byte_len]);
                        }
                    }
                    LasFieldPlan::RawScalar { field } => {
                        push_scalar_le(&mut extra, &field.values, i, false, &[0; 8], None);
                    }
                    LasFieldPlan::Scalar {
                        field,
                        nd_raw,
                        fill,
                        companion_valid,
                    } => {
                        let invalid =
                            !is_valid_at(field.valid_mask.as_deref().map(Vec::as_slice), i);
                        push_scalar_le(&mut extra, &field.values, i, invalid, nd_raw, *fill);
                        if *companion_valid {
                            extra.push(if invalid { 0 } else { 1 });
                        }
                    }
                }
            }
            let mut lpt = las::Point {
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
                gps_time: write_gps.then_some(0.0),
                nir: pf.has_nir.then_some(0),
                extra_bytes: extra,
                ..Default::default()
            };
            if let Some(a) = attrs_src {
                a.apply_to_point(i, &mut lpt, write_rgb && bake_field.is_none());
            }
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
    attach_paired_valid_masks, export_cloud_ascii_with_scalars, export_cloud_ply_with_scalars,
    load_ascii_scalar_fields, load_ascii_scalar_fields_with_mapping,
};
