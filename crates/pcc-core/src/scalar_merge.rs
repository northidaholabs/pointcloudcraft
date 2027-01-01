//! Lossless-by-default heterogeneous scalar-field merge rules.

use crate::scalar_field::{is_valid_at, set_valid_bit, ScalarField, ScalarValues};
use crate::{PccError, PointCloud, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Options controlling heterogeneous scalar-field merges in `scene::merge_clouds`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScalarMergeOptions {
    pub allow_lossy_scalar_widen: bool,
}

fn common_scale_offset(fields: &[&ScalarField]) -> bool {
    let f0 = fields[0];
    fields.iter().all(|f| {
        f.scale.map(f64::to_bits) == f0.scale.map(f64::to_bits)
            && f.offset.map(f64::to_bits) == f0.offset.map(f64::to_bits)
    })
}

fn common_unit(fields: &[&ScalarField]) -> Option<(Option<String>, Option<String>)> {
    let norm = |u: &Option<String>| u.as_deref().map(|s| s.trim().to_ascii_lowercase());
    let u0 = norm(&fields[0].unit);
    for f in &fields[1..] {
        let ui = norm(&f.unit);
        if ui != u0 {
            return Some((fields[0].unit.clone(), f.unit.clone()));
        }
    }
    None
}

fn merge_integer_kind(fields: &[&ScalarField]) -> Option<u8> {
    let mut signed = None;
    let mut max_code = 0u8;
    for f in fields {
        let dt = f.values.las_data_type();
        match dt {
            1 | 3 | 5 | 7 => {
                if signed == Some(true) {
                    return None;
                }
                signed = Some(false);
                max_code = max_code.max(dt);
            }
            2 | 4 | 6 | 8 => {
                if signed == Some(false) {
                    return None;
                }
                signed = Some(true);
                max_code = max_code.max(dt);
            }
            _ => return None,
        }
    }
    Some(max_code)
}

fn concat_same_or_widened(
    name: &str,
    target_dt: u8,
    clouds: &[&PointCloud],
    scale: Option<f64>,
    offset: Option<f64>,
    unit: Option<String>,
) -> Result<(ScalarField, bool)> {
    let total: usize = clouds.iter().map(|c| c.points.len()).sum();
    let mut mask = vec![0u8; total.div_ceil(8)];
    let mut any_missing = false;
    let mut cursor = 0usize;

    macro_rules! build_int {
        ($ty:ty, $variant:ident, $cast:expr) => {{
            let mut dst: Vec<$ty> = Vec::with_capacity(total);
            for c in clouds {
                let len = c.points.len();
                if let Some(f) = c.scalar_fields.get(name) {
                    let fm = f.valid_mask.as_deref().map(Vec::as_slice);
                    for i in 0..len {
                        let v: $ty = $cast(&f.values, i);
                        dst.push(v);
                        if is_valid_at(fm, i) {
                            set_valid_bit(&mut mask, cursor + i, true);
                        } else {
                            any_missing = true;
                        }
                    }
                } else {
                    dst.extend(std::iter::repeat_n(0 as $ty, len));
                    any_missing = true;
                }
                cursor += len;
            }
            ScalarValues::$variant(Arc::new(dst))
        }};
    }

    let values = match target_dt {
        1 => build_int!(u8, U8, |sv: &ScalarValues, i| match sv {
            ScalarValues::U8(v) => v[i],
            _ => 0,
        }),
        2 => build_int!(i8, I8, |sv: &ScalarValues, i| match sv {
            ScalarValues::I8(v) => v[i],
            _ => 0,
        }),
        3 => build_int!(u16, U16, |sv: &ScalarValues, i| match sv {
            ScalarValues::U8(v) => v[i] as u16,
            ScalarValues::U16(v) => v[i],
            _ => 0,
        }),
        4 => build_int!(i16, I16, |sv: &ScalarValues, i| match sv {
            ScalarValues::I8(v) => v[i] as i16,
            ScalarValues::I16(v) => v[i],
            _ => 0,
        }),
        5 => build_int!(u32, U32, |sv: &ScalarValues, i| match sv {
            ScalarValues::U8(v) => v[i] as u32,
            ScalarValues::U16(v) => v[i] as u32,
            ScalarValues::U32(v) => v[i],
            _ => 0,
        }),
        6 => build_int!(i32, I32, |sv: &ScalarValues, i| match sv {
            ScalarValues::I8(v) => v[i] as i32,
            ScalarValues::I16(v) => v[i] as i32,
            ScalarValues::I32(v) => v[i],
            _ => 0,
        }),
        7 => build_int!(u64, U64, |sv: &ScalarValues, i| match sv {
            ScalarValues::U8(v) => v[i] as u64,
            ScalarValues::U16(v) => v[i] as u64,
            ScalarValues::U32(v) => v[i] as u64,
            ScalarValues::U64(v) => v[i],
            _ => 0,
        }),
        8 => build_int!(i64, I64, |sv: &ScalarValues, i| match sv {
            ScalarValues::I8(v) => v[i] as i64,
            ScalarValues::I16(v) => v[i] as i64,
            ScalarValues::I32(v) => v[i] as i64,
            ScalarValues::I64(v) => v[i],
            _ => 0,
        }),
        9 => {
            let mut dst = Vec::with_capacity(total);
            for c in clouds {
                let len = c.points.len();
                if let Some(f) = c.scalar_fields.get(name) {
                    let fm = f.valid_mask.as_deref().map(Vec::as_slice);
                    for i in 0..len {
                        let v = match &f.values {
                            ScalarValues::F32(v) => v[i],
                            _ => f.values.get_raw_f64(i) as f32,
                        };
                        dst.push(v);
                        if is_valid_at(fm, i) && v.is_finite() {
                            set_valid_bit(&mut mask, cursor + i, true);
                        } else {
                            any_missing = true;
                        }
                    }
                } else {
                    dst.extend(std::iter::repeat_n(f32::NAN, len));
                    any_missing = true;
                }
                cursor += len;
            }
            ScalarValues::F32(Arc::new(dst))
        }
        _ => {
            let mut dst = Vec::with_capacity(total);
            for c in clouds {
                let len = c.points.len();
                if let Some(f) = c.scalar_fields.get(name) {
                    let fm = f.valid_mask.as_deref().map(Vec::as_slice);
                    let use_phys = scale.is_none() && offset.is_none();
                    for i in 0..len {
                        let v = if use_phys {
                            f.values.get_raw_f64(i) * f.scale.unwrap_or(1.0)
                                + f.offset.unwrap_or(0.0)
                        } else {
                            f.values.get_raw_f64(i)
                        };
                        dst.push(v);
                        if is_valid_at(fm, i) && v.is_finite() {
                            set_valid_bit(&mut mask, cursor + i, true);
                        } else {
                            any_missing = true;
                        }
                    }
                } else {
                    dst.extend(std::iter::repeat_n(f64::NAN, len));
                    any_missing = true;
                }
                cursor += len;
            }
            ScalarValues::F64(Arc::new(dst))
        }
    };
    let vm = any_missing.then(|| Arc::new(mask));
    let field = ScalarField::new(name.to_string(), values, vm, scale, offset, unit)?;
    Ok((field, any_missing))
}

/// Merge scalar fields across multiple clouds using lossless-by-default rules.
pub fn merge_scalar_fields(
    clouds: &[&PointCloud],
    opts: ScalarMergeOptions,
) -> Result<(BTreeMap<String, ScalarField>, Vec<String>)> {
    for c in clouds {
        crate::scalar_las_vlr::validate_cloud_sidecar_lengths(c)?;
    }
    let mut names = BTreeMap::<String, ()>::new();
    for c in clouds {
        for k in c.scalar_fields.keys() {
            names.insert(k.clone(), ());
        }
    }
    let mut merged = BTreeMap::new();
    let mut warnings = Vec::new();
    if clouds.iter().any(|c| c.opaque_extra_bytes.is_some()) {
        warnings.push(
            "opaque_extra_bytes_dropped: merged clouds do not preserve LAS data_type 0 blocks"
                .into(),
        );
    }
    for name in names.keys() {
        let present: Vec<&ScalarField> = clouds
            .iter()
            .filter_map(|c| c.scalar_fields.get(name))
            .collect();
        if let Some((u0, u1)) = common_unit(&present) {
            return Err(PccError::InvalidData(format!(
                "Scalar field '{name}' has differing units across merged clouds ({u0:?} vs {u1:?})"
            )));
        }
        let all_present = present.len() == clouds.len();
        let same_scale = common_scale_offset(&present);
        if !same_scale {
            if !opts.allow_lossy_scalar_widen {
                return Err(PccError::InvalidData(format!(
                    "Scalar field '{name}' has differing scale/offset across merged clouds. Pass --allow-lossy-scalar-widen to reconcile to f64."
                )));
            }
            warnings.push(format!("scalar_scale_reconciled_to_f64: {name}"));
            let (f, partial) =
                concat_same_or_widened(name, 10, clouds, None, None, present[0].unit.clone())?;
            if partial && !all_present {
                warnings.push(format!("partial_scalar_field_masked: {name}"));
            }
            merged.insert(name.clone(), f);
            continue;
        }
        let first_dt = present[0].values.las_data_type();
        let all_same_dt = present.iter().all(|f| f.values.las_data_type() == first_dt);
        let all_float = present.iter().all(|f| f.values.is_float());
        let (target_dt, use_sc, use_of) = if all_same_dt {
            (first_dt, present[0].scale, present[0].offset)
        } else if all_float {
            (10, present[0].scale, present[0].offset)
        } else if let Some(int_dt) = merge_integer_kind(&present) {
            (int_dt, present[0].scale, present[0].offset)
        } else {
            if !opts.allow_lossy_scalar_widen {
                return Err(PccError::InvalidData(format!(
                    "Scalar field '{name}' has incompatible types across merged clouds. Pass --allow-lossy-scalar-widen to widen to f64."
                )));
            }
            warnings.push(format!("scalar_type_widened_to_f64: {name}"));
            (10, None, None)
        };
        let (f, partial) = concat_same_or_widened(
            name,
            target_dt,
            clouds,
            use_sc,
            use_of,
            present[0].unit.clone(),
        )?;
        if partial && !all_present {
            warnings.push(format!("partial_scalar_field_masked: {name}"));
        }
        merged.insert(name.clone(), f);
    }
    Ok((merged, warnings))
}
