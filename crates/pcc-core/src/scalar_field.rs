//! Lossless 10-variant typed `ScalarField` engine matching LAS 1.4 Extra Bytes `1..=10`
//! and PCD `I|U|F` `1|2|4|8` types 1:1 with zero widening and packed 1-bit validity masks.

use crate::{CloudPointGpu, PccError, PointCloud, Result};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Portable quiet-NaN bit pattern encoded in GPU `aux_u32` buffers for missing/non-finite scalars.
pub const SCALAR_NODATA_U32: u32 = 0x7FC0_0001u32;

/// ASPRS LAS 1.4 Extra Bytes field name limit (UTF-8 bytes, null-terminated).
pub const MAX_LAS_EXTRA_NAME_BYTES: usize = 32;

/// Lossless 10-variant typed scalar storage shared zero-copy via `Arc`.
#[derive(Debug, Clone)]
pub enum ScalarValues {
    I8(Arc<Vec<i8>>),
    U8(Arc<Vec<u8>>),
    I16(Arc<Vec<i16>>),
    U16(Arc<Vec<u16>>),
    I32(Arc<Vec<i32>>),
    U32(Arc<Vec<u32>>),
    I64(Arc<Vec<i64>>),
    U64(Arc<Vec<u64>>),
    F32(Arc<Vec<f32>>),
    F64(Arc<Vec<f64>>),
}

macro_rules! sv_map {
    ($self:expr, $v:ident => $body:expr) => {
        match $self {
            ScalarValues::I8($v) => $body,
            ScalarValues::U8($v) => $body,
            ScalarValues::I16($v) => $body,
            ScalarValues::U16($v) => $body,
            ScalarValues::I32($v) => $body,
            ScalarValues::U32($v) => $body,
            ScalarValues::I64($v) => $body,
            ScalarValues::U64($v) => $body,
            ScalarValues::F32($v) => $body,
            ScalarValues::F64($v) => $body,
        }
    };
}

impl ScalarValues {
    pub fn len(&self) -> usize {
        sv_map!(self, v => v.len())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn byte_size(&self) -> usize {
        sv_map!(self, v => v.len() * std::mem::size_of_val(v.as_slice().first().unwrap_or(&Default::default())))
    }

    pub fn elem_size(&self) -> usize {
        match self {
            Self::I8(_) | Self::U8(_) => 1,
            Self::I16(_) | Self::U16(_) => 2,
            Self::I32(_) | Self::U32(_) | Self::F32(_) => 4,
            Self::I64(_) | Self::U64(_) | Self::F64(_) => 8,
        }
    }

    /// ASPRS LAS 1.4 Extra Bytes `data_type` code (`1..=10`).
    pub fn las_data_type(&self) -> u8 {
        match self {
            Self::U8(_) => 1,
            Self::I8(_) => 2,
            Self::U16(_) => 3,
            Self::I16(_) => 4,
            Self::U32(_) => 5,
            Self::I32(_) => 6,
            Self::U64(_) => 7,
            Self::I64(_) => 8,
            Self::F32(_) => 9,
            Self::F64(_) => 10,
        }
    }

    pub fn type_name(&self) -> &'static str {
        match self {
            Self::I8(_) => "i8",
            Self::U8(_) => "u8",
            Self::I16(_) => "i16",
            Self::U16(_) => "u16",
            Self::I32(_) => "i32",
            Self::U32(_) => "u32",
            Self::I64(_) => "i64",
            Self::U64(_) => "u64",
            Self::F32(_) => "f32",
            Self::F64(_) => "f64",
        }
    }

    pub fn is_float(&self) -> bool {
        matches!(self, Self::F32(_) | Self::F64(_))
    }

    pub fn same_variant(&self, other: &Self) -> bool {
        self.las_data_type() == other.las_data_type()
    }

    pub fn get_raw_f64(&self, idx: usize) -> f64 {
        match self {
            Self::I8(v) => v[idx] as f64,
            Self::U8(v) => v[idx] as f64,
            Self::I16(v) => v[idx] as f64,
            Self::U16(v) => v[idx] as f64,
            Self::I32(v) => v[idx] as f64,
            Self::U32(v) => v[idx] as f64,
            Self::I64(v) => v[idx] as f64,
            Self::U64(v) => v[idx] as f64,
            Self::F32(v) => v[idx] as f64,
            Self::F64(v) => v[idx],
        }
    }

    pub fn slice_by_indices(&self, indices: &[usize]) -> Self {
        match self {
            Self::I8(v) => Self::I8(Arc::new(indices.iter().map(|&i| v[i]).collect())),
            Self::U8(v) => Self::U8(Arc::new(indices.iter().map(|&i| v[i]).collect())),
            Self::I16(v) => Self::I16(Arc::new(indices.iter().map(|&i| v[i]).collect())),
            Self::U16(v) => Self::U16(Arc::new(indices.iter().map(|&i| v[i]).collect())),
            Self::I32(v) => Self::I32(Arc::new(indices.iter().map(|&i| v[i]).collect())),
            Self::U32(v) => Self::U32(Arc::new(indices.iter().map(|&i| v[i]).collect())),
            Self::I64(v) => Self::I64(Arc::new(indices.iter().map(|&i| v[i]).collect())),
            Self::U64(v) => Self::U64(Arc::new(indices.iter().map(|&i| v[i]).collect())),
            Self::F32(v) => Self::F32(Arc::new(indices.iter().map(|&i| v[i]).collect())),
            Self::F64(v) => Self::F64(Arc::new(indices.iter().map(|&i| v[i]).collect())),
        }
    }

    pub fn slice_by_mask(&self, mask: &[bool], keep: bool) -> Self {
        let indices: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter_map(|(i, &m)| (m == keep).then_some(i))
            .collect();
        self.slice_by_indices(&indices)
    }

    pub fn ptr_usize(&self) -> usize {
        sv_map!(self, v => v.as_ptr() as usize)
    }

    pub fn to_f64_vec(&self) -> Vec<f64> {
        (0..self.len()).map(|i| self.get_raw_f64(i)).collect()
    }
}

/// Check bit `idx` in a packed 1-bit-per-point validity mask (`None` = all valid).
#[inline]
pub fn is_valid_at(valid_mask: Option<&[u8]>, idx: usize) -> bool {
    match valid_mask {
        None => true,
        Some(bits) => bits
            .get(idx >> 3)
            .is_some_and(|b| (b & (1u8 << (idx & 7))) != 0),
    }
}

/// Set bit `idx` in a packed 1-bit-per-point validity mask.
#[inline]
pub fn set_valid_bit(bits: &mut [u8], idx: usize, valid: bool) {
    let byte = &mut bits[idx >> 3];
    let mask = 1u8 << (idx & 7);
    if valid {
        *byte |= mask;
    } else {
        *byte &= !mask;
    }
}

/// Allocate an all-valid packed bitset for `len` points.
pub fn all_valid_bitset(len: usize) -> Vec<u8> {
    let mut bits = vec![0xFFu8; len.div_ceil(8)];
    let rem = len & 7;
    if rem != 0 {
        if let Some(last) = bits.last_mut() {
            *last = (1u8 << rem) - 1;
        }
    }
    bits
}

pub fn slice_valid_mask_by_indices(
    valid_mask: Option<&[u8]>,
    indices: &[usize],
) -> Option<Arc<Vec<u8>>> {
    let src = valid_mask?;
    let mut out = vec![0u8; indices.len().div_ceil(8)];
    let mut all_valid = true;
    for (dst_i, &src_i) in indices.iter().enumerate() {
        let v = is_valid_at(Some(src), src_i);
        if v {
            set_valid_bit(&mut out, dst_i, true);
        } else {
            all_valid = false;
        }
    }
    (!all_valid).then(|| Arc::new(out))
}

pub fn slice_valid_mask_by_bools(
    valid_mask: Option<&[u8]>,
    mask: &[bool],
    keep: bool,
) -> Option<Arc<Vec<u8>>> {
    let indices: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter_map(|(i, &m)| (m == keep).then_some(i))
        .collect();
    slice_valid_mask_by_indices(valid_mask, &indices)
}

/// Opaque undocumented LAS Extra Bytes (`data_type == 0`) preserved verbatim across LAS -> LAS.
#[derive(Debug, Clone)]
pub struct OpaqueExtraBytes {
    pub bytes_per_point: usize,
    pub data: Arc<Vec<u8>>,
    /// Exact 192-byte LAS Extra Bytes VLR record(s) for byte-identical round-trips.
    pub raw_vlr_record: Vec<u8>,
}

impl OpaqueExtraBytes {
    pub fn slice_by_indices(&self, indices: &[usize]) -> Self {
        let bpp = self.bytes_per_point;
        let mut out = Vec::with_capacity(indices.len() * bpp);
        for &i in indices {
            let start = i * bpp;
            out.extend_from_slice(&self.data[start..start + bpp]);
        }
        Self {
            bytes_per_point: bpp,
            data: Arc::new(out),
            raw_vlr_record: self.raw_vlr_record.clone(),
        }
    }

    pub fn slice_by_mask(&self, mask: &[bool], keep: bool) -> Self {
        let indices: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter_map(|(i, &m)| (m == keep).then_some(i))
            .collect();
        self.slice_by_indices(&indices)
    }
}

/// Original LAS Extra Bytes VLR slot order for byte-identical LAS -> LAS round-trips.
#[derive(Debug, Clone)]
pub enum LasLayoutSlot {
    /// Undocumented `data_type == 0` block stored at `opaque_offset` in `OpaqueExtraBytes::data`.
    Opaque {
        raw_record: [u8; 192],
        opaque_offset: usize,
        byte_len: usize,
    },
    /// Typed Extra Bytes dimension (`data_type 1..=10`, or one split channel of `11..=30`).
    Scalar {
        field_name: String,
        raw_record: [u8; 192],
        byte_len: usize,
        /// Channel index for multi-channel Extra Bytes (`data_type 11..=30`), `None` for `1..=10`.
        channel: Option<u8>,
        /// Emit the 192-byte VLR record header before this slot (`false` for channels 1+ of 11..=30).
        emit_vlr: bool,
    },
}

/// Source LAS header and per-point metadata retained for Extra Bytes LAS -> LAS round-trips.
/// `point_attrs` is allocated only when the source file carries Extra Bytes VLRs (0 B/pt otherwise).
#[derive(Debug, Clone)]
pub struct LasRoundtripMeta {
    pub version: (u8, u8),
    pub point_format_id: u8,
    /// Per-axis `(scale, offset)` for X, Y, Z.
    pub transforms: [(f64, f64); 3],
    /// Exact original Extra Bytes descriptor order and 192-byte VLR records.
    pub extra_layout: Vec<LasLayoutSlot>,
    /// Original per-point LAS attributes when source had Extra Bytes descriptors.
    pub point_attrs: Option<Arc<crate::LasPointAttrs>>,
    /// Warnings emitted when non-conformant Extra Bytes VLRs were ignored on load.
    pub extra_bytes_warnings: Vec<String>,
}

impl LasRoundtripMeta {
    pub fn slice_by_indices(&self, indices: &[usize]) -> Self {
        Self {
            version: self.version,
            point_format_id: self.point_format_id,
            transforms: self.transforms,
            extra_layout: self.extra_layout.clone(),
            point_attrs: self
                .point_attrs
                .as_ref()
                .map(|a| Arc::new(a.slice_by_indices(indices))),
            extra_bytes_warnings: self.extra_bytes_warnings.clone(),
        }
    }

    pub fn slice_by_mask(&self, mask: &[bool], keep: bool) -> Self {
        let indices: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter_map(|(i, &m)| (m == keep).then_some(i))
            .collect();
        self.slice_by_indices(&indices)
    }
}

/// Single scalar field attached 1:1 to a `PointCloud`.
#[derive(Debug, Clone)]
pub struct ScalarField {
    pub name: String,
    pub values: ScalarValues,
    /// Packed 1-bit-per-point mask (`None` = all entries valid; float `NaN`/`Inf` also invalid).
    pub valid_mask: Option<Arc<Vec<u8>>>,
    pub valid_count: usize,
    pub scale: Option<f64>,
    pub offset: Option<f64>,
    pub min: f64,
    pub max: f64,
    pub p2: f64,
    pub p98: f64,
    pub unit: Option<String>,
}

/// Summary histogram for scalar display panels and CLI reports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScalarHistogram {
    pub bin_edges: Vec<f64>,
    pub counts: Vec<usize>,
    pub invalid_count: usize,
}

impl ScalarField {
    pub fn new(
        name: impl Into<String>,
        values: ScalarValues,
        valid_mask: Option<Arc<Vec<u8>>>,
        scale: Option<f64>,
        offset: Option<f64>,
        unit: Option<String>,
    ) -> Result<Self> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(PccError::InvalidData(
                "Scalar field name cannot be empty".into(),
            ));
        }
        let n = values.len();
        if let Some(m) = valid_mask.as_deref() {
            let expected = n.div_ceil(8);
            if m.len() != expected {
                return Err(PccError::InvalidData(format!(
                    "Scalar field '{name}' valid_mask len {} != expected {expected} for {n} points",
                    m.len()
                )));
            }
        }
        let sc = scale.unwrap_or(1.0);
        let of = offset.unwrap_or(0.0);
        if !sc.is_finite() || !of.is_finite() {
            return Err(PccError::InvalidData(format!(
                "Scalar field '{name}' scale/offset must be finite"
            )));
        }
        let mask_slice = valid_mask.as_deref().map(Vec::as_slice);
        let mut valid_vals = Vec::with_capacity(n.min(262_144));
        let mut valid_count = 0usize;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        let stride = (n / 262_144).max(1);
        for i in 0..n {
            if !is_valid_at(mask_slice, i) {
                continue;
            }
            let p = values.get_raw_f64(i) * sc + of;
            if !p.is_finite() {
                continue;
            }
            valid_count += 1;
            min_v = min_v.min(p);
            max_v = max_v.max(p);
            if i % stride == 0 {
                valid_vals.push(p);
            }
        }
        let (min, max, p2, p98) = if valid_count == 0 {
            (0.0, 0.0, 0.0, 0.0)
        } else {
            valid_vals.sort_by(|a, b| a.total_cmp(b));
            let p_at = |q: f64| -> f64 {
                if valid_vals.is_empty() {
                    return min_v;
                }
                let pos = ((valid_vals.len() - 1) as f64 * q).round() as usize;
                valid_vals[pos.min(valid_vals.len() - 1)]
            };
            (min_v, max_v, p_at(0.02), p_at(0.98))
        };
        let norm_mask = if valid_mask
            .as_deref()
            .is_some_and(|m| (0..n).any(|i| !is_valid_at(Some(m), i)))
        {
            valid_mask
        } else {
            None
        };
        Ok(Self {
            name,
            values,
            valid_mask: norm_mask,
            valid_count,
            scale,
            offset,
            min,
            max,
            p2,
            p98,
            unit,
        })
    }

    /// Physical `f64` value at `idx`, or `None` when masked invalid or non-finite.
    #[inline]
    pub fn physical_value(&self, idx: usize) -> Option<f64> {
        if !is_valid_at(self.valid_mask.as_deref().map(Vec::as_slice), idx) {
            return None;
        }
        let p =
            self.values.get_raw_f64(idx) * self.scale.unwrap_or(1.0) + self.offset.unwrap_or(0.0);
        p.is_finite().then_some(p)
    }

    /// True if all entries are valid (no mask bit clear and no non-finite float).
    pub fn is_fully_valid(&self) -> bool {
        self.valid_count == self.values.len()
    }

    /// Encode offset-shifted `(phys - min) as f32` bits for GPU `aux_u32` upload.
    /// Invalid or non-finite entries always map to `SCALAR_NODATA_U32`.
    pub fn encode_aux_u32(&self) -> Vec<u32> {
        let n = self.values.len();
        let sc = self.scale.unwrap_or(1.0);
        let of = self.offset.unwrap_or(0.0);
        let base = self.min;
        let mask = self.valid_mask.as_deref().map(Vec::as_slice);
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            if !is_valid_at(mask, i) {
                out.push(SCALAR_NODATA_U32);
                continue;
            }
            let p = self.values.get_raw_f64(i) * sc + of;
            if !p.is_finite() {
                out.push(SCALAR_NODATA_U32);
                continue;
            }
            let shifted = (p - base) as f32;
            let bits = shifted.to_bits();
            if !shifted.is_finite() || bits == SCALAR_NODATA_U32 {
                out.push(SCALAR_NODATA_U32);
            } else {
                out.push(bits);
            }
        }
        out
    }

    pub fn histogram(&self, bins: usize) -> ScalarHistogram {
        let bins = bins.max(1);
        let mut counts = vec![0usize; bins];
        let mut invalid_count = 0usize;
        let lo = self.min;
        let hi = if self.max > self.min {
            self.max
        } else {
            self.min + 1.0
        };
        let span = hi - lo;
        let bin_edges: Vec<f64> = (0..=bins)
            .map(|i| lo + span * (i as f64) / (bins as f64))
            .collect();
        for i in 0..self.values.len() {
            let Some(p) = self.physical_value(i) else {
                invalid_count += 1;
                continue;
            };
            let t = ((p - lo) / span).clamp(0.0, 1.0);
            let bi = ((t * bins as f64).floor() as usize).min(bins - 1);
            counts[bi] += 1;
        }
        ScalarHistogram {
            bin_edges,
            counts,
            invalid_count,
        }
    }

    pub fn range_mask(
        &self,
        min_val: f64,
        max_val: f64,
        include_nodata: bool,
    ) -> Result<Vec<bool>> {
        if !min_val.is_finite() || !max_val.is_finite() || min_val > max_val {
            return Err(PccError::InvalidData(
                "Scalar range filter requires finite min <= max".into(),
            ));
        }
        let mut mask = Vec::with_capacity(self.values.len());
        for i in 0..self.values.len() {
            match self.physical_value(i) {
                Some(p) => mask.push(p >= min_val && p <= max_val),
                None => mask.push(include_nodata),
            }
        }
        Ok(mask)
    }

    pub fn slice_by_indices(&self, indices: &[usize]) -> Result<Self> {
        let values = self.values.slice_by_indices(indices);
        let vm =
            slice_valid_mask_by_indices(self.valid_mask.as_deref().map(Vec::as_slice), indices);
        Self::new(
            self.name.clone(),
            values,
            vm,
            self.scale,
            self.offset,
            self.unit.clone(),
        )
    }

    pub fn slice_by_mask(&self, mask: &[bool], keep: bool) -> Result<Self> {
        let indices: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter_map(|(i, &m)| (m == keep).then_some(i))
            .collect();
        self.slice_by_indices(&indices)
    }
}

/// Supported perceptually uniform & diverging scalar colormaps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScalarColormap {
    Viridis,
    Cividis,
    Turbo,
    Diverging,
    Grayscale,
}

impl ScalarColormap {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Viridis => "viridis",
            Self::Cividis => "cividis",
            Self::Turbo => "turbo",
            Self::Diverging => "diverging",
            Self::Grayscale => "grayscale",
        }
    }

    pub fn from_str_loose(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "viridis" => Some(Self::Viridis),
            "cividis" => Some(Self::Cividis),
            "turbo" => Some(Self::Turbo),
            "diverging" => Some(Self::Diverging),
            "grayscale" | "gray" | "grey" => Some(Self::Grayscale),
            _ => None,
        }
    }

    pub fn sample_rgba(self, t: f32) -> [u8; 4] {
        let u = t.clamp(0.0, 1.0);
        let stops: &[(f32, [u8; 3])] = match self {
            Self::Viridis => &[
                (0.0, [68, 1, 84]),
                (0.25, [59, 82, 139]),
                (0.5, [33, 145, 140]),
                (0.75, [94, 201, 98]),
                (1.0, [253, 231, 37]),
            ],
            Self::Cividis => &[
                (0.0, [0, 34, 78]),
                (0.25, [42, 63, 108]),
                (0.5, [109, 111, 114]),
                (0.75, [179, 167, 114]),
                (1.0, [253, 231, 55]),
            ],
            Self::Turbo => &[
                (0.0, [48, 18, 59]),
                (0.25, [40, 188, 235]),
                (0.5, [164, 252, 60]),
                (0.75, [251, 126, 33]),
                (1.0, [122, 4, 3]),
            ],
            Self::Diverging => &[
                (0.0, [20, 65, 220]),
                (0.25, [40, 185, 240]),
                (0.5, [225, 232, 228]),
                (0.75, [245, 185, 50]),
                (1.0, [235, 48, 60]),
            ],
            Self::Grayscale => &[(0.0, [24, 24, 24]), (1.0, [245, 245, 245])],
        };
        for w in stops.windows(2) {
            let (t0, c0) = w[0];
            let (t1, c1) = w[1];
            if u <= t1 {
                let f = if t1 > t0 { (u - t0) / (t1 - t0) } else { 0.0 };
                return [
                    (c0[0] as f32 + (c1[0] as f32 - c0[0] as f32) * f).round() as u8,
                    (c0[1] as f32 + (c1[1] as f32 - c0[1] as f32) * f).round() as u8,
                    (c0[2] as f32 + (c1[2] as f32 - c0[2] as f32) * f).round() as u8,
                    255,
                ];
            }
        }
        let c = stops[stops.len() - 1].1;
        [c[0], c[1], c[2], 255]
    }
}

/// Opt-in non-destructive clone with active scalar colormap baked into RGB channels.
pub fn bake_scalar_rgb(
    cloud: &PointCloud,
    field_name: &str,
    colormap: ScalarColormap,
    clamp_min: f64,
    clamp_max: f64,
) -> Result<PointCloud> {
    crate::scalar_las_vlr::validate_cloud_sidecar_lengths(cloud)?;
    let field = cloud
        .scalar_fields
        .get(field_name)
        .ok_or_else(|| PccError::InvalidData(format!("Scalar field '{field_name}' not found")))?;
    if !clamp_min.is_finite() || !clamp_max.is_finite() || clamp_max < clamp_min {
        return Err(PccError::InvalidData(
            "Invalid scalar clamp range for RGB bake".into(),
        ));
    }
    let span = (clamp_max - clamp_min).max(1e-12);
    let mut baked: Vec<CloudPointGpu> = Vec::with_capacity(cloud.points.len());
    for (i, pt) in cloud.points.iter().enumerate() {
        let mut next = *pt;
        next.rgba = match field.physical_value(i) {
            Some(v) => colormap.sample_rgba(((v - clamp_min) / span) as f32),
            None => [80, 84, 92, 255],
        };
        baked.push(next);
    }
    let mut out = cloud.clone();
    out.points = Arc::new(baked);
    out.has_rgb = true;
    Ok(out)
}

/// `f64` scalar field arithmetic operations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScalarOp {
    AddScalar(f64),
    SubScalar(f64),
    Scale(f64),
    Clamp { min: f64, max: f64 },
    AddField(String),
    SubField(String),
}

pub fn apply_scalar_op(
    cloud: &PointCloud,
    src_name: &str,
    op: ScalarOp,
    out_name: impl Into<String>,
) -> Result<ScalarField> {
    crate::scalar_las_vlr::validate_cloud_sidecar_lengths(cloud)?;
    let src = cloud
        .scalar_fields
        .get(src_name)
        .ok_or_else(|| PccError::InvalidData(format!("Scalar field '{src_name}' not found")))?;
    let n = src.values.len();
    let other = match &op {
        ScalarOp::AddField(k) | ScalarOp::SubField(k) => {
            let b = cloud
                .scalar_fields
                .get(k)
                .ok_or_else(|| PccError::InvalidData(format!("Scalar field '{k}' not found")))?;
            let norm = |u: &Option<String>| u.as_deref().map(|s| s.trim().to_ascii_lowercase());
            if norm(&src.unit) != norm(&b.unit) {
                return Err(PccError::InvalidData(format!(
                    "Cannot combine scalar fields '{src_name}' ({:?}) and '{k}' ({:?}): differing units",
                    src.unit, b.unit
                )));
            }
            Some(b)
        }
        _ => None,
    };
    if let ScalarOp::Clamp { min, max } = op {
        if !min.is_finite() || !max.is_finite() || min > max {
            return Err(PccError::InvalidData(
                "Clamp requires finite min <= max".into(),
            ));
        }
    }
    let mut out = Vec::with_capacity(n);
    let mut mask = vec![0u8; n.div_ceil(8)];
    let mut any_invalid = false;
    for i in 0..n {
        let val = match (src.physical_value(i), &op, other) {
            (Some(a), ScalarOp::AddScalar(c), _) => a + c,
            (Some(a), ScalarOp::SubScalar(c), _) => a - c,
            (Some(a), ScalarOp::Scale(c), _) => a * c,
            (Some(a), ScalarOp::Clamp { min, max }, _) => a.clamp(*min, *max),
            (Some(a), ScalarOp::AddField(_), Some(b)) => {
                b.physical_value(i).map_or(f64::NAN, |bv| a + bv)
            }
            (Some(a), ScalarOp::SubField(_), Some(b)) => {
                b.physical_value(i).map_or(f64::NAN, |bv| a - bv)
            }
            _ => f64::NAN,
        };
        if val.is_finite() {
            set_valid_bit(&mut mask, i, true);
        } else {
            any_invalid = true;
        }
        out.push(val);
    }
    let vm = any_invalid.then(|| Arc::new(mask));
    ScalarField::new(
        out_name,
        ScalarValues::F64(Arc::new(out)),
        vm,
        None,
        None,
        src.unit.clone(),
    )
}

pub use crate::scalar_merge::{merge_scalar_fields, ScalarMergeOptions};
