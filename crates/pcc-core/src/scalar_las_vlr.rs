//! LAS 1.4 Extra Bytes VLR descriptor parsing, streaming chunk decoder, name validation,
//! and per-point attribute preservation for Extra Bytes LAS -> LAS round-trips.

use crate::scalar_field::{
    is_valid_at, set_valid_bit, LasLayoutSlot, OpaqueExtraBytes, ScalarField, ScalarValues,
    MAX_LAS_EXTRA_NAME_BYTES,
};
use crate::scalar_io::{push_scalar_le, ScalarExportOptions};
use crate::{PccError, PointCloud, Result};
use std::collections::BTreeMap;
use std::sync::Arc;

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
    pub channel: Option<u8>,
    pub emit_vlr: bool,
}

/// Per-point LAS record attributes preserved for byte-identical Extra Bytes LAS -> LAS round-trips.
/// Allocated only when a source LAS/LAZ file carries Extra Bytes descriptors (0 B/pt otherwise).
#[derive(Debug, Clone)]
pub struct LasPointAttrs {
    /// Packed `(return_number & 0x0F) | ((number_of_returns & 0x0F) << 4)`.
    pub returns: Vec<u8>,
    /// Packed flags: bit0=LeftToRight, bit1=edge, bit2=synthetic, bit3=key_point,
    /// bit4=withheld, bit5=overlap, bits6..8=scanner_channel.
    pub flags: Vec<u8>,
    pub intensity: Vec<u16>,
    pub scan_angle: Vec<f32>,
    pub user_data: Vec<u8>,
    pub point_source_id: Vec<u16>,
    pub gps_time: Option<Vec<f64>>,
    pub nir: Option<Vec<u16>>,
    pub color16: Option<Vec<[u16; 3]>>,
}

impl LasPointAttrs {
    pub fn with_capacity(cap: usize, has_gps: bool, has_nir: bool, has_color: bool) -> Self {
        Self {
            returns: Vec::with_capacity(cap),
            flags: Vec::with_capacity(cap),
            intensity: Vec::with_capacity(cap),
            scan_angle: Vec::with_capacity(cap),
            user_data: Vec::with_capacity(cap),
            point_source_id: Vec::with_capacity(cap),
            gps_time: has_gps.then(|| Vec::with_capacity(cap)),
            nir: has_nir.then(|| Vec::with_capacity(cap)),
            color16: has_color.then(|| Vec::with_capacity(cap)),
        }
    }

    pub fn push_from_point(&mut self, p: &las::Point) {
        self.returns
            .push((p.return_number & 0x0F) | ((p.number_of_returns & 0x0F) << 4));
        let mut fl = 0u8;
        if p.scan_direction == las::point::ScanDirection::LeftToRight {
            fl |= 0x01;
        }
        if p.is_edge_of_flight_line {
            fl |= 0x02;
        }
        if p.is_synthetic {
            fl |= 0x04;
        }
        if p.is_key_point {
            fl |= 0x08;
        }
        if p.is_withheld {
            fl |= 0x10;
        }
        if p.is_overlap {
            fl |= 0x20;
        }
        fl |= (p.scanner_channel & 0x03) << 6;
        self.flags.push(fl);
        self.intensity.push(p.intensity);
        self.scan_angle.push(p.scan_angle);
        self.user_data.push(p.user_data);
        self.point_source_id.push(p.point_source_id);
        if let Some(gt) = &mut self.gps_time {
            gt.push(p.gps_time.unwrap_or(0.0));
        }
        if let Some(nir) = &mut self.nir {
            nir.push(p.nir.unwrap_or(0));
        }
        if let Some(c16) = &mut self.color16 {
            let c = p.color.unwrap_or(las::Color::new(0, 0, 0));
            c16.push([c.red, c.green, c.blue]);
        }
    }

    pub fn apply_to_point(&self, i: usize, lpt: &mut las::Point, restore_color: bool) {
        let ret = self.returns[i];
        lpt.return_number = ret & 0x0F;
        lpt.number_of_returns = (ret >> 4) & 0x0F;
        let fl = self.flags[i];
        lpt.scan_direction = if (fl & 0x01) != 0 {
            las::point::ScanDirection::LeftToRight
        } else {
            las::point::ScanDirection::RightToLeft
        };
        lpt.is_edge_of_flight_line = (fl & 0x02) != 0;
        lpt.is_synthetic = (fl & 0x04) != 0;
        lpt.is_key_point = (fl & 0x08) != 0;
        lpt.is_withheld = (fl & 0x10) != 0;
        lpt.is_overlap = (fl & 0x20) != 0;
        lpt.scanner_channel = (fl >> 6) & 0x03;
        lpt.intensity = self.intensity[i];
        lpt.scan_angle = self.scan_angle[i];
        lpt.user_data = self.user_data[i];
        lpt.point_source_id = self.point_source_id[i];
        if let Some(gt) = &self.gps_time {
            lpt.gps_time = Some(gt[i]);
        }
        if let Some(nir) = &self.nir {
            lpt.nir = Some(nir[i]);
        }
        if restore_color {
            if let Some(c16) = &self.color16 {
                let c = c16[i];
                lpt.color = Some(las::Color::new(c[0], c[1], c[2]));
            }
        }
    }

    pub fn slice_by_indices(&self, indices: &[usize]) -> Self {
        Self {
            returns: indices.iter().map(|&i| self.returns[i]).collect(),
            flags: indices.iter().map(|&i| self.flags[i]).collect(),
            intensity: indices.iter().map(|&i| self.intensity[i]).collect(),
            scan_angle: indices.iter().map(|&i| self.scan_angle[i]).collect(),
            user_data: indices.iter().map(|&i| self.user_data[i]).collect(),
            point_source_id: indices.iter().map(|&i| self.point_source_id[i]).collect(),
            gps_time: self
                .gps_time
                .as_ref()
                .map(|v| indices.iter().map(|&i| v[i]).collect()),
            nir: self
                .nir
                .as_ref()
                .map(|v| indices.iter().map(|&i| v[i]).collect()),
            color16: self
                .color16
                .as_ref()
                .map(|v| indices.iter().map(|&i| v[i]).collect()),
        }
    }
}

pub(crate) fn validate_las_name(name: &str) -> Result<()> {
    if name.is_empty() || name.contains('\0') {
        return Err(PccError::InvalidData(
            "Scalar field name for LAS/LAZ export cannot be empty or contain NUL bytes".into(),
        ));
    }
    if name.len() > MAX_LAS_EXTRA_NAME_BYTES {
        return Err(PccError::InvalidData(format!(
            "Scalar field name '{name}' ({} bytes) exceeds LAS 1.4 Extra Bytes 32-byte limit. Pass --rename-scalar <old>=<new> or --mask-fill <int>.",
            name.len()
        )));
    }
    Ok(())
}

pub(crate) fn validate_mask_fill(sv: &ScalarValues, fill: i128, field_name: &str) -> Result<()> {
    let ok = match sv {
        ScalarValues::U8(_) => (0..=u8::MAX as i128).contains(&fill),
        ScalarValues::I8(_) => (i8::MIN as i128..=i8::MAX as i128).contains(&fill),
        ScalarValues::U16(_) => (0..=u16::MAX as i128).contains(&fill),
        ScalarValues::I16(_) => (i16::MIN as i128..=i16::MAX as i128).contains(&fill),
        ScalarValues::U32(_) => (0..=u32::MAX as i128).contains(&fill),
        ScalarValues::I32(_) => (i32::MIN as i128..=i32::MAX as i128).contains(&fill),
        ScalarValues::U64(_) => (0..=u64::MAX as i128).contains(&fill),
        ScalarValues::I64(_) => (i64::MIN as i128..=i64::MAX as i128).contains(&fill),
        ScalarValues::F32(_) | ScalarValues::F64(_) => true,
    };
    if !ok {
        return Err(PccError::InvalidData(format!(
            "mask_fill {fill} is out of range for scalar field '{field_name}' (type {})",
            sv.type_name()
        )));
    }
    Ok(())
}

pub(crate) fn validate_text_scalar_name(name: &str) -> Result<()> {
    if name.is_empty()
        || !name
            .bytes()
            .all(|b| b.is_ascii_graphic() && b != b',' && b != b';')
    {
        return Err(PccError::InvalidData(format!(
            "Scalar field name '{name}' contains whitespace, control, or delimiter characters unsafe for PLY/ASCII headers"
        )));
    }
    Ok(())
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
                // ASPRS LAS 1.4 R15 Table 25: undocumented `data_type == 0` encodes byte length
                // directly in `options` (`rec[3]`).
                let byte_len = options as usize;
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
                    channel: None,
                    emit_vlr: true,
                });
                byte_offset = byte_offset.saturating_add(byte_len);
                continue;
            }
            let elem_sz = scalar_type_size(data_type);
            if elem_sz > 0 {
                let no_data_raw: [u8; 8] = rec[40..48].try_into().unwrap_or([0; 8]);
                let scale = ((options & 0x08) != 0)
                    .then(|| f64::from_le_bytes(rec[112..120].try_into().unwrap_or([0; 8])));
                let offset = ((options & 0x10) != 0)
                    .then(|| f64::from_le_bytes(rec[136..144].try_into().unwrap_or([0; 8])));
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
                    channel: None,
                    emit_vlr: true,
                });
                byte_offset = byte_offset.saturating_add(elem_sz);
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
                        channel: Some(ch),
                        emit_vlr: ch == 0,
                    });
                    byte_offset = byte_offset.saturating_add(sz);
                }
            } else {
                // Record unknown data_type (> 30) so LasExtraChunkDecoder rejects it explicitly
                // (and from_las_path degrades gracefully with a warning instead of silently shifting).
                out.push(LasExtraByteDesc {
                    data_type,
                    options,
                    name,
                    byte_offset,
                    byte_len: 0,
                    no_data_raw: [0; 8],
                    scale: None,
                    offset: None,
                    raw_record: rec.to_vec(),
                    channel: None,
                    emit_vlr: true,
                });
            }
        }
    }
    out
}

enum TypedColBuf {
    U8(Vec<u8>),
    I8(Vec<i8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    U64(Vec<u64>),
    I64(Vec<i64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl TypedColBuf {
    fn new(dt: u8, cap: usize) -> Option<Self> {
        Some(match dt {
            1 => Self::U8(Vec::with_capacity(cap)),
            2 => Self::I8(Vec::with_capacity(cap)),
            3 => Self::U16(Vec::with_capacity(cap)),
            4 => Self::I16(Vec::with_capacity(cap)),
            5 => Self::U32(Vec::with_capacity(cap)),
            6 => Self::I32(Vec::with_capacity(cap)),
            7 => Self::U64(Vec::with_capacity(cap)),
            8 => Self::I64(Vec::with_capacity(cap)),
            9 => Self::F32(Vec::with_capacity(cap)),
            10 => Self::F64(Vec::with_capacity(cap)),
            _ => return None,
        })
    }

    fn push_from_row(&mut self, row: &[u8], off: usize, has_nd: bool, nd: &[u8; 8]) -> bool {
        macro_rules! p_int {
            ($vec:expr, $ty:ty, $fn:expr, $nd_val:expr) => {{
                let sz = std::mem::size_of::<$ty>();
                let v: $ty = if off + sz <= row.len() {
                    $fn(&row[off..off + sz])
                } else {
                    Default::default()
                };
                $vec.push(v);
                !(has_nd && v == $nd_val)
            }};
        }
        match self {
            Self::U8(vec) => p_int!(vec, u8, |b: &[u8]| b[0], nd[0]),
            Self::I8(vec) => p_int!(vec, i8, |b: &[u8]| b[0] as i8, nd[0] as i8),
            Self::U16(vec) => p_int!(
                vec,
                u16,
                |b: &[u8]| u16::from_le_bytes(b.try_into().unwrap_or([0; 2])),
                u16::from_le_bytes(nd[0..2].try_into().unwrap_or([0; 2]))
            ),
            Self::I16(vec) => p_int!(
                vec,
                i16,
                |b: &[u8]| i16::from_le_bytes(b.try_into().unwrap_or([0; 2])),
                i16::from_le_bytes(nd[0..2].try_into().unwrap_or([0; 2]))
            ),
            Self::U32(vec) => p_int!(
                vec,
                u32,
                |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap_or([0; 4])),
                u32::from_le_bytes(nd[0..4].try_into().unwrap_or([0; 4]))
            ),
            Self::I32(vec) => p_int!(
                vec,
                i32,
                |b: &[u8]| i32::from_le_bytes(b.try_into().unwrap_or([0; 4])),
                i32::from_le_bytes(nd[0..4].try_into().unwrap_or([0; 4]))
            ),
            Self::U64(vec) => p_int!(
                vec,
                u64,
                |b: &[u8]| u64::from_le_bytes(b.try_into().unwrap_or([0; 8])),
                u64::from_le_bytes(*nd)
            ),
            Self::I64(vec) => p_int!(
                vec,
                i64,
                |b: &[u8]| i64::from_le_bytes(b.try_into().unwrap_or([0; 8])),
                i64::from_le_bytes(*nd)
            ),
            Self::F32(vec) => {
                let nd_v = f32::from_le_bytes(nd[0..4].try_into().unwrap_or([0; 4]));
                let v = if off + 4 <= row.len() {
                    f32::from_le_bytes(row[off..off + 4].try_into().unwrap_or([0; 4]))
                } else {
                    f32::NAN
                };
                vec.push(v);
                v.is_finite() && !(has_nd && v.to_bits() == nd_v.to_bits())
            }
            Self::F64(vec) => {
                let nd_v = f64::from_le_bytes(*nd);
                let v = if off + 8 <= row.len() {
                    f64::from_le_bytes(row[off..off + 8].try_into().unwrap_or([0; 8]))
                } else {
                    f64::NAN
                };
                vec.push(v);
                v.is_finite() && !(has_nd && v.to_bits() == nd_v.to_bits())
            }
        }
    }

    fn into_values(self) -> ScalarValues {
        match self {
            Self::U8(v) => ScalarValues::U8(Arc::new(v)),
            Self::I8(v) => ScalarValues::I8(Arc::new(v)),
            Self::U16(v) => ScalarValues::U16(Arc::new(v)),
            Self::I16(v) => ScalarValues::I16(Arc::new(v)),
            Self::U32(v) => ScalarValues::U32(Arc::new(v)),
            Self::I32(v) => ScalarValues::I32(Arc::new(v)),
            Self::U64(v) => ScalarValues::U64(Arc::new(v)),
            Self::I64(v) => ScalarValues::I64(Arc::new(v)),
            Self::F32(v) => ScalarValues::F32(Arc::new(v)),
            Self::F64(v) => ScalarValues::F64(Arc::new(v)),
        }
    }
}

struct ScalarColState {
    desc: LasExtraByteDesc,
    buf: TypedColBuf,
    mask: Vec<u8>,
    any_invalid: bool,
}

/// Streaming per-chunk LAS Extra Bytes decoder (avoids buffering raw extra bytes for the whole file).
pub struct LasExtraChunkDecoder {
    opaque_descs: Vec<(usize, usize)>,
    opaque_vlr: Vec<u8>,
    opaque_bpp: usize,
    opaque_data: Vec<u8>,
    cols: Vec<ScalarColState>,
    layout: Vec<LasLayoutSlot>,
    count: usize,
}

impl LasExtraChunkDecoder {
    pub fn new(
        descs: &[LasExtraByteDesc],
        extra_stride: usize,
        initial_cap: usize,
    ) -> Result<Self> {
        let mut total_desc_bytes = 0usize;
        for d in descs {
            if d.data_type > 30 {
                return Err(PccError::InvalidData(format!(
                    "Unsupported LAS Extra Bytes data_type {}",
                    d.data_type
                )));
            }
            if d.data_type == 0 && d.byte_len == 0 {
                return Err(PccError::InvalidData(format!(
                    "LAS Extra Bytes undocumented descriptor '{}' has invalid byte length 0",
                    d.name
                )));
            }
            total_desc_bytes = total_desc_bytes.checked_add(d.byte_len).ok_or_else(|| {
                PccError::InvalidData("LAS Extra Bytes descriptor lengths overflow usize".into())
            })?;
        }
        if total_desc_bytes != extra_stride {
            return Err(PccError::InvalidData(format!(
                "LAS Extra Bytes descriptor byte sum ({total_desc_bytes}) does not match point_format.extra_bytes ({extra_stride})"
            )));
        }

        let mut opaque_descs = Vec::new();
        let mut opaque_vlr = Vec::new();
        let mut opaque_bpp = 0usize;
        let mut cols = Vec::new();
        let mut layout = Vec::with_capacity(descs.len());
        let mut seen_names = std::collections::BTreeSet::new();

        for d in descs {
            let mut raw_rec = [0u8; EXTRA_BYTES_REC_LEN];
            let copy_n = d.raw_record.len().min(EXTRA_BYTES_REC_LEN);
            raw_rec[..copy_n].copy_from_slice(&d.raw_record[..copy_n]);
            if d.data_type == 0 || d.name.is_empty() {
                opaque_descs.push((d.byte_offset, d.byte_len));
                if d.emit_vlr {
                    opaque_vlr.extend_from_slice(&d.raw_record);
                }
                layout.push(LasLayoutSlot::Opaque {
                    raw_record: raw_rec,
                    opaque_offset: opaque_bpp,
                    byte_len: d.byte_len,
                });
                opaque_bpp += d.byte_len;
                continue;
            }
            if !seen_names.insert(d.name.as_str()) {
                return Err(PccError::InvalidData(format!(
                    "Duplicate LAS Extra Bytes field name '{}'",
                    d.name
                )));
            }
            let Some(buf) = TypedColBuf::new(d.data_type, initial_cap) else {
                continue;
            };
            layout.push(LasLayoutSlot::Scalar {
                field_name: d.name.clone(),
                raw_record: raw_rec,
                byte_len: d.byte_len,
                channel: d.channel,
                emit_vlr: d.emit_vlr,
            });
            cols.push(ScalarColState {
                desc: d.clone(),
                buf,
                mask: Vec::with_capacity(initial_cap.div_ceil(8)),
                any_invalid: false,
            });
        }
        Ok(Self {
            opaque_descs,
            opaque_vlr,
            opaque_bpp,
            opaque_data: Vec::with_capacity(
                initial_cap
                    .saturating_mul(opaque_bpp)
                    .min(256 * 1024 * 1024),
            ),
            cols,
            layout,
            count: 0,
        })
    }

    pub fn push_rows(&mut self, rows: impl Iterator<Item = impl AsRef<[u8]>>) {
        for r in rows {
            let row = r.as_ref();
            let idx = self.count;
            self.count += 1;
            if idx.is_multiple_of(8) {
                for c in &mut self.cols {
                    c.mask.push(0);
                }
            }
            for &(off, len) in &self.opaque_descs {
                if off + len <= row.len() {
                    self.opaque_data.extend_from_slice(&row[off..off + len]);
                } else {
                    self.opaque_data.extend(std::iter::repeat_n(0u8, len));
                }
            }
            for c in &mut self.cols {
                let has_nd = (c.desc.options & 0x01) != 0;
                if c.buf
                    .push_from_row(row, c.desc.byte_offset, has_nd, &c.desc.no_data_raw)
                {
                    set_valid_bit(&mut c.mask, idx, true);
                } else {
                    c.any_invalid = true;
                }
            }
        }
    }

    pub fn finish(self, auto_valid_mask: bool) -> Result<crate::scalar_io::ExtractedLasScalars> {
        let mut fields = BTreeMap::new();
        for c in self.cols {
            let vm = c.any_invalid.then(|| Arc::new(c.mask));
            let sf = ScalarField::new(
                c.desc.name.clone(),
                c.buf.into_values(),
                vm,
                c.desc.scale,
                c.desc.offset,
                None,
            )?;
            fields.insert(c.desc.name, sf);
        }
        if auto_valid_mask {
            crate::scalar_text_io::attach_paired_valid_masks(&mut fields);
        }
        let opaque = (self.opaque_bpp > 0).then(|| OpaqueExtraBytes {
            bytes_per_point: self.opaque_bpp,
            data: Arc::new(self.opaque_data),
            raw_vlr_record: self.opaque_vlr,
        });
        Ok((fields, opaque, self.layout))
    }
}

pub(crate) fn validate_cloud_sidecar_lengths(cloud: &PointCloud) -> Result<()> {
    let n = cloud.points.len();
    let expected_mask = n.div_ceil(8);
    for (k, f) in &cloud.scalar_fields {
        if f.values.len() != n {
            return Err(PccError::InvalidData(format!(
                "Scalar field '{k}' length {} does not match point count {n}",
                f.values.len()
            )));
        }
        if let Some(m) = f.valid_mask.as_deref() {
            if m.len() != expected_mask {
                return Err(PccError::InvalidData(format!(
                    "Scalar field '{k}' valid_mask byte length {} does not match expected {expected_mask} for {n} points",
                    m.len()
                )));
            }
        }
    }
    if let Some(op) = &cloud.opaque_extra_bytes {
        let expected_opaque = n.checked_mul(op.bytes_per_point).ok_or_else(|| {
            PccError::InvalidData("Opaque extra bytes size overflow for point count".into())
        })?;
        if op.bytes_per_point == 0 || op.data.len() != expected_opaque {
            return Err(PccError::InvalidData(format!(
                "Opaque extra bytes buffer length {} does not match expected {expected_opaque} ({n} points x {} B/pt)",
                op.data.len(),
                op.bytes_per_point
            )));
        }
    }
    Ok(())
}

pub(crate) fn can_reuse_scalar_slot(
    field_name: &str,
    raw_rec: &[u8; EXTRA_BYTES_REC_LEN],
    channel: Option<u8>,
    field: &ScalarField,
    kept: &[usize],
    opts: &ScalarExportOptions,
) -> bool {
    if opts.mask_fill.is_some() || opts.rename_scalars.contains_key(field_name) {
        return false;
    }
    let raw_dt = raw_rec[2];
    let rec_opts = raw_rec[3];
    let (expected_dt, ch_idx) = if (11..=30).contains(&raw_dt) {
        let Some(ch) = channel else {
            return false;
        };
        ((raw_dt - 11) % 10 + 1, ch as usize)
    } else if channel.is_some() {
        return false;
    } else {
        (raw_dt, 0usize)
    };
    let sc_off = 112 + ch_idx * 8;
    let of_off = 136 + ch_idx * 8;
    let nd_off = 40 + ch_idx * 8;
    let rec_sc = ((rec_opts & 0x08) != 0 && sc_off + 8 <= raw_rec.len())
        .then(|| f64::from_le_bytes(raw_rec[sc_off..sc_off + 8].try_into().unwrap_or([0; 8])));
    let rec_of = ((rec_opts & 0x10) != 0 && of_off + 8 <= raw_rec.len())
        .then(|| f64::from_le_bytes(raw_rec[of_off..of_off + 8].try_into().unwrap_or([0; 8])));
    if field.values.las_data_type() != expected_dt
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
    let mut nd_raw = [0u8; 8];
    if nd_off + 8 <= raw_rec.len() {
        nd_raw.copy_from_slice(&raw_rec[nd_off..nd_off + 8]);
    }
    if field.values.is_float() {
        let has_nd = (rec_opts & 0x01) != 0;
        return kept.iter().all(|&i| {
            if is_valid_at(vm, i) {
                return true;
            }
            match &field.values {
                ScalarValues::F32(v) => {
                    !v[i].is_finite() || (has_nd && v[i].to_le_bytes() == nd_raw[0..4])
                }
                ScalarValues::F64(v) => {
                    !v[i].is_finite() || (has_nd && v[i].to_le_bytes() == nd_raw)
                }
                _ => false,
            }
        });
    }
    (rec_opts & 0x01) != 0
        && kept.iter().all(|&i| {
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
