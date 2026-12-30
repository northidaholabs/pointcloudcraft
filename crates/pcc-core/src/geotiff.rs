//! Pure-Rust Baseline TIFF 6.0 + GeoTIFF 1.1 encoder and `.tfw` worldfile writer.
//!
//! Zero native/GDAL dependencies — produces QGIS, Civil 3D, and ArcGIS ready GeoTIFFs
//! with strictly ascending IFD tags, optional Adobe Deflate (`flate2`) compression,
//! `ModelPixelScaleTag`, `ModelTiepointTag`, `GeoKeyDirectoryTag`, `GeoAsciiParamsTag`,
//! and `GDAL_NODATA`.

use crate::{atomic_write_bytes, CrsInfo, PccError, Result};
use flate2::{write::ZlibEncoder, Compression};
use std::io::Write;
use std::path::Path;

pub const GEOTIFF_NODATA_F32: f32 = -9999.0;

/// Extract an EPSG integer code from `CrsInfo.label` (`EPSG:NNNN`) or `CrsInfo.wkt`.
pub fn parse_epsg_from_crs(crs: &CrsInfo) -> Option<u16> {
    let parse_after = |hay: &str, needle: &str| -> Option<u16> {
        let idx = hay.to_ascii_uppercase().find(needle)?;
        let rest = &hay[idx + needle.len()..];
        let digits: String = rest
            .chars()
            .skip_while(|c| !c.is_ascii_digit())
            .take_while(|c| c.is_ascii_digit())
            .collect();
        digits.parse::<u16>().ok()
    };
    parse_after(&crs.label, "EPSG:")
        .or_else(|| {
            crs.wkt
                .as_deref()
                .and_then(|w| parse_after(w, "AUTHORITY[\"EPSG\","))
        })
        .or_else(|| {
            crs.wkt
                .as_deref()
                .and_then(|w| parse_after(w, "ID[\"EPSG\","))
        })
}

/// Map `CrsInfo.units` to GeoTIFF `ProjLinearUnitsGeoKey` code (`9001` m, `9002` intl ft, `9003` us ft).
pub fn linear_units_geokey(units: &str) -> u16 {
    match units.trim().to_ascii_lowercase().as_str() {
        "us-ft" | "us_ft" | "ft_us" | "foot_us" | "us survey foot" | "us_survey_foot"
        | "survey foot" | "usft" => 9003,
        "ft" | "intl-ft" | "intl_ft" | "foot" | "feet" | "international foot" => 9002,
        _ => 9001,
    }
}

struct IfdEntry {
    tag: u16,
    field_type: u16, // 3=SHORT, 4=LONG, 2=ASCII, 12=DOUBLE
    count: u32,
    value_bytes: [u8; 4],
    extra: Option<Vec<u8>>,
}

fn push_u16_le(buf: &mut Vec<u8>, v: u16) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn push_u32_le(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[allow(clippy::too_many_arguments)]
fn encode_geotiff_bytes(
    width: u32,
    height: u32,
    pixel_data: &[u8],
    samples_per_pixel: u16,
    bits_per_sample: u16,
    sample_format: u16,
    photometric: u16,
    nodata_ascii: Option<&str>,
    pixel_scale: [f64; 3],
    tiepoint_top_left: [f64; 3],
    crs: &CrsInfo,
    deflate: bool,
) -> Result<Vec<u8>> {
    if width == 0 || height == 0 {
        return Err(PccError::InvalidData(
            "GeoTIFF dimensions must be > 0".into(),
        ));
    }
    let compression: u16 = if deflate { 8 } else { 1 };
    let strip_bytes = if deflate {
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(pixel_data)?;
        enc.finish()?
    } else {
        pixel_data.to_vec()
    };

    let epsg = parse_epsg_from_crs(crs);
    let unit_key = linear_units_geokey(&crs.units);
    let mut ascii_crs = crs.label.trim().replace('|', " ");
    if ascii_crs.is_empty() {
        ascii_crs = "Local / Unknown CRS".into();
    }
    ascii_crs.push('|');
    let mut ascii_bytes = ascii_crs.into_bytes();
    ascii_bytes.push(0);

    // GeoKeyDirectoryTag (34735): header + 4 keys
    let geokeys: Vec<u16> = vec![
        1,
        1,
        0,
        4, // version 1.1.0, 4 keys
        1024,
        0,
        1,
        1, // GTModelTypeGeoKey = Projected (1)
        1025,
        0,
        1,
        1, // GTRasterTypeGeoKey = PixelIsArea (1)
        3072,
        0,
        1,
        epsg.unwrap_or(32767), // ProjectedCSTypeGeoKey
        3076,
        0,
        1,
        unit_key, // ProjLinearUnitsGeoKey
    ];
    let mut geokeys_raw = Vec::with_capacity(geokeys.len() * 2);
    for k in geokeys {
        push_u16_le(&mut geokeys_raw, k);
    }

    let mut scale_raw = Vec::with_capacity(24);
    for v in pixel_scale {
        scale_raw.extend_from_slice(&v.to_le_bytes());
    }
    let tiepoint = [
        0.0_f64,
        0.0,
        0.0,
        tiepoint_top_left[0],
        tiepoint_top_left[1],
        tiepoint_top_left[2],
    ];
    let mut tie_raw = Vec::with_capacity(48);
    for v in tiepoint {
        tie_raw.extend_from_slice(&v.to_le_bytes());
    }

    let mut bps_raw = Vec::with_capacity(samples_per_pixel as usize * 2);
    for _ in 0..samples_per_pixel {
        push_u16_le(&mut bps_raw, bits_per_sample);
    }

    // Build IFD entries in strictly ascending tag order (TIFF 6.0 requirement).
    let mut entries: Vec<IfdEntry> = Vec::with_capacity(16);
    entries.push(IfdEntry {
        tag: 256,
        field_type: 4,
        count: 1,
        value_bytes: width.to_le_bytes(),
        extra: None,
    });
    entries.push(IfdEntry {
        tag: 257,
        field_type: 4,
        count: 1,
        value_bytes: height.to_le_bytes(),
        extra: None,
    });
    entries.push(if samples_per_pixel <= 2 {
        let mut vb = [0u8; 4];
        for i in 0..samples_per_pixel as usize {
            vb[i * 2..i * 2 + 2].copy_from_slice(&bits_per_sample.to_le_bytes());
        }
        IfdEntry {
            tag: 258,
            field_type: 3,
            count: samples_per_pixel as u32,
            value_bytes: vb,
            extra: None,
        }
    } else {
        IfdEntry {
            tag: 258,
            field_type: 3,
            count: samples_per_pixel as u32,
            value_bytes: [0; 4],
            extra: Some(bps_raw),
        }
    });
    entries.push(IfdEntry {
        tag: 259,
        field_type: 3,
        count: 1,
        value_bytes: [
            compression.to_le_bytes()[0],
            compression.to_le_bytes()[1],
            0,
            0,
        ],
        extra: None,
    });
    entries.push(IfdEntry {
        tag: 262,
        field_type: 3,
        count: 1,
        value_bytes: [
            photometric.to_le_bytes()[0],
            photometric.to_le_bytes()[1],
            0,
            0,
        ],
        extra: None,
    });
    // Tag 273 StripOffsets placeholder (patched below after computing exact offset).
    entries.push(IfdEntry {
        tag: 273,
        field_type: 4,
        count: 1,
        value_bytes: [0; 4],
        extra: None,
    });
    entries.push(IfdEntry {
        tag: 277,
        field_type: 3,
        count: 1,
        value_bytes: [
            samples_per_pixel.to_le_bytes()[0],
            samples_per_pixel.to_le_bytes()[1],
            0,
            0,
        ],
        extra: None,
    });
    entries.push(IfdEntry {
        tag: 278,
        field_type: 4,
        count: 1,
        value_bytes: height.to_le_bytes(),
        extra: None,
    });
    entries.push(IfdEntry {
        tag: 279,
        field_type: 4,
        count: 1,
        value_bytes: (strip_bytes.len() as u32).to_le_bytes(),
        extra: None,
    });
    entries.push(IfdEntry {
        tag: 284,
        field_type: 3,
        count: 1,
        value_bytes: [1, 0, 0, 0], // Chunky
        extra: None,
    });
    entries.push(IfdEntry {
        tag: 339,
        field_type: 3,
        count: 1,
        value_bytes: [
            sample_format.to_le_bytes()[0],
            sample_format.to_le_bytes()[1],
            0,
            0,
        ],
        extra: None,
    });
    entries.push(IfdEntry {
        tag: 33550,
        field_type: 12,
        count: 3,
        value_bytes: [0; 4],
        extra: Some(scale_raw),
    });
    entries.push(IfdEntry {
        tag: 33922,
        field_type: 12,
        count: 6,
        value_bytes: [0; 4],
        extra: Some(tie_raw),
    });
    entries.push(IfdEntry {
        tag: 34735,
        field_type: 3,
        count: (geokeys_raw.len() / 2) as u32,
        value_bytes: [0; 4],
        extra: Some(geokeys_raw),
    });
    entries.push(IfdEntry {
        tag: 34737,
        field_type: 2,
        count: ascii_bytes.len() as u32,
        value_bytes: [0; 4],
        extra: Some(ascii_bytes),
    });
    if let Some(nd) = nodata_ascii {
        let mut nd_bytes = nd.as_bytes().to_vec();
        nd_bytes.push(0);
        let count = nd_bytes.len() as u32;
        if count <= 4 {
            let mut vb = [0u8; 4];
            vb[..nd_bytes.len()].copy_from_slice(&nd_bytes);
            entries.push(IfdEntry {
                tag: 42113,
                field_type: 2,
                count,
                value_bytes: vb,
                extra: None,
            });
        } else {
            entries.push(IfdEntry {
                tag: 42113,
                field_type: 2,
                count,
                value_bytes: [0; 4],
                extra: Some(nd_bytes),
            });
        }
    }

    let ifd_start = 8usize;
    let ifd_len = 2 + entries.len() * 12 + 4;
    let mut extra_buf = Vec::new();
    let extra_base = ifd_start + ifd_len;
    for entry in &mut entries {
        if let Some(data) = entry.extra.take() {
            if extra_buf.len() % 2 == 1 {
                extra_buf.push(0);
            }
            let offset = (extra_base + extra_buf.len()) as u32;
            entry.value_bytes = offset.to_le_bytes();
            extra_buf.extend_from_slice(&data);
        }
    }
    let strip_offset = (extra_base + extra_buf.len()) as u32;
    if let Some(strip_entry) = entries.iter_mut().find(|e| e.tag == 273) {
        strip_entry.value_bytes = strip_offset.to_le_bytes();
    }

    let mut out = Vec::with_capacity(strip_offset as usize + strip_bytes.len());
    // TIFF 6.0 Little-Endian header
    out.extend_from_slice(b"II");
    push_u16_le(&mut out, 42);
    push_u32_le(&mut out, ifd_start as u32);
    // IFD
    push_u16_le(&mut out, entries.len() as u16);
    for e in &entries {
        push_u16_le(&mut out, e.tag);
        push_u16_le(&mut out, e.field_type);
        push_u32_le(&mut out, e.count);
        out.extend_from_slice(&e.value_bytes);
    }
    push_u32_le(&mut out, 0); // next IFD = none
    out.extend_from_slice(&extra_buf);
    out.extend_from_slice(&strip_bytes);
    Ok(out)
}

/// Write a single-band IEEE `f32` GeoTIFF (DSM, DTM, CHM) + optional `.tfw` companion worldfile.
#[allow(clippy::too_many_arguments)]
pub fn write_geotiff_f32(
    path: &Path,
    width: u32,
    height: u32,
    values: &[f32],
    min_x: f64,
    max_y: f64,
    cell_size: f64,
    crs: &CrsInfo,
    deflate: bool,
) -> Result<()> {
    let expected = width as usize * height as usize;
    if values.len() != expected {
        return Err(PccError::InvalidData(
            "GeoTIFF f32 buffer length does not match width*height".into(),
        ));
    }
    let mut raw = Vec::with_capacity(expected * 4);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let bytes = encode_geotiff_bytes(
        width,
        height,
        &raw,
        1,
        32,
        3, // IEEE float
        1, // BlackIsZero
        Some("-9999"),
        [cell_size, cell_size, 0.0],
        [min_x, max_y, 0.0],
        crs,
        deflate,
    )?;
    atomic_write_bytes(path, &bytes)
}

/// Write an 8-bit grayscale GeoTIFF (Hillshade, Ortho Intensity).
#[allow(clippy::too_many_arguments)]
pub fn write_geotiff_gray_u8(
    path: &Path,
    width: u32,
    height: u32,
    values: &[u8],
    min_x: f64,
    max_y: f64,
    cell_size: f64,
    crs: &CrsInfo,
    deflate: bool,
) -> Result<()> {
    if values.len() != width as usize * height as usize {
        return Err(PccError::InvalidData(
            "GeoTIFF gray buffer length does not match width*height".into(),
        ));
    }
    let bytes = encode_geotiff_bytes(
        width,
        height,
        values,
        1,
        8,
        1, // Unsigned int
        1, // BlackIsZero
        None,
        [cell_size, cell_size, 0.0],
        [min_x, max_y, 0.0],
        crs,
        deflate,
    )?;
    atomic_write_bytes(path, &bytes)
}

/// Write an 8-bit 3-band RGB GeoTIFF (Ortho RGB mosaic).
#[allow(clippy::too_many_arguments)]
pub fn write_geotiff_rgb_u8(
    path: &Path,
    width: u32,
    height: u32,
    rgb: &[u8],
    min_x: f64,
    max_y: f64,
    cell_size: f64,
    crs: &CrsInfo,
    deflate: bool,
) -> Result<()> {
    if rgb.len() != width as usize * height as usize * 3 {
        return Err(PccError::InvalidData(
            "GeoTIFF RGB buffer length does not match width*height*3".into(),
        ));
    }
    let bytes = encode_geotiff_bytes(
        width,
        height,
        rgb,
        3,
        8,
        1, // Unsigned int
        2, // RGB
        None,
        [cell_size, cell_size, 0.0],
        [min_x, max_y, 0.0],
        crs,
        deflate,
    )?;
    atomic_write_bytes(path, &bytes)
}

/// Write a companion ESRI `.tfw` worldfile using pixel-center upper-left coordinates.
pub fn write_tfw_worldfile(path: &Path, min_x: f64, max_y: f64, cell_size: f64) -> Result<()> {
    let content = format!(
        "{cell_size:.8}\n0.00000000\n0.00000000\n{:.8}\n{:.8}\n{:.8}\n",
        -cell_size,
        min_x + 0.5 * cell_size,
        max_y - 0.5 * cell_size
    );
    atomic_write_bytes(path, content.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::read::ZlibDecoder;
    use std::io::Read;

    #[test]
    fn geotiff_binary_ifd_tags_are_ascending_with_valid_geokeys_and_deflate() {
        let crs = CrsInfo {
            label: "NAD83 / Idaho West (EPSG:2243)".into(),
            units: "us-ft".into(),
            wkt: None,
        };
        assert_eq!(parse_epsg_from_crs(&crs), Some(2243));
        assert_eq!(linear_units_geokey(&crs.units), 9003);

        let vals = vec![100.5_f32, 101.25, 102.0, -9999.0];
        let tmp = std::env::temp_dir().join(format!("pcc_gtiff_test_{}.tif", std::process::id()));
        write_geotiff_f32(&tmp, 2, 2, &vals, 500_000.0, 5_200_010.0, 0.5, &crs, true).unwrap();
        let bytes = std::fs::read(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(&bytes[0..2], b"II");
        assert_eq!(u16::from_le_bytes([bytes[2], bytes[3]]), 42);
        let ifd = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let n_tags = u16::from_le_bytes(bytes[ifd..ifd + 2].try_into().unwrap()) as usize;
        let mut prev_tag = 0u16;
        let mut strip_off = 0usize;
        let mut strip_len = 0usize;
        let mut seen = Vec::new();
        for i in 0..n_tags {
            let p = ifd + 2 + i * 12;
            let tag = u16::from_le_bytes(bytes[p..p + 2].try_into().unwrap());
            assert!(
                tag > prev_tag,
                "IFD tags must be strictly ascending: {tag} <= {prev_tag}"
            );
            prev_tag = tag;
            seen.push(tag);
            let val = u32::from_le_bytes(bytes[p + 8..p + 12].try_into().unwrap());
            if tag == 273 {
                strip_off = val as usize;
            }
            if tag == 279 {
                strip_len = val as usize;
            }
        }
        for req in [
            256u16, 257, 258, 259, 262, 273, 277, 278, 279, 284, 339, 33550, 33922, 34735, 34737,
            42113,
        ] {
            assert!(seen.contains(&req), "missing TIFF/GeoTIFF tag {req}");
        }
        // Verify Deflate stream decompresses back to exact IEEE f32 values.
        let mut dec = ZlibDecoder::new(&bytes[strip_off..strip_off + strip_len]);
        let mut raw = Vec::new();
        dec.read_to_end(&mut raw).unwrap();
        assert_eq!(raw.len(), 16);
        let out0 = f32::from_le_bytes(raw[0..4].try_into().unwrap());
        assert!((out0 - 100.5).abs() < 1e-6);
    }
}
