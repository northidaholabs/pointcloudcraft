//! Pure-Rust LandXML 1.2 `<Surface>` parser and spatially indexed barycentric Z sampler.
//!
//! Converts LandXML `Northing Easting Elevation` (`Y X Z`) `<P>` entries back into
//! PointCloudCraft `[Easting, Northing, Elevation]` (`[X, Y, Z]`) in full `f64` world precision.

use crate::{BareEarthSurface, PccError, Result};
use std::collections::HashMap;
use std::path::Path;

/// Decode LandXML bytes as text.
///
/// Accepts UTF-8 (with or without BOM), UTF-16 with BOM, and ISO-8859-1 /
/// Windows-1252 when the XML declaration or payload is not valid UTF-8.
pub(crate) fn decode_landxml_bytes(bytes: &[u8]) -> Result<String> {
    if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        return String::from_utf8(bytes[3..].to_vec()).map_err(|e| {
            PccError::InvalidData(format!("LandXML UTF-8 BOM payload is invalid: {e}"))
        });
    }
    if bytes.starts_with(&[0xFF, 0xFE]) {
        return decode_utf16(bytes, true);
    }
    if bytes.starts_with(&[0xFE, 0xFF]) {
        return decode_utf16(bytes, false);
    }
    match std::str::from_utf8(bytes) {
        Ok(s) => Ok(s.to_string()),
        Err(_) => Ok(bytes.iter().map(|&b| b as char).collect()),
    }
}

fn decode_utf16(bytes: &[u8], little_endian: bool) -> Result<String> {
    if bytes.len() < 2 || !bytes.len().is_multiple_of(2) {
        return Err(PccError::InvalidData(
            "LandXML UTF-16 payload has an odd byte length".into(),
        ));
    }
    let mut units = Vec::with_capacity(bytes.len() / 2);
    for chunk in bytes[2..].as_chunks::<2>().0 {
        let unit = if little_endian {
            u16::from_le_bytes(*chunk)
        } else {
            u16::from_be_bytes(*chunk)
        };
        units.push(unit);
    }
    String::from_utf16(&units)
        .map_err(|e| PccError::InvalidData(format!("LandXML UTF-16 payload is invalid: {e}")))
}

/// Read a LandXML file from disk and decode it to Unicode text.
pub(crate) fn read_landxml_text(path: &Path) -> Result<String> {
    let bytes = std::fs::read(path)?;
    decode_landxml_bytes(&bytes)
}

/// Extract attribute value (double or single quoted) from an XML opening tag slice.
pub(crate) fn extract_xml_attr<'a>(tag: &'a str, attr: &str) -> Option<&'a str> {
    let needle = format!("{attr}=");
    let pos = tag.find(&needle)?;
    let rest = tag[pos + needle.len()..].trim_start();
    let quote = rest.chars().next()?;
    if quote != '"' && quote != '\'' {
        return None;
    }
    let inner = &rest[1..];
    let end = inner.find(quote)?;
    Some(&inner[..end])
}

/// Parse a LandXML 1.2 `.xml` file containing a `<Surface>` (`<Pnts>` + `<Faces>`).
pub fn parse_landxml_surface(path: &Path) -> Result<BareEarthSurface> {
    let raw = read_landxml_text(path)?;
    parse_landxml_surface_str(&raw)
}

fn parse_nez_point(body: &str) -> Option<[f64; 3]> {
    let vals: Vec<f64> = body
        .split_whitespace()
        .filter_map(|s| s.parse::<f64>().ok())
        .collect();
    if vals.len() >= 3 && vals[..3].iter().all(|v| v.is_finite()) {
        // LandXML stores `Northing Easting Elevation` -> PCC `[Easting, Northing, Elevation]`.
        Some([vals[1], vals[0], vals[2]])
    } else {
        None
    }
}

fn next_surface_start(xml: &str, from: usize) -> Option<usize> {
    let a = xml[from..].find("<Surface ").map(|i| from + i);
    let b = xml[from..].find("<Surface>").map(|i| from + i);
    match (a, b) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

fn first_surface_slice(xml: &str) -> &str {
    let mut from = 0usize;
    let mut first_any = None;
    while let Some(start) = next_surface_start(xml, from) {
        let rest = &xml[start..];
        let end = rest.find("</Surface>").unwrap_or(rest.len());
        let slice = &rest[..end];
        if first_any.is_none() {
            first_any = Some(slice);
        }
        let has_point = slice.contains("<P ") || slice.contains("<P>") || slice.contains("<P/");
        let has_face = slice.contains("<F>") || slice.contains("<F ");
        if has_point && has_face {
            return slice;
        }
        from = start + end.max(1);
    }
    first_any.unwrap_or(xml)
}

fn parse_cgpoint_map(xml: &str) -> HashMap<String, [f64; 3]> {
    let mut map = HashMap::new();
    let mut pos = 0usize;
    while let Some(rel_lt) = xml[pos..].find('<') {
        let lt = pos + rel_lt;
        let Some(rel_gt) = xml[lt..].find('>') else {
            break;
        };
        let gt = lt + rel_gt;
        let tag = xml[lt + 1..gt].trim();
        pos = gt + 1;
        if tag.starts_with("!--") || tag.starts_with('?') || tag.starts_with('/') {
            continue;
        }
        let tag_name = tag
            .split(|c: char| c.is_whitespace() || c == '/')
            .next()
            .unwrap_or("");
        if tag_name != "CgPoint" || tag.ends_with('/') {
            continue;
        }
        let Some(rel_end) = xml[pos..].find("</CgPoint>") else {
            break;
        };
        let body = xml[pos..pos + rel_end].trim();
        pos += rel_end + 10;
        let Some(pt) = parse_nez_point(body) else {
            continue;
        };
        if let Some(name) = extract_xml_attr(tag, "name") {
            map.insert(name.trim().to_string(), pt);
        }
        if let Some(oid) = extract_xml_attr(tag, "oID") {
            map.entry(oid.trim().to_string()).or_insert(pt);
        }
    }
    map
}

/// Parse a LandXML 1.2 `<Surface>` directly from an XML string.
///
/// Reads the first `<Surface>` TIN only, resolves `<P pntRef>` through `<CgPoint>`,
/// and skips faces marked invisible with `i="1"`.
pub fn parse_landxml_surface_str(xml: &str) -> Result<BareEarthSurface> {
    let cgpoints = parse_cgpoint_map(xml);
    let xml = first_surface_slice(xml);
    let mut id_to_idx: HashMap<String, usize> = HashMap::new();
    let mut nodes: Vec<[f64; 3]> = Vec::new();
    let mut faces: Vec<[usize; 3]> = Vec::new();
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;

    let mut pos = 0usize;
    while let Some(rel_lt) = xml[pos..].find('<') {
        let lt = pos + rel_lt;
        let Some(rel_gt) = xml[lt..].find('>') else {
            break;
        };
        let gt = lt + rel_gt;
        let tag = xml[lt + 1..gt].trim();
        pos = gt + 1;

        if tag.starts_with("!--") || tag.starts_with('?') || tag.starts_with('/') {
            continue;
        }
        // Match `<P id="...">N E Z</P>` (avoiding `<Pnts>` or `<Project>`).
        let tag_name = tag
            .split(|c: char| c.is_whitespace() || c == '/')
            .next()
            .unwrap_or("");
        if tag_name == "P" {
            let Some(id) = extract_xml_attr(tag, "id") else {
                continue;
            };
            let self_closing = tag.ends_with('/');
            let mut pt = None;
            if !self_closing {
                let Some(rel_end) = xml[pos..].find("</P>") else {
                    return Err(PccError::InvalidData("Unclosed <P> tag in LandXML".into()));
                };
                let body = xml[pos..pos + rel_end].trim();
                pos += rel_end + 4;
                pt = parse_nez_point(body);
                if pt.is_none() && extract_xml_attr(tag, "pntRef").is_none() {
                    return Err(PccError::InvalidData(format!(
                        "Invalid LandXML <P id=\"{id}\"> coordinates: '{body}'"
                    )));
                }
            }
            if pt.is_none() {
                if let Some(pref) = extract_xml_attr(tag, "pntRef") {
                    pt = cgpoints.get(pref.trim()).copied();
                }
            }
            let Some(pt) = pt else {
                return Err(PccError::InvalidData(format!(
                    "LandXML <P id=\"{id}\"> has no coordinates or resolvable pntRef"
                )));
            };
            z_min = z_min.min(pt[2]);
            z_max = z_max.max(pt[2]);
            let idx = nodes.len();
            id_to_idx.insert(id.trim().to_string(), idx);
            nodes.push(pt);
        } else if tag_name == "F" && !tag.ends_with('/') {
            let Some(rel_end) = xml[pos..].find("</F>") else {
                return Err(PccError::InvalidData("Unclosed <F> tag in LandXML".into()));
            };
            let body = xml[pos..pos + rel_end].trim();
            pos += rel_end + 4;
            if extract_xml_attr(tag, "i").is_some_and(|v| v.trim() == "1") {
                continue;
            }
            let ids: Vec<&str> = body.split_whitespace().collect();
            if ids.len() < 3 {
                continue;
            }
            let (Some(&a), Some(&b), Some(&c)) = (
                id_to_idx.get(ids[0]),
                id_to_idx.get(ids[1]),
                id_to_idx.get(ids[2]),
            ) else {
                continue;
            };
            faces.push([a, b, c]);
        }
    }

    if nodes.is_empty() || faces.is_empty() {
        return Err(PccError::InvalidData(
            "LandXML file contains no valid <P>/<F> TIN surface".into(),
        ));
    }

    let origin_world = [nodes[0][0], nodes[0][1], z_min];
    Ok(BareEarthSurface {
        origin_world,
        nodes,
        faces,
        contours: Vec::new(),
        z_min,
        z_max,
    })
}

/// 2D spatially hashed triangle index for fast `f64` barycentric elevation lookups.
pub struct SurfaceGridSampler<'a> {
    surface: &'a BareEarthSurface,
    min_x: f64,
    min_y: f64,
    cell: f64,
    buckets: HashMap<(i64, i64), Vec<usize>>,
}

impl<'a> SurfaceGridSampler<'a> {
    pub fn new(surface: &'a BareEarthSurface) -> Self {
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for n in &surface.nodes {
            min_x = min_x.min(n[0]);
            min_y = min_y.min(n[1]);
            max_x = max_x.max(n[0]);
            max_y = max_y.max(n[1]);
        }
        let span = (max_x - min_x).hypot(max_y - min_y).max(1.0);
        let target_cells = (surface.faces.len() as f64).sqrt().clamp(8.0, 256.0);
        let cell = (span / target_cells).max(0.5);
        let mut buckets: HashMap<(i64, i64), Vec<usize>> = HashMap::new();

        for (fi, f) in surface.faces.iter().enumerate() {
            let (a, b, c) = (
                surface.nodes[f[0]],
                surface.nodes[f[1]],
                surface.nodes[f[2]],
            );
            let tmin_x = a[0].min(b[0]).min(c[0]);
            let tmax_x = a[0].max(b[0]).max(c[0]);
            let tmin_y = a[1].min(b[1]).min(c[1]);
            let tmax_y = a[1].max(b[1]).max(c[1]);
            let x0 = ((tmin_x - min_x) / cell).floor() as i64;
            let x1 = ((tmax_x - min_x) / cell).floor() as i64;
            let y0 = ((tmin_y - min_y) / cell).floor() as i64;
            let y1 = ((tmax_y - min_y) / cell).floor() as i64;
            if (x1 - x0).saturating_mul(y1 - y0) > 4096 {
                continue;
            }
            for gx in x0..=x1 {
                for gy in y0..=y1 {
                    buckets.entry((gx, gy)).or_default().push(fi);
                }
            }
        }

        Self {
            surface,
            min_x,
            min_y,
            cell,
            buckets,
        }
    }

    /// Interpolate exact `f64` surface elevation at `(wx, wy)`, or `None` if outside the TIN.
    pub fn sample_z(&self, wx: f64, wy: f64) -> Option<f64> {
        let gx = ((wx - self.min_x) / self.cell).floor() as i64;
        let gy = ((wy - self.min_y) / self.cell).floor() as i64;
        let tris = self.buckets.get(&(gx, gy))?;
        const EPS: f64 = -1e-9;
        for &fi in tris {
            let f = self.surface.faces[fi];
            let a = self.surface.nodes[f[0]];
            let b = self.surface.nodes[f[1]];
            let c = self.surface.nodes[f[2]];
            let denom = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
            if denom.abs() < 1e-12 {
                continue;
            }
            let w0 = ((b[1] - c[1]) * (wx - c[0]) + (c[0] - b[0]) * (wy - c[1])) / denom;
            let w1 = ((c[1] - a[1]) * (wx - c[0]) + (a[0] - c[0]) * (wy - c[1])) / denom;
            let w2 = 1.0 - w0 - w1;
            if w0 >= EPS && w1 >= EPS && w2 >= EPS {
                return Some(w0 * a[2] + w1 * b[2] + w2 * c[2]);
            }
        }
        None
    }
}

/// Convenience single-point TIN elevation lookup (builds spatial index once; use
/// `SurfaceGridSampler` directly for bulk sampling).
pub fn sample_surface_z_at(surface: &BareEarthSurface, wx: f64, wy: f64) -> Option<f64> {
    SurfaceGridSampler::new(surface).sample_z(wx, wy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{write_landxml_1_2, CrsInfo};

    #[test]
    fn landxml_surface_roundtrip_preserves_yxz_swap_and_barycentric_elevation() {
        let surf = BareEarthSurface {
            origin_world: [500_000.0, 5_200_000.0, 100.0],
            nodes: vec![
                [500_000.0, 5_200_000.0, 100.0],
                [500_010.0, 5_200_000.0, 102.0],
                [500_010.0, 5_200_010.0, 104.0],
                [500_000.0, 5_200_010.0, 102.0],
            ],
            faces: vec![[0, 1, 2], [0, 2, 3]],
            contours: Vec::new(),
            z_min: 100.0,
            z_max: 104.0,
        };
        let path = std::env::temp_dir().join(format!("pcc_lx_rt_{}.xml", std::process::id()));
        write_landxml_1_2(&surf, &CrsInfo::default(), &path).unwrap();
        let parsed = parse_landxml_surface(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(parsed.nodes.len(), 4);
        assert_eq!(parsed.faces.len(), 2);
        for (a, b) in surf.nodes.iter().zip(parsed.nodes.iter()) {
            assert!((a[0] - b[0]).abs() < 1e-4);
            assert!((a[1] - b[1]).abs() < 1e-4);
            assert!((a[2] - b[2]).abs() < 1e-4);
        }
        let sampler = SurfaceGridSampler::new(&parsed);
        let z_mid = sampler.sample_z(500_005.0, 5_200_005.0).unwrap();
        assert!((z_mid - 102.0).abs() < 1e-3, "got {z_mid}");
        assert!(sampler.sample_z(500_050.0, 5_200_050.0).is_none());
    }

    #[test]
    fn decode_landxml_bytes_accepts_iso_8859_1_and_utf16() {
        let latin1 =
            b"<?xml version=\"1.0\" encoding=\"ISO-8859-1\"?><LandXML><!-- caf\xe9 --></LandXML>";
        let decoded = decode_landxml_bytes(latin1).unwrap();
        assert!(decoded.contains("caf\u{e9}"));

        let mut utf16 = vec![0xFF, 0xFE];
        for u in "<LandXML/>".encode_utf16() {
            utf16.extend_from_slice(&u.to_le_bytes());
        }
        assert_eq!(decode_landxml_bytes(&utf16).unwrap(), "<LandXML/>");
    }

    #[test]
    fn parse_landxml_surface_reads_iso_8859_1_file() {
        let xml = concat!(
            "<?xml version=\"1.0\" encoding=\"ISO-8859-1\"?>\n",
            "<LandXML><Surfaces><Surface name=\"caf\u{e9}\"><Definition surfType=\"TIN\">",
            "<Pnts>",
            "<P id=\"1\">0 0 1</P><P id=\"2\">0 10 1</P><P id=\"3\">10 0 1</P>",
            "</Pnts><Faces><F>1 2 3</F></Faces>",
            "</Definition></Surface></Surfaces></LandXML>"
        );
        let latin1: Vec<u8> = xml.chars().map(|c| c as u8).collect();
        let path = std::env::temp_dir().join(format!("pcc_lx_latin1_{}.xml", std::process::id()));
        std::fs::write(&path, latin1).unwrap();
        let parsed = parse_landxml_surface(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(parsed.nodes.len(), 3);
        assert_eq!(parsed.faces.len(), 1);
    }

    #[test]
    fn parse_landxml_surface_reads_first_tin_only() {
        let xml = r#"<LandXML><Surfaces>
            <Surface name="EG"><Definition surfType="TIN"><Pnts>
                <P id="1">0 0 10</P><P id="2">0 10 10</P><P id="3">10 0 10</P>
            </Pnts><Faces><F>1 2 3</F></Faces></Definition></Surface>
            <Surface name="FG"><Definition surfType="TIN"><Pnts>
                <P id="1">0 0 20</P><P id="2">0 20 20</P><P id="3">20 0 20</P><P id="4">20 20 20</P>
            </Pnts><Faces><F>1 2 3</F><F>2 4 3</F></Faces></Definition></Surface>
        </Surfaces></LandXML>"#;
        let parsed = parse_landxml_surface_str(xml).unwrap();
        assert_eq!(parsed.nodes.len(), 3);
        assert_eq!(parsed.faces.len(), 1);
        assert!((parsed.z_min - 10.0).abs() < 1e-9);
        assert!((parsed.nodes[1][0] - 10.0).abs() < 1e-9);
    }

    #[test]
    fn parse_landxml_surface_skips_non_tin_surface_before_first_tin() {
        let xml = r#"<LandXML><Surfaces>
            <Surface name="BRIDGE"><SourceData><Breaklines><Breakline><PntList3D>0 0 1 1 0 1</PntList3D></Breakline></Breaklines></SourceData></Surface>
            <Surface name="EG"><Definition surfType="TIN"><Pnts>
                <P id="1">0 0 10</P><P id="2">0 10 10</P><P id="3">10 0 10</P>
            </Pnts><Faces><F>1 2 3</F></Faces></Definition></Surface>
        </Surfaces></LandXML>"#;
        let parsed = parse_landxml_surface_str(xml).unwrap();
        assert_eq!(parsed.nodes.len(), 3);
        assert_eq!(parsed.faces.len(), 1);
        assert!((parsed.z_max - 10.0).abs() < 1e-9);
    }

    #[test]
    fn parse_landxml_surface_resolves_pntref_and_skips_invisible_faces() {
        let xml = r#"<LandXML>
            <CgPoints>
                <CgPoint name="1">0 0 5</CgPoint>
                <CgPoint name="2">0 10 6</CgPoint>
                <CgPoint name="3">10 0 7</CgPoint>
                <CgPoint name="4">10 10 8</CgPoint>
            </CgPoints>
            <Surfaces><Surface name="TIN"><Definition surfType="TIN"><Pnts>
                <P id="1" pntRef="1"/>
                <P id="2" pntRef="2"/>
                <P id="3" pntRef="3"/>
                <P id="4" pntRef="4"/>
            </Pnts><Faces>
                <F>1 2 3</F>
                <F i="1">2 4 3</F>
            </Faces></Definition></Surface></Surfaces>
        </LandXML>"#;
        let parsed = parse_landxml_surface_str(xml).unwrap();
        assert_eq!(parsed.nodes.len(), 4);
        assert_eq!(parsed.faces.len(), 1);
        assert!((parsed.nodes[0][0] - 0.0).abs() < 1e-9);
        assert!((parsed.nodes[0][1] - 0.0).abs() < 1e-9);
        assert!((parsed.nodes[0][2] - 5.0).abs() < 1e-9);
        assert!((parsed.nodes[3][2] - 8.0).abs() < 1e-9);
    }
}
