//! Curved corridor alignment, stationing (`STA 12+45.3, 14.2' RT`), and LandXML 1.2 parser.
//!
//! Supports polyline centerlines from loaded/external DXF files or pure-Rust LandXML 1.2
//! `<Alignments><Alignment><CoordGeom>` (`<Line>`, `<Curve>`, `<Spiral>`). All geometry
//! computes in full `f64` world coordinates.

use crate::landxml_read::extract_xml_attr;
use crate::{DxfDocument, PccError, Result, SectionAlignment};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

/// Curved corridor alignment polyline with cumulative arc-length stations in `f64` world space.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorridorAlignment {
    pub name: String,
    pub start_station: f64,
    /// Ordered centerline vertices `[Easting, Northing, Elevation]` in `f64` world space.
    pub vertices_world: Vec<[f64; 3]>,
    /// Cumulative station at each vertex (same length as `vertices_world`).
    pub cum_stations: Vec<f64>,
    pub total_length: f64,
}

/// Result of projecting an arbitrary 2D world point onto a `CorridorAlignment`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StationOffset {
    pub station: f64,
    /// Signed perpendicular offset: positive = RIGHT (`RT`), negative = LEFT (`LT`).
    pub offset: f64,
    /// Local forward survey azimuth in degrees clockwise from `+Y` (North).
    pub azimuth_deg: f64,
    pub closest_world_xy: [f64; 2],
}

/// Orthonormal alignment frame evaluated at a specific station.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AlignmentFrame {
    pub station: f64,
    pub world_xy: [f64; 2],
    pub z: f64,
    /// Unit vector pointing up-station.
    pub forward_unit: [f64; 2],
    /// Unit vector pointing right-of-line (clockwise 90° from `forward_unit`).
    pub right_unit: [f64; 2],
    pub azimuth_deg: f64,
}

impl CorridorAlignment {
    /// Construct a validated alignment from ordered 3D world vertices and a starting station.
    pub fn from_polyline(
        name: impl Into<String>,
        vertices_world: Vec<[f64; 3]>,
        start_station: f64,
    ) -> Result<Self> {
        if vertices_world.len() < 2 {
            return Err(PccError::InvalidData(
                "Alignment requires at least 2 vertices".into(),
            ));
        }
        if !start_station.is_finite() {
            return Err(PccError::InvalidData(
                "Alignment start_station must be finite".into(),
            ));
        }
        let mut clean: Vec<[f64; 3]> = Vec::with_capacity(vertices_world.len());
        let mut cum = Vec::with_capacity(vertices_world.len());
        let mut total = 0.0_f64;
        for v in vertices_world {
            if !v.iter().all(|c| c.is_finite()) {
                return Err(PccError::InvalidData(
                    "Alignment vertices must have finite coordinates".into(),
                ));
            }
            if let Some(prev) = clean.last() {
                let seg = (v[0] - prev[0]).hypot(v[1] - prev[1]);
                if seg < 1e-6 {
                    continue;
                }
                total += seg;
            }
            clean.push(v);
            cum.push(start_station + total);
        }
        if clean.len() < 2 || total < 1e-4 {
            return Err(PccError::InvalidData(
                "Alignment has degenerate zero length".into(),
            ));
        }
        Ok(Self {
            name: name.into(),
            start_station,
            vertices_world: clean,
            cum_stations: cum,
            total_length: total,
        })
    }

    /// Build an alignment from the longest polyline on `layer_hint` (or overall) in a `DxfDocument`.
    pub fn from_dxf_document(doc: &DxfDocument, layer_hint: Option<&str>) -> Result<Self> {
        let best = doc
            .polylines
            .iter()
            .filter(|pl| {
                pl.vertices.len() >= 2
                    && match layer_hint {
                        Some(h) if !h.trim().is_empty() => pl.layer.eq_ignore_ascii_case(h.trim()),
                        _ => true,
                    }
            })
            .max_by(|a, b| {
                let len_a: f64 = a
                    .vertices
                    .windows(2)
                    .map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]))
                    .sum();
                let len_b: f64 = b
                    .vertices
                    .windows(2)
                    .map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]))
                    .sum();
                len_a.total_cmp(&len_b)
            })
            .ok_or_else(|| {
                PccError::InvalidData(
                    "DXF contains no matching alignment polyline (>= 2 vertices)".into(),
                )
            })?;
        Self::from_polyline(best.layer.clone(), best.vertices.clone(), 0.0)
    }

    #[inline]
    pub fn end_station(&self) -> f64 {
        self.start_station + self.total_length
    }

    /// Evaluate position, elevation, forward/right unit vectors, and bearing at `station`.
    pub fn sample_at_station(&self, station: f64) -> AlignmentFrame {
        let clamped = station.clamp(self.start_station, self.end_station());
        let mut seg_idx = 0usize;
        for i in 0..(self.cum_stations.len() - 1) {
            seg_idx = i;
            if clamped <= self.cum_stations[i + 1] {
                break;
            }
        }
        let s0 = self.cum_stations[seg_idx];
        let s1 = self.cum_stations[seg_idx + 1];
        let a = self.vertices_world[seg_idx];
        let b = self.vertices_world[seg_idx + 1];
        let seg_len = (s1 - s0).max(1e-9);
        let t = ((clamped - s0) / seg_len).clamp(0.0, 1.0);
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let inv = 1.0 / dx.hypot(dy).max(1e-9);
        let fwd = [dx * inv, dy * inv];
        let right = [fwd[1], -fwd[0]];
        let azimuth_deg = fwd[0].atan2(fwd[1]).to_degrees().rem_euclid(360.0);
        AlignmentFrame {
            station: clamped,
            world_xy: [a[0] + dx * t, a[1] + dy * t],
            z: a[2] + (b[2] - a[2]) * t,
            forward_unit: fwd,
            right_unit: right,
            azimuth_deg,
        }
    }

    /// Project a 2D world XY point onto the closest segment of the alignment.
    pub fn project_world_xy(&self, wx: f64, wy: f64) -> Option<StationOffset> {
        if !wx.is_finite() || !wy.is_finite() {
            return None;
        }
        let mut best_d2 = f64::INFINITY;
        let mut best = None;
        for i in 0..(self.vertices_world.len() - 1) {
            let a = self.vertices_world[i];
            let b = self.vertices_world[i + 1];
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let len2 = dx * dx + dy * dy;
            if len2 < 1e-12 {
                continue;
            }
            let len = len2.sqrt();
            let t = (((wx - a[0]) * dx + (wy - a[1]) * dy) / len2).clamp(0.0, 1.0);
            let cx = a[0] + t * dx;
            let cy = a[1] + t * dy;
            let ex = wx - cx;
            let ey = wy - cy;
            let d2 = ex * ex + ey * ey;
            if d2 < best_d2 {
                best_d2 = d2;
                let fwd = [dx / len, dy / len];
                let right = [fwd[1], -fwd[0]];
                let offset = ex * right[0] + ey * right[1];
                let station = self.cum_stations[i] + t * len;
                let azimuth_deg = fwd[0].atan2(fwd[1]).to_degrees().rem_euclid(360.0);
                best = Some(StationOffset {
                    station,
                    offset,
                    azimuth_deg,
                    closest_world_xy: [cx, cy],
                });
            }
        }
        best
    }

    /// Convert an alignment station into a perpendicular `SectionAlignment` in local cloud coords.
    pub fn to_section_alignment(
        &self,
        station: f64,
        origin_world: DVec3,
        depth: f32,
        half_width: Option<f32>,
    ) -> Result<SectionAlignment> {
        let frame = self.sample_at_station(station);
        SectionAlignment::new(
            [
                (frame.world_xy[0] - origin_world.x) as f32,
                (frame.world_xy[1] - origin_world.y) as f32,
            ],
            frame.azimuth_deg as f32,
            0.0,
            depth,
            half_width,
        )
    }
}

/// Format a station value in standard `XX+XX.X` survey stationing notation (e.g. `12+45.3`).
pub fn format_station(station: f64) -> String {
    let sign = if station < 0.0 { "-" } else { "" };
    let abs = station.abs();
    let hundreds = (abs / 100.0).floor() as i64;
    let rem = abs - hundreds as f64 * 100.0;
    format!("{sign}{hundreds}+{rem:04.1}")
}

/// Format station + offset readout (e.g. `STA 12+45.3, 14.2' RT` or `STA 12+45.3, 4.32 m LT`).
pub fn format_station_offset(station: f64, offset: f64, units: &str) -> String {
    let side = if offset.abs() < 1e-4 {
        "CL"
    } else if offset > 0.0 {
        "RT"
    } else {
        "LT"
    };
    let u = units.trim().to_ascii_lowercase();
    let is_ft = matches!(
        u.as_str(),
        "ft" | "us-ft" | "us_ft" | "intl-ft" | "intl_ft" | "feet" | "foot"
    );
    if side == "CL" {
        format!("STA {}, CL", format_station(station))
    } else if is_ft {
        format!(
            "STA {}, {:.1}' {}",
            format_station(station),
            offset.abs(),
            side
        )
    } else if !u.is_empty() && u != "unknown" {
        format!(
            "STA {}, {:.2} {} {}",
            format_station(station),
            offset.abs(),
            units.trim(),
            side
        )
    } else {
        format!(
            "STA {}, {:.2} {}",
            format_station(station),
            offset.abs(),
            side
        )
    }
}

/// Parse a LandXML `Northing Easting` space-separated pair into `[Easting, Northing, 0.0]`.
fn parse_ne_pair(body: &str) -> Option<[f64; 3]> {
    let vals: Vec<f64> = body
        .split_whitespace()
        .filter_map(|s| s.parse::<f64>().ok())
        .collect();
    if vals.len() >= 2 && vals[0].is_finite() && vals[1].is_finite() {
        let z = vals
            .get(2)
            .copied()
            .filter(|v| v.is_finite())
            .unwrap_or(0.0);
        Some([vals[1], vals[0], z])
    } else {
        None
    }
}

fn find_child_body<'a>(xml: &'a str, tag: &str) -> Option<&'a str> {
    let open_pat = format!("<{tag}");
    let start_rel = xml.find(&open_pat)?;
    let gt = xml[start_rel..].find('>')? + start_rel;
    if xml[start_rel..gt].trim_end().ends_with('/') {
        return None;
    }
    let close_pat = format!("</{tag}>");
    let end = xml[gt + 1..].find(&close_pat)? + gt + 1;
    Some(xml[gt + 1..end].trim())
}

fn find_child_open_tag<'a>(xml: &'a str, tag: &str) -> Option<&'a str> {
    let open_pat = format!("<{tag}");
    let start_rel = xml.find(&open_pat)?;
    let gt = xml[start_rel..].find('>')? + start_rel;
    Some(xml[start_rel + 1..gt].trim())
}

fn parse_cgpoint_map(xml: &str) -> HashMap<String, [f64; 3]> {
    let mut map = HashMap::new();
    let mut pos = 0usize;
    while let Some(rel_lt) = xml[pos..]
        .find("<CgPoint ")
        .or_else(|| xml[pos..].find("<CgPoint>"))
    {
        let lt = pos + rel_lt;
        let Some(rel_gt) = xml[lt..].find('>') else {
            break;
        };
        let gt = lt + rel_gt;
        let tag = xml[lt + 1..gt].trim();
        pos = gt + 1;
        if tag.ends_with('/') {
            continue;
        }
        let Some(rel_end) = xml[pos..].find("</CgPoint>") else {
            break;
        };
        let body = xml[pos..pos + rel_end].trim();
        pos += rel_end + 10;
        let Some(pt) = parse_ne_pair(body) else {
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

fn resolve_geom_point(
    elem: &str,
    tag: &str,
    cgpoints: &HashMap<String, [f64; 3]>,
) -> Option<[f64; 3]> {
    if let Some(body) = find_child_body(elem, tag) {
        if let Some(pt) = parse_ne_pair(body) {
            return Some(pt);
        }
    }
    let open = find_child_open_tag(elem, tag)?;
    let pref = extract_xml_attr(open, "pntRef")?;
    cgpoints.get(pref.trim()).copied()
}

fn discretize_curve(
    start: [f64; 3],
    end: [f64; 3],
    center: [f64; 3],
    clockwise: bool,
    declared_len: Option<f64>,
) -> Vec<[f64; 3]> {
    let r = (start[0] - center[0]).hypot(start[1] - center[1]);
    if r < 1e-4 {
        return vec![end];
    }
    let a0 = (start[1] - center[1]).atan2(start[0] - center[0]);
    let a1 = (end[1] - center[1]).atan2(end[0] - center[0]);
    let mut ccw = a1 - a0;
    while ccw <= 0.0 {
        ccw += std::f64::consts::TAU;
    }
    let mut cw = a1 - a0;
    while cw >= 0.0 {
        cw -= std::f64::consts::TAU;
    }
    let sweep = if let Some(len) = declared_len.filter(|v| v.is_finite() && *v > 0.0) {
        let ccw_err = (ccw * r - len).abs();
        let cw_err = (cw.abs() * r - len).abs();
        if cw_err < ccw_err {
            cw
        } else {
            ccw
        }
    } else if clockwise {
        cw
    } else {
        ccw
    };
    let arc_len = sweep.abs() * r;
    let steps = (arc_len / 1.0).ceil().clamp(6.0, 256.0) as usize;
    let mut out = Vec::with_capacity(steps);
    for i in 1..=steps {
        let t = i as f64 / steps as f64;
        let ang = a0 + sweep * t;
        out.push([
            center[0] + r * ang.cos(),
            center[1] + r * ang.sin(),
            start[2] + (end[2] - start[2]) * t,
        ]);
    }
    out
}

fn discretize_spiral(
    start: [f64; 3],
    end: [f64; 3],
    length: f64,
    r_start: f64,
    r_end: f64,
    clockwise: bool,
) -> Vec<[f64; 3]> {
    let chord_dx = end[0] - start[0];
    let chord_dy = end[1] - start[1];
    let chord = chord_dx.hypot(chord_dy);
    if length < 1e-4 || chord < 1e-4 {
        return vec![end];
    }
    // Simple curvature integration aligned to start->end chord endpoints (zero endpoint drift).
    let steps = (length / 1.0).ceil().clamp(6.0, 128.0) as usize;
    let k0 = if r_start.is_finite() && r_start > 1e-4 {
        1.0 / r_start
    } else {
        0.0
    };
    let k1 = if r_end.is_finite() && r_end > 1e-4 {
        1.0 / r_end
    } else {
        0.0
    };
    let sign = if clockwise { -1.0 } else { 1.0 };
    let ds = length / steps as f64;
    let mut raw = Vec::with_capacity(steps + 1);
    raw.push([0.0_f64, 0.0_f64]);
    let mut heading = 0.0_f64;
    let mut x = 0.0_f64;
    let mut y = 0.0_f64;
    for i in 0..steps {
        let t_mid = (i as f64 + 0.5) / steps as f64;
        let k = k0 + (k1 - k0) * t_mid;
        heading += sign * k * ds;
        x += heading.cos() * ds;
        y += heading.sin() * ds;
        raw.push([x, y]);
    }
    let rx = raw[steps][0];
    let ry = raw[steps][1];
    let r_len = rx.hypot(ry).max(1e-9);
    let scale = chord / r_len;
    let rot = chord_dy.atan2(chord_dx) - ry.atan2(rx);
    let (sr, cr) = rot.sin_cos();
    raw.into_iter()
        .skip(1)
        .enumerate()
        .map(|(idx, p)| {
            let t = (idx + 1) as f64 / steps as f64;
            [
                start[0] + scale * (cr * p[0] - sr * p[1]),
                start[1] + scale * (sr * p[0] + cr * p[1]),
                start[2] + (end[2] - start[2]) * t,
            ]
        })
        .collect()
}

/// Parse a LandXML 1.2 `.xml` `<Alignment>` (`<Line>`, `<Curve>`, `<Spiral>`).
pub fn parse_landxml_alignment(path: &Path) -> Result<CorridorAlignment> {
    let raw = crate::landxml_read::read_landxml_text(path)?;
    parse_landxml_alignment_str(&raw)
}

/// Parse a LandXML 1.2 `<Alignment>` directly from an XML string.
pub fn parse_landxml_alignment_str(xml: &str) -> Result<CorridorAlignment> {
    let align_start = xml
        .find("<Alignment ")
        .or_else(|| xml.find("<Alignment>"))
        .ok_or_else(|| PccError::InvalidData("LandXML contains no <Alignment> element".into()))?;
    let align_gt = xml[align_start..]
        .find('>')
        .ok_or_else(|| PccError::InvalidData("Malformed <Alignment> tag".into()))?
        + align_start;
    let align_tag = &xml[align_start + 1..align_gt];
    let name = extract_xml_attr(align_tag, "name")
        .unwrap_or("ALIGNMENT")
        .to_string();
    let sta_start = extract_xml_attr(align_tag, "staStart")
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(0.0);
    let align_end = xml[align_gt..]
        .find("</Alignment>")
        .map(|o| align_gt + o)
        .unwrap_or(xml.len());
    let body = &xml[align_gt + 1..align_end];
    let cgpoints = parse_cgpoint_map(xml);

    let mut verts: Vec<[f64; 3]> = Vec::new();
    let mut pos = 0usize;
    while let Some(rel_lt) = body[pos..].find('<') {
        let lt = pos + rel_lt;
        let Some(rel_gt) = body[lt..].find('>') else {
            break;
        };
        let gt = lt + rel_gt;
        let tag = body[lt + 1..gt].trim();
        pos = gt + 1;
        let tname = tag
            .split(|c: char| c.is_whitespace() || c == '/')
            .next()
            .unwrap_or("");
        if !matches!(tname, "Line" | "Curve" | "Spiral") || tag.ends_with('/') {
            continue;
        }
        let close = format!("</{tname}>");
        let Some(rel_end) = body[pos..].find(&close) else {
            continue;
        };
        let elem = &body[pos..pos + rel_end];
        pos += rel_end + close.len();

        let Some(start) = resolve_geom_point(elem, "Start", &cgpoints) else {
            continue;
        };
        let Some(end) = resolve_geom_point(elem, "End", &cgpoints) else {
            continue;
        };
        if verts.is_empty() {
            verts.push(start);
        }
        match tname {
            "Line" => verts.push(end),
            "Curve" => {
                let cw = extract_xml_attr(tag, "rot").is_some_and(|r| r.eq_ignore_ascii_case("cw"));
                let declared_len =
                    extract_xml_attr(tag, "length").and_then(|s| s.parse::<f64>().ok());
                if let Some(center) = resolve_geom_point(elem, "Center", &cgpoints) {
                    verts.extend(discretize_curve(start, end, center, cw, declared_len));
                } else {
                    verts.push(end);
                }
            }
            "Spiral" => {
                let cw = extract_xml_attr(tag, "rot").is_some_and(|r| r.eq_ignore_ascii_case("cw"));
                let length = extract_xml_attr(tag, "length")
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or_else(|| (end[0] - start[0]).hypot(end[1] - start[1]));
                let r_start = extract_xml_attr(tag, "radiusStart")
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(f64::INFINITY);
                let r_end = extract_xml_attr(tag, "radiusEnd")
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(f64::INFINITY);
                verts.extend(discretize_spiral(start, end, length, r_start, r_end, cw));
            }
            _ => {}
        }
    }

    CorridorAlignment::from_polyline(name, verts, sta_start)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curved_90deg_alignment_stationing_and_format_match_exact_survey_notation() {
        let xml = r#"<LandXML><Alignments>
            <Alignment name="HWY95" staStart="1200.0">
                <CoordGeom>
                    <Line><Start>0 0</Start><End>0 45.3</End></Line>
                    <Curve rot="cw"><Start>0 45.3</Start><Center>-20 45.3</Center><End>-20 65.3</End></Curve>
                </CoordGeom>
            </Alignment>
        </Alignments></LandXML>"#;
        let al = parse_landxml_alignment_str(xml).unwrap();
        assert_eq!(al.name, "HWY95");
        let expected_len = 45.3 + std::f64::consts::FRAC_PI_2 * 20.0;
        assert!(
            (al.total_length - expected_len).abs() < 0.05,
            "len={}",
            al.total_length
        );

        let proj = al.project_world_xy(25.3, -14.2).unwrap();
        assert!((proj.station - 1225.3).abs() < 0.05, "sta={}", proj.station);
        assert!((proj.offset - 14.2).abs() < 0.05, "off={}", proj.offset);
        assert_eq!(
            format_station_offset(proj.station, proj.offset, "us-ft"),
            "STA 12+25.3, 14.2' RT"
        );
        assert_eq!(
            format_station_offset(1245.3, -4.32, "m"),
            "STA 12+45.3, 4.32 m LT"
        );

        // At curve midpoint (~45 deg around CW arc), tangent faces SE (azimuth ~135°).
        let mid_frame = al.sample_at_station(1245.3 + std::f64::consts::FRAC_PI_4 * 20.0);
        assert!(
            (mid_frame.azimuth_deg - 135.0).abs() < 5.0,
            "az={}",
            mid_frame.azimuth_deg
        );
    }

    #[test]
    fn parse_landxml_alignment_reads_iso_8859_1_file() {
        let xml = concat!(
            "<?xml version=\"1.0\" encoding=\"ISO-8859-1\"?>",
            "<LandXML><Alignments><Alignment name=\"caf\u{e9}\" staStart=\"0\">",
            "<CoordGeom><Line><Start>0 0</Start><End>0 10</End></Line></CoordGeom>",
            "</Alignment></Alignments></LandXML>"
        );
        let latin1: Vec<u8> = xml.chars().map(|c| c as u8).collect();
        let path =
            std::env::temp_dir().join(format!("pcc_lx_align_latin1_{}.xml", std::process::id()));
        std::fs::write(&path, latin1).unwrap();
        let al = parse_landxml_alignment(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(al.name, "café");
        assert!((al.total_length - 10.0).abs() < 1e-9);
    }

    #[test]
    fn parse_landxml_alignment_resolves_pntref_start_and_end() {
        let xml = r#"<LandXML>
            <CgPoints>
                <CgPoint name="10">0 0 0</CgPoint>
                <CgPoint name="11">0 25 0</CgPoint>
            </CgPoints>
            <Alignments>
                <Alignment name="REF" staStart="100">
                    <CoordGeom>
                        <Line>
                            <Start pntRef="10"/>
                            <End pntRef="11"/>
                        </Line>
                    </CoordGeom>
                </Alignment>
            </Alignments>
        </LandXML>"#;
        let al = parse_landxml_alignment_str(xml).unwrap();
        assert_eq!(al.name, "REF");
        assert!((al.total_length - 25.0).abs() < 1e-9);
        assert!((al.start_station - 100.0).abs() < 1e-9);
    }

    #[test]
    fn parse_landxml_curve_prefers_declared_length_over_wrong_rot() {
        // Quarter circle radius 20 from east to north. Short CCW arc is ~31.416.
        // rot="cw" would otherwise take the long way around.
        let xml = r#"<LandXML><Alignments>
            <Alignment name="ARC" staStart="0">
                <CoordGeom>
                    <Curve rot="cw" length="31.4159265359">
                        <Start>0 20</Start>
                        <Center>0 0</Center>
                        <End>20 0</End>
                    </Curve>
                </CoordGeom>
            </Alignment>
        </Alignments></LandXML>"#;
        let al = parse_landxml_alignment_str(xml).unwrap();
        let expected = std::f64::consts::FRAC_PI_2 * 20.0;
        assert!(
            (al.total_length - expected).abs() < 0.05,
            "len={}",
            al.total_length
        );
    }
}
