use crate::{PccError, PointCloud, QaQueue, QaStatus, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

/// DXF AutoCAD version written by PointCloudCraft (R12 / AC1009).
pub const DXF_ACADVER: &str = "AC1009";
pub const DXF_FORMAT_LABEL: &str = "R12 (AC1009)";
/// Canonical validation error message when a closed polygon has fewer than 3 vertices.
pub const CLOSED_POLYGON_MIN_VERTS_ERR: &str =
    "Invalid params: closed polygon requires at least 3 vertices";

/// A layered 3D polyline in full f64 world coordinates for DXF export.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DxfPolyline3d {
    pub layer: String,
    pub vertices: Vec<[f64; 3]>,
    pub closed: bool,
}

/// Provenance of a CAD feature in the Punchcard Review workflow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeatureOrigin {
    AiExtracted,
    AddedByHuman,
}

/// Human review verdict for any extracted or manually added CAD feature.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeatureReviewStatus {
    #[default]
    Unreviewed,
    Verified,
    Rejected,
}

/// Per-layer punchcard progress summary (orthogonal origin & review status).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerPunchcardSummary {
    pub total: usize,
    pub verified: usize,
    pub rejected: usize,
    pub unreviewed: usize,
    pub added_by_human: usize,
}

/// Deterministic, index-independent ID for a 3D point feature (mm-quantized world coords).
pub fn feature_id_for_point(layer: &str, pos: [f64; 3]) -> String {
    format!(
        "PT:{}:{},{},{}",
        layer,
        (pos[0] * 1000.0).round() as i64,
        (pos[1] * 1000.0).round() as i64,
        (pos[2] * 1000.0).round() as i64
    )
}

/// Deterministic, index-independent ID for a 3D polyline feature (mm-quantized endpoints & count).
pub fn feature_id_for_polyline(layer: &str, vertices: &[[f64; 3]]) -> String {
    let first = vertices.first().copied().unwrap_or([0.0; 3]);
    let last = vertices.last().copied().unwrap_or([0.0; 3]);
    format!(
        "PL:{}:{}:{},{},{}:{},{},{}",
        layer,
        vertices.len(),
        (first[0] * 1000.0).round() as i64,
        (first[1] * 1000.0).round() as i64,
        (first[2] * 1000.0).round() as i64,
        (last[0] * 1000.0).round() as i64,
        (last[1] * 1000.0).round() as i64,
        (last[2] * 1000.0).round() as i64
    )
}

/// A layered 3D point marker (e.g., POLE, SIGN, manhole) in full f64 world coordinates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DxfPoint3d {
    pub layer: String,
    pub pos: [f64; 3],
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DxfDocument {
    pub polylines: Vec<DxfPolyline3d>,
    #[serde(default)]
    pub points: Vec<DxfPoint3d>,
    /// Optional single-line DXF `999` header comment (e.g. license attribution).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub header_comment: Option<String>,
}

/// Strict R12 (AC1009) DXF layer-name validation: ASCII alphanumeric, `_`, `-`, `$` only
/// (no spaces, newlines, or control characters; max 31 chars for strict R12 compatibility).
pub fn validate_layer_name(layer: &str) -> Result<()> {
    if layer.is_empty()
        || layer.len() > 31
        || !layer
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '$'))
    {
        return Err(PccError::InvalidData(format!(
            "Invalid R12 DXF layer name: {:?}",
            layer
        )));
    }
    Ok(())
}

impl DxfDocument {
    pub fn add_polyline(
        &mut self,
        layer: impl Into<String>,
        vertices: Vec<[f64; 3]>,
        closed: bool,
    ) -> Result<()> {
        let layer = layer.into();
        validate_layer_name(&layer)?;
        if vertices.len() >= 2 {
            self.polylines.push(DxfPolyline3d {
                layer,
                vertices,
                closed,
            });
        }
        Ok(())
    }

    pub fn add_point(&mut self, layer: impl Into<String>, pos: [f64; 3]) -> Result<()> {
        let layer = layer.into();
        validate_layer_name(&layer)?;
        if !pos[0].is_finite() || !pos[1].is_finite() || !pos[2].is_finite() {
            return Err(PccError::InvalidData(
                "DXF POINT coordinates must be finite numbers".into(),
            ));
        }
        self.points.push(DxfPoint3d { layer, pos });
        Ok(())
    }

    /// Build the baseline synthetic corridor polylines for the built-in demo cloud.
    /// Single source of truth shared by both 3D viewport overlay and DXF export.
    pub fn demo_baseline(cloud: &PointCloud) -> Result<Self> {
        let mut doc = Self::default();
        if cloud.is_demo {
            let o = cloud.origin_world;
            doc.add_polyline(
                "PAVEMENT_EDGE",
                vec![
                    [o.x - 40.0, o.y - 4.8, o.z + 0.05],
                    [o.x + 40.0, o.y - 4.8, o.z + 0.05],
                ],
                false,
            )?;
            doc.add_polyline(
                "PAVEMENT_EDGE",
                vec![
                    [o.x - 40.0, o.y + 4.8, o.z + 0.05],
                    [o.x + 40.0, o.y + 4.8, o.z + 0.05],
                ],
                false,
            )?;
        }
        Ok(doc)
    }

    /// Build a DXF document from the active cloud and QA queue.
    /// Real survey files never emit synthetic demo polylines—only accepted QA geometry.
    pub fn from_cloud_and_qa(cloud: &PointCloud, qa: &QaQueue) -> Result<Self> {
        let mut doc = Self::demo_baseline(cloud)?;
        let o = cloud.origin_world;

        // Promote the actual 3D polyline carried by each human-accepted QA flag to its
        // solid target layer in full f64 world coordinates (no synthetic crosshairs).
        for flag in qa.flags.iter().filter(|f| f.status == QaStatus::Accepted) {
            if flag.polyline_local.len() < 2 {
                continue;
            }
            let target_layer = flag.layer.strip_prefix("SUGGEST_").unwrap_or(&flag.layer);
            let world_verts: Vec<[f64; 3]> = flag
                .polyline_local
                .iter()
                .map(|p| [o.x + p[0] as f64, o.y + p[1] as f64, o.z + p[2] as f64])
                .collect();
            doc.add_polyline(target_layer, world_verts, false)?;
        }

        Ok(doc)
    }

    /// Parse 3D `POLYLINE`/`VERTEX`/`SEQEND` and `LINE` entities from an ASCII DXF file
    /// (R12 / AC1009 or compatible) into full `f64` world-space polylines for 3D overlay.
    pub fn from_dxf_path(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path.as_ref())?;
        let mut lines = BufReader::new(file).lines();
        let mut doc = Self::default();

        let mut in_entities = false;
        let mut cur_section = false;
        let mut mode: Option<&'static str> = None;
        let mut poly_layer = String::from("0");
        let mut poly_closed = false;
        let mut poly_verts: Vec<[f64; 3]> = Vec::new();
        let mut vx = 0.0f64;
        let mut vy = 0.0f64;
        let mut vz = 0.0f64;
        let mut line_layer = String::from("0");
        let mut lx0 = 0.0f64;
        let mut ly0 = 0.0f64;
        let mut lz0 = 0.0f64;
        let mut lx1 = 0.0f64;
        let mut ly1 = 0.0f64;
        let mut lz1 = 0.0f64;
        let mut pt_layer = String::from("0");
        let mut px = 0.0f64;
        let mut py = 0.0f64;
        let mut pz = 0.0f64;

        while let (Some(code_res), Some(val_res)) = (lines.next(), lines.next()) {
            let code_str = code_res?;
            let val_str = val_res?;
            let Ok(code) = code_str.trim().parse::<i32>() else {
                continue;
            };
            let val = val_str.trim();

            if code == 0 {
                match mode {
                    Some("VERTEX") if vx.is_finite() && vy.is_finite() && vz.is_finite() => {
                        poly_verts.push([vx, vy, vz]);
                    }
                    Some("LINE")
                        if lx0.is_finite()
                            && ly0.is_finite()
                            && lz0.is_finite()
                            && lx1.is_finite()
                            && ly1.is_finite()
                            && lz1.is_finite() =>
                    {
                        doc.polylines.push(DxfPolyline3d {
                            layer: line_layer.clone(),
                            vertices: vec![[lx0, ly0, lz0], [lx1, ly1, lz1]],
                            closed: false,
                        });
                    }
                    Some("POINT") if px.is_finite() && py.is_finite() && pz.is_finite() => {
                        doc.points.push(DxfPoint3d {
                            layer: pt_layer.clone(),
                            pos: [px, py, pz],
                        });
                    }
                    _ => {}
                }

                if val == "SECTION" {
                    cur_section = true;
                    mode = None;
                } else if val == "ENDSEC" {
                    in_entities = false;
                    cur_section = false;
                    mode = None;
                } else if in_entities {
                    match val {
                        "POLYLINE" => {
                            poly_layer = String::from("0");
                            poly_closed = false;
                            poly_verts.clear();
                            mode = Some("POLYLINE");
                        }
                        "VERTEX" => {
                            vx = 0.0;
                            vy = 0.0;
                            vz = 0.0;
                            mode = Some("VERTEX");
                        }
                        "SEQEND" => {
                            if poly_verts.len() >= 2 {
                                doc.polylines.push(DxfPolyline3d {
                                    layer: poly_layer.clone(),
                                    vertices: std::mem::take(&mut poly_verts),
                                    closed: poly_closed,
                                });
                            }
                            mode = None;
                        }
                        "LINE" => {
                            line_layer = String::from("0");
                            lx0 = 0.0;
                            ly0 = 0.0;
                            lz0 = 0.0;
                            lx1 = 0.0;
                            ly1 = 0.0;
                            lz1 = 0.0;
                            mode = Some("LINE");
                        }
                        "POINT" => {
                            pt_layer = String::from("0");
                            px = 0.0;
                            py = 0.0;
                            pz = 0.0;
                            mode = Some("POINT");
                        }
                        _ => {
                            mode = None;
                        }
                    }
                }
                continue;
            }

            if cur_section && code == 2 {
                in_entities = val == "ENTITIES";
                cur_section = false;
                continue;
            }
            if !in_entities {
                continue;
            }

            match mode {
                Some("POLYLINE") => match code {
                    8 => poly_layer = val.to_string(),
                    70 => {
                        if let Ok(flags) = val.parse::<i32>() {
                            poly_closed = (flags & 1) != 0;
                        }
                    }
                    _ => {}
                },
                Some("VERTEX") => match code {
                    10 => vx = val.parse().unwrap_or(vx),
                    20 => vy = val.parse().unwrap_or(vy),
                    30 => vz = val.parse().unwrap_or(vz),
                    _ => {}
                },
                Some("LINE") => match code {
                    8 => line_layer = val.to_string(),
                    10 => lx0 = val.parse().unwrap_or(lx0),
                    20 => ly0 = val.parse().unwrap_or(ly0),
                    30 => lz0 = val.parse().unwrap_or(lz0),
                    11 => lx1 = val.parse().unwrap_or(lx1),
                    21 => ly1 = val.parse().unwrap_or(ly1),
                    31 => lz1 = val.parse().unwrap_or(lz1),
                    _ => {}
                },
                Some("POINT") => match code {
                    8 => pt_layer = val.to_string(),
                    10 => px = val.parse().unwrap_or(px),
                    20 => py = val.parse().unwrap_or(py),
                    30 => pz = val.parse().unwrap_or(pz),
                    _ => {}
                },
                _ => {}
            }
        }

        Ok(doc)
    }

    /// Write a strict, universally compatible R12 (AC1009) 3D DXF with a proper
    /// TABLES/LAYER section and 3D POLYLINE entities—accepted cleanly by Civil 3D,
    /// AutoCAD, Carlson, BricsCAD, QGIS, ezdxf, and Trimble Business Center without
    /// requiring proprietary R2000 OBJECTS/dictionary handles.
    pub fn write_dxf(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut layers = BTreeSet::new();
        layers.insert("0".to_string());
        for pl in &self.polylines {
            validate_layer_name(&pl.layer)?;
            layers.insert(pl.layer.clone());
        }
        for pt in &self.points {
            validate_layer_name(&pt.layer)?;
            layers.insert(pt.layer.clone());
        }

        let out_path = path.as_ref();
        let (tmp_path, file) = crate::export::create_sibling_tmp(out_path)?;
        let write_res = (|| -> Result<()> {
            let mut w = BufWriter::new(file);

            // Optional DXF 999 comment header (sanitized to a single line so group codes cannot be injected)
            if let Some(comment) = &self.header_comment {
                let clean: String = comment
                    .chars()
                    .filter(|c| !matches!(c, '\r' | '\n' | '\0'))
                    .collect();
                if !clean.trim().is_empty() {
                    writeln!(w, "999\n{}", clean.trim())?;
                }
            }

            // HEADER section (R12 / AC1009)
            writeln!(w, "0\nSECTION\n2\nHEADER")?;
            writeln!(w, "9\n$ACADVER\n1\n{}", DXF_ACADVER)?;
            writeln!(w, "0\nENDSEC")?;

            // TABLES section with declared LTYPE (CONTINUOUS) and LAYER tables
            writeln!(w, "0\nSECTION\n2\nTABLES")?;
            writeln!(w, "0\nTABLE\n2\nLTYPE\n70\n1")?;
            writeln!(
                w,
                "0\nLTYPE\n2\nCONTINUOUS\n70\n0\n3\nSolid line\n72\n65\n73\n0\n40\n0.0"
            )?;
            writeln!(w, "0\nENDTAB")?;
            writeln!(w, "0\nTABLE\n2\nLAYER\n70\n{}", layers.len())?;
            for layer in &layers {
                let color = match layer.as_str() {
                    "ADA_CURB_RAMP" => 6,
                    "STORM_INLET" => 4,
                    _ => 7,
                };
                writeln!(
                    w,
                    "0\nLAYER\n2\n{}\n70\n0\n62\n{}\n6\nCONTINUOUS",
                    layer, color
                )?;
            }
            writeln!(w, "0\nENDTAB\n0\nENDSEC")?;

            // Optional BLOCKS section for ADA_CURB_RAMP and STORM_INLET CAD block symbols
            let has_ramp = self.points.iter().any(|p| p.layer == "ADA_CURB_RAMP");
            let has_inlet = self.points.iter().any(|p| p.layer == "STORM_INLET");
            if has_ramp || has_inlet {
                writeln!(w, "0\nSECTION\n2\nBLOCKS")?;
                if has_inlet {
                    write_topo_block_def(&mut w, "STORM_INLET")?;
                }
                if has_ramp {
                    write_topo_block_def(&mut w, "ADA_CURB_RAMP")?;
                }
                writeln!(w, "0\nENDSEC")?;
            }

            // ENTITIES section with 3D POLYLINE, POINT, and optional BLOCK INSERT entities
            writeln!(w, "0\nSECTION\n2\nENTITIES")?;
            for pl in &self.polylines {
                let flags = if pl.closed { 9 } else { 8 }; // 8 = 3D polyline, 1 = closed
                writeln!(w, "0\nPOLYLINE\n8\n{}\n66\n1\n70\n{}", pl.layer, flags)?;
                writeln!(w, "10\n0.0\n20\n0.0\n30\n0.0")?;
                for v in &pl.vertices {
                    writeln!(
                        w,
                        "0\nVERTEX\n8\n{}\n70\n32\n10\n{:.6}\n20\n{:.6}\n30\n{:.6}",
                        pl.layer, v[0], v[1], v[2]
                    )?;
                }
                writeln!(w, "0\nSEQEND")?;
            }
            for pt in &self.points {
                writeln!(
                    w,
                    "0\nPOINT\n8\n{}\n10\n{:.6}\n20\n{:.6}\n30\n{:.6}",
                    pt.layer, pt.pos[0], pt.pos[1], pt.pos[2]
                )?;
                if matches!(pt.layer.as_str(), "ADA_CURB_RAMP" | "STORM_INLET") {
                    writeln!(
                        w,
                        "0\nINSERT\n8\n{}\n2\n{}\n10\n{:.6}\n20\n{:.6}\n30\n{:.6}\n41\n1.0\n42\n1.0\n43\n1.0\n50\n0.0",
                        pt.layer, pt.layer, pt.pos[0], pt.pos[1], pt.pos[2]
                    )?;
                }
            }
            writeln!(w, "0\nENDSEC\n0\nEOF")?;
            w.flush()?;
            Ok(())
        })();
        if let Err(err) = write_res {
            crate::export::remove_tmp_best_effort(&tmp_path);
            return Err(err);
        }
        crate::export::rename_or_cleanup(&tmp_path, out_path)
    }
}

fn write_topo_block_def<W: Write>(w: &mut W, block_name: &str) -> Result<()> {
    writeln!(
        w,
        "0\nBLOCK\n8\n0\n2\n{}\n70\n0\n10\n0.0\n20\n0.0\n30\n0.0\n3\n{}",
        block_name, block_name
    )?;
    if block_name == "STORM_INLET" {
        let h = 0.30;
        for (x1, y1, x2, y2) in [
            (-h, -h, h, -h),
            (h, -h, h, h),
            (h, h, -h, h),
            (-h, h, -h, -h),
            (-h, -h, h, h),
            (-h, h, h, -h),
        ] {
            writeln!(
                w,
                "0\nLINE\n8\n0\n10\n{:.4}\n20\n{:.4}\n30\n0.0\n11\n{:.4}\n21\n{:.4}\n31\n0.0",
                x1, y1, x2, y2
            )?;
        }
    } else {
        let h = 0.50;
        for (x1, y1, x2, y2) in [
            (-h, -h, h, -h),
            (h, -h, h, h),
            (h, h, -h, h),
            (-h, h, -h, -h),
            (-0.30, -0.25, 0.0, 0.25),
            (0.0, 0.25, 0.30, -0.25),
        ] {
            writeln!(
                w,
                "0\nLINE\n8\n0\n10\n{:.4}\n20\n{:.4}\n30\n0.0\n11\n{:.4}\n21\n{:.4}\n31\n0.0",
                x1, y1, x2, y2
            )?;
        }
        writeln!(w, "0\nCIRCLE\n8\n0\n10\n0.0\n20\n0.0\n30\n0.0\n40\n0.2000")?;
    }
    writeln!(w, "0\nENDBLK\n8\n0")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_valid_r12_3d_dxf_with_layer_table() {
        let mut doc = DxfDocument::default();
        doc.add_polyline(
            "PAVEMENT_EDGE",
            vec![
                [2415160.0, 1842595.2, 650.05],
                [2415240.0, 1842595.2, 650.06],
            ],
            false,
        )
        .unwrap();
        let tmp = std::env::temp_dir().join("pcc_test_export.dxf");
        doc.write_dxf(&tmp).unwrap();
        let text = std::fs::read_to_string(&tmp).unwrap();
        assert!(text.contains(DXF_ACADVER));
        assert!(DXF_FORMAT_LABEL.contains(DXF_ACADVER));
        assert!(text.contains("TABLES"));
        assert!(text.contains("LTYPE"));
        assert!(text.contains("CONTINUOUS"));
        assert!(text.contains("LAYER"));
        assert!(text.contains("PAVEMENT_EDGE"));
        assert!(text.contains("2415160.000000"));

        // Structural table-reference audit: every layer/linetype referenced must be declared.
        let lines: Vec<&str> = text.lines().collect();
        let mut declared_ltypes = BTreeSet::new();
        let mut declared_layers = BTreeSet::new();
        let mut referenced_ltypes = BTreeSet::new();
        let mut referenced_layers = BTreeSet::new();
        let mut in_ltype = false;
        let mut in_layer = false;
        let mut in_entities = false;
        for pair in lines.as_chunks::<2>().0 {
            let (code, val) = (pair[0].trim(), pair[1].trim());
            match (code, val) {
                ("0", "LTYPE") => {
                    in_ltype = true;
                    in_layer = false;
                }
                ("0", "LAYER") => {
                    in_layer = true;
                    in_ltype = false;
                }
                ("0", "ENDTAB") => {
                    in_ltype = false;
                    in_layer = false;
                }
                ("2", "ENTITIES") => in_entities = true,
                ("2", name) if in_ltype => {
                    declared_ltypes.insert(name.to_string());
                }
                ("2", name) if in_layer => {
                    declared_layers.insert(name.to_string());
                }
                ("6", lt) if in_layer => {
                    referenced_ltypes.insert(lt.to_string());
                }
                ("8", lyr) if in_entities => {
                    referenced_layers.insert(lyr.to_string());
                }
                _ => {}
            }
        }
        for lt in &referenced_ltypes {
            assert!(declared_ltypes.contains(lt), "undeclared LTYPE: {}", lt);
        }
        for lyr in &referenced_layers {
            assert!(declared_layers.contains(lyr), "undeclared LAYER: {}", lyr);
        }
        let _ = std::fs::remove_file(tmp);
    }

    #[test]
    fn accepted_suggest_flag_promotes_to_solid_layer() {
        let mut cloud = PointCloud::demo_corridor();
        cloud.is_demo = false;
        let mut qa = QaQueue::demo_corridor_flags();
        // QA-001 is SUGGEST_MARKING
        qa.set_active_status(QaStatus::Accepted);
        let doc = DxfDocument::from_cloud_and_qa(&cloud, &qa).unwrap();
        assert!(!doc.polylines.is_empty());
        assert!(doc.polylines.iter().all(|p| p.layer == "MARKING"));
    }

    #[test]
    fn rejects_invalid_r12_layer_names() {
        let mut doc = DxfDocument::default();
        assert!(doc
            .add_polyline("BAD\n0\nEOF", vec![[0.0; 3], [1.0; 3]], false)
            .is_err());
        assert!(doc
            .add_polyline("LAYER WITH SPACES", vec![[0.0; 3], [1.0; 3]], false)
            .is_err());
    }

    #[test]
    fn non_demo_cloud_exports_zero_demo_polylines() {
        let mut cloud = PointCloud::demo_corridor();
        cloud.is_demo = false;
        let qa = QaQueue::default();
        let doc = DxfDocument::from_cloud_and_qa(&cloud, &qa).unwrap();
        assert!(doc.polylines.is_empty());
        assert_eq!(qa.counts(), (0, 0, 0));
    }

    #[test]
    fn dxf_writer_and_reader_roundtrip_3d_polylines() {
        let mut doc = DxfDocument::default();
        doc.add_polyline(
            "CURB",
            vec![
                [100.5, 200.25, 10.0],
                [110.5, 200.25, 10.2],
                [120.5, 205.0, 10.4],
            ],
            false,
        )
        .unwrap();
        doc.add_polyline(
            "SUGGEST_MARKING",
            vec![[102.0, 198.0, 9.9], [108.0, 198.0, 9.9]],
            true,
        )
        .unwrap();

        let out = std::env::temp_dir().join("pcc_dxf_roundtrip.dxf");
        doc.write_dxf(&out).unwrap();
        let loaded = DxfDocument::from_dxf_path(&out).unwrap();
        assert_eq!(loaded.polylines.len(), 2);
        assert_eq!(loaded.polylines[0].layer, "CURB");
        assert_eq!(loaded.polylines[0].vertices.len(), 3);
        assert!((loaded.polylines[0].vertices[0][0] - 100.5).abs() < 1e-6);
        assert_eq!(loaded.polylines[1].layer, "SUGGEST_MARKING");
        assert!(loaded.polylines[1].closed);
        let _ = std::fs::remove_file(&out);
    }

    #[test]
    fn dxf_reader_parses_point_entities_for_poles_and_signs() {
        let p = std::env::temp_dir().join("pcc_dxf_points_test.dxf");
        std::fs::write(
            &p,
            "0\nSECTION\n2\nENTITIES\n0\nPOINT\n8\nPOLE\n10\n10.5\n20\n20.25\n30\n1.5\n0\nPOINT\n8\nSIGN\n10\n12.0\n20\n22.0\n30\n2.0\n0\nENDSEC\n0\nEOF\n",
        )
        .unwrap();
        let loaded = DxfDocument::from_dxf_path(&p).unwrap();
        assert_eq!(loaded.points.len(), 2);
        assert_eq!(loaded.points[0].layer, "POLE");
        assert!((loaded.points[0].pos[0] - 10.5).abs() < 1e-6);
        assert_eq!(loaded.points[1].layer, "SIGN");
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn dxf_point_write_and_read_roundtrip_and_validation() {
        let mut doc = DxfDocument::default();
        assert!(doc.add_point("BAD LAYER", [0.0, 0.0, 0.0]).is_err());
        assert!(doc.add_point("POLE", [f64::NAN, 0.0, 0.0]).is_err());
        doc.add_point("POLE", [123.456, 789.012, 4.5]).unwrap();
        doc.add_point("SIGN", [125.0, 790.0, 5.0]).unwrap();
        let out = std::env::temp_dir().join("pcc_dxf_point_rt.dxf");
        doc.write_dxf(&out).unwrap();
        let loaded = DxfDocument::from_dxf_path(&out).unwrap();
        assert_eq!(loaded.points.len(), 2);
        assert_eq!(
            feature_id_for_point(&loaded.points[0].layer, loaded.points[0].pos),
            feature_id_for_point("POLE", [123.456, 789.012, 4.5])
        );
        let _ = std::fs::remove_file(&out);
    }

    #[test]
    fn dxf_writes_999_license_comment_header_and_parses_cleanly() {
        let mut doc = DxfDocument {
            header_comment: Some("Licensed to Acme Geo (LIC-1) — North Idaho Labs".into()),
            ..DxfDocument::default()
        };
        doc.add_point("POLE", [1.0, 2.0, 3.0]).unwrap();
        let out = std::env::temp_dir().join("pcc_dxf_999_comment.dxf");
        doc.write_dxf(&out).unwrap();
        let text = std::fs::read_to_string(&out).unwrap();
        assert!(
            text.starts_with("999\nLicensed to Acme Geo (LIC-1) — North Idaho Labs\n0\nSECTION\n")
        );
        let loaded = DxfDocument::from_dxf_path(&out).unwrap();
        assert_eq!(loaded.points.len(), 1);
        let _ = std::fs::remove_file(&out);
    }

    #[test]
    fn dxf_r12_closed_and_open_polyline_flags_roundtrip() {
        let mut doc = DxfDocument::default();
        doc.add_polyline(
            "BUILDING_PAD",
            vec![[10.0, 20.0, 1.0], [20.0, 20.0, 1.0], [20.0, 30.0, 1.0]],
            true,
        )
        .unwrap();
        doc.add_polyline(
            "CURB_OPEN",
            vec![[0.0, 0.0, 0.0], [5.0, 0.0, 0.1], [10.0, 1.0, 0.2]],
            false,
        )
        .unwrap();

        let out =
            std::env::temp_dir().join(format!("pcc_dxf_closed_open_rt_{}.dxf", std::process::id()));
        doc.write_dxf(&out).unwrap();
        let raw = std::fs::read_to_string(&out).unwrap();
        assert!(raw.contains("0\nPOLYLINE\n8\nBUILDING_PAD\n66\n1\n70\n9\n"));
        assert!(raw.contains("0\nPOLYLINE\n8\nCURB_OPEN\n66\n1\n70\n8\n"));

        let loaded = DxfDocument::from_dxf_path(&out).unwrap();
        let _ = std::fs::remove_file(&out);
        assert_eq!(loaded.polylines.len(), 2);
        assert_eq!(loaded.polylines[0].layer, "BUILDING_PAD");
        assert!(loaded.polylines[0].closed);
        assert_eq!(loaded.polylines[0].vertices.len(), 3);
        assert_eq!(loaded.polylines[1].layer, "CURB_OPEN");
        assert!(!loaded.polylines[1].closed);
        assert_eq!(loaded.polylines[1].vertices.len(), 3);
    }

    #[test]
    fn validate_layer_name_enforces_r12_rules() {
        assert!(validate_layer_name("MY_CUSTOM-LAYER$1").is_ok());
        assert!(validate_layer_name(&"A".repeat(31)).is_ok());
        assert!(validate_layer_name("").is_err());
        assert!(validate_layer_name("HAS SPACE").is_err());
        assert!(validate_layer_name(&"A".repeat(32)).is_err());
        assert!(validate_layer_name("BAD.DOT").is_err());
        assert!(validate_layer_name("BAD/SLASH").is_err());
        assert!(validate_layer_name("BAD@SYMBOL").is_err());
        assert!(validate_layer_name("BAD\nINJECT").is_err());
    }
}
