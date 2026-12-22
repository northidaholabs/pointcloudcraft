use crate::{PccError, PointCloud, QaQueue, QaStatus, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// DXF AutoCAD version written by PointCloudCraft (R12 / AC1009).
pub const DXF_ACADVER: &str = "AC1009";
pub const DXF_FORMAT_LABEL: &str = "R12 (AC1009)";

/// A layered 3D polyline in full f64 world coordinates for DXF export.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DxfPolyline3d {
    pub layer: String,
    pub vertices: Vec<[f64; 3]>,
    pub closed: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DxfDocument {
    pub polylines: Vec<DxfPolyline3d>,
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

        let file = File::create(path)?;
        let mut w = BufWriter::new(file);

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
            writeln!(
                w,
                "0\nLAYER\n2\n{}\n70\n0\n62\n7\n6\nCONTINUOUS",
                layer
            )?;
        }
        writeln!(w, "0\nENDTAB\n0\nENDSEC")?;

        // ENTITIES section with 3D POLYLINE entities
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
        writeln!(w, "0\nENDSEC\n0\nEOF")?;
        w.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_valid_r12_3d_dxf_with_layer_table() {
        let mut doc = DxfDocument::default();
        doc.add_polyline(
            "PAVEMENT_EDGE",
            vec![[2415160.0, 1842595.2, 650.05], [2415240.0, 1842595.2, 650.06]],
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
        for pair in lines.chunks_exact(2) {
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
}
