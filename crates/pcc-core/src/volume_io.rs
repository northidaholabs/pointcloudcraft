//! Polygon file parsing and atomic CSV/JSON/DXF/receipt exports for earthwork volumetrics.

use crate::volume::VolumeResult;
use crate::{
    atomic_write_bytes, receipt_path_for_export, write_export_receipt_with_meta, DxfDocument,
    ExportReceiptMeta, PccError, PointCloud, QaQueue, Receipt, Result,
};
use std::path::Path;

/// Parse a closed 2D world-XY polygon from `.json` (`[[x,y],...]`), `.csv` (`x,y`), or `.dxf`.
pub fn parse_polygon_file(path: &Path) -> Result<Vec<[f64; 2]>> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "dxf" {
        let doc = DxfDocument::from_dxf_path(path)?;
        let pl = doc
            .polylines
            .iter()
            .find(|p| p.closed && p.vertices.len() >= 3)
            .or_else(|| doc.polylines.iter().find(|p| p.vertices.len() >= 3))
            .ok_or_else(|| {
                PccError::InvalidData("DXF file contains no polyline with >= 3 vertices".into())
            })?;
        return Ok(pl.vertices.iter().map(|v| [v[0], v[1]]).collect());
    }
    let raw = std::fs::read_to_string(path)?;
    if ext == "json" || raw.trim_start().starts_with('[') {
        let arr: Vec<[f64; 2]> = serde_json::from_str(&raw)?;
        if arr.len() < 3 {
            return Err(PccError::InvalidData(
                "JSON polygon requires at least 3 [x, y] pairs".into(),
            ));
        }
        return Ok(arr);
    }
    let mut out = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = t.split(',').map(str::trim).collect();
        if cols.len() < 2 {
            continue;
        }
        match (cols[0].parse::<f64>(), cols[1].parse::<f64>()) {
            (Ok(x), Ok(y)) if x.is_finite() && y.is_finite() => out.push([x, y]),
            _ if idx == 0 => continue, // header
            _ => {
                return Err(PccError::InvalidData(format!(
                    "Invalid polygon coordinates on line {}",
                    idx + 1
                )));
            }
        }
    }
    if out.len() < 3 {
        return Err(PccError::InvalidData(
            "Polygon file requires at least 3 valid [x, y] vertices".into(),
        ));
    }
    Ok(out)
}

pub fn write_volume_report_csv(res: &VolumeResult, path: &Path) -> Result<()> {
    let mut out = String::from(
        "metric,value,unit\n\
         base_surface,,\n",
    );
    out.push_str(&format!(
        "cut_volume,{:.4},{}\n",
        res.cut_volume, res.linear_unit
    ));
    out.push_str(&format!(
        "fill_volume,{:.4},{}\n",
        res.fill_volume, res.linear_unit
    ));
    out.push_str(&format!(
        "net_volume,{:.4},{}\n",
        res.net_volume, res.linear_unit
    ));
    out.push_str(&format!("cut_m3,{:.4},m3\n", res.cut_m3));
    out.push_str(&format!("fill_m3,{:.4},m3\n", res.fill_m3));
    out.push_str(&format!("net_m3,{:.4},m3\n", res.net_m3));
    out.push_str(&format!("cut_yd3,{:.4},yd3\n", res.cut_yd3));
    out.push_str(&format!("fill_yd3,{:.4},yd3\n", res.fill_yd3));
    out.push_str(&format!("net_yd3,{:.4},yd3\n", res.net_yd3));
    out.push_str(&format!("cut_ft3,{:.4},ft3\n", res.cut_ft3));
    out.push_str(&format!("fill_ft3,{:.4},ft3\n", res.fill_ft3));
    out.push_str(&format!("net_ft3,{:.4},ft3\n", res.net_ft3));
    out.push_str(&format!(
        "plan_area_2d,{:.4},{}\n",
        res.plan_area_2d, res.linear_unit
    ));
    out.push_str(&format!(
        "covered_area_2d,{:.4},{}\n",
        res.covered_area_2d, res.linear_unit
    ));
    out.push_str(&format!(
        "surface_area_3d,{:.4},{}\n",
        res.surface_area_3d, res.linear_unit
    ));
    out.push_str(&format!("coverage_pct,{:.2},%\n", res.coverage_pct));
    out.push_str(&format!(
        "cell_size,{:.4},{}\n",
        res.cell_size, res.linear_unit
    ));
    out.push_str(&format!("inside_cells,{},count\n", res.inside_cells));
    out.push_str(&format!("covered_cells,{},count\n", res.covered_cells));
    out.push_str("\nworld_x,world_y,surface_z,base_z,dz\n");
    for c in &res.cells {
        out.push_str(&format!(
            "{:.4},{:.4},{:.4},{:.4},{:.4}\n",
            c.world_x, c.world_y, c.surface_z, c.base_z, c.dz
        ));
    }
    atomic_write_bytes(path, out.as_bytes())
}

pub fn write_volume_report_json(
    res: &VolumeResult,
    cloud: &PointCloud,
    path: &Path,
) -> Result<Receipt> {
    let bytes = serde_json::to_vec_pretty(res)?;
    atomic_write_bytes(path, &bytes)?;
    let rec_path = receipt_path_for_export(path);
    let meta = ExportReceiptMeta {
        export_scope: Some("earthwork_volume_json".into()),
        exported_point_count: Some(res.covered_cells),
        ..Default::default()
    };
    write_export_receipt_with_meta(cloud, path, &QaQueue::default(), &rec_path, &meta)
}

pub fn write_volume_boundary_dxf(res: &VolumeResult, path: &Path) -> Result<()> {
    let z_ref = res.cells.first().map(|c| c.base_z).unwrap_or(0.0);
    let mut doc = DxfDocument {
        header_comment: Some(format!(
            "Earthwork Volume | Cut={:.3} m3 | Fill={:.3} m3 | Net={:.3} m3 | {}",
            res.cut_m3, res.fill_m3, res.net_m3, res.disclaimer
        )),
        ..DxfDocument::default()
    };
    let verts: Vec<[f64; 3]> = res.polygon_xy.iter().map(|p| [p[0], p[1], z_ref]).collect();
    doc.add_polyline("VOLUME_BOUNDARY", verts, true)?;
    let cx = res.polygon_xy.iter().map(|p| p[0]).sum::<f64>() / res.polygon_xy.len().max(1) as f64;
    let cy = res.polygon_xy.iter().map(|p| p[1]).sum::<f64>() / res.polygon_xy.len().max(1) as f64;
    doc.add_point("VOLUME_CENTROID", [cx, cy, z_ref])?;
    doc.write_dxf(path)
}
