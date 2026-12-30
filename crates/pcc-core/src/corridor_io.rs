//! Batch Station/Offset/Elevation CSV and multi-station Cross-Section R12 DXF sheet exporters.

use crate::alignment::{format_station, format_station_offset, CorridorAlignment};
use crate::template_step::TemplateStepSession;
use crate::{
    atomic_write_bytes, receipt_path_for_export, write_export_receipt_with_meta, DxfDocument,
    ExportReceiptMeta, PointCloud, QaQueue, Receipt, Result,
};
use std::path::Path;

/// Export accumulated template-step vertices as Station/Offset/Elevation CSV + companion `receipt.json`.
pub fn write_station_offset_csv(
    session: &TemplateStepSession,
    alignment: &CorridorAlignment,
    cloud: &PointCloud,
    path: &Path,
) -> Result<Receipt> {
    let mut out = String::from(
        "Station,StationFmt,Offset,Side,Easting,Northing,Elevation,Feature,Layer,Confidence\n",
    );
    let mut count = 0usize;
    for sample in &session.samples {
        for pt in &sample.snapped_points {
            let proj = alignment.project_world_xy(pt.world_xyz[0], pt.world_xyz[1]);
            let off = proj.map(|p| p.offset).unwrap_or(pt.cross_offset);
            let side = if off.abs() < 1e-4 {
                "CL"
            } else if off > 0.0 {
                "RT"
            } else {
                "LT"
            };
            out.push_str(&format!(
                "{:.3},{},{:.3},{},{:.4},{:.4},{:.4},{},{},{:.3}\n",
                sample.station,
                format_station(sample.station),
                off.abs(),
                side,
                pt.world_xyz[0],
                pt.world_xyz[1],
                pt.world_xyz[2],
                pt.name,
                pt.layer,
                pt.confidence
            ));
            count += 1;
        }
    }
    atomic_write_bytes(path, out.as_bytes())?;
    let rec_path = receipt_path_for_export(path);
    let meta = ExportReceiptMeta {
        export_scope: Some("corridor_station_offset_csv".into()),
        exported_point_count: Some(count),
        ..Default::default()
    };
    write_export_receipt_with_meta(cloud, path, &QaQueue::default(), &rec_path, &meta)
}

/// Export a tiled R12 AC1009 multi-station Cross-Section DXF sheet containing perpendicular
/// ground profile polylines, template breakline marker points, and frame boxes per station.
pub fn write_cross_sections_dxf(
    cloud: &PointCloud,
    alignment: &CorridorAlignment,
    session: Option<&TemplateStepSession>,
    stations: &[f64],
    half_width: f64,
    slice_depth: f64,
    path: &Path,
) -> Result<Receipt> {
    let mut doc = DxfDocument {
        header_comment: Some(format!(
            "PointCloudCraft Cross-Section Sheet | Alignment: {} | Stations: {}",
            alignment.name,
            stations.len()
        )),
        ..DxfDocument::default()
    };
    let hw = half_width.max(1.0);
    let hd = (slice_depth * 0.5).max(0.2);
    let row_pitch = 16.0_f64;
    let ox = cloud.origin_world.x;
    let oy = cloud.origin_world.y;
    let oz = cloud.origin_world.z;

    for (si, &sta) in stations.iter().enumerate() {
        let frame = alignment.sample_at_station(sta);
        let y_origin = -(si as f64) * row_pitch;
        // Sample binned ground profile (0.25 unit bins across [-hw, +hw]).
        let bin_w = 0.25_f64;
        let n_bins = ((2.0 * hw) / bin_w).ceil().max(4.0) as usize;
        let mut min_z = vec![f64::INFINITY; n_bins];
        for pt in cloud.points.iter() {
            let dx = (ox + pt.pos[0] as f64) - frame.world_xy[0];
            let dy = (oy + pt.pos[1] as f64) - frame.world_xy[1];
            let along = dx * frame.forward_unit[0] + dy * frame.forward_unit[1];
            if along.abs() > hd {
                continue;
            }
            let cross = dx * frame.right_unit[0] + dy * frame.right_unit[1];
            if cross.abs() > hw {
                continue;
            }
            let b = (((cross + hw) / bin_w).floor() as usize).min(n_bins - 1);
            let z = oz + pt.pos[2] as f64;
            if z < min_z[b] {
                min_z[b] = z;
            }
        }
        let base_z = min_z
            .iter()
            .copied()
            .filter(|z| z.is_finite())
            .fold(f64::INFINITY, f64::min);
        let ref_z = if base_z.is_finite() { base_z } else { frame.z };
        let prof_verts: Vec<[f64; 3]> = min_z
            .iter()
            .enumerate()
            .filter(|(_, z)| z.is_finite())
            .map(|(b, &z)| {
                let cross = -hw + (b as f64 + 0.5) * bin_w;
                [cross, y_origin + (z - ref_z), z]
            })
            .collect();
        if prof_verts.len() >= 2 {
            doc.add_polyline("XS_GROUND", prof_verts, false)?;
        }
        // Frame baseline & centerline tick
        doc.add_polyline(
            "XS_FRAME",
            vec![[-hw, y_origin, ref_z], [hw, y_origin, ref_z]],
            false,
        )?;
        doc.add_point("XS_STATION", [0.0, y_origin - 0.5, sta])?;
        if let Some(sess) = session {
            if let Some(sample) = sess.samples.iter().find(|s| (s.station - sta).abs() < 0.05) {
                for sp in &sample.snapped_points {
                    let _ = format_station_offset(sta, sp.cross_offset, &cloud.crs.units);
                    doc.add_point(
                        sp.layer.clone(),
                        [
                            sp.cross_offset,
                            y_origin + (sp.world_xyz[2] - ref_z),
                            sp.world_xyz[2],
                        ],
                    )?;
                }
            }
        }
    }

    doc.write_dxf(path)?;
    let rec_path = receipt_path_for_export(path);
    let meta = ExportReceiptMeta {
        export_scope: Some("corridor_cross_sections_dxf".into()),
        exported_point_count: Some(stations.len()),
        ..Default::default()
    };
    write_export_receipt_with_meta(cloud, path, &QaQueue::default(), &rec_path, &meta)
}
