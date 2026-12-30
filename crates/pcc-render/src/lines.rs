use crate::frustum::SliceBox;
use bytemuck::{Pod, Zeroable};
use glam::{DVec3, Vec3};
use pcc_core::DxfDocument;

/// 3D line vertex for the ground reference grid, CAD vector overlay, and slice wireframe.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LineVertexGpu {
    pub pos: [f32; 3],
    pub color: [f32; 4],
}

/// Build a Rerun-style subtle 3D ground reference grid at `z_plane` spanning `min_xy..max_xy`.
pub fn build_ground_grid(min_local: [f32; 3], max_local: [f32; 3]) -> Vec<LineVertexGpu> {
    let margin = 10.0f32;
    let x0 = ((min_local[0] - margin) / 2.0).floor() * 2.0;
    let x1 = ((max_local[0] + margin) / 2.0).ceil() * 2.0;
    let y0 = ((min_local[1] - margin) / 2.0).floor() * 2.0;
    let y1 = ((max_local[1] + margin) / 2.0).ceil() * 2.0;
    let z = min_local[2] - 0.03;

    let major_col = [0.16, 0.28, 0.24, 0.75];
    let minor_col = [0.09, 0.14, 0.14, 0.45];

    let mut out = Vec::new();
    let nx = ((x1 - x0) / 2.0).clamp(1.0, 200.0) as i32;
    let ny = ((y1 - y0) / 2.0).clamp(1.0, 200.0) as i32;
    let step_x = (x1 - x0) / nx as f32;
    let step_y = (y1 - y0) / ny as f32;

    for i in 0..=nx {
        let x = x0 + i as f32 * step_x;
        let col = if i % 5 == 0 { major_col } else { minor_col };
        out.push(LineVertexGpu {
            pos: [x, y0, z],
            color: col,
        });
        out.push(LineVertexGpu {
            pos: [x, y1, z],
            color: col,
        });
    }
    for j in 0..=ny {
        let y = y0 + j as f32 * step_y;
        let col = if j % 5 == 0 { major_col } else { minor_col };
        out.push(LineVertexGpu {
            pos: [x0, y, z],
            color: col,
        });
        out.push(LineVertexGpu {
            pos: [x1, y, z],
            color: col,
        });
    }
    out
}

/// Emit a 3D line segment as either solid or dashed (0.8 unit dash, 0.5 unit gap).
pub fn push_segment_lines(
    out: &mut Vec<LineVertexGpu>,
    a: [f32; 3],
    b: [f32; 3],
    color: [f32; 4],
    dashed: bool,
) {
    if !dashed {
        out.push(LineVertexGpu { pos: a, color });
        out.push(LineVertexGpu { pos: b, color });
        return;
    }
    let va = Vec3::from_array(a);
    let vb = Vec3::from_array(b);
    let diff = vb - va;
    let total_len = diff.length();
    if total_len < 1e-4 {
        return;
    }
    let dir = diff / total_len;
    let dash_len = 0.8f32;
    let gap_len = 0.5f32;
    let mut t = 0.0f32;
    while t < total_len {
        let end = (t + dash_len).min(total_len);
        out.push(LineVertexGpu {
            pos: (va + dir * t).to_array(),
            color,
        });
        out.push(LineVertexGpu {
            pos: (va + dir * end).to_array(),
            color,
        });
        t += dash_len + gap_len;
    }
}

/// Convert a `DxfDocument` in f64 world coordinates into local f32 `LineVertexGpu` segments.
/// Layers prefixed with `SUGGEST_` are automatically rendered as dashed gap-fill lines.
pub fn build_dxf_overlay_lines(doc: &DxfDocument, origin_world: DVec3) -> Vec<LineVertexGpu> {
    let mut out = Vec::new();
    for pl in &doc.polylines {
        if pl.vertices.len() < 2 {
            continue;
        }
        let dashed = pl.layer.starts_with("SUGGEST_");
        let color = if dashed {
            [0.96, 0.70, 0.16, 1.0]
        } else if pl.layer == "OVERHEAD_WIRE" || pl.layer.contains("WIRE") {
            [0.95, 0.24, 0.88, 1.0]
        } else if pl.layer == "MARKING" {
            [0.98, 0.84, 0.24, 1.0]
        } else if pl.layer == "POLE" {
            [0.95, 0.52, 0.14, 1.0]
        } else {
            [0.22, 0.85, 0.96, 0.95]
        };
        let local_pts: Vec<[f32; 3]> = pl
            .vertices
            .iter()
            .map(|v| {
                [
                    (v[0] - origin_world.x) as f32,
                    (v[1] - origin_world.y) as f32,
                    (v[2] - origin_world.z) as f32 + 0.03,
                ]
            })
            .collect();
        for seg in local_pts.windows(2) {
            push_segment_lines(&mut out, seg[0], seg[1], color, dashed);
        }
        if pl.closed && local_pts.len() >= 3 {
            if let Some(&last) = local_pts.last() {
                push_segment_lines(&mut out, last, local_pts[0], color, dashed);
            }
        }
    }
    // Render DXF POINT entities (e.g. POLE, SIGN) as high-visibility 3D vertical beacons + base crosshairs.
    for pt in &doc.points {
        let x = (pt.pos[0] - origin_world.x) as f32;
        let y = (pt.pos[1] - origin_world.y) as f32;
        let z = (pt.pos[2] - origin_world.z) as f32 + 0.04;
        let color = if pt.layer == "POLE" {
            [0.98, 0.56, 0.14, 1.0]
        } else if pt.layer == "SIGN" {
            [0.96, 0.34, 0.88, 1.0]
        } else {
            [0.24, 0.94, 0.62, 1.0]
        };
        let arm = 0.65f32;
        let h = 4.0f32;
        push_segment_lines(&mut out, [x - arm, y, z], [x + arm, y, z], color, false);
        push_segment_lines(&mut out, [x, y - arm, z], [x, y + arm, z], color, false);
        push_segment_lines(&mut out, [x, y, z], [x, y, z + h], color, false);
        push_segment_lines(
            &mut out,
            [x - arm * 0.5, y, z + h],
            [x + arm * 0.5, y, z + h],
            color,
            false,
        );
        push_segment_lines(
            &mut out,
            [x, y - arm * 0.5, z + h],
            [x, y + arm * 0.5, z + h],
            color,
            false,
        );
    }
    out
}

/// Build the 12 wireframe edges of the Pix4Dsurvey-style cyan slice bounding box.
pub fn build_slice_box_lines(slice: &SliceBox) -> Vec<LineVertexGpu> {
    if !slice.enabled {
        return Vec::new();
    }
    let [x0, y0, z0] = slice.min;
    let [x1, y1, z1] = slice.max;
    let c = [0.22, 0.78, 0.98, 0.92];
    let corners = [
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ];
    let edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    let mut out = Vec::with_capacity(24);
    for (a, b) in edges {
        out.push(LineVertexGpu {
            pos: corners[a],
            color: c,
        });
        out.push(LineVertexGpu {
            pos: corners[b],
            color: c,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ground_grid_and_slice_wireframe_generate_valid_line_pairs() {
        let grid = build_ground_grid([-40.0, -13.5, 0.0], [40.0, 13.5, 7.5]);
        assert!(!grid.is_empty());
        assert_eq!(grid.len() % 2, 0);

        let slice = SliceBox {
            enabled: true,
            min: [-5.0, -10.0, 0.0],
            max: [5.0, 10.0, 5.0],
        };
        let box_lines = build_slice_box_lines(&slice);
        assert_eq!(box_lines.len(), 24);
    }

    #[test]
    fn dxf_overlay_converts_f64_world_to_local_f32_and_dashes_suggest_layers() {
        let origin = DVec3::new(2_415_200.0, 1_842_600.0, 650.0);
        let mut doc = DxfDocument::default();
        doc.add_polyline(
            "PAVEMENT_EDGE",
            vec![
                [origin.x + 0.123, origin.y - 0.456, origin.z + 0.789],
                [origin.x + 5.123, origin.y - 0.456, origin.z + 0.789],
            ],
            false,
        )
        .unwrap();
        doc.add_polyline(
            "SUGGEST_MARKING",
            vec![
                [origin.x, origin.y, origin.z],
                [origin.x + 5.0, origin.y, origin.z],
            ],
            false,
        )
        .unwrap();

        let lines = build_dxf_overlay_lines(&doc, origin);
        assert_eq!(lines.len() % 2, 0);
        assert!((lines[0].pos[0] - 0.123).abs() < 1e-4);
        assert!((lines[0].pos[1] - (-0.456)).abs() < 1e-4);
        assert!((lines[0].pos[2] - (0.789 + 0.03)).abs() < 1e-4);
        assert!((lines[1].pos[0] - 5.123).abs() < 1e-4);
        assert!(lines.len() > 4);
    }
}
