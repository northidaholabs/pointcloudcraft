use crate::dxf::{validate_layer_name, DxfDocument, DxfPolyline3d};
use crate::{PccError, Result};

const DEDUP_EPS_SQ: f64 = 1e-12;

fn is_finite_xyz(p: [f64; 3]) -> bool {
    p[0].is_finite() && p[1].is_finite() && p[2].is_finite()
}

fn dist_sq_3d(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

fn closest_endpoint_dist_sq(a: &[[f64; 3]], b: &[[f64; 3]]) -> Option<(usize, f64)> {
    let a_start = *a.first()?;
    let a_end = *a.last()?;
    let b_start = *b.first()?;
    let b_end = *b.last()?;
    if !is_finite_xyz(a_start)
        || !is_finite_xyz(a_end)
        || !is_finite_xyz(b_start)
        || !is_finite_xyz(b_end)
    {
        return None;
    }

    let candidates = [
        dist_sq_3d(a_end, b_start),
        dist_sq_3d(a_end, b_end),
        dist_sq_3d(a_start, b_end),
        dist_sq_3d(a_start, b_start),
    ];

    let mut best_case = 0usize;
    let mut best_dist = f64::INFINITY;
    for (idx, d) in candidates.into_iter().enumerate() {
        if d.is_finite() && d < best_dist {
            best_dist = d;
            best_case = idx;
        }
    }
    if best_dist.is_finite() {
        Some((best_case, best_dist))
    } else {
        None
    }
}

/// Move a single 3D vertex of a polyline in full `f64` world-space coordinates.
/// Rejects non-finite coordinates and out-of-range polyline or vertex indices.
pub fn move_polyline_vertex(
    doc: &mut DxfDocument,
    poly_idx: usize,
    vertex_idx: usize,
    new_world_xyz: [f64; 3],
) -> Result<()> {
    if !is_finite_xyz(new_world_xyz) {
        return Err(PccError::InvalidData(
            "Vertex coordinates must be finite f64 numbers".into(),
        ));
    }
    let poly_len = doc.polylines.len();
    let pl = doc.polylines.get_mut(poly_idx).ok_or_else(|| {
        PccError::InvalidData(format!(
            "Polyline index {} out of range (count: {})",
            poly_idx, poly_len
        ))
    })?;
    let v_len = pl.vertices.len();
    let vtx = pl.vertices.get_mut(vertex_idx).ok_or_else(|| {
        PccError::InvalidData(format!(
            "Vertex index {} out of range for polyline {} (count: {})",
            vertex_idx, poly_idx, v_len
        ))
    })?;
    *vtx = new_world_xyz;
    Ok(())
}

/// Delete a single vertex from a 3D polyline.
/// If fewer than 2 vertices remain, removes the degenerate polyline cleanly and returns `Ok(true)`.
/// Returns `Ok(false)` when the polyline still has `>= 2` vertices.
pub fn delete_polyline_vertex(
    doc: &mut DxfDocument,
    poly_idx: usize,
    vertex_idx: usize,
) -> Result<bool> {
    let poly_len = doc.polylines.len();
    let pl = doc.polylines.get_mut(poly_idx).ok_or_else(|| {
        PccError::InvalidData(format!(
            "Polyline index {} out of range (count: {})",
            poly_idx, poly_len
        ))
    })?;
    let v_len = pl.vertices.len();
    if vertex_idx >= v_len {
        return Err(PccError::InvalidData(format!(
            "Vertex index {} out of range for polyline {} (count: {})",
            vertex_idx, poly_idx, v_len
        )));
    }
    pl.vertices.remove(vertex_idx);
    if pl.vertices.len() < 2 {
        doc.polylines.remove(poly_idx);
        Ok(true)
    } else {
        if pl.vertices.len() < 3 {
            pl.closed = false;
        }
        Ok(false)
    }
}

/// Split a 3D polyline at an interior vertex into two valid `>= 2`-vertex polylines
/// on the same layer. Both halves share the split vertex.
/// Rejects endpoint indices (`0` or `len - 1`) and out-of-range indices.
/// Returns the indices `(first_idx, second_idx)` of the two resulting polylines.
pub fn split_polyline_at_vertex(
    doc: &mut DxfDocument,
    poly_idx: usize,
    vertex_idx: usize,
) -> Result<(usize, usize)> {
    let poly_len = doc.polylines.len();
    let pl = doc.polylines.get(poly_idx).ok_or_else(|| {
        PccError::InvalidData(format!(
            "Polyline index {} out of range (count: {})",
            poly_idx, poly_len
        ))
    })?;
    if pl.closed {
        return Err(PccError::InvalidData(format!(
            "Cannot split closed polyline {} without losing closure",
            poly_idx
        )));
    }
    let v_len = pl.vertices.len();
    if vertex_idx == 0 || vertex_idx >= v_len.saturating_sub(1) {
        return Err(PccError::InvalidData(format!(
            "Cannot split polyline {} at vertex {} (must be an interior vertex in 1..{})",
            poly_idx,
            vertex_idx,
            v_len.saturating_sub(1)
        )));
    }
    let layer = pl.layer.clone();
    let first_verts = pl.vertices[..=vertex_idx].to_vec();
    let second_verts = pl.vertices[vertex_idx..].to_vec();

    doc.polylines[poly_idx] = DxfPolyline3d {
        layer: layer.clone(),
        vertices: first_verts,
        closed: false,
    };
    let second_idx = poly_idx + 1;
    doc.polylines.insert(
        second_idx,
        DxfPolyline3d {
            layer,
            vertices: second_verts,
            closed: false,
        },
    );
    Ok((poly_idx, second_idx))
}

/// Join two 3D polylines on the same layer by connecting their closest endpoints,
/// reversing `poly_b` if needed so there is no criss-cross jump.
/// Deduplicates coincident seam vertices (within 1e-6 units).
/// Rejects self-join, mismatched layers, degenerate polylines, and out-of-range indices.
/// Returns the index of the merged polyline (`poly_a.min(poly_b)`).
pub fn join_polylines(doc: &mut DxfDocument, poly_a: usize, poly_b: usize) -> Result<usize> {
    if poly_a == poly_b {
        return Err(PccError::InvalidData(format!(
            "Cannot join polyline {} with itself",
            poly_a
        )));
    }
    let poly_len = doc.polylines.len();
    let a = doc.polylines.get(poly_a).ok_or_else(|| {
        PccError::InvalidData(format!(
            "Polyline index {} out of range (count: {})",
            poly_a, poly_len
        ))
    })?;
    let b = doc.polylines.get(poly_b).ok_or_else(|| {
        PccError::InvalidData(format!(
            "Polyline index {} out of range (count: {})",
            poly_b, poly_len
        ))
    })?;
    if a.layer != b.layer {
        return Err(PccError::InvalidData(format!(
            "Cannot join polylines on different layers ({:?} vs {:?})",
            a.layer, b.layer
        )));
    }
    if a.closed || b.closed {
        return Err(PccError::InvalidData(
            "Cannot join closed polylines without losing closure".into(),
        ));
    }
    if a.vertices.len() < 2 || b.vertices.len() < 2 {
        return Err(PccError::InvalidData(
            "Cannot join degenerate polyline with fewer than 2 vertices".into(),
        ));
    }
    let (best_case, best_dist_sq) =
        closest_endpoint_dist_sq(&a.vertices, &b.vertices).ok_or_else(|| {
            PccError::InvalidData(
                "Cannot join polylines with non-finite endpoint coordinates".into(),
            )
        })?;

    let skip_dup = usize::from(best_dist_sq <= DEDUP_EPS_SQ);
    let mut merged = Vec::with_capacity(a.vertices.len() + b.vertices.len());
    match best_case {
        // Case 0: a_end -> b_start (a followed by b)
        0 => {
            merged.extend_from_slice(&a.vertices);
            merged.extend_from_slice(&b.vertices[skip_dup..]);
        }
        // Case 1: a_end -> b_end (a followed by reversed b)
        1 => {
            merged.extend_from_slice(&a.vertices);
            merged.extend(b.vertices.iter().rev().skip(skip_dup).copied());
        }
        // Case 2: b_end -> a_start (b followed by a)
        2 => {
            merged.extend_from_slice(&b.vertices);
            merged.extend_from_slice(&a.vertices[skip_dup..]);
        }
        // Case 3: b_start -> a_start (reversed b followed by a)
        _ => {
            merged.extend(b.vertices.iter().rev().copied());
            merged.extend_from_slice(&a.vertices[skip_dup..]);
        }
    }

    let layer = a.layer.clone();
    let keep = poly_a.min(poly_b);
    let drop_idx = poly_a.max(poly_b);
    doc.polylines[keep] = DxfPolyline3d {
        layer,
        vertices: merged,
        closed: false,
    };
    doc.polylines.remove(drop_idx);
    Ok(keep)
}

/// Reassign a polyline to a new R12-validated DXF layer name.
pub fn reassign_polyline_layer(
    doc: &mut DxfDocument,
    poly_idx: usize,
    new_layer: &str,
) -> Result<()> {
    validate_layer_name(new_layer)?;
    let poly_len = doc.polylines.len();
    let pl = doc.polylines.get_mut(poly_idx).ok_or_else(|| {
        PccError::InvalidData(format!(
            "Polyline index {} out of range (count: {})",
            poly_idx, poly_len
        ))
    })?;
    pl.layer = new_layer.to_string();
    Ok(())
}

/// Find the closest other polyline on the same layer (by minimum endpoint-to-endpoint
/// 3D distance) as a deterministic candidate for `join_polylines`.
pub fn find_nearest_same_layer_polyline(doc: &DxfDocument, poly_idx: usize) -> Option<usize> {
    let target = doc.polylines.get(poly_idx)?;
    if target.closed || target.vertices.len() < 2 {
        return None;
    }
    let mut best: Option<(usize, f64)> = None;
    for (idx, other) in doc.polylines.iter().enumerate() {
        if idx == poly_idx
            || other.closed
            || other.layer != target.layer
            || other.vertices.len() < 2
        {
            continue;
        }
        if let Some((_, d_sq)) = closest_endpoint_dist_sq(&target.vertices, &other.vertices) {
            if best.is_none_or(|(_, best_d)| d_sq < best_d) {
                best = Some((idx, d_sq));
            }
        }
    }
    best.map(|(idx, _)| idx)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_doc() -> DxfDocument {
        let mut doc = DxfDocument::default();
        doc.add_polyline(
            "CURB",
            vec![
                [100.0, 200.0, 10.0],
                [110.0, 200.0, 10.5],
                [120.0, 200.0, 11.0],
            ],
            false,
        )
        .unwrap();
        doc.add_polyline(
            "CURB",
            vec![[130.0, 200.0, 11.5], [140.0, 200.0, 12.0]],
            false,
        )
        .unwrap();
        doc.add_polyline(
            "MARKING",
            vec![[100.0, 205.0, 10.0], [120.0, 205.0, 11.0]],
            false,
        )
        .unwrap();
        doc
    }

    #[test]
    fn move_vertex_updates_exact_f64_and_rejects_invalid_inputs() {
        let mut doc = sample_doc();
        let new_pt = [2415160.123456, 1842595.654321, 650.098765];
        move_polyline_vertex(&mut doc, 0, 1, new_pt).unwrap();
        assert_eq!(doc.polylines[0].vertices[1], new_pt);

        // Non-finite coords rejected without mutating
        assert!(move_polyline_vertex(&mut doc, 0, 1, [f64::NAN, 0.0, 0.0]).is_err());
        assert!(move_polyline_vertex(&mut doc, 0, 1, [0.0, f64::INFINITY, 0.0]).is_err());
        assert!(move_polyline_vertex(&mut doc, 0, 1, [0.0, 0.0, f64::NEG_INFINITY]).is_err());
        assert_eq!(doc.polylines[0].vertices[1], new_pt);

        // Out-of-range indices rejected
        assert!(move_polyline_vertex(&mut doc, 99, 0, [0.0; 3]).is_err());
        assert!(move_polyline_vertex(&mut doc, 0, 99, [0.0; 3]).is_err());
    }

    #[test]
    fn delete_vertex_removes_vertex_and_cleans_up_degenerate_polyline() {
        let mut doc = sample_doc();
        // Polyline 0 has 3 vertices -> deleting middle leaves 2 vertices (not removed)
        let removed = delete_polyline_vertex(&mut doc, 0, 1).unwrap();
        assert!(!removed);
        assert_eq!(doc.polylines.len(), 3);
        assert_eq!(doc.polylines[0].vertices.len(), 2);
        assert_eq!(doc.polylines[0].vertices[0], [100.0, 200.0, 10.0]);
        assert_eq!(doc.polylines[0].vertices[1], [120.0, 200.0, 11.0]);

        // Deleting another vertex leaves <2 vertices -> removes degenerate polyline cleanly
        let removed2 = delete_polyline_vertex(&mut doc, 0, 0).unwrap();
        assert!(removed2);
        assert_eq!(doc.polylines.len(), 2);
        assert_eq!(doc.polylines[0].vertices[0], [130.0, 200.0, 11.5]);

        // Out-of-range errors
        assert!(delete_polyline_vertex(&mut doc, 5, 0).is_err());
        assert!(delete_polyline_vertex(&mut doc, 0, 5).is_err());
    }

    #[test]
    fn split_polyline_at_interior_vertex_and_rejects_endpoints() {
        let mut doc = sample_doc();
        // Endpoint 0, len-1, and usize::MAX (overflow guard) must be rejected
        assert!(split_polyline_at_vertex(&mut doc, 0, 0).is_err());
        assert!(split_polyline_at_vertex(&mut doc, 0, 2).is_err());
        assert!(split_polyline_at_vertex(&mut doc, 0, 10).is_err());
        assert!(split_polyline_at_vertex(&mut doc, 0, usize::MAX).is_err());
        assert!(split_polyline_at_vertex(&mut doc, 99, 1).is_err());
        // Closed polyline split rejected cleanly
        let mut closed_doc = DxfDocument::default();
        closed_doc
            .add_polyline(
                "CURB",
                vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 10.0, 0.0]],
                true,
            )
            .unwrap();
        assert!(split_polyline_at_vertex(&mut closed_doc, 0, 1).is_err());
        // Deleting a vertex from a 3-vertex closed polyline opens it (closed=false)
        assert!(!delete_polyline_vertex(&mut closed_doc, 0, 2).unwrap());
        assert!(!closed_doc.polylines[0].closed);
        assert_eq!(closed_doc.polylines[0].vertices.len(), 2);
        // 2-vertex polyline has no interior vertex
        assert!(split_polyline_at_vertex(&mut doc, 1, 0).is_err());
        assert!(split_polyline_at_vertex(&mut doc, 1, 1).is_err());

        // Split 3-vertex polyline at vertex 1 -> two 2-vertex polylines sharing [110, 200, 10.5]
        let (a, b) = split_polyline_at_vertex(&mut doc, 0, 1).unwrap();
        assert_eq!((a, b), (0, 1));
        assert_eq!(doc.polylines.len(), 4);
        assert_eq!(doc.polylines[0].layer, "CURB");
        assert_eq!(doc.polylines[1].layer, "CURB");
        assert_eq!(
            doc.polylines[0].vertices,
            vec![[100.0, 200.0, 10.0], [110.0, 200.0, 10.5]]
        );
        assert_eq!(
            doc.polylines[1].vertices,
            vec![[110.0, 200.0, 10.5], [120.0, 200.0, 11.0]]
        );

        // Joining the split halves back deduplicates the shared seam vertex cleanly
        let joined = join_polylines(&mut doc, a, b).unwrap();
        assert_eq!(joined, 0);
        assert_eq!(doc.polylines.len(), 3);
        assert_eq!(
            doc.polylines[0].vertices,
            vec![
                [100.0, 200.0, 10.0],
                [110.0, 200.0, 10.5],
                [120.0, 200.0, 11.0]
            ]
        );
    }

    #[test]
    fn join_polylines_handles_all_orientations_and_rejects_invalid_joins() {
        let mut doc = sample_doc();
        // Self-join rejected
        assert!(join_polylines(&mut doc, 0, 0).is_err());
        // Cross-layer join rejected
        assert!(join_polylines(&mut doc, 0, 2).is_err());
        // Out-of-bounds rejected
        assert!(join_polylines(&mut doc, 0, 99).is_err());
        assert!(join_polylines(&mut doc, 99, 0).is_err());

        // Case 1: a_end (120) closest to b_end (125) -> reverses b so no criss-cross jump
        let mut d_rev = DxfDocument::default();
        d_rev
            .add_polyline("CURB", vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], false)
            .unwrap();
        d_rev
            .add_polyline("CURB", vec![[25.0, 0.0, 0.0], [12.0, 0.0, 0.0]], false)
            .unwrap();
        let kept = join_polylines(&mut d_rev, 0, 1).unwrap();
        assert_eq!(kept, 0);
        assert_eq!(d_rev.polylines.len(), 1);
        assert_eq!(
            d_rev.polylines[0].vertices,
            vec![
                [0.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
                [12.0, 0.0, 0.0],
                [25.0, 0.0, 0.0]
            ]
        );

        // Case 2: a_start (10) closest to b_end (8) -> b followed by a
        let mut d_pre = DxfDocument::default();
        d_pre
            .add_polyline("CURB", vec![[10.0, 0.0, 0.0], [20.0, 0.0, 0.0]], false)
            .unwrap();
        d_pre
            .add_polyline("CURB", vec![[0.0, 0.0, 0.0], [8.0, 0.0, 0.0]], false)
            .unwrap();
        let kept2 = join_polylines(&mut d_pre, 0, 1).unwrap();
        assert_eq!(kept2, 0);
        assert_eq!(
            d_pre.polylines[0].vertices,
            vec![
                [0.0, 0.0, 0.0],
                [8.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
                [20.0, 0.0, 0.0]
            ]
        );

        // Case 3: a_start (10) closest to b_start (8) -> reversed b followed by a (and test poly_a > poly_b)
        let mut d_ss = DxfDocument::default();
        d_ss.add_polyline("CURB", vec![[10.0, 0.0, 0.0], [20.0, 0.0, 0.0]], false)
            .unwrap();
        d_ss.add_polyline("CURB", vec![[8.0, 0.0, 0.0], [0.0, 0.0, 0.0]], false)
            .unwrap();
        let kept3 = join_polylines(&mut d_ss, 1, 0).unwrap();
        assert_eq!(kept3, 0);
        assert_eq!(
            d_ss.polylines[0].vertices,
            vec![
                [20.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
                [8.0, 0.0, 0.0],
                [0.0, 0.0, 0.0]
            ]
        );

        // Reject closed polylines, degenerate <2-vertex polylines, and partial NaN endpoints
        let mut d_bad = DxfDocument::default();
        d_bad
            .add_polyline(
                "CURB",
                vec![[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 5.0, 0.0]],
                true,
            )
            .unwrap();
        d_bad
            .add_polyline("CURB", vec![[6.0, 0.0, 0.0], [10.0, 0.0, 0.0]], false)
            .unwrap();
        assert!(join_polylines(&mut d_bad, 0, 1).is_err());
        d_bad.polylines[0].closed = false;
        d_bad.polylines[0].vertices.truncate(1);
        assert!(join_polylines(&mut d_bad, 0, 1).is_err());
        d_bad.polylines[0].vertices = vec![[f64::NAN, 0.0, 0.0], [5.0, 0.0, 0.0]];
        assert!(join_polylines(&mut d_bad, 0, 1).is_err());
    }

    #[test]
    fn reassign_layer_validates_r12_and_roundtrips_dxf() {
        let mut doc = sample_doc();
        assert!(reassign_polyline_layer(&mut doc, 0, "BAD LAYER").is_err());
        assert!(reassign_polyline_layer(&mut doc, 0, "BAD\n0\nEOF").is_err());
        assert!(reassign_polyline_layer(&mut doc, 0, "").is_err());
        assert!(reassign_polyline_layer(&mut doc, 99, "BREAKLINE").is_err());

        reassign_polyline_layer(&mut doc, 0, "BREAKLINE").unwrap();
        assert_eq!(doc.polylines[0].layer, "BREAKLINE");

        // Edit + R12 DXF write/read round-trip preservation
        move_polyline_vertex(&mut doc, 0, 1, [110.25, 200.75, 10.625]).unwrap();
        let (a, b) = split_polyline_at_vertex(&mut doc, 0, 1).unwrap();
        assert_eq!((a, b), (0, 1));

        let out = std::env::temp_dir().join(format!("pcc_edit_rt_{}.dxf", std::process::id()));
        doc.write_dxf(&out).unwrap();
        let loaded = DxfDocument::from_dxf_path(&out).unwrap();
        assert_eq!(loaded.polylines.len(), doc.polylines.len());
        assert_eq!(loaded.polylines[0].layer, "BREAKLINE");
        assert_eq!(loaded.polylines[1].layer, "BREAKLINE");
        assert!((loaded.polylines[0].vertices[1][0] - 110.25).abs() < 1e-6);
        assert!((loaded.polylines[1].vertices[0][1] - 200.75).abs() < 1e-6);
        let _ = std::fs::remove_file(&out);
    }

    #[test]
    fn find_nearest_same_layer_picks_closest_endpoint_partner() {
        let doc = sample_doc();
        assert_eq!(find_nearest_same_layer_polyline(&doc, 0), Some(1));
        assert_eq!(find_nearest_same_layer_polyline(&doc, 1), Some(0));
        // MARKING has only 1 polyline
        assert_eq!(find_nearest_same_layer_polyline(&doc, 2), None);
    }
}
