use crate::dxf::{validate_layer_name, DxfDocument, DxfPolyline3d};
use crate::qa::QaQueue;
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

fn is_finite_xyz_f32(p: [f32; 3]) -> bool {
    p[0].is_finite() && p[1].is_finite() && p[2].is_finite()
}

/// Move a 3D DXF point asset in full `f64` world-space coordinates.
/// Rejects non-finite coordinates and out-of-range point indices.
pub fn move_point(doc: &mut DxfDocument, point_idx: usize, new_world_xyz: [f64; 3]) -> Result<()> {
    if !is_finite_xyz(new_world_xyz) {
        return Err(PccError::InvalidData(
            "Point coordinates must be finite f64 numbers".into(),
        ));
    }
    let pt_len = doc.points.len();
    let pt = doc.points.get_mut(point_idx).ok_or_else(|| {
        PccError::InvalidData(format!(
            "Point index {} out of range (count: {})",
            point_idx, pt_len
        ))
    })?;
    pt.pos = new_world_xyz;
    Ok(())
}

/// Reassign a 3D DXF point asset to a new R12-validated DXF layer name (e.g. POLE <-> SIGN <-> SIGNAL).
pub fn reclassify_point(doc: &mut DxfDocument, point_idx: usize, new_layer: &str) -> Result<()> {
    validate_layer_name(new_layer)?;
    let pt_len = doc.points.len();
    let pt = doc.points.get_mut(point_idx).ok_or_else(|| {
        PccError::InvalidData(format!(
            "Point index {} out of range (count: {})",
            point_idx, pt_len
        ))
    })?;
    pt.layer = new_layer.to_string();
    Ok(())
}

/// Move a QA flag anchor to `new_pos_local` and rigidly translate its associated `polyline_local`
/// by the same delta so point/pole beacons stay aligned with their vector geometry.
/// Rejects non-finite coordinates and out-of-range flag indices.
pub fn move_qa_flag(qa: &mut QaQueue, flag_idx: usize, new_pos_local: [f32; 3]) -> Result<()> {
    if !is_finite_xyz_f32(new_pos_local) {
        return Err(PccError::InvalidData(
            "QA flag coordinates must be finite f32 numbers".into(),
        ));
    }
    let count = qa.flags.len();
    let flag = qa.flags.get_mut(flag_idx).ok_or_else(|| {
        PccError::InvalidData(format!(
            "QA flag index {} out of range (count: {})",
            flag_idx, count
        ))
    })?;
    let dx = new_pos_local[0] - flag.pos_local[0];
    let dy = new_pos_local[1] - flag.pos_local[1];
    let dz = new_pos_local[2] - flag.pos_local[2];
    if !is_finite_xyz_f32([dx, dy, dz]) {
        return Err(PccError::InvalidData(
            "QA flag translation delta is non-finite".into(),
        ));
    }
    // Validate every translated vertex before mutating so overflow leaves the flag unchanged.
    let mut moved_verts = Vec::with_capacity(flag.polyline_local.len());
    for v in &flag.polyline_local {
        let nv = [v[0] + dx, v[1] + dy, v[2] + dz];
        if !is_finite_xyz_f32(nv) {
            return Err(PccError::InvalidData(
                "QA flag polyline vertex translation overflowed to non-finite".into(),
            ));
        }
        moved_verts.push(nv);
    }
    flag.pos_local = new_pos_local;
    flag.polyline_local = moved_verts;
    Ok(())
}

fn extract_parenthesized_detail(reason: &str) -> Option<&str> {
    let trimmed = reason.trim();
    if !trimmed.ends_with(')') {
        return None;
    }
    let open = trimmed.rfind('(')?;
    let inner = trimmed[open + 1..trimmed.len() - 1].trim();
    (!inner.is_empty()).then_some(inner)
}

fn format_reclassified_qa_reason(
    old_layer: &str,
    new_layer: &str,
    old_reason: &str,
    confidence: f32,
) -> String {
    let trimmed = old_reason.trim();
    let (origin_layer, preserved_detail) =
        if let Some(rest) = trimmed.strip_prefix("Reclassified from ") {
            let origin = rest
                .split_once(" -> ")
                .map(|(orig, _)| orig.trim())
                .filter(|s| !s.is_empty())
                .unwrap_or(old_layer);
            (origin, extract_parenthesized_detail(trimmed))
        } else if trimmed.starts_with("Reclassified to ") || trimmed.starts_with("Low-conf ") {
            (old_layer, extract_parenthesized_detail(trimmed))
        } else {
            (old_layer, None)
        };

    let detail = preserved_detail.map(str::to_string).or_else(|| {
        confidence
            .is_finite()
            .then(|| format!("{:.0}%", confidence * 100.0))
    });

    if origin_layer.is_empty() || origin_layer == new_layer {
        match detail {
            Some(d) => format!("Reclassified to {} ({})", new_layer, d),
            None => format!("Reclassified to {}", new_layer),
        }
    } else {
        match detail {
            Some(d) => format!(
                "Reclassified from {} -> {} ({})",
                origin_layer, new_layer, d
            ),
            None => format!("Reclassified from {} -> {}", origin_layer, new_layer),
        }
    }
}

/// Reassign a QA flag to a new R12-validated DXF layer name (e.g. POLE <-> SIGN <-> SIGNAL)
/// and update its card `reason` so stale original-layer text is not left behind.
pub fn reclassify_qa_flag(qa: &mut QaQueue, flag_idx: usize, new_layer: &str) -> Result<()> {
    validate_layer_name(new_layer)?;
    let count = qa.flags.len();
    let flag = qa.flags.get_mut(flag_idx).ok_or_else(|| {
        PccError::InvalidData(format!(
            "QA flag index {} out of range (count: {})",
            flag_idx, count
        ))
    })?;
    if flag.layer == new_layer {
        return Ok(());
    }
    let old_layer = std::mem::replace(&mut flag.layer, new_layer.to_string());
    flag.reason =
        format_reclassified_qa_reason(&old_layer, new_layer, &flag.reason, flag.confidence);
    Ok(())
}

/// Move a single vertex of a QA flag's local polyline and recompute `pos_local` as the centroid.
/// Rejects non-finite coordinates and out-of-range flag or vertex indices.
pub fn move_qa_polyline_vertex(
    qa: &mut QaQueue,
    flag_idx: usize,
    vertex_idx: usize,
    new_pos_local: [f32; 3],
) -> Result<()> {
    if !is_finite_xyz_f32(new_pos_local) {
        return Err(PccError::InvalidData(
            "QA vertex coordinates must be finite f32 numbers".into(),
        ));
    }
    let count = qa.flags.len();
    let flag = qa.flags.get_mut(flag_idx).ok_or_else(|| {
        PccError::InvalidData(format!(
            "QA flag index {} out of range (count: {})",
            flag_idx, count
        ))
    })?;
    let v_len = flag.polyline_local.len();
    let vtx = flag.polyline_local.get_mut(vertex_idx).ok_or_else(|| {
        PccError::InvalidData(format!(
            "QA vertex index {} out of range for flag {} (count: {})",
            vertex_idx, flag_idx, v_len
        ))
    })?;
    *vtx = new_pos_local;
    let inv = 1.0 / (v_len as f64);
    let mut sum = [0.0f64; 3];
    for v in &flag.polyline_local {
        sum[0] += v[0] as f64;
        sum[1] += v[1] as f64;
        sum[2] += v[2] as f64;
    }
    flag.pos_local = [
        (sum[0] * inv) as f32,
        (sum[1] * inv) as f32,
        (sum[2] * inv) as f32,
    ];
    Ok(())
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

    #[test]
    fn move_and_reclassify_point_validate_f64_and_r12_layer() {
        let mut doc = DxfDocument::default();
        doc.add_point("POLE", [2_415_100.25, 1_842_500.5, 650.125])
            .unwrap();

        let next = [2_415_100.40, 1_842_500.625, 650.25];
        move_point(&mut doc, 0, next).unwrap();
        assert_eq!(doc.points[0].pos, next);
        assert!(move_point(&mut doc, 0, [f64::NAN, 0.0, 0.0]).is_err());
        assert!(move_point(&mut doc, 0, [0.0, f64::INFINITY, 0.0]).is_err());
        assert!(move_point(&mut doc, 2, next).is_err());
        assert_eq!(doc.points[0].pos, next);

        reclassify_point(&mut doc, 0, "SIGNAL").unwrap();
        assert_eq!(doc.points[0].layer, "SIGNAL");
        assert!(reclassify_point(&mut doc, 0, "BAD LAYER").is_err());
        assert!(reclassify_point(&mut doc, 0, "").is_err());
        assert!(reclassify_point(&mut doc, 2, "SIGN").is_err());
        assert_eq!(doc.points[0].layer, "SIGNAL");
    }

    #[test]
    fn move_and_reclassify_qa_flag_and_move_qa_vertex() {
        let mut qa = QaQueue::demo_corridor_flags();
        let orig_anchor = qa.flags[1].pos_local;
        let orig_v0 = qa.flags[1].polyline_local[0];
        let orig_v1 = qa.flags[1].polyline_local[1];

        let target = [
            orig_anchor[0] + 0.5,
            orig_anchor[1] - 0.25,
            orig_anchor[2] + 0.1,
        ];
        move_qa_flag(&mut qa, 1, target).unwrap();
        assert_eq!(qa.flags[1].pos_local, target);
        assert!((qa.flags[1].polyline_local[0][0] - (orig_v0[0] + 0.5)).abs() < 1e-5);
        assert!((qa.flags[1].polyline_local[1][1] - (orig_v1[1] - 0.25)).abs() < 1e-5);
        assert!((qa.flags[1].polyline_local[1][2] - (orig_v1[2] + 0.1)).abs() < 1e-5);

        assert!(move_qa_flag(&mut qa, 1, [f32::NAN, 0.0, 0.0]).is_err());
        assert!(move_qa_flag(&mut qa, 99, [0.0; 3]).is_err());

        reclassify_qa_flag(&mut qa, 1, "SIGN").unwrap();
        assert_eq!(qa.flags[1].layer, "SIGN");
        assert!(reclassify_qa_flag(&mut qa, 1, "INVALID LAYER").is_err());
        assert!(reclassify_qa_flag(&mut qa, 99, "POLE").is_err());

        // Move vertex 0 of QA-001 (2-vertex polyline) and verify pos_local becomes midpoint.
        move_qa_polyline_vertex(&mut qa, 0, 0, [-14.0, 2.0, 0.5]).unwrap();
        assert_eq!(qa.flags[0].polyline_local[0], [-14.0, 2.0, 0.5]);
        let v1 = qa.flags[0].polyline_local[1];
        assert!((qa.flags[0].pos_local[0] - (-14.0 + v1[0]) * 0.5).abs() < 1e-5);
        assert!((qa.flags[0].pos_local[1] - (2.0 + v1[1]) * 0.5).abs() < 1e-5);
        assert!((qa.flags[0].pos_local[2] - (0.5 + v1[2]) * 0.5).abs() < 1e-5);

        assert!(move_qa_polyline_vertex(&mut qa, 0, 0, [0.0, f32::NEG_INFINITY, 0.0]).is_err());
        assert!(move_qa_polyline_vertex(&mut qa, 0, 99, [0.0; 3]).is_err());
        assert!(move_qa_polyline_vertex(&mut qa, 99, 0, [0.0; 3]).is_err());

        // Atomic overflow guard: vertex overflow must leave pos_local and polyline_local untouched.
        let mut overflow_qa = QaQueue::demo_corridor_flags();
        overflow_qa.flags[0].pos_local = [0.0, 0.0, 0.0];
        overflow_qa.flags[0].polyline_local = vec![[0.0, 0.0, 0.0], [f32::MAX, 0.0, 0.0]];
        assert!(move_qa_flag(&mut overflow_qa, 0, [f32::MAX * 0.5, 0.0, 0.0]).is_err());
        assert_eq!(overflow_qa.flags[0].pos_local, [0.0, 0.0, 0.0]);
        assert_eq!(overflow_qa.flags[0].polyline_local[0], [0.0, 0.0, 0.0]);
        assert_eq!(overflow_qa.flags[0].polyline_local[1], [f32::MAX, 0.0, 0.0]);
    }

    #[test]
    fn reclassify_qa_flag_updates_reason_and_handles_chained_or_noop_edits() {
        use crate::qa::{QaFlag, QaStatus};

        let make_queue = |layer: &str, reason: &str, confidence: f32| QaQueue {
            flags: vec![QaFlag {
                id: "QA-002".into(),
                layer: layer.into(),
                reason: reason.into(),
                confidence,
                pos_local: [1.0, 2.0, 3.0],
                polyline_local: vec![[1.0, 2.0, 0.0], [1.0, 2.0, 6.0]],
                status: QaStatus::Pending,
            }],
            active_index: 0,
        };

        // 1. Standard corridor QA flag: POLE -> SIGN replaces stale "Low-conf pole".
        let mut qa = make_queue("POLE", "Low-conf pole (89%)", 0.89);
        reclassify_qa_flag(&mut qa, 0, "SIGN").unwrap();
        assert_eq!(qa.flags[0].layer, "SIGN");
        assert_eq!(qa.flags[0].reason, "Reclassified from POLE -> SIGN (89%)");
        assert!(!qa.flags[0].reason.contains("Low-conf pole"));

        // 2. Chained reclassification preserves original layer and avoids "POLE -> POLE".
        reclassify_qa_flag(&mut qa, 0, "SIGNAL").unwrap();
        assert_eq!(qa.flags[0].layer, "SIGNAL");
        assert_eq!(qa.flags[0].reason, "Reclassified from POLE -> SIGNAL (89%)");

        reclassify_qa_flag(&mut qa, 0, "POLE").unwrap();
        assert_eq!(qa.flags[0].layer, "POLE");
        assert_eq!(qa.flags[0].reason, "Reclassified to POLE (89%)");

        reclassify_qa_flag(&mut qa, 0, "SIGN").unwrap();
        assert_eq!(qa.flags[0].layer, "SIGN");
        assert_eq!(qa.flags[0].reason, "Reclassified from POLE -> SIGN (89%)");

        // 3. Polyline corridor QA flag preserves vertex count and confidence.
        let mut poly_qa = make_queue("CURB", "Low-conf curb (12 verts, 68%)", 0.68);
        reclassify_qa_flag(&mut poly_qa, 0, "PAVEMENT_EDGE").unwrap();
        assert_eq!(poly_qa.flags[0].layer, "PAVEMENT_EDGE");
        assert_eq!(
            poly_qa.flags[0].reason,
            "Reclassified from CURB -> PAVEMENT_EDGE (12 verts, 68%)"
        );

        // 4. Demo free-text QA flag replaces stale description without pulling unrelated parens.
        let mut demo_qa = make_queue("POLE", "Pole base partially shadowed by curb", 0.74);
        reclassify_qa_flag(&mut demo_qa, 0, "SIGN").unwrap();
        assert_eq!(
            demo_qa.flags[0].reason,
            "Reclassified from POLE -> SIGN (74%)"
        );

        let mut paren_qa = make_queue(
            "SUGGEST_MARKING",
            "Occluded dashed centerline (gap 3.2m)",
            0.68,
        );
        reclassify_qa_flag(&mut paren_qa, 0, "MARKING").unwrap();
        assert_eq!(
            paren_qa.flags[0].reason,
            "Reclassified from SUGGEST_MARKING -> MARKING (68%)"
        );

        // 5. No-op same-layer reclassification leaves reason untouched.
        let mut noop_qa = make_queue("POLE", "Low-conf pole (89%)", 0.89);
        reclassify_qa_flag(&mut noop_qa, 0, "POLE").unwrap();
        assert_eq!(noop_qa.flags[0].layer, "POLE");
        assert_eq!(noop_qa.flags[0].reason, "Low-conf pole (89%)");

        // 6. Invalid layer or out-of-range index leaves layer and reason untouched.
        assert!(reclassify_qa_flag(&mut noop_qa, 0, "BAD LAYER").is_err());
        assert!(reclassify_qa_flag(&mut noop_qa, 99, "SIGN").is_err());
        assert_eq!(noop_qa.flags[0].layer, "POLE");
        assert_eq!(noop_qa.flags[0].reason, "Low-conf pole (89%)");

        // 7. Non-finite confidence with non-parenthesized reason formats cleanly without "NaN%".
        let mut nan_qa = make_queue("POLE", "Manual note", f32::NAN);
        reclassify_qa_flag(&mut nan_qa, 0, "SIGN").unwrap();
        assert_eq!(nan_qa.flags[0].reason, "Reclassified from POLE -> SIGN");
    }
}
