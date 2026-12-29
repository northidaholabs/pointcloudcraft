use crate::{CloudPointGpu, PccError, Result};
use glam::DVec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// ASPRS classification code used for reversible fence hide/crop operations (Low Point / Noise).
pub const FENCE_NOISE_CLASS: u8 = 7;

/// Maximum number of vertices accepted in a single fence polygon.
pub const MAX_FENCE_VERTICES: usize = 10_000;

/// Shared error message constants used across `pcc-core`, `pcc-ui` RPC handlers, and MCP E2E tests.
pub const ERR_FENCE_TOO_FEW_VERTICES: &str = "Fence polygon requires at least 3 vertices";
pub const ERR_TOO_MANY_FENCE_VERTICES: &str =
    "Fence polygon exceeds maximum vertex limit (10000 vertices)";
pub const ERR_FENCE_NON_FINITE: &str = "Fence polygon coordinates must be finite numbers";
pub const ERR_FENCE_INVALID_CLASS: &str = "Target ASPRS classification must be in 0..=31";
pub const ERR_FENCE_INVALID_ACTION: &str =
    "Invalid fence action (expected reclassify|hide_inside|hide_outside|undo)";
pub const ERR_FENCE_MISSING_TARGET_CLASS: &str =
    "Action 'reclassify' requires integer 'target_class' in 0..=31";
pub const ERR_FENCE_EMPTY_UNDO: &str = "No fence edit available to undo";
pub const ERR_FENCE_MISSING_POLYGON: &str =
    "Expected 'polygon_xy' array of [x, y] pairs with at least 3 vertices";
pub const ERR_FENCE_LOADING: &str = "Cannot apply fence edit while a point cloud is loading";
pub const ERR_FENCE_TOO_MANY_POINTS: &str =
    "Point cloud exceeds maximum fence index capacity (u32::MAX points)";
pub const ERR_FENCE_UNDO_BUDGET_EXCEEDED: &str =
    "Fence edit exceeds undo snapshot budget (64 MB max); narrow the fence or slice box";

/// Compact per-point classification delta (8 bytes on all targets, half of `(usize, u8)` on 64-bit).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(C)]
pub struct FenceDelta {
    pub idx: u32,
    pub old_class: u8,
}

impl FenceDelta {
    /// Construct a compact delta for `idx` carrying its prior ASPRS classification byte.
    #[inline]
    pub const fn new(idx: u32, old_class: u8) -> Self {
        Self { idx, old_class }
    }
}

/// Action performed against points selected by a 2D world-XY polygon fence.
///
/// `HideInside` and `HideOutside` map cleanly to reversible reclassification to
/// ASPRS Class 7 (Low Point / Noise) so existing GPU `class_mask` filtering hides
/// those points immediately while points remain in the cloud & exports unless masked.
/// Undo restores exact prior classification bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FenceAction {
    /// Reclassify visible points inside the polygon to the given ASPRS class (`0..=31`).
    Reclassify(u8),
    /// Hide Inside (→ Class 7 Noise; points remain in cloud & exports unless masked).
    HideInside,
    /// Crop Outside (→ Class 7 Noise; points remain in cloud & exports unless masked).
    HideOutside,
}

impl FenceAction {
    /// Target ASPRS classification byte written by this action.
    #[inline]
    pub fn target_class(self) -> u8 {
        match self {
            FenceAction::Reclassify(cls) => cls,
            FenceAction::HideInside | FenceAction::HideOutside => FENCE_NOISE_CLASS,
        }
    }

    /// True when the action hides points via ASPRS Class 7 (Noise).
    #[inline]
    pub fn is_hide_action(self) -> bool {
        matches!(self, FenceAction::HideInside | FenceAction::HideOutside)
    }
}

/// Result of applying a fence edit, carrying exact compact per-point deltas for Undo/Redo.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FenceEditResult {
    pub affected_count: usize,
    /// Compact `(idx: u32, old_class: u8)` delta (8 B/pt) for every changed point.
    pub deltas: Vec<FenceDelta>,
}

/// Even-odd ray-casting point-in-polygon test in 2D (`f64`), handling concave polygons accurately.
///
/// Returns `false` if `poly.len() < 3` or if `px`/`py` is non-finite.
pub fn point_in_polygon_2d(px: f64, py: f64, poly: &[[f64; 2]]) -> bool {
    if poly.len() < 3 || !px.is_finite() || !py.is_finite() {
        return false;
    }
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let [xi, yi] = poly[i];
        let [xj, yj] = poly[j];
        let crosses = (yi > py) != (yj > py);
        if crosses {
            let intersect_x = (xj - xi) * (py - yi) / (yj - yi) + xi;
            if px < intersect_x {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

#[derive(Clone, Copy)]
struct FenceBounds {
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

fn validate_fence_inputs(
    points_len: usize,
    origin_world: DVec3,
    polygon_xy: &[[f64; 2]],
    slice_bounds: Option<([f32; 3], [f32; 3])>,
    action: FenceAction,
) -> Result<(FenceBounds, u8)> {
    if polygon_xy.len() < 3 {
        return Err(PccError::InvalidData(ERR_FENCE_TOO_FEW_VERTICES.into()));
    }
    if polygon_xy.len() > MAX_FENCE_VERTICES {
        return Err(PccError::InvalidData(ERR_TOO_MANY_FENCE_VERTICES.into()));
    }
    if !origin_world.x.is_finite() || !origin_world.y.is_finite() || !origin_world.z.is_finite() {
        return Err(PccError::InvalidData(ERR_FENCE_NON_FINITE.into()));
    }
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for v in polygon_xy {
        if !v[0].is_finite() || !v[1].is_finite() {
            return Err(PccError::InvalidData(ERR_FENCE_NON_FINITE.into()));
        }
        min_x = min_x.min(v[0]);
        max_x = max_x.max(v[0]);
        min_y = min_y.min(v[1]);
        max_y = max_y.max(v[1]);
    }
    let target_class = action.target_class();
    if target_class > 31 {
        return Err(PccError::InvalidData(ERR_FENCE_INVALID_CLASS.into()));
    }
    if points_len > u32::MAX as usize {
        return Err(PccError::InvalidData(ERR_FENCE_TOO_MANY_POINTS.into()));
    }
    if let Some((bmin, bmax)) = slice_bounds {
        if !bmin.iter().all(|v| v.is_finite()) || !bmax.iter().all(|v| v.is_finite()) {
            return Err(PccError::InvalidData(ERR_FENCE_NON_FINITE.into()));
        }
    }
    Ok((
        FenceBounds {
            min_x,
            max_x,
            min_y,
            max_y,
        },
        target_class,
    ))
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn point_matches_fence(
    pt: &CloudPointGpu,
    ox: f64,
    oy: f64,
    bounds: FenceBounds,
    polygon_xy: &[[f64; 2]],
    class_mask: u32,
    slice_bounds: Option<([f32; 3], [f32; 3])>,
    action: FenceAction,
    target_class: u8,
) -> Option<u8> {
    let old_cls = pt.classification();
    if (class_mask & (1u32 << (old_cls.min(31) as u32))) == 0 {
        return None;
    }
    if let Some((bmin, bmax)) = slice_bounds {
        let p = pt.pos;
        if p[0] < bmin[0]
            || p[0] > bmax[0]
            || p[1] < bmin[1]
            || p[1] > bmax[1]
            || p[2] < bmin[2]
            || p[2] > bmax[2]
        {
            return None;
        }
    }
    let wx = ox + pt.pos[0] as f64;
    let wy = oy + pt.pos[1] as f64;
    let inside = wx >= bounds.min_x
        && wx <= bounds.max_x
        && wy >= bounds.min_y
        && wy <= bounds.max_y
        && point_in_polygon_2d(wx, wy, polygon_xy);
    let selected = match action {
        FenceAction::Reclassify(_) | FenceAction::HideInside => inside,
        FenceAction::HideOutside => !inside,
    };
    (selected && old_cls != target_class).then_some(old_cls)
}

/// Read-only parallel count of points that would be modified by a fence edit.
///
/// Validates all fence inputs (including `MAX_FENCE_VERTICES`) without mutating points or
/// allocating per-point undo deltas.
pub fn count_world_xy_fence_affected(
    points: &[CloudPointGpu],
    origin_world: DVec3,
    polygon_xy: &[[f64; 2]],
    class_mask: u32,
    slice_bounds: Option<([f32; 3], [f32; 3])>,
    action: FenceAction,
) -> Result<usize> {
    let (bounds, target_class) =
        validate_fence_inputs(points.len(), origin_world, polygon_xy, slice_bounds, action)?;
    let ox = origin_world.x;
    let oy = origin_world.y;
    let count = points
        .par_iter()
        .filter(|pt| {
            point_matches_fence(
                pt,
                ox,
                oy,
                bounds,
                polygon_xy,
                class_mask,
                slice_bounds,
                action,
                target_class,
            )
            .is_some()
        })
        .count();
    Ok(count)
}

/// Apply a 2D world-XY polygon fence edit in place without allocating per-point `FenceDelta`s.
/// Intended to be paired with a compact 1 B/pt `capture_fence_class_snapshot` for dense edits.
pub fn apply_world_xy_fence_in_place(
    points: &mut [CloudPointGpu],
    origin_world: DVec3,
    polygon_xy: &[[f64; 2]],
    class_mask: u32,
    slice_bounds: Option<([f32; 3], [f32; 3])>,
    action: FenceAction,
) -> Result<usize> {
    let (bounds, target_class) =
        validate_fence_inputs(points.len(), origin_world, polygon_xy, slice_bounds, action)?;
    let ox = origin_world.x;
    let oy = origin_world.y;
    let count = points
        .par_iter_mut()
        .map(|pt| {
            if point_matches_fence(
                pt,
                ox,
                oy,
                bounds,
                polygon_xy,
                class_mask,
                slice_bounds,
                action,
                target_class,
            )
            .is_some()
            {
                pt.set_classification(target_class);
                1usize
            } else {
                0usize
            }
        })
        .sum();
    Ok(count)
}

/// Capture a compact 1 B/pt ASPRS classification snapshot for full-cloud fence Undo/Redo.
pub fn capture_fence_class_snapshot(points: &[CloudPointGpu]) -> Vec<u8> {
    points.par_iter().map(|pt| pt.classification()).collect()
}

/// Swap current ASPRS classifications in place with a 1 B/pt snapshot (zero allocation).
/// Returns the number of points whose classification byte changed.
pub fn swap_fence_class_snapshot(points: &mut [CloudPointGpu], snapshot: &mut [u8]) -> usize {
    if snapshot.len() != points.len() || points.is_empty() {
        return 0;
    }
    points
        .par_iter_mut()
        .zip(snapshot.par_iter_mut())
        .map(|(pt, stored_cls)| {
            let current_cls = pt.classification();
            let next_cls = *stored_cls;
            if current_cls != next_cls {
                pt.set_classification(next_cls);
                *stored_cls = current_cls;
                1usize
            } else {
                0usize
            }
        })
        .sum()
}

/// Apply a 2D world-XY polygon fence edit across `points` in parallel using `rayon`.
///
/// - Rejects polygons with `< 3` or `> MAX_FENCE_VERTICES` vertices, non-finite coordinates or
///   origin, and classes `> 31`.
/// - Respects `class_mask` (hidden ASPRS classes remain untouched).
/// - Respects `slice_bounds` (points outside the active 3D slice box remain untouched).
/// - Skips no-op edits where a point already carries the target class, so `deltas` is minimal.
pub fn apply_world_xy_fence(
    points: &mut [CloudPointGpu],
    origin_world: DVec3,
    polygon_xy: &[[f64; 2]],
    class_mask: u32,
    slice_bounds: Option<([f32; 3], [f32; 3])>,
    action: FenceAction,
) -> Result<FenceEditResult> {
    let (bounds, target_class) =
        validate_fence_inputs(points.len(), origin_world, polygon_xy, slice_bounds, action)?;
    let ox = origin_world.x;
    let oy = origin_world.y;
    let deltas: Vec<FenceDelta> = points
        .par_iter_mut()
        .enumerate()
        .filter_map(|(idx, pt)| {
            let old_cls = point_matches_fence(
                pt,
                ox,
                oy,
                bounds,
                polygon_xy,
                class_mask,
                slice_bounds,
                action,
                target_class,
            )?;
            let idx_u32 = u32::try_from(idx).ok()?;
            pt.set_classification(target_class);
            Some(FenceDelta::new(idx_u32, old_cls))
        })
        .collect();

    let affected_count = deltas.len();
    Ok(FenceEditResult {
        affected_count,
        deltas,
    })
}

/// Restore prior ASPRS classifications recorded in `deltas`.
/// Returns the number of valid indices restored.
pub fn restore_fence_deltas(points: &mut [CloudPointGpu], deltas: &[FenceDelta]) -> usize {
    let mut restored = 0usize;
    for &delta in deltas {
        if let Some(pt) = points.get_mut(delta.idx as usize) {
            pt.set_classification(delta.old_class);
            restored += 1;
        }
    }
    restored
}

/// Swap current ASPRS classifications at `deltas` with the stored values, returning the
/// inverse delta list so symmetric Undo/Redo uses exact per-point restoration in O(affected).
pub fn swap_fence_deltas(points: &mut [CloudPointGpu], deltas: &[FenceDelta]) -> Vec<FenceDelta> {
    let mut inverse = Vec::with_capacity(deltas.len());
    for &delta in deltas {
        if let Some(pt) = points.get_mut(delta.idx as usize) {
            let current_cls = pt.classification();
            pt.set_classification(delta.old_class);
            inverse.push(FenceDelta::new(delta.idx, current_cls));
        }
    }
    inverse
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Concave L-shape polygon:
    /// (0,0) -> (10,0) -> (10,4) -> (4,4) -> (4,10) -> (0,10)
    /// The upper-right notch (x > 4, y > 4) is OUTSIDE the polygon.
    fn l_shape_polygon() -> Vec<[f64; 2]> {
        vec![
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 4.0],
            [4.0, 4.0],
            [4.0, 10.0],
            [0.0, 10.0],
        ]
    }

    fn make_pt(x: f32, y: f32, z: f32, cls: u8) -> CloudPointGpu {
        CloudPointGpu::new([x, y, z], 0.5, [255, 255, 255, 255], cls)
    }

    #[test]
    fn concave_l_shape_ray_casting_distinguishes_arms_from_notch() {
        let poly = l_shape_polygon();
        // Bottom arm, vertical arm, and inner corner region.
        assert!(point_in_polygon_2d(2.0, 2.0, &poly));
        assert!(point_in_polygon_2d(8.0, 2.0, &poly));
        assert!(point_in_polygon_2d(2.0, 8.0, &poly));
        // Inside the concave notch -> strictly outside!
        assert!(!point_in_polygon_2d(6.0, 6.0, &poly));
        assert!(!point_in_polygon_2d(8.0, 8.0, &poly));
        // Far outside.
        assert!(!point_in_polygon_2d(-1.0, 2.0, &poly));
        assert!(!point_in_polygon_2d(12.0, 2.0, &poly));
        // Degenerate / non-finite.
        assert!(!point_in_polygon_2d(2.0, 2.0, &[[0.0, 0.0], [10.0, 0.0]]));
        assert!(!point_in_polygon_2d(f64::NAN, 2.0, &poly));
        assert!(!point_in_polygon_2d(2.0, f64::INFINITY, &poly));
    }

    #[test]
    fn reclassify_hide_and_undo_restore_exact_classes_with_state_plane_origin() {
        let origin = DVec3::new(2_450_000.0, 1_980_000.0, 650.0);
        let poly: Vec<[f64; 2]> = l_shape_polygon()
            .into_iter()
            .map(|[x, y]| [origin.x + x, origin.y + y])
            .collect();

        let original_classes = [1u8, 2, 5, 6, 11, 2];
        let mut pts = vec![
            make_pt(2.0, 2.0, 0.0, original_classes[0]), // inside lower-left
            make_pt(8.0, 2.0, 0.0, original_classes[1]), // inside right arm
            make_pt(2.0, 8.0, 0.0, original_classes[2]), // inside upper arm
            make_pt(7.0, 7.0, 0.0, original_classes[3]), // outside (notch!)
            make_pt(15.0, 5.0, 0.0, original_classes[4]), // outside (right)
            make_pt(1.5, 1.5, 0.0, original_classes[5]), // inside
        ];

        // 1. Reclassify inside -> Road (11)
        let res = apply_world_xy_fence(
            &mut pts,
            origin,
            &poly,
            u32::MAX,
            None,
            FenceAction::Reclassify(11),
        )
        .expect("reclassify ok");
        assert_eq!(res.affected_count, 4);
        assert_eq!(pts[0].classification(), 11);
        assert_eq!(pts[1].classification(), 11);
        assert_eq!(pts[2].classification(), 11);
        assert_eq!(pts[3].classification(), 6); // notch untouched
        assert_eq!(pts[4].classification(), 11); // already outside
        assert_eq!(pts[5].classification(), 11);

        // Exact undo via restore_fence_deltas
        let restored = restore_fence_deltas(&mut pts, &res.deltas);
        assert_eq!(restored, 4);
        for (i, &cls) in original_classes.iter().enumerate() {
            assert_eq!(pts[i].classification(), cls, "idx {i} mismatch after undo");
        }

        // 2. HideOutside -> Noise (7) leaves inside untouched and swaps for undo/redo
        let crop = apply_world_xy_fence(
            &mut pts,
            origin,
            &poly,
            u32::MAX,
            None,
            FenceAction::HideOutside,
        )
        .expect("hide outside ok");
        assert_eq!(crop.affected_count, 2);
        assert_eq!(pts[3].classification(), FENCE_NOISE_CLASS);
        assert_eq!(pts[4].classification(), FENCE_NOISE_CLASS);
        assert_eq!(pts[0].classification(), original_classes[0]);

        let redo_deltas = swap_fence_deltas(&mut pts, &crop.deltas);
        assert_eq!(pts[3].classification(), original_classes[3]);
        assert_eq!(pts[4].classification(), original_classes[4]);

        swap_fence_deltas(&mut pts, &redo_deltas);
        assert_eq!(pts[3].classification(), FENCE_NOISE_CLASS);
        assert_eq!(pts[4].classification(), FENCE_NOISE_CLASS);
    }

    #[test]
    fn hidden_class_mask_and_slice_bounds_remain_untouched() {
        let origin = DVec3::ZERO;
        let square = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let mut pts = vec![
            make_pt(5.0, 5.0, 1.0, 2), // visible ground, inside slice
            make_pt(5.0, 5.0, 1.0, 5), // hidden high veg (masked out)
            make_pt(5.0, 5.0, 9.0, 2), // visible ground, outside Z slice
            make_pt(5.0, 5.0, 1.0, 6), // visible building, inside slice
        ];

        // Hide class 5 and slice Z to [0.0, 5.0].
        let mask = !(1u32 << 5);
        let slice = Some(([0.0, 0.0, 0.0], [10.0, 10.0, 5.0]));
        let res = apply_world_xy_fence(
            &mut pts,
            origin,
            &square,
            mask,
            slice,
            FenceAction::Reclassify(11),
        )
        .expect("fence edit ok");

        assert_eq!(res.affected_count, 2);
        assert_eq!(pts[0].classification(), 11);
        assert_eq!(pts[1].classification(), 5); // hidden class untouched
        assert_eq!(pts[2].classification(), 2); // clipped Z untouched
        assert_eq!(pts[3].classification(), 11);
    }

    #[test]
    fn rejects_invalid_polygon_non_finite_coords_and_out_of_range_class() {
        let mut pts = vec![make_pt(1.0, 1.0, 0.0, 2)];
        let err_few = apply_world_xy_fence(
            &mut pts,
            DVec3::ZERO,
            &[[0.0, 0.0], [1.0, 0.0]],
            u32::MAX,
            None,
            FenceAction::Reclassify(2),
        )
        .unwrap_err();
        assert!(err_few.to_string().contains(ERR_FENCE_TOO_FEW_VERTICES));

        let err_nan = apply_world_xy_fence(
            &mut pts,
            DVec3::ZERO,
            &[[0.0, 0.0], [f64::NAN, 0.0], [0.0, 1.0]],
            u32::MAX,
            None,
            FenceAction::Reclassify(2),
        )
        .unwrap_err();
        assert!(err_nan.to_string().contains(ERR_FENCE_NON_FINITE));

        let err_cls = apply_world_xy_fence(
            &mut pts,
            DVec3::ZERO,
            &[[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]],
            u32::MAX,
            None,
            FenceAction::Reclassify(32),
        )
        .unwrap_err();
        assert!(err_cls.to_string().contains(ERR_FENCE_INVALID_CLASS));

        let too_many: Vec<[f64; 2]> = (0..=MAX_FENCE_VERTICES)
            .map(|i| [i as f64, (i % 2) as f64])
            .collect();
        let err_many = apply_world_xy_fence(
            &mut pts,
            DVec3::ZERO,
            &too_many,
            u32::MAX,
            None,
            FenceAction::HideInside,
        )
        .unwrap_err();
        assert!(err_many.to_string().contains(ERR_TOO_MANY_FENCE_VERTICES));
    }

    #[test]
    fn full_class_snapshot_count_apply_in_place_and_swap_roundtrip() {
        let poly = vec![[0.0, 0.0], [5.0, 0.0], [5.0, 5.0], [0.0, 5.0]];
        let original = [1u8, 2, 5, 6, 11];
        let mut pts = vec![
            make_pt(1.0, 1.0, 0.0, original[0]),
            make_pt(8.0, 8.0, 0.0, original[1]),
            make_pt(9.0, 1.0, 0.0, original[2]),
            make_pt(1.0, 9.0, 0.0, original[3]),
            make_pt(12.0, 12.0, 0.0, original[4]),
        ];

        let affected = count_world_xy_fence_affected(
            &pts,
            DVec3::ZERO,
            &poly,
            u32::MAX,
            None,
            FenceAction::HideOutside,
        )
        .expect("count ok");
        assert_eq!(affected, 4);

        let mut snap = capture_fence_class_snapshot(&pts);
        assert_eq!(snap, original.to_vec());

        let changed = apply_world_xy_fence_in_place(
            &mut pts,
            DVec3::ZERO,
            &poly,
            u32::MAX,
            None,
            FenceAction::HideOutside,
        )
        .expect("apply in place ok");
        assert_eq!(changed, 4);
        assert_eq!(pts[0].classification(), 1);
        for pt in &pts[1..] {
            assert_eq!(pt.classification(), FENCE_NOISE_CLASS);
        }

        // Undo swap restores exact original classes in place.
        assert_eq!(swap_fence_class_snapshot(&mut pts, &mut snap), 4);
        for (i, &cls) in original.iter().enumerate() {
            assert_eq!(pts[i].classification(), cls);
        }
        // Redo swap re-applies HideOutside.
        assert_eq!(swap_fence_class_snapshot(&mut pts, &mut snap), 4);
        assert_eq!(pts[0].classification(), 1);
        for pt in &pts[1..] {
            assert_eq!(pt.classification(), FENCE_NOISE_CLASS);
        }
    }

    #[test]
    fn skip_noop_deltas_when_points_already_match_target_class() {
        let square = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let mut pts = vec![make_pt(2.0, 2.0, 0.0, 7), make_pt(3.0, 3.0, 0.0, 2)];
        let res = apply_world_xy_fence(
            &mut pts,
            DVec3::ZERO,
            &square,
            u32::MAX,
            None,
            FenceAction::HideInside,
        )
        .expect("hide ok");
        assert_eq!(res.affected_count, 1);
        assert_eq!(res.deltas, vec![FenceDelta::new(1, 2)]);
    }

    #[test]
    fn fence_delta_is_compact_8_bytes() {
        assert_eq!(std::mem::size_of::<FenceDelta>(), 8);
        assert_eq!(
            std::mem::size_of::<FenceDelta>(),
            std::mem::size_of::<(usize, u8)>()
                / if std::mem::size_of::<usize>() == 8 {
                    2
                } else {
                    1
                }
        );
    }
}
