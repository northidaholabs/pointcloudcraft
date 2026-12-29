use crate::workspace::FeatureRef;
use glam::Vec3;

pub(crate) const POINT_ASSET_LAYERS: &[&str] = &["POLE", "SIGN", "SIGNAL"];
pub(crate) const QA_RECLASSIFY_LAYERS: &[&str] = &[
    "POLE",
    "SIGN",
    "SIGNAL",
    "CURB",
    "PAVEMENT_EDGE",
    "MARKING",
    "CENTERLINE",
    "BREAKLINE",
];
pub(crate) const NUDGE_STEPS_M: &[f32] = &[0.05, 0.10, 0.25];
pub(crate) const VERTEX_HANDLE_HIT_PX: f32 = 10.0;
pub(crate) const ALL_FEATURES_ACTION_BAR_RESERVE: f32 = 40.0;
pub(crate) const ALL_FEATURES_POLYLINE_EDIT_RESERVE: f32 = 76.0;
pub(crate) const ALL_FEATURES_POINT_EDIT_RESERVE: f32 = 116.0;
pub(crate) const ALL_FEATURES_MIN_LIST_H: f32 = 56.0;

/// Compute `(list_scroll_h, optional_edit_scroll_h)` for the All Features tab.
/// When space allows, returns `(remaining_list_h, None)` so inline edit controls
/// and Verify/Reject stay visible without scrolling. In compact viewports, splits
/// the body height so both list and edit block scroll while Verify/Reject stays pinned.
pub(crate) fn all_features_layout_heights(
    available_height: f32,
    selected: Option<FeatureRef>,
) -> (f32, Option<f32>) {
    let body_h = (available_height - ALL_FEATURES_ACTION_BAR_RESERVE).max(0.0);
    let edit_reserve = match selected {
        Some(FeatureRef::OverlayPoint(_) | FeatureRef::AddedPoint(_)) => {
            ALL_FEATURES_POINT_EDIT_RESERVE
        }
        Some(FeatureRef::OverlayPolyline(_) | FeatureRef::DraftedPolyline(_)) => {
            ALL_FEATURES_POLYLINE_EDIT_RESERVE
        }
        None => 0.0,
    };
    if edit_reserve == 0.0 {
        return (body_h, None);
    }
    if body_h >= edit_reserve + ALL_FEATURES_MIN_LIST_H {
        return (body_h - edit_reserve, None);
    }
    let list_h = (body_h * 0.45).min(body_h);
    let edit_h = (body_h - list_h).max(0.0);
    (list_h, Some(edit_h))
}

pub(crate) const QA_FLAGS_VERIFY_ROW_RESERVE: f32 = 40.0;
pub(crate) const QA_FLAGS_ACTION_ROWS_RESERVE: f32 = 82.0;
pub(crate) const QA_FLAGS_MODIFY_CARD_RESERVE: f32 = 160.0;
pub(crate) const QA_FLAGS_MIN_LIST_H: f32 = 52.0;

/// Compute `(list_scroll_h, optional_modify_scroll_h)` for the QA Flags tab.
/// Keeps Verify/Reject and the inline Modify/Drag Vtx row visible even in compact viewports.
pub(crate) fn qa_flags_layout_heights(
    available_height: f32,
    has_modify_bar: bool,
    modify_open: bool,
) -> (f32, Option<f32>) {
    let actions_reserve = if has_modify_bar {
        QA_FLAGS_ACTION_ROWS_RESERVE
    } else {
        QA_FLAGS_VERIFY_ROW_RESERVE
    };
    let body_h = (available_height - actions_reserve).max(0.0);
    if !has_modify_bar || !modify_open {
        return (body_h, None);
    }
    if body_h >= QA_FLAGS_MODIFY_CARD_RESERVE + QA_FLAGS_MIN_LIST_H {
        return (body_h - QA_FLAGS_MODIFY_CARD_RESERVE, None);
    }
    let list_h = (body_h * 0.40).min(QA_FLAGS_MIN_LIST_H);
    let modify_h = (body_h - list_h - 6.0).max(0.0);
    (list_h, Some(modify_h))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MovePickTarget {
    QaFlag(usize),
    OverlayPoint(usize),
    AddedPoint(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VertexDragTarget {
    QaFlag(usize),
    OverlayPolyline(usize),
    DraftedPolyline(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ActiveVertexDrag {
    pub(crate) target: VertexDragTarget,
    pub(crate) vertex_idx: usize,
    pub(crate) undo_pushed: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct InlineEditState {
    pub(crate) modify_open: bool,
    pub(crate) pick_move_target: Option<MovePickTarget>,
    pub(crate) vertex_drag_mode: bool,
    pub(crate) dragging_vertex: Option<ActiveVertexDrag>,
    pub(crate) nudge_step_m: f32,
}

impl Default for InlineEditState {
    fn default() -> Self {
        Self {
            modify_open: false,
            pick_move_target: None,
            vertex_drag_mode: false,
            dragging_vertex: None,
            nudge_step_m: 0.10,
        }
    }
}

impl InlineEditState {
    pub(crate) fn clear_active_tools(&mut self) -> bool {
        let had = self.pick_move_target.is_some()
            || self.vertex_drag_mode
            || self.dragging_vertex.is_some();
        self.pick_move_target = None;
        self.vertex_drag_mode = false;
        self.dragging_vertex = None;
        had
    }
}

/// Find the closest projected vertex handle within `hit_radius_px` of `cursor_px`.
pub(crate) fn pick_editable_vertex_handle(
    cursor_px: [f32; 2],
    handles_px: &[[f32; 2]],
    hit_radius_px: f32,
) -> Option<usize> {
    let r = hit_radius_px.max(1.0);
    let r2 = r * r;
    let mut best: Option<(usize, f32)> = None;
    for (idx, h) in handles_px.iter().enumerate() {
        let dx = cursor_px[0] - h[0];
        let dy = cursor_px[1] - h[1];
        let d2 = dx * dx + dy * dy;
        if d2 <= r2 && best.is_none_or(|(_, bd)| d2 < bd) {
            best = Some((idx, d2));
        }
    }
    best.map(|(i, _)| i)
}

/// Intersect a ray `(ray_origin, ray_dir)` with the camera-facing plane passing through `anchor`
/// (normal = `plane_normal`). Rejects parallel, behind-camera (`t <= 0.0`), and non-finite hits.
pub(crate) fn project_drag_onto_plane(
    ray_origin: [f32; 3],
    ray_dir: [f32; 3],
    anchor: [f32; 3],
    plane_normal: [f32; 3],
) -> Option<[f32; 3]> {
    let o = Vec3::from_array(ray_origin);
    let d = Vec3::from_array(ray_dir).normalize_or_zero();
    let a = Vec3::from_array(anchor);
    let n = Vec3::from_array(plane_normal).normalize_or_zero();
    if d.length_squared() < 1e-8 || n.length_squared() < 1e-8 {
        return None;
    }
    let denom = d.dot(n);
    if denom.abs() < 1e-3 {
        return None;
    }
    let t = (a - o).dot(n) / denom;
    if !t.is_finite() || t <= 0.0 || t > 100_000.0 {
        return None;
    }
    let hit = o + d * t;
    hit.is_finite().then_some(hit.to_array())
}
