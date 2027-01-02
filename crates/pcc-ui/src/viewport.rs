use crate::profile::fallback_half_width_for_bounds;
use crate::workspace::QaStatusFilter;
use eframe::egui;
use pcc_core::{
    feature_id_for_point, feature_id_for_polyline, CloudPointGpu, DxfDocument, DxfPoint3d,
    DxfPolyline3d, FeatureReviewStatus, PointCloud, PointMeasurement, QaQueue, QaStatus,
    SectionAlignment,
};
use pcc_render::{
    build_dxf_overlay_lines, build_ground_grid, build_slice_box_lines, push_segment_lines,
    ColorMode, LineVertexGpu, PointCloudRenderer, RenderParams, SliceBox,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub(crate) type PendingScalarAux = (Arc<Vec<u32>>, Option<Arc<pcc_core::SpatialIndex>>);

pub(crate) struct ViewportCallback {
    pub(crate) params: RenderParams,
    pub(crate) pending_upload: Option<Arc<Vec<CloudPointGpu>>>,
    pub(crate) pending_spatial_upload:
        Option<(Arc<Vec<CloudPointGpu>>, Arc<pcc_core::SpatialIndex>)>,
    pub(crate) clear_copc: bool,
    pub(crate) pending_copc_evicts: Vec<u64>,
    pub(crate) pending_copc_upserts: Vec<(u64, Vec<CloudPointGpu>, f32)>,
    pub(crate) clear_gpu_points: bool,
    pub(crate) pending_chunks: Vec<Vec<CloudPointGpu>>,
    pub(crate) pending_lod_rebuild: Option<Arc<Vec<CloudPointGpu>>>,
    pub(crate) pending_scalar_aux: Option<PendingScalarAux>,
    pub(crate) clear_scalar_aux: bool,
    pub(crate) pending_lines: Option<Arc<[LineVertexGpu]>>,
    pub(crate) frame_reuse: bool,
}

impl egui_wgpu::CallbackTrait for ViewportCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(renderer) = callback_resources.get_mut::<PointCloudRenderer>() {
            if self.clear_gpu_points {
                renderer.clear_points();
            }
            if let Some(points) = &self.pending_upload {
                renderer.upload_points(device, points);
            }
            if self.clear_copc {
                renderer.clear_copc_chunks();
            }
            for ev in &self.pending_copc_evicts {
                renderer.evict_copc_chunk(*ev);
            }
            for (k, pts, sp) in &self.pending_copc_upserts {
                renderer.upsert_copc_chunk(device, *k, pts, *sp);
            }
            if let Some((points, index)) = &self.pending_spatial_upload {
                renderer.upload_spatial_quantized_chunks(device, points, index);
            }
            for chunk in &self.pending_chunks {
                renderer.append_point_chunk(device, chunk);
            }
            if let Some(lod_src) = &self.pending_lod_rebuild {
                renderer.rebuild_lod_vbo(device, lod_src);
            }
            if self.clear_scalar_aux {
                renderer.clear_scalar_aux(device);
            } else if let Some((aux, spatial_idx)) = &self.pending_scalar_aux {
                if let Err(err) = renderer.set_scalar_aux(device, aux, spatial_idx.as_deref()) {
                    eprintln!("pcc: set_scalar_aux failed: {err}");
                }
            }
            if let Some(lines) = &self.pending_lines {
                renderer.upload_lines(device, lines);
            }
            renderer.set_frame_reuse(self.frame_reuse);
            renderer.render_offscreen(device, queue, egui_encoder, &self.params);
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        if let Some(renderer) = callback_resources.get::<PointCloudRenderer>() {
            renderer.blit(render_pass);
        }
    }
}

pub(crate) const INTERACTIVE_REFINE_DELAY: Duration = Duration::from_millis(160);

pub(crate) fn is_interactive_lod_active(last_interaction: Option<Instant>, now: Instant) -> bool {
    last_interaction.is_some_and(|t| now.saturating_duration_since(t) < INTERACTIVE_REFINE_DELAY)
}

/// Compute effective offscreen render scale (`pixels_per_point`).
/// When `drag_res_scale` is enabled on HiDPI displays (`ppp > 1.0`), temporarily renders at
/// logical `1.0x` during active camera drag and snaps back to full `ppp` once idle.
pub(crate) fn effective_render_ppp(ppp: f32, drag_res_scale: bool, is_dragging: bool) -> f32 {
    if drag_res_scale && is_dragging && ppp > 1.0 {
        1.0
    } else {
        ppp.max(1.0)
    }
}

/// Compute effective logical point size in pixels.
/// When `auto_enabled` is true, projects the cloud's estimated world-space point spacing
/// (`sqrt(footprint_area / point_count)`) at `cam_distance` so dense 200 m+ corridors stay
/// crisp at close-up pole inspection while sparse scans smoothly close gaps on zoom-in.
pub(crate) fn effective_point_size(
    base_px: f32,
    auto_enabled: bool,
    cam_distance: f32,
    cloud_min: [f32; 3],
    cloud_max: [f32; 3],
    point_count: usize,
) -> f32 {
    if !auto_enabled {
        return base_px;
    }
    let dx = (cloud_max[0] - cloud_min[0]).abs().max(1.0);
    let dy = (cloud_max[1] - cloud_min[1]).abs().max(1.0);
    let area = (dx * dy).max(1.0);
    let n = (point_count as f32).max(1.0);
    let spacing_m = (area / n).sqrt().clamp(0.02, 1.5);
    let dist = cam_distance.max(0.5);
    let proj_px = (spacing_m / dist) * 965.0;
    let user_scale = (base_px / 2.6).clamp(0.35, 3.2);
    (proj_px * user_scale).clamp(1.4, 14.0)
}

/// Pick the zero-friction default lens for a newly loaded cloud so colorized scans
/// immediately show true RGB, classified LiDAR without RGB shows ASPRS classes, and
/// raw unclassified LiDAR shows a readable elevation ramp instead of flat gray.
pub(crate) fn default_color_mode_for_cloud(cloud: &PointCloud) -> ColorMode {
    if cloud.has_rgb {
        ColorMode::Rgb
    } else if cloud.has_classifications {
        ColorMode::AsprsClass
    } else {
        ColorMode::Elevation
    }
}

/// Build the 12 cyan wireframe edges of an arbitrary-bearing section slice box,
/// plus a centerline segment across the bottom plane to show bearing orientation.
pub(crate) fn build_oriented_section_lines(
    align: &SectionAlignment,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
) -> Vec<LineVertexGpu> {
    let fallback_hw = fallback_half_width_for_bounds(align, bounds_min, bounds_max);
    let corners = align.oriented_slice_corners(bounds_min[2], bounds_max[2], fallback_hw);
    let cyan = [0.22, 0.78, 0.98, 0.92];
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
    let mut out = Vec::with_capacity(26);
    for (a, b) in edges {
        out.push(LineVertexGpu {
            pos: corners[a],
            color: cyan,
        });
        out.push(LineVertexGpu {
            pos: corners[b],
            color: cyan,
        });
    }
    let mid_left = [
        (corners[0][0] + corners[1][0]) * 0.5,
        (corners[0][1] + corners[1][1]) * 0.5,
        bounds_min[2],
    ];
    let mid_right = [
        (corners[2][0] + corners[3][0]) * 0.5,
        (corners[2][1] + corners[3][1]) * 0.5,
        bounds_min[2],
    ];
    push_segment_lines(&mut out, mid_left, mid_right, [0.45, 0.95, 1.0, 1.0], false);
    out
}

/// Build 3D overlay line segments: optional ground reference grid + imported DXF overlay +
/// manually drafted 3D polylines + active draft/measurement rubber-band lines +
/// DXF baseline/accepted vectors + pending/rejected QA polylines (dashed for `SUGGEST_*`) + cyan slice box.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_scene_lines(
    cloud: &PointCloud,
    qa: &QaQueue,
    slice: &SliceBox,
    overlay_dxf: Option<&DxfDocument>,
    hidden_layers: &BTreeSet<String>,
    show_grid: bool,
    drafted_polylines: &[DxfPolyline3d],
    added_points: &[DxfPoint3d],
    feature_reviews: &BTreeMap<String, FeatureReviewStatus>,
    status_filter: QaStatusFilter,
    draft_active: &[[f64; 3]],
    draft_closed: bool,
    measure_points: &[PointMeasurement],
    active_feature_id: Option<&str>,
    section_alignment: Option<&SectionAlignment>,
) -> Arc<[LineVertexGpu]> {
    let mut lines = if show_grid {
        build_ground_grid(cloud.bounds.min_local, cloud.bounds.max_local)
    } else {
        Vec::new()
    };

    let show_rejected = status_filter == QaStatusFilter::Rejected;
    let keep_id = |id: &str, default_status: FeatureReviewStatus| -> bool {
        let st = feature_reviews.get(id).copied().unwrap_or(default_status);
        st != FeatureReviewStatus::Rejected || show_rejected
    };

    if let Some(ov) = overlay_dxf {
        let filtered = DxfDocument {
            polylines: ov
                .polylines
                .iter()
                .filter(|pl| {
                    !hidden_layers.contains(&pl.layer)
                        && keep_id(
                            &feature_id_for_polyline(&pl.layer, &pl.vertices),
                            FeatureReviewStatus::Unreviewed,
                        )
                })
                .cloned()
                .collect(),
            points: ov
                .points
                .iter()
                .filter(|pt| {
                    !hidden_layers.contains(&pt.layer)
                        && keep_id(
                            &feature_id_for_point(&pt.layer, pt.pos),
                            FeatureReviewStatus::Unreviewed,
                        )
                })
                .cloned()
                .collect(),
            header_comment: None,
        };
        lines.extend(build_dxf_overlay_lines(&filtered, cloud.origin_world));
        if let Some(active_id) = active_feature_id {
            let o = cloud.origin_world;
            let hi = [0.20, 0.96, 1.0, 1.0];
            for pl in &filtered.polylines {
                if feature_id_for_polyline(&pl.layer, &pl.vertices) == active_id {
                    for seg in pl.vertices.windows(2) {
                        let a = [
                            (seg[0][0] - o.x) as f32,
                            (seg[0][1] - o.y) as f32,
                            (seg[0][2] - o.z) as f32 + 0.08,
                        ];
                        let b = [
                            (seg[1][0] - o.x) as f32,
                            (seg[1][1] - o.y) as f32,
                            (seg[1][2] - o.z) as f32 + 0.08,
                        ];
                        push_segment_lines(&mut lines, a, b, hi, false);
                    }
                    if pl.closed && pl.vertices.len() >= 3 {
                        let last = pl.vertices[pl.vertices.len() - 1];
                        let first = pl.vertices[0];
                        push_segment_lines(
                            &mut lines,
                            [
                                (last[0] - o.x) as f32,
                                (last[1] - o.y) as f32,
                                (last[2] - o.z) as f32 + 0.08,
                            ],
                            [
                                (first[0] - o.x) as f32,
                                (first[1] - o.y) as f32,
                                (first[2] - o.z) as f32 + 0.08,
                            ],
                            hi,
                            false,
                        );
                    }
                }
            }
        }
    }

    if !drafted_polylines.is_empty() || !added_points.is_empty() {
        let draft_doc = DxfDocument {
            polylines: drafted_polylines
                .iter()
                .filter(|pl| {
                    !hidden_layers.contains(&pl.layer)
                        && keep_id(
                            &feature_id_for_polyline(&pl.layer, &pl.vertices),
                            FeatureReviewStatus::Verified,
                        )
                })
                .cloned()
                .collect(),
            points: added_points
                .iter()
                .filter(|pt| {
                    !hidden_layers.contains(&pt.layer)
                        && keep_id(
                            &feature_id_for_point(&pt.layer, pt.pos),
                            FeatureReviewStatus::Verified,
                        )
                })
                .cloned()
                .collect(),
            header_comment: None,
        };
        lines.extend(build_dxf_overlay_lines(&draft_doc, cloud.origin_world));
        if let Some(active_id) = active_feature_id {
            let o = cloud.origin_world;
            let hi = [0.20, 0.96, 1.0, 1.0];
            for pl in &draft_doc.polylines {
                if feature_id_for_polyline(&pl.layer, &pl.vertices) == active_id {
                    for seg in pl.vertices.windows(2) {
                        let a = [
                            (seg[0][0] - o.x) as f32,
                            (seg[0][1] - o.y) as f32,
                            (seg[0][2] - o.z) as f32 + 0.08,
                        ];
                        let b = [
                            (seg[1][0] - o.x) as f32,
                            (seg[1][1] - o.y) as f32,
                            (seg[1][2] - o.z) as f32 + 0.08,
                        ];
                        push_segment_lines(&mut lines, a, b, hi, false);
                    }
                    if pl.closed && pl.vertices.len() >= 3 {
                        let last = pl.vertices[pl.vertices.len() - 1];
                        let first = pl.vertices[0];
                        push_segment_lines(
                            &mut lines,
                            [
                                (last[0] - o.x) as f32,
                                (last[1] - o.y) as f32,
                                (last[2] - o.z) as f32 + 0.08,
                            ],
                            [
                                (first[0] - o.x) as f32,
                                (first[1] - o.y) as f32,
                                (first[2] - o.z) as f32 + 0.08,
                            ],
                            hi,
                            false,
                        );
                    }
                }
            }
        }
    }

    if draft_active.len() >= 2 {
        let o = cloud.origin_world;
        for seg in draft_active.windows(2) {
            let a = [
                (seg[0][0] - o.x) as f32,
                (seg[0][1] - o.y) as f32,
                (seg[0][2] - o.z) as f32 + 0.05,
            ];
            let b = [
                (seg[1][0] - o.x) as f32,
                (seg[1][1] - o.y) as f32,
                (seg[1][2] - o.z) as f32 + 0.05,
            ];
            push_segment_lines(&mut lines, a, b, [0.18, 0.92, 0.98, 1.0], false);
        }
        if draft_closed && draft_active.len() >= 3 {
            if let (Some(last), Some(first)) = (draft_active.last(), draft_active.first()) {
                let a = [
                    (last[0] - o.x) as f32,
                    (last[1] - o.y) as f32,
                    (last[2] - o.z) as f32 + 0.05,
                ];
                let b = [
                    (first[0] - o.x) as f32,
                    (first[1] - o.y) as f32,
                    (first[2] - o.z) as f32 + 0.05,
                ];
                push_segment_lines(&mut lines, a, b, [0.18, 0.92, 0.98, 1.0], true);
            }
        }
    }

    if !measure_points.is_empty() {
        let amber = [1.0, 0.88, 0.18, 1.0];
        let tick = 0.08f32;
        for mp in measure_points {
            let p = [mp.local_xyz[0], mp.local_xyz[1], mp.local_xyz[2] + 0.05];
            push_segment_lines(
                &mut lines,
                [p[0] - tick, p[1], p[2]],
                [p[0] + tick, p[1], p[2]],
                amber,
                false,
            );
            push_segment_lines(
                &mut lines,
                [p[0], p[1] - tick, p[2]],
                [p[0], p[1] + tick, p[2]],
                amber,
                false,
            );
            push_segment_lines(
                &mut lines,
                [p[0], p[1], p[2] - tick],
                [p[0], p[1], p[2] + tick],
                amber,
                false,
            );
        }
        if measure_points.len() >= 2 {
            for seg in measure_points.windows(2) {
                let a = [
                    seg[0].local_xyz[0],
                    seg[0].local_xyz[1],
                    seg[0].local_xyz[2] + 0.05,
                ];
                let b = [
                    seg[1].local_xyz[0],
                    seg[1].local_xyz[1],
                    seg[1].local_xyz[2] + 0.05,
                ];
                push_segment_lines(&mut lines, a, b, amber, false);
            }
        }
    }

    if let Ok(doc) = DxfDocument::from_cloud_and_qa(cloud, qa) {
        if hidden_layers.is_empty() {
            lines.extend(build_dxf_overlay_lines(&doc, cloud.origin_world));
        } else {
            let filtered = DxfDocument {
                polylines: doc
                    .polylines
                    .into_iter()
                    .filter(|pl| !hidden_layers.contains(&pl.layer))
                    .collect(),
                points: doc
                    .points
                    .into_iter()
                    .filter(|pt| !hidden_layers.contains(&pt.layer))
                    .collect(),
                header_comment: None,
            };
            lines.extend(build_dxf_overlay_lines(&filtered, cloud.origin_world));
        }
    }

    // Draw pending & rejected QA polylines directly over the cloud (accepted ones are in `doc`).
    for flag in &qa.flags {
        if flag.polyline_local.len() < 2
            || flag.status == QaStatus::Accepted
            || hidden_layers.contains(&flag.layer)
        {
            continue;
        }
        let dashed = flag.layer.starts_with("SUGGEST_");
        let col = match flag.status {
            QaStatus::Pending => [0.96, 0.70, 0.16, 1.0],
            QaStatus::Rejected => [0.92, 0.34, 0.34, 0.55],
            QaStatus::Accepted => unreachable!(),
        };
        for seg in flag.polyline_local.windows(2) {
            push_segment_lines(
                &mut lines,
                [seg[0][0], seg[0][1], seg[0][2] + 0.04],
                [seg[1][0], seg[1][1], seg[1][2] + 0.04],
                col,
                dashed,
            );
        }
    }

    lines.extend(build_slice_box_lines(slice));
    if let Some(align) = section_alignment {
        lines.extend(build_oriented_section_lines(
            align,
            cloud.bounds.min_local,
            cloud.bounds.max_local,
        ));
    }
    Arc::from(lines)
}

/// Append a 3D preview overlay for the active `Fence (X)` 2D world-XY polygon.
pub(crate) fn build_scene_lines_with_fence(
    lines_base: Arc<[LineVertexGpu]>,
    fence_polygon_xy: &[[f64; 2]],
    preview_z_local: f32,
    origin_world: glam::DVec3,
) -> Arc<[LineVertexGpu]> {
    if fence_polygon_xy.is_empty() {
        return lines_base;
    }
    let mut lines = lines_base.to_vec();
    let col = [1.0, 0.56, 0.14, 1.0];
    let tick = 0.25f32;
    let to_local = |xy: [f64; 2]| -> [f32; 3] {
        [
            (xy[0] - origin_world.x) as f32,
            (xy[1] - origin_world.y) as f32,
            preview_z_local,
        ]
    };
    for &xy in fence_polygon_xy {
        let p = to_local(xy);
        push_segment_lines(
            &mut lines,
            [p[0] - tick, p[1], p[2]],
            [p[0] + tick, p[1], p[2]],
            col,
            false,
        );
        push_segment_lines(
            &mut lines,
            [p[0], p[1] - tick, p[2]],
            [p[0], p[1] + tick, p[2]],
            col,
            false,
        );
    }
    for seg in fence_polygon_xy.windows(2) {
        push_segment_lines(&mut lines, to_local(seg[0]), to_local(seg[1]), col, false);
    }
    if fence_polygon_xy.len() >= 3 {
        let first = to_local(fence_polygon_xy[0]);
        let last = to_local(fence_polygon_xy[fence_polygon_xy.len() - 1]);
        push_segment_lines(&mut lines, last, first, col, true);
    }
    Arc::from(lines)
}

/// Append 3D bare-earth contour overlay segments (`CONTOUR_MAJOR` gold, `CONTOUR_MINOR` teal)
/// onto an existing line buffer without mutating the base `build_scene_lines` signature.
pub(crate) fn append_contour_overlay_lines(
    base: Arc<[LineVertexGpu]>,
    cloud: &PointCloud,
    surface: Option<&pcc_core::BareEarthSurface>,
    show_overlay: bool,
) -> Arc<[LineVertexGpu]> {
    let Some(surface) = surface.filter(|_| show_overlay) else {
        return base;
    };
    let contours = &surface.contours;
    if contours.is_empty() {
        return base;
    }
    let mut lines = base.to_vec();
    let o = cloud.origin_world;
    for pl in contours {
        if pl.vertices.len() < 2 {
            continue;
        }
        let col = if pl.layer == pcc_core::CONTOUR_LAYER_MAJOR {
            [0.98, 0.72, 0.16, 1.0]
        } else {
            [0.22, 0.76, 0.84, 0.85]
        };
        let to_local = |v: [f64; 3]| -> [f32; 3] {
            [
                (v[0] - o.x) as f32,
                (v[1] - o.y) as f32,
                (v[2] - o.z) as f32 + 0.03,
            ]
        };
        for seg in pl.vertices.windows(2) {
            push_segment_lines(&mut lines, to_local(seg[0]), to_local(seg[1]), col, false);
        }
        if pl.closed && pl.vertices.len() >= 3 {
            push_segment_lines(
                &mut lines,
                to_local(pl.vertices[pl.vertices.len() - 1]),
                to_local(pl.vertices[0]),
                col,
                false,
            );
        }
    }
    Arc::from(lines)
}

pub(crate) fn compute_class_counts(points: &[CloudPointGpu]) -> [usize; 32] {
    let mut counts = [0usize; 32];
    for p in points {
        counts[p.classification().min(31) as usize] += 1;
    }
    counts
}

pub(crate) fn asprs_class_name(code: u8) -> &'static str {
    match code {
        0 => "Never Classified",
        1 => "Unclassified",
        2 => "Ground",
        3 => "Low Veg",
        4 => "Med Veg",
        5 => "High Veg",
        6 => "Building",
        7 => "Low Point / Noise",
        9 => "Water",
        10 => "Rail",
        11 => "Road",
        13 => "Wire Guard",
        14 => "Wire Conductor",
        15 => "Pole / Tower",
        17 => "Bridge Deck",
        18 => "High Noise",
        _ => "Class",
    }
}

pub(crate) fn color_mode_available(
    mode: ColorMode,
    has_rgb: bool,
    has_classifications: bool,
) -> bool {
    match mode {
        ColorMode::Rgb => has_rgb,
        ColorMode::AsprsClass => has_classifications,
        ColorMode::Intensity | ColorMode::Elevation => true,
        // Use `color_mode_available_for_cloud` when checking whether scalar fields are attached.
        ColorMode::ScalarField => false,
    }
}

pub(crate) fn color_mode_available_for_cloud(mode: ColorMode, cloud: &PointCloud) -> bool {
    match mode {
        ColorMode::ScalarField => !cloud.scalar_fields.is_empty(),
        other => color_mode_available(other, cloud.has_rgb, cloud.has_classifications),
    }
}

pub(crate) fn format_grouped_count(n: usize) -> String {
    let digits = n.to_string();
    let len = digits.len();
    let mut out = String::with_capacity(len + len / 3);
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (len - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

pub(crate) fn format_compact_count(n: usize) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        format!("{}", n)
    }
}

pub(crate) fn clean_units(units: &str) -> Option<&str> {
    let trimmed = units.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("unknown") {
        None
    } else {
        Some(trimmed)
    }
}

fn crs_label_has_unit_suffix(crs_label: &str, unit: &str) -> bool {
    let label = crs_label.trim().to_ascii_lowercase();
    let unit = unit.trim().to_ascii_lowercase();
    if label.is_empty() || unit.is_empty() {
        return false;
    }
    label.ends_with(&format!("({unit})"))
}

pub(crate) fn format_top_bar_cloud_badge(
    point_count: usize,
    crs_label: &str,
    crs_units: &str,
) -> String {
    let label = crs_label.trim();
    match clean_units(crs_units) {
        Some(u) if !crs_label_has_unit_suffix(label, u) => format!(
            "{} pts · {} {}",
            format_compact_count(point_count),
            label,
            u
        ),
        _ => format!("{} pts · {}", format_compact_count(point_count), label),
    }
}

pub(crate) fn cloud_is_unclassified_only(counts: &[usize; 32]) -> bool {
    let total: usize = counts.iter().sum();
    if total == 0 {
        return false;
    }
    counts[2..].iter().all(|&c| c == 0)
}

pub(crate) fn visible_points_for_mask(counts: &[usize; 32], mask: u32) -> usize {
    counts
        .iter()
        .enumerate()
        .filter(|(c, _)| (mask & (1u32 << (*c as u32))) != 0)
        .map(|(_, &n)| n)
        .sum()
}

pub(crate) fn toggle_class_bits(mask: u32, bits: u32) -> u32 {
    if (mask & bits) != 0 {
        mask & !bits
    } else {
        mask | bits
    }
}

pub(crate) fn solo_class_bits(mask: u32, bits: u32) -> u32 {
    if mask == bits {
        u32::MAX
    } else {
        bits
    }
}

pub(crate) const DRAFT_LAYERS: &[&str] =
    &["CURB", "EDGE_OF_PAVEMENT", "CENTERLINE", "FENCE", "UTILITY"];

pub(crate) const DROP_POINT_LAYERS: &[&str] = &["POLE", "SIGN", "UTILITY"];

/// Color-code 3D check-shot pins by vertical residual magnitude relative to `tolerance`:
/// emerald (`|dz| <= tol`), amber (`<= 2*tol`), rose (`> 2*tol`), muted (no match).
pub(crate) fn gcp_pin_color(dz: Option<f64>, tolerance: f64) -> egui::Color32 {
    let Some(d) = dz else {
        return crate::theme::TEXT_MUTED;
    };
    let ad = d.abs();
    let tol = if tolerance.is_finite() && tolerance > 0.0 {
        tolerance
    } else {
        pcc_core::DEFAULT_GCP_TOLERANCE
    };
    if !ad.is_finite() {
        crate::theme::TEXT_MUTED
    } else if ad <= tol {
        crate::theme::ACCENT_EMERALD
    } else if ad <= tol * 2.0 {
        crate::theme::ACCENT_AMBER
    } else {
        crate::theme::ACCENT_ROSE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_point_size_scales_with_zoom_and_respects_toggle() {
        let min = [-40.0, -13.5, 0.0];
        let max = [40.0, 13.5, 7.5];
        let far = effective_point_size(2.6, true, 120.0, min, max, 135_000);
        let mid = effective_point_size(2.6, true, 40.0, min, max, 135_000);
        let near = effective_point_size(2.6, true, 12.0, min, max, 135_000);
        assert!(far < mid && mid < near);
        assert!(far >= 1.4 && near <= 14.0);

        // Dense 200m Boreas mobile-LiDAR corridor (19.65M pts) at 12 m pole inspection must stay
        // crisp (< 5.0 px), NOT blow up into 15+ px polka-dot blobs!
        let boreas_close = effective_point_size(
            2.6,
            true,
            12.0,
            [-155.0, -36.5, -0.5],
            [48.4, 169.6, 16.1],
            19_653_820,
        );
        assert!(
            (2.0..=5.0).contains(&boreas_close),
            "dense 200m corridor at 12 m should stay crisp, got {}",
            boreas_close
        );

        // Disabled auto mode returns the exact manual slider value.
        assert_eq!(
            effective_point_size(3.5, false, 12.0, min, max, 135_000),
            3.5
        );
        assert_eq!(
            effective_point_size(3.5, false, 200.0, min, max, 135_000),
            3.5
        );
    }

    #[test]
    fn interactive_lod_activates_during_drag_and_refines_after_delay() {
        let t0 = Instant::now();
        assert!(!is_interactive_lod_active(None, t0));
        assert!(is_interactive_lod_active(
            Some(t0),
            t0 + Duration::from_millis(50)
        ));
        assert!(!is_interactive_lod_active(
            Some(t0),
            t0 + INTERACTIVE_REFINE_DELAY + Duration::from_millis(1)
        ));

        assert_eq!(effective_render_ppp(2.0, true, true), 1.0);
        assert_eq!(effective_render_ppp(2.0, true, false), 2.0);
        assert_eq!(effective_render_ppp(2.0, false, true), 2.0);
        assert_eq!(effective_render_ppp(1.0, true, true), 1.0);
    }

    #[test]
    fn class_counts_detect_unclassified_scans_and_zero_visible_state() {
        let mut counts = [0usize; 32];
        counts[1] = 80_470_659;
        assert!(cloud_is_unclassified_only(&counts));
        assert_eq!(format_compact_count(80_470_659), "80.5M");
        assert_eq!(format_compact_count(42_100), "42.1k");
        assert_eq!(format_compact_count(512), "512");
        assert_eq!(visible_points_for_mask(&counts, u32::MAX), 80_470_659);
        assert_eq!(visible_points_for_mask(&counts, 1u32 << 2), 0);

        counts[2] = 1_000;
        assert!(!cloud_is_unclassified_only(&counts));
        assert_eq!(visible_points_for_mask(&counts, 1u32 << 2), 1_000);
    }

    #[test]
    fn asprs_legend_toggle_and_solo_mask_transitions() {
        let ground = 1u32 << 2;
        let low_med_veg = (1u32 << 3) | (1u32 << 4);
        let mask = toggle_class_bits(u32::MAX, ground);
        assert_eq!(mask & ground, 0);
        assert_eq!(toggle_class_bits(mask, ground), u32::MAX);

        let no_veg = toggle_class_bits(u32::MAX, low_med_veg);
        assert_eq!(no_veg & low_med_veg, 0);
        assert_eq!(toggle_class_bits(no_veg, low_med_veg), u32::MAX);

        let solo_g = solo_class_bits(u32::MAX, ground);
        assert_eq!(solo_g, ground);
        assert_eq!(solo_class_bits(solo_g, ground), u32::MAX);
    }

    #[test]
    fn top_bar_cloud_badge_omits_unknown_and_empty_units() {
        assert_eq!(
            format_top_bar_cloud_badge(1_200_000, "Local / Unknown CRS", "unknown"),
            "1.2M pts · Local / Unknown CRS"
        );
        assert_eq!(
            format_top_bar_cloud_badge(500, "Local / Unknown CRS", "Unknown"),
            "500 pts · Local / Unknown CRS"
        );
        assert_eq!(
            format_top_bar_cloud_badge(500, "Local / Unknown CRS", ""),
            "500 pts · Local / Unknown CRS"
        );
        assert_eq!(
            format_top_bar_cloud_badge(500, "EPSG:2243", "unknown"),
            "500 pts · EPSG:2243"
        );
        assert_eq!(
            format_top_bar_cloud_badge(135_000, "Local Metric (Demo Corridor)", "m"),
            "135.0k pts · Local Metric (Demo Corridor) m"
        );
        assert_eq!(
            format_top_bar_cloud_badge(1_200_000, "EPSG:2243", "us-ft"),
            "1.2M pts · EPSG:2243 us-ft"
        );
    }

    #[test]
    fn top_bar_cloud_badge_does_not_duplicate_unit_suffix() {
        assert_eq!(
            format_top_bar_cloud_badge(
                1_200_000,
                "NAD83(2011) / UTM zone 11N + NAVD88 height - Geoid12B (m)",
                "m"
            ),
            "1.2M pts · NAD83(2011) / UTM zone 11N + NAVD88 height - Geoid12B (m)"
        );
        assert_eq!(
            format_top_bar_cloud_badge(500, "NAD83 / UTM 11N (M)", "m"),
            "500 pts · NAD83 / UTM 11N (M)"
        );
        assert_eq!(
            format_top_bar_cloud_badge(500, "NAD83 / UTM 11N (m) ", "m"),
            "500 pts · NAD83 / UTM 11N (m)"
        );
        assert_eq!(
            format_top_bar_cloud_badge(135_000, "Local Metric (Demo Corridor)", "m"),
            "135.0k pts · Local Metric (Demo Corridor) m"
        );
    }

    #[test]
    fn color_mode_availability_gates_rgb_and_asprs() {
        assert!(color_mode_available(ColorMode::Intensity, false, false));
        assert!(color_mode_available(ColorMode::Elevation, false, false));
        assert!(!color_mode_available(ColorMode::Rgb, false, true));
        assert!(color_mode_available(ColorMode::Rgb, true, false));
        assert!(!color_mode_available(ColorMode::AsprsClass, true, false));
        assert!(color_mode_available(ColorMode::AsprsClass, false, true));
        assert!(!color_mode_available(ColorMode::ScalarField, true, true));
    }

    #[test]
    fn grouped_count_inserts_thousand_separators() {
        assert_eq!(format_grouped_count(0), "0");
        assert_eq!(format_grouped_count(999), "999");
        assert_eq!(format_grouped_count(1_000), "1,000");
        assert_eq!(format_grouped_count(12_345), "12,345");
        assert_eq!(format_grouped_count(15_263_334), "15,263,334");
    }

    #[test]
    fn active_feature_polyline_emits_highlighted_3d_segments() {
        let cloud = PointCloud::demo_corridor();
        let o = cloud.origin_world;
        let verts = vec![[o.x, o.y, o.z], [o.x + 10.0, o.y, o.z]];
        let mut ov = DxfDocument::default();
        ov.add_polyline("CURB", verts.clone(), false).unwrap();
        let fid = feature_id_for_polyline("CURB", &verts);
        let base = build_scene_lines(
            &cloud,
            &QaQueue::default(),
            &SliceBox::default(),
            Some(&ov),
            &BTreeSet::new(),
            false,
            &[],
            &[],
            &BTreeMap::new(),
            QaStatusFilter::All,
            &[],
            false,
            &[],
            None,
            None,
        );
        let hi = build_scene_lines(
            &cloud,
            &QaQueue::default(),
            &SliceBox::default(),
            Some(&ov),
            &BTreeSet::new(),
            false,
            &[],
            &[],
            &BTreeMap::new(),
            QaStatusFilter::All,
            &[],
            false,
            &[],
            Some(fid.as_str()),
            None,
        );
        assert!(
            hi.len() > base.len(),
            "active polyline should emit extra highlight vertices"
        );
        assert!(hi
            .iter()
            .any(|v| (v.color[0] - 0.20).abs() < 0.01 && (v.color[1] - 0.96).abs() < 0.01));
    }

    #[test]
    fn scene_lines_draw_closing_segment_for_closed_polylines_and_active_draft() {
        let cloud = PointCloud::demo_corridor();
        let o = cloud.origin_world;
        let qa = QaQueue::default();
        let slice = SliceBox::default();
        let tri = vec![
            [o.x, o.y, o.z],
            [o.x + 5.0, o.y, o.z],
            [o.x + 5.0, o.y + 5.0, o.z],
        ];

        let open_active = build_scene_lines(
            &cloud,
            &qa,
            &slice,
            None,
            &BTreeSet::new(),
            false,
            &[],
            &[],
            &BTreeMap::new(),
            QaStatusFilter::All,
            &tri,
            false,
            &[],
            None,
            None,
        );
        let closed_active = build_scene_lines(
            &cloud,
            &qa,
            &slice,
            None,
            &BTreeSet::new(),
            false,
            &[],
            &[],
            &BTreeMap::new(),
            QaStatusFilter::All,
            &tri,
            true,
            &[],
            None,
            None,
        );
        assert!(closed_active.len() > open_active.len());

        let open_draft = vec![DxfPolyline3d {
            layer: "BUILDING".into(),
            vertices: tri.clone(),
            closed: false,
        }];
        let closed_draft = vec![DxfPolyline3d {
            layer: "BUILDING".into(),
            vertices: tri.clone(),
            closed: true,
        }];
        let lines_open_d = build_scene_lines(
            &cloud,
            &qa,
            &slice,
            None,
            &BTreeSet::new(),
            false,
            &open_draft,
            &[],
            &BTreeMap::new(),
            QaStatusFilter::All,
            &[],
            false,
            &[],
            None,
            None,
        );
        let lines_closed_d = build_scene_lines(
            &cloud,
            &qa,
            &slice,
            None,
            &BTreeSet::new(),
            false,
            &closed_draft,
            &[],
            &BTreeMap::new(),
            QaStatusFilter::All,
            &[],
            false,
            &[],
            None,
            None,
        );
        assert!(lines_closed_d.len() > lines_open_d.len());

        let ov_open = DxfDocument {
            polylines: open_draft,
            ..DxfDocument::default()
        };
        let ov_closed = DxfDocument {
            polylines: closed_draft,
            ..DxfDocument::default()
        };
        let lines_ov_open = build_scene_lines(
            &cloud,
            &qa,
            &slice,
            Some(&ov_open),
            &BTreeSet::new(),
            false,
            &[],
            &[],
            &BTreeMap::new(),
            QaStatusFilter::All,
            &[],
            false,
            &[],
            None,
            None,
        );
        let lines_ov_closed = build_scene_lines(
            &cloud,
            &qa,
            &slice,
            Some(&ov_closed),
            &BTreeSet::new(),
            false,
            &[],
            &[],
            &BTreeMap::new(),
            QaStatusFilter::All,
            &[],
            false,
            &[],
            None,
            None,
        );
        assert!(lines_ov_closed.len() > lines_ov_open.len());
    }

    #[test]
    fn gcp_pin_color_maps_residual_thresholds() {
        assert_eq!(gcp_pin_color(None, 0.05), crate::theme::TEXT_MUTED);
        assert_eq!(
            gcp_pin_color(Some(0.05), 0.05),
            crate::theme::ACCENT_EMERALD
        );
        assert_eq!(
            gcp_pin_color(Some(-0.04), 0.05),
            crate::theme::ACCENT_EMERALD
        );
        assert_eq!(gcp_pin_color(Some(0.08), 0.05), crate::theme::ACCENT_AMBER);
        assert_eq!(gcp_pin_color(Some(0.10), 0.05), crate::theme::ACCENT_AMBER);
        assert_eq!(gcp_pin_color(Some(-0.12), 0.05), crate::theme::ACCENT_ROSE);
        assert_eq!(
            gcp_pin_color(Some(f64::NAN), 0.05),
            crate::theme::TEXT_MUTED
        );
    }
}
