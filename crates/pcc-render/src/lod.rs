//! Per-chunk Screen-Space Error (SSE) Level-of-Detail calculation for shuffled spatial chunks.

use glam::{Mat4, Vec3, Vec4};

/// Minimum points drawn from any visible chunk so thin distant structures never vanish completely.
const MIN_VISIBLE_CHUNK_PTS: u32 = 256;

/// Compute how many prefix points (`0..draw_count`) to draw from a progressively shuffled
/// spatial chunk given its bounding box, mean point spacing, and camera projection.
#[allow(clippy::too_many_arguments)]
pub fn compute_sse_draw_count(
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    point_count: u32,
    spacing_est: f32,
    is_shuffled: bool,
    view_proj: Mat4,
    viewport_size: [u32; 2],
    sse_pixel_threshold: f32,
    interactive_lod: bool,
) -> u32 {
    if !is_shuffled || point_count <= MIN_VISIBLE_CHUNK_PTS {
        return point_count;
    }
    let min_v = Vec3::from_array(aabb_min);
    let max_v = Vec3::from_array(aabb_max);
    let center = (min_v + max_v) * 0.5;
    let radius = ((max_v - min_v) * 0.5).length().max(0.1);

    let clip = view_proj * Vec4::new(center.x, center.y, center.z, 1.0);
    let w = clip.w.abs().max(0.1);
    let half_h = (viewport_size[1].max(1) as f32) * 0.5;
    let focal_y = view_proj.col(1).length().max(1e-4) * half_h;
    // Projected pixel diameter of the chunk's bounding sphere and mean spacing.
    let sphere_px = (2.0 * radius * focal_y) / w;
    let spacing_px = (spacing_est.max(1e-4) * focal_y) / w;

    // If the chunk barely spans a few pixels on screen, draw only a tiny representative prefix.
    if sphere_px < 4.0 {
        return MIN_VISIBLE_CHUNK_PTS.min(point_count);
    }

    let thresh = sse_pixel_threshold.clamp(0.4, 8.0);
    let effective_thresh = if interactive_lod {
        thresh * 1.8
    } else {
        thresh
    };

    // Ratio of desired density: when `spacing_px < threshold`, points sub-pixel overlap and can
    // be decimated quadratically without visible holes!
    let ratio = (spacing_px / effective_thresh).clamp(0.02, 1.0);
    let density = (ratio * ratio).clamp(0.015, 1.0);
    let desired = ((point_count as f32) * density).ceil() as u32;
    desired.clamp(MIN_VISIBLE_CHUNK_PTS.min(point_count), point_count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OrbitCamera;

    #[test]
    fn sse_draw_count_draws_full_close_and_decimates_far() {
        let mut cam_close = OrbitCamera::default();
        cam_close.focus_on([0.0, 0.0, 0.0], 10.0);
        let mut cam_far = OrbitCamera::default();
        cam_far.focus_on([0.0, 0.0, 0.0], 800.0);

        let aabb_min = [-10.0, -10.0, -2.0];
        let aabb_max = [10.0, 10.0, 2.0];
        let count = 131_072u32;
        let close_draw = compute_sse_draw_count(
            aabb_min,
            aabb_max,
            count,
            0.05,
            true,
            cam_close.view_proj(16.0 / 9.0),
            [1920, 1080],
            1.2,
            false,
        );
        let far_draw = compute_sse_draw_count(
            aabb_min,
            aabb_max,
            count,
            0.05,
            true,
            cam_far.view_proj(16.0 / 9.0),
            [1920, 1080],
            1.2,
            false,
        );
        let far_drag = compute_sse_draw_count(
            aabb_min,
            aabb_max,
            count,
            0.05,
            true,
            cam_far.view_proj(16.0 / 9.0),
            [1920, 1080],
            1.2,
            true,
        );
        assert!(
            far_draw < close_draw,
            "far={far_draw} must be < close={close_draw}"
        );
        assert!(far_drag <= far_draw);

        // Unshuffled chunks always draw full count.
        assert_eq!(
            compute_sse_draw_count(
                aabb_min,
                aabb_max,
                count,
                0.05,
                false,
                cam_far.view_proj(16.0 / 9.0),
                [1920, 1080],
                1.2,
                false,
            ),
            count
        );
    }
}
