pub mod camera;
pub mod compute;
pub mod frustum;
pub mod lines;
pub mod metrics;
pub mod renderer;
pub mod targets;
pub mod types;

pub use camera::OrbitCamera;
pub use frustum::{aabb_intersects_aabb, plan_vbo_chunks, SliceBox, ViewFrustum};
pub use lines::{
    build_dxf_overlay_lines, build_ground_grid, build_slice_box_lines, push_segment_lines,
    LineVertexGpu,
};
pub use metrics::{GpuTimer, RenderMetrics, TimerSlot};
pub use renderer::PointCloudRenderer;
pub use types::{
    build_lod_points, ColorMode, IntensityColormap, RenderParams, EARLY_Z_FAST_POINT_SIZE_PX,
    INTERACTIVE_LOD_BUDGET,
};
