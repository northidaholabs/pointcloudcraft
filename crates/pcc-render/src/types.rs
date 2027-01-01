use crate::frustum::SliceBox;
use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use pcc_core::{CloudPointGpu, ScalarColormap};

/// Maximum points drawn when optional Fast-Orbit LOD is enabled for ultra-large clouds.
pub const INTERACTIVE_LOD_BUDGET: usize = 16_000_000;

/// Threshold (in framebuffer pixels) at or below which the hardware renderer uses
/// the no-`discard` Early-Z fast pipeline.
pub const EARLY_Z_FAST_POINT_SIZE_PX: f32 = 2.5;

/// Clamp intensity stretch bounds into `[0.0, 1.0]` with at least `0.001` span without panicking.
pub(crate) fn safe_intensity_bounds(min: f32, max: f32) -> (f32, f32) {
    let lo = if min.is_finite() {
        min.clamp(0.0, 0.999)
    } else {
        0.0
    };
    let hi_raw = if max.is_finite() { max } else { 1.0 };
    let hi = hi_raw.max(lo + 0.001).min(1.0);
    (lo, hi)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IntensityColormap {
    #[default]
    Grayscale = 0,
    Paint = 1,
    Ironbow = 2,
}

impl IntensityColormap {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Grayscale => "grayscale",
            Self::Paint => "paint",
            Self::Ironbow => "ironbow",
        }
    }

    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "grayscale" | "gray" | "grey" => Some(Self::Grayscale),
            "paint" | "marking" | "stripe" => Some(Self::Paint),
            "ironbow" | "thermal" => Some(Self::Ironbow),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMode {
    Rgb = 0,
    Intensity = 1,
    Elevation = 2,
    AsprsClass = 3,
    /// Non-mutating scalar-field lens backed by lazy per-chunk `aux_u32` buffers.
    ///
    /// Contract: `PointCloudRenderer` does not retain a duplicate CPU copy of `aux_u32`; any
    /// `upload_*`, `append_point_chunk`, `rebuild_lod_vbo`, or `clear_points` clears active
    /// `aux_u32` bindings and bumps `aux_generation()`. Callers displaying `ScalarField` must
    /// re-call `set_scalar_aux` whenever `aux_generation()` changes or `!has_scalar_aux()`.
    ScalarField = 4,
}

pub(crate) fn scalar_colormap_id(cmap: ScalarColormap) -> u32 {
    match cmap {
        ScalarColormap::Viridis => 0,
        ScalarColormap::Cividis => 1,
        ScalarColormap::Turbo => 2,
        ScalarColormap::Diverging => 3,
        ScalarColormap::Grayscale => 4,
    }
}

/// Sanitize offset-shifted scalar display clamp bounds `(val - field.min) as f32`.
pub(crate) fn safe_scalar_bounds(min: f32, max: f32) -> (f32, f32) {
    let lo = if min.is_finite() { min } else { 0.0 };
    let hi = if max.is_finite() {
        max.max(lo)
    } else {
        lo + 1.0
    };
    (lo, hi)
}

/// Build a uniformly-strided subset of `points` capped at `budget` so interactive orbit/pan
/// covers the entire spatial extent of an 80M+ point cloud in a single VBO draw.
/// Returns `None` when `points.len() <= budget`.
pub fn build_lod_points(points: &[CloudPointGpu], budget: usize) -> Option<Vec<CloudPointGpu>> {
    let cap = budget.max(1);
    if points.len() <= cap {
        return None;
    }
    let len = points.len();
    let mut out = Vec::with_capacity(cap);
    for i in 0..cap {
        let idx = ((i as u128 * len as u128) / cap as u128) as usize;
        out.push(points[idx]);
    }
    Some(out)
}

#[derive(Debug, Clone, Copy)]
pub struct RenderParams {
    pub view_proj: Mat4,
    pub viewport_size: [u32; 2],
    pub point_size: f32,
    pub color_mode: ColorMode,
    pub highlight_class: Option<u8>,
    /// 32-bit ASPRS class visibility bitmask (bit `c` = 1 means class `c` is visible; default `u32::MAX`).
    pub class_mask: u32,
    pub interactive_lod: bool,
    /// Eye-Dome Lighting strength (`0.0` = off, `0.6` = default crisp depth shading).
    pub edl_strength: f32,
    /// Enable pure-WGSL compute-shader software rasterizer (atomic depth+color).
    pub use_compute_raster: bool,
    pub z_min: f32,
    pub z_max: f32,
    pub intensity_min: f32,
    pub intensity_max: f32,
    pub intensity_colormap: IntensityColormap,
    /// Offset-shifted `(clamp_min - field.min) as f32` for `ColorMode::ScalarField`.
    pub scalar_min: f32,
    /// Offset-shifted `(clamp_max - field.min) as f32` for `ColorMode::ScalarField`.
    pub scalar_max: f32,
    pub scalar_colormap: ScalarColormap,
    pub hide_sor_outliers: bool,
    pub ortho_edl_scale: f32,
    pub slice: SliceBox,
    /// Enable per-chunk Screen-Space Error (SSE) LOD for progressively shuffled spatial chunks.
    pub sse_lod_enabled: bool,
    /// Target screen-space pixel spacing threshold for SSE LOD (default `1.2`).
    pub sse_pixel_threshold: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct BlitUniformsGpu {
    pub(crate) edl_strength: f32,
    pub(crate) tex_width: f32,
    pub(crate) tex_height: f32,
    pub(crate) ortho_edl_scale: f32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RenderCacheKey {
    points_revision: u64,
    view_proj: [[u32; 4]; 4],
    viewport_size: [u32; 2],
    point_size_bits: u32,
    color_mode: u32,
    highlight_class: u32,
    class_mask: u32,
    interactive_lod: bool,
    use_compute_raster: bool,
    z_min_bits: u32,
    z_max_bits: u32,
    intensity_min_bits: u32,
    intensity_max_bits: u32,
    scalar_min_bits: u32,
    scalar_max_bits: u32,
    scalar_colormap: u32,
    render_flags: u32,
    is_ortho: bool,
    slice_enabled: bool,
    slice_min_bits: [u32; 3],
    slice_max_bits: [u32; 3],
    sse_lod_enabled: bool,
    sse_thresh_bits: u32,
}

impl RenderCacheKey {
    pub(crate) fn new(params: &RenderParams, points_revision: u64) -> Self {
        let cols = params.view_proj.to_cols_array_2d();
        let view_proj = [
            [
                cols[0][0].to_bits(),
                cols[0][1].to_bits(),
                cols[0][2].to_bits(),
                cols[0][3].to_bits(),
            ],
            [
                cols[1][0].to_bits(),
                cols[1][1].to_bits(),
                cols[1][2].to_bits(),
                cols[1][3].to_bits(),
            ],
            [
                cols[2][0].to_bits(),
                cols[2][1].to_bits(),
                cols[2][2].to_bits(),
                cols[2][3].to_bits(),
            ],
            [
                cols[3][0].to_bits(),
                cols[3][1].to_bits(),
                cols[3][2].to_bits(),
                cols[3][3].to_bits(),
            ],
        ];
        Self {
            points_revision,
            view_proj,
            viewport_size: [
                params.viewport_size[0].max(1),
                params.viewport_size[1].max(1),
            ],
            point_size_bits: params.point_size.to_bits(),
            color_mode: params.color_mode as u32,
            highlight_class: params.highlight_class.map(u32::from).unwrap_or(u32::MAX),
            class_mask: params.class_mask,
            interactive_lod: params.interactive_lod,
            use_compute_raster: params.use_compute_raster,
            z_min_bits: params.z_min.to_bits(),
            z_max_bits: params.z_max.to_bits(),
            intensity_min_bits: params.intensity_min.to_bits(),
            intensity_max_bits: params.intensity_max.to_bits(),
            scalar_min_bits: params.scalar_min.to_bits(),
            scalar_max_bits: params.scalar_max.to_bits(),
            scalar_colormap: scalar_colormap_id(params.scalar_colormap),
            render_flags: pack_render_flags(params.intensity_colormap, params.hide_sor_outliers),
            is_ortho: params.ortho_edl_scale > 0.0,
            slice_enabled: params.slice.enabled,
            slice_min_bits: [
                params.slice.min[0].to_bits(),
                params.slice.min[1].to_bits(),
                params.slice.min[2].to_bits(),
            ],
            slice_max_bits: [
                params.slice.max[0].to_bits(),
                params.slice.max[1].to_bits(),
                params.slice.max[2].to_bits(),
            ],
            sse_lod_enabled: params.sse_lod_enabled,
            sse_thresh_bits: params.sse_pixel_threshold.to_bits(),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct UniformsGpu {
    pub(crate) view_proj: [[f32; 4]; 4],
    pub(crate) viewport_size: [f32; 2],
    pub(crate) point_size: f32,
    pub(crate) color_mode: u32,
    pub(crate) z_min: f32,
    pub(crate) z_max: f32,
    pub(crate) slice_enabled: u32,
    pub(crate) highlight_class: u32,
    pub(crate) slice_min: [f32; 4],
    pub(crate) slice_max: [f32; 4],
    pub(crate) class_mask: u32,
    pub(crate) intensity_min: f32,
    pub(crate) intensity_max: f32,
    pub(crate) render_flags: u32,
    pub(crate) scalar_min: f32,
    pub(crate) scalar_max: f32,
    pub(crate) scalar_colormap: u32,
    /// Reserved 16-byte alignment slot for PR 3 octahedral normal flags (`0` in PR 2b-1).
    pub(crate) scalar_flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct ChunkMetaGpu {
    pub(crate) point_count: u32,
    pub(crate) fb_width: u32,
    pub(crate) fb_height: u32,
    pub(crate) point_size: f32,
}

/// Maps each GPU VBO chunk back to its source point order for lazy `aux_u32` uploads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChunkAuxSource {
    None,
    Linear { start: usize, len: usize },
    SpatialChunk(usize),
    LodStride { total_len: usize, cap: usize },
}

pub(crate) struct PointVboChunk {
    pub(crate) buffer: wgpu::Buffer,
    pub(crate) meta_buffer: wgpu::Buffer,
    pub(crate) aux_buffer: Option<wgpu::Buffer>,
    pub(crate) aux_byte_len: u64,
    pub(crate) aux_bg: wgpu::BindGroup,
    pub(crate) storage_bg: wgpu::BindGroup,
    pub(crate) storage_u64_bg: Option<wgpu::BindGroup>,
    pub(crate) aux_source: ChunkAuxSource,
    pub(crate) count: u32,
    pub(crate) byte_len: u64,
    pub(crate) aabb_min: [f32; 3],
    pub(crate) aabb_max: [f32; 3],
    pub(crate) class_bits: u32,
    pub(crate) has_non_sor: bool,
    pub(crate) spacing_est: f32,
    pub(crate) is_shuffled: bool,
}

/// Returns `true` if `chunk` can possibly contribute visible pixels under `params`.
#[inline]
pub(crate) fn chunk_is_visible(
    chunk: &PointVboChunk,
    frustum: &crate::frustum::ViewFrustum,
    params: &RenderParams,
) -> bool {
    if chunk.count == 0 {
        return false;
    }
    if (chunk.class_bits & params.class_mask) == 0 {
        return false;
    }
    if params.hide_sor_outliers && !chunk.has_non_sor {
        return false;
    }
    if params.slice.enabled
        && !crate::frustum::aabb_intersects_aabb(
            chunk.aabb_min,
            chunk.aabb_max,
            params.slice.min,
            params.slice.max,
        )
    {
        return false;
    }
    frustum.intersects_aabb(chunk.aabb_min, chunk.aabb_max)
}

#[inline]
pub(crate) fn pack_render_flags(cmap: IntensityColormap, hide_sor_outliers: bool) -> u32 {
    (cmap as u32 & 0xFF) | (u32::from(hide_sor_outliers) << 8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_lod_points_skips_small_clouds_and_uniformly_strides_large_clouds() {
        let pts: Vec<CloudPointGpu> = (0..1_000)
            .map(|i| CloudPointGpu::new([i as f32, 0.0, 0.0], 1.0, [255, 255, 255, 255], 2))
            .collect();
        assert!(build_lod_points(&pts, 1_000).is_none());
        assert!(build_lod_points(&pts, 2_000).is_none());

        let lod = build_lod_points(&pts, 100).unwrap();
        assert_eq!(lod.len(), 100);
        assert_eq!(lod[0].pos[0], 0.0);
        assert!(lod[99].pos[0] >= 990.0);

        let stride = std::mem::size_of::<CloudPointGpu>() as u64;
        let max_storage_binding: u64 = 128 * 1024 * 1024;
        let max_lod_pts = ((max_storage_binding / stride) as usize).min(INTERACTIVE_LOD_BUDGET);
        assert!((max_lod_pts as u64) * stride <= max_storage_binding);
    }

    #[test]
    fn uniforms_alignment_and_intensity_range_cache_key() {
        assert_eq!(std::mem::size_of::<UniformsGpu>() % 16, 0);
        let p0 = RenderParams {
            view_proj: Mat4::IDENTITY,
            viewport_size: [100, 100],
            point_size: 2.0,
            color_mode: ColorMode::Intensity,
            highlight_class: None,
            class_mask: u32::MAX,
            interactive_lod: false,
            edl_strength: 0.0,
            use_compute_raster: false,
            z_min: 0.0,
            z_max: 10.0,
            intensity_min: 0.0,
            intensity_max: 1.0,
            intensity_colormap: IntensityColormap::Grayscale,
            scalar_min: 0.0,
            scalar_max: 1.0,
            scalar_colormap: ScalarColormap::Viridis,
            hide_sor_outliers: false,
            ortho_edl_scale: 0.0,
            slice: SliceBox::default(),
            sse_lod_enabled: false,
            sse_pixel_threshold: 1.2,
        };
        let mut p1 = p0;
        p1.intensity_min = 0.2;
        let mut p2 = p0;
        p2.intensity_max = 0.72;
        let mut p3 = p0;
        p3.intensity_colormap = IntensityColormap::Ironbow;
        let mut p4 = p0;
        p4.hide_sor_outliers = true;
        let mut p5 = p0;
        p5.ortho_edl_scale = 1000.0;
        let mut p6 = p0;
        p6.scalar_min = 0.1;
        let mut p7 = p0;
        p7.scalar_max = 0.9;
        let mut p8 = p0;
        p8.scalar_colormap = ScalarColormap::Turbo;
        assert_eq!(RenderCacheKey::new(&p0, 1), RenderCacheKey::new(&p0, 1));
        assert_ne!(RenderCacheKey::new(&p0, 1), RenderCacheKey::new(&p1, 1));
        assert_ne!(RenderCacheKey::new(&p0, 1), RenderCacheKey::new(&p2, 1));
        assert_ne!(RenderCacheKey::new(&p0, 1), RenderCacheKey::new(&p3, 1));
        assert_ne!(RenderCacheKey::new(&p0, 1), RenderCacheKey::new(&p4, 1));
        assert_ne!(RenderCacheKey::new(&p0, 1), RenderCacheKey::new(&p5, 1));
        assert_ne!(RenderCacheKey::new(&p0, 1), RenderCacheKey::new(&p6, 1));
        assert_ne!(RenderCacheKey::new(&p0, 1), RenderCacheKey::new(&p7, 1));
        assert_ne!(RenderCacheKey::new(&p0, 1), RenderCacheKey::new(&p8, 1));
        assert_eq!(scalar_colormap_id(ScalarColormap::Viridis), 0);
        assert_eq!(scalar_colormap_id(ScalarColormap::Cividis), 1);
        assert_eq!(scalar_colormap_id(ScalarColormap::Turbo), 2);
        assert_eq!(scalar_colormap_id(ScalarColormap::Diverging), 3);
        assert_eq!(scalar_colormap_id(ScalarColormap::Grayscale), 4);
        assert_eq!(safe_scalar_bounds(f32::NAN, f32::INFINITY), (0.0, 1.0));
        assert_eq!(safe_scalar_bounds(5.0, 2.0), (5.0, 5.0));
        assert_eq!(safe_scalar_bounds(3.0, 3.0), (3.0, 3.0));
        assert_eq!(safe_scalar_bounds(-1.5, 4.25), (-1.5, 4.25));
        assert_eq!(pack_render_flags(IntensityColormap::Grayscale, false), 0);
        assert_eq!(pack_render_flags(IntensityColormap::Paint, false), 1);
        assert_eq!(pack_render_flags(IntensityColormap::Ironbow, true), 0x102);

        let (lo1, hi1) = safe_intensity_bounds(0.9995, 1.0);
        assert!(lo1 <= 0.999 && hi1 == 1.0 && lo1 < hi1);
        let (lo2, hi2) = safe_intensity_bounds(1.0, 1.0);
        assert!(lo2 == 0.999 && hi2 == 1.0);
        let (lo3, hi3) = safe_intensity_bounds(0.8, 0.2);
        assert!(lo3 == 0.8 && (hi3 - 0.801).abs() < 1e-6);
        let (lo4, hi4) = safe_intensity_bounds(f32::NAN, f32::INFINITY);
        assert_eq!((lo4, hi4), (0.0, 1.0));
        let (lo5, hi5) = safe_intensity_bounds(0.2, 0.72);
        assert_eq!((lo5, hi5), (0.2, 0.72));
    }
}
