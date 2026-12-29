use bytemuck::{Pod, Zeroable};
use glam::{DVec3, Mat4, Vec3, Vec4};
use pcc_core::{CloudPointGpu, DxfDocument};
use std::ops::Range;
use wgpu::util::DeviceExt;

/// 6-plane view frustum extracted from a column-major WebGPU (`z in [0, 1]`) view-projection matrix.
#[derive(Debug, Clone, Copy)]
pub struct ViewFrustum {
    planes: [Vec4; 6],
}

impl ViewFrustum {
    /// Gribb-Hartmann frustum plane extraction for `wgpu` (`0 <= z <= w`).
    pub fn from_view_proj(vp: Mat4) -> Self {
        let r0 = vp.row(0);
        let r1 = vp.row(1);
        let r2 = vp.row(2);
        let r3 = vp.row(3);
        let raw = [
            r3 + r0, // Left
            r3 - r0, // Right
            r3 + r1, // Bottom
            r3 - r1, // Top
            r2,      // Near (wgpu z >= 0)
            r3 - r2, // Far  (wgpu z <= w)
        ];
        let mut planes = [Vec4::ZERO; 6];
        for (i, p) in raw.into_iter().enumerate() {
            let n_len = Vec3::new(p.x, p.y, p.z).length();
            planes[i] = if n_len > 1e-6 { p / n_len } else { p };
        }
        Self { planes }
    }

    /// Returns `true` if the axis-aligned bounding box `[min, max]` intersects or lies inside the frustum.
    pub fn intersects_aabb(&self, min: [f32; 3], max: [f32; 3]) -> bool {
        for p in &self.planes {
            let px = if p.x >= 0.0 { max[0] } else { min[0] };
            let py = if p.y >= 0.0 { max[1] } else { min[1] };
            let pz = if p.z >= 0.0 { max[2] } else { min[2] };
            if p.x * px + p.y * py + p.z * pz + p.w < 0.0 {
                return false;
            }
        }
        true
    }
}

/// Partition a point cloud into spatial-friendly VBO slices that strictly respect `max_buffer_bytes`
/// (avoiding wgpu's 256 MiB default `max_buffer_size` validation panic on >12M-pt clouds).
/// Caps chunks at 10 MiB (~524k pts) so per-chunk AABB frustum culling skips off-screen blocks cleanly.
pub fn plan_vbo_chunks(
    total_points: usize,
    max_buffer_bytes: u64,
) -> Result<Vec<Range<usize>>, String> {
    let stride = std::mem::size_of::<CloudPointGpu>() as u64;
    let max_pts_per_chunk = (max_buffer_bytes / stride) as usize;
    if max_pts_per_chunk == 0 {
        return Err(format!(
            "GPU max_buffer_size ({} B) is smaller than one vertex ({} B)",
            max_buffer_bytes, stride
        ));
    }
    let cap_pts = ((10 * 1024 * 1024) / stride) as usize;
    let chunk_pts = max_pts_per_chunk.min(cap_pts).max(1);

    let mut chunks = Vec::new();
    let mut start = 0;
    while start < total_points {
        let end = (start + chunk_pts).min(total_points);
        chunks.push(start..end);
        start = end;
    }
    Ok(chunks)
}

/// Clamp intensity stretch bounds into `[0.0, 1.0]` with at least `0.001` span without panicking.
/// Handles out-of-range, inverted, equal, or non-finite inputs safely (never calls `clamp(lo, hi)`
/// with a computed bound that could invert).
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
}

#[derive(Debug, Clone, Copy)]
pub struct SliceBox {
    pub enabled: bool,
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Default for SliceBox {
    fn default() -> Self {
        Self {
            enabled: false,
            min: [-50.0, -50.0, -10.0],
            max: [50.0, 50.0, 50.0],
        }
    }
}

/// Maximum points drawn when optional Fast-Orbit LOD is enabled for ultra-large clouds.
pub const INTERACTIVE_LOD_BUDGET: usize = 16_000_000;

/// Build a uniformly-strided subset of `points` capped at `budget` so interactive orbit/pan
/// covers the entire spatial extent of an 80M+ point cloud in a single 96 MiB VBO draw.
/// Returns `None` when `points.len() <= budget` (full-res is already fast).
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
    /// Enable pure-WGSL compute-shader software rasterizer (1 px atomic depth+color).
    pub use_compute_raster: bool,
    pub z_min: f32,
    pub z_max: f32,
    pub intensity_min: f32,
    pub intensity_max: f32,
    pub intensity_colormap: IntensityColormap,
    pub hide_sor_outliers: bool,
    pub ortho_edl_scale: f32,
    pub slice: SliceBox,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct BlitUniformsGpu {
    edl_strength: f32,
    tex_width: f32,
    tex_height: f32,
    ortho_edl_scale: f32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RenderCacheKey {
    scene_revision: u64,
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
    render_flags: u32,
    is_ortho: bool,
    slice_enabled: bool,
    slice_min_bits: [u32; 3],
    slice_max_bits: [u32; 3],
}

impl RenderCacheKey {
    fn new(params: &RenderParams, scene_revision: u64) -> Self {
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
            scene_revision,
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
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct UniformsGpu {
    view_proj: [[f32; 4]; 4],
    viewport_size: [f32; 2],
    point_size: f32,
    color_mode: u32,
    z_min: f32,
    z_max: f32,
    slice_enabled: u32,
    highlight_class: u32,
    slice_min: [f32; 4],
    slice_max: [f32; 4],
    class_mask: u32,
    intensity_min: f32,
    intensity_max: f32,
    render_flags: u32,
}

#[inline]
pub(crate) fn pack_render_flags(cmap: IntensityColormap, hide_sor_outliers: bool) -> u32 {
    (cmap as u32 & 0xFF) | (u32::from(hide_sor_outliers) << 8)
}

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
            push_segment_lines(
                &mut out,
                *local_pts.last().unwrap(),
                local_pts[0],
                color,
                dashed,
            );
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
        // Ground crosshair
        push_segment_lines(&mut out, [x - arm, y, z], [x + arm, y, z], color, false);
        push_segment_lines(&mut out, [x, y - arm, z], [x, y + arm, z], color, false);
        // Vertical 3D post + top cap crossbar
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

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ChunkMetaGpu {
    point_count: u32,
    fb_width: u32,
    fb_height: u32,
    point_size: f32,
}

struct PointVboChunk {
    buffer: wgpu::Buffer,
    storage_bg: wgpu::BindGroup,
    count: u32,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
}

pub struct PointCloudRenderer {
    point_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    blit_pipeline: wgpu::RenderPipeline,
    cs_clear_pipeline: wgpu::ComputePipeline,
    cs_depth_pipeline: wgpu::ComputePipeline,
    cs_color_pipeline: wgpu::ComputePipeline,
    resolve_pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
    blit_uniform_buffer: wgpu::Buffer,
    blit_bind_group_layout: wgpu::BindGroupLayout,
    compute_global_bgl: wgpu::BindGroupLayout,
    compute_chunk_bgl: wgpu::BindGroupLayout,
    resolve_bgl: wgpu::BindGroupLayout,
    chunk_meta_buffer: wgpu::Buffer,
    compute_fb_depth: Option<wgpu::Buffer>,
    compute_fb_color: Option<wgpu::Buffer>,
    compute_global_bg: Option<wgpu::BindGroup>,
    resolve_bg: Option<wgpu::BindGroup>,
    blit_sampler: wgpu::Sampler,
    vertex_buffers: Vec<PointVboChunk>,
    lod_vertex_buffer: Option<PointVboChunk>,
    lod_budget: usize,
    line_buffer: Option<wgpu::Buffer>,
    line_vertex_count: u32,
    scene_revision: u64,
    last_render_key: Option<RenderCacheKey>,
    render_pass_count: u64,
    compute_pass_count: u64,
    culled_chunks_last_frame: usize,
    offscreen_size: [u32; 2],
    color_format: wgpu::TextureFormat,
    offscreen_color_tex: Option<wgpu::Texture>,
    offscreen_color_view: Option<wgpu::TextureView>,
    offscreen_depth_view: Option<wgpu::TextureView>,
    blit_bind_group: Option<wgpu::BindGroup>,
}

impl PointCloudRenderer {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pcc_point_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pcc_uniforms"),
            size: std::mem::size_of::<UniformsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pcc_uniform_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pcc_uniform_bg"),
            layout: &uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let point_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pcc_point_layout"),
            bind_group_layouts: &[&uniform_bgl],
            push_constant_ranges: &[],
        });

        let instance_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<CloudPointGpu>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Unorm8x4,
                },
                wgpu::VertexAttribute {
                    offset: 16,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Uint32,
                },
            ],
        };

        let color_format = wgpu::TextureFormat::Rgba8UnormSrgb;

        let point_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pcc_point_pipeline"),
            layout: Some(&point_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_points"),
                buffers: &[instance_layout],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_points"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let line_vbo_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<LineVertexGpu>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        };

        let line_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pcc_line_pipeline"),
            layout: Some(&point_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_lines"),
                buffers: &[line_vbo_layout],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_lines"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let blit_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pcc_blit_uniforms"),
            size: std::mem::size_of::<BlitUniformsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let blit_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("pcc_blit_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let blit_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pcc_blit_layout"),
            bind_group_layouts: &[&blit_bind_group_layout],
            push_constant_ranges: &[],
        });

        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pcc_blit_pipeline"),
            layout: Some(&blit_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_blit"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_blit"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let blit_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("pcc_blit_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // Tier 3b: Pure-WGSL Compute-Shader Software Rasterizer pipelines
        let compute_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pcc_compute_raster_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("compute_raster.wgsl").into()),
        });
        let chunk_meta_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pcc_chunk_meta"),
            size: std::mem::size_of::<ChunkMetaGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let compute_global_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("pcc_cs_global_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let compute_chunk_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pcc_cs_chunk_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let cs_clear_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pcc_cs_clear_layout"),
            bind_group_layouts: &[&compute_global_bgl],
            push_constant_ranges: &[],
        });
        let cs_raster_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pcc_cs_raster_layout"),
            bind_group_layouts: &[&compute_global_bgl, &compute_chunk_bgl],
            push_constant_ranges: &[],
        });
        let cs_clear_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pcc_cs_clear"),
            layout: Some(&cs_clear_layout),
            module: &compute_shader,
            entry_point: Some("cs_clear"),
            compilation_options: Default::default(),
            cache: None,
        });
        let cs_depth_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pcc_cs_depth"),
            layout: Some(&cs_raster_layout),
            module: &compute_shader,
            entry_point: Some("cs_depth"),
            compilation_options: Default::default(),
            cache: None,
        });
        let cs_color_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pcc_cs_color"),
            layout: Some(&cs_raster_layout),
            module: &compute_shader,
            entry_point: Some("cs_color"),
            compilation_options: Default::default(),
            cache: None,
        });

        let resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pcc_resolve_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let resolve_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pcc_resolve_layout"),
            bind_group_layouts: &[&resolve_bgl],
            push_constant_ranges: &[],
        });
        let resolve_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pcc_resolve_pipeline"),
            layout: Some(&resolve_layout),
            vertex: wgpu::VertexState {
                module: &compute_shader,
                entry_point: Some("vs_resolve"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &compute_shader,
                entry_point: Some("fs_resolve"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Always,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        Self {
            point_pipeline,
            line_pipeline,
            blit_pipeline,
            cs_clear_pipeline,
            cs_depth_pipeline,
            cs_color_pipeline,
            resolve_pipeline,
            uniform_buffer,
            uniform_bind_group,
            blit_uniform_buffer,
            blit_bind_group_layout,
            compute_global_bgl,
            compute_chunk_bgl,
            resolve_bgl,
            chunk_meta_buffer,
            compute_fb_depth: None,
            compute_fb_color: None,
            compute_global_bg: None,
            resolve_bg: None,
            blit_sampler,
            vertex_buffers: Vec::new(),
            lod_vertex_buffer: None,
            lod_budget: INTERACTIVE_LOD_BUDGET,
            line_buffer: None,
            line_vertex_count: 0,
            scene_revision: 0,
            last_render_key: None,
            render_pass_count: 0,
            compute_pass_count: 0,
            culled_chunks_last_frame: 0,
            offscreen_size: [0, 0],
            color_format,
            offscreen_color_tex: None,
            offscreen_color_view: None,
            offscreen_depth_view: None,
            blit_bind_group: None,
        }
    }

    /// Total number of offscreen GPU render passes executed (used to verify render caching).
    pub fn render_pass_count(&self) -> u64 {
        self.render_pass_count
    }

    /// Total number of compute-shader software raster passes executed.
    pub fn compute_pass_count(&self) -> u64 {
        self.compute_pass_count
    }

    /// Number of VBO chunks skipped by 6-plane frustum culling in the most recent render pass.
    pub fn culled_chunks_last_frame(&self) -> usize {
        self.culled_chunks_last_frame
    }

    /// Override the interactive LOD point budget (takes effect on the next `upload_points`).
    pub fn set_lod_budget(&mut self, budget: usize) {
        self.lod_budget = budget.max(1);
    }

    /// Clear all uploaded point VBOs (used at the start of a progressive streaming load).
    pub fn clear_points(&mut self) {
        self.vertex_buffers.clear();
        self.lod_vertex_buffer = None;
        self.scene_revision = self.scene_revision.wrapping_add(1);
        self.last_render_key = None;
    }

    /// Incrementally append one decoded point chunk directly to VRAM (for `<300 ms` first-frame
    /// progressive streaming of large `.copc.laz` and `.las`/`.laz` files).
    pub fn append_point_chunk(&mut self, device: &wgpu::Device, points: &[CloudPointGpu]) {
        if points.is_empty() {
            return;
        }
        let max_bytes = device
            .limits()
            .max_buffer_size
            .min(device.limits().max_storage_buffer_binding_size as u64);
        let Ok(chunks) = plan_vbo_chunks(points.len(), max_bytes) else {
            return;
        };
        for range in chunks {
            let slice = &points[range];
            let mut aabb_min = [f32::INFINITY; 3];
            let mut aabb_max = [f32::NEG_INFINITY; 3];
            for p in slice {
                aabb_min[0] = aabb_min[0].min(p.pos[0]);
                aabb_min[1] = aabb_min[1].min(p.pos[1]);
                aabb_min[2] = aabb_min[2].min(p.pos[2]);
                aabb_max[0] = aabb_max[0].max(p.pos[0]);
                aabb_max[1] = aabb_max[1].max(p.pos[1]);
                aabb_max[2] = aabb_max[2].max(p.pos[2]);
            }
            let idx = self.vertex_buffers.len();
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("pcc_point_vbo_{}", idx)),
                contents: bytemuck::cast_slice(slice),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE,
            });
            let storage_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("pcc_point_storage_bg_{}", idx)),
                layout: &self.compute_chunk_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                }],
            });
            self.vertex_buffers.push(PointVboChunk {
                buffer,
                storage_bg,
                count: slice.len() as u32,
                aabb_min,
                aabb_max,
            });
        }
        self.scene_revision = self.scene_revision.wrapping_add(1);
        self.last_render_key = None;
    }

    /// Build or refresh the interactive Fast-Orbit LOD VBO from the complete point slice.
    pub fn rebuild_lod_vbo(&mut self, device: &wgpu::Device, points: &[CloudPointGpu]) {
        self.lod_vertex_buffer = None;
        let max_bytes = device
            .limits()
            .max_buffer_size
            .min(device.limits().max_storage_buffer_binding_size as u64);
        let stride = std::mem::size_of::<CloudPointGpu>() as u64;
        let max_lod_pts = ((max_bytes / stride) as usize).min(self.lod_budget);
        if let Some(lod_pts) = build_lod_points(points, max_lod_pts) {
            let mut aabb_min = [f32::INFINITY; 3];
            let mut aabb_max = [f32::NEG_INFINITY; 3];
            for p in &lod_pts {
                aabb_min[0] = aabb_min[0].min(p.pos[0]);
                aabb_min[1] = aabb_min[1].min(p.pos[1]);
                aabb_min[2] = aabb_min[2].min(p.pos[2]);
                aabb_max[0] = aabb_max[0].max(p.pos[0]);
                aabb_max[1] = aabb_max[1].max(p.pos[1]);
                aabb_max[2] = aabb_max[2].max(p.pos[2]);
            }
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("pcc_point_lod_vbo"),
                contents: bytemuck::cast_slice(&lod_pts),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE,
            });
            let storage_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("pcc_point_lod_storage_bg"),
                layout: &self.compute_chunk_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                }],
            });
            self.lod_vertex_buffer = Some(PointVboChunk {
                buffer,
                storage_bg,
                count: lod_pts.len() as u32,
                aabb_min,
                aabb_max,
            });
        }
    }

    /// Direct-to-VRAM chunked upload of packed `CloudPointGpu` vertices.
    /// Automatically splits clouds larger than `device.limits().max_buffer_size` into
    /// multiple VBOs so ordinary 15M–80M+ point survey tiles never panic, and pre-builds
    /// a uniformly-strided interactive LOD VBO when `points.len() > INTERACTIVE_LOD_BUDGET`.
    pub fn upload_points(&mut self, device: &wgpu::Device, points: &[CloudPointGpu]) {
        self.clear_points();
        if points.is_empty() {
            return;
        }
        self.append_point_chunk(device, points);
        self.rebuild_lod_vbo(device, points);
    }

    /// Upload 3D overlay line segments (ground reference grid, CAD vectors, slice wireframe).
    pub fn upload_lines(&mut self, device: &wgpu::Device, lines: &[LineVertexGpu]) {
        if lines.is_empty() && self.line_vertex_count == 0 {
            return;
        }
        self.scene_revision = self.scene_revision.wrapping_add(1);
        self.last_render_key = None;
        if lines.is_empty() {
            self.line_buffer = None;
            self.line_vertex_count = 0;
            return;
        }
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pcc_line_vbo"),
            contents: bytemuck::cast_slice(lines),
            usage: wgpu::BufferUsages::VERTEX,
        });
        self.line_buffer = Some(buf);
        self.line_vertex_count = lines.len() as u32;
    }

    fn ensure_offscreen(&mut self, device: &wgpu::Device, size: [u32; 2]) {
        let w = size[0].max(1);
        let h = size[1].max(1);
        if self.offscreen_size == [w, h] && self.offscreen_color_view.is_some() {
            return;
        }
        self.offscreen_size = [w, h];

        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pcc_offscreen_color"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&Default::default());

        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pcc_offscreen_depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&Default::default());

        let blit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pcc_blit_bg"),
            layout: &self.blit_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.blit_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.blit_uniform_buffer.as_entire_binding(),
                },
            ],
        });

        let fb_bytes = (w as u64) * (h as u64) * 4;
        let fb_depth = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pcc_cs_fb_depth"),
            size: fb_bytes.max(4),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let fb_color = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pcc_cs_fb_color"),
            size: fb_bytes.max(4),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let compute_global_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pcc_cs_global_bg"),
            layout: &self.compute_global_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.chunk_meta_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: fb_depth.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: fb_color.as_entire_binding(),
                },
            ],
        });
        let resolve_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pcc_resolve_bg"),
            layout: &self.resolve_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.chunk_meta_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: fb_depth.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: fb_color.as_entire_binding(),
                },
            ],
        });

        self.compute_fb_depth = Some(fb_depth);
        self.compute_fb_color = Some(fb_color);
        self.compute_global_bg = Some(compute_global_bg);
        self.resolve_bg = Some(resolve_bg);
        self.offscreen_color_tex = Some(color_tex);
        self.offscreen_color_view = Some(color_view);
        self.offscreen_depth_view = Some(depth_view);
        self.blit_bind_group = Some(blit_bg);
    }

    /// Encode the depth-buffered point-cloud render pass onto `encoder`.
    /// Skips the GPU pass completely when `params` and `scene_revision` match the cached
    /// offscreen render, making UI hover/typing 0 ms GPU cost even on 80M+ point clouds.
    pub fn render_offscreen(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        params: &RenderParams,
    ) {
        self.ensure_offscreen(device, params.viewport_size);

        // Always update the cheap 16-byte EDL blit uniform so toggling EDL takes effect
        // immediately without re-rasterizing the 80M-point offscreen buffer!
        let blit_u = BlitUniformsGpu {
            edl_strength: params.edl_strength.max(0.0),
            tex_width: self.offscreen_size[0] as f32,
            tex_height: self.offscreen_size[1] as f32,
            ortho_edl_scale: params.ortho_edl_scale.max(0.0),
        };
        queue.write_buffer(&self.blit_uniform_buffer, 0, bytemuck::bytes_of(&blit_u));

        let cache_key = RenderCacheKey::new(params, self.scene_revision);
        if self.last_render_key.as_ref() == Some(&cache_key) && self.offscreen_color_view.is_some()
        {
            return;
        }

        let use_lod = params.interactive_lod && self.lod_vertex_buffer.is_some();
        // Slightly widen splats during decimated LOD pass to reduce visual gaps while moving.
        const LOD_POINT_SIZE_SCALE: f32 = 1.35;
        const LOD_POINT_SIZE_MAX_PX: f32 = 24.0;
        let draw_point_size = if use_lod {
            (params.point_size * LOD_POINT_SIZE_SCALE).min(LOD_POINT_SIZE_MAX_PX)
        } else {
            params.point_size
        };

        let (intensity_min, intensity_max) =
            safe_intensity_bounds(params.intensity_min, params.intensity_max);
        let uniforms = UniformsGpu {
            view_proj: params.view_proj.to_cols_array_2d(),
            viewport_size: [
                params.viewport_size[0].max(1) as f32,
                params.viewport_size[1].max(1) as f32,
            ],
            point_size: draw_point_size,
            color_mode: params.color_mode as u32,
            z_min: params.z_min,
            z_max: params.z_max,
            slice_enabled: if params.slice.enabled { 1 } else { 0 },
            highlight_class: params.highlight_class.map(u32::from).unwrap_or(u32::MAX),
            slice_min: [
                params.slice.min[0],
                params.slice.min[1],
                params.slice.min[2],
                0.0,
            ],
            slice_max: [
                params.slice.max[0],
                params.slice.max[1],
                params.slice.max[2],
                0.0,
            ],
            class_mask: params.class_mask,
            intensity_min,
            intensity_max,
            render_flags: pack_render_flags(params.intensity_colormap, params.hide_sor_outliers),
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let (Some(color_view), Some(depth_view)) =
            (&self.offscreen_color_view, &self.offscreen_depth_view)
        else {
            return;
        };

        self.last_render_key = Some(cache_key);
        self.render_pass_count += 1;
        self.culled_chunks_last_frame = 0;

        // Compute rasterizer stays active across ALL combinations (including Fast Orbit LOD
        // and Auto close-up zooms) so toggling any combination never flips rendering pipelines.
        let run_compute = params.use_compute_raster
            && (!self.vertex_buffers.is_empty() || self.lod_vertex_buffer.is_some())
            && self.compute_global_bg.is_some()
            && self.resolve_bg.is_some();

        if run_compute {
            self.compute_pass_count += 1;
            let [fb_w, fb_h] = self.offscreen_size;
            let mut visible_chunks: Vec<&PointVboChunk> = Vec::new();
            if use_lod {
                if let Some(lod) = &self.lod_vertex_buffer {
                    if lod.count > 0 {
                        visible_chunks.push(lod);
                    }
                }
            } else {
                let frustum = ViewFrustum::from_view_proj(params.view_proj);
                for chunk in &self.vertex_buffers {
                    if chunk.count == 0 {
                        continue;
                    }
                    if !frustum.intersects_aabb(chunk.aabb_min, chunk.aabb_max) {
                        self.culled_chunks_last_frame += 1;
                        continue;
                    }
                    visible_chunks.push(chunk);
                }
            }

            if let Some(global_bg) = &self.compute_global_bg {
                let fb_meta = ChunkMetaGpu {
                    point_count: 0,
                    fb_width: fb_w,
                    fb_height: fb_h,
                    point_size: draw_point_size,
                };
                queue.write_buffer(&self.chunk_meta_buffer, 0, bytemuck::bytes_of(&fb_meta));

                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("pcc_cs_clear_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.cs_clear_pipeline);
                cpass.set_bind_group(0, global_bg, &[]);
                cpass.dispatch_workgroups((fb_w * fb_h).div_ceil(256), 1, 1);
                drop(cpass);

                let mut dpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("pcc_cs_depth_pass"),
                    timestamp_writes: None,
                });
                dpass.set_pipeline(&self.cs_depth_pipeline);
                dpass.set_bind_group(0, global_bg, &[]);
                for chunk in &visible_chunks {
                    dpass.set_bind_group(1, &chunk.storage_bg, &[]);
                    dpass.dispatch_workgroups(chunk.count.div_ceil(256), 1, 1);
                }
                drop(dpass);

                let mut colpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("pcc_cs_color_pass"),
                    timestamp_writes: None,
                });
                colpass.set_pipeline(&self.cs_color_pipeline);
                colpass.set_bind_group(0, global_bg, &[]);
                for chunk in &visible_chunks {
                    colpass.set_bind_group(1, &chunk.storage_bg, &[]);
                    colpass.dispatch_workgroups(chunk.count.div_ceil(256), 1, 1);
                }
            }

            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pcc_compute_resolve_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.003035,
                            g: 0.003677,
                            b: 0.005182,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if let Some(res_bg) = &self.resolve_bg {
                pass.set_pipeline(&self.resolve_pipeline);
                pass.set_bind_group(0, res_bg, &[]);
                pass.draw(0..3, 0..1);
            }
            if let Some(lbo) = &self.line_buffer {
                if self.line_vertex_count > 0 {
                    pass.set_pipeline(&self.line_pipeline);
                    pass.set_bind_group(0, &self.uniform_bind_group, &[]);
                    pass.set_vertex_buffer(0, lbo.slice(..));
                    pass.draw(0..self.line_vertex_count, 0..1);
                }
            }
            return;
        }

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("pcc_points_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.003035,
                        g: 0.003677,
                        b: 0.005182,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        self.culled_chunks_last_frame = 0;
        if use_lod {
            if let Some(lod) = &self.lod_vertex_buffer {
                if lod.count > 0 {
                    pass.set_pipeline(&self.point_pipeline);
                    pass.set_bind_group(0, &self.uniform_bind_group, &[]);
                    pass.set_vertex_buffer(0, lod.buffer.slice(..));
                    pass.draw(0..3, 0..lod.count);
                }
            }
        } else if !self.vertex_buffers.is_empty() {
            let frustum = ViewFrustum::from_view_proj(params.view_proj);
            pass.set_pipeline(&self.point_pipeline);
            pass.set_bind_group(0, &self.uniform_bind_group, &[]);
            for chunk in &self.vertex_buffers {
                if chunk.count == 0 {
                    continue;
                }
                if !frustum.intersects_aabb(chunk.aabb_min, chunk.aabb_max) {
                    self.culled_chunks_last_frame += 1;
                    continue;
                }
                pass.set_vertex_buffer(0, chunk.buffer.slice(..));
                pass.draw(0..3, 0..chunk.count);
            }
        }

        if let Some(lbo) = &self.line_buffer {
            if self.line_vertex_count > 0 {
                pass.set_pipeline(&self.line_pipeline);
                pass.set_bind_group(0, &self.uniform_bind_group, &[]);
                pass.set_vertex_buffer(0, lbo.slice(..));
                pass.draw(0..self.line_vertex_count, 0..1);
            }
        }
    }

    /// Composite the offscreen point-cloud texture into the active egui render pass.
    pub fn blit(&self, render_pass: &mut wgpu::RenderPass<'_>) {
        if let Some(bg) = &self.blit_bind_group {
            render_pass.set_pipeline(&self.blit_pipeline);
            render_pass.set_bind_group(0, bg, &[]);
            render_pass.draw(0..3, 0..1);
        }
    }

    /// Read back the rendered offscreen RGBA8 pixels (used for headless GPU visual tests
    /// and screenshot export).
    pub fn readback_offscreen_rgba(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<(u32, u32, Vec<u8>)> {
        let tex = self.offscreen_color_tex.as_ref()?;
        let [w, h] = self.offscreen_size;
        if w == 0 || h == 0 {
            return None;
        }
        let bytes_per_row = (w * 4).div_ceil(256) * 256;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pcc_readback_staging"),
            size: (bytes_per_row * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pcc_readback_encoder"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().ok()?.ok()?;

        let mapped = slice.get_mapped_range();
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for row in 0..h {
            let start = (row * bytes_per_row) as usize;
            rgba.extend_from_slice(&mapped[start..start + (w * 4) as usize]);
        }
        drop(mapped);
        staging.unmap();
        Some((w, h, rgba))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vbo_chunking_handles_25m_points_under_256mib_limit() {
        let limit = 256 * 1024 * 1024u64;
        let total = 25_000_000usize;
        let chunks = plan_vbo_chunks(total, limit).unwrap();
        assert!(chunks.len() >= 3);
        let covered: usize = chunks.iter().map(|r| r.len()).sum();
        assert_eq!(covered, total);
        let stride = std::mem::size_of::<CloudPointGpu>() as u64;
        for r in &chunks {
            assert!((r.len() as u64) * stride <= limit);
        }
    }

    #[test]
    fn vbo_chunking_errors_gracefully_below_single_vertex() {
        assert!(plan_vbo_chunks(100, 8).is_err());
    }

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
        assert_eq!(box_lines.len(), 24); // 12 edges * 2 vertices
    }

    #[test]
    fn dxf_overlay_converts_f64_world_to_local_f32_and_dashes_suggest_layers() {
        let origin = DVec3::new(2_415_200.0, 1_842_600.0, 650.0);
        let mut doc = DxfDocument::default();
        // Use fractional offsets at large State Plane coordinates: f32 subtraction would lose
        // ~0.25m of precision, whereas f64 subtraction preserves sub-millimeter accuracy.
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
        // First vertex shifted from State Plane f64 to local f32 (+0.03 Z overlay lift).
        assert!((lines[0].pos[0] - 0.123).abs() < 1e-4);
        assert!((lines[0].pos[1] - (-0.456)).abs() < 1e-4);
        assert!((lines[0].pos[2] - (0.789 + 0.03)).abs() < 1e-4);
        assert!((lines[1].pos[0] - 5.123).abs() < 1e-4);
        // Remaining vertices are multiple dashed segments for the 5m SUGGEST_MARKING line.
        assert!(lines.len() > 4);
    }

    fn block_on_simple<F: std::future::Future>(fut: F) -> F::Output {
        use std::pin::pin;
        use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};
        fn noop(_: *const ()) {}
        fn clone(p: *const ()) -> RawWaker {
            RawWaker::new(p, &VTABLE)
        }
        static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
        let waker = unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VTABLE)) };
        let mut cx = Context::from_waker(&waker);
        let mut fut = pin!(fut);
        loop {
            if let Poll::Ready(val) = fut.as_mut().poll(&mut cx) {
                return val;
            }
            std::thread::yield_now();
        }
    }

    #[test]
    fn headless_wgpu_renders_demo_corridor_and_3d_overlay_to_non_blank_pixels() {
        let instance = wgpu::Instance::default();
        let Some(adapter) =
            block_on_simple(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: false,
            }))
        else {
            // Skip only if host has zero GPU and zero software Vulkan/llvmpipe adapter.
            return;
        };
        let (device, queue) = block_on_simple(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("pcc_headless_test_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: Default::default(),
            },
            None,
        ))
        .unwrap();

        let cloud = pcc_core::PointCloud::demo_corridor();
        let mut cam = crate::OrbitCamera::default();
        cam.fit_bounds(cloud.bounds.min_local, cloud.bounds.max_local);

        let mut renderer = PointCloudRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);
        // Exercise the real interactive LOD VBO path on the 135k-pt demo cloud.
        renderer.set_lod_budget(10_000);
        renderer.upload_points(&device, &cloud.points);
        assert!(renderer.lod_vertex_buffer.is_some());
        let mut lines = build_ground_grid(cloud.bounds.min_local, cloud.bounds.max_local);
        let slice = SliceBox {
            enabled: true,
            min: [-10.0, -13.5, 0.0],
            max: [10.0, 13.5, 7.5],
        };
        lines.extend(build_slice_box_lines(&slice));
        renderer.upload_lines(&device, &lines);

        let params = RenderParams {
            view_proj: cam.view_proj(320.0 / 240.0),
            viewport_size: [320, 240],
            point_size: 2.5,
            color_mode: ColorMode::AsprsClass,
            highlight_class: None,
            class_mask: u32::MAX,
            interactive_lod: false,
            edl_strength: 0.6,
            use_compute_raster: false,
            z_min: cloud.bounds.min_local[2],
            z_max: cloud.bounds.max_local[2],
            intensity_min: 0.0,
            intensity_max: 1.0,
            intensity_colormap: IntensityColormap::Grayscale,
            hide_sor_outliers: false,
            ortho_edl_scale: 0.0,
            slice,
        };

        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render_offscreen(&device, &queue, &mut encoder, &params);
        queue.submit(Some(encoder.finish()));
        assert_eq!(renderer.render_pass_count(), 1);

        // Identical RenderParams must hit the offscreen render cache (0 extra GPU passes).
        let mut enc_cached = device.create_command_encoder(&Default::default());
        renderer.render_offscreen(&device, &queue, &mut enc_cached, &params);
        queue.submit(Some(enc_cached.finish()));
        assert_eq!(renderer.render_pass_count(), 1);

        // Interactive LOD draw path must invalidate cache and render a valid frame.
        let mut lod_params = params;
        lod_params.interactive_lod = true;
        let mut enc_lod = device.create_command_encoder(&Default::default());
        renderer.render_offscreen(&device, &queue, &mut enc_lod, &lod_params);
        queue.submit(Some(enc_lod.finish()));
        assert_eq!(renderer.render_pass_count(), 2);

        // Re-uploading points or lines must invalidate the offscreen render cache.
        renderer.upload_lines(&device, &lines);
        let mut enc_lines = device.create_command_encoder(&Default::default());
        renderer.render_offscreen(&device, &queue, &mut enc_lines, &params);
        queue.submit(Some(enc_lines.finish()));
        assert_eq!(renderer.render_pass_count(), 3);

        renderer.upload_points(&device, &cloud.points);
        let mut enc_pts = device.create_command_encoder(&Default::default());
        renderer.render_offscreen(&device, &queue, &mut enc_pts, &params);
        queue.submit(Some(enc_pts.finish()));
        assert_eq!(renderer.render_pass_count(), 4);

        let (w, h, rgba) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
        assert_eq!((w, h), (320, 240));
        // Background clear color is dark slate (~37, 41, 48 in sRGB); verify >1,000 foreground pixels drew.
        let non_bg = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > 55 || px[1] > 55 || px[2] > 60)
            .count();
        assert!(
            non_bg > 1_000,
            "expected >1000 rendered point/grid pixels, got {}",
            non_bg
        );

        // Verify GPU Class Spotlight (`highlight_class: Some(15)` for Poles) invalidates cache
        // and dims non-pole points while boosting orange pole pixels.
        let mut spot_params = params;
        spot_params.highlight_class = Some(15);
        spot_params.slice.enabled = false;
        let mut enc2 = device.create_command_encoder(&Default::default());
        renderer.render_offscreen(&device, &queue, &mut enc2, &spot_params);
        queue.submit(Some(enc2.finish()));
        assert_eq!(renderer.render_pass_count(), 5);
        let (_, _, rgba_spot) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
        assert_ne!(rgba, rgba_spot);
        let orange_pixels = rgba_spot
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > 200 && px[1] > 120 && px[2] < 130)
            .count();
        assert!(
            orange_pixels > 50,
            "expected >50 bright orange spotlight pole pixels, got {}",
            orange_pixels
        );

        // Tier 3b: Verify pure-WGSL Compute-Shader Software Rasterizer renders non-blank pixels.
        let mut cs_params = params;
        cs_params.use_compute_raster = true;
        let mut enc_cs = device.create_command_encoder(&Default::default());
        renderer.render_offscreen(&device, &queue, &mut enc_cs, &cs_params);
        queue.submit(Some(enc_cs.finish()));
        let (_, _, rgba_cs) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
        let cs_non_bg = rgba_cs
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > 55 || px[1] > 55 || px[2] > 60)
            .count();
        assert!(
            cs_non_bg > 1_000,
            "expected >1000 compute-rasterized pixels, got {}",
            cs_non_bg
        );
    }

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

        // Storage buffer binding limit (128 MiB default) must cap LOD buffer size strictly <= limit.
        let stride = std::mem::size_of::<CloudPointGpu>() as u64;
        let max_storage_binding: u64 = 128 * 1024 * 1024;
        let max_lod_pts = ((max_storage_binding / stride) as usize).min(INTERACTIVE_LOD_BUDGET);
        assert!((max_lod_pts as u64) * stride <= max_storage_binding);
    }

    #[test]
    fn view_frustum_accepts_visible_aabb_and_culls_behind_camera() {
        let mut cam = crate::OrbitCamera::default();
        cam.focus_on([0.0, 0.0, 0.0], 40.0);
        let frustum = ViewFrustum::from_view_proj(cam.view_proj(16.0 / 9.0));
        assert!(frustum.intersects_aabb([-5.0, -5.0, -5.0], [5.0, 5.0, 5.0]));
        // Box far off to the side/behind camera must be culled.
        assert!(!frustum.intersects_aabb([500.0, 500.0, 500.0], [510.0, 510.0, 510.0]));
    }

    fn readback_texture_rgba(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        w: u32,
        h: u32,
    ) -> Vec<u8> {
        let bytes_per_row = (w * 4).div_ceil(256) * 256;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pcc_test_readback"),
            size: (bytes_per_row * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(enc.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        let mapped = slice.get_mapped_range();
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for row in 0..h {
            let start = (row * bytes_per_row) as usize;
            rgba.extend_from_slice(&mapped[start..start + (w * 4) as usize]);
        }
        rgba
    }

    #[test]
    fn headless_compute_occludes_rear_wall_at_close_zoom_and_edl_adds_depth_contrast() {
        let instance = wgpu::Instance::default();
        let Some(adapter) =
            block_on_simple(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: false,
            }))
        else {
            return;
        };
        let (device, queue) = block_on_simple(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("pcc_headless_regression_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: Default::default(),
            },
            None,
        ))
        .unwrap();

        // Build a sparse red front wall (y = 0) in front of a dense blue rear wall (y = 3.0).
        // Camera looks from (0, -8, 0) toward (0, 0, 0), so y = 0 is closer than y = 3.0.
        let mut pts = Vec::new();
        for ix in -20..=20 {
            for iz in -20..=20 {
                pts.push(CloudPointGpu::new(
                    [ix as f32 * 0.14, 0.0, iz as f32 * 0.14],
                    0.8,
                    [245, 5, 5, 255],
                    6,
                ));
            }
        }
        for ix in -85..=85 {
            for iz in -85..=85 {
                pts.push(CloudPointGpu::new(
                    [ix as f32 * 0.06, 3.0, iz as f32 * 0.06],
                    0.8,
                    [5, 5, 245, 255],
                    6,
                ));
            }
        }

        let mut cam = crate::OrbitCamera::default();
        cam.focus_on([0.0, 0.0, 0.0], 8.0);
        cam.yaw = -std::f32::consts::FRAC_PI_2;
        cam.pitch = 0.0;

        let mut renderer = PointCloudRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);
        renderer.upload_points(&device, &pts);

        // 1. Compute mode must remain active at close-up point_size = 8.0 and prevent blue bleedthrough.
        let params = RenderParams {
            view_proj: cam.view_proj(1.0),
            viewport_size: [160, 160],
            point_size: 8.0,
            color_mode: ColorMode::Rgb,
            highlight_class: None,
            class_mask: u32::MAX,
            interactive_lod: false,
            edl_strength: 0.0,
            use_compute_raster: true,
            z_min: -5.0,
            z_max: 5.0,
            intensity_min: 0.0,
            intensity_max: 1.0,
            intensity_colormap: IntensityColormap::Grayscale,
            hide_sor_outliers: false,
            ortho_edl_scale: 0.0,
            slice: SliceBox::default(),
        };
        let mut enc = device.create_command_encoder(&Default::default());
        renderer.render_offscreen(&device, &queue, &mut enc, &params);
        queue.submit(Some(enc.finish()));
        assert_eq!(
            renderer.compute_pass_count(),
            1,
            "compute rasterizer must stay active at close zoom (point_size=8.0)"
        );

        let (w, h, rgba) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
        let mut red_center = 0usize;
        let mut blue_bleed = 0usize;
        for y in 55..105 {
            for x in 55..105 {
                let i = ((y * w + x) * 4) as usize;
                let (r, g, b) = (rgba[i], rgba[i + 1], rgba[i + 2]);
                if r > 180 && b < 80 && g < 80 {
                    red_center += 1;
                } else if b > 150 && r < 80 {
                    blue_bleed += 1;
                }
            }
        }
        assert!(
            red_center > 2_000,
            "expected solid red front wall, got {}",
            red_center
        );
        assert_eq!(
            blue_bleed, 0,
            "rear blue wall bled through front red wall in compute mode ({} pixels)",
            blue_bleed
        );

        // 2. EDL blit post-pass must darken depth-step edges vs edl_strength=0 without touching sky.
        let blit_target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pcc_test_edl_target"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let blit_view = blit_target.create_view(&Default::default());

        let run_blit = |renderer: &mut PointCloudRenderer, edl: f32| -> Vec<u8> {
            let mut p = params;
            p.edl_strength = edl;
            let mut e = device.create_command_encoder(&Default::default());
            renderer.render_offscreen(&device, &queue, &mut e, &p);
            {
                let mut rpass = e.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("pcc_test_blit_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &blit_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                renderer.blit(&mut rpass);
            }
            queue.submit(Some(e.finish()));
            readback_texture_rgba(&device, &queue, &blit_target, w, h)
        };

        let flat_px = run_blit(&mut renderer, 0.0);
        let edl_px = run_blit(&mut renderer, 0.6);
        assert_ne!(
            flat_px, edl_px,
            "EDL=0.6 must modify depth-step shading vs EDL=0.0"
        );
        // Corner (0, 0) is background sky — EDL must leave it identical.
        assert_eq!(
            &flat_px[0..4],
            &edl_px[0..4],
            "EDL must not alter background sky"
        );
        // Verify EDL darkens crevices (total luminance strictly lower with EDL on).
        let sum_flat: u64 = flat_px
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| p[0] as u64 + p[1] as u64 + p[2] as u64)
            .sum();
        let sum_edl: u64 = edl_px
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| p[0] as u64 + p[1] as u64 + p[2] as u64)
            .sum();
        assert!(
            sum_edl < sum_flat,
            "EDL should darken depth discontinuities"
        );

        // 3. Matrix test: EVERY combination of (use_compute × interactive_lod × edl × point_size)
        // must render cleanly without panics, validation errors, or pipeline mismatch.
        renderer.set_lod_budget(15_000);
        renderer.upload_points(&device, &pts);
        for use_compute in [false, true] {
            for interactive_lod in [false, true] {
                for edl in [0.0f32, 0.6f32] {
                    for pt_px in [2.5f32, 10.0f32] {
                        let before_cs = renderer.compute_pass_count();
                        let mut p = params;
                        p.use_compute_raster = use_compute;
                        p.interactive_lod = interactive_lod;
                        p.edl_strength = edl;
                        p.point_size = pt_px;
                        let mut e = device.create_command_encoder(&Default::default());
                        renderer.render_offscreen(&device, &queue, &mut e, &p);
                        queue.submit(Some(e.finish()));
                        if use_compute {
                            assert_eq!(
                                renderer.compute_pass_count(),
                                before_cs + 1,
                                "Compute must stay active even when interactive_lod={} pt_px={}",
                                interactive_lod,
                                pt_px
                            );
                        }
                        let (_, _, out) =
                            renderer.readback_offscreen_rgba(&device, &queue).unwrap();
                        let non_bg = out
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .filter(|px| px[0] > 60 || px[1] > 60 || px[2] > 60)
                            .count();
                        assert!(
                            non_bg > 1_000,
                            "combo compute={} lod={} edl={} pt={} rendered blank ({} px)",
                            use_compute,
                            interactive_lod,
                            edl,
                            pt_px,
                            non_bg
                        );
                    }
                }
            }
        }

        // 4. Progressive chunk streaming: clear_points + append_point_chunk in 2 halves
        // must invalidate cache and render identically to a single upload_points call.
        let mid = pts.len() / 2;
        renderer.clear_points();
        renderer.append_point_chunk(&device, &pts[..mid]);
        let before_prog = renderer.render_pass_count();
        let mut e1 = device.create_command_encoder(&Default::default());
        renderer.render_offscreen(&device, &queue, &mut e1, &params);
        queue.submit(Some(e1.finish()));
        assert_eq!(renderer.render_pass_count(), before_prog + 1);

        renderer.append_point_chunk(&device, &pts[mid..]);
        let mut e2 = device.create_command_encoder(&Default::default());
        renderer.render_offscreen(&device, &queue, &mut e2, &params);
        queue.submit(Some(e2.finish()));
        assert_eq!(renderer.render_pass_count(), before_prog + 2);
        let (_, _, prog_rgba) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
        let prog_non_bg = prog_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > 60 || px[1] > 60 || px[2] > 60)
            .count();
        assert!(
            prog_non_bg > 2_000,
            "progressive append_point_chunk must render complete cloud (got {})",
            prog_non_bg
        );
        // 5. GPU ASPRS multi-class visibility mask: hiding class 6 (Building) must hide our
        // synthetic red/blue building walls cleanly in both hardware and compute pipelines.
        for use_compute in [false, true] {
            let mut masked = params;
            masked.use_compute_raster = use_compute;
            masked.class_mask = !(1u32 << 6);
            let mut em = device.create_command_encoder(&Default::default());
            renderer.render_offscreen(&device, &queue, &mut em, &masked);
            queue.submit(Some(em.finish()));
            let (_, _, masked_px) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
            let visible_wall_px = masked_px
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| px[0] > 60 || px[1] > 60 || px[2] > 60)
                .count();
            assert_eq!(
                visible_wall_px, 0,
                "hiding class 6 must remove all class-6 wall pixels (compute={})",
                use_compute
            );

            // Positive control: hiding an unrelated class (5) must keep class-6 walls visible.
            let mut keep = params;
            keep.use_compute_raster = use_compute;
            keep.class_mask = !(1u32 << 5);
            let mut ek = device.create_command_encoder(&Default::default());
            renderer.render_offscreen(&device, &queue, &mut ek, &keep);
            queue.submit(Some(ek.finish()));
            let (_, _, kept_px) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
            let kept_wall_px = kept_px
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| px[0] > 60 || px[1] > 60 || px[2] > 60)
                .count();
            assert!(
                kept_wall_px > 2_000,
                "hiding class 5 must preserve class-6 wall pixels (compute={}, got {})",
                use_compute,
                kept_wall_px
            );

            // 6. GPU point_size scaling check: increasing point_size (2.0 -> 8.0) must
            // monotonically expand rendered pixel coverage on sparse points in BOTH pipelines.
            let sparse = vec![
                CloudPointGpu::new([-4.0, 0.0, 0.0], 0.8, [255, 220, 40, 255], 2),
                CloudPointGpu::new([0.0, 0.0, 0.0], 0.8, [255, 220, 40, 255], 2),
                CloudPointGpu::new([4.0, 0.0, 0.0], 0.8, [255, 220, 40, 255], 2),
            ];
            renderer.upload_points(&device, &sparse);
            let mut small_p = params;
            small_p.use_compute_raster = use_compute;
            small_p.point_size = 2.0;
            small_p.class_mask = u32::MAX;
            let mut es = device.create_command_encoder(&Default::default());
            renderer.render_offscreen(&device, &queue, &mut es, &small_p);
            queue.submit(Some(es.finish()));
            let (_, _, small_px) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
            let small_cnt = small_px
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| px[0] > 120 && px[1] > 100)
                .count();

            let mut big_p = small_p;
            big_p.point_size = 8.0;
            let mut eb = device.create_command_encoder(&Default::default());
            renderer.render_offscreen(&device, &queue, &mut eb, &big_p);
            queue.submit(Some(eb.finish()));
            let (_, _, big_px) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
            let big_cnt = big_px
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| px[0] > 120 && px[1] > 100)
                .count();
            assert!(
                small_cnt > 0 && big_cnt > small_cnt * 3,
                "point_size 8.0 must cover >3x more pixels than 2.0 (compute={}, small={}, big={})",
                use_compute,
                small_cnt,
                big_cnt
            );
            // Restore full wall cloud for next loop iteration.
            renderer.upload_points(&device, &pts);
        }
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
            hide_sor_outliers: false,
            ortho_edl_scale: 0.0,
            slice: SliceBox::default(),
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
        assert_eq!(RenderCacheKey::new(&p0, 1), RenderCacheKey::new(&p0, 1));
        assert_ne!(RenderCacheKey::new(&p0, 1), RenderCacheKey::new(&p1, 1));
        assert_ne!(RenderCacheKey::new(&p0, 1), RenderCacheKey::new(&p2, 1));
        assert_ne!(RenderCacheKey::new(&p0, 1), RenderCacheKey::new(&p3, 1));
        assert_ne!(RenderCacheKey::new(&p0, 1), RenderCacheKey::new(&p4, 1));
        assert_ne!(RenderCacheKey::new(&p0, 1), RenderCacheKey::new(&p5, 1));
        assert_eq!(pack_render_flags(IntensityColormap::Grayscale, false), 0);
        assert_eq!(pack_render_flags(IntensityColormap::Paint, false), 1);
        assert_eq!(pack_render_flags(IntensityColormap::Ironbow, true), 0x102);

        // Edge cases must never panic even when raw min is within 0.001 of 1.0 or non-finite.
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

    #[test]
    fn headless_intensity_colormaps_sor_hide_and_ortho_edl() {
        let instance = wgpu::Instance::default();
        let Some(adapter) =
            block_on_simple(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: false,
            }))
        else {
            return;
        };
        let Ok((device, queue)) =
            block_on_simple(adapter.request_device(&wgpu::DeviceDescriptor::default(), None))
        else {
            return;
        };

        let mut inlier = CloudPointGpu::new([0.0, 0.0, 0.0], 0.55, [200, 200, 200, 255], 11);
        let mut outlier = CloudPointGpu::new([2.5, 0.0, 0.5], 0.9, [255, 40, 40, 255], 11);
        outlier.set_sor_outlier(true);
        inlier.set_sor_outlier(false);

        let mut renderer = PointCloudRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);
        renderer.upload_points(&device, &[inlier, outlier]);

        let mut cam = crate::OrbitCamera {
            target: Vec3::new(0.0, 0.0, 0.0),
            distance: 10.0,
            ..Default::default()
        };
        cam.set_top_ortho_view();

        let render_center = |renderer: &mut PointCloudRenderer,
                             cmap: IntensityColormap,
                             hide_sor: bool,
                             use_compute: bool,
                             edl: f32|
         -> (Vec<u8>, [u8; 3]) {
            let params = RenderParams {
                view_proj: cam.view_proj(1.0),
                viewport_size: [96, 96],
                point_size: 12.0,
                color_mode: ColorMode::Intensity,
                highlight_class: None,
                class_mask: u32::MAX,
                interactive_lod: false,
                edl_strength: edl,
                use_compute_raster: use_compute,
                z_min: -1.0,
                z_max: 2.0,
                intensity_min: 0.0,
                intensity_max: 1.0,
                intensity_colormap: cmap,
                hide_sor_outliers: hide_sor,
                ortho_edl_scale: cam.ortho_edl_scale(),
                slice: SliceBox::default(),
            };
            let mut enc = device.create_command_encoder(&Default::default());
            renderer.render_offscreen(&device, &queue, &mut enc, &params);
            queue.submit(Some(enc.finish()));
            let (_w, _h, rgba) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
            let idx = (48 * 96 + 48) * 4;
            let rgb = [rgba[idx], rgba[idx + 1], rgba[idx + 2]];
            (rgba, rgb)
        };

        for use_compute in [false, true] {
            let (_fb_g, gray) = render_center(
                &mut renderer,
                IntensityColormap::Grayscale,
                false,
                use_compute,
                0.0,
            );
            let (_fb_p, paint) = render_center(
                &mut renderer,
                IntensityColormap::Paint,
                false,
                use_compute,
                0.0,
            );
            let (_fb_i, iron) = render_center(
                &mut renderer,
                IntensityColormap::Ironbow,
                false,
                use_compute,
                0.0,
            );
            assert_ne!(
                gray, paint,
                "paint ramp must differ from grayscale (compute={})",
                use_compute
            );
            assert_ne!(
                gray, iron,
                "ironbow ramp must differ from grayscale (compute={})",
                use_compute
            );
            assert_ne!(
                paint, iron,
                "ironbow ramp must differ from paint (compute={})",
                use_compute
            );

            // SOR hide removes outlier bright pixel cluster while keeping inlier at center.
            let (fb_all, _) = render_center(
                &mut renderer,
                IntensityColormap::Grayscale,
                false,
                use_compute,
                0.6,
            );
            let (fb_sor, center_sor) = render_center(
                &mut renderer,
                IntensityColormap::Grayscale,
                true,
                use_compute,
                0.6,
            );
            let bright_px = |buf: &[u8]| -> usize {
                buf.as_chunks::<4>()
                    .0
                    .iter()
                    .filter(|p| p[0] > 80 || p[1] > 80 || p[2] > 80)
                    .count()
            };
            assert!(
                bright_px(&fb_sor) < bright_px(&fb_all),
                "hide_sor_outliers must drop flagged pixels (compute={}, all={}, sor={})",
                use_compute,
                bright_px(&fb_all),
                bright_px(&fb_sor)
            );
            assert!(
                center_sor[0] > 40,
                "inlier center pixel must stay visible with ortho EDL (compute={}, rgb={:?})",
                use_compute,
                center_sor
            );

            // Paint mid-range (0.55) has blue >= red (cyan-white), Ironbow has red > blue (warm).
            assert!(
                paint[2] >= paint[0],
                "paint ramp mid-value should lean cyan-white (compute={}, rgb={:?})",
                use_compute,
                paint
            );
            assert!(
                iron[0] > iron[2],
                "ironbow ramp mid-value should lean warm orange/magenta (compute={}, rgb={:?})",
                use_compute,
                iron
            );

            // Ortho EDL must measurably darken lower-step pixels adjacent to a 4m higher neighbor
            // during the fullscreen `blit` post-pass (`fs_blit`).
            let lo_pt = CloudPointGpu::new([0.0, 0.0, 0.0], 0.8, [220, 220, 220, 255], 11);
            let hi_pt = CloudPointGpu::new([0.9, 0.0, 4.0], 0.8, [220, 220, 220, 255], 11);
            renderer.upload_points(&device, &[lo_pt, hi_pt]);
            let blit_target = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("pcc_test_ortho_edl_target"),
                size: wgpu::Extent3d {
                    width: 96,
                    height: 96,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let blit_view = blit_target.create_view(&Default::default());
            let run_ortho_blit = |renderer: &mut PointCloudRenderer, edl: f32| -> Vec<u8> {
                let p = RenderParams {
                    view_proj: cam.view_proj(1.0),
                    viewport_size: [96, 96],
                    point_size: 12.0,
                    color_mode: ColorMode::Intensity,
                    highlight_class: None,
                    class_mask: u32::MAX,
                    interactive_lod: false,
                    edl_strength: edl,
                    use_compute_raster: use_compute,
                    z_min: -1.0,
                    z_max: 5.0,
                    intensity_min: 0.0,
                    intensity_max: 1.0,
                    intensity_colormap: IntensityColormap::Grayscale,
                    hide_sor_outliers: false,
                    ortho_edl_scale: cam.ortho_edl_scale(),
                    slice: SliceBox::default(),
                };
                let mut enc = device.create_command_encoder(&Default::default());
                renderer.render_offscreen(&device, &queue, &mut enc, &p);
                {
                    let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("pcc_test_ortho_blit_pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &blit_view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    renderer.blit(&mut rpass);
                }
                queue.submit(Some(enc.finish()));
                readback_texture_rgba(&device, &queue, &blit_target, 96, 96)
            };
            let fb_no_edl = run_ortho_blit(&mut renderer, 0.0);
            let fb_edl = run_ortho_blit(&mut renderer, 0.6);
            let luma_sum = |buf: &[u8]| -> u64 {
                buf.as_chunks::<4>()
                    .0
                    .iter()
                    .filter(|p| p[0] > 80)
                    .map(|p| p[0] as u64)
                    .sum()
            };
            let min_lit = |buf: &[u8]| -> u8 {
                buf.as_chunks::<4>()
                    .0
                    .iter()
                    .filter(|p| p[0] > 60)
                    .map(|p| p[0])
                    .min()
                    .unwrap_or(255)
            };
            assert!(
                luma_sum(&fb_edl) < luma_sum(&fb_no_edl) && min_lit(&fb_edl) < min_lit(&fb_no_edl),
                "ortho EDL must darken lower step adjacent to higher neighbor (compute={}, sum {} vs {}, min {} vs {})",
                use_compute,
                luma_sum(&fb_edl),
                luma_sum(&fb_no_edl),
                min_lit(&fb_edl),
                min_lit(&fb_no_edl)
            );
            renderer.upload_points(&device, &[inlier, outlier]);
        }
    }
}
