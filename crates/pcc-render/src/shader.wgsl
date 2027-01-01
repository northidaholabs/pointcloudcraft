struct Uniforms {
    view_proj: mat4x4<f32>,
    viewport_size: vec2<f32>,
    point_size: f32,
    color_mode: u32,
    z_min: f32,
    z_max: f32,
    slice_enabled: u32,
    highlight_class: u32,
    slice_min: vec4<f32>,
    slice_max: vec4<f32>,
    class_mask: u32,
    intensity_min: f32,
    intensity_max: f32,
    render_flags: u32,
    scalar_min: f32,
    scalar_max: f32,
    scalar_colormap: u32,
    scalar_flags: u32,
};

@group(0) @binding(0)
var<uniform> u: Uniforms;
@group(1) @binding(0)
var<storage, read> aux_u32: array<u32>;

struct PointInstance {
    @location(0) pos: vec3<f32>,
    @location(1) rgba: vec4<f32>,
    @location(2) packed_ic: u32,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec3<f32>,
    @location(1) quad_uv: vec2<f32>,
};

fn asprs_color(cls: u32) -> vec3<f32> {
    switch cls {
        case 2u:  { return vec3<f32>(0.68, 0.55, 0.38); } // Ground
        case 3u:  { return vec3<f32>(0.42, 0.72, 0.36); } // Low Veg
        case 4u:  { return vec3<f32>(0.25, 0.62, 0.28); } // Med Veg
        case 5u:  { return vec3<f32>(0.14, 0.48, 0.22); } // High Veg
        case 6u:  { return vec3<f32>(0.88, 0.34, 0.28); } // Building
        case 9u:  { return vec3<f32>(0.20, 0.55, 0.90); } // Water
        case 11u: { return vec3<f32>(0.36, 0.40, 0.48); } // Road Surface
        case 14u: { return vec3<f32>(0.96, 0.78, 0.20); } // Wire / Conductor
        case 15u: { return vec3<f32>(0.95, 0.52, 0.14); } // Pole / Tower
        default:  { return vec3<f32>(0.72, 0.76, 0.82); } // Unclassified
    }
}

fn elevation_ramp(t: f32) -> vec3<f32> {
    let x = clamp(t, 0.0, 1.0);
    // Crisp turbo-inspired perceptual ramp
    let r = clamp(1.5 - abs(4.0 * x - 3.0), 0.0, 1.0);
    let g = clamp(1.5 - abs(4.0 * x - 2.0), 0.0, 1.0);
    let b = clamp(1.5 - abs(4.0 * x - 1.0), 0.0, 1.0);
    return vec3<f32>(r, g, b);
}

fn intensity_ramp(t: f32, cmap: u32) -> vec3<f32> {
    let x = clamp(t, 0.0, 1.0);
    let v = mix(0.05, 1.0, x);
    var col = vec3<f32>(v, v, v);
    if (cmap == 1u) {
        // Paint: suppress dark asphalt below 0.25, pop road markings in continuous cyan -> pale -> amber.
        if (x < 0.25) {
            col = mix(vec3<f32>(0.02, 0.03, 0.05), vec3<f32>(0.08, 0.14, 0.22), x / 0.25);
        } else if (x < 0.65) {
            col = mix(vec3<f32>(0.08, 0.52, 0.80), vec3<f32>(0.96, 0.98, 0.85), (x - 0.25) / 0.40);
        } else {
            col = mix(vec3<f32>(0.96, 0.98, 0.85), vec3<f32>(1.00, 0.72, 0.14), (x - 0.65) / 0.35);
        }
    } else if (cmap == 2u) {
        // Ironbow: dark indigo -> magenta -> orange -> bright yellow-white.
        if (x < 0.33) {
            col = mix(vec3<f32>(0.06, 0.02, 0.18), vec3<f32>(0.48, 0.08, 0.52), x / 0.33);
        } else if (x < 0.66) {
            col = mix(vec3<f32>(0.48, 0.08, 0.52), vec3<f32>(0.94, 0.42, 0.12), (x - 0.33) / 0.33);
        } else {
            col = mix(vec3<f32>(0.94, 0.42, 0.12), vec3<f32>(1.00, 0.97, 0.76), (x - 0.66) / 0.34);
        }
    }
    return col;
}

fn scalar_colormap(t: f32, cmap: u32) -> vec3<f32> {
    let x = clamp(t, 0.0, 1.0);
    if (cmap == 4u) {
        return mix(vec3<f32>(24.0, 24.0, 24.0), vec3<f32>(245.0, 245.0, 245.0), x) / 255.0;
    }
    var c0: vec3<f32>;
    var c1: vec3<f32>;
    var c2: vec3<f32>;
    var c3: vec3<f32>;
    var c4: vec3<f32>;
    if (cmap == 1u) {
        c0 = vec3<f32>(0.0, 34.0, 78.0);
        c1 = vec3<f32>(42.0, 63.0, 108.0);
        c2 = vec3<f32>(109.0, 111.0, 114.0);
        c3 = vec3<f32>(179.0, 167.0, 114.0);
        c4 = vec3<f32>(253.0, 231.0, 55.0);
    } else if (cmap == 2u) {
        c0 = vec3<f32>(48.0, 18.0, 59.0);
        c1 = vec3<f32>(40.0, 188.0, 235.0);
        c2 = vec3<f32>(164.0, 252.0, 60.0);
        c3 = vec3<f32>(251.0, 126.0, 33.0);
        c4 = vec3<f32>(122.0, 4.0, 3.0);
    } else if (cmap == 3u) {
        c0 = vec3<f32>(20.0, 65.0, 220.0);
        c1 = vec3<f32>(40.0, 185.0, 240.0);
        c2 = vec3<f32>(225.0, 232.0, 228.0);
        c3 = vec3<f32>(245.0, 185.0, 50.0);
        c4 = vec3<f32>(235.0, 48.0, 60.0);
    } else {
        c0 = vec3<f32>(68.0, 1.0, 84.0);
        c1 = vec3<f32>(59.0, 82.0, 139.0);
        c2 = vec3<f32>(33.0, 145.0, 140.0);
        c3 = vec3<f32>(94.0, 201.0, 98.0);
        c4 = vec3<f32>(253.0, 231.0, 37.0);
    }
    var rgb: vec3<f32>;
    if (x <= 0.25) {
        rgb = mix(c0, c1, x / 0.25);
    } else if (x <= 0.5) {
        rgb = mix(c1, c2, (x - 0.25) / 0.25);
    } else if (x <= 0.75) {
        rgb = mix(c2, c3, (x - 0.5) / 0.25);
    } else {
        rgb = mix(c3, c4, (x - 0.75) / 0.25);
    }
    return rgb / 255.0;
}

fn scalar_color_from_u32(aux_raw: u32) -> vec3<f32> {
    if (aux_raw == 0x7FC00001u) {
        return vec3<f32>(80.0 / 255.0, 84.0 / 255.0, 92.0 / 255.0);
    }
    let v = bitcast<f32>(aux_raw);
    let span = max(u.scalar_max - u.scalar_min, 1e-12);
    let t = clamp((v - u.scalar_min) / span, 0.0, 1.0);
    return scalar_colormap(t, u.scalar_colormap);
}

@vertex
fn vs_points(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
    inst: PointInstance,
) -> VsOut {
    var out: VsOut;

    // GPU-side ASPRS class visibility filter (32-bit mask for classes 0..=31)
    let cls_check = inst.packed_ic & 0xFFu;
    if ((u.class_mask & (1u << min(cls_check, 31u))) == 0u) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.color = vec3<f32>(0.0);
        out.quad_uv = vec2<f32>(0.0);
        return out;
    }

    // GPU-side Statistical Outlier Removal (SOR) filter (bit 8 in both render_flags & packed_ic)
    if ((u.render_flags & 0x100u) != 0u && (inst.packed_ic & 0x100u) != 0u) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.color = vec3<f32>(0.0);
        out.quad_uv = vec2<f32>(0.0);
        return out;
    }

    // GPU-side real-time cross-section box clipping
    if (u.slice_enabled != 0u) {
        if (inst.pos.x < u.slice_min.x || inst.pos.x > u.slice_max.x ||
            inst.pos.y < u.slice_min.y || inst.pos.y > u.slice_max.y ||
            inst.pos.z < u.slice_min.z || inst.pos.z > u.slice_max.z) {
            out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
            out.color = vec3<f32>(0.0);
            out.quad_uv = vec2<f32>(0.0);
            return out;
        }
    }

    // Single circumscribing equilateral triangle around unit circle (3 verts vs 6-vert quad = 2x less VS work).
    var corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.7320508, -1.0),
        vec2<f32>( 1.7320508, -1.0),
        vec2<f32>( 0.0,        2.0),
    );
    let corner = corners[vid];
    let clip = u.view_proj * vec4<f32>(inst.pos, 1.0);
    let intensity = f32(inst.packed_ic >> 16u) / 65535.0;
    let classification = inst.packed_ic & 0xFFu;
    let spotlight_on = u.highlight_class != 0xFFFFFFFFu;
    let is_spotlight = spotlight_on && (classification == u.highlight_class);
    let size_mul = select(select(1.0, 0.78, spotlight_on), 1.85, is_spotlight);
    let pixel_offset = corner * ((u.point_size * size_mul) / max(u.viewport_size, vec2<f32>(1.0)));
    out.clip_pos = vec4<f32>(clip.xy + pixel_offset * clip.w, clip.z, clip.w);
    out.quad_uv = corner;

    var base_color: vec3<f32>;
    if (u.color_mode == 0u) {
        base_color = inst.rgba.rgb;
    } else if (u.color_mode == 1u) {
        let span = max(u.intensity_max - u.intensity_min, 0.001);
        let t = clamp((intensity - u.intensity_min) / span, 0.0, 1.0);
        base_color = intensity_ramp(t, u.render_flags & 0xFFu);
    } else if (u.color_mode == 2u) {
        let denom = max(u.z_max - u.z_min, 0.001);
        base_color = elevation_ramp((inst.pos.z - u.z_min) / denom);
    } else if (u.color_mode == 4u) {
        let aux_idx = min(iid, arrayLength(&aux_u32) - 1u);
        base_color = scalar_color_from_u32(aux_u32[aux_idx]);
    } else {
        base_color = asprs_color(classification);
    }

    if (spotlight_on) {
        if (is_spotlight) {
            out.color = clamp(asprs_color(classification) * 1.25 + vec3<f32>(0.08, 0.04, 0.0), vec3<f32>(0.0), vec3<f32>(1.0));
        } else {
            let luma = dot(base_color, vec3<f32>(0.299, 0.587, 0.114));
            out.color = vec3<f32>(luma * 0.20 + 0.03, luma * 0.22 + 0.04, luma * 0.26 + 0.05);
        }
    } else {
        out.color = base_color;
    }
    return out;
}

@fragment
fn fs_points(in: VsOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.quad_uv, in.quad_uv);
    if (r2 > 1.0) {
        discard;
    }
    // Subtle spherical shading on splat for crisp visual separation
    let shade = 1.0 - 0.18 * r2;
    return vec4<f32>(in.color * shade, 1.0);
}

// Fast path without `discard` for small splats (<= 2.5 px), preserving hardware Early-Z rejection.
@fragment
fn fs_points_fast(in: VsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}

// 3D Line overlay pass (ground reference grid, CAD polylines, cyan slice box).
struct LineVertex {
    @location(0) pos: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct LineOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_lines(v: LineVertex) -> LineOut {
    var out: LineOut;
    out.clip_pos = u.view_proj * vec4<f32>(v.pos, 1.0);
    out.color = v.color;
    return out;
}

@fragment
fn fs_lines(in: LineOut) -> @location(0) vec4<f32> {
    return in.color;
}

// Fullscreen blit + Eye-Dome Lighting (EDL) depth-contrast post-pass.
struct BlitUniforms {
    edl_strength: f32,
    tex_width: f32,
    tex_height: f32,
    ortho_edl_scale: f32,
};

@group(0) @binding(0)
var blit_tex: texture_2d<f32>;
@group(0) @binding(1)
var blit_sampler: sampler;
@group(0) @binding(2)
var depth_tex: texture_depth_2d;
@group(0) @binding(3)
var<uniform> blit_u: BlitUniforms;

struct BlitOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_blit(@builtin(vertex_index) vid: u32) -> BlitOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>( 3.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let p = positions[vid];
    var out: BlitOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@fragment
fn fs_blit(in: BlitOut) -> @location(0) vec4<f32> {
    let col = textureSample(blit_tex, blit_sampler, in.uv);
    if (blit_u.edl_strength <= 0.001) {
        return col;
    }
    let max_c = vec2<i32>(max(i32(blit_u.tex_width) - 1, 0), max(i32(blit_u.tex_height) - 1, 0));
    let px = clamp(vec2<i32>(in.uv * vec2<f32>(blit_u.tex_width, blit_u.tex_height)), vec2<i32>(0), max_c);
    let d_c = textureLoad(depth_tex, px, 0);
    if (d_c >= 0.9999) {
        return col;
    }
    // Single loop with branchless depth-diff mix avoids NVIDIA glvkspirv compiler crash
    // when textureLoad sits inside a uniform if/else block.
    // ortho_edl_scale > 0 signals linear orthographic depth AND supplies world-normalized gain.
    let log_c = -log2(max(1.0 - d_c, 1e-6));
    let ortho_t = step(1e-4, blit_u.ortho_edl_scale);
    let offsets = array<vec2<i32>, 4>(
        vec2<i32>(-1,  0),
        vec2<i32>( 1,  0),
        vec2<i32>( 0, -1),
        vec2<i32>( 0,  1),
    );
    var response = 0.0;
    for (var i = 0; i < 4; i = i + 1) {
        let np = clamp(px + offsets[i], vec2<i32>(0), max_c);
        let d_n = textureLoad(depth_tex, np, 0);
        if (d_n < 0.9999) {
            let log_n = -log2(max(1.0 - d_n, 1e-6));
            let persp_diff = log_c - log_n;
            let ortho_diff = (d_c - d_n) * blit_u.ortho_edl_scale;
            response += max(0.0, mix(persp_diff, ortho_diff, ortho_t));
        }
    }
    let shade = exp(-blit_u.edl_strength * 2.2 * response);
    return vec4<f32>(col.rgb * clamp(shade, 0.25, 1.0), col.a);
}
