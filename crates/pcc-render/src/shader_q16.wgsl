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

struct ChunkQ16Uniform {
    origin: vec4<f32>,
    scale: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u: Uniforms;
@group(1) @binding(0)
var<uniform> cq: ChunkQ16Uniform;
@group(1) @binding(1)
var<storage, read> aux_u32: array<u32>;

struct PointInstanceQ16 {
    @location(0) packed: vec3<u32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec3<f32>,
    @location(1) quad_uv: vec2<f32>,
};

fn asprs_color(cls: u32) -> vec3<f32> {
    switch cls {
        case 2u:  { return vec3<f32>(0.68, 0.55, 0.38); }
        case 3u:  { return vec3<f32>(0.42, 0.72, 0.36); }
        case 4u:  { return vec3<f32>(0.25, 0.62, 0.28); }
        case 5u:  { return vec3<f32>(0.14, 0.48, 0.22); }
        case 6u:  { return vec3<f32>(0.88, 0.34, 0.28); }
        case 9u:  { return vec3<f32>(0.20, 0.55, 0.90); }
        case 11u: { return vec3<f32>(0.36, 0.40, 0.48); }
        case 14u: { return vec3<f32>(0.96, 0.78, 0.20); }
        case 15u: { return vec3<f32>(0.95, 0.52, 0.14); }
        default:  { return vec3<f32>(0.72, 0.76, 0.82); }
    }
}

fn elevation_ramp(t: f32) -> vec3<f32> {
    let x = clamp(t, 0.0, 1.0);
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
        if (x < 0.25) {
            col = mix(vec3<f32>(0.02, 0.03, 0.05), vec3<f32>(0.08, 0.14, 0.22), x / 0.25);
        } else if (x < 0.65) {
            col = mix(vec3<f32>(0.08, 0.52, 0.80), vec3<f32>(0.96, 0.98, 0.85), (x - 0.25) / 0.40);
        } else {
            col = mix(vec3<f32>(0.96, 0.98, 0.85), vec3<f32>(1.00, 0.72, 0.14), (x - 0.65) / 0.35);
        }
    } else if (cmap == 2u) {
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

@vertex
fn vs_points_q16(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32, inst: PointInstanceQ16) -> VsOut {
    var out: VsOut;
    let w0 = inst.packed.x;
    let w1 = inst.packed.y;
    let w2 = inst.packed.z;
    let cls_check = (w2 >> 24u) & 0x7Fu;
    if ((u.class_mask & (1u << min(cls_check, 31u))) == 0u) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.color = vec3<f32>(0.0);
        out.quad_uv = vec2<f32>(0.0);
        return out;
    }
    if ((u.render_flags & 0x100u) != 0u && (w2 & 0x80000000u) != 0u) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.color = vec3<f32>(0.0);
        out.quad_uv = vec2<f32>(0.0);
        return out;
    }
    let pos = cq.origin.xyz + vec3<f32>(f32(w0 & 0xFFFFu), f32(w0 >> 16u), f32(w1 & 0xFFFFu)) * cq.scale.xyz;
    if (u.slice_enabled != 0u) {
        if (pos.x < u.slice_min.x || pos.x > u.slice_max.x ||
            pos.y < u.slice_min.y || pos.y > u.slice_max.y ||
            pos.z < u.slice_min.z || pos.z > u.slice_max.z) {
            out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
            out.color = vec3<f32>(0.0);
            out.quad_uv = vec2<f32>(0.0);
            return out;
        }
    }

    var corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.7320508, -1.0),
        vec2<f32>( 1.7320508, -1.0),
        vec2<f32>( 0.0,        2.0),
    );
    let corner = corners[vid];
    let clip = u.view_proj * vec4<f32>(pos, 1.0);
    let intensity = f32(w1 >> 16u) / 65535.0;
    let spotlight_on = u.highlight_class != 0xFFFFFFFFu;
    let is_spotlight = spotlight_on && (cls_check == u.highlight_class);
    let size_mul = select(select(1.0, 0.78, spotlight_on), 1.85, is_spotlight);
    let pixel_offset = corner * ((u.point_size * size_mul) / max(u.viewport_size, vec2<f32>(1.0)));
    out.clip_pos = vec4<f32>(clip.xy + pixel_offset * clip.w, clip.z, clip.w);
    out.quad_uv = corner;

    var base_color: vec3<f32>;
    if (u.color_mode == 0u) {
        base_color = unpack4x8unorm(w2).rgb;
    } else if (u.color_mode == 1u) {
        let span = max(u.intensity_max - u.intensity_min, 0.001);
        let t = clamp((intensity - u.intensity_min) / span, 0.0, 1.0);
        base_color = intensity_ramp(t, u.render_flags & 0xFFu);
    } else if (u.color_mode == 2u) {
        let denom = max(u.z_max - u.z_min, 0.001);
        base_color = elevation_ramp((pos.z - u.z_min) / denom);
    } else if (u.color_mode == 4u) {
        let aux_idx = min(iid, arrayLength(&aux_u32) - 1u);
        base_color = scalar_color_from_u32(aux_u32[aux_idx]);
    } else {
        base_color = asprs_color(cls_check);
    }

    if (spotlight_on) {
        if (is_spotlight) {
            out.color = clamp(asprs_color(cls_check) * 1.25 + vec3<f32>(0.08, 0.04, 0.0), vec3<f32>(0.0), vec3<f32>(1.0));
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
    return vec4<f32>(in.color * (1.0 - 0.18 * r2), 1.0);
}

@fragment
fn fs_points_fast(in: VsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}
