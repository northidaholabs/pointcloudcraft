// Pure-WGSL Compute-Shader Software Point Rasterizer (Potree 2.0 / Schütz method).
// Uses standard 32-bit atomicMin + two-pass depth/color resolve so it runs identically
// across Windows DX12/Vulkan, macOS Metal, and Linux Vulkan with zero optional extensions.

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
};

struct ChunkMeta {
    point_count: u32,
    fb_width: u32,
    fb_height: u32,
    _pad: u32,
};

@group(0) @binding(0)
var<uniform> u: Uniforms;
@group(0) @binding(1)
var<uniform> fb_info: ChunkMeta;
@group(0) @binding(2)
var<storage, read_write> fb_depth: array<atomic<u32>>;
@group(0) @binding(3)
var<storage, read_write> fb_color: array<u32>;
@group(1) @binding(0)
var<storage, read> points_raw: array<u32>;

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

@compute @workgroup_size(256)
fn cs_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = fb_info.fb_width * fb_info.fb_height;
    if (idx >= total) {
        return;
    }
    atomicStore(&fb_depth[idx], 0xFFFFFFFFu);
    fb_color[idx] = 0u;
}

@compute @workgroup_size(256)
fn cs_depth(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let point_count = arrayLength(&points_raw) / 5u;
    if (idx >= point_count) {
        return;
    }
    let base = idx * 5u;
    let pos = vec3<f32>(
        bitcast<f32>(points_raw[base + 0u]),
        bitcast<f32>(points_raw[base + 1u]),
        bitcast<f32>(points_raw[base + 2u]),
    );
    if (u.slice_enabled != 0u) {
        if (pos.x < u.slice_min.x || pos.x > u.slice_max.x ||
            pos.y < u.slice_min.y || pos.y > u.slice_max.y ||
            pos.z < u.slice_min.z || pos.z > u.slice_max.z) {
            return;
        }
    }
    let clip = u.view_proj * vec4<f32>(pos, 1.0);
    if (clip.w <= 0.0001) {
        return;
    }
    let ndc = clip.xyz / clip.w;
    if (ndc.x < -1.0 || ndc.x > 1.0 || ndc.y < -1.0 || ndc.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return;
    }
    let px = i32(clamp((ndc.x * 0.5 + 0.5) * f32(fb_info.fb_width), 0.0, f32(fb_info.fb_width - 1u)));
    let py = i32(clamp((0.5 - ndc.y * 0.5) * f32(fb_info.fb_height), 0.0, f32(fb_info.fb_height - 1u)));
    let depth_u32 = u32(clamp(ndc.z, 0.0, 1.0) * 4294967040.0);
    let r = i32(clamp(floor(u.point_size * 0.5), 0.0, 2.0));
    let r2 = r * r;
    let max_x = i32(fb_info.fb_width) - 1;
    let max_y = i32(fb_info.fb_height) - 1;
    for (var dy = -r; dy <= r; dy = dy + 1) {
        let ny = py + dy;
        if (ny < 0 || ny > max_y) {
            continue;
        }
        for (var dx = -r; dx <= r; dx = dx + 1) {
            if (r > 0 && dx * dx + dy * dy > r2 + 1) {
                continue;
            }
            let nx = px + dx;
            if (nx < 0 || nx > max_x) {
                continue;
            }
            atomicMin(&fb_depth[u32(ny) * fb_info.fb_width + u32(nx)], depth_u32);
        }
    }
}

@compute @workgroup_size(256)
fn cs_color(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let point_count = arrayLength(&points_raw) / 5u;
    if (idx >= point_count) {
        return;
    }
    let base = idx * 5u;
    let pos = vec3<f32>(
        bitcast<f32>(points_raw[base + 0u]),
        bitcast<f32>(points_raw[base + 1u]),
        bitcast<f32>(points_raw[base + 2u]),
    );
    if (u.slice_enabled != 0u) {
        if (pos.x < u.slice_min.x || pos.x > u.slice_max.x ||
            pos.y < u.slice_min.y || pos.y > u.slice_max.y ||
            pos.z < u.slice_min.z || pos.z > u.slice_max.z) {
            return;
        }
    }
    let clip = u.view_proj * vec4<f32>(pos, 1.0);
    if (clip.w <= 0.0001) {
        return;
    }
    let ndc = clip.xyz / clip.w;
    if (ndc.x < -1.0 || ndc.x > 1.0 || ndc.y < -1.0 || ndc.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return;
    }
    let px = i32(clamp((ndc.x * 0.5 + 0.5) * f32(fb_info.fb_width), 0.0, f32(fb_info.fb_width - 1u)));
    let py = i32(clamp((0.5 - ndc.y * 0.5) * f32(fb_info.fb_height), 0.0, f32(fb_info.fb_height - 1u)));
    let depth_u32 = u32(clamp(ndc.z, 0.0, 1.0) * 4294967040.0);
    let r = i32(clamp(floor(u.point_size * 0.5), 0.0, 2.0));
    let r2 = r * r;
    let max_x = i32(fb_info.fb_width) - 1;
    let max_y = i32(fb_info.fb_height) - 1;

    // Quick visibility check before unpacking color attributes.
    var any_visible = false;
    for (var dy = -r; dy <= r; dy = dy + 1) {
        let ny = py + dy;
        if (ny < 0 || ny > max_y) {
            continue;
        }
        for (var dx = -r; dx <= r; dx = dx + 1) {
            if (r > 0 && dx * dx + dy * dy > r2 + 1) {
                continue;
            }
            let nx = px + dx;
            if (nx < 0 || nx > max_x) {
                continue;
            }
            if (atomicLoad(&fb_depth[u32(ny) * fb_info.fb_width + u32(nx)]) == depth_u32) {
                any_visible = true;
            }
        }
    }
    if (!any_visible) {
        return;
    }

    let rgba = unpack4x8unorm(points_raw[base + 3u]);
    let packed_ic = points_raw[base + 4u];
    let intensity = f32(packed_ic >> 16u) / 65535.0;
    let classification = packed_ic & 0xFFu;

    var base_color: vec3<f32>;
    if (u.color_mode == 0u) {
        base_color = rgba.rgb;
    } else if (u.color_mode == 1u) {
        let v = clamp(intensity, 0.05, 1.0);
        base_color = vec3<f32>(v, v, v);
    } else if (u.color_mode == 2u) {
        let denom = max(u.z_max - u.z_min, 0.001);
        base_color = elevation_ramp((pos.z - u.z_min) / denom);
    } else {
        base_color = asprs_color(classification);
    }

    var final_col = base_color;
    let spotlight_on = u.highlight_class != 0xFFFFFFFFu;
    if (spotlight_on) {
        if (classification == u.highlight_class) {
            final_col = clamp(asprs_color(classification) * 1.25 + vec3<f32>(0.08, 0.04, 0.0), vec3<f32>(0.0), vec3<f32>(1.0));
        } else {
            let luma = dot(base_color, vec3<f32>(0.299, 0.587, 0.114));
            final_col = vec3<f32>(luma * 0.20 + 0.03, luma * 0.22 + 0.04, luma * 0.26 + 0.05);
        }
    }
    let packed_col = pack4x8unorm(vec4<f32>(final_col, 1.0));
    for (var dy = -r; dy <= r; dy = dy + 1) {
        let ny = py + dy;
        if (ny < 0 || ny > max_y) {
            continue;
        }
        for (var dx = -r; dx <= r; dx = dx + 1) {
            if (r > 0 && dx * dx + dy * dy > r2 + 1) {
                continue;
            }
            let nx = px + dx;
            if (nx < 0 || nx > max_x) {
                continue;
            }
            let pix = u32(ny) * fb_info.fb_width + u32(nx);
            if (atomicLoad(&fb_depth[pix]) == depth_u32) {
                fb_color[pix] = packed_col;
            }
        }
    }
}

// Resolve pass: reads compute storage buffers into offscreen color + Depth32Float textures
// so EDL and 3D CAD/grid vector overlays work identically on top of compute rasterization.
@group(0) @binding(0)
var<uniform> res_meta: ChunkMeta;
@group(0) @binding(1)
var<storage, read> res_depth: array<u32>;
@group(0) @binding(2)
var<storage, read> res_color: array<u32>;

struct ResolveOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct FragResolve {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@vertex
fn vs_resolve(@builtin(vertex_index) vid: u32) -> ResolveOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>( 3.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let p = positions[vid];
    var out: ResolveOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@fragment
fn fs_resolve(in: ResolveOut) -> FragResolve {
    let px = u32(clamp(in.uv.x * f32(res_meta.fb_width), 0.0, f32(res_meta.fb_width - 1u)));
    let py = u32(clamp(in.uv.y * f32(res_meta.fb_height), 0.0, f32(res_meta.fb_height - 1u)));
    let pix = py * res_meta.fb_width + px;
    let d_u32 = res_depth[pix];
    var out: FragResolve;
    if (d_u32 == 0xFFFFFFFFu) {
        out.color = vec4<f32>(0.018, 0.022, 0.030, 1.0);
        out.depth = 1.0;
    } else {
        out.color = unpack4x8unorm(res_color[pix]);
        out.depth = f32(d_u32) / 4294967040.0;
    }
    return out;
}
