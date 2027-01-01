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
    class_mask: u32,
    intensity_min: f32,
    intensity_max: f32,
    render_flags: u32,
    scalar_min: f32,
    scalar_max: f32,
    scalar_colormap: u32,
    scalar_flags: u32,
};

struct ChunkMeta {
    point_count: u32,
    fb_width: u32,
    fb_height: u32,
    point_size: f32,
};

struct ChunkQ16Uniform {
    origin: vec4<f32>,
    scale: vec4<f32>,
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
@group(1) @binding(1)
var<uniform> chunk_info: ChunkMeta;
@group(1) @binding(2)
var<uniform> q16_u: ChunkQ16Uniform;
@group(1) @binding(3)
var<storage, read> aux_u32: array<u32>;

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

fn splat_depth_32(pos: vec3<f32>) {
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
    let px = u32(clamp((ndc.x * 0.5 + 0.5) * f32(fb_info.fb_width), 0.0, f32(fb_info.fb_width - 1u)));
    let py = u32(clamp((0.5 - ndc.y * 0.5) * f32(fb_info.fb_height), 0.0, f32(fb_info.fb_height - 1u)));
    let pix = py * fb_info.fb_width + px;
    let depth_u32 = u32(clamp(ndc.z, 0.0, 1.0) * 4294967040.0);
    // Read-first early-out avoids heavy L2 atomic contention on dense pixels.
    if (depth_u32 < atomicLoad(&fb_depth[pix])) {
        atomicMin(&fb_depth[pix], depth_u32);
    }
}

fn splat_color_32(pos: vec3<f32>, rgba_u32: u32, packed_ic: u32, point_idx: u32) {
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
    let px = u32(clamp((ndc.x * 0.5 + 0.5) * f32(fb_info.fb_width), 0.0, f32(fb_info.fb_width - 1u)));
    let py = u32(clamp((0.5 - ndc.y * 0.5) * f32(fb_info.fb_height), 0.0, f32(fb_info.fb_height - 1u)));
    let pix = py * fb_info.fb_width + px;
    let depth_u32 = u32(clamp(ndc.z, 0.0, 1.0) * 4294967040.0);
    if (atomicLoad(&fb_depth[pix]) != depth_u32) {
        return;
    }

    let rgba = unpack4x8unorm(rgba_u32);
    let intensity = f32(packed_ic >> 16u) / 65535.0;
    let classification = packed_ic & 0xFFu;

    var base_color: vec3<f32>;
    if (u.color_mode == 0u) {
        base_color = rgba.rgb;
    } else if (u.color_mode == 1u) {
        let span = max(u.intensity_max - u.intensity_min, 0.001);
        let t = clamp((intensity - u.intensity_min) / span, 0.0, 1.0);
        base_color = intensity_ramp(t, u.render_flags & 0xFFu);
    } else if (u.color_mode == 2u) {
        let denom = max(u.z_max - u.z_min, 0.001);
        base_color = elevation_ramp((pos.z - u.z_min) / denom);
    } else if (u.color_mode == 4u) {
        let aux_idx = min(point_idx, arrayLength(&aux_u32) - 1u);
        base_color = scalar_color_from_u32(aux_u32[aux_idx]);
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
    fb_color[pix] = pack4x8unorm(vec4<f32>(final_col, 1.0));
}

@compute @workgroup_size(256)
fn cs_depth(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let buf_pts = arrayLength(&points_raw) / 5u;
    let point_count = select(buf_pts, min(chunk_info.point_count, buf_pts), chunk_info.point_count > 0u);
    if (idx >= point_count) {
        return;
    }
    let base = idx * 5u;
    let packed_ic = points_raw[base + 4u];
    let cls_check = packed_ic & 0xFFu;
    if ((u.class_mask & (1u << min(cls_check, 31u))) == 0u) {
        return;
    }
    if ((u.render_flags & 0x100u) != 0u && (packed_ic & 0x100u) != 0u) {
        return;
    }
    let pos = vec3<f32>(
        bitcast<f32>(points_raw[base + 0u]),
        bitcast<f32>(points_raw[base + 1u]),
        bitcast<f32>(points_raw[base + 2u]),
    );
    splat_depth_32(pos);
}

@compute @workgroup_size(256)
fn cs_depth_q16(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let buf_pts = arrayLength(&points_raw) / 4u;
    let point_count = select(buf_pts, min(chunk_info.point_count, buf_pts), chunk_info.point_count > 0u);
    if (idx >= point_count) {
        return;
    }
    let base = idx * 4u;
    let packed_ic = points_raw[base + 3u];
    let cls_check = packed_ic & 0xFFu;
    if ((u.class_mask & (1u << min(cls_check, 31u))) == 0u) {
        return;
    }
    if ((u.render_flags & 0x100u) != 0u && (packed_ic & 0x100u) != 0u) {
        return;
    }
    let w0 = points_raw[base + 0u];
    let w1 = points_raw[base + 1u];
    let pos = q16_u.origin.xyz + vec3<f32>(f32(w0 & 0xFFFFu), f32(w0 >> 16u), f32(w1 & 0xFFFFu)) * q16_u.scale.xyz;
    splat_depth_32(pos);
}

@compute @workgroup_size(256)
fn cs_color(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let buf_pts = arrayLength(&points_raw) / 5u;
    let point_count = select(buf_pts, min(chunk_info.point_count, buf_pts), chunk_info.point_count > 0u);
    if (idx >= point_count) {
        return;
    }
    let base = idx * 5u;
    let packed_ic = points_raw[base + 4u];
    let cls_check = packed_ic & 0xFFu;
    if ((u.class_mask & (1u << min(cls_check, 31u))) == 0u) {
        return;
    }
    if ((u.render_flags & 0x100u) != 0u && (packed_ic & 0x100u) != 0u) {
        return;
    }
    let pos = vec3<f32>(
        bitcast<f32>(points_raw[base + 0u]),
        bitcast<f32>(points_raw[base + 1u]),
        bitcast<f32>(points_raw[base + 2u]),
    );
    splat_color_32(pos, points_raw[base + 3u], packed_ic, idx);
}

@compute @workgroup_size(256)
fn cs_color_q16(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let buf_pts = arrayLength(&points_raw) / 4u;
    let point_count = select(buf_pts, min(chunk_info.point_count, buf_pts), chunk_info.point_count > 0u);
    if (idx >= point_count) {
        return;
    }
    let base = idx * 4u;
    let packed_ic = points_raw[base + 3u];
    let cls_check = packed_ic & 0xFFu;
    if ((u.class_mask & (1u << min(cls_check, 31u))) == 0u) {
        return;
    }
    if ((u.render_flags & 0x100u) != 0u && (packed_ic & 0x100u) != 0u) {
        return;
    }
    let w0 = points_raw[base + 0u];
    let w1 = points_raw[base + 1u];
    let pos = q16_u.origin.xyz + vec3<f32>(f32(w0 & 0xFFFFu), f32(w0 >> 16u), f32(w1 & 0xFFFFu)) * q16_u.scale.xyz;
    splat_color_32(pos, points_raw[base + 2u], packed_ic, idx);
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
    let max_x = i32(res_meta.fb_width) - 1;
    let max_y = i32(res_meta.fb_height) - 1;
    let px = i32(clamp(in.uv.x * f32(res_meta.fb_width), 0.0, f32(max_x)));
    let py = i32(clamp(in.uv.y * f32(res_meta.fb_height), 0.0, f32(max_y)));
    // Match hardware splat diameter cleanly (radius up to 7 = 15x15 px circular gather).
    let r = i32(clamp(round((res_meta.point_size - 1.0) * 0.5), 0.0, 7.0));
    let r2 = r * r;

    // Screen-space minimum-depth gather: keeps cs_depth/cs_color at 1 atomic per point
    // while dilating front-surface points to close inter-point gaps and block rear bleedthrough.
    var best_d = 0xFFFFFFFFu;
    var best_col = 0u;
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
            let pix = u32(ny) * res_meta.fb_width + u32(nx);
            let nd = res_depth[pix];
            if (nd < best_d) {
                best_d = nd;
                best_col = res_color[pix];
            }
        }
    }

    var out: FragResolve;
    if (best_d == 0xFFFFFFFFu) {
        out.color = vec4<f32>(0.018, 0.022, 0.030, 1.0);
        out.depth = 1.0;
    } else {
        out.color = unpack4x8unorm(best_col);
        out.depth = f32(best_d) / 4294967040.0;
    }
    return out;
}

// Separable 2-pass min-depth dilation for large splat radii (r >= 3):
// Pass H (compute): gathers [-r..r] horizontally into tmp buffers.
// Pass V (fragment resolve): gathers [-r..r] vertically into color + Depth32Float.
// Cuts r=7 reads/px from ~157 to 30 while preserving front-over-rear occlusion.
@group(0) @binding(0)
var<uniform> dil_meta: ChunkMeta;
@group(0) @binding(1)
var<storage, read> dil_depth_in: array<u32>;
@group(0) @binding(2)
var<storage, read> dil_color_in: array<u32>;
@group(0) @binding(3)
var<storage, read_write> dil_depth_out: array<u32>;
@group(0) @binding(4)
var<storage, read_write> dil_color_out: array<u32>;

@compute @workgroup_size(16, 16)
fn cs_dilate_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = dil_meta.fb_width;
    let h = dil_meta.fb_height;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let px = i32(gid.x);
    let max_x = i32(w) - 1;
    let r = i32(clamp(round((dil_meta.point_size - 1.0) * 0.5), 0.0, 7.0));
    let row_off = gid.y * w;

    var best_d = 0xFFFFFFFFu;
    var best_col = 0u;
    for (var dx = -r; dx <= r; dx = dx + 1) {
        let nx = px + dx;
        if (nx < 0 || nx > max_x) {
            continue;
        }
        let idx = row_off + u32(nx);
        let nd = dil_depth_in[idx];
        if (nd < best_d) {
            best_d = nd;
            best_col = dil_color_in[idx];
        }
    }
    let out_idx = row_off + gid.x;
    dil_depth_out[out_idx] = best_d;
    dil_color_out[out_idx] = best_col;
}

@fragment
fn fs_resolve_v(in: ResolveOut) -> FragResolve {
    let max_x = i32(res_meta.fb_width) - 1;
    let max_y = i32(res_meta.fb_height) - 1;
    let px = i32(clamp(in.uv.x * f32(res_meta.fb_width), 0.0, f32(max_x)));
    let py = i32(clamp(in.uv.y * f32(res_meta.fb_height), 0.0, f32(max_y)));
    let r = i32(clamp(round((res_meta.point_size - 1.0) * 0.5), 0.0, 7.0));

    var best_d = 0xFFFFFFFFu;
    var best_col = 0u;
    for (var dy = -r; dy <= r; dy = dy + 1) {
        let ny = py + dy;
        if (ny < 0 || ny > max_y) {
            continue;
        }
        let pix = u32(ny) * res_meta.fb_width + u32(px);
        let nd = res_depth[pix];
        if (nd < best_d) {
            best_d = nd;
            best_col = res_color[pix];
        }
    }

    var out: FragResolve;
    if (best_d == 0xFFFFFFFFu) {
        out.color = vec4<f32>(0.018, 0.022, 0.030, 1.0);
        out.depth = 1.0;
    } else {
        out.color = unpack4x8unorm(best_col);
        out.depth = f32(best_d) / 4294967040.0;
    }
    return out;
}
