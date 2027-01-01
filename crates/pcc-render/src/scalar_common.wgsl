// Shared scalar-field colormap and portable integer no-data sentinel helpers.
// Concatenated onto shader.wgsl, shader_q16.wgsl, compute_raster.wgsl, and compute_raster_u64.wgsl
// so all four pipelines share a single source of truth for ramps and SCALAR_NODATA_U32 (0x7FC00001u).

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
    if (aux_raw == 0x7FC00001u || (aux_raw & 0x7F800000u) == 0x7F800000u) {
        return vec3<f32>(80.0 / 255.0, 84.0 / 255.0, 92.0 / 255.0);
    }
    let v = bitcast<f32>(aux_raw);
    let span = max(u.scalar_max - u.scalar_min, 1e-12);
    let t = clamp((v - u.scalar_min) / span, 0.0, 1.0);
    return scalar_colormap(t, u.scalar_colormap);
}
