//! Headless GPU rendering microbenchmark for PointCloudCraft.
//!
//! Usage:
//!   cargo run --release -p pcc-render --example render_bench -- --laz <path>
//!   cargo run --release -p pcc-render --example render_bench -- --synthetic <N>

use glam::{Mat4, Vec3};
use pcc_core::{
    build_spatial_index, pick_nearest_point_indexed, pick_nearest_point_to_ray_ex, CloudPointGpu,
    PointCloud, DEFAULT_SPATIAL_CHUNK_PTS,
};
use pcc_render::{
    build_ground_grid, build_slice_box_lines, ColorMode, IntensityColormap, OrbitCamera,
    PointCloudRenderer, RenderParams, SliceBox,
};
use std::path::PathBuf;
use std::time::Instant;

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
const WARMUP: usize = 20;
const TIMED: usize = 30;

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

fn synthetic_corridor(n: usize) -> PointCloud {
    let mut pts = Vec::with_capacity(n);
    let side = ((n as f64).sqrt().ceil() as usize).max(1);
    let mut min_l = [f32::INFINITY; 3];
    let mut max_l = [f32::NEG_INFINITY; 3];
    for i in 0..n {
        let gx = (i % side) as f32 / side as f32;
        let gy = (i / side) as f32 / side as f32;
        let x = (gx - 0.5) * 200.0;
        let y = (gy - 0.5) * 200.0;
        let z = (gx * 12.0).sin() * 1.5 + (gy * 8.0).cos() * 0.8 + if gx > 0.7 { 4.0 } else { 0.0 };
        let cls = match (i % 10) as u8 {
            0..=3 => 2,
            4..=6 => 11,
            7 => 5,
            8 => 6,
            _ => 15,
        };
        let p = CloudPointGpu::new([x, y, z], gx, [180, 190, 200, 255], cls);
        min_l[0] = min_l[0].min(x);
        min_l[1] = min_l[1].min(y);
        min_l[2] = min_l[2].min(z);
        max_l[0] = max_l[0].max(x);
        max_l[1] = max_l[1].max(y);
        max_l[2] = max_l[2].max(z);
        pts.push(p);
    }
    PointCloud {
        id: 1,
        source_path: None,
        input_sha256: None,
        name: format!("synthetic-{}", n),
        is_demo: false,
        origin_world: glam::DVec3::ZERO,
        bounds: pcc_core::CloudBounds {
            min_world: [min_l[0] as f64, min_l[1] as f64, min_l[2] as f64],
            max_world: [max_l[0] as f64, max_l[1] as f64, max_l[2] as f64],
            min_local: min_l,
            max_local: max_l,
        },
        crs: pcc_core::CrsInfo::default(),
        has_rgb: true,
        has_classifications: true,
        points: std::sync::Arc::new(pts),
    }
}

fn median(mut vals: Vec<f64>) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    vals[vals.len() / 2]
}

fn parse_args() -> (Option<PathBuf>, Option<usize>) {
    let mut laz = None;
    let mut synthetic = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--laz" | "--copc" => {
                if let Some(p) = args.next() {
                    laz = Some(PathBuf::from(p));
                }
            }
            "--synthetic" => {
                if let Some(n) = args.next().and_then(|s| s.parse::<usize>().ok()) {
                    synthetic = Some(n);
                }
            }
            _ => {}
        }
    }
    (laz, synthetic)
}

fn main() {
    let (laz_path, synthetic_n) = parse_args();
    let t_load = Instant::now();
    let cloud = if let Some(p) = laz_path {
        PointCloud::from_las_path(&p).expect("failed to load LAZ/COPC")
    } else {
        synthetic_corridor(synthetic_n.unwrap_or(2_000_000))
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let instance = wgpu::Instance::default();
    let adapter = block_on_simple(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .expect("no GPU adapter found");
    let info = adapter.get_info();

    let supported = adapter.features();
    let has_u64_atomic = supported.contains(wgpu::Features::SHADER_INT64)
        && supported.contains(wgpu::Features::SHADER_INT64_ATOMIC_MIN_MAX);
    let mut req_features = wgpu::Features::empty();
    if has_u64_atomic {
        req_features |= wgpu::Features::SHADER_INT64 | wgpu::Features::SHADER_INT64_ATOMIC_MIN_MAX;
    }
    let has_ts_both = supported.contains(wgpu::Features::TIMESTAMP_QUERY)
        && supported.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
    if has_ts_both {
        req_features |=
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
    }
    let limits = adapter.limits();
    let (device, queue) = block_on_simple(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("pcc_render_bench"),
            required_features: req_features,
            required_limits: limits,
            memory_hints: Default::default(),
        },
        None,
    ))
    .expect("failed to create device");

    let has_ts = device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
    let ts_period_ns = if has_ts {
        queue.get_timestamp_period() as f64
    } else {
        0.0
    };
    let qs = has_ts.then(|| {
        device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("bench_qs"),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        })
    });
    let resolve_buf = has_ts.then(|| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bench_res"),
            size: 16,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    });
    let readback_buf = has_ts.then(|| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bench_rb"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        })
    });

    let mut renderer = PointCloudRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);
    let t_upload = Instant::now();
    renderer.upload_points(&device, &cloud.points);
    device.poll(wgpu::Maintain::Wait);
    let upload_ms = t_upload.elapsed().as_secs_f64() * 1000.0;

    let mut lines = build_ground_grid(cloud.bounds.min_local, cloud.bounds.max_local);
    let full_slice = SliceBox {
        enabled: false,
        min: cloud.bounds.min_local,
        max: cloud.bounds.max_local,
    };
    let z_mid = (cloud.bounds.min_local[2] + cloud.bounds.max_local[2]) * 0.5;
    let z_slab = SliceBox {
        enabled: true,
        min: [
            cloud.bounds.min_local[0],
            cloud.bounds.min_local[1],
            z_mid - 0.5,
        ],
        max: [
            cloud.bounds.max_local[0],
            cloud.bounds.max_local[1],
            z_mid + 0.65,
        ],
    };
    lines.extend(build_slice_box_lines(&full_slice));
    renderer.upload_lines(&device, &lines);

    let mut cam_persp = OrbitCamera::default();
    cam_persp.fit_bounds(cloud.bounds.min_local, cloud.bounds.max_local);
    let mut cam_ortho = cam_persp.clone();
    cam_ortho.set_top_ortho_view();

    let aspect = WIDTH as f32 / HEIGHT as f32;
    let base_params = RenderParams {
        view_proj: cam_persp.view_proj(aspect),
        viewport_size: [WIDTH, HEIGHT],
        point_size: 2.0,
        color_mode: ColorMode::Rgb,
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
        slice: full_slice,
        sse_lod_enabled: false,
        sse_pixel_threshold: 1.2,
    };

    let run_case = |renderer: &mut PointCloudRenderer,
                    label: &str,
                    mut p: RenderParams,
                    line_only: bool|
     -> (f64, Option<f64>) {
        let mut wall_samples = Vec::with_capacity(TIMED);
        let mut gpu_samples = Vec::with_capacity(TIMED);
        for i in 0..(WARMUP + TIMED) {
            if line_only {
                renderer.upload_lines(&device, &lines);
            } else {
                // Slightly jitter view_proj so render cache does not skip the pass.
                let angle = (i as f32) * 0.003;
                p.view_proj *= Mat4::from_rotation_z(angle);
            }
            let mut enc = device.create_command_encoder(&Default::default());
            if let Some(q) = &qs {
                enc.write_timestamp(q, 0);
            }
            let t0 = Instant::now();
            renderer.render_offscreen(&device, &queue, &mut enc, &p);
            if let Some(q) = &qs {
                enc.write_timestamp(q, 1);
            }
            if let (Some(q), Some(res), Some(rb)) = (&qs, &resolve_buf, &readback_buf) {
                enc.resolve_query_set(q, 0..2, res, 0);
                enc.copy_buffer_to_buffer(res, 0, rb, 0, 16);
            }
            queue.submit(Some(enc.finish()));
            device.poll(wgpu::Maintain::Wait);
            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let gpu_ms = readback_buf.as_ref().and_then(|rb| {
                let slice = rb.slice(..);
                let (tx, rx) = std::sync::mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx.send(r);
                });
                device.poll(wgpu::Maintain::Wait);
                rx.recv().ok()?.ok()?;
                let mapped = slice.get_mapped_range();
                let vals: &[u64] = bytemuck::cast_slice(&mapped);
                let ms = vals[1].saturating_sub(vals[0]) as f64 * ts_period_ns / 1_000_000.0;
                drop(mapped);
                rb.unmap();
                Some(ms)
            });

            if i >= WARMUP {
                wall_samples.push(wall_ms);
                if let Some(ms) = gpu_ms {
                    gpu_samples.push(ms);
                }
            }
        }
        let w_med = median(wall_samples);
        let g_med = (!gpu_samples.is_empty()).then(|| median(gpu_samples));
        let fps = if w_med > 0.001 { 1000.0 / w_med } else { 0.0 };
        let g_str = g_med
            .map(|m| format!("{:.3}", m))
            .unwrap_or_else(|| "n/a".into());
        println!(
            "  {:<28} wall={:>7.3} ms ({:>6.1} FPS)  gpu={:>7} ms  culled={}",
            label,
            w_med,
            fps,
            g_str,
            renderer.culled_chunks_last_frame()
        );
        (w_med, g_med)
    };

    println!("=== PointCloudCraft render_bench (1920x1080) ===");
    println!("adapter: {} ({:?})", info.name, info.backend);
    println!(
        "cloud: {} | points: {} | load: {:.1} ms | upload: {:.1} ms | ts_query: {} | u64_atomic: {}",
        cloud.name,
        cloud.points.len(),
        load_ms,
        upload_ms,
        has_ts,
        has_u64_atomic
    );

    let mut p_hw2 = base_params;
    p_hw2.point_size = 2.0;
    run_case(&mut renderer, "hw_persp_pt2.0", p_hw2, false);

    let mut p_hw6 = base_params;
    p_hw6.point_size = 6.0;
    run_case(&mut renderer, "hw_persp_pt6.0", p_hw6, false);

    let mut p_ortho = base_params;
    p_ortho.view_proj = cam_ortho.view_proj(aspect);
    p_ortho.ortho_edl_scale = cam_ortho.ortho_edl_scale();
    p_ortho.point_size = 2.0;
    run_case(&mut renderer, "hw_ortho_pt2.0", p_ortho, false);

    let mut p_slab = base_params;
    p_slab.slice = z_slab;
    run_case(&mut renderer, "hw_persp_zslab", p_slab, false);

    let mut p_cls = base_params;
    p_cls.class_mask = (1u32 << 2) | (1u32 << 11);
    run_case(&mut renderer, "hw_persp_ground_road", p_cls, false);

    let mut p_cs2 = base_params;
    p_cs2.use_compute_raster = true;
    p_cs2.point_size = 2.0;
    run_case(&mut renderer, "compute_pt2.0", p_cs2, false);

    let mut p_cs8 = base_params;
    p_cs8.use_compute_raster = true;
    p_cs8.point_size = 8.0;
    run_case(&mut renderer, "compute_pt8.0", p_cs8, false);

    // Tier B: build SpatialIndex, upload spatially shuffled chunks, and benchmark SSE LOD + u64 compute + indexed pick.
    let t_idx = Instant::now();
    let spatial = build_spatial_index(&cloud.points, DEFAULT_SPATIAL_CHUNK_PTS);
    let idx_ms = t_idx.elapsed().as_secs_f64() * 1000.0;
    let t_supload = Instant::now();
    renderer.upload_spatial_chunks(&device, &cloud.points, &spatial);
    device.poll(wgpu::Maintain::Wait);
    let supload_ms = t_supload.elapsed().as_secs_f64() * 1000.0;
    println!(
        "  spatial_index: {} chunks | build={:.1} ms | upload={:.1} ms | u64_active={}",
        spatial.chunks.len(),
        idx_ms,
        supload_ms,
        renderer.has_u64_compute()
    );

    let mut p_sse = base_params;
    p_sse.sse_lod_enabled = true;
    p_sse.sse_pixel_threshold = 1.2;
    run_case(&mut renderer, "hw_persp_sse_lod", p_sse, false);
    println!(
        "    drawn_points={} / {} ({:.1}%)",
        renderer.metrics().drawn_points_last_frame,
        cloud.points.len(),
        (renderer.metrics().drawn_points_last_frame as f64 / cloud.points.len().max(1) as f64)
            * 100.0
    );

    let mut p_slab_sp = base_params;
    p_slab_sp.slice = z_slab;
    run_case(&mut renderer, "spatial_hw_zslab", p_slab_sp, false);

    let mut p_cs_u64_2 = base_params;
    p_cs_u64_2.use_compute_raster = true;
    p_cs_u64_2.point_size = 2.0;
    run_case(&mut renderer, "compute_u64_pt2.0", p_cs_u64_2, false);

    let mut p_cs_u64_8 = base_params;
    p_cs_u64_8.use_compute_raster = true;
    p_cs_u64_8.point_size = 8.0;
    run_case(&mut renderer, "compute_u64_pt8.0", p_cs_u64_8, false);

    let mut p_cs_u64_sse = base_params;
    p_cs_u64_sse.use_compute_raster = true;
    p_cs_u64_sse.sse_lod_enabled = true;
    p_cs_u64_sse.point_size = 2.0;
    run_case(&mut renderer, "compute_u64_sse_pt2.0", p_cs_u64_sse, false);

    // Line-only update cost (measures drafting / measure / QA clicks on static camera).
    let p_line = base_params;
    {
        let mut enc_init = device.create_command_encoder(&Default::default());
        renderer.render_offscreen(&device, &queue, &mut enc_init, &p_line);
        queue.submit(Some(enc_init.finish()));
        device.poll(wgpu::Maintain::Wait);
    }
    let before_passes = renderer.render_pass_count();
    let (line_wall, _) = run_case(&mut renderer, "line_only_update", p_line, true);
    let after_passes = renderer.render_pass_count();
    println!(
        "  line_update_point_passes: {} (wall={:.3} ms)",
        after_passes.saturating_sub(before_passes),
        line_wall
    );

    // CPU ray-picking median over 10 rays.
    let mut pick_ms = Vec::with_capacity(10);
    for i in 0..10 {
        let sx = (WIDTH as f32) * (0.2 + 0.06 * i as f32);
        let sy = (HEIGHT as f32) * 0.5;
        let (orig, dir) = cam_persp.screen_ray(sx, sy, WIDTH as f32, HEIGHT as f32);
        let t0 = Instant::now();
        let _hit = pick_nearest_point_to_ray_ex(
            &cloud.points,
            orig,
            dir,
            0.015,
            u32::MAX,
            None,
            None,
            false,
        );
        pick_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let mut ipick_ms = Vec::with_capacity(10);
    for i in 0..10 {
        let sx = (WIDTH as f32) * (0.2 + 0.06 * i as f32);
        let sy = (HEIGHT as f32) * 0.5;
        let (orig, dir) = cam_persp.screen_ray(sx, sy, WIDTH as f32, HEIGHT as f32);
        let t0 = Instant::now();
        let _hit = pick_nearest_point_indexed(
            &cloud.points,
            &spatial,
            orig,
            dir,
            0.015,
            u32::MAX,
            None,
            None,
            false,
        );
        ipick_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    println!(
        "  cpu_ray_pick_10rays_med: {:.3} ms | indexed_ray_pick_10rays_med: {:.3} ms | cam_target={:?}",
        median(pick_ms),
        median(ipick_ms),
        Vec3::from_array(cam_persp.target.to_array())
    );
}
