use glam::Vec3;
use pcc_core::CloudPointGpu;
use pcc_render::{
    build_ground_grid, build_slice_box_lines, ColorMode, IntensityColormap, LineVertexGpu,
    OrbitCamera, PointCloudRenderer, RenderParams, ScalarColormap, SliceBox, SCALAR_NODATA_U32,
};

static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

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

fn require_gpu_env() -> bool {
    std::env::var("PCC_REQUIRE_GPU").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

fn create_headless_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::default();
    let Some(adapter) = block_on_simple(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        compatible_surface: None,
        force_fallback_adapter: false,
    })) else {
        assert!(
            !require_gpu_env(),
            "PCC_REQUIRE_GPU=1 set but no usable wgpu adapter found"
        );
        return None;
    };
    let dev = block_on_simple(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("pcc_headless_test_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: Default::default(),
        },
        None,
    ))
    .ok();
    if dev.is_none() {
        assert!(
            !require_gpu_env(),
            "PCC_REQUIRE_GPU=1 set but wgpu request_device failed"
        );
    }
    dev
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
fn headless_wgpu_renders_demo_corridor_and_decouples_line_cache() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((device, queue)) = create_headless_device() else {
        return;
    };

    let cloud = pcc_core::PointCloud::demo_corridor();
    let mut cam = OrbitCamera::default();
    cam.fit_bounds(cloud.bounds.min_local, cloud.bounds.max_local);

    let mut renderer = PointCloudRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);
    assert!(
        !renderer.compute_buffers_allocated(),
        "compute framebuffers must be lazily allocated"
    );
    renderer.set_lod_budget(10_000);
    renderer.upload_points(&device, &cloud.points);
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
        point_size: 2.5, // Exercises Early-Z fast path (<= 2.5)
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
        scalar_min: 0.0,
        scalar_max: 1.0,
        scalar_colormap: ScalarColormap::Viridis,
        hide_sor_outliers: false,
        ortho_edl_scale: 0.0,
        slice,
        sse_lod_enabled: false,
        sse_pixel_threshold: 1.2,
    };

    let mut encoder = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut encoder, &params);
    queue.submit(Some(encoder.finish()));
    assert_eq!(renderer.render_pass_count(), 1);
    assert_eq!(renderer.line_pass_count(), 1);
    assert!(!renderer.compute_buffers_allocated());

    // Identical RenderParams + unchanged lines must skip BOTH point and line passes.
    let mut enc_cached = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc_cached, &params);
    queue.submit(Some(enc_cached.finish()));
    assert_eq!(renderer.render_pass_count(), 1);
    assert_eq!(renderer.line_pass_count(), 1);

    // Interactive LOD draw path must invalidate point cache and render a valid frame.
    let mut lod_params = params;
    lod_params.interactive_lod = true;
    let mut enc_lod = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc_lod, &lod_params);
    queue.submit(Some(enc_lod.finish()));
    assert_eq!(renderer.render_pass_count(), 2);

    // Re-uploading lines ONLY must trigger 0 new point passes while updating rendered line pixels!
    let mut enc_restore = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc_restore, &params);
    queue.submit(Some(enc_restore.finish()));
    let pts_before_line = renderer.render_pass_count();
    let lines_before_line = renderer.line_pass_count();
    let (_, _, before_px) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();

    let bright_line = vec![
        LineVertexGpu {
            pos: [-20.0, 0.0, 12.0],
            color: [1.0, 0.0, 1.0, 1.0],
        },
        LineVertexGpu {
            pos: [20.0, 0.0, 12.0],
            color: [1.0, 0.0, 1.0, 1.0],
        },
    ];
    renderer.upload_lines(&device, &bright_line);
    let mut enc_lines = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc_lines, &params);
    queue.submit(Some(enc_lines.finish()));
    assert_eq!(
        renderer.render_pass_count(),
        pts_before_line,
        "upload_lines must NOT trigger a point-cloud re-render"
    );
    assert_eq!(renderer.line_pass_count(), lines_before_line + 1);
    let (_, _, after_px) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
    assert_ne!(
        before_px, after_px,
        "updated line buffer must visibly update composited frame"
    );

    // Restore original lines and verify re-uploading points invalidates the point cache.
    renderer.upload_lines(&device, &lines);
    renderer.upload_points(&device, &cloud.points);
    let mut enc_pts = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc_pts, &params);
    queue.submit(Some(enc_pts.finish()));
    assert_eq!(renderer.render_pass_count(), pts_before_line + 1);

    let (w, h, rgba) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
    assert_eq!((w, h), (320, 240));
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

    // Verify circular discard path (point_size > 2.5) and class spotlight.
    let mut spot_params = params;
    spot_params.point_size = 6.0;
    spot_params.highlight_class = Some(15);
    spot_params.slice.enabled = false;
    let mut enc2 = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc2, &spot_params);
    queue.submit(Some(enc2.finish()));
    let (_, _, rgba_spot) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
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

    // Enabling compute mode lazily allocates compute framebuffers.
    let mut cs_params = params;
    cs_params.use_compute_raster = true;
    let mut enc_cs = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc_cs, &cs_params);
    queue.submit(Some(enc_cs.finish()));
    assert!(renderer.compute_buffers_allocated());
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
fn per_chunk_cpu_culling_skips_hidden_class_slice_and_sor_chunks() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((device, queue)) = create_headless_device() else {
        return;
    };
    let mut renderer = PointCloudRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);
    renderer.clear_points();

    // Chunk 0: Ground (class 2) at x in [0, 5]
    let chunk0: Vec<CloudPointGpu> = (0..100)
        .map(|i| CloudPointGpu::new([i as f32 * 0.05, 0.0, 0.0], 0.5, [200, 180, 120, 255], 2))
        .collect();
    // Chunk 1: All SOR-outlier Building (class 6) at x in [50, 55]
    let chunk1: Vec<CloudPointGpu> = (0..100)
        .map(|i| {
            let mut p = CloudPointGpu::new(
                [50.0 + i as f32 * 0.05, 0.0, 0.0],
                0.5,
                [220, 80, 60, 255],
                6,
            );
            p.set_sor_outlier(true);
            p
        })
        .collect();
    renderer.append_point_chunk(&device, &chunk0);
    renderer.append_point_chunk(&device, &chunk1);

    let mut cam = OrbitCamera::default();
    cam.fit_bounds([0.0, -5.0, -1.0], [55.0, 5.0, 1.0]);
    let base = RenderParams {
        view_proj: cam.view_proj(1.0),
        viewport_size: [128, 128],
        point_size: 2.0,
        color_mode: ColorMode::Rgb,
        highlight_class: None,
        class_mask: u32::MAX,
        interactive_lod: false,
        edl_strength: 0.0,
        use_compute_raster: false,
        z_min: -1.0,
        z_max: 1.0,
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

    // Hide class 6 -> chunk 1 culled.
    let mut p_cls = base;
    p_cls.class_mask = !(1u32 << 6);
    let mut enc = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc, &p_cls);
    queue.submit(Some(enc.finish()));
    assert_eq!(renderer.culled_chunks_last_frame(), 1);

    // Slice covering only x in [-5, 10] -> chunk 1 culled.
    let mut p_slice = base;
    p_slice.slice = SliceBox {
        enabled: true,
        min: [-5.0, -5.0, -5.0],
        max: [10.0, 5.0, 5.0],
    };
    let mut enc2 = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc2, &p_slice);
    queue.submit(Some(enc2.finish()));
    assert_eq!(renderer.culled_chunks_last_frame(), 1);

    // Hide SOR outliers -> chunk 1 (all outliers) culled.
    let mut p_sor = base;
    p_sor.hide_sor_outliers = true;
    let mut enc3 = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc3, &p_sor);
    queue.submit(Some(enc3.finish()));
    assert_eq!(renderer.culled_chunks_last_frame(), 1);
}

#[test]
fn headless_compute_occludes_rear_wall_at_close_zoom_and_edl_adds_depth_contrast() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((device, queue)) = create_headless_device() else {
        return;
    };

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

    let mut cam = OrbitCamera::default();
    cam.focus_on([0.0, 0.0, 0.0], 8.0);
    cam.yaw = -std::f32::consts::FRAC_PI_2;
    cam.pitch = 0.0;

    let mut renderer = PointCloudRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);
    renderer.upload_points(&device, &pts);

    // Compute separable dilation (point_size=8.0 -> r=4) must keep red front wall solid and blue_bleed=0.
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
        scalar_min: 0.0,
        scalar_max: 1.0,
        scalar_colormap: ScalarColormap::Viridis,
        hide_sor_outliers: false,
        ortho_edl_scale: 0.0,
        slice: SliceBox::default(),
        sse_lod_enabled: false,
        sse_pixel_threshold: 1.2,
    };
    let mut enc = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc, &params);
    queue.submit(Some(enc.finish()));
    assert_eq!(renderer.compute_pass_count(), 1);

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

    // EDL blit post-pass check.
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
    assert_ne!(flat_px, edl_px);
    assert_eq!(&flat_px[0..4], &edl_px[0..4]);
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
    assert!(sum_edl < sum_flat);

    // Matrix test across compute × lod × edl × point_size.
    renderer.set_lod_budget(15_000);
    renderer.upload_points(&device, &pts);
    for use_compute in [false, true] {
        for interactive_lod in [false, true] {
            for edl in [0.0f32, 0.6f32] {
                for pt_px in [2.0f32, 10.0f32] {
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
                        assert_eq!(renderer.compute_pass_count(), before_cs + 1);
                    }
                    let (_, _, out) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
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

    // Progressive streaming + class mask + point_size scaling.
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
        assert_eq!(visible_wall_px, 0);

        let sparse = vec![
            CloudPointGpu::new([-4.0, 0.0, 0.0], 0.8, [255, 220, 40, 255], 2),
            CloudPointGpu::new([0.0, 0.0, 0.0], 0.8, [255, 220, 40, 255], 2),
            CloudPointGpu::new([4.0, 0.0, 0.0], 0.8, [255, 220, 40, 255], 2),
        ];
        renderer.upload_points(&device, &sparse);
        let mut small_p = params;
        small_p.use_compute_raster = use_compute;
        small_p.point_size = 2.0;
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
        renderer.upload_points(&device, &pts);
    }
}

#[test]
fn headless_intensity_colormaps_sor_hide_and_ortho_edl() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((device, queue)) = create_headless_device() else {
        return;
    };
    let mut inlier = CloudPointGpu::new([0.0, 0.0, 0.0], 0.55, [200, 200, 200, 255], 11);
    let mut outlier = CloudPointGpu::new([2.5, 0.0, 0.5], 0.9, [255, 40, 40, 255], 11);
    outlier.set_sor_outlier(true);
    inlier.set_sor_outlier(false);

    let mut renderer = PointCloudRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);
    renderer.upload_points(&device, &[inlier, outlier]);

    let mut cam = OrbitCamera {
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
            scalar_min: 0.0,
            scalar_max: 1.0,
            scalar_colormap: ScalarColormap::Viridis,
            hide_sor_outliers: hide_sor,
            ortho_edl_scale: cam.ortho_edl_scale(),
            slice: SliceBox::default(),
            sse_lod_enabled: false,
            sse_pixel_threshold: 1.2,
        };
        let mut enc = device.create_command_encoder(&Default::default());
        renderer.render_offscreen(&device, &queue, &mut enc, &params);
        queue.submit(Some(enc.finish()));
        let (_w, _h, rgba) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
        let idx = (48 * 96 + 48) * 4;
        (rgba.clone(), [rgba[idx], rgba[idx + 1], rgba[idx + 2]])
    };

    for use_compute in [false, true] {
        let (_, gray) = render_center(
            &mut renderer,
            IntensityColormap::Grayscale,
            false,
            use_compute,
            0.0,
        );
        let (_, paint) = render_center(
            &mut renderer,
            IntensityColormap::Paint,
            false,
            use_compute,
            0.0,
        );
        let (_, iron) = render_center(
            &mut renderer,
            IntensityColormap::Ironbow,
            false,
            use_compute,
            0.0,
        );
        assert_ne!(gray, paint);
        assert_ne!(gray, iron);
        assert_ne!(paint, iron);
        assert!(paint[2] >= paint[0]);
        assert!(iron[0] > iron[2]);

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
        assert!(bright_px(&fb_sor) < bright_px(&fb_all));
        assert!(center_sor[0] > 40);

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
                scalar_min: 0.0,
                scalar_max: 1.0,
                scalar_colormap: ScalarColormap::Viridis,
                hide_sor_outliers: false,
                ortho_edl_scale: cam.ortho_edl_scale(),
                slice: SliceBox::default(),
                sse_lod_enabled: false,
                sse_pixel_threshold: 1.2,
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
            "ortho EDL must darken lower step adjacent to higher neighbor (compute={})",
            use_compute
        );
        renderer.upload_points(&device, &[inlier, outlier]);
    }
}

#[test]
fn headless_u64_single_pass_compute_and_sse_spatial_chunks_parity() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let instance = wgpu::Instance::default();
    let Some(adapter) = block_on_simple(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    })) else {
        return;
    };
    let sup = adapter.features();
    let has_u64 = sup.contains(wgpu::Features::SHADER_INT64)
        && sup.contains(wgpu::Features::SHADER_INT64_ATOMIC_MIN_MAX);
    if !has_u64 {
        return;
    }
    let Ok((device, queue)) = block_on_simple(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("pcc_u64_test_device"),
            required_features: wgpu::Features::SHADER_INT64
                | wgpu::Features::SHADER_INT64_ATOMIC_MIN_MAX,
            required_limits: adapter.limits(),
            memory_hints: Default::default(),
        },
        None,
    )) else {
        return;
    };

    // Front red wall (y = 0) occluding rear blue wall (y = 3).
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

    let index = pcc_core::build_spatial_index(&pts, 4_096);
    let mut cam = OrbitCamera::default();
    cam.focus_on([0.0, 0.0, 0.0], 8.0);
    cam.yaw = -std::f32::consts::FRAC_PI_2;
    cam.pitch = 0.0;

    let mut renderer = PointCloudRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);
    assert!(renderer.has_u64_compute());
    renderer.upload_spatial_chunks(&device, &pts, &index);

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
        scalar_min: 0.0,
        scalar_max: 1.0,
        scalar_colormap: ScalarColormap::Viridis,
        hide_sor_outliers: false,
        ortho_edl_scale: 0.0,
        slice: SliceBox::default(),
        sse_lod_enabled: true,
        sse_pixel_threshold: 1.2,
    };
    let mut enc = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc, &params);
    queue.submit(Some(enc.finish()));
    assert!(renderer.used_u64_compute_last_frame());

    let (w, h, rgba) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
    assert_eq!((w, h), (160, 160));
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
        "u64 compute expected solid red front wall, got {red_center}"
    );
    assert_eq!(
        blue_bleed, 0,
        "u64 compute rear blue wall bled through front red wall ({blue_bleed} px)"
    );
}

#[test]
fn headless_quantized_16b_chunks_match_20b_visual_parity_and_save_vram() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((device, queue)) = create_headless_device() else {
        return;
    };
    let mut pts = Vec::with_capacity(4_096);
    for ix in -32..32 {
        for iy in -32..32 {
            let x = ix as f32 * 0.5;
            let y = iy as f32 * 0.5;
            let z = (x * 0.15).sin() * 2.0 + (y * 0.1).cos() * 1.5;
            pts.push(CloudPointGpu::new([x, y, z], 0.7, [200, 140, 80, 255], 2));
        }
    }
    let index = pcc_core::build_spatial_index(&pts, 1_024);
    let mut cam = OrbitCamera::default();
    cam.fit_bounds([-16.0, -16.0, -4.0], [16.0, 16.0, 4.0]);
    let params = RenderParams {
        view_proj: cam.view_proj(1.0),
        viewport_size: [160, 160],
        point_size: 4.0,
        color_mode: ColorMode::Rgb,
        highlight_class: None,
        class_mask: u32::MAX,
        interactive_lod: false,
        edl_strength: 0.0,
        use_compute_raster: false,
        z_min: -4.0,
        z_max: 4.0,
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

    let mut r20 = PointCloudRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);
    r20.upload_spatial_chunks(&device, &pts, &index);
    let vram_20 = r20.metrics().vram_bytes;
    let mut e20 = device.create_command_encoder(&Default::default());
    r20.render_offscreen(&device, &queue, &mut e20, &params);
    queue.submit(Some(e20.finish()));
    let (_, _, px20) = r20.readback_offscreen_rgba(&device, &queue).unwrap();

    let mut r16 = PointCloudRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);
    r16.upload_spatial_quantized_chunks(&device, &pts, &index);
    let vram_16 = r16.metrics().vram_bytes;
    let mut e16 = device.create_command_encoder(&Default::default());
    r16.render_offscreen(&device, &queue, &mut e16, &params);
    queue.submit(Some(e16.finish()));
    let (_, _, px16) = r16.readback_offscreen_rgba(&device, &queue).unwrap();

    assert!(
        vram_16 < vram_20 && vram_16 * 10 <= vram_20 * 8 + 1024,
        "16B quantized VRAM ({vram_16}) must save ~20% vs 20B ({vram_20})"
    );
    let fg = |p: &[u8]| p[0] > 60 || p[1] > 60 || p[2] > 60;
    let mut both = 0usize;
    let mut union = 0usize;
    for (a, b) in px20.as_chunks::<4>().0.iter().zip(px16.as_chunks::<4>().0) {
        let fa = fg(a);
        let fb = fg(b);
        if fa && fb {
            both += 1;
        }
        if fa || fb {
            union += 1;
        }
    }
    assert!(union > 500);
    let iou = both as f64 / union as f64;
    assert!(
        iou > 0.95,
        "16B quantized render IoU vs 20B must exceed 0.95, got {iou:.4}"
    );
}

#[test]
fn headless_compute_raster_on_quantized_16b_chunks_parity() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((device, queue)) = create_headless_device() else {
        return;
    };

    // 1. Default device (32-bit 2-pass compute fallback) on 16B quantized spatial chunks.
    let mut pts = Vec::with_capacity(4_096);
    for ix in -32..32 {
        for iy in -32..32 {
            let x = ix as f32 * 0.5;
            let y = iy as f32 * 0.5;
            let z = (x * 0.15).sin() * 2.0 + (y * 0.1).cos() * 1.5;
            pts.push(CloudPointGpu::new([x, y, z], 0.7, [200, 140, 80, 255], 2));
        }
    }
    let index = pcc_core::build_spatial_index(&pts, 1_024);
    let mut cam = OrbitCamera::default();
    cam.fit_bounds([-16.0, -16.0, -4.0], [16.0, 16.0, 4.0]);
    let params = RenderParams {
        view_proj: cam.view_proj(1.0),
        viewport_size: [160, 160],
        point_size: 4.0,
        color_mode: ColorMode::Rgb,
        highlight_class: None,
        class_mask: u32::MAX,
        interactive_lod: false,
        edl_strength: 0.0,
        use_compute_raster: true,
        z_min: -4.0,
        z_max: 4.0,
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

    let mut r20 = PointCloudRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);
    r20.upload_spatial_chunks(&device, &pts, &index);
    let vram_20 = r20.metrics().vram_bytes;
    let mut e20 = device.create_command_encoder(&Default::default());
    r20.render_offscreen(&device, &queue, &mut e20, &params);
    queue.submit(Some(e20.finish()));
    assert_eq!(r20.compute_pass_count(), 1);
    let (_, _, px20) = r20.readback_offscreen_rgba(&device, &queue).unwrap();

    let mut r16 = PointCloudRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);
    r16.upload_spatial_quantized_chunks(&device, &pts, &index);
    let vram_16 = r16.metrics().vram_bytes;
    let mut e16 = device.create_command_encoder(&Default::default());
    r16.render_offscreen(&device, &queue, &mut e16, &params);
    queue.submit(Some(e16.finish()));
    assert_eq!(
        r16.compute_pass_count(),
        1,
        "compute raster must execute directly on 16B quantized chunks"
    );
    let (_, _, px16) = r16.readback_offscreen_rgba(&device, &queue).unwrap();
    assert!(
        vram_16 < vram_20 && vram_16 * 10 <= vram_20 * 8 + 1024,
        "16B quantized compute VRAM ({vram_16}) must save ~20% vs 20B ({vram_20})"
    );
    let fg = |p: &[u8]| p[0] > 60 || p[1] > 60 || p[2] > 60;
    let mut both = 0usize;
    let mut union = 0usize;
    for (a, b) in px20.as_chunks::<4>().0.iter().zip(px16.as_chunks::<4>().0) {
        let fa = fg(a);
        let fb = fg(b);
        if fa && fb {
            both += 1;
        }
        if fa || fb {
            union += 1;
        }
    }
    assert!(union > 500);
    let iou = both as f64 / union as f64;
    assert!(
        iou > 0.90,
        "32-bit compute q16 IoU vs 20B compute must exceed 0.90, got {iou:.4}"
    );

    // 2. Single-pass 64-bit atomicMin compute on 16B quantized chunks when adapter supports it.
    let instance = wgpu::Instance::default();
    let Some(adapter) = block_on_simple(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    })) else {
        return;
    };
    let sup = adapter.features();
    if !sup.contains(wgpu::Features::SHADER_INT64)
        || !sup.contains(wgpu::Features::SHADER_INT64_ATOMIC_MIN_MAX)
    {
        return;
    }
    let Ok((d64, q64)) = block_on_simple(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("pcc_u64_q16_test_device"),
            required_features: wgpu::Features::SHADER_INT64
                | wgpu::Features::SHADER_INT64_ATOMIC_MIN_MAX,
            required_limits: adapter.limits(),
            memory_hints: Default::default(),
        },
        None,
    )) else {
        return;
    };

    let mut walls = Vec::new();
    for ix in -20..=20 {
        for iz in -20..=20 {
            walls.push(CloudPointGpu::new(
                [ix as f32 * 0.14, 0.0, iz as f32 * 0.14],
                0.8,
                [245, 5, 5, 255],
                6,
            ));
        }
    }
    for ix in -85..=85 {
        for iz in -85..=85 {
            walls.push(CloudPointGpu::new(
                [ix as f32 * 0.06, 3.0, iz as f32 * 0.06],
                0.8,
                [5, 5, 245, 255],
                6,
            ));
        }
    }
    let windex = pcc_core::build_spatial_index(&walls, 4_096);
    let mut wcam = OrbitCamera::default();
    wcam.focus_on([0.0, 0.0, 0.0], 8.0);
    wcam.yaw = -std::f32::consts::FRAC_PI_2;
    wcam.pitch = 0.0;
    let wparams = RenderParams {
        view_proj: wcam.view_proj(1.0),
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
        scalar_min: 0.0,
        scalar_max: 1.0,
        scalar_colormap: ScalarColormap::Viridis,
        hide_sor_outliers: false,
        ortho_edl_scale: 0.0,
        slice: SliceBox::default(),
        sse_lod_enabled: true,
        sse_pixel_threshold: 1.2,
    };

    let mut rq64 = PointCloudRenderer::new(&d64, wgpu::TextureFormat::Rgba8UnormSrgb);
    assert!(rq64.has_u64_compute());
    rq64.upload_spatial_quantized_chunks(&d64, &walls, &windex);
    let mut enc64 = d64.create_command_encoder(&Default::default());
    rq64.render_offscreen(&d64, &q64, &mut enc64, &wparams);
    q64.submit(Some(enc64.finish()));
    assert!(
        rq64.used_u64_compute_last_frame(),
        "64-bit compute must execute directly on 16B quantized chunks"
    );
    let (w, _h, rgba) = rq64.readback_offscreen_rgba(&d64, &q64).unwrap();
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
        "u64 compute q16 expected solid red front wall, got {red_center}"
    );
    assert_eq!(
        blue_bleed, 0,
        "u64 compute q16 rear blue wall bled through front red wall ({blue_bleed} px)"
    );
}

#[test]
fn headless_copc_lru_flythrough_enforces_vram_budget() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((device, queue)) = create_headless_device() else {
        return;
    };
    let mut renderer = PointCloudRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);

    // 1. Synthetic keyed COPC LRU test (always runs in CI).
    let pts_per_node = 512usize;
    let node_bytes = (pts_per_node * std::mem::size_of::<CloudPointGpu>()) as u64;
    let budget = node_bytes * 3;
    let mut lru = pcc_core::CopcLruStreamer::new(budget);
    for node_id in 0..8usize {
        let pts: Vec<CloudPointGpu> = (0..pts_per_node)
            .map(|i| {
                CloudPointGpu::new(
                    [node_id as f32 * 5.0 + (i as f32 * 0.01), 0.0, 0.0],
                    0.5,
                    [80, 200, 120, 255],
                    2,
                )
            })
            .collect();
        let evicted = lru.insert_and_evict(node_id, node_bytes, node_id == 0);
        for ev in evicted {
            renderer.evict_copc_chunk(ev as u64);
        }
        renderer.upsert_copc_chunk(&device, node_id as u64, &pts, 0.1);
        assert!(
            renderer.metrics().vram_bytes <= budget,
            "VRAM {} exceeded budget {}",
            renderer.metrics().vram_bytes,
            budget
        );
    }
    assert_eq!(renderer.copc_chunk_count(), 3);
    let mut cam = OrbitCamera::default();
    cam.fit_bounds([0.0, -5.0, -2.0], [40.0, 5.0, 2.0]);
    let params = RenderParams {
        view_proj: cam.view_proj(1.0),
        viewport_size: [128, 128],
        point_size: 4.0,
        color_mode: ColorMode::Rgb,
        highlight_class: None,
        class_mask: u32::MAX,
        interactive_lod: false,
        edl_strength: 0.0,
        use_compute_raster: false,
        z_min: -2.0,
        z_max: 2.0,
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
    let mut enc = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc, &params);
    queue.submit(Some(enc.finish()));
    let (_, _, rgba) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
    let fg = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[1] > 100)
        .count();
    assert!(fg > 10, "keyed COPC chunks must render visible pixels");

    // 2. Real COPC 1.0 root-open & flythrough check when fixture is available.
    let copc_path =
        std::path::Path::new("/home/jim/bridge-dev/data/exports/exp_8d92a72381eb.copc.laz");
    if copc_path.exists() {
        renderer.clear_copc_chunks();
        let t0 = std::time::Instant::now();
        let src = pcc_core::CopcStreamSource::open(copc_path).expect("open real COPC");
        let roots = src.root_node_indices();
        let root_pts = src.decode_node(roots[0]).expect("decode root COPC");
        renderer.upsert_copc_chunk(
            &device,
            roots[0] as u64,
            &root_pts,
            src.nodes[roots[0]].spacing as f32,
        );
        let first_ms = t0.elapsed().as_millis();
        assert!(
            first_ms < 500,
            "real COPC open + root decode should be fast (<500 ms debug), got {first_ms} ms"
        );
        assert!(renderer.copc_chunk_count() == 1);
    }
}

fn create_headless_device_u64() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::default();
    let Some(adapter) = block_on_simple(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        compatible_surface: None,
        force_fallback_adapter: false,
    })) else {
        assert!(
            !require_gpu_env(),
            "PCC_REQUIRE_GPU=1 set but no usable wgpu adapter found for u64 compute"
        );
        return None;
    };
    let sup = adapter.features();
    if !(sup.contains(wgpu::Features::SHADER_INT64)
        && sup.contains(wgpu::Features::SHADER_INT64_ATOMIC_MIN_MAX))
    {
        assert!(
            !require_gpu_env(),
            "PCC_REQUIRE_GPU=1 set but SHADER_INT64_ATOMIC_MIN_MAX is unavailable"
        );
        return None;
    }
    let dev = block_on_simple(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("pcc_headless_test_device_u64"),
            required_features: wgpu::Features::SHADER_INT64
                | wgpu::Features::SHADER_INT64_ATOMIC_MIN_MAX,
            required_limits: wgpu::Limits::default(),
            memory_hints: Default::default(),
        },
        None,
    ))
    .ok();
    if dev.is_none() {
        assert!(
            !require_gpu_env(),
            "PCC_REQUIRE_GPU=1 set but 64-bit atomic wgpu request_device failed"
        );
    }
    dev
}

fn linear_to_srgb_u8(c: f32) -> u8 {
    let s = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn build_flat_scalar_grid(nx: usize, ny: usize) -> (Vec<CloudPointGpu>, [f32; 3], [f32; 3]) {
    let mut pts = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        for ix in 0..nx {
            let x = (ix as f32 / (nx.saturating_sub(1).max(1) as f32) - 0.5) * 20.0;
            let y = (iy as f32 / (ny.saturating_sub(1).max(1) as f32) - 0.5) * 20.0;
            pts.push(CloudPointGpu::new([x, y, 0.0], 0.5, [255, 0, 255, 255], 2));
        }
    }
    (pts, [-10.0, -10.0, -1.0], [10.0, 10.0, 1.0])
}

fn is_bg_pixel(px: &[u8]) -> bool {
    pixel_close(px, [10, 12, 15], 4) || pixel_close(px, [36, 41, 48], 4)
}

fn pixel_close(px: &[u8], expected: [u8; 3], tol: i32) -> bool {
    (px[0] as i32 - expected[0] as i32).abs() <= tol
        && (px[1] as i32 - expected[1] as i32).abs() <= tol
        && (px[2] as i32 - expected[2] as i32).abs() <= tol
}

fn scalar_test_params(
    cam: &OrbitCamera,
    use_compute_raster: bool,
    color_mode: ColorMode,
    scalar_min: f32,
    scalar_max: f32,
    scalar_colormap: ScalarColormap,
) -> RenderParams {
    RenderParams {
        view_proj: cam.view_proj(1.0),
        viewport_size: [128, 128],
        point_size: 2.0,
        color_mode,
        highlight_class: None,
        class_mask: u32::MAX,
        interactive_lod: false,
        edl_strength: 0.0,
        use_compute_raster,
        z_min: -1.0,
        z_max: 1.0,
        intensity_min: 0.0,
        intensity_max: 1.0,
        intensity_colormap: IntensityColormap::Grayscale,
        scalar_min,
        scalar_max,
        scalar_colormap,
        hide_sor_outliers: false,
        ortho_edl_scale: 0.0,
        slice: SliceBox::default(),
        sse_lod_enabled: false,
        sse_pixel_threshold: 1.2,
    }
}

fn count_diff_pixels(a: &[u8], b: &[u8]) -> usize {
    a.as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0.iter())
        .filter(|(pa, pb)| {
            (pa[0] as i32 - pb[0] as i32).abs() > 4
                || (pa[1] as i32 - pb[1] as i32).abs() > 4
                || (pa[2] as i32 - pb[2] as i32).abs() > 4
        })
        .count()
}

#[test]
fn scalar_aux_zero_vram_regression_and_uniform_only_updates() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((device, queue)) = create_headless_device() else {
        return;
    };

    let (pts, bmin, bmax) = build_flat_scalar_grid(40, 40);
    let mut cam = OrbitCamera::default();
    cam.fit_bounds(bmin, bmax);
    cam.set_top_ortho_view();

    let mut renderer = PointCloudRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);
    renderer.upload_points(&device, &pts);
    let baseline_vram = renderer.metrics().vram_bytes;
    assert_eq!(renderer.aux_vram_bytes(), 0);
    assert_eq!(renderer.aux_upload_count(), 0);

    // Default RGB render allocates zero aux buffers.
    let rgb_params = scalar_test_params(
        &cam,
        false,
        ColorMode::Rgb,
        0.0,
        1.0,
        ScalarColormap::Viridis,
    );
    let mut enc = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc, &rgb_params);
    queue.submit(Some(enc.finish()));
    assert_eq!(renderer.aux_vram_bytes(), 0);
    assert_eq!(renderer.aux_upload_count(), 0);
    assert_eq!(renderer.metrics().vram_bytes, baseline_vram);

    // Upload gradient aux_u32 once.
    let aux: Vec<u32> = (0..pts.len())
        .map(|i| ((i as f32) / ((pts.len() - 1) as f32) * 10.0).to_bits())
        .collect();
    renderer.set_scalar_aux(&device, &aux, None).unwrap();
    let expected_aux_bytes = (pts.len() * 4) as u64;
    let gen_after_set = renderer.aux_generation();
    assert_eq!(renderer.aux_vram_bytes(), expected_aux_bytes);
    assert_eq!(renderer.aux_upload_count(), 1);
    assert_eq!(renderer.aux_bytes_uploaded(), expected_aux_bytes);
    assert_eq!(
        renderer.metrics().vram_bytes,
        baseline_vram + expected_aux_bytes
    );

    let passes_before = renderer.render_pass_count();
    let p_viridis = scalar_test_params(
        &cam,
        false,
        ColorMode::ScalarField,
        0.0,
        10.0,
        ScalarColormap::Viridis,
    );
    let mut enc1 = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc1, &p_viridis);
    queue.submit(Some(enc1.finish()));
    let (_, _, px_viridis) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
    assert_eq!(renderer.render_pass_count(), passes_before + 1);
    assert_eq!(renderer.aux_bytes_uploaded(), expected_aux_bytes);
    assert_eq!(renderer.aux_generation(), gen_after_set);
    assert_eq!(
        renderer.metrics().vram_bytes,
        baseline_vram + expected_aux_bytes
    );

    // Switching colormap updates uniforms ONLY (zero aux buffer re-upload).
    let p_turbo = scalar_test_params(
        &cam,
        false,
        ColorMode::ScalarField,
        0.0,
        10.0,
        ScalarColormap::Turbo,
    );
    let mut enc2 = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc2, &p_turbo);
    queue.submit(Some(enc2.finish()));
    let (_, _, px_turbo) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
    assert_eq!(renderer.render_pass_count(), passes_before + 2);
    assert_eq!(renderer.aux_bytes_uploaded(), expected_aux_bytes);
    assert_eq!(renderer.aux_generation(), gen_after_set);
    assert_eq!(
        renderer.metrics().vram_bytes,
        baseline_vram + expected_aux_bytes
    );
    assert!(
        count_diff_pixels(&px_viridis, &px_turbo) > 20,
        "switching colormap must change rendered scalar pixels"
    );

    // Narrowing scalar clamp updates uniforms ONLY (zero aux buffer re-upload).
    let p_clamp = scalar_test_params(
        &cam,
        false,
        ColorMode::ScalarField,
        2.0,
        4.0,
        ScalarColormap::Turbo,
    );
    let mut enc3 = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc3, &p_clamp);
    queue.submit(Some(enc3.finish()));
    let (_, _, px_clamp) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
    assert_eq!(renderer.render_pass_count(), passes_before + 3);
    assert_eq!(renderer.aux_bytes_uploaded(), expected_aux_bytes);
    assert_eq!(renderer.aux_generation(), gen_after_set);
    assert_eq!(
        renderer.metrics().vram_bytes,
        baseline_vram + expected_aux_bytes
    );
    assert!(
        count_diff_pixels(&px_turbo, &px_clamp) > 20,
        "narrowing scalar clamp must change rendered scalar pixels"
    );

    // Clearing aux restores exact baseline VRAM, and a repeat no-op clear preserves the render cache.
    renderer.clear_scalar_aux(&device);
    assert_eq!(renderer.aux_vram_bytes(), 0);
    assert_eq!(renderer.metrics().vram_bytes, baseline_vram);
    let mut enc_rgb = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc_rgb, &rgb_params);
    queue.submit(Some(enc_rgb.finish()));
    let passes_after_rgb = renderer.render_pass_count();
    let gen_after_clear = renderer.aux_generation();
    renderer.clear_scalar_aux(&device);
    assert_eq!(renderer.aux_generation(), gen_after_clear);
    let mut enc_noop = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc_noop, &rgb_params);
    queue.submit(Some(enc_noop.finish()));
    assert_eq!(
        renderer.render_pass_count(),
        passes_after_rgb,
        "no-op clear_scalar_aux must not invalidate render cache"
    );

    // Re-uploading points after setting aux cleanly drops aux and bumps aux_generation.
    renderer.set_scalar_aux(&device, &aux, None).unwrap();
    let gen_before_reupload = renderer.aux_generation();
    assert_eq!(renderer.aux_vram_bytes(), expected_aux_bytes);
    renderer.upload_points(&device, &pts);
    assert_eq!(renderer.aux_vram_bytes(), 0);
    assert_eq!(renderer.metrics().vram_bytes, baseline_vram);
    assert!(renderer.aux_generation() > gen_before_reupload);
}

#[test]
fn scalar_nodata_sentinel_renders_neutral_across_all_four_pipelines() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((device, queue)) = create_headless_device() else {
        return;
    };

    let expected_neutral = [
        linear_to_srgb_u8(80.0 / 255.0),
        linear_to_srgb_u8(84.0 / 255.0),
        linear_to_srgb_u8(92.0 / 255.0),
    ];
    let (pts, bmin, bmax) = build_flat_scalar_grid(48, 48);
    let nodata_aux = vec![SCALAR_NODATA_U32; pts.len()];
    let index = pcc_core::build_spatial_index(&pts, 512);
    let mut cam = OrbitCamera::default();
    cam.fit_bounds(bmin, bmax);
    cam.set_top_ortho_view();

    let assert_all_lit_neutral = |label: &str, rgba: &[u8]| {
        let mut lit = 0usize;
        for px in rgba.as_chunks::<4>().0 {
            if is_bg_pixel(px) {
                continue;
            }
            lit += 1;
            assert!(
                pixel_close(px, expected_neutral, 4),
                "{label}: expected neutral {expected_neutral:?}, got {:?}",
                &px[..3]
            );
        }
        assert!(lit > 100, "{label}: expected >100 lit pixels, got {lit}");
    };

    // 1. Standard device: shader.wgsl, shader_q16.wgsl, compute_raster.wgsl (both 20B and q16).
    let mut renderer = PointCloudRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);
    let p_hw = scalar_test_params(
        &cam,
        false,
        ColorMode::ScalarField,
        0.0,
        1.0,
        ScalarColormap::Turbo,
    );
    let p_cs = scalar_test_params(
        &cam,
        true,
        ColorMode::ScalarField,
        0.0,
        1.0,
        ScalarColormap::Turbo,
    );

    renderer.upload_points(&device, &pts);
    renderer.set_scalar_aux(&device, &nodata_aux, None).unwrap();
    let mut enc = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc, &p_hw);
    queue.submit(Some(enc.finish()));
    let (_, _, hw_20) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
    assert_all_lit_neutral("shader.wgsl", &hw_20);

    let mut enc = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc, &p_cs);
    queue.submit(Some(enc.finish()));
    let (_, _, cs_20) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
    assert_all_lit_neutral("compute_raster.wgsl (20B)", &cs_20);

    renderer.upload_spatial_quantized_chunks(&device, &pts, &index);
    renderer
        .set_scalar_aux(&device, &nodata_aux, Some(&index))
        .unwrap();
    let mut enc = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc, &p_hw);
    queue.submit(Some(enc.finish()));
    let (_, _, hw_q16) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
    assert_all_lit_neutral("shader_q16.wgsl", &hw_q16);

    let mut enc = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc, &p_cs);
    queue.submit(Some(enc.finish()));
    let (_, _, cs_q16) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
    assert_all_lit_neutral("compute_raster.wgsl (q16)", &cs_q16);

    // 2. Mixed valid (x < 0 -> Diverging high red) + nodata (x >= 0 -> neutral)
    //    over shuffled spatial quantized chunks verifies SpatialIndex aux gather alignment.
    let mixed_aux: Vec<u32> = pts
        .iter()
        .map(|p| {
            if p.pos[0] < 0.0 {
                1.0f32.to_bits()
            } else {
                SCALAR_NODATA_U32
            }
        })
        .collect();
    let p_mixed = scalar_test_params(
        &cam,
        false,
        ColorMode::ScalarField,
        0.0,
        1.0,
        ScalarColormap::Diverging,
    );
    renderer
        .set_scalar_aux(&device, &mixed_aux, Some(&index))
        .unwrap();
    let mut enc = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc, &p_mixed);
    queue.submit(Some(enc.finish()));
    let (w, h, mixed_rgba) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
    let mut left_vivid = 0usize;
    let mut right_neutral = 0usize;
    let mut right_vivid = 0usize;
    for y in 0..h {
        for x in 0..w {
            let off = ((y * w + x) * 4) as usize;
            let px = &mixed_rgba[off..off + 4];
            if is_bg_pixel(px) {
                continue;
            }
            let is_red_high = px[0] > 200 && px[2] < 160;
            if x < w / 2 - 4 {
                if is_red_high {
                    left_vivid += 1;
                }
            } else if x > w / 2 + 4 {
                if pixel_close(px, expected_neutral, 4) {
                    right_neutral += 1;
                }
                if is_red_high {
                    right_vivid += 1;
                }
            }
        }
    }
    assert!(
        left_vivid > 40,
        "left half should show valid Diverging high color, got {left_vivid}"
    );
    assert!(
        right_neutral > 40,
        "right half should show neutral nodata color, got {right_neutral}"
    );
    assert_eq!(
        right_vivid, 0,
        "right half nodata must not leak valid scalar color"
    );

    // 3. Optional 64-bit atomic compute rasterizer (compute_raster_u64.wgsl).
    if let Some((dev64, queue64)) = create_headless_device_u64() {
        let mut r64 = PointCloudRenderer::new(&dev64, wgpu::TextureFormat::Rgba8UnormSrgb);
        assert!(r64.has_u64_compute());
        r64.upload_points(&dev64, &pts);
        r64.set_scalar_aux(&dev64, &nodata_aux, None).unwrap();
        let mut enc = dev64.create_command_encoder(&Default::default());
        r64.render_offscreen(&dev64, &queue64, &mut enc, &p_cs);
        queue64.submit(Some(enc.finish()));
        assert!(r64.used_u64_compute_last_frame());
        let (_, _, u64_20) = r64.readback_offscreen_rgba(&dev64, &queue64).unwrap();
        assert_all_lit_neutral("compute_raster_u64.wgsl (20B)", &u64_20);

        r64.upload_spatial_quantized_chunks(&dev64, &pts, &index);
        r64.set_scalar_aux(&dev64, &nodata_aux, Some(&index))
            .unwrap();
        let mut enc = dev64.create_command_encoder(&Default::default());
        r64.render_offscreen(&dev64, &queue64, &mut enc, &p_cs);
        queue64.submit(Some(enc.finish()));
        assert!(r64.used_u64_compute_last_frame());
        let (_, _, u64_q16) = r64.readback_offscreen_rgba(&dev64, &queue64).unwrap();
        assert_all_lit_neutral("compute_raster_u64.wgsl (q16)", &u64_q16);
    }
}

#[test]
fn scalar_lod_stride_alignment() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((device, queue)) = create_headless_device() else {
        return;
    };

    let expected_neutral = [
        linear_to_srgb_u8(80.0 / 255.0),
        linear_to_srgb_u8(84.0 / 255.0),
        linear_to_srgb_u8(92.0 / 255.0),
    ];
    let (pts, bmin, bmax) = build_flat_scalar_grid(40, 40);
    let lod_cap = 400usize;
    let mut cam = OrbitCamera::default();
    cam.fit_bounds(bmin, bmax);
    cam.set_top_ortho_view();

    let mut renderer = PointCloudRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);
    renderer.set_lod_budget(lod_cap);
    renderer.upload_points(&device, &pts);
    let aux: Vec<u32> = pts
        .iter()
        .map(|p| {
            if p.pos[0] < 0.0 {
                1.0f32.to_bits()
            } else {
                SCALAR_NODATA_U32
            }
        })
        .collect();
    renderer.set_scalar_aux(&device, &aux, None).unwrap();
    assert_eq!(
        renderer.aux_vram_bytes(),
        ((pts.len() + lod_cap) * 4) as u64,
        "aux VRAM must account for both full VBO and LOD aux buffers"
    );

    let mut params = scalar_test_params(
        &cam,
        false,
        ColorMode::ScalarField,
        0.0,
        1.0,
        ScalarColormap::Diverging,
    );
    params.interactive_lod = true;
    let mut enc = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc, &params);
    queue.submit(Some(enc.finish()));
    let (w, h, rgba) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
    let mut left_vivid = 0usize;
    let mut right_neutral = 0usize;
    let mut right_vivid = 0usize;
    for y in 0..h {
        for x in 0..w {
            let off = ((y * w + x) * 4) as usize;
            let px = &rgba[off..off + 4];
            if is_bg_pixel(px) {
                continue;
            }
            let is_red_high = px[0] > 200 && px[2] < 160;
            if x < w / 2 - 4 {
                if is_red_high {
                    left_vivid += 1;
                }
            } else if x > w / 2 + 4 {
                if pixel_close(px, expected_neutral, 4) {
                    right_neutral += 1;
                }
                if is_red_high {
                    right_vivid += 1;
                }
            }
        }
    }
    assert!(
        left_vivid > 20,
        "LOD left half should show valid Diverging high color, got {left_vivid}"
    );
    assert!(
        right_neutral > 20,
        "LOD right half should show neutral nodata color, got {right_neutral}"
    );
    assert_eq!(
        right_vivid, 0,
        "LOD right half nodata must not leak valid scalar color"
    );
}

#[test]
fn scalar_spatial_chunk_gradient_monotonic_x() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((device, queue)) = create_headless_device() else {
        return;
    };

    let (pts, bmin, bmax) = build_flat_scalar_grid(64, 48);
    let index = pcc_core::build_spatial_index(&pts, 256);
    assert!(index.chunks.len() > 4);
    let grad_aux: Vec<u32> = pts.iter().map(|p| (p.pos[0] + 10.0).to_bits()).collect();

    let mut cam = OrbitCamera::default();
    cam.fit_bounds(bmin, bmax);
    cam.set_top_ortho_view();

    let mut renderer = PointCloudRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);
    renderer.upload_spatial_quantized_chunks(&device, &pts, &index);
    renderer
        .set_scalar_aux(&device, &grad_aux, Some(&index))
        .unwrap();

    let assert_monotonic_x = |label: &str,
                              r: &mut PointCloudRenderer,
                              d: &wgpu::Device,
                              q: &wgpu::Queue,
                              use_compute: bool| {
        let params = scalar_test_params(
            &cam,
            use_compute,
            ColorMode::ScalarField,
            0.0,
            20.0,
            ScalarColormap::Grayscale,
        );
        let mut enc = d.create_command_encoder(&Default::default());
        r.render_offscreen(d, q, &mut enc, &params);
        q.submit(Some(enc.finish()));
        let (w, h, rgba) = r.readback_offscreen_rgba(d, q).unwrap();

        let mut sums = [0f64; 4];
        let mut counts = [0usize; 4];
        for y in 0..h {
            for x in 0..w {
                let off = ((y * w + x) * 4) as usize;
                let px = &rgba[off..off + 4];
                if is_bg_pixel(px) {
                    continue;
                }
                let band = ((x * 4) / w).min(3) as usize;
                sums[band] += px[0] as f64;
                counts[band] += 1;
            }
        }
        let means: Vec<f64> = (0..4)
            .map(|b| {
                assert!(
                    counts[b] > 20,
                    "{label}: band {b} expected >20 lit pixels, got {}",
                    counts[b]
                );
                sums[b] / counts[b] as f64
            })
            .collect();
        assert!(
            means[0] < means[1] && means[1] < means[2] && means[2] < means[3],
            "{label}: expected monotonic increasing luminance across shuffled spatial chunks, got {means:?}"
        );
    };

    assert_monotonic_x("hw q16", &mut renderer, &device, &queue, false);
    assert_monotonic_x("compute32 q16", &mut renderer, &device, &queue, true);
    if let Some((dev64, queue64)) = create_headless_device_u64() {
        let mut r64 = PointCloudRenderer::new(&dev64, wgpu::TextureFormat::Rgba8UnormSrgb);
        r64.upload_spatial_quantized_chunks(&dev64, &pts, &index);
        r64.set_scalar_aux(&dev64, &grad_aux, Some(&index)).unwrap();
        assert_monotonic_x("compute64 q16", &mut r64, &dev64, &queue64, true);
        assert!(r64.used_u64_compute_last_frame());
    }

    // 20B upload_points path (hw + compute32 + compute64).
    renderer.upload_points(&device, &pts);
    renderer.set_scalar_aux(&device, &grad_aux, None).unwrap();
    assert_monotonic_x("hw 20B", &mut renderer, &device, &queue, false);
    assert_monotonic_x("compute32 20B", &mut renderer, &device, &queue, true);
    if let Some((dev64, queue64)) = create_headless_device_u64() {
        let mut r64 = PointCloudRenderer::new(&dev64, wgpu::TextureFormat::Rgba8UnormSrgb);
        r64.upload_points(&dev64, &pts);
        r64.set_scalar_aux(&dev64, &grad_aux, None).unwrap();
        assert_monotonic_x("compute64 20B", &mut r64, &dev64, &queue64, true);
        assert!(r64.used_u64_compute_last_frame());
    }

    // Spatial chunk > 64 m span falls back to 20B VBO inside upload_spatial_quantized_chunks.
    let wide_pts: Vec<CloudPointGpu> = pts
        .iter()
        .map(|p| CloudPointGpu::new([p.pos[0] * 4.0, p.pos[1], p.pos[2]], 0.5, p.rgba, 2))
        .collect();
    let wide_grad: Vec<u32> = wide_pts
        .iter()
        .map(|p| ((p.pos[0] + 40.0) * 0.25).to_bits())
        .collect();
    let wide_index = pcc_core::build_spatial_index(&wide_pts, wide_pts.len());
    let mut wide_cam = OrbitCamera::default();
    wide_cam.fit_bounds([-40.0, -10.0, -1.0], [40.0, 10.0, 1.0]);
    wide_cam.set_top_ortho_view();
    let assert_wide_monotonic =
        |label: &str, r: &mut PointCloudRenderer, d: &wgpu::Device, q: &wgpu::Queue, cs: bool| {
            let params = scalar_test_params(
                &wide_cam,
                cs,
                ColorMode::ScalarField,
                0.0,
                20.0,
                ScalarColormap::Grayscale,
            );
            let mut enc = d.create_command_encoder(&Default::default());
            r.render_offscreen(d, q, &mut enc, &params);
            q.submit(Some(enc.finish()));
            let (w, h, rgba) = r.readback_offscreen_rgba(d, q).unwrap();
            let mut sums = [0f64; 4];
            let mut counts = [0usize; 4];
            for y in 0..h {
                for x in 0..w {
                    let off = ((y * w + x) * 4) as usize;
                    let px = &rgba[off..off + 4];
                    if is_bg_pixel(px) {
                        continue;
                    }
                    let band = ((x * 4) / w).min(3) as usize;
                    sums[band] += px[0] as f64;
                    counts[band] += 1;
                }
            }
            let means: Vec<f64> = (0..4)
                .map(|b| {
                    assert!(
                        counts[b] > 10,
                        "{label}: band {b} expected >10 lit pixels, got {}",
                        counts[b]
                    );
                    sums[b] / counts[b] as f64
                })
                .collect();
            assert!(
            means[0] < means[1] && means[1] < means[2] && means[2] < means[3],
            "{label}: expected monotonic luminance across >64m 20B spatial fallback, got {means:?}"
        );
        };
    let mut wide_renderer = PointCloudRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);
    wide_renderer.upload_spatial_quantized_chunks(&device, &wide_pts, &wide_index);
    assert_eq!(
        wide_renderer.metrics().vram_bytes,
        (wide_pts.len() * 20) as u64,
        "span >64 m must fall back to 20B VBO"
    );
    wide_renderer
        .set_scalar_aux(&device, &wide_grad, Some(&wide_index))
        .unwrap();
    assert_wide_monotonic(
        "spatial 20B fallback hw",
        &mut wide_renderer,
        &device,
        &queue,
        false,
    );
    assert_wide_monotonic(
        "spatial 20B fallback compute32",
        &mut wide_renderer,
        &device,
        &queue,
        true,
    );
    if let Some((dev64, queue64)) = create_headless_device_u64() {
        let mut r64 = PointCloudRenderer::new(&dev64, wgpu::TextureFormat::Rgba8UnormSrgb);
        r64.upload_spatial_quantized_chunks(&dev64, &wide_pts, &wide_index);
        r64.set_scalar_aux(&dev64, &wide_grad, Some(&wide_index))
            .unwrap();
        assert_wide_monotonic(
            "spatial 20B fallback compute64",
            &mut r64,
            &dev64,
            &queue64,
            true,
        );
        assert!(r64.used_u64_compute_last_frame());
    }
}

#[test]
fn scalar_linear_multi_append_gradient_monotonic() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((device, queue)) = create_headless_device() else {
        return;
    };

    let (pts, bmin, bmax) = build_flat_scalar_grid(64, 48);
    let mid = pts.len() / 2;
    let grad_aux: Vec<u32> = pts.iter().map(|p| (p.pos[0] + 10.0).to_bits()).collect();
    let mut cam = OrbitCamera::default();
    cam.fit_bounds(bmin, bmax);
    cam.set_top_ortho_view();

    let assert_monotonic =
        |label: &str, r: &mut PointCloudRenderer, d: &wgpu::Device, q: &wgpu::Queue, cs: bool| {
            let params = scalar_test_params(
                &cam,
                cs,
                ColorMode::ScalarField,
                0.0,
                20.0,
                ScalarColormap::Grayscale,
            );
            let mut enc = d.create_command_encoder(&Default::default());
            r.render_offscreen(d, q, &mut enc, &params);
            q.submit(Some(enc.finish()));
            let (w, h, rgba) = r.readback_offscreen_rgba(d, q).unwrap();
            let mut sums = [0f64; 4];
            let mut counts = [0usize; 4];
            for y in 0..h {
                for x in 0..w {
                    let off = ((y * w + x) * 4) as usize;
                    let px = &rgba[off..off + 4];
                    if is_bg_pixel(px) {
                        continue;
                    }
                    let band = ((x * 4) / w).min(3) as usize;
                    sums[band] += px[0] as f64;
                    counts[band] += 1;
                }
            }
            let means: Vec<f64> = (0..4)
                .map(|b| {
                    assert!(counts[b] > 20, "{label}: band {b} lit={}", counts[b]);
                    sums[b] / counts[b] as f64
                })
                .collect();
            assert!(
                means[0] < means[1] && means[1] < means[2] && means[2] < means[3],
                "{label}: multi-append linear gradient not monotonic: {means:?}"
            );
        };

    let mut renderer = PointCloudRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);
    renderer.append_point_chunk(&device, &pts[..mid]);
    renderer.append_point_chunk(&device, &pts[mid..]);
    renderer.set_scalar_aux(&device, &grad_aux, None).unwrap();
    assert_monotonic("multi-append hw 20B", &mut renderer, &device, &queue, false);
    assert_monotonic(
        "multi-append compute32 20B",
        &mut renderer,
        &device,
        &queue,
        true,
    );
    if let Some((dev64, queue64)) = create_headless_device_u64() {
        let mut r64 = PointCloudRenderer::new(&dev64, wgpu::TextureFormat::Rgba8UnormSrgb);
        r64.append_point_chunk(&dev64, &pts[..mid]);
        r64.append_point_chunk(&dev64, &pts[mid..]);
        r64.set_scalar_aux(&dev64, &grad_aux, None).unwrap();
        assert_monotonic(
            "multi-append compute64 20B",
            &mut r64,
            &dev64,
            &queue64,
            true,
        );
        assert!(r64.used_u64_compute_last_frame());
    }
}

#[test]
fn scalar_nonfinite_bits_render_neutral_all_pipelines() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((device, queue)) = create_headless_device() else {
        return;
    };

    let expected_neutral = [
        linear_to_srgb_u8(80.0 / 255.0),
        linear_to_srgb_u8(84.0 / 255.0),
        linear_to_srgb_u8(92.0 / 255.0),
    ];
    let (pts, bmin, bmax) = build_flat_scalar_grid(48, 48);
    let patterns = [
        f32::NAN.to_bits(),
        f32::INFINITY.to_bits(),
        f32::NEG_INFINITY.to_bits(),
        0xFFC0_0000u32,
    ];
    let nonfinite_aux: Vec<u32> = (0..pts.len())
        .map(|i| patterns[i % patterns.len()])
        .collect();
    let index = pcc_core::build_spatial_index(&pts, 512);
    let mut cam = OrbitCamera::default();
    cam.fit_bounds(bmin, bmax);
    cam.set_top_ortho_view();

    let assert_neutral = |label: &str, rgba: &[u8]| {
        let mut lit = 0usize;
        for px in rgba.as_chunks::<4>().0 {
            if is_bg_pixel(px) {
                continue;
            }
            lit += 1;
            assert!(
                pixel_close(px, expected_neutral, 4),
                "{label}: non-finite bit pattern must render neutral {expected_neutral:?}, got {:?}",
                &px[..3]
            );
        }
        assert!(lit > 100, "{label}: expected >100 lit pixels, got {lit}");
    };

    let p_hw = scalar_test_params(
        &cam,
        false,
        ColorMode::ScalarField,
        0.0,
        1.0,
        ScalarColormap::Turbo,
    );
    let p_cs = scalar_test_params(
        &cam,
        true,
        ColorMode::ScalarField,
        0.0,
        1.0,
        ScalarColormap::Turbo,
    );
    let mut renderer = PointCloudRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);

    renderer.upload_points(&device, &pts);
    renderer
        .set_scalar_aux(&device, &nonfinite_aux, None)
        .unwrap();
    let mut enc = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc, &p_hw);
    queue.submit(Some(enc.finish()));
    let (_, _, rgba) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
    assert_neutral("nonfinite hw 20B", &rgba);
    let mut enc = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc, &p_cs);
    queue.submit(Some(enc.finish()));
    let (_, _, rgba) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
    assert_neutral("nonfinite compute32 20B", &rgba);

    renderer.upload_spatial_quantized_chunks(&device, &pts, &index);
    renderer
        .set_scalar_aux(&device, &nonfinite_aux, Some(&index))
        .unwrap();
    let mut enc = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc, &p_hw);
    queue.submit(Some(enc.finish()));
    let (_, _, rgba) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
    assert_neutral("nonfinite hw q16", &rgba);
    let mut enc = device.create_command_encoder(&Default::default());
    renderer.render_offscreen(&device, &queue, &mut enc, &p_cs);
    queue.submit(Some(enc.finish()));
    let (_, _, rgba) = renderer.readback_offscreen_rgba(&device, &queue).unwrap();
    assert_neutral("nonfinite compute32 q16", &rgba);

    if let Some((dev64, queue64)) = create_headless_device_u64() {
        let mut r64 = PointCloudRenderer::new(&dev64, wgpu::TextureFormat::Rgba8UnormSrgb);
        r64.upload_points(&dev64, &pts);
        r64.set_scalar_aux(&dev64, &nonfinite_aux, None).unwrap();
        let mut enc = dev64.create_command_encoder(&Default::default());
        r64.render_offscreen(&dev64, &queue64, &mut enc, &p_cs);
        queue64.submit(Some(enc.finish()));
        assert!(r64.used_u64_compute_last_frame());
        let (_, _, rgba) = r64.readback_offscreen_rgba(&dev64, &queue64).unwrap();
        assert_neutral("nonfinite compute64 20B", &rgba);

        r64.upload_spatial_quantized_chunks(&dev64, &pts, &index);
        r64.set_scalar_aux(&dev64, &nonfinite_aux, Some(&index))
            .unwrap();
        let mut enc = dev64.create_command_encoder(&Default::default());
        r64.render_offscreen(&dev64, &queue64, &mut enc, &p_cs);
        queue64.submit(Some(enc.finish()));
        assert!(r64.used_u64_compute_last_frame());
        let (_, _, rgba) = r64.readback_offscreen_rgba(&dev64, &queue64).unwrap();
        assert_neutral("nonfinite compute64 q16", &rgba);
    }
}

#[test]
fn set_scalar_aux_validation_and_lod_rebuild_generation() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((device, _queue)) = create_headless_device() else {
        return;
    };
    let (pts, _, _) = build_flat_scalar_grid(40, 40);
    let aux_ok = vec![1.0f32.to_bits(); pts.len()];
    let aux_short = vec![1.0f32.to_bits(); pts.len() - 1];
    let aux_long = vec![1.0f32.to_bits(); pts.len() + 1];

    // Linear length mismatch rejected fail-closed without mutating existing aux.
    let mut renderer = PointCloudRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);
    renderer.set_lod_budget(400);
    renderer.upload_points(&device, &pts);
    renderer.set_scalar_aux(&device, &aux_ok, None).unwrap();
    let gen0 = renderer.aux_generation();
    let bytes0 = renderer.aux_vram_bytes();
    assert!(renderer.set_scalar_aux(&device, &aux_short, None).is_err());
    assert!(renderer.set_scalar_aux(&device, &aux_long, None).is_err());
    assert_eq!(renderer.aux_generation(), gen0);
    assert_eq!(renderer.aux_vram_bytes(), bytes0);

    // rebuild_lod_vbo clears aux and bumps aux_generation so callers know to re-upload.
    renderer.rebuild_lod_vbo(&device, &pts);
    assert!(!renderer.has_scalar_aux());
    assert!(renderer.aux_generation() > gen0);

    // Spatial chunks reject missing SpatialIndex and length mismatch fail-closed.
    let index = pcc_core::build_spatial_index(&pts, 256);
    renderer.upload_spatial_quantized_chunks(&device, &pts, &index);
    assert!(renderer.set_scalar_aux(&device, &aux_ok, None).is_err());
    assert!(renderer
        .set_scalar_aux(&device, &aux_short, Some(&index))
        .is_err());
    assert!(!renderer.has_scalar_aux());
    assert!(renderer
        .set_scalar_aux(&device, &aux_ok, Some(&index))
        .is_ok());
    assert!(renderer.has_scalar_aux());
}

#[test]
fn quantized_12b_slab_packing_saves_40pct_and_preserves_parity_and_scalars() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((device, queue)) = create_headless_device() else {
        return;
    };
    let (pts, bmin, bmax) = build_flat_scalar_grid(64, 64);
    let grad_aux: Vec<u32> = pts
        .iter()
        .map(|p| ((p.pos[0] + 10.0) / 20.0).clamp(0.0, 1.0).to_bits())
        .collect();
    let mut cam = OrbitCamera::default();
    cam.fit_bounds(bmin, bmax);
    cam.set_top_ortho_view();
    let index = pcc_core::build_spatial_index(&pts, 512);
    assert!(
        index.chunks.len() >= 4,
        "expected multiple spatial chunks to test non-zero slab offsets"
    );

    let rgb_params = |use_compute: bool| RenderParams {
        view_proj: cam.view_proj(1.0),
        viewport_size: [160, 160],
        point_size: 4.0,
        color_mode: ColorMode::Rgb,
        highlight_class: None,
        class_mask: u32::MAX,
        interactive_lod: false,
        edl_strength: 0.0,
        use_compute_raster: use_compute,
        z_min: -2.0,
        z_max: 2.0,
        intensity_min: 0.0,
        intensity_max: 1.0,
        intensity_colormap: IntensityColormap::Grayscale,
        scalar_min: 0.0,
        scalar_max: 1.0,
        scalar_colormap: ScalarColormap::Grayscale,
        hide_sor_outliers: false,
        ortho_edl_scale: cam.ortho_edl_scale(),
        slice: SliceBox::default(),
        sse_lod_enabled: false,
        sse_pixel_threshold: 1.2,
    };

    let mut r20 = PointCloudRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);
    r20.upload_spatial_chunks(&device, &pts, &index);
    let vram_20 = r20.metrics().vram_bytes;
    let mut e20 = device.create_command_encoder(&Default::default());
    r20.render_offscreen(&device, &queue, &mut e20, &rgb_params(false));
    queue.submit(Some(e20.finish()));
    let (_, _, px20) = r20.readback_offscreen_rgba(&device, &queue).unwrap();

    let mut r12 = PointCloudRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);
    r12.upload_spatial_quantized_chunks_with_queue(&device, &queue, &pts, &index);
    let vram_12 = r12.metrics().vram_bytes;
    assert_eq!(
        vram_12,
        (pts.len() * 12) as u64,
        "12B slab-packed VRAM ({vram_12}) must equal exactly pts * 12"
    );
    assert!(
        vram_12 * 10 <= vram_20 * 6 + 1024,
        "12B VRAM ({vram_12}) must save ~40% vs 20B ({vram_20})"
    );

    let check_iou =
        |label: &str, r: &mut PointCloudRenderer, d: &wgpu::Device, q: &wgpu::Queue, cs: bool| {
            let mut enc = d.create_command_encoder(&Default::default());
            r.render_offscreen(d, q, &mut enc, &rgb_params(cs));
            q.submit(Some(enc.finish()));
            let (_, _, px12) = r.readback_offscreen_rgba(d, q).unwrap();
            let fg = |p: &[u8]| !is_bg_pixel(p);
            let mut both = 0usize;
            let mut union = 0usize;
            for (a, b) in px20.as_chunks::<4>().0.iter().zip(px12.as_chunks::<4>().0) {
                let fa = fg(a);
                let fb = fg(b);
                if fa && fb {
                    both += 1;
                }
                if fa || fb {
                    union += 1;
                }
            }
            assert!(union > 500, "{label}: expected >500 lit pixels");
            let iou = both as f64 / union as f64;
            assert!(iou > 0.95, "{label}: IoU {iou:.4} must exceed 0.95");
        };

    check_iou("12B slab hw", &mut r12, &device, &queue, false);
    check_iou("12B slab compute32", &mut r12, &device, &queue, true);

    r12.set_scalar_aux(&device, &grad_aux, Some(&index))
        .unwrap();
    let assert_monotonic =
        |label: &str, r: &mut PointCloudRenderer, d: &wgpu::Device, q: &wgpu::Queue, cs: bool| {
            let p = scalar_test_params(
                &cam,
                cs,
                ColorMode::ScalarField,
                0.0,
                1.0,
                ScalarColormap::Grayscale,
            );
            let mut enc = d.create_command_encoder(&Default::default());
            r.render_offscreen(d, q, &mut enc, &p);
            q.submit(Some(enc.finish()));
            let (w, h, rgba) = r.readback_offscreen_rgba(d, q).unwrap();
            let mut sums = [0f64; 4];
            let mut counts = [0usize; 4];
            for y in 0..h {
                for x in 0..w {
                    let off = ((y * w + x) * 4) as usize;
                    let px = &rgba[off..off + 4];
                    if is_bg_pixel(px) {
                        continue;
                    }
                    let band = ((x * 4) / w).min(3) as usize;
                    sums[band] += px[0] as f64;
                    counts[band] += 1;
                }
            }
            let means: Vec<f64> = (0..4)
                .map(|b| {
                    assert!(counts[b] > 10, "{label}: band {b} empty");
                    sums[b] / counts[b] as f64
                })
                .collect();
            assert!(
                means[0] < means[1] && means[1] < means[2] && means[2] < means[3],
                "{label}: expected monotonic scalar luminance across slab offsets, got {means:?}"
            );
        };
    assert_monotonic("12B slab scalar hw", &mut r12, &device, &queue, false);
    assert_monotonic("12B slab scalar compute32", &mut r12, &device, &queue, true);

    if let Some((dev64, queue64)) = create_headless_device_u64() {
        let mut r64 = PointCloudRenderer::new(&dev64, wgpu::TextureFormat::Rgba8UnormSrgb);
        r64.upload_spatial_quantized_chunks_with_queue(&dev64, &queue64, &pts, &index);
        check_iou("12B slab compute64", &mut r64, &dev64, &queue64, true);
        assert!(r64.used_u64_compute_last_frame());
        r64.set_scalar_aux(&dev64, &grad_aux, Some(&index)).unwrap();
        assert_monotonic(
            "12B slab scalar compute64",
            &mut r64,
            &dev64,
            &queue64,
            true,
        );
    }
}
