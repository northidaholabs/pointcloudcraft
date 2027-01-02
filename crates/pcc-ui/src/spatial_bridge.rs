//! Background `SpatialIndex` builder, GPU spatial chunk handoff, and indexed ray-picking.

use crate::PccApp;
use pcc_core::{
    build_spatial_index, pick_nearest_point_indexed, pick_nearest_point_to_ray_ex, CloudPointGpu,
    SpatialIndex, DEFAULT_SPATIAL_CHUNK_PTS,
};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;

pub(crate) const AUTO_SPATIAL_UPLOAD_THRESHOLD: usize = 2_000_000;
const MIN_SPATIAL_BUILD_PTS: usize = 50_000;

/// Build `eframe::NativeOptions` requesting `SHADER_INT64_ATOMIC_MIN_MAX` and `TIMESTAMP_QUERY`
/// only when the host GPU adapter advertises them (zero-failure fallback on Metal/older GPUs).
pub(crate) fn build_native_options(present_mode: wgpu::PresentMode) -> eframe::NativeOptions {
    let wgpu_setup = eframe::egui_wgpu::WgpuSetupCreateNew {
        device_descriptor: Arc::new(|adapter| {
            let sup = adapter.features();
            let mut required_features = wgpu::Features::default();
            if sup.contains(wgpu::Features::SHADER_INT64)
                && sup.contains(wgpu::Features::SHADER_INT64_ATOMIC_MIN_MAX)
            {
                required_features |=
                    wgpu::Features::SHADER_INT64 | wgpu::Features::SHADER_INT64_ATOMIC_MIN_MAX;
            }
            if sup.contains(wgpu::Features::TIMESTAMP_QUERY)
                && sup.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS)
            {
                required_features |= wgpu::Features::TIMESTAMP_QUERY
                    | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
            }
            let base_limits = if adapter.get_info().backend == wgpu::Backend::Gl {
                wgpu::Limits::downlevel_webgl2_defaults()
            } else {
                wgpu::Limits::default()
            };
            wgpu::DeviceDescriptor {
                label: Some("pcc wgpu device"),
                required_features,
                required_limits: wgpu::Limits {
                    max_texture_dimension_2d: 8192,
                    ..base_limits
                },
                memory_hints: wgpu::MemoryHints::default(),
            }
        }),
        ..Default::default()
    };
    eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("PointCloudCraft (PCC) — North Idaho Labs")
            .with_inner_size([1400.0, 880.0])
            .with_drag_and_drop(true),
        renderer: eframe::Renderer::Wgpu,
        wgpu_options: eframe::egui_wgpu::WgpuConfiguration {
            present_mode,
            wgpu_setup: eframe::egui_wgpu::WgpuSetup::CreateNew(wgpu_setup),
            ..Default::default()
        },
        ..Default::default()
    }
}

pub(crate) struct SpatialIndexState {
    pub(crate) cloud_id: Option<u64>,
    pub(crate) index: Option<Arc<SpatialIndex>>,
    pub(crate) build_rx: Option<Receiver<(u64, SpatialIndex)>>,
    pub(crate) pending_gpu_upload: Option<(Arc<Vec<CloudPointGpu>>, Arc<SpatialIndex>)>,
    pub(crate) sse_lod_enabled: bool,
}

impl Default for SpatialIndexState {
    fn default() -> Self {
        Self {
            cloud_id: None,
            index: None,
            build_rx: None,
            pending_gpu_upload: None,
            sse_lod_enabled: true,
        }
    }
}

impl SpatialIndexState {
    pub(crate) fn has_bg_work(&self) -> bool {
        self.build_rx.is_some()
    }

    pub(crate) fn invalidate(&mut self) {
        self.cloud_id = None;
        self.index = None;
        self.build_rx = None;
        self.pending_gpu_upload = None;
    }
}

impl PccApp {
    pub(crate) fn invalidate_spatial_index(&mut self) {
        self.spatial.invalidate();
    }

    pub(crate) fn schedule_spatial_index_build(&mut self) {
        if self.cloud.points.len() < MIN_SPATIAL_BUILD_PTS {
            self.spatial.invalidate();
            return;
        }
        if self.spatial.cloud_id == Some(self.cloud.id)
            && (self.spatial.index.is_some() || self.spatial.build_rx.is_some())
        {
            return;
        }
        let cid = self.cloud.id;
        let pts = Arc::clone(&self.cloud.points);
        let (tx, rx) = mpsc::channel();
        self.spatial.cloud_id = Some(cid);
        self.spatial.index = None;
        self.spatial.build_rx = Some(rx);
        std::thread::spawn(move || {
            let idx = build_spatial_index(&pts, DEFAULT_SPATIAL_CHUNK_PTS);
            let _ = tx.send((cid, idx));
        });
    }

    pub(crate) fn poll_spatial_index(&mut self) {
        let recv = self.spatial.build_rx.as_ref().map(|rx| rx.try_recv());
        match recv {
            Some(Ok((cid, idx))) => {
                self.spatial.build_rx = None;
                if cid == self.cloud.id && !idx.chunks.is_empty() {
                    let arc_idx = Arc::new(idx);
                    self.spatial.index = Some(Arc::clone(&arc_idx));
                    if self.cloud.points.len() >= AUTO_SPATIAL_UPLOAD_THRESHOLD {
                        self.spatial.pending_gpu_upload =
                            Some((Arc::clone(&self.cloud.points), arc_idx));
                    }
                }
            }
            Some(Err(mpsc::TryRecvError::Disconnected)) => {
                self.spatial.build_rx = None;
            }
            _ => {}
        }
    }

    /// Pick nearest visible point using `SpatialIndex` or resident COPC nodes when ready.
    pub(crate) fn pick_cloud_point(
        &self,
        orig: [f32; 3],
        dir: [f32; 3],
        max_tan_angle: f32,
        slice_bounds: Option<([f32; 3], [f32; 3])>,
        ortho_radius: Option<f32>,
    ) -> Option<(usize, CloudPointGpu)> {
        if self.copc.is_active() {
            return self.pick_copc_resident_point(
                orig,
                dir,
                max_tan_angle,
                slice_bounds,
                ortho_radius,
            );
        }
        if let Some(index) = self
            .spatial
            .index
            .as_ref()
            .filter(|_| self.spatial.cloud_id == Some(self.cloud.id))
        {
            pick_nearest_point_indexed(
                &self.cloud.points,
                index,
                orig,
                dir,
                max_tan_angle,
                self.class_mask,
                slice_bounds,
                ortho_radius,
                self.practitioner_fx.hide_sor_outliers,
            )
        } else {
            pick_nearest_point_to_ray_ex(
                &self.cloud.points,
                orig,
                dir,
                max_tan_angle,
                self.class_mask,
                slice_bounds,
                ortho_radius,
                self.practitioner_fx.hide_sor_outliers,
            )
        }
    }
}
