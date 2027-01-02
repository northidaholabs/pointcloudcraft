//! Out-of-core COPC 1.0 streaming bridge: `<200 ms` root open, frustum+SSE background decode,
//! strict VRAM LRU eviction, resident-node ray picking, and status-bar telemetry.

use crate::viewport::{compute_class_counts, default_color_mode_for_cloud};
use crate::PccApp;
use pcc_core::{
    copc_vram_budget_from_env, pick_nearest_point_to_ray_ex, select_visible_copc_nodes,
    CloudBounds, CloudPointGpu, CopcLruStreamer, CopcStreamSource, MaterializedRegion, PointCloud,
    QaQueue,
};
use pcc_render::{SliceBox, ViewFrustum};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::time::Instant;

const MAX_IN_FLIGHT_PER_FRAME: usize = 6;
const MAX_MATERIALIZE_POINTS: usize = 8_000_000;

pub(crate) struct CopcDecodedNode {
    pub(crate) source_id: u64,
    pub(crate) node_idx: usize,
    pub(crate) spacing_est: f32,
    pub(crate) points: Vec<CloudPointGpu>,
}

pub(crate) type CopcMaterializeRx = Receiver<Result<(u64, MaterializedRegion), String>>;

pub(crate) struct CopcStreamState {
    pub(crate) source: Option<Arc<CopcStreamSource>>,
    pub(crate) lru: CopcLruStreamer,
    pub(crate) resident_points: BTreeMap<u64, Vec<CloudPointGpu>>,
    pub(crate) decode_tx: Option<Sender<usize>>,
    pub(crate) decode_rx: Option<Receiver<CopcDecodedNode>>,
    pub(crate) materialize_rx: Option<CopcMaterializeRx>,
    pub(crate) cancel: Arc<AtomicBool>,
    pub(crate) pending_upserts: Vec<(u64, Vec<CloudPointGpu>, f32)>,
    pub(crate) pending_evicts: Vec<u64>,
    pub(crate) pending_clear: bool,
    pub(crate) last_cam_sig: Option<[u32; 6]>,
    #[cfg(test)]
    pub(crate) force_active_for_test: bool,
}

impl Default for CopcStreamState {
    fn default() -> Self {
        Self {
            source: None,
            lru: CopcLruStreamer::new(copc_vram_budget_from_env()),
            resident_points: BTreeMap::new(),
            decode_tx: None,
            decode_rx: None,
            materialize_rx: None,
            cancel: Arc::new(AtomicBool::new(false)),
            pending_upserts: Vec::new(),
            pending_evicts: Vec::new(),
            pending_clear: false,
            last_cam_sig: None,
            #[cfg(test)]
            force_active_for_test: false,
        }
    }
}

impl CopcStreamState {
    pub(crate) fn is_active(&self) -> bool {
        #[cfg(test)]
        if self.force_active_for_test {
            return true;
        }
        self.source.is_some()
    }

    pub(crate) fn has_bg_work(&self) -> bool {
        self.source.is_some()
            && (!self.pending_upserts.is_empty()
                || !self.pending_evicts.is_empty()
                || self.materialize_rx.is_some())
    }

    pub(crate) fn status_label(&self) -> Option<String> {
        let src = self.source.as_ref()?;
        let mb = self.lru.resident_bytes() as f64 / (1024.0 * 1024.0);
        Some(format!(
            "COPC: {}/{} nodes · {:.1} MB VRAM",
            self.lru.resident_count(),
            src.nodes.len(),
            mb
        ))
    }

    pub(crate) fn resident_point_count(&self) -> usize {
        self.resident_points.values().map(Vec::len).sum()
    }

    pub(crate) fn resident_node_count(&self) -> usize {
        self.resident_points.len()
    }

    pub(crate) fn total_point_count(&self) -> Option<u64> {
        self.source.as_ref().map(|s| s.total_points)
    }

    pub(crate) fn total_node_count(&self) -> Option<usize> {
        self.source.as_ref().map(|s| s.nodes.len())
    }

    pub(crate) fn reset(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.cancel = Arc::new(AtomicBool::new(false));
        if self.source.is_some() {
            self.pending_clear = true;
        }
        self.source = None;
        self.lru.clear();
        self.resident_points.clear();
        self.decode_tx = None;
        self.decode_rx = None;
        self.materialize_rx = None;
        self.pending_upserts.clear();
        self.pending_evicts.clear();
        self.last_cam_sig = None;
    }
}

fn is_copc_laz_path(path: &Path) -> bool {
    path.file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n.to_ascii_lowercase().ends_with(".copc.laz"))
}

fn compute_point_counts(
    copc_counts: Option<(usize, u64)>,
    loading_counts: Option<(usize, u64)>,
    cloud_len: usize,
) -> (usize, u64) {
    if let Some((resident, total)) = copc_counts {
        (resident, total)
    } else if let Some((streamed, expected)) = loading_counts {
        (streamed.max(cloud_len), expected.max(streamed as u64))
    } else {
        (cloud_len, cloud_len as u64)
    }
}

impl PccApp {
    pub(crate) fn loaded_point_count(&self) -> usize {
        let copc = self
            .copc
            .total_point_count()
            .map(|total| (self.copc.resident_point_count(), total));
        let loading = self
            .loading
            .as_ref()
            .map(|l| (l.streamed_points.len(), l.expected_points));
        compute_point_counts(copc, loading, self.cloud.points.len()).0
    }

    pub(crate) fn total_point_count(&self) -> u64 {
        let copc = self
            .copc
            .total_point_count()
            .map(|total| (self.copc.resident_point_count(), total));
        let loading = self
            .loading
            .as_ref()
            .map(|l| (l.streamed_points.len(), l.expected_points));
        compute_point_counts(copc, loading, self.cloud.points.len()).1
    }

    pub(crate) fn extend_state_with_copc(
        &self,
        m: &mut serde_json::Map<String, serde_json::Value>,
    ) {
        m.insert(
            "total_point_count".into(),
            serde_json::json!(self.total_point_count()),
        );
        m.insert(
            "copc_streaming".into(),
            serde_json::json!(self.copc.source.is_some()),
        );
        if let Some(total) = self.copc.total_point_count() {
            m.insert(
                "copc_resident_points".into(),
                serde_json::json!(self.copc.resident_point_count()),
            );
            m.insert("copc_total_points".into(), serde_json::json!(total));
            m.insert(
                "copc_resident_nodes".into(),
                serde_json::json!(self.copc.resident_node_count()),
            );
            if let Some(total_nodes) = self.copc.total_node_count() {
                m.insert("copc_total_nodes".into(), serde_json::json!(total_nodes));
            }
        }
    }
}

impl PccApp {
    /// Attempt to open `path` in out-of-core COPC 1.0 streaming mode.
    /// Returns `true` when streaming started (root node decoded immediately for `<200 ms` first frame).
    pub(crate) fn try_open_copc_streaming(&mut self, path: &Path) -> bool {
        if !is_copc_laz_path(path) {
            return false;
        }
        let t0 = Instant::now();
        let Ok(src) = CopcStreamSource::open(path) else {
            return false;
        };
        let src = Arc::new(src);
        let src_id = src.id;
        let roots = src.root_node_indices();

        self.startup_load_pending = false;
        self.copc.reset();
        self.invalidate_spatial_index();
        self.tiles.clear_for_new_cloud();
        self.camera
            .fit_bounds(src.bounds.min_local, src.bounds.max_local);
        self.highlight_class = None;
        self.class_mask = u32::MAX;
        self.class_counts = [0usize; 32];
        self.measure_points.clear();
        self.profile_measure.clear_for_new_cloud();
        self.draft_active.clear();
        self.drafted_polylines.clear();
        self.added_points.clear();
        self.fence.reset();
        self.feature_reviews.clear();
        self.active_feature_id = None;
        self.inline_edit.clear_active_tools();
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.profile_center_x = (src.bounds.min_local[0] + src.bounds.max_local[0]) * 0.5;
        self.profile_sync_3d = false;
        self.section.clear();
        self.show_slicer = false;
        self.slice = SliceBox {
            enabled: false,
            min: src.bounds.min_local,
            max: src.bounds.max_local,
        };
        self.qa_queue = QaQueue::default();
        self.local_adapt.reset_for_new_cloud();
        self.gcp.reset_for_new_cloud();
        self.surface.reset_for_new_cloud();
        self.survey.reset_for_new_cloud();
        self.survey.refresh_pair_pick_after_cloud_change();
        self.overlay_dxf = None;
        self.overlay_hidden_layers.clear();
        self.pending_prior_artifacts = None;
        self.pending_copilot_qa.clear();
        self.exported_once = false;
        self.reset_units_for_new_cloud(src.crs.clone());

        self.pending_gpu_upload = None;
        self.pending_gpu_chunks.clear();
        self.pending_gpu_clear = true;

        self.cloud = PointCloud {
            id: src_id,
            source_path: Some(src.path.clone()),
            input_sha256: None,
            name: src.name.clone(),
            is_demo: false,
            origin_world: src.origin_world,
            bounds: src.bounds.clone(),
            crs: src.crs.clone(),
            has_rgb: src.has_rgb,
            has_classifications: src.has_classifications,
            points: Arc::new(Vec::new()),
            registration: None,
            scalar_fields: Default::default(),
            active_scalar_field: None,
            opaque_extra_bytes: None,
            las_roundtrip: None,
        };
        self.reset_crop_scene_for_cloud();
        self.color_mode = default_color_mode_for_cloud(&self.cloud);

        // Immediately decode root node(s) so the first coarse frame appears in <200 ms.
        for ridx in roots {
            if let Ok(pts) = src.decode_node(ridx) {
                let bytes = (pts.len() * std::mem::size_of::<CloudPointGpu>()) as u64;
                let spacing = src.nodes[ridx].spacing as f32;
                let evicted = self.copc.lru.insert_and_evict(ridx, bytes, true);
                for ev in evicted {
                    self.copc.resident_points.remove(&(ev as u64));
                    self.copc.pending_evicts.push(ev as u64);
                }
                for p in &pts {
                    self.class_counts[p.classification().min(31) as usize] += 1;
                }
                self.copc.resident_points.insert(ridx as u64, pts.clone());
                self.copc.pending_upserts.push((ridx as u64, pts, spacing));
            }
        }

        // Spawn background COPC chunk decoder worker.
        let (req_tx, req_rx) = mpsc::channel::<usize>();
        let (res_tx, res_rx) = mpsc::channel::<CopcDecodedNode>();
        let worker_src = Arc::clone(&src);
        let cancel = Arc::clone(&self.copc.cancel);
        std::thread::spawn(move || {
            while let Ok(node_idx) = req_rx.recv() {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                let spacing_est = worker_src
                    .nodes
                    .get(node_idx)
                    .map(|n| n.spacing as f32)
                    .unwrap_or(0.5);
                if let Ok(points) = worker_src.decode_node(node_idx) {
                    if res_tx
                        .send(CopcDecodedNode {
                            source_id: src_id,
                            node_idx,
                            spacing_est,
                            points,
                        })
                        .is_err()
                    {
                        break;
                    }
                }
            }
        });

        self.copc.decode_tx = Some(req_tx);
        self.copc.decode_rx = Some(res_rx);
        self.copc.source = Some(Arc::clone(&src));
        self.refresh_lines();
        self.status_msg = format!(
            "Streaming COPC {} ({} nodes, root ready in {} ms)",
            src.name,
            src.nodes.len(),
            t0.elapsed().as_millis()
        );
        true
    }

    pub(crate) fn copc_target_region_bounds(&self) -> Option<([f32; 3], [f32; 3])> {
        let src = self.copc.source.as_ref()?;
        if self.slice.enabled {
            return Some((
                [
                    self.slice.min[0].min(self.slice.max[0]),
                    self.slice.min[1].min(self.slice.max[1]),
                    self.slice.min[2].min(self.slice.max[2]),
                ],
                [
                    self.slice.min[0].max(self.slice.max[0]),
                    self.slice.min[1].max(self.slice.max[1]),
                    self.slice.min[2].max(self.slice.max[2]),
                ],
            ));
        }
        let bmin = src.bounds.min_local;
        let bmax = src.bounds.max_local;
        let half = (self.camera.distance * 0.6).clamp(15.0, 150.0);
        let lo = [
            (self.camera.target.x - half).max(bmin[0]),
            (self.camera.target.y - half).max(bmin[1]),
            bmin[2],
        ];
        let hi = [
            (self.camera.target.x + half).min(bmax[0]),
            (self.camera.target.y + half).min(bmax[1]),
            bmax[2],
        ];
        Some((lo, hi))
    }

    pub(crate) fn start_copc_materialize_region(&mut self) {
        if self.copc.materialize_rx.is_some() {
            self.status_msg = "COPC region materialize already in progress…".into();
            return;
        }
        let Some(src) = self.copc.source.as_ref().map(Arc::clone) else {
            self.status_msg =
                "Load Region is only available while streaming a .copc.laz file".into();
            return;
        };
        let Some((lo, hi)) = self.copc_target_region_bounds() else {
            return;
        };
        let src_id = src.id;
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let res = src
                .materialize_region(lo, hi, MAX_MATERIALIZE_POINTS)
                .map(|r| (src_id, r))
                .map_err(|e| e.to_string());
            let _ = tx.send(res);
        });
        self.copc.materialize_rx = Some(rx);
        self.status_msg = "Materializing COPC region for CAD/AI tools…".into();
    }

    pub(crate) fn poll_copc_stream(&mut self) {
        let Some(src) = self.copc.source.as_ref().map(Arc::clone) else {
            return;
        };
        let mat_done = self
            .copc
            .materialize_rx
            .as_ref()
            .and_then(|rx| match rx.try_recv() {
                Ok(msg) => Some(msg),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => {
                    Some(Err("materialization worker disconnected".into()))
                }
            });
        if let Some(msg) = mat_done {
            self.copc.materialize_rx = None;
            match msg {
                Ok((src_id, region)) if src_id == src.id => {
                    if region.points.is_empty() {
                        self.status_msg =
                            "No COPC points inside target region — widen Clip Box or zoom out"
                                .into();
                    } else {
                        let mut min_l = [f32::INFINITY; 3];
                        let mut max_l = [f32::NEG_INFINITY; 3];
                        for p in &region.points {
                            for k in 0..3 {
                                min_l[k] = min_l[k].min(p.pos[k]);
                                max_l[k] = max_l[k].max(p.pos[k]);
                            }
                        }
                        let o = src.origin_world;
                        let bounds = CloudBounds {
                            min_world: [
                                o.x + min_l[0] as f64,
                                o.y + min_l[1] as f64,
                                o.z + min_l[2] as f64,
                            ],
                            max_world: [
                                o.x + max_l[0] as f64,
                                o.y + max_l[1] as f64,
                                o.z + max_l[2] as f64,
                            ],
                            min_local: min_l,
                            max_local: max_l,
                        };
                        let pts_len = region.points.len();
                        let truncated = region.truncated;
                        let decoded = region.nodes_decoded;
                        let pts_arc = Arc::new(region.points);
                        self.copc.reset();
                        self.invalidate_spatial_index();
                        self.cloud = PointCloud {
                            id: pcc_core::next_cloud_id(),
                            source_path: Some(src.path.clone()),
                            input_sha256: None,
                            name: format!("{} [Region]", src.name),
                            is_demo: false,
                            origin_world: o,
                            bounds,
                            crs: src.crs.clone(),
                            has_rgb: src.has_rgb,
                            has_classifications: src.has_classifications,
                            points: Arc::clone(&pts_arc),
                            registration: None,
                            scalar_fields: Default::default(),
                            active_scalar_field: None,
                            opaque_extra_bytes: None,
                            las_roundtrip: None,
                        };
                        self.class_counts = compute_class_counts(&self.cloud.points);
                        self.reset_crop_scene_for_cloud();
                        self.pending_gpu_upload = Some(pts_arc);
                        self.schedule_spatial_index_build();
                        self.refresh_lines();
                        self.status_msg = format!(
                            "Loaded {} pts from {} COPC nodes{} — Fence, Surface, Profile & AI Extract ready",
                            pts_len,
                            decoded,
                            if truncated { " (capped at 8M pts)" } else { "" }
                        );
                        return;
                    }
                }
                Ok(_) => {}
                Err(e) => {
                    self.status_msg = format!("COPC region materialize failed: {e}");
                }
            }
        }
        let mut arrived = Vec::new();
        if let Some(rx) = &self.copc.decode_rx {
            for _ in 0..8 {
                match rx.try_recv() {
                    Ok(item) => arrived.push(item),
                    Err(_) => break,
                }
            }
        }
        for item in arrived {
            if item.source_id != src.id {
                continue;
            }
            let bytes = (item.points.len() * std::mem::size_of::<CloudPointGpu>()) as u64;
            let pinned = src.nodes.get(item.node_idx).is_some_and(|n| n.level == 0);
            let evicted = self.copc.lru.insert_and_evict(item.node_idx, bytes, pinned);
            for ev in evicted {
                self.copc.resident_points.remove(&(ev as u64));
                self.copc.pending_evicts.push(ev as u64);
            }
            for p in &item.points {
                self.class_counts[p.classification().min(31) as usize] += 1;
            }
            self.copc
                .resident_points
                .insert(item.node_idx as u64, item.points.clone());
            self.copc
                .pending_upserts
                .push((item.node_idx as u64, item.points, item.spacing_est));
        }

        // Request newly visible nodes when camera moves.
        let cam_sig = [
            self.camera.target.x.to_bits(),
            self.camera.target.y.to_bits(),
            self.camera.target.z.to_bits(),
            self.camera.distance.to_bits(),
            self.camera.yaw.to_bits(),
            self.camera.pitch.to_bits(),
        ];
        if self.copc.last_cam_sig != Some(cam_sig) {
            self.copc.last_cam_sig = Some(cam_sig);
            let aspect = (self.window_size[0] / self.window_size[1].max(1.0)).max(0.1);
            let frustum = ViewFrustum::from_view_proj(self.camera.view_proj(aspect));
            let eye = self.camera.eye();
            let cam_world = [
                src.origin_world.x + eye.x as f64,
                src.origin_world.y + eye.y as f64,
                src.origin_world.z + eye.z as f64,
            ];
            let budget_pts = (self.copc.lru.vram_budget_bytes
                / std::mem::size_of::<CloudPointGpu>() as u64)
                as usize;
            let sse_order = select_visible_copc_nodes(
                &src.nodes,
                cam_world,
                self.window_size[1],
                self.camera.fov_y_rad,
                budget_pts.max(65_536),
            );
            let vis_order: Vec<usize> = sse_order
                .into_iter()
                .filter(|&ni| {
                    src.node_local_bounds(ni)
                        .is_some_and(|(lo, hi)| frustum.intersects_aabb(lo, hi))
                })
                .collect();
            let reqs =
                self.copc
                    .lru
                    .select_requests(&src.nodes, &vis_order, MAX_IN_FLIGHT_PER_FRAME);
            if let Some(tx) = &self.copc.decode_tx {
                for idx in reqs {
                    let _ = tx.send(idx);
                }
            }
        }
    }

    pub(crate) fn pick_copc_resident_point(
        &self,
        orig: [f32; 3],
        dir: [f32; 3],
        max_tan_angle: f32,
        slice_bounds: Option<([f32; 3], [f32; 3])>,
        ortho_radius: Option<f32>,
    ) -> Option<(usize, CloudPointGpu)> {
        let mut best: Option<(usize, CloudPointGpu)> = None;
        let o = glam::Vec3::from_array(orig);
        let d = glam::Vec3::from_array(dir).normalize_or_zero();
        let mut best_t = f32::INFINITY;
        for pts in self.copc.resident_points.values() {
            if let Some((idx, pt)) = pick_nearest_point_to_ray_ex(
                pts,
                orig,
                dir,
                max_tan_angle,
                self.class_mask,
                slice_bounds,
                ortho_radius,
                self.practitioner_fx.hide_sor_outliers,
            ) {
                let t = (glam::Vec3::from_array(pt.pos) - o).dot(d);
                if t < best_t {
                    best_t = t;
                    best = Some((idx, pt));
                }
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;

    #[test]
    fn copc_target_region_bounds_prefers_enabled_slice_else_camera_box() {
        let mut app = test_app(false);
        // Inactive safety: palette command and helper report informational status cleanly.
        app.execute_command("copc:materialize");
        assert!(app.status_msg.contains("copc.laz"));
        assert!(app.copc_target_region_bounds().is_none());

        let src = CopcStreamSource::open(Path::new(
            "/home/jim/bridge-dev/data/exports/exp_8d92a72381eb.copc.laz",
        ));
        let Ok(src) = src else {
            return;
        };
        app.copc.source = Some(Arc::new(src));
        app.slice = SliceBox {
            enabled: true,
            min: [10.0, 20.0, 1.0],
            max: [-5.0, 30.0, 4.0],
        };
        let (lo, hi) = app.copc_target_region_bounds().expect("slice bounds");
        assert_eq!(lo, [-5.0, 20.0, 1.0]);
        assert_eq!(hi, [10.0, 30.0, 4.0]);

        app.slice.enabled = false;
        let bmin = app.copc.source.as_ref().unwrap().bounds.min_local;
        let bmax = app.copc.source.as_ref().unwrap().bounds.max_local;
        app.camera.target = glam::Vec3::new(
            (bmin[0] + bmax[0]) * 0.5,
            (bmin[1] + bmax[1]) * 0.5,
            (bmin[2] + bmax[2]) * 0.5,
        );
        app.camera.distance = 40.0;
        let (clo, chi) = app.copc_target_region_bounds().expect("camera bounds");
        assert!(clo[0] >= bmin[0] && chi[0] <= bmax[0]);
        assert_eq!(clo[2], bmin[2]);
        assert_eq!(chi[2], bmax[2]);
    }

    #[test]
    fn compute_point_counts_prefers_copc_then_loading_then_cloud() {
        assert_eq!(
            compute_point_counts(Some((43_000_000, 80_470_659)), None, 0),
            (43_000_000, 80_470_659)
        );
        assert_eq!(
            compute_point_counts(None, Some((4_000, 10_000)), 0),
            (4_000, 10_000)
        );
        assert_eq!(
            compute_point_counts(None, Some((12_000, 10_000)), 0),
            (12_000, 12_000)
        );
        assert_eq!(
            compute_point_counts(None, None, 135_000),
            (135_000, 135_000)
        );
    }

    #[test]
    fn pcc_state_reports_non_copc_and_in_flight_streaming_counts() {
        let mut app = test_app(false);
        let state = app
            .handle_control_rpc(serde_json::json!(1), "pcc.state", &serde_json::json!({}))
            .expect("state response");
        assert_eq!(state["result"]["point_count"], 135_000);
        assert_eq!(state["result"]["total_point_count"], 135_000);
        assert_eq!(state["result"]["copc_streaming"], false);
        assert!(state["result"].get("copc_resident_points").is_none());

        // Simulate in-flight streaming LAZ where cloud.points is still empty.
        let (_tx, rx) = mpsc::channel();
        app.cloud.points = Arc::new(Vec::new());
        app.loading = Some(crate::loaders::InFlightLoad {
            started: Instant::now(),
            cancel: Arc::new(AtomicBool::new(false)),
            rx,
            expected_points: 10_000,
            streamed_points: vec![
                CloudPointGpu::new([0.0, 0.0, 0.0], 0.5, [255, 255, 255, 255], 1);
                4_000
            ],
            received_header: true,
            lens_picked: true,
            copc_node_count: None,
        });
        let loading_state = app
            .handle_control_rpc(serde_json::json!(2), "pcc.state", &serde_json::json!({}))
            .expect("loading state response");
        assert_eq!(loading_state["result"]["point_count"], 4_000);
        assert_eq!(loading_state["result"]["total_point_count"], 10_000);
        assert_eq!(loading_state["result"]["copc_streaming"], false);
    }

    #[test]
    fn pcc_state_reports_resident_and_total_points_for_streamed_copc() {
        let path = Path::new("/home/jim/bridge-dev/data/exports/exp_8d92a72381eb.copc.laz");
        if !path.exists() {
            return;
        }
        let mut app = test_app(false);
        assert!(app.try_open_copc_streaming(path));
        assert!(app.cloud.points.is_empty());
        let expected_resident = app.copc.resident_point_count();
        let expected_total = app.copc.total_point_count().expect("total points");
        let expected_nodes = app.copc.total_node_count().expect("total nodes");
        assert!(expected_resident > 0);
        assert!(expected_total >= expected_resident as u64);

        let state = app
            .handle_control_rpc(serde_json::json!(1), "pcc.state", &serde_json::json!({}))
            .expect("copc state response");
        let res = &state["result"];
        assert_eq!(res["point_count"], expected_resident);
        assert_eq!(res["total_point_count"], expected_total);
        assert_eq!(res["copc_streaming"], true);
        assert_eq!(res["copc_resident_points"], expected_resident);
        assert_eq!(res["copc_total_points"], expected_total);
        assert!(res["copc_resident_nodes"].as_u64().unwrap_or(0) >= 1);
        assert_eq!(res["copc_total_nodes"], expected_nodes);
    }
}
