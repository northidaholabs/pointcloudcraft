use crate::viewport::{compute_class_counts, default_color_mode_for_cloud};
use crate::PccApp;
use pcc_core::{
    append_cloud_to_composite, validate_append_cloud_paths, PointCloud, QaQueue, TileRecord,
    ERR_APPEND_EMPTY_PATHS,
};
use pcc_render::SliceBox;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::{mpsc, Arc};
use std::time::Instant;

pub(crate) const ERR_APPEND_NON_STRING: &str =
    "Invalid params: every item in 'paths' must be a string";
pub(crate) const ERR_APPEND_LOADING_BUSY: &str =
    "Wait for point cloud load or append to finish before appending tiles";

pub(crate) fn rpc_ok(id: &Value, result: Value) -> Option<Value> {
    Some(json!({ "jsonrpc": "2.0", "id": id, "result": result }))
}

pub(crate) fn rpc_err(id: &Value, code: i32, msg: &str) -> Option<Value> {
    Some(json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": msg } }))
}

impl PccApp {
    /// Handle `pcc.append_clouds` synchronously on the UI thread (bounded by the
    /// control server's 10 s reply timeout) so MCP callers get deterministic atomic
    /// confirmation with merged tile metadata. All tiles are decoded and staged in
    /// `append_clouds_from_paths` before any live cloud/tile state is mutated.
    pub(crate) fn handle_rpc_append_clouds(&mut self, id: Value, params: &Value) -> Option<Value> {
        let ok = |result: Value| rpc_ok(&id, result);
        let err = |code: i32, msg: &str| rpc_err(&id, code, msg);

        let Some(arr) = params.get("paths").and_then(|v| v.as_array()) else {
            return err(-32602, ERR_APPEND_EMPTY_PATHS);
        };
        let mut raw_paths = Vec::with_capacity(arr.len());
        for item in arr {
            let Some(s) = item.as_str() else {
                return err(-32602, ERR_APPEND_NON_STRING);
            };
            raw_paths.push(s.to_string());
        }
        if self.loading.is_some() || self.tiles.append_rx.is_some() {
            return err(-32000, ERR_APPEND_LOADING_BUSY);
        }

        let validated = match validate_append_cloud_paths(&raw_paths) {
            Ok(p) => p,
            Err(e) => return err(-32602, &e.to_string()),
        };

        match self.append_clouds_from_paths(&validated) {
            Ok(added) => {
                let msg = format!(
                    "Appended {} tile(s) · {} total ({} pts)",
                    added.len(),
                    self.tiles.records.len(),
                    self.cloud.points.len()
                );
                self.status_msg = msg.clone();
                self.agent_toast = Some((msg, Instant::now()));
                ok(json!({
                    "appended": added.len(),
                    "tile_count": self.tiles.records.len(),
                    "point_count": self.cloud.points.len(),
                    "tiles": added,
                }))
            }
            Err(msg) => err(-32000, &msg),
        }
    }

    pub(crate) fn open_append_tiles_dialog_async(&mut self) {
        if self.loading.is_some() {
            self.status_msg = "Wait for point cloud load to finish before appending tiles".into();
            return;
        }
        if self.tiles.append_rx.is_some() {
            self.status_msg = "Wait for current tile append to finish".into();
            return;
        }
        if self.tiles.pick_files_rx.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.tiles.pick_files_rx = Some(rx);
        self.status_msg = "Choose tile(s) to append…".into();
        std::thread::spawn(move || {
            let picked = rfd::FileDialog::new()
                .add_filter(
                    "Point Clouds (.las, .laz, .ply, .tzf, .xyz, .txt, .csv, .asc, .pts)",
                    &[
                        "las", "laz", "ply", "tzf", "xyz", "txt", "csv", "asc", "pts", "LAS",
                        "LAZ", "PLY", "TZF", "XYZ", "TXT", "CSV", "ASC", "PTS",
                    ],
                )
                .pick_files();
            if tx.send(picked).is_err() {
                // UI closed before dialog returned.
            }
        });
    }

    pub(crate) fn start_background_append(&mut self, paths: Vec<PathBuf>) {
        if paths.is_empty() || self.tiles.append_rx.is_some() {
            return;
        }
        let count = paths.len();
        let generation = self.tiles.cloud_generation;
        let (tx, rx) = mpsc::channel();
        self.tiles.append_rx = Some(rx);
        self.status_msg = format!("Appending {} tile(s)…", count);
        std::thread::spawn(move || {
            let mut results = Vec::with_capacity(paths.len());
            for path in paths {
                match PointCloud::from_las_path(&path) {
                    Ok(cloud) => results.push(Ok(cloud)),
                    Err(err) => results.push(Err((path, err.to_string()))),
                }
            }
            if tx.send((generation, results)).is_err() {
                // UI closed before background append finished.
            }
        });
    }

    /// Validate queued multi-drop tile paths individually before spawning background append,
    /// rejecting symlinks, bad extensions, or control characters without aborting the first cloud.
    pub(crate) fn drain_pending_append_paths(&mut self) {
        if self.tiles.pending_append_paths.is_empty() {
            return;
        }
        let queued = std::mem::take(&mut self.tiles.pending_append_paths);
        let mut valid = Vec::with_capacity(queued.len());
        let mut rejected = Vec::new();
        for path in queued {
            let raw = [path.to_string_lossy().to_string()];
            match validate_append_cloud_paths(&raw) {
                Ok(mut v) => valid.append(&mut v),
                Err(e) => rejected.push(format!("{}: {}", path.display(), e)),
            }
        }
        if !valid.is_empty() {
            self.start_background_append(valid);
        }
        if !rejected.is_empty() {
            self.status_msg = format!(
                "{} · Skipped {} invalid queued tile(s): {}",
                self.status_msg,
                rejected.len(),
                rejected.join("; ")
            );
        }
    }

    pub(crate) fn append_clouds_from_paths(
        &mut self,
        paths: &[PathBuf],
    ) -> std::result::Result<Vec<TileRecord>, String> {
        let mut loaded = Vec::with_capacity(paths.len());
        for path in paths {
            let cloud = PointCloud::from_las_path(path)
                .map_err(|e| format!("Failed to load tile {}: {}", path.display(), e))?;
            if cloud.points.is_empty() {
                return Err(format!(
                    "{}: {}",
                    pcc_core::ERR_APPEND_EMPTY_CLOUD,
                    path.display()
                ));
            }
            loaded.push(cloud);
        }
        let mut added = Vec::with_capacity(loaded.len());
        let mut working_cloud = self.cloud.clone();
        let mut working_tiles = self.tiles.records.clone();
        for incoming in loaded {
            let rec = append_cloud_to_composite(&mut working_cloud, &mut working_tiles, incoming)
                .map_err(|e| e.to_string())?;
            added.push(rec);
        }
        let replacing_base = (self.cloud.points.is_empty() && self.tiles.records.is_empty())
            || (self.cloud.is_demo && !working_cloud.is_demo);
        self.cloud = working_cloud;
        self.tiles.records = working_tiles;
        self.apply_post_append_refresh(replacing_base);
        Ok(added)
    }

    fn apply_post_append_refresh(&mut self, replacing_base: bool) {
        self.invalidate_spatial_index();
        self.schedule_spatial_index_build();
        if replacing_base {
            // Demo or empty non-demo base was replaced by the first real tile; reset scoped state.
            self.tiles.bump_generation();
            self.camera
                .fit_bounds(self.cloud.bounds.min_local, self.cloud.bounds.max_local);
            self.color_mode = default_color_mode_for_cloud(&self.cloud);
            self.highlight_class = None;
            self.class_mask = u32::MAX;
            self.measure_points.clear();
            self.draft_active.clear();
            self.drafted_polylines.clear();
            self.added_points.clear();
            self.feature_reviews.clear();
            self.active_feature_id = None;
            self.undo_stack.clear();
            self.redo_stack.clear();
            self.profile_center_x =
                (self.cloud.bounds.min_local[0] + self.cloud.bounds.max_local[0]) * 0.5;
            self.profile_sync_3d = false;
            self.show_slicer = false;
            self.slice = SliceBox {
                enabled: false,
                min: self.cloud.bounds.min_local,
                max: self.cloud.bounds.max_local,
            };
            self.qa_queue = QaQueue::default();
            self.local_adapt.reset_for_new_cloud();
            self.overlay_dxf = None;
            self.overlay_hidden_layers.clear();
            self.pending_prior_artifacts = None;
            self.pending_copilot_qa.clear();
            self.exported_once = false;
        } else if !self.slice.enabled {
            self.slice.min = self.cloud.bounds.min_local;
            self.slice.max = self.cloud.bounds.max_local;
        }
        self.class_counts = compute_class_counts(&self.cloud.points);
        self.pending_gpu_upload = Some(Arc::clone(&self.cloud.points));
        self.pending_gpu_lod_rebuild = Some(Arc::clone(&self.cloud.points));
        self.refresh_lines();
    }

    pub(crate) fn poll_tile_append(&mut self) {
        match self.tiles.pick_files_rx.as_ref().map(|rx| rx.try_recv()) {
            Some(Ok(opt_paths)) => {
                self.tiles.pick_files_rx = None;
                if let Some(paths) = opt_paths {
                    let raw: Vec<String> = paths
                        .iter()
                        .map(|p| p.to_string_lossy().to_string())
                        .collect();
                    match validate_append_cloud_paths(&raw) {
                        Ok(validated) => self.start_background_append(validated),
                        Err(e) => self.status_msg = format!("Append error: {}", e),
                    }
                } else {
                    self.status_msg = "Append cancelled".into();
                }
            }
            Some(Err(mpsc::TryRecvError::Disconnected)) => {
                self.tiles.pick_files_rx = None;
                self.status_msg = "Tile picker closed unexpectedly".into();
            }
            _ => {}
        }

        match self.tiles.append_rx.as_ref().map(|rx| rx.try_recv()) {
            Some(Ok((gen, results))) => {
                self.tiles.append_rx = None;
                if gen != self.tiles.cloud_generation {
                    // Stale worker result from a superseded cloud/demo/workspace load.
                    return;
                }
                let mut errors = Vec::new();
                let mut decoded = Vec::with_capacity(results.len());
                for res in results {
                    match res {
                        Ok(incoming) => decoded.push(incoming),
                        Err((p, msg)) => errors.push(format!("{}: {}", p.display(), msg)),
                    }
                }
                if !errors.is_empty() {
                    self.status_msg = format!(
                        "Append aborted (no tiles merged); {} failed: {}",
                        errors.len(),
                        errors.join("; ")
                    );
                    return;
                }
                let mut working_cloud = self.cloud.clone();
                let mut working_tiles = self.tiles.records.clone();
                let mut appended = 0usize;
                for incoming in decoded {
                    match append_cloud_to_composite(
                        &mut working_cloud,
                        &mut working_tiles,
                        incoming,
                    ) {
                        Ok(_) => appended += 1,
                        Err(e) => {
                            self.status_msg = format!("Append aborted (no tiles merged): {}", e);
                            return;
                        }
                    }
                }
                if appended > 0 {
                    let replacing_base = (self.cloud.points.is_empty()
                        && self.tiles.records.is_empty())
                        || (self.cloud.is_demo && !working_cloud.is_demo);
                    self.cloud = working_cloud;
                    self.tiles.records = working_tiles;
                    self.apply_post_append_refresh(replacing_base);
                }
                self.status_msg = format!(
                    "Appended {} tile(s) · {} total tiles ({} pts)",
                    appended,
                    self.tiles.records.len(),
                    self.cloud.points.len()
                );
            }
            Some(Err(mpsc::TryRecvError::Disconnected)) => {
                self.tiles.append_rx = None;
                self.status_msg = "Tile append worker terminated unexpectedly".into();
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;
    use glam::DVec3;
    use pcc_core::{PointCloud, Receipt, ERR_APPEND_CONTROL_CHAR};
    use std::path::Path;

    fn write_state_plane_ply(path: &Path, ox: f64, oy: f64, oz: f64, count: usize) {
        let mut s = format!(
            "ply\nformat ascii 1.0\nelement vertex {}\nproperty double x\nproperty double y\nproperty double z\nend_header\n",
            count
        );
        for i in 0..count {
            s.push_str(&format!(
                "{:.4} {:.4} {:.4}\n",
                ox + i as f64 * 0.5,
                oy + i as f64 * 0.25,
                oz + i as f64 * 0.05
            ));
        }
        std::fs::write(path, s).expect("write ply");
    }

    #[test]
    fn rpc_append_clouds_rejects_bad_paths_without_mutating_state() {
        let mut app = test_app(false);
        let initial_pts = app.cloud.points.len();

        let empty = app
            .handle_control_rpc(json!(1), "pcc.append_clouds", &json!({ "paths": [] }))
            .expect("resp");
        assert!(empty["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains(ERR_APPEND_EMPTY_PATHS));
        assert_eq!(app.cloud.points.len(), initial_pts);
        assert!(app.tiles.records.is_empty());

        let ctrl = app
            .handle_control_rpc(
                json!(2),
                "pcc.append_clouds",
                &json!({ "paths": ["/tmp/bad\n.laz"] }),
            )
            .expect("resp");
        assert!(ctrl["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains(ERR_APPEND_CONTROL_CHAR));
        assert_eq!(app.cloud.points.len(), initial_pts);

        let missing = app
            .handle_control_rpc(
                json!(3),
                "pcc.append_clouds",
                &json!({ "paths": ["/tmp/pcc_missing_tile_xyz_999.laz"] }),
            )
            .expect("resp");
        assert!(missing["error"].is_object());
        assert_eq!(app.cloud.points.len(), initial_pts);

        #[cfg(unix)]
        {
            use pcc_core::ERR_APPEND_SYMLINK;
            let dir = std::env::temp_dir().join(format!("pcc_rpc_sym_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("mkdir");
            let real_ply = dir.join("real.ply");
            let sym_ply = dir.join("sym.ply");
            write_state_plane_ply(&real_ply, 500_000.0, 4_500_000.0, 100.0, 4);
            std::os::unix::fs::symlink(&real_ply, &sym_ply).expect("symlink");

            let sym_resp = app
                .handle_control_rpc(
                    json!(4),
                    "pcc.append_clouds",
                    &json!({ "paths": [sym_ply.to_string_lossy()] }),
                )
                .expect("resp");
            assert!(sym_resp["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains(ERR_APPEND_SYMLINK));
            assert_eq!(app.cloud.points.len(), initial_pts);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn rpc_append_clouds_merges_state_plane_tiles_and_records_receipt_hashes() {
        let dir = std::env::temp_dir().join(format!("pcc_rpc_merge_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        let tile_a = dir.join("tile_a.ply");
        let tile_b = dir.join("tile_b.ply");
        write_state_plane_ply(&tile_a, 500_000.0, 4_500_000.0, 650.0, 6);
        write_state_plane_ply(&tile_b, 500_200.0, 4_500_000.0, 650.5, 8);

        let mut app = test_app(false);
        let base_cloud = PointCloud::from_las_path(&tile_a).expect("load tile_a");
        let base_sha = base_cloud.input_sha256.clone();
        app.apply_load_result(Ok(base_cloud), 1);

        let resp = app
            .handle_control_rpc(
                json!(10),
                "pcc.append_clouds",
                &json!({ "paths": [tile_b.to_string_lossy()] }),
            )
            .expect("resp");
        assert!(resp["error"].is_null(), "unexpected error: {}", resp);
        assert_eq!(resp["result"]["appended"], 1);
        assert_eq!(resp["result"]["tile_count"], 2);
        assert_eq!(resp["result"]["point_count"], 14);

        let expected_b_sha = pcc_core::qa::sha256_file(&tile_b).expect("sha b");
        assert_eq!(app.tiles.records[0].input_sha256, base_sha);
        assert_eq!(
            app.tiles.records[1].input_sha256.as_deref(),
            Some(expected_b_sha.as_str())
        );

        // Verify alignment of first point of tile_b in base origin_world frame (< 0.001 m).
        let p = app.cloud.points[6];
        let world =
            app.cloud.origin_world + DVec3::new(p.pos[0] as f64, p.pos[1] as f64, p.pos[2] as f64);
        let target = DVec3::new(500_200.0, 4_500_000.0, 650.5);
        assert!(
            (world - target).length() < 0.001,
            "alignment error too large: {:?}",
            world - target
        );

        // Verify the real export helper (`start_background_export` -> `build_and_write_with_tiles`)
        // records ALL tile hashes and omits misleading single tile-0 top-level `input_sha256`.
        app.added_points.push(pcc_core::DxfPoint3d {
            layer: "POLE".into(),
            pos: [500_200.0, 4_500_000.0, 650.5],
        });
        let dxf = dir.join("composite.dxf");
        let rec_path = dir.join("composite.receipt.json");
        app.start_background_export(dxf.clone());
        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        while app.export_rx.is_some() && Instant::now() < deadline {
            app.poll_background_export();
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(app.export_rx.is_none());
        assert!(app.exported_once, "export failed: {}", app.status_msg);
        let rec = Receipt::verify_file_for_dxf(&rec_path, &dxf).expect("verify receipt");
        assert_eq!(rec.input_sha256, None);
        assert_eq!(rec.input_tiles.len(), 2);
        assert_eq!(rec.input_tiles[0].input_sha256, base_sha);
        assert_eq!(
            rec.input_tiles[1].input_sha256.as_deref(),
            Some(expected_b_sha.as_str())
        );
        assert_eq!(rec.input_tiles[0].point_count, 6);
        assert_eq!(rec.input_tiles[1].point_count, 8);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rpc_append_clouds_on_demo_cloud_replaces_not_merges() {
        let dir = std::env::temp_dir().join(format!("pcc_rpc_demo_rep_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        let tile_a = dir.join("tile_a.ply");
        let tile_b = dir.join("tile_b.ply");
        write_state_plane_ply(&tile_a, 500_000.0, 4_500_000.0, 650.0, 5);
        write_state_plane_ply(&tile_b, 500_100.0, 4_500_000.0, 650.2, 7);

        let mut app = test_app(false);
        assert!(app.cloud.is_demo);
        assert!(!app.qa_queue.flags.is_empty());

        let expected_origin = PointCloud::from_las_path(&tile_a)
            .expect("load tile_a")
            .origin_world;
        let resp = app
            .handle_control_rpc(
                json!(20),
                "pcc.append_clouds",
                &json!({ "paths": [tile_a.to_string_lossy(), tile_b.to_string_lossy()] }),
            )
            .expect("resp");
        assert!(resp["error"].is_null(), "unexpected error: {}", resp);
        assert!(!app.cloud.is_demo);
        assert_eq!(app.tiles.records.len(), 2);
        assert_eq!(app.cloud.points.len(), 12);
        assert!(app.qa_queue.flags.is_empty());
        assert_eq!(app.cloud.origin_world, expected_origin);
        assert_eq!(app.tiles.records[0].name, "tile_a.ply");
        assert_eq!(app.tiles.records[1].name, "tile_b.ply");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn background_append_discards_stale_generation_and_stages_atomically() {
        let dir = std::env::temp_dir().join(format!("pcc_bg_gen_atom_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        let base_ply = dir.join("base.ply");
        let extra_ply = dir.join("extra.ply");
        write_state_plane_ply(&base_ply, 500_000.0, 4_500_000.0, 100.0, 4);
        write_state_plane_ply(&extra_ply, 500_050.0, 4_500_000.0, 100.0, 6);

        let mut app = test_app(false);
        let base_cloud = PointCloud::from_las_path(&base_ply).expect("base");
        let extra_cloud = PointCloud::from_las_path(&extra_ply).expect("extra");
        app.apply_load_result(Ok(base_cloud), 1);

        // 1. Stale generation result must be discarded cleanly.
        let stale_gen = app.tiles.cloud_generation;
        app.tiles.bump_generation();
        assert!(app.tiles.cloud_generation > stale_gen);
        let (tx, rx) = mpsc::channel();
        app.tiles.append_rx = Some(rx);
        tx.send((stale_gen, vec![Ok(extra_cloud.clone())]))
            .expect("send stale");
        app.poll_tile_append();
        assert!(app.tiles.append_rx.is_none());
        assert_eq!(app.cloud.points.len(), 4);
        assert!(app.tiles.records.is_empty());

        // 2. Partial failure batch must abort atomically with zero half-merged tiles.
        let current_gen = app.tiles.cloud_generation;
        let (tx2, rx2) = mpsc::channel();
        app.tiles.append_rx = Some(rx2);
        tx2.send((
            current_gen,
            vec![
                Ok(extra_cloud),
                Err((dir.join("bad.ply"), "corrupt tile".into())),
            ],
        ))
        .expect("send partial");
        app.poll_tile_append();
        assert!(app.tiles.append_rx.is_none());
        assert_eq!(app.cloud.points.len(), 4);
        assert!(app.tiles.records.is_empty());
        assert!(app.status_msg.contains("no tiles merged"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn append_replacing_empty_non_demo_base_resets_camera_slice_and_qa() {
        let dir =
            std::env::temp_dir().join(format!("pcc_empty_nondemo_rep_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        let tile = dir.join("real.ply");
        write_state_plane_ply(&tile, 500_000.0, 4_500_000.0, 650.0, 6);

        let mut app = test_app(false);
        app.cloud.is_demo = false;
        app.cloud.points = Arc::new(Vec::new());
        app.tiles.records.clear();
        app.slice = SliceBox {
            enabled: true,
            min: [-99.0, -99.0, -99.0],
            max: [99.0, 99.0, 99.0],
        };
        app.show_slicer = true;
        app.profile_sync_3d = true;
        app.camera.target = glam::Vec3::new(999.0, 999.0, 999.0);
        assert!(!app.qa_queue.flags.is_empty());

        let resp = app
            .handle_control_rpc(
                json!(30),
                "pcc.append_clouds",
                &json!({ "paths": [tile.to_string_lossy()] }),
            )
            .expect("resp");
        assert!(resp["error"].is_null(), "unexpected error: {}", resp);
        assert!(!app.cloud.is_demo);
        assert_eq!(app.cloud.points.len(), 6);
        assert_eq!(app.tiles.records.len(), 1);
        assert!(!app.slice.enabled);
        assert!(!app.show_slicer);
        assert!(!app.profile_sync_3d);
        assert_eq!(app.slice.min, app.cloud.bounds.min_local);
        assert_eq!(app.slice.max, app.cloud.bounds.max_local);
        assert!(app.qa_queue.flags.is_empty());
        assert_ne!(app.camera.target, glam::Vec3::new(999.0, 999.0, 999.0));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
