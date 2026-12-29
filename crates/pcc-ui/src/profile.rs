use crate::viewport::clean_units;
use crate::PccApp;
use pcc_core::{normalize_azimuth_deg, PointCloud, SectionAlignment};
use pcc_render::SliceBox;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::time::Instant;

pub(crate) fn grid_start_aligned(min_val: f32, step: i32) -> i32 {
    let s = step.max(1);
    (min_val.floor() as i32).div_euclid(s) * s
}

/// Format a 2D profile elevation tick in true f64 world coordinates (`origin_z + local_z`).
pub(crate) fn format_world_z_label(origin_z: f64, local_z: i32, units: &str) -> String {
    match clean_units(units) {
        Some(u) => format!("{:.0} {}", origin_z + local_z as f64, u),
        None => format!("{:.0}", origin_z + local_z as f64),
    }
}

pub(crate) fn format_profile_station_label(center_x: f32, depth: f32, units: &str) -> String {
    match clean_units(units) {
        Some(u) => format!(
            "Station X = {:.1} {} · Depth {:.1} {}",
            center_x, u, depth, u
        ),
        None => format!("Station X = {:.1} · Depth {:.1}", center_x, depth),
    }
}

/// Compute horizontal (X/cross) and vertical (Z) grid minor/major spacing matching the profile renderer.
pub(crate) fn compute_profile_grid_steps(c_span: f32, z_span: f32) -> (i32, i32, i32, i32) {
    let c_step = (c_span.max(1.0) / 150.0).ceil().max(1.0) as i32;
    let c_major = if c_step == 1 { 10 } else { c_step * 5 };
    let z_step = (z_span.max(1.0) / 150.0).ceil().max(1.0) as i32;
    let z_major = if z_step == 1 { 5 } else { z_step * 5 };
    (c_step, c_major, z_step, z_major)
}

pub(crate) fn format_profile_grid_legend(
    c_step: i32,
    c_major: i32,
    z_step: i32,
    z_major: i32,
    units: &str,
) -> String {
    let trimmed = units.trim();
    let unit_suffix = if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("unknown") {
        String::new()
    } else {
        format!(" {}", trimmed)
    };
    if c_major == z_major && c_step == z_step {
        format!(
            "Major grid: {}{} · Minor grid: {}{}",
            c_major, unit_suffix, c_step, unit_suffix
        )
    } else {
        format!(
            "Grid X: {}/{}{} · Z: {}/{}{}",
            c_major, c_step, unit_suffix, z_major, z_step, unit_suffix
        )
    }
}

/// State for optional arbitrary-bearing / 2-point baseline cross-section alignments.
#[derive(Debug, Clone, Default)]
pub(crate) struct ProfileSectionState {
    pub(crate) alignment: Option<SectionAlignment>,
    pub(crate) pick_active: bool,
    pub(crate) pick_first_xyz: Option<[f32; 3]>,
}

impl ProfileSectionState {
    pub(crate) fn clear(&mut self) {
        self.alignment = None;
        self.pick_active = false;
        self.pick_first_xyz = None;
    }
}

pub(crate) fn format_profile_header_label(
    center_x: f32,
    depth: f32,
    alignment: Option<&SectionAlignment>,
    units: &str,
) -> String {
    let Some(a) = alignment else {
        return format_profile_station_label(center_x, depth, units);
    };
    match clean_units(units) {
        Some(u) => format!(
            "Az {:.1}° · Sta {:.1} {} · Depth {:.1} {}",
            a.azimuth_deg, a.station, u, a.depth, u
        ),
        None => format!(
            "Az {:.1}° · Sta {:.1} · Depth {:.1}",
            a.azimuth_deg, a.station, a.depth
        ),
    }
}

/// Build a 2-point baseline alignment centered at the segment midpoint unless `station_override` is given.
pub(crate) fn two_point_section_alignment(
    p1: [f32; 2],
    p2: [f32; 2],
    depth: f32,
    station_override: Option<f32>,
    half_width: Option<f32>,
) -> pcc_core::Result<SectionAlignment> {
    let al = SectionAlignment::from_two_points(p1, p2, depth)?;
    let mid_station = (p2[0] - p1[0]).hypot(p2[1] - p1[1]) * 0.5;
    SectionAlignment::new(
        al.origin_xy,
        al.azimuth_deg,
        station_override.unwrap_or(mid_station),
        al.depth,
        half_width,
    )
}

/// Fallback cross-track half-width covering a local bounding box for oriented section rendering.
pub(crate) fn fallback_half_width_for_bounds(
    align: &SectionAlignment,
    min_local: [f32; 3],
    max_local: [f32; 3],
) -> f32 {
    let (lo, hi) = align.cross_bounds_for_aabb(min_local, max_local);
    lo.abs().max(hi.abs()).max(5.0)
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ProfileCacheKey {
    cloud_ptr: usize,
    point_count: usize,
    slice_enabled: bool,
    slice_min: [u32; 3],
    slice_max: [u32; 3],
    center_x_bits: u32,
    depth_bits: u32,
    sync_3d: bool,
    class_mask: u32,
    alignment_bits: Option<[u32; 5]>,
    alignment_half_width_bits: Option<u32>,
}

impl ProfileCacheKey {
    #[cfg(test)]
    pub(crate) fn from_state(
        cloud: &PointCloud,
        slice: &SliceBox,
        center_x: f32,
        depth: f32,
        sync_3d: bool,
        class_mask: u32,
    ) -> Self {
        Self::from_state_with_alignment(cloud, slice, center_x, depth, sync_3d, class_mask, None)
    }

    pub(crate) fn from_state_with_alignment(
        cloud: &PointCloud,
        slice: &SliceBox,
        center_x: f32,
        depth: f32,
        sync_3d: bool,
        class_mask: u32,
        alignment: Option<&SectionAlignment>,
    ) -> Self {
        Self {
            cloud_ptr: Arc::as_ptr(&cloud.points) as *const () as usize,
            point_count: cloud.points.len(),
            slice_enabled: slice.enabled,
            slice_min: [
                slice.min[0].to_bits(),
                slice.min[1].to_bits(),
                slice.min[2].to_bits(),
            ],
            slice_max: [
                slice.max[0].to_bits(),
                slice.max[1].to_bits(),
                slice.max[2].to_bits(),
            ],
            center_x_bits: center_x.to_bits(),
            depth_bits: depth.to_bits(),
            sync_3d,
            class_mask,
            alignment_bits: alignment.map(|a| {
                [
                    a.origin_xy[0].to_bits(),
                    a.origin_xy[1].to_bits(),
                    a.azimuth_deg.to_bits(),
                    a.station.to_bits(),
                    a.depth.to_bits(),
                ]
            }),
            alignment_half_width_bits: alignment.and_then(|a| a.half_width.map(f32::to_bits)),
        }
    }
}

#[derive(Clone)]
pub(crate) struct ProfilePoint {
    pub(crate) cross: f32,
    pub(crate) z: f32,
    pub(crate) rgba: [u8; 4],
}

#[derive(Clone)]
pub(crate) struct ProfileSample {
    pub(crate) points: Vec<ProfilePoint>,
    pub(crate) cross_min: f32,
    pub(crate) cross_max: f32,
}

/// Filter points inside the active station/slice window FIRST, then uniformly decimate
/// to `max_samples`, projecting `(cross_track, z)`.
/// When `slice.enabled && sync_3d`, uses the slice box directly; otherwise slices at
/// `center_x ± depth/2` (intersected with `slice` if enabled) so Station X / `[`/`]`
/// always stay live. For axis selection, if a thin slab is cut along Y (`dy < dx * 0.5`),
/// X is used as cross-track; otherwise Y is cross-track (preventing full-bounds 80×27
/// boxes from flipping into a long-section).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ProfileWindow {
    pub(crate) x0: f32,
    pub(crate) x1: f32,
    pub(crate) y0: f32,
    pub(crate) y1: f32,
    pub(crate) z0: f32,
    pub(crate) z1: f32,
    pub(crate) use_x_as_cross_track: bool,
    pub(crate) center_x: f32,
}

/// Shared active 2D cross-section slab definition used identically by point sampling
/// and DXF overlay clipping/piercing so both views stay locked in sync.
pub(crate) fn active_profile_window(
    slice: &SliceBox,
    center_x: f32,
    depth: f32,
    sync_3d: bool,
) -> ProfileWindow {
    let half = (depth * 0.5).max(0.05);
    let (x0, x1, y0, y1, z0, z1, use_x_as_cross_track) = if slice.enabled && sync_3d {
        let dx = (slice.max[0] - slice.min[0]).abs();
        let dy = (slice.max[1] - slice.min[1]).abs();
        let thin_y_slab = dy < dx * 0.5 && dy <= 10.0;
        (
            slice.min[0],
            slice.max[0],
            slice.min[1],
            slice.max[1],
            slice.min[2],
            slice.max[2],
            thin_y_slab,
        )
    } else if slice.enabled {
        (
            (center_x - half).max(slice.min[0]),
            (center_x + half).min(slice.max[0]),
            slice.min[1],
            slice.max[1],
            slice.min[2],
            slice.max[2],
            false,
        )
    } else {
        (
            center_x - half,
            center_x + half,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
            false,
        )
    };
    let effective_center = if slice.enabled && sync_3d && !use_x_as_cross_track {
        (x0 + x1) * 0.5
    } else if use_x_as_cross_track {
        (y0 + y1) * 0.5
    } else if x0 <= x1 {
        center_x.clamp(x0, x1)
    } else {
        center_x
    };
    ProfileWindow {
        x0,
        x1,
        y0,
        y1,
        z0,
        z1,
        use_x_as_cross_track,
        center_x: effective_center,
    }
}

/// Filter points inside the active station/slice window (or arbitrary-bearing `SectionAlignment`
/// when provided) FIRST, then uniformly decimate to `max_samples`.
pub(crate) fn sample_profile_points_with_alignment(
    cloud: &PointCloud,
    slice: &SliceBox,
    center_x: f32,
    depth: f32,
    sync_3d: bool,
    class_mask: u32,
    alignment: Option<&SectionAlignment>,
    max_samples: usize,
) -> ProfileSample {
    let Some(align) = alignment else {
        return sample_profile_points(
            cloud,
            slice,
            center_x,
            depth,
            sync_3d,
            class_mask,
            max_samples,
        );
    };
    // Map azimuth 90° (East/+X) onto legacy Station X cross-track convention (`cross = py`).
    let is_az90 = (align.azimuth_deg - 90.0).abs() < 1e-4;
    let mut in_window: Vec<ProfilePoint> = Vec::new();
    for p in cloud.points.iter() {
        let cls_bit = 1u32 << p.classification().min(31);
        if (class_mask & cls_bit) == 0 {
            continue;
        }
        let [px, py, pz] = p.pos;
        if slice.enabled
            && !sync_3d
            && (px < slice.min[0]
                || px > slice.max[0]
                || py < slice.min[1]
                || py > slice.max[1]
                || pz < slice.min[2]
                || pz > slice.max[2])
        {
            continue;
        }
        if let Some((cross, z)) = align.project_point(p.pos) {
            let mapped_cross = if is_az90 {
                align.origin_xy[1] - cross
            } else {
                cross
            };
            in_window.push(ProfilePoint {
                cross: mapped_cross,
                z,
                rgba: p.rgba,
            });
        }
    }
    let cap = max_samples.max(1);
    let points = if in_window.len() <= cap {
        in_window
    } else {
        let mut out = Vec::with_capacity(cap);
        let len = in_window.len();
        for i in 0..cap {
            let idx = (i * len) / cap;
            out.push(in_window[idx].clone());
        }
        out
    };
    let (raw_min, raw_max) =
        align.cross_bounds_for_aabb(cloud.bounds.min_local, cloud.bounds.max_local);
    let (cross_min, cross_max) = if is_az90 {
        (align.origin_xy[1] - raw_max, align.origin_xy[1] - raw_min)
    } else {
        (raw_min, raw_max)
    };
    ProfileSample {
        points,
        cross_min,
        cross_max,
    }
}

pub(crate) fn sample_profile_points(
    cloud: &PointCloud,
    slice: &SliceBox,
    center_x: f32,
    depth: f32,
    sync_3d: bool,
    class_mask: u32,
    max_samples: usize,
) -> ProfileSample {
    let win = active_profile_window(slice, center_x, depth, sync_3d);
    let (x0, x1, y0, y1, z0, z1, use_x_as_cross_track) = (
        win.x0,
        win.x1,
        win.y0,
        win.y1,
        win.z0,
        win.z1,
        win.use_x_as_cross_track,
    );

    let mut in_window: Vec<ProfilePoint> = Vec::new();
    for p in cloud.points.iter() {
        let cls_bit = 1u32 << p.classification().min(31);
        if (class_mask & cls_bit) == 0 {
            continue;
        }
        let [px, py, pz] = p.pos;
        if px >= x0 && px <= x1 && py >= y0 && py <= y1 && pz >= z0 && pz <= z1 {
            let cross = if use_x_as_cross_track { px } else { py };
            in_window.push(ProfilePoint {
                cross,
                z: pz,
                rgba: p.rgba,
            });
        }
    }

    let cap = max_samples.max(1);
    let points = if in_window.len() <= cap {
        in_window
    } else {
        let mut out = Vec::with_capacity(cap);
        let len = in_window.len();
        for i in 0..cap {
            let idx = (i * len) / cap;
            out.push(in_window[idx].clone());
        }
        out
    };

    let (cross_min, cross_max) = if slice.enabled {
        if use_x_as_cross_track {
            (x0, x1)
        } else {
            (y0, y1)
        }
    } else {
        (cloud.bounds.min_local[1], cloud.bounds.max_local[1])
    };
    ProfileSample {
        points,
        cross_min,
        cross_max,
    }
}

pub(crate) struct InFlightProfile {
    pub(crate) key: ProfileCacheKey,
    pub(crate) cancel: Arc<AtomicBool>,
    pub(crate) rx: Receiver<(ProfileCacheKey, ProfileSample)>,
}

impl PccApp {
    pub(crate) fn sync_slice_to_profile(&mut self) {
        if let Some(ref mut align) = self.section.alignment {
            align.depth = self.profile_depth;
            if self.profile_sync_3d {
                self.slice.enabled = self.show_slicer;
            }
            self.refresh_lines();
            return;
        }
        if self.profile_sync_3d {
            let half = self.profile_depth * 0.5;
            self.slice.enabled = true;
            self.slice.min = [
                self.profile_center_x - half,
                self.cloud.bounds.min_local[1],
                self.cloud.bounds.min_local[2],
            ];
            self.slice.max = [
                self.profile_center_x + half,
                self.cloud.bounds.max_local[1],
                self.cloud.bounds.max_local[2],
            ];
            self.refresh_lines();
        }
    }

    pub(crate) fn step_profile(&mut self, delta: f32) {
        if let Some(ref mut align) = self.section.alignment {
            let (min_s, max_s) = align
                .station_bounds_for_aabb(self.cloud.bounds.min_local, self.cloud.bounds.max_local);
            align.station = (align.station + delta).clamp(min_s, max_s);
            self.profile_visited = true;
            self.refresh_lines();
            return;
        }
        let min_x = self.cloud.bounds.min_local[0];
        let max_x = self.cloud.bounds.max_local[0];
        self.profile_center_x = (self.profile_center_x + delta).clamp(min_x, max_x);
        self.profile_visited = true;
        self.sync_slice_to_profile();
    }

    pub(crate) fn set_profile_azimuth(&mut self, azimuth_deg: f32) {
        let norm = normalize_azimuth_deg(azimuth_deg);
        let next = match self.section.alignment {
            Some(align) => align.with_azimuth_pivoted(norm),
            None => {
                let mid_y = (self.cloud.bounds.min_local[1] + self.cloud.bounds.max_local[1]) * 0.5;
                SectionAlignment::new(
                    [self.profile_center_x, mid_y],
                    norm,
                    0.0,
                    self.profile_depth,
                    None,
                )
            }
        };
        if let Ok(align) = next {
            self.section.alignment = Some(align);
            self.profile_visited = true;
            self.slice.enabled = self.show_slicer;
            self.refresh_lines();
        }
    }

    pub(crate) fn apply_two_point_pick(
        &mut self,
        p1: [f32; 2],
        p2: [f32; 2],
    ) -> pcc_core::Result<SectionAlignment> {
        let align = two_point_section_alignment(p1, p2, self.profile_depth, None, None)?;
        let az = align.azimuth_deg;
        self.section.alignment = Some(align);
        self.section.pick_active = false;
        self.section.pick_first_xyz = None;
        self.show_profile = true;
        self.profile_visited = true;
        self.slice.enabled = self.show_slicer;
        self.refresh_lines();
        self.status_msg = format!("Section baseline set · Azimuth {:.1}°", az);
        Ok(align)
    }

    pub(crate) fn reset_profile_alignment(&mut self) {
        self.section.clear();
        self.slice.enabled = self.show_slicer || self.profile_sync_3d;
        self.sync_slice_to_profile();
        self.refresh_lines();
        self.status_msg = "Profile reset to axis-aligned Station X".into();
    }

    pub(crate) fn spawn_profile_worker(&mut self, key: ProfileCacheKey, max_samples: usize) {
        self.profile_recomputes += 1;
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let cloud = self.cloud.clone();
        let slice = self.slice;
        let center_x = self.profile_center_x;
        let depth = self.profile_depth;
        let sync_3d = self.profile_sync_3d;
        let class_mask = self.class_mask;
        let alignment = self.section.alignment;
        let (tx, rx) = mpsc::channel();
        let key_worker = key.clone();
        self.profile_inflight = Some(InFlightProfile { key, cancel, rx });
        std::thread::spawn(move || {
            if cancel_worker.load(Ordering::Relaxed) {
                return;
            }
            let sample = sample_profile_points_with_alignment(
                &cloud,
                &slice,
                center_x,
                depth,
                sync_3d,
                class_mask,
                alignment.as_ref(),
                max_samples,
            );
            drop(tx.send((key_worker, sample)));
        });
    }

    pub(crate) fn poll_background_profile(&mut self) {
        let state = self.profile_inflight.as_ref().map(|p| p.rx.try_recv());
        match state {
            Some(Ok((key, sample))) => {
                self.profile_inflight = None;
                self.profile_cache = Some((key, sample));
                if let Some((next_key, max_samples)) = self.profile_queued_key.take() {
                    if self.profile_cache.as_ref().map(|(k, _)| k) != Some(&next_key) {
                        self.spawn_profile_worker(next_key, max_samples);
                    }
                }
            }
            Some(Err(mpsc::TryRecvError::Disconnected)) => {
                // Previous worker was cancelled and exited without sending; launch queued key now.
                self.profile_inflight = None;
                if let Some((next_key, max_samples)) = self.profile_queued_key.take() {
                    if self.profile_cache.as_ref().map(|(k, _)| k) != Some(&next_key) {
                        self.spawn_profile_worker(next_key, max_samples);
                    }
                }
            }
            _ => {}
        }
    }

    /// Return the latest cached `ProfileSample` immediately (never blocking the UI thread).
    /// Allows at most ONE in-flight worker at a time; newer keys during rapid slider drags
    /// cancel the stale worker and coalesce into a single queued request.
    pub(crate) fn get_or_update_profile(&mut self, max_samples: usize) -> ProfileSample {
        let key = ProfileCacheKey::from_state_with_alignment(
            &self.cloud,
            &self.slice,
            self.profile_center_x,
            self.profile_depth,
            self.profile_sync_3d,
            self.class_mask,
            self.section.alignment.as_ref(),
        );
        if let Some((cached_key, cached_sample)) = &self.profile_cache {
            if *cached_key == key {
                return cached_sample.clone();
            }
        }

        match &self.profile_inflight {
            Some(inflight) if inflight.key == key => {
                // Already computing this exact key.
            }
            Some(inflight) => {
                // Coalesce rapid drag updates: cancel stale worker and remember only the newest key.
                inflight.cancel.store(true, Ordering::Relaxed);
                self.profile_queued_key = Some((key, max_samples));
            }
            None => {
                self.spawn_profile_worker(key, max_samples);
            }
        }

        if let Some((_, prev)) = &self.profile_cache {
            prev.clone()
        } else {
            ProfileSample {
                points: Vec::new(),
                cross_min: self.cloud.bounds.min_local[1],
                cross_max: self.cloud.bounds.max_local[1],
            }
        }
    }

    pub(crate) fn handle_rpc_profile_section(
        &mut self,
        id: Value,
        params: &Value,
    ) -> Option<Value> {
        let ok = |result: Value| Some(json!({ "jsonrpc": "2.0", "id": id, "result": result }));
        let err = |code: i32, msg: &str| {
            Some(json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": msg } }))
        };
        let is_world = match params.get("coord_space") {
            None | Some(Value::Null) => true,
            Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                "world" => true,
                "local" => false,
                _ => return err(-32602, "Invalid 'coord_space': expected 'world' or 'local'"),
            },
            Some(_) => return err(-32602, "Invalid 'coord_space': expected string"),
        };
        let (ox, oy) = (self.cloud.origin_world.x, self.cloud.origin_world.y);
        let parse_xy = |k: &str| -> std::result::Result<Option<[f32; 2]>, String> {
            match params.get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::Array(a)) if a.len() == 2 => match (a[0].as_f64(), a[1].as_f64()) {
                    (Some(x), Some(y)) if x.is_finite() && y.is_finite() => {
                        let (lx, ly) = if is_world { (x - ox, y - oy) } else { (x, y) };
                        let (lx32, ly32) = (lx as f32, ly as f32);
                        if !lx32.is_finite() || !ly32.is_finite() {
                            return Err(format!("Invalid '{k}': coordinate overflow"));
                        }
                        Ok(Some([lx32, ly32]))
                    }
                    _ => Err(format!("Invalid '{k}': expected finite [x, y]")),
                },
                Some(_) => Err(format!("Invalid '{k}': expected [x, y] array")),
            }
        };
        let parse_f32 = |k: &str| -> std::result::Result<Option<f32>, String> {
            match params.get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(v) => v
                    .as_f64()
                    .filter(|n| n.is_finite())
                    .map(|n| Some(n as f32))
                    .ok_or_else(|| format!("Invalid '{k}': expected finite number")),
            }
        };
        let format_active_response = |align: SectionAlignment| -> Value {
            let origin_xy_world = [
                ox + align.origin_xy[0] as f64,
                oy + align.origin_xy[1] as f64,
            ];
            let reported_origin = if is_world {
                json!(origin_xy_world)
            } else {
                json!(align.origin_xy)
            };
            json!({
                "active": true,
                "coord_space": if is_world { "world" } else { "local" },
                "origin_xy_world": origin_xy_world,
                "origin_xy_local": align.origin_xy,
                "alignment": {
                    "origin_xy": reported_origin,
                    "origin_xy_local": align.origin_xy,
                    "origin_xy_world": origin_xy_world,
                    "azimuth_deg": align.azimuth_deg,
                    "station": align.station,
                    "depth": align.depth,
                    "half_width": align.half_width,
                },
                "forward_unit": align.forward_unit(),
                "right_unit": align.right_unit(),
            })
        };
        let reset = match params.get("reset") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => return err(-32602, "Invalid 'reset': expected boolean"),
        };
        let (p1, p2, origin_xy) = match (parse_xy("p1"), parse_xy("p2"), parse_xy("origin_xy")) {
            (Ok(p1), Ok(p2), Ok(o)) => (p1, p2, o),
            (Err(m), _, _) | (_, Err(m), _) | (_, _, Err(m)) => return err(-32602, &m),
        };
        let (az, sta, dep, hw) = match (
            parse_f32("azimuth_deg"),
            parse_f32("station"),
            parse_f32("depth"),
            parse_f32("half_width"),
        ) {
            (Ok(a), Ok(s), Ok(d), Ok(h)) => (a, s, d, h),
            (Err(m), _, _, _) | (_, Err(m), _, _) | (_, _, Err(m), _) | (_, _, _, Err(m)) => {
                return err(-32602, &m);
            }
        };
        if reset {
            if p1.is_some()
                || p2.is_some()
                || origin_xy.is_some()
                || az.is_some()
                || sta.is_some()
                || dep.is_some()
                || hw.is_some()
            {
                return err(
                    -32602,
                    "Conflicting params: 'reset: true' with alignment fields",
                );
            }
            self.reset_profile_alignment();
            return ok(json!({ "active": false, "alignment": null, "reset": true }));
        }
        let half_width_null = matches!(params.get("half_width"), Some(Value::Null));
        let has_alignment_fields = p1.is_some()
            || p2.is_some()
            || origin_xy.is_some()
            || az.is_some()
            || sta.is_some()
            || dep.is_some()
            || hw.is_some()
            || (half_width_null && self.section.alignment.is_some());
        if !has_alignment_fields {
            return match self.section.alignment {
                Some(align) => ok(format_active_response(align)),
                None => ok(json!({
                    "active": false,
                    "coord_space": if is_world { "world" } else { "local" },
                    "alignment": Value::Null,
                    "profile_station_x": self.profile_center_x,
                    "profile_depth": self.profile_depth,
                })),
            };
        }
        if p1.is_some() != p2.is_some() {
            return err(-32602, "Invalid params: provide both 'p1' and 'p2'");
        }
        if (p1.is_some() || p2.is_some()) && (az.is_some() || origin_xy.is_some()) {
            return err(
                -32602,
                "Conflicting params: cannot combine 'p1'/'p2' with 'azimuth_deg' or 'origin_xy'",
            );
        }
        let align_res = if let (Some(a), Some(b)) = (p1, p2) {
            let depth = dep.unwrap_or(self.profile_depth);
            two_point_section_alignment(a, b, depth, sta, hw)
        } else {
            let mid_y = (self.cloud.bounds.min_local[1] + self.cloud.bounds.max_local[1]) * 0.5;
            let base = self.section.alignment.unwrap_or(SectionAlignment {
                origin_xy: [self.profile_center_x, mid_y],
                azimuth_deg: 90.0,
                station: 0.0,
                depth: self.profile_depth,
                half_width: None,
            });
            let next_hw = if half_width_null {
                None
            } else {
                hw.or(base.half_width)
            };
            SectionAlignment::new(
                origin_xy.unwrap_or(base.origin_xy),
                az.unwrap_or(base.azimuth_deg),
                sta.unwrap_or(base.station),
                dep.unwrap_or(base.depth),
                next_hw,
            )
        };
        let align = match align_res {
            Ok(a) => a,
            Err(e) => return err(-32602, &e.to_string()),
        };
        self.section.alignment = Some(align);
        self.section.pick_active = false;
        self.section.pick_first_xyz = None;
        self.profile_depth = align.depth;
        self.profile_visited = true;
        self.show_profile = true;
        self.slice.enabled = self.show_slicer;
        self.refresh_lines();
        self.status_msg = format!(
            "Section alignment Az {:.1}° · Sta {:.1}",
            align.azimuth_deg, align.station
        );
        self.agent_toast = Some((self.status_msg.clone(), Instant::now()));
        ok(format_active_response(align))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;
    use pcc_core::CloudPointGpu;
    use std::time::Instant;

    #[test]
    fn profile_sampling_filters_first_then_decimates_accurately() {
        let cloud = PointCloud::demo_corridor();
        let slice = SliceBox::default();
        let brute_in_window = cloud
            .points
            .iter()
            .filter(|p| p.pos[0] >= -1.0 && p.pos[0] <= 1.0)
            .count();
        let max_samples = 4_500;
        let sample = sample_profile_points(&cloud, &slice, 0.0, 2.0, false, u32::MAX, max_samples);
        assert_eq!(sample.points.len(), brute_in_window.min(max_samples));
        assert!(sample.points.len() > 1_000);
    }

    #[test]
    fn profile_sampling_uses_active_slice_box_for_exact_cross_track_and_z() {
        let mut cloud = PointCloud::demo_corridor();
        cloud.points = Arc::new(vec![
            CloudPointGpu::new([2.0, 3.0, 4.5], 1.0, [255, 0, 0, 255], 2),
            CloudPointGpu::new([8.0, 3.5, 5.25], 1.0, [0, 255, 0, 255], 2),
            // Outside slice box (Y = 20.0)
            CloudPointGpu::new([5.0, 20.0, 9.0], 1.0, [0, 0, 255, 255], 2),
        ]);
        // Thin slab in Y (dy = 2 <= 10, dy < dx * 0.5): cross-track axis is X.
        let slice = SliceBox {
            enabled: true,
            min: [0.0, 2.0, 0.0],
            max: [10.0, 4.0, 10.0],
        };
        let sample = sample_profile_points(&cloud, &slice, 0.0, 2.0, true, u32::MAX, 100);
        assert_eq!(sample.points.len(), 2);
        assert_eq!((sample.cross_min, sample.cross_max), (0.0, 10.0));
        assert!(
            (sample.points[0].cross - 2.0).abs() < 1e-5 && (sample.points[0].z - 4.5).abs() < 1e-5
        );
        assert!(
            (sample.points[1].cross - 8.0).abs() < 1e-5 && (sample.points[1].z - 5.25).abs() < 1e-5
        );
    }

    #[test]
    fn full_bounds_slice_uses_y_as_cross_track_and_cache_reuses_sample() {
        let mut app = test_app(false);
        app.slice = SliceBox {
            enabled: true,
            min: app.cloud.bounds.min_local,
            max: app.cloud.bounds.max_local,
        };
        app.profile_sync_3d = true;

        // First call schedules background worker; wait briefly for worker to populate cache.
        let _ = app.get_or_update_profile(4_500);
        for _ in 0..50 {
            app.poll_background_profile();
            if app.profile_cache.is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let s1 = app.get_or_update_profile(4_500);
        assert_eq!(app.profile_recomputes, 1);
        assert!((s1.cross_min - (-13.5)).abs() < 0.01);
        assert!((s1.cross_max - 13.5).abs() < 0.01);

        // Second call with identical state must reuse cached sample without rescanning.
        let _s2 = app.get_or_update_profile(4_500);
        assert_eq!(app.profile_recomputes, 1);

        // When Left clip box is enabled without Sync 3D, stepping profile must schedule a new sample.
        app.profile_sync_3d = false;
        let _ = app.get_or_update_profile(4_500);
        for _ in 0..200 {
            app.poll_background_profile();
            if app.profile_inflight.is_none() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let before = app.profile_recomputes;
        app.step_profile(5.0);
        let _ = app.get_or_update_profile(4_500);
        assert_eq!(app.profile_recomputes, before + 1);
    }

    #[test]
    fn uncached_profile_step_is_non_blocking_on_large_cloud() {
        let mut app = test_app(false);
        // 1M-point synthetic cloud
        let big =
            vec![CloudPointGpu::new([0.0, 1.0, 2.0], 0.5, [100, 100, 100, 255], 2); 1_000_000];
        app.cloud.points = Arc::new(big);

        let t0 = Instant::now();
        app.step_profile(5.0);
        let _ = app.get_or_update_profile(4_500);
        assert!(
            t0.elapsed().as_millis() < 20,
            "uncached profile step blocked UI thread for {:?}",
            t0.elapsed()
        );
    }

    #[test]
    fn cached_profile_reuses_sample_over_60_frames_without_recomputing() {
        let mut app = test_app(false);
        let _ = app.get_or_update_profile(4_500);
        // Wait structurally until the background worker populates the cache.
        for _ in 0..200 {
            app.poll_background_profile();
            if app.profile_cache.is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(app.profile_cache.is_some());
        let count_after_warm = app.profile_recomputes;
        for _ in 0..60 {
            let _ = app.get_or_update_profile(4_500);
        }
        assert_eq!(app.profile_recomputes, count_after_warm);
    }

    #[test]
    fn rapid_profile_drags_coalesce_to_single_inflight_worker() {
        let mut app = test_app(false);
        for i in 0..10 {
            app.profile_center_x = -20.0 + i as f32 * 4.0;
            let _ = app.get_or_update_profile(4_500);
        }
        // Only 1 worker spawned initially; remaining 9 coalesced into `profile_queued_key`.
        assert!(app.profile_inflight.is_some());
        assert_eq!(app.profile_recomputes, 1);

        // Drain until both initial and coalesced newest key settle into the cache.
        for _ in 0..200 {
            app.poll_background_profile();
            if app.profile_inflight.is_none() && app.profile_queued_key.is_none() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let expected_key = ProfileCacheKey::from_state(
            &app.cloud,
            &app.slice,
            app.profile_center_x,
            app.profile_depth,
            app.profile_sync_3d,
            app.class_mask,
        );
        assert_eq!(
            app.profile_cache.as_ref().map(|(k, _)| k),
            Some(&expected_key)
        );
    }

    #[test]
    fn grid_start_and_world_z_labels_handle_negative_extents_and_origin() {
        let start = grid_start_aligned(-137.0, 3);
        assert!(start <= -137);
        assert_eq!(start.rem_euclid(3), 0);
        assert_eq!(format_world_z_label(650.0, 5, "m"), "655 m");
    }

    #[test]
    fn profile_labels_omit_unknown_and_empty_units() {
        assert_eq!(format_world_z_label(684.0, 0, "unknown"), "684");
        assert_eq!(format_world_z_label(684.0, 0, "Unknown"), "684");
        assert_eq!(format_world_z_label(684.0, 0, ""), "684");
        assert_eq!(format_world_z_label(650.0, 5, "m"), "655 m");
        assert_eq!(format_world_z_label(650.0, 5, "us-ft"), "655 us-ft");
        assert_eq!(
            format_profile_station_label(-28.0, 2.0, "unknown"),
            "Station X = -28.0 · Depth 2.0"
        );
        assert_eq!(
            format_profile_station_label(-28.0, 2.0, "m"),
            "Station X = -28.0 m · Depth 2.0 m"
        );
    }

    #[test]
    fn profile_grid_legend_matches_actual_computed_steps() {
        let (cs, cm, zs, zm) = compute_profile_grid_steps(80.0, 20.0);
        assert_eq!((cs, cm, zs, zm), (1, 10, 1, 5));
        assert_eq!(
            format_profile_grid_legend(cs, cm, zs, zm, "m"),
            "Grid X: 10/1 m · Z: 5/1 m"
        );
        assert_eq!(
            format_profile_grid_legend(cs, cm, zs, zm, "unknown"),
            "Grid X: 10/1 · Z: 5/1"
        );

        let (cs2, cm2, zs2, zm2) = compute_profile_grid_steps(400.0, 400.0);
        assert_eq!((cs2, cm2, zs2, zm2), (3, 15, 3, 15));
        assert_eq!(
            format_profile_grid_legend(cs2, cm2, zs2, zm2, "us-ft"),
            "Major grid: 15 us-ft · Minor grid: 3 us-ft"
        );
        assert_eq!(
            format_profile_grid_legend(cs2, cm2, zs2, zm2, ""),
            "Major grid: 15 · Minor grid: 3"
        );
    }

    #[test]
    fn profile_sampling_and_cache_key_respect_class_mask() {
        let mut cloud = PointCloud::demo_corridor();
        cloud.points = Arc::new(vec![
            CloudPointGpu::new([0.0, 1.0, 0.5], 1.0, [200, 160, 100, 255], 2), // Ground
            CloudPointGpu::new([0.0, 2.0, 4.0], 1.0, [50, 180, 70, 255], 5),   // High Veg
            CloudPointGpu::new([0.0, 3.0, 3.0], 1.0, [240, 130, 30, 255], 15), // Pole
        ]);
        let slice = SliceBox::default();
        let all = sample_profile_points(&cloud, &slice, 0.0, 2.0, false, u32::MAX, 100);
        assert_eq!(all.points.len(), 3);

        let no_veg_mask = !((1u32 << 3) | (1u32 << 4) | (1u32 << 5));
        let no_veg = sample_profile_points(&cloud, &slice, 0.0, 2.0, false, no_veg_mask, 100);
        assert_eq!(no_veg.points.len(), 2);
        assert!(no_veg.points.iter().all(|p| (p.z - 4.0).abs() > 1e-4));

        let k1 = ProfileCacheKey::from_state(&cloud, &slice, 0.0, 2.0, false, u32::MAX);
        let k2 = ProfileCacheKey::from_state(&cloud, &slice, 0.0, 2.0, false, no_veg_mask);
        assert_ne!(k1, k2);
    }

    #[test]
    fn alignment_sampling_and_stepping_project_perpendicular_cross_track() {
        let mut app = test_app(false);
        let align = SectionAlignment::new([0.0, 0.0], 45.0, 0.0, 2.0, Some(10.0)).unwrap();
        let fwd = align.forward_unit();
        let right = align.right_unit();
        app.cloud.points = Arc::new(vec![
            CloudPointGpu::new(
                [right[0] * 3.0, right[1] * 3.0, 2.5],
                1.0,
                [255, 0, 0, 255],
                2,
            ),
            CloudPointGpu::new(
                [
                    fwd[0] * 5.0 - right[0] * 2.0,
                    fwd[1] * 5.0 - right[1] * 2.0,
                    4.0,
                ],
                1.0,
                [0, 255, 0, 255],
                2,
            ),
            // Outside half_width=10
            CloudPointGpu::new(
                [right[0] * 12.0, right[1] * 12.0, 1.0],
                1.0,
                [0, 0, 255, 255],
                2,
            ),
        ]);
        let s0 = sample_profile_points_with_alignment(
            &app.cloud,
            &SliceBox::default(),
            0.0,
            2.0,
            false,
            u32::MAX,
            Some(&align),
            100,
        );
        assert_eq!(s0.points.len(), 1);
        assert!((s0.points[0].cross - 3.0).abs() < 1e-4);
        assert!((s0.points[0].z - 2.5).abs() < 1e-4);

        app.section.alignment = Some(align);
        app.step_profile(5.0);
        let stepped = app.section.alignment.unwrap();
        assert!((stepped.station - 5.0).abs() < 1e-4);
        let s1 = sample_profile_points_with_alignment(
            &app.cloud,
            &SliceBox::default(),
            0.0,
            2.0,
            false,
            u32::MAX,
            Some(&stepped),
            100,
        );
        assert_eq!(s1.points.len(), 1);
        assert!((s1.points[0].cross - (-2.0)).abs() < 1e-4);
        assert!((s1.points[0].z - 4.0).abs() < 1e-4);

        assert_eq!(
            format_profile_header_label(0.0, 2.0, Some(&stepped), "m"),
            "Az 45.0° · Sta 5.0 m · Depth 2.0 m"
        );
        assert_eq!(
            format_profile_header_label(0.0, 2.0, None, "m"),
            "Station X = 0.0 m · Depth 2.0 m"
        );

        app.reset_profile_alignment();
        assert!(app.section.alignment.is_none());
    }

    #[test]
    fn azimuth_90_matches_axis_mode_cross_values_on_fresh_app() {
        let mut app = test_app(false);
        let axis_sample = sample_profile_points(
            &app.cloud,
            &app.slice,
            app.profile_center_x,
            app.profile_depth,
            app.profile_sync_3d,
            4_500,
        );
        app.set_profile_azimuth(90.0);
        let az90_sample = sample_profile_points_with_alignment(
            &app.cloud,
            &app.slice,
            app.profile_center_x,
            app.profile_depth,
            app.profile_sync_3d,
            app.section.alignment.as_ref(),
            4_500,
        );
        assert_eq!(axis_sample.points.len(), az90_sample.points.len());
        assert!((axis_sample.cross_min - az90_sample.cross_min).abs() < 1e-4);
        assert!((axis_sample.cross_max - az90_sample.cross_max).abs() < 1e-4);
        for (a, b) in axis_sample.points.iter().zip(az90_sample.points.iter()) {
            assert!(
                (a.cross - b.cross).abs() < 1e-4 && (a.z - b.z).abs() < 1e-4,
                "axis=({}, {}) vs az90=({}, {})",
                a.cross,
                a.z,
                b.cross,
                b.z
            );
        }

        // Also verify asymmetric Y bounds (mid_y != 0) produce identical cross-track values.
        app.section.alignment = None;
        app.cloud.bounds.min_local[1] = 10.0;
        app.cloud.bounds.max_local[1] = 30.0;
        app.cloud.points = Arc::new(vec![
            CloudPointGpu::new([0.0, 12.0, 1.0], 1.0, [255, 0, 0, 255], 2),
            CloudPointGpu::new([0.0, 27.0, 3.0], 1.0, [0, 255, 0, 255], 2),
        ]);
        let asym_axis = sample_profile_points(&app.cloud, &app.slice, 0.0, 2.0, false, 100);
        app.set_profile_azimuth(90.0);
        let asym_az90 = sample_profile_points_with_alignment(
            &app.cloud,
            &app.slice,
            0.0,
            2.0,
            false,
            app.section.alignment.as_ref(),
            100,
        );
        assert_eq!(asym_axis.points.len(), 2);
        assert_eq!(asym_az90.points.len(), 2);
        assert!((asym_axis.cross_min - asym_az90.cross_min).abs() < 1e-4);
        assert!((asym_axis.cross_max - asym_az90.cross_max).abs() < 1e-4);
        for (a, b) in asym_axis.points.iter().zip(asym_az90.points.iter()) {
            assert!((a.cross - b.cross).abs() < 1e-4);
        }
    }

    #[test]
    fn legacy_axis_mode_golden_cross_z_and_az90_match() {
        let mut app = test_app(false);
        app.cloud.bounds.min_local = [-10.0, 10.0, 0.0];
        app.cloud.bounds.max_local = [10.0, 30.0, 10.0];
        app.cloud.points = Arc::new(vec![
            CloudPointGpu::new([0.0, 12.0, 1.5], 1.0, [255, 0, 0, 255], 2),
            CloudPointGpu::new([0.25, 27.0, 3.25], 1.0, [0, 255, 0, 255], 2),
            // Outside X station slice [-1, 1]
            CloudPointGpu::new([5.0, 20.0, 9.0], 1.0, [0, 0, 255, 255], 2),
        ]);

        // Exact legacy output when alignment = None: cross == py, bounds == [min_y, max_y].
        let legacy = sample_profile_points_with_alignment(
            &app.cloud,
            &SliceBox::default(),
            0.0,
            2.0,
            false,
            None,
            100,
        );
        assert_eq!(legacy.points.len(), 2);
        assert_eq!((legacy.cross_min, legacy.cross_max), (10.0, 30.0));
        assert!((legacy.points[0].cross - 12.0).abs() < 1e-5);
        assert!((legacy.points[0].z - 1.5).abs() < 1e-5);
        assert!((legacy.points[1].cross - 27.0).abs() < 1e-5);
        assert!((legacy.points[1].z - 3.25).abs() < 1e-5);

        // Slice-enabled legacy axis mode keeps exact slice Y bounds.
        let sliced = SliceBox {
            enabled: true,
            min: [-5.0, 11.0, 0.0],
            max: [5.0, 28.0, 10.0],
        };
        let legacy_sliced =
            sample_profile_points_with_alignment(&app.cloud, &sliced, 0.0, 2.0, false, None, 100);
        assert_eq!(
            (legacy_sliced.cross_min, legacy_sliced.cross_max),
            (11.0, 28.0)
        );
        assert!((legacy_sliced.points[0].cross - 12.0).abs() < 1e-5);
        assert!((legacy_sliced.points[1].cross - 27.0).abs() < 1e-5);

        // Azimuth 90° must match the exact legacy (cross, z) and bounds.
        app.set_profile_azimuth(90.0);
        let az90 = sample_profile_points_with_alignment(
            &app.cloud,
            &SliceBox::default(),
            0.0,
            2.0,
            false,
            app.section.alignment.as_ref(),
            100,
        );
        assert_eq!(az90.points.len(), 2);
        assert!((az90.cross_min - 10.0).abs() < 1e-4);
        assert!((az90.cross_max - 30.0).abs() < 1e-4);
        for (l, a) in legacy.points.iter().zip(az90.points.iter()) {
            assert!((l.cross - a.cross).abs() < 1e-4);
            assert!((l.z - a.z).abs() < 1e-5);
        }
    }

    #[test]
    fn profile_cache_key_distinguishes_alignment_depth() {
        let app = test_app(false);
        let slice = SliceBox::default();
        let a1 = SectionAlignment::new([0.0, 0.0], 45.0, 0.0, 2.0, None).unwrap();
        let a2 = SectionAlignment::new([0.0, 0.0], 45.0, 0.0, 6.0, None).unwrap();
        let k1 = ProfileCacheKey::from_state_with_alignment(
            &app.cloud,
            &slice,
            app.profile_center_x,
            app.profile_depth,
            app.profile_sync_3d,
            Some(&a1),
        );
        let k2 = ProfileCacheKey::from_state_with_alignment(
            &app.cloud,
            &slice,
            app.profile_center_x,
            app.profile_depth,
            app.profile_sync_3d,
            Some(&a2),
        );
        assert_ne!(k1, k2);
    }
}
