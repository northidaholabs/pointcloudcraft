use crate::theme;
use crate::PccApp;
use eframe::egui;
use pcc_core::{flag_statistical_outliers, DEFAULT_SOR_K, DEFAULT_SOR_STD_RATIO};
use pcc_render::{ColorMode, IntensityColormap};
use serde_json::{Map, Value};
use std::sync::Arc;

pub(crate) const GROUND_ROAD_MASK: u32 = (1u32 << 2) | (1u32 << 11);
pub(crate) const NOISE_CLASS_MASK: u32 = (1u32 << 7) | (1u32 << 18);

#[derive(Debug, Clone, Default)]
pub(crate) struct PractitionerFxState {
    pub(crate) intensity_colormap: IntensityColormap,
    pub(crate) hide_sor_outliers: bool,
    pub(crate) sor_cloud_key: Option<u64>,
    pub(crate) sor_outlier_count: usize,
}

impl PractitionerFxState {
    pub(crate) fn cloud_key(cloud: &pcc_core::PointCloud) -> u64 {
        cloud.id
    }

    pub(crate) fn sync_cloud(&mut self, cloud: &pcc_core::PointCloud) {
        let key = Self::cloud_key(cloud);
        if self.sor_cloud_key != Some(key) {
            self.sor_cloud_key = None;
            self.sor_outlier_count = 0;
            self.hide_sor_outliers = false;
        }
    }
}

/// Toggle `class_mask` between Ground+Road (`2, 11`) isolation and showing all classes.
pub(crate) fn toggle_ground_road_mask(current: u32) -> u32 {
    if current == GROUND_ROAD_MASK {
        u32::MAX
    } else {
        GROUND_ROAD_MASK
    }
}

/// Clear ASPRS Low Noise (7) and High Noise (18) bits when `hide == true`, or restore them.
pub(crate) fn set_noise_classes_hidden(current: u32, hide: bool) -> u32 {
    if hide {
        current & !NOISE_CLASS_MASK
    } else {
        current | NOISE_CLASS_MASK
    }
}

/// Returns true when both ASPRS noise classes (7 and 18) are currently hidden.
pub(crate) fn are_noise_classes_hidden(current: u32) -> bool {
    (current & NOISE_CLASS_MASK) == 0
}

impl PccApp {
    /// Run deterministic spatial-hash Statistical Outlier Removal on the current cloud
    /// (cached per `Arc<Vec<CloudPointGpu>>` identity), mutating bit 8 of `packed_ic`
    /// and re-uploading GPU points if newly computed.
    /// Refuses while streaming load is active or when the cloud is empty so GPU chunks are never wiped.
    pub(crate) fn ensure_sor_computed(&mut self) -> std::result::Result<usize, &'static str> {
        if self.loading.is_some() {
            return Err("Cannot run SOR while a point cloud is still loading");
        }
        if self.cloud.points.is_empty() {
            return Err("Cannot run SOR on an empty point cloud");
        }
        self.practitioner_fx.sync_cloud(&self.cloud);
        let key = PractitionerFxState::cloud_key(&self.cloud);
        if self.practitioner_fx.sor_cloud_key == Some(key) {
            return Ok(self.practitioner_fx.sor_outlier_count);
        }
        // Mutate in place via Arc::make_mut to avoid unconditionally cloning multi-GB clouds.
        let pts = Arc::make_mut(&mut self.cloud.points);
        let stats = flag_statistical_outliers(pts, DEFAULT_SOR_K, DEFAULT_SOR_STD_RATIO);
        self.pending_gpu_upload = Some(Arc::clone(&self.cloud.points));
        self.invalidate_spatial_index();
        self.schedule_spatial_index_build();
        self.practitioner_fx.sor_cloud_key = Some(PractitionerFxState::cloud_key(&self.cloud));
        self.practitioner_fx.sor_outlier_count = stats.outlier_count;
        Ok(stats.outlier_count)
    }

    pub(crate) fn toggle_sor_filter(&mut self) {
        self.practitioner_fx.sync_cloud(&self.cloud);
        if self.practitioner_fx.hide_sor_outliers {
            self.practitioner_fx.hide_sor_outliers = false;
            self.status_msg = "SOR outlier filter OFF".into();
        } else {
            match self.ensure_sor_computed() {
                Ok(count) => {
                    self.practitioner_fx.hide_sor_outliers = true;
                    self.status_msg =
                        format!("SOR filter ON · hiding {} statistical outlier(s)", count);
                }
                Err(msg) => {
                    self.status_msg = msg.into();
                }
            }
        }
    }

    pub(crate) fn set_sor_filter(&mut self, enable: bool) -> std::result::Result<(), &'static str> {
        self.practitioner_fx.sync_cloud(&self.cloud);
        if enable {
            let count = self.ensure_sor_computed()?;
            self.practitioner_fx.hide_sor_outliers = true;
            self.status_msg = format!("SOR filter ON · hiding {} statistical outlier(s)", count);
        } else {
            self.practitioner_fx.hide_sor_outliers = false;
        }
        Ok(())
    }

    pub(crate) fn extend_state_with_practitioner_fx(&mut self, state: &mut Map<String, Value>) {
        self.practitioner_fx.sync_cloud(&self.cloud);
        state.insert("orthographic".into(), Value::Bool(self.camera.orthographic));
        state.insert(
            "intensity_colormap".into(),
            Value::String(self.practitioner_fx.intensity_colormap.as_str().to_string()),
        );
        state.insert(
            "hide_sor_outliers".into(),
            Value::Bool(self.practitioner_fx.hide_sor_outliers),
        );
        state.insert(
            "sor_outlier_count".into(),
            Value::from(self.practitioner_fx.sor_outlier_count as u64),
        );
        state.insert(
            "noise_classes_hidden".into(),
            Value::Bool(are_noise_classes_hidden(self.class_mask)),
        );
        state.insert("slice_min".into(), serde_json::json!(self.slice.min));
        state.insert("slice_max".into(), serde_json::json!(self.slice.max));
        state.insert(
            "has_classifications".into(),
            Value::Bool(self.cloud.has_classifications),
        );
    }

    /// Compact intensity colormap selector pills shown in the precision strip when Intensity lens is active.
    pub(crate) fn draw_intensity_colormap_controls(&mut self, ui: &mut egui::Ui) {
        if self.color_mode != ColorMode::Intensity {
            return;
        }
        ui.separator();
        let min_cap = (self.intensity_range[1] - 0.02).max(0.0);
        ui.add(
            egui::DragValue::new(&mut self.intensity_range[0])
                .range(0.0..=min_cap)
                .speed(0.01)
                .fixed_decimals(2)
                .prefix("Min "),
        )
        .on_hover_text("Clip low intensity floor to suppress dark asphalt noise");
        let max_floor = (self.intensity_range[0] + 0.02).min(1.0);
        ui.add(
            egui::DragValue::new(&mut self.intensity_range[1])
                .range(max_floor..=1.0)
                .speed(0.01)
                .fixed_decimals(2)
                .prefix("Max "),
        )
        .on_hover_text("Upper intensity ceiling for contrast stretch");

        for (label, cmap, tip) in [
            (
                "Gray",
                IntensityColormap::Grayscale,
                "Classic grayscale intensity ramp",
            ),
            (
                "Paint",
                IntensityColormap::Paint,
                "High-contrast road-marking ramp (0.20–0.72) with EDL off",
            ),
            (
                "Ironbow",
                IntensityColormap::Ironbow,
                "Perceptual indigo -> magenta -> orange -> white ramp",
            ),
        ] {
            let active = self.practitioner_fx.intensity_colormap == cmap;
            if ui
                .add(theme::pill_button(label, active))
                .on_hover_text(tip)
                .clicked()
            {
                self.practitioner_fx.intensity_colormap = cmap;
                if cmap == IntensityColormap::Paint {
                    self.intensity_range = [0.20, 0.72];
                    self.edl_enabled = false;
                }
            }
        }
        if ui
            .small_button("Reset")
            .on_hover_text("Reset intensity colormap, range 0.00–1.00, and restore EDL")
            .clicked()
        {
            self.practitioner_fx.intensity_colormap = IntensityColormap::Grayscale;
            self.intensity_range = [0.0, 1.0];
            self.edl_enabled = true;
        }
    }

    /// Top-strip practitioner presets: Orthographic (`O`), `Ground+Road` (`2, 11`), `No Noise` (`7, 18`), `SOR`.
    pub(crate) fn draw_practitioner_strip_pills(&mut self, ui: &mut egui::Ui) {
        self.practitioner_fx.sync_cloud(&self.cloud);
        if ui
            .add(theme::pill_button("Ortho", self.camera.orthographic))
            .on_hover_text("Toggle true Orthographic projection (O)")
            .clicked()
        {
            let on = self.camera.toggle_orthographic();
            self.status_msg = if on {
                "Orthographic projection ON (zero perspective tilt)".into()
            } else {
                "Perspective projection ON".into()
            };
        }
        if self.class_counts[2] > 0 || self.class_counts[11] > 0 {
            let active = self.class_mask == GROUND_ROAD_MASK;
            if ui
                .add(theme::pill_button("Ground+Road", active))
                .on_hover_text("1-click isolate ASPRS Ground (2) + Road (11)")
                .clicked()
            {
                self.class_mask = toggle_ground_road_mask(self.class_mask);
            }
        }
        if self.class_counts[7] > 0 || self.class_counts[18] > 0 {
            let hidden = are_noise_classes_hidden(self.class_mask);
            if ui
                .add(theme::pill_button("Hide Noise", hidden))
                .on_hover_text("1-click hide ASPRS Low/High Noise classes (7, 18)")
                .clicked()
            {
                self.class_mask = set_noise_classes_hidden(self.class_mask, !hidden);
            }
        }
        let sor_on = self.practitioner_fx.hide_sor_outliers;
        let sor_lbl = if sor_on {
            format!("SOR ({})", self.practitioner_fx.sor_outlier_count)
        } else {
            "SOR".to_string()
        };
        let sor_enabled = self.loading.is_none() && !self.cloud.points.is_empty();
        if ui
            .add_enabled(sor_enabled, theme::pill_button(sor_lbl, sor_on))
            .on_hover_text("Run & hide Statistical Outlier Removal (k-NN spray/multipath filter)")
            .clicked()
        {
            self.toggle_sor_filter();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;

    #[test]
    fn ground_road_and_noise_class_mask_helpers_roundtrip() {
        assert_eq!(toggle_ground_road_mask(u32::MAX), GROUND_ROAD_MASK);
        assert_eq!(toggle_ground_road_mask(GROUND_ROAD_MASK), u32::MAX);
        assert_eq!(toggle_ground_road_mask(1 << 2), GROUND_ROAD_MASK);

        let hidden = set_noise_classes_hidden(u32::MAX, true);
        assert!(are_noise_classes_hidden(hidden));
        assert_eq!(hidden & (1 << 7), 0);
        assert_eq!(hidden & (1 << 18), 0);
        assert_ne!(hidden & (1 << 2), 0);
        let restored = set_noise_classes_hidden(hidden, false);
        assert!(!are_noise_classes_hidden(restored));
        assert_eq!(restored, u32::MAX);
    }

    #[test]
    fn sor_toggle_caches_per_cloud_and_resets_on_cloud_replace() {
        let mut app = test_app(false);
        let orig_arc = Arc::clone(&app.cloud.points);
        drop(orig_arc); // ensure strong_count == 1 for Arc::make_mut zero-copy check
        let orig_ptr = Arc::as_ptr(&app.cloud.points);
        assert!(!app.practitioner_fx.hide_sor_outliers);
        assert!(app.set_sor_filter(true).is_ok());
        assert!(app.practitioner_fx.hide_sor_outliers);
        assert_eq!(
            Arc::as_ptr(&app.cloud.points),
            orig_ptr,
            "Arc::make_mut must mutate in place when strong_count == 1 (no full cloud clone)"
        );
        assert!(
            app.pending_gpu_upload.is_some(),
            "first SOR run must schedule GPU upload"
        );
        app.pending_gpu_upload = None;
        let first_key = app.practitioner_fx.sor_cloud_key;
        assert!(first_key.is_some());

        assert!(app.set_sor_filter(false).is_ok());
        assert!(!app.practitioner_fx.hide_sor_outliers);
        assert_eq!(app.practitioner_fx.sor_cloud_key, first_key);
        assert!(app.set_sor_filter(true).is_ok());
        assert!(
            app.pending_gpu_upload.is_none(),
            "cached SOR re-enable must not re-upload GPU buffer"
        );

        // Replacing cloud with a distinct monotonic id (even identical len) invalidates SOR cache.
        let prev_len = app.cloud.points.len();
        app.cloud = pcc_core::PointCloud::demo_corridor();
        assert_eq!(app.cloud.points.len(), prev_len);
        assert_ne!(Some(app.cloud.id), first_key);
        app.practitioner_fx.sync_cloud(&app.cloud);
        assert!(app.practitioner_fx.sor_cloud_key.is_none());
        assert_eq!(app.practitioner_fx.sor_outlier_count, 0);

        // Empty cloud guard: never schedules empty pending_gpu_upload.
        let mut empty_app = test_app(false);
        empty_app.cloud.points = Arc::new(Vec::new());
        empty_app.pending_gpu_upload = None;
        assert!(empty_app.set_sor_filter(true).is_err());
        assert!(empty_app.pending_gpu_upload.is_none());
        assert!(!empty_app.practitioner_fx.hide_sor_outliers);

        // Streaming load guard: never wipes streamed GPU chunks while loading.
        let (_tx, rx) = std::sync::mpsc::channel();
        let mut loading_app = test_app(true);
        loading_app.cloud.points = Arc::new(Vec::new());
        loading_app.pending_gpu_upload = None;
        loading_app.loading = Some(crate::loaders::InFlightLoad {
            started: std::time::Instant::now(),
            cancel: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            rx,
            expected_points: 5000,
            streamed_points: Vec::new(),
            preview_staging: Vec::new(),
            received_header: true,
            lens_picked: false,
            copc_node_count: None,
        });
        assert!(loading_app.set_sor_filter(true).is_err());
        assert!(loading_app.pending_gpu_upload.is_none());
        assert!(!loading_app.practitioner_fx.hide_sor_outliers);
        let rpc_err = loading_app
            .handle_control_rpc(
                serde_json::json!(99),
                "pcc.view",
                &serde_json::json!({"sor_filter": true}),
            )
            .unwrap();
        assert_eq!(rpc_err["error"]["code"], -32000);
    }
}
