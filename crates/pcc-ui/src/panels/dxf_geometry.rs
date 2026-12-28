use crate::workspace::QaStatusFilter;
use crate::PccApp;
use pcc_core::{
    feature_id_for_point, feature_id_for_polyline, DxfDocument, DxfPoint3d, DxfPolyline3d,
    FeatureReviewStatus, QaStatus,
};

impl PccApp {
    /// Early-exit check whether any DXF polyline or point is currently visible,
    /// avoiding per-frame cloning inside HUD rendering.
    pub(crate) fn has_visible_dxf_geometry(&self) -> bool {
        let show_rejected = self.qa_status_filter == QaStatusFilter::Rejected;
        let keep_id = |id: &str, default_status: FeatureReviewStatus| -> bool {
            let st = self
                .feature_reviews
                .get(id)
                .copied()
                .unwrap_or(default_status);
            st != FeatureReviewStatus::Rejected || show_rejected
        };

        if let Some(ov) = &self.overlay_dxf {
            if ov.polylines.iter().any(|pl| {
                !self.overlay_hidden_layers.contains(&pl.layer)
                    && keep_id(
                        &feature_id_for_polyline(&pl.layer, &pl.vertices),
                        FeatureReviewStatus::Unreviewed,
                    )
            }) || ov.points.iter().any(|pt| {
                !self.overlay_hidden_layers.contains(&pt.layer)
                    && keep_id(
                        &feature_id_for_point(&pt.layer, pt.pos),
                        FeatureReviewStatus::Unreviewed,
                    )
            }) {
                return true;
            }
        }

        if self.drafted_polylines.iter().any(|pl| {
            !self.overlay_hidden_layers.contains(&pl.layer)
                && keep_id(
                    &feature_id_for_polyline(&pl.layer, &pl.vertices),
                    FeatureReviewStatus::Verified,
                )
        }) || self.added_points.iter().any(|pt| {
            !self.overlay_hidden_layers.contains(&pt.layer)
                && keep_id(
                    &feature_id_for_point(&pt.layer, pt.pos),
                    FeatureReviewStatus::Verified,
                )
        }) {
            return true;
        }

        if self.qa_queue.flags.iter().any(|flag| {
            if flag.polyline_local.len() < 2 {
                return false;
            }
            if flag.status == QaStatus::Accepted {
                let target_layer = flag.layer.strip_prefix("SUGGEST_").unwrap_or(&flag.layer);
                !self.overlay_hidden_layers.contains(target_layer)
            } else {
                !self.overlay_hidden_layers.contains(&flag.layer)
                    && (flag.status != QaStatus::Rejected || show_rejected)
            }
        }) {
            return true;
        }

        if let Ok(doc) = DxfDocument::demo_baseline(&self.cloud) {
            if doc
                .polylines
                .iter()
                .any(|pl| !self.overlay_hidden_layers.contains(&pl.layer))
                || doc
                    .points
                    .iter()
                    .any(|pt| !self.overlay_hidden_layers.contains(&pt.layer))
            {
                return true;
            }
        }

        false
    }

    /// Collect all currently visible DXF polylines and points (overlay, drafted, human-added,
    /// and built-in cloud/QA polylines) matching `build_scene_lines` visibility filters.
    pub(crate) fn visible_dxf_geometry(&self) -> (Vec<DxfPolyline3d>, Vec<DxfPoint3d>) {
        let show_rejected = self.qa_status_filter == QaStatusFilter::Rejected;
        let keep_id = |id: &str, default_status: FeatureReviewStatus| -> bool {
            let st = self
                .feature_reviews
                .get(id)
                .copied()
                .unwrap_or(default_status);
            st != FeatureReviewStatus::Rejected || show_rejected
        };
        let mut polylines = Vec::new();
        let mut points = Vec::new();

        if let Some(ov) = &self.overlay_dxf {
            for pl in &ov.polylines {
                if !self.overlay_hidden_layers.contains(&pl.layer)
                    && keep_id(
                        &feature_id_for_polyline(&pl.layer, &pl.vertices),
                        FeatureReviewStatus::Unreviewed,
                    )
                {
                    polylines.push(pl.clone());
                }
            }
            for pt in &ov.points {
                if !self.overlay_hidden_layers.contains(&pt.layer)
                    && keep_id(
                        &feature_id_for_point(&pt.layer, pt.pos),
                        FeatureReviewStatus::Unreviewed,
                    )
                {
                    points.push(pt.clone());
                }
            }
        }

        for pl in &self.drafted_polylines {
            if !self.overlay_hidden_layers.contains(&pl.layer)
                && keep_id(
                    &feature_id_for_polyline(&pl.layer, &pl.vertices),
                    FeatureReviewStatus::Verified,
                )
            {
                polylines.push(pl.clone());
            }
        }
        for pt in &self.added_points {
            if !self.overlay_hidden_layers.contains(&pt.layer)
                && keep_id(
                    &feature_id_for_point(&pt.layer, pt.pos),
                    FeatureReviewStatus::Verified,
                )
            {
                points.push(pt.clone());
            }
        }

        if let Ok(doc) = DxfDocument::from_cloud_and_qa(&self.cloud, &self.qa_queue) {
            for pl in doc.polylines {
                if !self.overlay_hidden_layers.contains(&pl.layer) {
                    polylines.push(pl);
                }
            }
            for pt in doc.points {
                if !self.overlay_hidden_layers.contains(&pt.layer) {
                    points.push(pt);
                }
            }
        }

        let o = self.cloud.origin_world;
        for flag in &self.qa_queue.flags {
            if flag.polyline_local.len() < 2
                || flag.status == QaStatus::Accepted
                || self.overlay_hidden_layers.contains(&flag.layer)
                || (flag.status == QaStatus::Rejected && !show_rejected)
            {
                continue;
            }
            polylines.push(DxfPolyline3d {
                layer: flag.layer.clone(),
                vertices: flag
                    .polyline_local
                    .iter()
                    .map(|v| [o.x + v[0] as f64, o.y + v[1] as f64, o.z + v[2] as f64])
                    .collect(),
                closed: false,
            });
        }

        (polylines, points)
    }
}
