use crate::{
    CloudBounds, CrsInfo, PccError, PointCloud, ReceiptTileInput, Result, DXF_FORMAT_LABEL,
};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QaStatus {
    Pending,
    Accepted,
    Rejected,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QaFlag {
    pub id: String,
    pub layer: String,
    pub reason: String,
    pub confidence: f32,
    /// Local coordinates relative to `PointCloud::origin_world`.
    pub pos_local: [f32; 3],
    /// Actual 3D vector geometry associated with this QA flag (in local coordinates),
    /// rendered in the 3D viewport and promoted to the solid layer when accepted.
    pub polyline_local: Vec<[f32; 3]>,
    pub status: QaStatus,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct QaQueue {
    pub flags: Vec<QaFlag>,
    pub active_index: usize,
}

impl QaQueue {
    pub fn demo_corridor_flags() -> Self {
        Self {
            flags: vec![
                QaFlag {
                    id: "QA-001".into(),
                    layer: "SUGGEST_MARKING".into(),
                    reason: "Occluded dashed centerline (gap 3.2m)".into(),
                    confidence: 0.68,
                    pos_local: [-12.0, 0.0, 0.14],
                    polyline_local: vec![[-13.6, 0.0, 0.14], [-10.4, 0.0, 0.14]],
                    status: QaStatus::Pending,
                },
                QaFlag {
                    id: "QA-002".into(),
                    layer: "POLE".into(),
                    reason: "Pole base partially shadowed by curb".into(),
                    confidence: 0.74,
                    pos_local: [10.0, 6.8, 1.5],
                    polyline_local: vec![[10.0, 6.8, 0.16], [10.0, 6.8, 7.2]],
                    status: QaStatus::Pending,
                },
                QaFlag {
                    id: "QA-003".into(),
                    layer: "SUGGEST_PAVEMENT_EDGE".into(),
                    reason: "Low-intensity weathered edge near foliage".into(),
                    confidence: 0.61,
                    pos_local: [22.0, 4.8, 0.12],
                    polyline_local: vec![[18.0, 4.8, 0.12], [26.0, 4.8, 0.12]],
                    status: QaStatus::Pending,
                },
            ],
            active_index: 0,
        }
    }

    /// Load low-confidence Glass-Box QA flags from North Idaho Labs `corridor.deliver`
    /// `qa_flags.json` (`"flagged": [{layer, kind, x, y, z, confidence, vertices?}]`),
    /// shifting full `f64` world coordinates into camera-local space relative to `origin_world`.
    pub fn from_corridor_qa_json(path: impl AsRef<Path>, origin_world: DVec3) -> Result<Self> {
        let raw = std::fs::read_to_string(path.as_ref())?;
        let doc: serde_json::Value = serde_json::from_str(&raw)?;
        let arr = doc
            .get("flagged")
            .and_then(|v| v.as_array())
            .ok_or_else(|| PccError::InvalidData("qa_flags.json missing 'flagged' array".into()))?;
        let mut flags = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            let layer = item
                .get("layer")
                .and_then(|v| v.as_str())
                .unwrap_or("UNKNOWN")
                .to_string();
            let kind = item
                .get("kind")
                .and_then(|v| v.as_str())
                .unwrap_or("feature");
            let x = item.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let y = item.get("y").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let z = item.get("z").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let conf = item
                .get("confidence")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.5) as f32;
            let verts = item.get("vertices").and_then(|v| v.as_u64());
            let reason = match verts {
                Some(n) => format!("Low-conf {} ({} verts, {:.0}%)", kind, n, conf * 100.0),
                None => format!("Low-conf {} ({:.0}%)", kind, conf * 100.0),
            };
            flags.push(QaFlag {
                id: format!("QA-{:03}", i + 1),
                layer,
                reason,
                confidence: conf,
                pos_local: [
                    (x - origin_world.x) as f32,
                    (y - origin_world.y) as f32,
                    (z - origin_world.z) as f32,
                ],
                polyline_local: Vec::new(),
                status: QaStatus::Pending,
            });
        }
        Ok(Self {
            flags,
            active_index: 0,
        })
    }

    pub fn active(&self) -> Option<&QaFlag> {
        self.flags.get(self.active_index)
    }

    pub fn set_active_status(&mut self, status: QaStatus) {
        if let Some(flag) = self.flags.get_mut(self.active_index) {
            flag.status = status;
        }
        self.next_pending();
    }

    pub fn next_flag(&mut self) {
        if !self.flags.is_empty() {
            self.active_index = (self.active_index + 1) % self.flags.len();
        }
    }

    pub fn next_pending(&mut self) {
        if self.flags.is_empty() {
            return;
        }
        let n = self.flags.len();
        for offset in 1..=n {
            let idx = (self.active_index + offset) % n;
            if self.flags[idx].status == QaStatus::Pending {
                self.active_index = idx;
                return;
            }
        }
    }

    pub fn counts(&self) -> (usize, usize, usize) {
        let mut pending = 0;
        let mut accepted = 0;
        let mut rejected = 0;
        for f in &self.flags {
            match f.status {
                QaStatus::Pending => pending += 1,
                QaStatus::Accepted => accepted += 1,
                QaStatus::Rejected => rejected += 1,
            }
        }
        (pending, accepted, rejected)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QaDecision {
    pub id: String,
    pub layer: String,
    pub confidence: f32,
    pub status: QaStatus,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportParameters {
    pub dxf_format: String,
    pub is_demo: bool,
    pub promote_suggest_layers: bool,
}

/// Cryptographic provenance receipt written alongside every exported CAD deliverable.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Receipt {
    pub tool: String,
    pub version: String,
    pub model_version: String,
    pub source_file: String,
    pub input_sha256: Option<String>,
    pub crs: CrsInfo,
    pub origin_world: [f64; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds: Option<CloudBounds>,
    pub parameters: ExportParameters,
    pub output_dxf: String,
    pub output_sha256: String,
    pub qa_pending: usize,
    pub qa_accepted: usize,
    pub qa_rejected: usize,
    pub qa_decisions: Vec<QaDecision>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub licensed_to: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub input_tiles: Vec<ReceiptTileInput>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub export_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exported_point_count: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub export_scope: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class_mask: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlay_source_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlay_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gcp_summary: Option<crate::GcpSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub registration: Option<crate::RegistrationProvenance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub merge_scale: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub merge_offset: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exact_grid_preserved: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_case_f32_error_m: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// Stream a file into SHA-256 without loading multi-GB point clouds into RAM.
pub fn sha256_file(path: &Path) -> Result<String> {
    let never = std::sync::atomic::AtomicBool::new(false);
    sha256_file_cancellable(path, &never)
}

/// Cancellable streaming SHA-256 so aborted loads exit immediately without reading multi-GB files.
pub fn sha256_file_cancellable(
    path: &Path,
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<String> {
    use std::io::Read;
    use std::sync::atomic::Ordering;
    let file = std::fs::File::open(path)?;
    let mut reader = std::io::BufReader::with_capacity(64 * 1024, file);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(crate::PccError::InvalidData("Hash cancelled".into()));
        }
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

impl Receipt {
    fn default_model_version(cloud: &PointCloud) -> &'static str {
        if cloud.is_demo {
            "demo-synthetic"
        } else {
            "manual-local"
        }
    }

    pub fn build_and_write(
        cloud: &PointCloud,
        output_dxf: &Path,
        qa: &QaQueue,
        receipt_path: &Path,
    ) -> Result<Self> {
        Self::build_and_write_with_gcp(cloud, output_dxf, qa, receipt_path, None)
    }

    pub fn build_and_write_with_model(
        cloud: &PointCloud,
        output_dxf: &Path,
        qa: &QaQueue,
        receipt_path: &Path,
        model_version: &str,
    ) -> Result<Self> {
        Self::build_and_write_with_model_and_license(
            cloud,
            output_dxf,
            qa,
            receipt_path,
            model_version,
            None,
            None,
        )
    }

    pub fn build_and_write_with_tiles(
        cloud: &PointCloud,
        output_dxf: &Path,
        qa: &QaQueue,
        receipt_path: &Path,
        input_tiles: &[ReceiptTileInput],
    ) -> Result<Self> {
        let model = if cloud.is_demo {
            "demo-synthetic"
        } else {
            "manual-local"
        };
        let receipt = Self::build_from_cloud_with_tiles(
            cloud,
            output_dxf,
            qa,
            model,
            None,
            None,
            input_tiles,
        )?;
        receipt.write_json_atomic(receipt_path)?;
        Ok(receipt)
    }

    pub(crate) fn build_from_cloud(
        cloud: &PointCloud,
        output_dxf: &Path,
        qa: &QaQueue,
        model_version: &str,
        licensed_to: Option<&str>,
        license_id: Option<&str>,
    ) -> Result<Self> {
        Self::build_from_cloud_with_tiles(
            cloud,
            output_dxf,
            qa,
            model_version,
            licensed_to,
            license_id,
            &[],
        )
    }

    pub fn build_and_write_with_gcp(
        cloud: &PointCloud,
        output_dxf: &Path,
        qa: &QaQueue,
        receipt_path: &Path,
        gcp_summary: Option<&crate::GcpSummary>,
    ) -> Result<Self> {
        let mut receipt = Self::build_from_cloud_with_tiles(
            cloud,
            output_dxf,
            qa,
            Self::default_model_version(cloud),
            None,
            None,
            &[],
        )?;
        receipt.gcp_summary = gcp_summary.cloned();
        receipt.write_json_atomic(receipt_path)?;
        Ok(receipt)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_from_cloud_with_tiles(
        cloud: &PointCloud,
        output_dxf: &Path,
        qa: &QaQueue,
        model_version: &str,
        licensed_to: Option<&str>,
        license_id: Option<&str>,
        input_tiles: &[ReceiptTileInput],
    ) -> Result<Self> {
        // For multi-tile composites, omit top-level input_sha256 so tile 0's hash
        // never masquerades as covering every tile; per-tile hashes live in input_tiles.
        let input_sha256 = if input_tiles.len() > 1 {
            None
        } else {
            cloud.input_sha256.clone()
        };
        let output_sha256 = sha256_file(output_dxf)?;
        let (qa_pending, qa_accepted, qa_rejected) = qa.counts();
        let qa_decisions = qa
            .flags
            .iter()
            .map(|f| QaDecision {
                id: f.id.clone(),
                layer: f.layer.clone(),
                confidence: f.confidence,
                status: f.status,
            })
            .collect();

        Ok(Self {
            tool: "PointCloudCraft".into(),
            version: env!("CARGO_PKG_VERSION").into(),
            model_version: model_version.to_string(),
            source_file: cloud
                .source_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| cloud.name.clone()),
            input_sha256,
            crs: cloud.crs.clone(),
            origin_world: cloud.origin_world.to_array(),
            bounds: Some(cloud.bounds.clone()),
            parameters: ExportParameters {
                dxf_format: DXF_FORMAT_LABEL.into(),
                is_demo: cloud.is_demo,
                promote_suggest_layers: true,
            },
            output_dxf: output_dxf.display().to_string(),
            output_sha256,
            qa_pending,
            qa_accepted,
            qa_rejected,
            qa_decisions,
            licensed_to: licensed_to.map(str::to_string),
            license_id: license_id.map(str::to_string),
            input_tiles: input_tiles.to_vec(),
            export_format: None,
            exported_point_count: None,
            export_scope: None,
            class_mask: None,
            overlay_source_file: None,
            overlay_sha256: None,
            gcp_summary: None,
            registration: cloud.registration.clone(),
            merge_scale: None,
            merge_offset: None,
            exact_grid_preserved: None,
            worst_case_f32_error_m: None,
            warnings: Vec::new(),
        })
    }

    pub(crate) fn write_json_atomic(&self, receipt_path: &Path) -> Result<()> {
        let json = serde_json::to_string_pretty(self)?;
        crate::write_bytes_atomic(receipt_path, json.as_bytes())
    }

    pub fn build_and_write_with_model_and_license(
        cloud: &PointCloud,
        output_dxf: &Path,
        qa: &QaQueue,
        receipt_path: &Path,
        model_version: &str,
        licensed_to: Option<&str>,
        license_id: Option<&str>,
    ) -> Result<Self> {
        let receipt = Self::build_from_cloud(
            cloud,
            output_dxf,
            qa,
            model_version,
            licensed_to,
            license_id,
        )?;
        receipt.write_json_atomic(receipt_path)?;
        Ok(receipt)
    }

    /// Parse and verify a `receipt.json` file has valid JSON and required provenance fields.
    pub fn verify_file(receipt_path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(receipt_path)?;
        let receipt: Self = serde_json::from_str(&raw)?;
        if receipt.model_version.trim().is_empty()
            || receipt.output_sha256.trim().is_empty()
            || receipt.crs.label.trim().is_empty()
        {
            return Err(PccError::InvalidData(
                "receipt.json is missing required provenance fields (model_version/output_sha256/crs)"
                    .into(),
            ));
        }
        Ok(receipt)
    }

    /// Verify a `receipt.json` file AND confirm its `output_sha256` matches `dxf_path` on disk.
    pub fn verify_file_for_dxf(receipt_path: &Path, dxf_path: &Path) -> Result<Self> {
        let receipt = Self::verify_file(receipt_path)?;
        let actual_sha = sha256_file(dxf_path)?;
        if !actual_sha.eq_ignore_ascii_case(receipt.output_sha256.trim()) {
            return Err(PccError::InvalidData(
                "DXF output SHA-256 does not match receipt.json".into(),
            ));
        }
        Ok(receipt)
    }

    /// Extract the `model` field from a server `nilabs-receipt/v1` JSON file, if present.
    pub fn peek_nilabs_v1_model(receipt_path: &Path) -> Option<String> {
        let raw = std::fs::read_to_string(receipt_path).ok()?;
        let val: serde_json::Value = serde_json::from_str(&raw).ok()?;
        if val.get("schema").and_then(|s| s.as_str()) != Some("nilabs-receipt/v1") {
            return None;
        }
        val.get("model")
            .and_then(|m| m.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qa_queue_transitions_and_receipt_hashes_input_and_output() {
        let mut q = QaQueue::demo_corridor_flags();
        assert_eq!(q.counts(), (3, 0, 0));
        q.set_active_status(QaStatus::Accepted);
        assert_eq!(q.counts(), (2, 1, 0));
        q.set_active_status(QaStatus::Rejected);
        assert_eq!(q.counts(), (1, 1, 1));

        let src = std::env::temp_dir().join("pcc_qa_input.laz");
        let dxf = std::env::temp_dir().join("pcc_qa_test.dxf");
        let rec = std::env::temp_dir().join("pcc_qa_test.receipt.json");
        std::fs::write(&src, b"synthetic-las-bytes").unwrap();
        std::fs::write(&dxf, "0\nEOF\n").unwrap();

        let mut cloud = PointCloud::demo_corridor();
        cloud.source_path = Some(src.clone());
        let load_time_hash = sha256_file(&src).unwrap();
        cloud.input_sha256 = Some(load_time_hash.clone());
        cloud.is_demo = false;

        // Overwrite the source file after load: receipt MUST still attest to the load-time hash.
        std::fs::write(&src, b"modified-after-load").unwrap();

        let receipt = Receipt::build_and_write(&cloud, &dxf, &q, &rec).unwrap();
        assert_eq!(receipt.input_sha256, Some(load_time_hash));
        assert_eq!(receipt.parameters.dxf_format, DXF_FORMAT_LABEL);
        assert!(!receipt.parameters.is_demo);
        assert!(receipt.parameters.promote_suggest_layers);
        assert_eq!(receipt.output_sha256.len(), 64);
        assert_eq!(receipt.qa_pending, 1);
        assert_eq!(receipt.qa_accepted, 1);
        assert_eq!(receipt.qa_rejected, 1);
        assert_eq!(receipt.qa_decisions.len(), 3);

        let _ = std::fs::remove_file(src);
        let _ = std::fs::remove_file(dxf);
        let _ = std::fs::remove_file(rec);
    }

    #[test]
    fn streaming_sha256_matches_known_digest_over_large_buffer() {
        let large = std::env::temp_dir().join("pcc_sha_stream_test.bin");
        // 192 KiB of 'a' (3x the 64 KiB read buffer)
        let payload = vec![b'a'; 192 * 1024];
        std::fs::write(&large, &payload).unwrap();

        let mut expected_hasher = Sha256::new();
        expected_hasher.update(&payload);
        let expected = hex::encode(expected_hasher.finalize());

        let got = sha256_file(&large).unwrap();
        assert_eq!(got, expected);
        let _ = std::fs::remove_file(&large);
    }

    #[test]
    fn receipt_records_input_tiles_and_is_backward_compatible() {
        let dxf = std::env::temp_dir().join("pcc_qa_tiles_test.dxf");
        let rec = std::env::temp_dir().join("pcc_qa_tiles_test.receipt.json");
        std::fs::write(&dxf, "0\nEOF\n").unwrap();
        let mut cloud = PointCloud::demo_corridor();
        cloud.input_sha256 = Some("aaa111".into());
        let qa = QaQueue::default();

        // Single-cloud receipt omits `input_tiles` and keeps top-level `input_sha256`.
        Receipt::build_and_write(&cloud, &dxf, &qa, &rec).unwrap();
        let raw_single = std::fs::read_to_string(&rec).unwrap();
        assert!(!raw_single.contains("input_tiles"));
        let parsed_old: Receipt = serde_json::from_str(&raw_single).unwrap();
        assert!(parsed_old.input_tiles.is_empty());
        assert_eq!(parsed_old.input_sha256.as_deref(), Some("aaa111"));

        // Multi-tile receipt records per-tile SHA-256 and clears top-level `input_sha256`.
        let tiles = vec![
            ReceiptTileInput {
                name: "tile_a.laz".into(),
                input_sha256: Some("aaa111".into()),
                point_count: 100,
            },
            ReceiptTileInput {
                name: "tile_b.laz".into(),
                input_sha256: Some("bbb222".into()),
                point_count: 250,
            },
        ];
        let written = Receipt::build_and_write_with_tiles(&cloud, &dxf, &qa, &rec, &tiles).unwrap();
        assert_eq!(written.input_sha256, None);
        assert_eq!(written.input_tiles, tiles);
        let verified = Receipt::verify_file_for_dxf(&rec, &dxf).unwrap();
        assert_eq!(verified.input_sha256, None);
        assert_eq!(verified.input_tiles, tiles);

        let _ = std::fs::remove_file(&dxf);
        let _ = std::fs::remove_file(&rec);
    }

    #[test]
    fn corridor_qa_json_loader_shifts_f64_world_coords_to_local_pins() {
        let p = std::env::temp_dir().join("pcc_corridor_qa_test.json");
        std::fs::write(
            &p,
            r#"{"flagged":[{"layer":"POLE","kind":"point","x":105.0,"y":210.0,"z":55.0,"confidence":0.24}]}"#,
        )
        .unwrap();
        let qa = QaQueue::from_corridor_qa_json(&p, DVec3::new(100.0, 200.0, 50.0)).unwrap();
        assert_eq!(qa.flags.len(), 1);
        assert_eq!(qa.flags[0].id, "QA-001");
        assert_eq!(qa.flags[0].layer, "POLE");
        assert_eq!(qa.flags[0].pos_local, [5.0, 10.0, 5.0]);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn receipt_gcp_summary_is_backward_compatible() {
        let legacy_json = r#"{
            "tool": "PointCloudCraft",
            "version": "0.6.0",
            "model_version": "demo-synthetic",
            "source_file": "demo",
            "input_sha256": null,
            "crs": { "label": "Local", "units": "m", "wkt": null },
            "origin_world": [0.0, 0.0, 0.0],
            "parameters": { "dxf_format": "R12", "is_demo": true, "promote_suggest_layers": true },
            "output_dxf": "out.dxf",
            "output_sha256": "abc123",
            "qa_pending": 0,
            "qa_accepted": 0,
            "qa_rejected": 0,
            "qa_decisions": []
        }"#;
        let parsed: Receipt = serde_json::from_str(legacy_json).unwrap();
        assert!(parsed.gcp_summary.is_none());
        let reencoded = serde_json::to_string(&parsed).unwrap();
        assert!(!reencoded.contains("gcp_summary"));

        let mut with_gcp = parsed;
        with_gcp.gcp_summary = Some(crate::GcpSummary {
            count: 2,
            matched: 2,
            mean_dz: 0.05,
            std_dz: 0.0,
            rmse_z: 0.05,
            nssda_95_z: 0.098,
            max_abs_dz: 0.05,
            tolerance: 0.05,
            within_tolerance: 2,
            class_mask: 1u32 << 2,
            search_radius: 0.5,
            source_file: Some("checkshots.csv".into()),
            source_sha256: Some("deadbeef".into()),
            coord_order: Some("auto".into()),
        });
        let gcp_json = serde_json::to_string(&with_gcp).unwrap();
        assert!(gcp_json.contains("gcp_summary"));
        assert!(gcp_json.contains("source_sha256"));
        assert!(gcp_json.contains("coord_order"));
        let roundtrip: Receipt = serde_json::from_str(&gcp_json).unwrap();
        assert_eq!(roundtrip.gcp_summary, with_gcp.gcp_summary);

        // Legacy gcp_summary JSON missing class_mask/search_radius/provenance still deserializes
        // with class_mask defaulting to u32::MAX (never 0 / all classes hidden).
        let legacy_summary_json = r#"{
            "count": 1, "matched": 1, "mean_dz": 0.0, "std_dz": 0.0,
            "rmse_z": 0.0, "nssda_95_z": 0.0, "max_abs_dz": 0.0,
            "tolerance": 0.05, "within_tolerance": 1
        }"#;
        let legacy_summary: crate::GcpSummary = serde_json::from_str(legacy_summary_json).unwrap();
        assert_eq!(legacy_summary.class_mask, u32::MAX);
        assert_eq!(legacy_summary.search_radius, 0.0);
        assert!(legacy_summary.source_file.is_none());
        assert!(legacy_summary.source_sha256.is_none());
        assert!(legacy_summary.coord_order.is_none());
        let legacy_reencoded = serde_json::to_string(&legacy_summary).unwrap();
        assert!(!legacy_reencoded.contains("source_file"));
        assert!(!legacy_reencoded.contains("source_sha256"));
        assert!(!legacy_reencoded.contains("coord_order"));
    }
}
