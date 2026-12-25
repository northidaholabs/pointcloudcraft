use crate::nilabs::{ExtractionArtifacts, NarrowAiWorkflow};
use crate::{PccError, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const INVENTORY_VERSION: u32 = 1;
pub const MAX_INVENTORY_ENTRIES: usize = 500;
pub const MAX_INVENTORY_BYTES: u64 = 16 * 1024 * 1024;
const MAX_RECEIPT_PEEK_BYTES: u64 = 4 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcessedRunRecord {
    pub timestamp_unix: u64,
    pub workflow: String,
    pub workflow_label: String,
    pub is_local: bool,
    pub job_id: String,
    pub cloud_path: PathBuf,
    pub input_sha256: Option<String>,
    pub dxf_path: Option<PathBuf>,
    pub qa_json_path: Option<PathBuf>,
    pub asprs_grid_path: Option<PathBuf>,
    pub receipt_path: Option<PathBuf>,
    pub summary: String,
}

impl ProcessedRunRecord {
    pub fn has_existing_artifact(&self) -> bool {
        self.dxf_path.as_ref().is_some_and(|p| p.is_file())
            || self.qa_json_path.as_ref().is_some_and(|p| p.is_file())
            || self.asprs_grid_path.as_ref().is_some_and(|p| p.is_file())
    }

    pub fn to_extraction_artifacts(&self) -> ExtractionArtifacts {
        self.to_extraction_artifacts_for_cloud(&self.cloud_path)
    }

    pub fn to_extraction_artifacts_for_cloud(&self, cloud_path: &Path) -> ExtractionArtifacts {
        let workflow =
            NarrowAiWorkflow::from_str_loose(&self.workflow).unwrap_or(NarrowAiWorkflow::Corridor);
        let label = if self.workflow_label.trim().is_empty() {
            workflow.display_name().to_string()
        } else {
            self.workflow_label.clone()
        };
        ExtractionArtifacts {
            job_id: "local-reload".to_string(),
            workflow,
            is_local: self.is_local,
            endpoint: String::new(),
            source_path: cloud_path.to_path_buf(),
            dxf_path: self.dxf_path.clone().filter(|p| p.is_file()),
            qa_json_path: self.qa_json_path.clone().filter(|p| p.is_file()),
            receipt_path: self.receipt_path.clone().filter(|p| p.is_file()),
            asprs_grid_path: self.asprs_grid_path.clone().filter(|p| p.is_file()),
            gpkg_path: None,
            csv_path: None,
            message: format!("Loaded prior {} results", label),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcessedInventory {
    pub version: u32,
    pub runs: Vec<ProcessedRunRecord>,
}

impl Default for ProcessedInventory {
    fn default() -> Self {
        Self {
            version: INVENTORY_VERSION,
            runs: Vec::new(),
        }
    }
}

/// Resolve the default local inventory path:
/// - Honors `PCC_INVENTORY_PATH` if set and non-empty
/// - On Windows: `%LOCALAPPDATA%/pointcloudcraft/inventory.json`
/// - On macOS: `~/Library/Application Support/pointcloudcraft/inventory.json`
/// - On Linux/Unix: `$XDG_DATA_HOME/pointcloudcraft/inventory.json` or `$HOME/.local/share/pointcloudcraft/inventory.json`
pub fn default_inventory_path() -> Result<PathBuf> {
    if let Ok(override_path) = std::env::var("PCC_INVENTORY_PATH") {
        let trimmed = override_path.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed));
        }
    }

    #[cfg(target_os = "windows")]
    {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
            let trimmed = local_app_data.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed)
                    .join("pointcloudcraft")
                    .join("inventory.json"));
            }
        }
        Err(PccError::InvalidData(
            "LOCALAPPDATA environment variable is not set".into(),
        ))
    }

    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed)
                    .join("Library")
                    .join("Application Support")
                    .join("pointcloudcraft")
                    .join("inventory.json"));
            }
        }
        Err(PccError::InvalidData(
            "HOME environment variable is not set".into(),
        ))
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            let trimmed = xdg.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed)
                    .join("pointcloudcraft")
                    .join("inventory.json"));
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed)
                    .join(".local")
                    .join("share")
                    .join("pointcloudcraft")
                    .join("inventory.json"));
            }
        }
        Err(PccError::InvalidData(
            "Neither XDG_DATA_HOME nor HOME environment variable is set".into(),
        ))
    }
}

fn ensure_not_symlink(path: &Path) -> Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(PccError::InvalidData(format!(
                    "Refusing to access symlinked inventory path: {}",
                    path.display()
                )));
            }
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(PccError::Io(e)),
    }
}

impl ProcessedInventory {
    pub fn load(path: &Path) -> Result<Self> {
        let meta = match std::fs::symlink_metadata(path) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(PccError::Io(e)),
        };
        if meta.file_type().is_symlink() {
            return Err(PccError::InvalidData(format!(
                "Refusing to read symlinked inventory file: {}",
                path.display()
            )));
        }
        if meta.len() > MAX_INVENTORY_BYTES {
            return Err(PccError::InvalidData(format!(
                "Inventory file exceeds maximum size limit ({} MiB)",
                MAX_INVENTORY_BYTES / (1024 * 1024)
            )));
        }
        let file = std::fs::File::open(path)?;
        let mut buf = Vec::new();
        file.take(MAX_INVENTORY_BYTES + 1).read_to_end(&mut buf)?;
        if buf.len() as u64 > MAX_INVENTORY_BYTES {
            return Err(PccError::InvalidData(format!(
                "Inventory file exceeds maximum size limit ({} MiB)",
                MAX_INVENTORY_BYTES / (1024 * 1024)
            )));
        }
        let inv: ProcessedInventory = serde_json::from_slice(&buf)?;
        Ok(inv)
    }

    pub fn record_and_save(path: &Path, rec: ProcessedRunRecord) -> Result<()> {
        ensure_not_symlink(path)?;
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let mut inv = match Self::load(path) {
            Ok(existing) => existing,
            Err(PccError::Json(_)) => {
                // Re-verify non-symlink before quarantining so a symlink is never renamed.
                ensure_not_symlink(path)?;
                if path.exists() {
                    let file_name = path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("inventory.json");
                    let ts = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    let mut corrupt_path =
                        path.with_file_name(format!("{}.corrupt.{}", file_name, ts));
                    if corrupt_path.exists() {
                        corrupt_path =
                            path.with_file_name(format!("{}.corrupt.{}", file_name, nanos));
                    }
                    std::fs::rename(path, &corrupt_path)?;
                }
                Self::default()
            }
            Err(other) => return Err(other),
        };
        inv.version = INVENTORY_VERSION;
        inv.runs
            .retain(|r| !(r.cloud_path == rec.cloud_path && r.workflow == rec.workflow));
        inv.runs.insert(0, rec);
        inv.runs.truncate(MAX_INVENTORY_ENTRIES);

        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent)?;

        let payload = serde_json::to_vec_pretty(&inv)?;
        let tmp_name = format!(".inventory.{}.{}.tmp", std::process::id(), nanos);
        let tmp_path = parent.join(tmp_name);

        let write_res = (|| -> Result<()> {
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)?;
            file.write_all(&payload)?;
            let _ = file.sync_all();
            drop(file);
            ensure_not_symlink(path)?;
            std::fs::rename(&tmp_path, path)?;
            Ok(())
        })();

        if write_res.is_err() {
            let _ = std::fs::remove_file(&tmp_path);
        }
        write_res
    }

    pub fn find_for_cloud(
        &self,
        cloud_path: &Path,
        input_sha256: Option<&str>,
    ) -> Option<&ProcessedRunRecord> {
        let has_dxf = |r: &&ProcessedRunRecord| r.dxf_path.as_ref().is_some_and(|p| p.is_file());
        let expected_sha = input_sha256.map(str::trim).filter(|s| !s.is_empty());

        if let Some(sha) = expected_sha {
            // Require exact (case-insensitive) SHA-256 match; never fall back to unhashed records.
            return self.runs.iter().find(|r| {
                has_dxf(r)
                    && r.input_sha256
                        .as_deref()
                        .is_some_and(|s| s.eq_ignore_ascii_case(sha))
            });
        }

        // When cloud input_sha256 is absent, only match records that are also unhashed (fail closed).
        self.runs.iter().find(|r| {
            has_dxf(r)
                && r.cloud_path == cloud_path
                && r.input_sha256
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .is_none()
        })
    }
}

/// Returns true if `expected` contains a non-empty SHA-256 string and either `actual` is absent
/// (fail closed) or differs from `expected` (case-insensitively).
pub fn input_sha256_mismatches(expected: Option<&str>, actual: Option<&str>) -> bool {
    match (
        expected.map(str::trim).filter(|s| !s.is_empty()),
        actual.map(str::trim).filter(|s| !s.is_empty()),
    ) {
        (Some(exp), Some(act)) => !exp.eq_ignore_ascii_case(act),
        (Some(_), None) => true,
        (None, _) => false,
    }
}

fn read_receipt_json(path: &Path) -> Option<Value> {
    let meta = std::fs::symlink_metadata(path).ok()?;
    if meta.file_type().is_symlink() || meta.len() > MAX_RECEIPT_PEEK_BYTES {
        return None;
    }
    let file = std::fs::File::open(path).ok()?;
    let mut buf = Vec::new();
    file.take(MAX_RECEIPT_PEEK_BYTES + 1)
        .read_to_end(&mut buf)
        .ok()?;
    if buf.len() as u64 > MAX_RECEIPT_PEEK_BYTES {
        return None;
    }
    serde_json::from_slice(&buf).ok()
}

/// Discover prior AI extraction artifacts for an opened cloud, checking the local inventory
/// first and then sibling files (`<stem>.dxf`, `<stem>-qa.json`, `<stem>-asprs-grid.bin`,
/// `<stem>.receipt.json`). Refuses stale sibling results when an inventory record or per-tile
/// receipt's `input_sha256` disagrees with the opened cloud's `input_sha256`.
pub fn discover_sibling_artifacts(
    cloud_path: &Path,
    input_sha256: Option<&str>,
    inventory: Option<&ProcessedInventory>,
) -> Option<ExtractionArtifacts> {
    if let Some(inv) = inventory {
        if let Some(rec) = inv.find_for_cloud(cloud_path, input_sha256) {
            if rec.dxf_path.as_ref().is_some_and(|p| p.is_file()) {
                return Some(rec.to_extraction_artifacts_for_cloud(cloud_path));
            }
        }
        // Never fall through to unverified sibling lookup when the inventory knows this cloud
        // path had a different (or SHA-bound vs unhashed) input_sha256.
        if inv.runs.iter().any(|r| {
            r.cloud_path == cloud_path
                && input_sha256_mismatches(r.input_sha256.as_deref(), input_sha256)
        }) {
            return None;
        }
    }

    let dir = cloud_path.parent()?;
    let stem = cloud_path.file_stem()?.to_str()?;
    let dxf_path = dir.join(format!("{}.dxf", stem));
    if !dxf_path.is_file() {
        return None;
    }

    let qa_candidate = dir.join(format!("{}-qa.json", stem));
    let qa_json_path = qa_candidate.is_file().then_some(qa_candidate);

    let asprs_candidate = dir.join(format!("{}-asprs-grid.bin", stem));
    let asprs_grid_path = asprs_candidate.is_file().then_some(asprs_candidate);

    let stem_receipt = dir.join(format!("{}.receipt.json", stem));
    let receipt_path = stem_receipt.is_file().then_some(stem_receipt);

    let mut workflow = NarrowAiWorkflow::Corridor;
    if let Some(rp) = &receipt_path {
        if let Some(val) = read_receipt_json(rp) {
            let found_sha = val.get("input_sha256").and_then(|v| v.as_str());
            if input_sha256_mismatches(found_sha, input_sha256) {
                return None;
            }
            let model_hint = val
                .get("model_version")
                .or_else(|| val.get("model"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if model_hint.to_ascii_lowercase().contains("canopy") {
                workflow = NarrowAiWorkflow::Canopy;
            }
        }
    }

    Some(ExtractionArtifacts {
        job_id: "local-reload".to_string(),
        workflow,
        is_local: true,
        endpoint: String::new(),
        source_path: cloud_path.to_path_buf(),
        dxf_path: Some(dxf_path),
        qa_json_path,
        receipt_path,
        asprs_grid_path,
        gpkg_path: None,
        csv_path: None,
        message: format!("Loaded prior {} results", workflow.display_name()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_test_dir(tag: &str) -> PathBuf {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "pcc_inv_test_{}_{}_{}",
            tag,
            std::process::id(),
            id
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn sample_record(
        cloud_path: PathBuf,
        dxf_path: PathBuf,
        workflow: &str,
        ts: u64,
    ) -> ProcessedRunRecord {
        ProcessedRunRecord {
            timestamp_unix: ts,
            workflow: workflow.to_string(),
            workflow_label: if workflow == "canopy" {
                "Canopy & Tree AI".to_string()
            } else {
                "Roadway Extraction AI".to_string()
            },
            is_local: true,
            job_id: format!("job_{}", ts),
            cloud_path,
            input_sha256: Some("abc123def456".to_string()),
            dxf_path: Some(dxf_path),
            qa_json_path: None,
            asprs_grid_path: None,
            receipt_path: None,
            summary: format!("Run {}", ts),
        }
    }

    #[test]
    fn save_and_load_roundtrip_and_missing_returns_empty() {
        let dir = temp_test_dir("roundtrip");
        let inv_path = dir.join("nested").join("inventory.json");

        // Missing file loads as empty v1 inventory.
        let empty = ProcessedInventory::load(&inv_path).unwrap();
        assert_eq!(empty.version, INVENTORY_VERSION);
        assert!(empty.runs.is_empty());

        let cloud = dir.join("corridor.laz");
        let dxf = dir.join("corridor.dxf");
        std::fs::write(&dxf, "0\nEOF\n").unwrap();

        let rec = sample_record(cloud.clone(), dxf.clone(), "corridor", 1_700_000_001);
        ProcessedInventory::record_and_save(&inv_path, rec.clone()).unwrap();

        let loaded = ProcessedInventory::load(&inv_path).unwrap();
        assert_eq!(loaded.version, INVENTORY_VERSION);
        assert_eq!(loaded.runs.len(), 1);
        assert_eq!(loaded.runs[0], rec);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deduplicates_by_cloud_and_workflow_newest_first() {
        let dir = temp_test_dir("dedup");
        let inv_path = dir.join("inventory.json");
        let cloud_a = dir.join("a.laz");
        let cloud_b = dir.join("b.laz");
        let dxf_a = dir.join("a.dxf");
        let dxf_b = dir.join("b.dxf");
        std::fs::write(&dxf_a, "dxf").unwrap();
        std::fs::write(&dxf_b, "dxf").unwrap();

        ProcessedInventory::record_and_save(
            &inv_path,
            sample_record(cloud_a.clone(), dxf_a.clone(), "corridor", 100),
        )
        .unwrap();
        ProcessedInventory::record_and_save(
            &inv_path,
            sample_record(cloud_a.clone(), dxf_a.clone(), "canopy", 200),
        )
        .unwrap();
        ProcessedInventory::record_and_save(
            &inv_path,
            sample_record(cloud_b.clone(), dxf_b.clone(), "corridor", 300),
        )
        .unwrap();
        // Re-running (cloud_a, corridor) replaces ts=100 and moves it to index 0.
        ProcessedInventory::record_and_save(
            &inv_path,
            sample_record(cloud_a.clone(), dxf_a.clone(), "corridor", 400),
        )
        .unwrap();

        let loaded = ProcessedInventory::load(&inv_path).unwrap();
        assert_eq!(loaded.runs.len(), 3);
        assert_eq!(loaded.runs[0].timestamp_unix, 400);
        assert_eq!(loaded.runs[0].cloud_path, cloud_a);
        assert_eq!(loaded.runs[0].workflow, "corridor");
        assert_eq!(loaded.runs[1].timestamp_unix, 300);
        assert_eq!(loaded.runs[1].cloud_path, cloud_b);
        assert_eq!(loaded.runs[2].timestamp_unix, 200);
        assert_eq!(loaded.runs[2].workflow, "canopy");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn discover_sibling_artifacts_matches_sha_and_refuses_mismatch() {
        let dir = temp_test_dir("sibling");
        let cloud = dir.join("highway_01.laz");
        let dxf = dir.join("highway_01.dxf");
        let qa = dir.join("highway_01-qa.json");
        let asprs = dir.join("highway_01-asprs-grid.bin");
        let receipt = dir.join("highway_01.receipt.json");

        std::fs::write(&cloud, b"laz").unwrap();
        std::fs::write(&dxf, b"dxf").unwrap();
        std::fs::write(&qa, b"{}").unwrap();
        std::fs::write(&asprs, b"PCCASPR1").unwrap();
        std::fs::write(
            &receipt,
            r#"{"input_sha256":"DEADbeef0123","model_version":"nilabs-corridor"}"#,
        )
        .unwrap();

        // Case-insensitive matching SHA-256 succeeds and discovers all siblings.
        let hit = discover_sibling_artifacts(&cloud, Some("deadbeef0123"), None).unwrap();
        assert_eq!(hit.job_id, "local-reload");
        assert_eq!(hit.source_path, cloud);
        assert_eq!(hit.dxf_path.as_deref(), Some(dxf.as_path()));
        assert_eq!(hit.qa_json_path.as_deref(), Some(qa.as_path()));
        assert_eq!(hit.asprs_grid_path.as_deref(), Some(asprs.as_path()));
        assert_eq!(hit.receipt_path.as_deref(), Some(receipt.as_path()));

        // Mismatched SHA-256 MUST return None (never attach stale results from a different scan).
        let miss = discover_sibling_artifacts(&cloud, Some("999999999999"), None);
        assert!(miss.is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn load_and_save_refuse_symlinks() {
        use std::os::unix::fs::symlink;

        let dir = temp_test_dir("symlink");
        let target = dir.join("real_inventory.json");
        std::fs::write(&target, r#"{"version":1,"runs":[]}"#).unwrap();
        let link = dir.join("inventory.json");
        symlink(&target, &link).unwrap();

        let load_err = ProcessedInventory::load(&link).unwrap_err();
        assert!(load_err.to_string().contains("symlink"));

        let rec = sample_record(dir.join("c.laz"), dir.join("c.dxf"), "corridor", 1);
        let save_err = ProcessedInventory::record_and_save(&link, rec).unwrap_err();
        assert!(save_err.to_string().contains("symlink"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn record_and_save_recovers_from_corrupt_inventory() {
        let dir = temp_test_dir("corrupt");
        let inv_path = dir.join("inventory.json");
        std::fs::write(&inv_path, "{garbage").unwrap();

        let cloud = dir.join("scan.laz");
        let dxf = dir.join("scan.dxf");
        std::fs::write(&dxf, "0\nEOF\n").unwrap();
        let rec = sample_record(cloud, dxf, "corridor", 1_700_000_555);

        ProcessedInventory::record_and_save(&inv_path, rec.clone()).unwrap();

        let loaded = ProcessedInventory::load(&inv_path).unwrap();
        assert_eq!(loaded.runs.len(), 1);
        assert_eq!(loaded.runs[0], rec);

        let has_corrupt_backup = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .any(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with("inventory.json.corrupt.")
            });
        assert!(
            has_corrupt_backup,
            "corrupt inventory should be quarantined to inventory.json.corrupt.*"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn find_for_cloud_skips_newer_qa_only_record_for_older_valid_dxf() {
        let dir = temp_test_dir("qa_only_shadow");
        let cloud = dir.join("corridor.laz");
        let dxf = dir.join("corridor.dxf");
        let qa = dir.join("corridor-qa.json");
        std::fs::write(&cloud, b"laz").unwrap();
        std::fs::write(&dxf, b"0\nEOF\n").unwrap();
        std::fs::write(&qa, b"{}").unwrap();

        let qa_only_newer = ProcessedRunRecord {
            timestamp_unix: 200,
            workflow: "canopy".to_string(),
            workflow_label: "Canopy & Tree AI".to_string(),
            is_local: true,
            job_id: "job_qa_only".to_string(),
            cloud_path: cloud.clone(),
            input_sha256: Some("abc123def456".to_string()),
            dxf_path: None,
            qa_json_path: Some(qa),
            asprs_grid_path: None,
            receipt_path: None,
            summary: "QA only".to_string(),
        };
        let dxf_older = sample_record(cloud.clone(), dxf, "corridor", 100);

        let inv = ProcessedInventory {
            version: INVENTORY_VERSION,
            runs: vec![qa_only_newer, dxf_older.clone()],
        };

        let found = inv
            .find_for_cloud(&cloud, Some("abc123def456"))
            .expect("should return older record with valid DXF");
        assert_eq!(found.job_id, dxf_older.job_id);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn discover_returns_none_when_inventory_sha_conflicts_and_sibling_has_no_receipt_sha() {
        let dir = temp_test_dir("inv_sha_no_fallthrough");
        let cloud = dir.join("tile_01.laz");
        let dxf = dir.join("tile_01.dxf");
        std::fs::write(&cloud, b"new-laz-bytes").unwrap();
        std::fs::write(&dxf, b"0\nEOF\n").unwrap();

        let rec = sample_record(cloud.clone(), dxf, "corridor", 100);
        // rec.input_sha256 is Some("abc123def456"); opened cloud has a different SHA.
        let inv = ProcessedInventory {
            version: INVENTORY_VERSION,
            runs: vec![rec],
        };

        let found = discover_sibling_artifacts(&cloud, Some("999999999999"), Some(&inv));
        assert!(
            found.is_none(),
            "must not fall through to unverified sibling DXF when inventory SHA conflicts"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn record_and_save_does_not_quarantine_on_io_error() {
        let dir = temp_test_dir("no_quarantine_io");
        // Passing a directory path causes File::open/read_to_end in load() to return PccError::Io.
        let inv_dir_as_file = dir.join("inventory_dir");
        std::fs::create_dir_all(&inv_dir_as_file).unwrap();

        let rec = sample_record(dir.join("c.laz"), dir.join("c.dxf"), "corridor", 1);
        let err = ProcessedInventory::record_and_save(&inv_dir_as_file, rec).unwrap_err();
        assert!(
            matches!(err, PccError::Io(_)),
            "expected Io error, got: {err}"
        );

        assert!(
            inv_dir_as_file.is_dir(),
            "directory should remain untouched"
        );
        let has_corrupt = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .any(|e| e.file_name().to_string_lossy().contains(".corrupt."));
        assert!(
            !has_corrupt,
            "must not create .corrupt.* backup on non-JSON errors"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dir_receipt_from_other_tile_does_not_refuse_or_retype_siblings() {
        let dir = temp_test_dir("dir_receipt_isolation");
        let tile_a = dir.join("tile_a.laz");
        let tile_a_dxf = dir.join("tile_a.dxf");
        let shared_dir_receipt = dir.join("receipt.json");
        std::fs::write(&tile_a, b"laz-a").unwrap();
        std::fs::write(&tile_a_dxf, b"0\nEOF\n").unwrap();
        // Unrelated directory-level receipt from tile B with a different SHA and canopy model.
        std::fs::write(
            &shared_dir_receipt,
            r#"{"input_sha256":"bbbbbbbbbbbb","model":"nilabs-canopy"}"#,
        )
        .unwrap();

        let hit = discover_sibling_artifacts(&tile_a, Some("aaaaaaaaaaaa"), None)
            .expect("tile_a should not be refused by shared directory receipt.json");
        assert_eq!(hit.workflow, NarrowAiWorkflow::Corridor);
        assert_eq!(hit.dxf_path.as_deref(), Some(tile_a_dxf.as_path()));
        assert!(hit.receipt_path.is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn find_for_cloud_rejects_unhashed_record_when_cloud_hashed() {
        let dir = temp_test_dir("unhashed_vs_hashed");
        let cloud = dir.join("corridor.laz");
        let dxf = dir.join("corridor.dxf");
        std::fs::write(&cloud, b"laz").unwrap();
        std::fs::write(&dxf, b"0\nEOF\n").unwrap();

        let mut unhashed = sample_record(cloud.clone(), dxf, "corridor", 100);
        unhashed.input_sha256 = None;

        let inv = ProcessedInventory {
            version: INVENTORY_VERSION,
            runs: vec![unhashed],
        };

        assert!(
            inv.find_for_cloud(&cloud, Some("deadbeef0123")).is_none(),
            "must reject unhashed inventory record when opened cloud has input_sha256"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
