//! Native ONNX Runtime (`ort`) 1-click corridor extraction engine (zero Docker, zero Python).
//!
//! Discovers and SHA-256-verifies a local model bundle (`model-manifest.json`,
//! `corridor-ground.onnx`, `corridor-vert.onnx`), runs batched 256x256 BEV tile inference
//! with live progress and cancellation, and outputs R12 3D DXF, ASPRS classification grid,
//! Glass-Box `qa_flags.json`, and SHA-256 `receipt.json`.

use crate::bev::{
    build_bev_scene_from_cloud, build_bev_scene_from_las_path_scaled, build_channels, build_tiles,
    meters_per_linear_unit, TILE,
};
use crate::native_vectorize::{vectorize_bev_outputs, NativeVectorSummary, NUM_PROBS};
use crate::nilabs::{ExtractionArtifacts, ExtractionProgress, NarrowAiWorkflow};
use crate::qa::sha256_file;
use crate::{PccError, PointCloud, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

pub const MANIFEST_FILENAME: &str = "model-manifest.json";
pub const DEFAULT_GROUND_ONNX: &str = "corridor-ground.onnx";
pub const DEFAULT_VERT_ONNX: &str = "corridor-vert.onnx";
const INFER_BATCH_SIZE: usize = 4;

/// Per-model file entry inside `model-manifest.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnnxModelEntry {
    pub file: String,
    pub sha256: String,
    #[serde(default)]
    pub in_channels: Option<usize>,
    #[serde(default)]
    pub out_channels: Option<usize>,
}

/// Parsed `model-manifest.json` describing a native ONNX corridor bundle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelManifest {
    #[serde(default)]
    pub schema: String,
    #[serde(default = "default_manifest_version")]
    pub version: String,
    #[serde(default = "default_true")]
    pub include_rgb: bool,
    #[serde(default = "default_true")]
    pub include_phys: bool,
    /// True when ONNX graphs already include Softmax (ground) / Sigmoid (vertical) outputs
    /// (always true for `nilabs-corridor-onnx/v1`).
    #[serde(default = "default_true")]
    pub outputs_are_probabilities: bool,
    pub ground: OnnxModelEntry,
    pub vertical: OnnxModelEntry,
}

fn default_manifest_version() -> String {
    "corridor-native-onnx".to_string()
}

fn default_true() -> bool {
    true
}

/// Verified local ONNX model bundle ready for inference.
#[derive(Debug, Clone)]
pub struct VerifiedModelBundle {
    pub dir: PathBuf,
    pub manifest: ModelManifest,
    pub ground_path: PathBuf,
    pub vertical_path: PathBuf,
}

/// Result of a completed native ONNX extraction run.
#[derive(Debug, Clone)]
pub struct NativeExtractionResult {
    pub artifacts: ExtractionArtifacts,
    pub summary: NativeVectorSummary,
    pub model_version: String,
    pub tile_count: usize,
}

/// Discover a local native ONNX model directory containing `model-manifest.json`.
///
/// Search order:
/// 1. `explicit` path (if provided)
/// 2. `PCC_MODEL_DIR` environment variable
/// 3. `<exe_dir>/models/corridor`
/// 4. Platform user data dir (`~/.local/share/pointcloudcraft/models/corridor` on Linux,
///    `~/Library/Application Support/pointcloudcraft/models/corridor` on macOS,
///    `%LOCALAPPDATA%\pointcloudcraft\models\corridor` on Windows).
pub fn discover_native_model_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(dir) = explicit {
        if has_manifest(dir) {
            return Some(dir.to_path_buf());
        }
    }
    if let Ok(raw) = std::env::var("PCC_MODEL_DIR") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if has_manifest(&p) {
                return Some(p);
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            let candidate = exe_dir.join("models").join("corridor");
            if has_manifest(&candidate) {
                return Some(candidate);
            }
        }
    }
    if let Some(data_dir) = platform_model_data_dir() {
        if has_manifest(&data_dir) {
            return Some(data_dir);
        }
    }
    None
}

/// Default platform user data directory where native corridor ONNX models are stored.
pub fn platform_model_data_dir() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .map(|d| d.join("pointcloudcraft").join("models").join("corridor"))
    }
    #[cfg(target_os = "macos")]
    {
        std::env::var_os("HOME").map(PathBuf::from).map(|h| {
            h.join("Library")
                .join("Application Support")
                .join("pointcloudcraft")
                .join("models")
                .join("corridor")
        })
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
            return Some(
                PathBuf::from(xdg)
                    .join("pointcloudcraft")
                    .join("models")
                    .join("corridor"),
            );
        }
        std::env::var_os("HOME").map(PathBuf::from).map(|h| {
            h.join(".local")
                .join("share")
                .join("pointcloudcraft")
                .join("models")
                .join("corridor")
        })
    }
}

fn has_manifest(dir: &Path) -> bool {
    dir.join(MANIFEST_FILENAME).is_file()
}

/// Parse `model-manifest.json` (accepting canonical nested or flat Track A schemas).
fn parse_manifest_json(raw: &str) -> Result<ModelManifest> {
    if let Ok(m) = serde_json::from_str::<ModelManifest>(raw) {
        return Ok(m);
    }
    let val: serde_json::Value = serde_json::from_str(raw)?;
    let schema = val
        .get("schema")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let version = val
        .get("version")
        .or_else(|| val.get("model_version"))
        .and_then(|v| v.as_str())
        .unwrap_or("corridor-native-onnx")
        .to_string();
    let include_rgb = val
        .get("include_rgb")
        .or_else(|| val.get("rgb"))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let include_phys = val
        .get("include_phys")
        .or_else(|| val.get("phys"))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let outputs_are_probabilities = val
        .get("outputs_are_probabilities")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let models_obj = val.get("models").unwrap_or(&val);
    let ground_file = models_obj
        .get("ground")
        .and_then(|g| g.get("file").or_else(|| g.get("filename")))
        .or_else(|| val.get("ground_onnx"))
        .and_then(|v| v.as_str())
        .unwrap_or(DEFAULT_GROUND_ONNX)
        .to_string();
    let ground_sha = models_obj
        .get("ground")
        .and_then(|g| g.get("sha256"))
        .or_else(|| val.get("ground_sha256"))
        .and_then(|v| v.as_str())
        .ok_or_else(|| PccError::InvalidData("model-manifest.json missing ground sha256".into()))?
        .to_string();
    let ground_in = models_obj
        .get("ground")
        .and_then(|g| g.get("in_channels"))
        .or_else(|| val.get("ground_in_channels"))
        .and_then(|v| v.as_u64())
        .map(|n| n as usize);
    let ground_out = models_obj
        .get("ground")
        .and_then(|g| g.get("out_channels").or_else(|| g.get("outputs")))
        .or_else(|| val.get("ground_outputs"))
        .or_else(|| val.get("ground_out_channels"))
        .and_then(|v| v.as_u64())
        .map(|n| n as usize);

    let vert_obj = models_obj
        .get("vertical")
        .or_else(|| models_obj.get("vert"));
    let vert_file = vert_obj
        .and_then(|v| v.get("file").or_else(|| v.get("filename")))
        .or_else(|| val.get("vert_onnx"))
        .or_else(|| val.get("vertical_onnx"))
        .and_then(|v| v.as_str())
        .unwrap_or(DEFAULT_VERT_ONNX)
        .to_string();
    let vert_sha = vert_obj
        .and_then(|v| v.get("sha256"))
        .or_else(|| val.get("vert_sha256"))
        .or_else(|| val.get("vertical_sha256"))
        .and_then(|v| v.as_str())
        .ok_or_else(|| PccError::InvalidData("model-manifest.json missing vertical sha256".into()))?
        .to_string();
    let vert_in = vert_obj
        .and_then(|v| v.get("in_channels"))
        .or_else(|| val.get("vert_in_channels"))
        .or_else(|| val.get("vertical_in_channels"))
        .and_then(|v| v.as_u64())
        .map(|n| n as usize);
    let vert_out = vert_obj
        .and_then(|v| v.get("out_channels").or_else(|| v.get("outputs")))
        .or_else(|| val.get("vert_outputs"))
        .or_else(|| val.get("vert_out_channels"))
        .or_else(|| val.get("vertical_out_channels"))
        .and_then(|v| v.as_u64())
        .map(|n| n as usize);

    Ok(ModelManifest {
        schema,
        version,
        include_rgb,
        include_phys,
        outputs_are_probabilities,
        ground: OnnxModelEntry {
            file: ground_file,
            sha256: ground_sha,
            in_channels: ground_in,
            out_channels: ground_out,
        },
        vertical: OnnxModelEntry {
            file: vert_file,
            sha256: vert_sha,
            in_channels: vert_in,
            out_channels: vert_out,
        },
    })
}

fn validate_safe_rel_filename(name: &str) -> Result<()> {
    if name.is_empty()
        || name.contains('/')
        || name.contains('\\')
        || name.contains("..")
        || name.contains('\0')
    {
        return Err(PccError::InvalidData(format!(
            "Unsafe model filename in manifest: {:?}",
            name
        )));
    }
    Ok(())
}

fn verify_sha256_strict(path: &Path, expected: &str, label: &str) -> Result<()> {
    let expected_norm = expected.trim().to_ascii_lowercase();
    if expected_norm.len() != 64 || !expected_norm.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(PccError::InvalidData(format!(
            "Invalid SHA-256 in model-manifest.json for {}: {:?}",
            label, expected
        )));
    }
    if !path.is_file() {
        return Err(PccError::InvalidData(format!(
            "Missing {} ONNX file: {}",
            label,
            path.display()
        )));
    }
    let actual = sha256_file(path)?;
    if actual != expected_norm {
        return Err(PccError::InvalidData(format!(
            "SHA-256 mismatch for {} ({}): expected {}, got {}",
            label,
            path.display(),
            expected_norm,
            actual
        )));
    }
    Ok(())
}

/// Load `model-manifest.json` from `model_dir` and verify SHA-256 of both ONNX weights.
/// Fails closed on any missing file, malformed hash, or hash mismatch.
pub fn load_and_verify_manifest(model_dir: &Path) -> Result<VerifiedModelBundle> {
    let manifest_path = model_dir.join(MANIFEST_FILENAME);
    if !manifest_path.is_file() {
        return Err(PccError::EngineUnavailable(format!(
            "No native model manifest found at {}",
            manifest_path.display()
        )));
    }
    let raw = std::fs::read_to_string(&manifest_path)?;
    let manifest = parse_manifest_json(&raw)?;
    validate_safe_rel_filename(&manifest.ground.file)?;
    validate_safe_rel_filename(&manifest.vertical.file)?;

    let ground_path = model_dir.join(&manifest.ground.file);
    let vertical_path = model_dir.join(&manifest.vertical.file);
    verify_sha256_strict(&ground_path, &manifest.ground.sha256, "ground")?;
    verify_sha256_strict(&vertical_path, &manifest.vertical.sha256, "vertical")?;

    Ok(VerifiedModelBundle {
        dir: model_dir.to_path_buf(),
        manifest,
        ground_path,
        vertical_path,
    })
}

/// Run 1-click native ONNX extraction on a `.las`/`.laz` file, writing `out_dxf` plus sibling
/// `*-qa.json`, `*-asprs-grid.bin`, and `*.receipt.json`.
pub fn run_native_extraction_path<F>(
    input_path: &Path,
    out_dxf: &Path,
    model_dir: Option<&Path>,
    cancel: &AtomicBool,
    mut on_progress: F,
) -> Result<NativeExtractionResult>
where
    F: FnMut(ExtractionProgress),
{
    if cancel.load(Ordering::Relaxed) {
        return Err(PccError::Cancelled("Native extraction cancelled".into()));
    }
    on_progress(ExtractionProgress {
        job_id: "native-onnx".into(),
        stage: "load".into(),
        message: "Loading point cloud…".into(),
        percent: Some(2.0),
    });
    let cloud = PointCloud::from_las_path_cancellable(input_path, cancel)?;
    run_native_extraction_cloud(&cloud, out_dxf, model_dir, cancel, on_progress)
}

/// Run 1-click native ONNX extraction on an already-loaded `PointCloud`.
pub fn run_native_extraction_cloud<F>(
    cloud: &PointCloud,
    out_dxf: &Path,
    model_dir: Option<&Path>,
    cancel: &AtomicBool,
    mut on_progress: F,
) -> Result<NativeExtractionResult>
where
    F: FnMut(ExtractionProgress),
{
    if cancel.load(Ordering::Relaxed) {
        return Err(PccError::Cancelled("Native extraction cancelled".into()));
    }
    let resolved_dir = discover_native_model_dir(model_dir).ok_or_else(|| {
        PccError::EngineUnavailable(
            "Native ONNX model bundle not found. Set PCC_MODEL_DIR or select a model folder containing model-manifest.json."
                .into(),
        )
    })?;

    on_progress(ExtractionProgress {
        job_id: "native-onnx".into(),
        stage: "verify".into(),
        message: "Verifying ONNX model SHA-256…".into(),
        percent: Some(5.0),
    });
    let bundle = load_and_verify_manifest(&resolved_dir)?;

    if cancel.load(Ordering::Relaxed) {
        return Err(PccError::Cancelled("Native extraction cancelled".into()));
    }
    on_progress(ExtractionProgress {
        job_id: "native-onnx".into(),
        stage: "bev".into(),
        message: "Building 10 cm BEV grid…".into(),
        percent: Some(10.0),
    });
    let meters_per_unit = meters_per_linear_unit(&cloud.crs.units);
    let scene = match cloud.source_path.as_deref() {
        Some(p)
            if p.is_file()
                && p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                    e.eq_ignore_ascii_case("las") || e.eq_ignore_ascii_case("laz")
                }) =>
        {
            build_bev_scene_from_las_path_scaled(p, bundle.manifest.include_rgb, meters_per_unit)?
        }
        _ => build_bev_scene_from_cloud(cloud)?,
    };
    let (channels, n_ch) = build_channels(
        &scene,
        bundle.manifest.include_rgb,
        bundle.manifest.include_phys,
    );
    let tiles = build_tiles(&scene);
    let tile_count = tiles.len();

    let probs = infer_tiles_onnx(
        &bundle,
        &channels,
        n_ch,
        scene.columns.ix.len(),
        &tiles,
        cancel,
        &mut on_progress,
    )?;

    if cancel.load(Ordering::Relaxed) {
        return Err(PccError::Cancelled("Native extraction cancelled".into()));
    }
    on_progress(ExtractionProgress {
        job_id: "native-onnx".into(),
        stage: "vectorize".into(),
        message: "Vectorizing 3D DXF & ASPRS classes…".into(),
        percent: Some(92.0),
    });

    let stem = out_dxf
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("native-corridor");
    let parent = out_dxf.parent().unwrap_or_else(|| Path::new("."));
    let out_qa = parent.join(format!("{}-qa.json", stem));
    let out_asprs_grid = parent.join(format!("{}-asprs-grid.bin", stem));
    let out_receipt = out_dxf.with_extension("receipt.json");

    let summary = vectorize_bev_outputs(
        &scene,
        &probs,
        cloud,
        out_dxf,
        &out_qa,
        &out_asprs_grid,
        &out_receipt,
        &bundle.manifest.version,
    )?;

    on_progress(ExtractionProgress {
        job_id: "native-onnx".into(),
        stage: "done".into(),
        message: "Native extraction complete".into(),
        percent: Some(100.0),
    });

    let source_path = cloud.source_path.clone().unwrap_or_default();
    let artifacts = ExtractionArtifacts {
        job_id: "native-onnx".into(),
        workflow: NarrowAiWorkflow::Corridor,
        is_local: true,
        endpoint: "native-onnx".into(),
        source_path,
        dxf_path: Some(out_dxf.to_path_buf()),
        qa_json_path: Some(out_qa),
        receipt_path: Some(out_receipt),
        asprs_grid_path: Some(out_asprs_grid),
        gpkg_path: None,
        csv_path: None,
        message: format!("Native ONNX ({})", bundle.manifest.version),
    };

    Ok(NativeExtractionResult {
        artifacts,
        summary,
        model_version: bundle.manifest.version,
        tile_count,
    })
}

#[cfg(feature = "native-ai")]
fn ort_env() -> Result<&'static ort::environment::Environment> {
    static ENV: std::sync::OnceLock<std::result::Result<ort::environment::Environment, String>> =
        std::sync::OnceLock::new();
    let res = ENV.get_or_init(|| {
        ort::init()
            .with_name("pointcloudcraft")
            .build()
            .map_err(|e| format!("Failed to initialize ONNX Runtime: {e}"))
    });
    res.as_ref()
        .map_err(|e| PccError::EngineUnavailable(e.clone()))
}

#[cfg(feature = "native-ai")]
fn infer_tiles_onnx<F>(
    bundle: &VerifiedModelBundle,
    channels: &[f32],
    n_ch: usize,
    n_cols: usize,
    tiles: &[crate::bev::BevTile],
    cancel: &AtomicBool,
    on_progress: &mut F,
) -> Result<Vec<f32>>
where
    F: FnMut(ExtractionProgress),
{
    use ort::session::Session;
    use ort::value::Tensor;

    let env = ort_env()?;
    let mut ground_sess = Session::builder(env)
        .map_err(|e| PccError::EngineUnavailable(format!("ORT session builder error: {e}")))?
        .commit_from_file(&bundle.ground_path)
        .map_err(|e| {
            PccError::EngineUnavailable(format!(
                "Failed to load {}: {e}",
                bundle.ground_path.display()
            ))
        })?;
    let mut vert_sess = Session::builder(env)
        .map_err(|e| PccError::EngineUnavailable(format!("ORT session builder error: {e}")))?
        .commit_from_file(&bundle.vertical_path)
        .map_err(|e| {
            PccError::EngineUnavailable(format!(
                "Failed to load {}: {e}",
                bundle.vertical_path.display()
            ))
        })?;

    let v_in_ch = bundle
        .manifest
        .vertical
        .in_channels
        .unwrap_or(n_ch)
        .min(n_ch);
    let mut probs = vec![0.0f32; n_cols * NUM_PROBS];
    let total_tiles = tiles.len().max(1);
    let hw = TILE * TILE;

    for (batch_start, chunk) in tiles.chunks(INFER_BATCH_SIZE).enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(PccError::Cancelled("Native extraction cancelled".into()));
        }
        let bs = chunk.len();
        let done_tiles = batch_start * INFER_BATCH_SIZE;
        let pct = 15.0 + (done_tiles as f32 / total_tiles as f32) * 75.0;
        on_progress(ExtractionProgress {
            job_id: "native-onnx".into(),
            stage: "infer".into(),
            message: format!("Native ONNX tile {}/{}…", done_tiles + 1, tiles.len()),
            percent: Some(pct),
        });

        let mut g_input = vec![0.0f32; bs * n_ch * hw];
        for (b, tile) in chunk.iter().enumerate() {
            for e in &tile.entries {
                let col_base = e.col_idx as usize * n_ch;
                let pix = e.lx as usize * TILE + e.ly as usize;
                for c in 0..n_ch {
                    g_input[(b * n_ch + c) * hw + pix] = channels[col_base + c];
                }
            }
        }

        let g_tensor = Tensor::from_array(([bs, n_ch, TILE, TILE], g_input.clone()))
            .map_err(|e| PccError::InvalidData(format!("ORT ground tensor error: {e}")))?;
        let g_outputs = ground_sess.run(ort::inputs![g_tensor]).map_err(|e| {
            PccError::EngineUnavailable(format!("ORT ground inference failed: {e}"))
        })?;
        let (g_shape, g_data) = g_outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| PccError::InvalidData(format!("ORT ground output extract error: {e}")))?;
        let g_out_ch = g_shape.get(1).copied().unwrap_or(3) as usize;

        let v_input = if v_in_ch < n_ch {
            let mut sliced = vec![0.0f32; bs * v_in_ch * hw];
            for b in 0..bs {
                let src_off = b * n_ch * hw;
                let dst_off = b * v_in_ch * hw;
                sliced[dst_off..dst_off + v_in_ch * hw]
                    .copy_from_slice(&g_input[src_off..src_off + v_in_ch * hw]);
            }
            sliced
        } else {
            g_input
        };
        let v_tensor = Tensor::from_array(([bs, v_in_ch, TILE, TILE], v_input))
            .map_err(|e| PccError::InvalidData(format!("ORT vertical tensor error: {e}")))?;
        let v_outputs = vert_sess
            .run(ort::inputs![v_tensor])
            .map_err(|e| PccError::EngineUnavailable(format!("ORT vert inference failed: {e}")))?;
        let (v_shape, v_data) = v_outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| PccError::InvalidData(format!("ORT vert output extract error: {e}")))?;
        let v_out_ch = v_shape.get(1).copied().unwrap_or(2) as usize;

        for (b, tile) in chunk.iter().enumerate() {
            for e in &tile.entries {
                if !e.is_home {
                    continue;
                }
                let pix = e.lx as usize * TILE + e.ly as usize;
                let out_base = e.col_idx as usize * NUM_PROBS;

                let gc = g_out_ch.min(6);
                if bundle.manifest.outputs_are_probabilities {
                    for c in 0..gc.min(3) {
                        probs[out_base + c] = g_data[(b * g_out_ch + c) * hw + pix];
                    }
                    for c in 3..gc {
                        probs[out_base + 2 + c] = g_data[(b * g_out_ch + c) * hw + pix];
                    }
                } else {
                    let mut g_logits = [0.0f32; 6];
                    let mut max_l = f32::NEG_INFINITY;
                    for c in 0..gc {
                        let v = g_data[(b * g_out_ch + c) * hw + pix];
                        g_logits[c] = v;
                        if v > max_l {
                            max_l = v;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for logit in g_logits.iter_mut().take(gc) {
                        *logit = (*logit - max_l).exp();
                        sum_e += *logit;
                    }
                    let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                    for c in 0..gc.min(3) {
                        probs[out_base + c] = g_logits[c] * inv;
                    }
                    for c in 3..gc {
                        probs[out_base + 2 + c] = g_logits[c] * inv;
                    }
                }

                let vc = v_out_ch.min(6);
                for c in 0..vc.min(2) {
                    let v = v_data[(b * v_out_ch + c) * hw + pix];
                    probs[out_base + 3 + c] = if bundle.manifest.outputs_are_probabilities {
                        v
                    } else {
                        1.0 / (1.0 + (-v).exp())
                    };
                }
                for c in 2..vc {
                    let v = v_data[(b * v_out_ch + c) * hw + pix];
                    probs[out_base + 6 + c] = if bundle.manifest.outputs_are_probabilities {
                        v
                    } else {
                        1.0 / (1.0 + (-v).exp())
                    };
                }
            }
        }
    }

    Ok(probs)
}

#[cfg(not(feature = "native-ai"))]
fn infer_tiles_onnx<F>(
    _bundle: &VerifiedModelBundle,
    _channels: &[f32],
    _n_ch: usize,
    _n_cols: usize,
    _tiles: &[crate::bev::BevTile],
    _cancel: &AtomicBool,
    _on_progress: &mut F,
) -> Result<Vec<f32>>
where
    F: FnMut(ExtractionProgress),
{
    Err(PccError::EngineUnavailable(
        "Built without the `native-ai` Cargo feature".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bev::{build_bev_scene, build_bev_scene_from_las_path, BevPoint};
    use crate::native_vectorize::{
        CH_BUILDING, CH_CROSSWALK, CH_FENCE_BARRIER, CH_PAINT, CH_POLE, CH_ROAD, CH_SIDEWALK,
        CH_SIGN, CH_SIGNAL, CH_VEGETATION,
    };
    use crate::{AsprsGrid, DxfDocument, Receipt};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "pcc_native_test_{}_{}_{}",
            tag,
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn manifest_sha256_validates_and_fails_closed_on_mismatch() {
        let dir = temp_dir("manifest");
        let g_path = dir.join("corridor-ground.onnx");
        let v_path = dir.join("corridor-vert.onnx");
        std::fs::write(&g_path, b"dummy-ground-onnx-bytes").expect("write ground");
        std::fs::write(&v_path, b"dummy-vert-onnx-bytes").expect("write vert");
        let g_sha = sha256_file(&g_path).expect("sha g");
        let v_sha = sha256_file(&v_path).expect("sha v");

        let manifest = serde_json::json!({
            "version": "corridor-v6.2-onnx",
            "include_rgb": true,
            "include_phys": true,
            "ground": { "file": "corridor-ground.onnx", "sha256": g_sha, "in_channels": 23, "out_channels": 6 },
            "vertical": { "file": "corridor-vert.onnx", "sha256": v_sha, "in_channels": 23, "out_channels": 6 }
        });
        std::fs::write(
            dir.join(MANIFEST_FILENAME),
            serde_json::to_string_pretty(&manifest).expect("json"),
        )
        .expect("write manifest");

        let verified = load_and_verify_manifest(&dir).expect("valid manifest should pass");
        assert_eq!(verified.manifest.version, "corridor-v6.2-onnx");
        assert_eq!(
            discover_native_model_dir(Some(&dir)).as_deref(),
            Some(dir.as_path())
        );

        // Tamper with ground ONNX -> must fail closed!
        std::fs::write(&g_path, b"corrupted-ground-bytes").expect("corrupt ground");
        let err = load_and_verify_manifest(&dir).expect_err("tampered ONNX must fail");
        assert!(
            err.to_string().contains("SHA-256 mismatch"),
            "unexpected error: {err}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn vectorize_probs_produces_r12_dxf_asprs_qa_and_receipt() {
        let dir = temp_dir("vectorize");
        // Build a synthetic 20m x 12m cloud with road, paint, pole, sign, building, vegetation.
        let mut pts = Vec::new();
        for ix in 0..100 {
            for iy in 0..80 {
                let x = 1000.0 + ix as f64 * 0.10 + 0.05;
                let y = 2000.0 + iy as f64 * 0.10 + 0.05;
                pts.push(BevPoint {
                    x,
                    y,
                    z: 50.0,
                    intensity: 100.0,
                    rgb: None,
                });
            }
        }
        // Add elevated vegetation points at z = 51.0 (low), 52.0 (med), 54.0 (high)
        for z_off in [1.0, 2.0, 4.0] {
            pts.push(BevPoint {
                x: 1009.05,
                y: 2007.05,
                z: 50.0 + z_off,
                intensity: 80.0,
                rgb: None,
            });
        }
        let scene = build_bev_scene(&pts, false).expect("scene");
        let nc = scene.columns.ix.len();
        let mut probs = vec![0.0f32; nc * NUM_PROBS];

        for c in 0..nc {
            let ix = scene.columns.ix[c];
            let iy = scene.columns.iy[c];
            let p = &mut probs[c * NUM_PROBS..(c + 1) * NUM_PROBS];
            if (20..=50).contains(&iy) {
                p[CH_ROAD] = 0.92;
            }
            if iy == 35 && (10..=80).contains(&ix) {
                p[CH_PAINT] = 0.88;
            }
            if (52..=60).contains(&iy) && (10..=50).contains(&ix) {
                p[CH_SIDEWALK] = 0.85;
            }
            if (25..=45).contains(&iy) && (40..=44).contains(&ix) {
                p[CH_CROSSWALK] = 0.82;
            }
            if iy == 10 && (10..=40).contains(&ix) {
                p[CH_FENCE_BARRIER] = 0.80;
            }
            if (62..=75).contains(&iy) && (10..=25).contains(&ix) {
                p[CH_BUILDING] = 0.90;
            }
            if (85..=95).contains(&ix) && (65..=75).contains(&iy) {
                p[CH_VEGETATION] = 0.90;
            }
            // High-confidence pole (2x3 = 6 cells >= 4 @ 0.95)
            if (15..=16).contains(&ix) && (15..=17).contains(&iy) {
                p[CH_POLE] = 0.95;
            }
            // Low-confidence pole candidate -> should become QA flag!
            if (55..=56).contains(&ix) && (15..=17).contains(&iy) {
                p[CH_POLE] = 0.72;
            }
            // Sign (2x2 = 4 cells >= 3 @ 0.85)
            if (25..=26).contains(&ix) && (15..=16).contains(&iy) {
                p[CH_SIGN] = 0.85;
            }
            // Signal (2x2 = 4 cells >= 3 @ 0.85)
            if (35..=36).contains(&ix) && (15..=16).contains(&iy) {
                p[CH_SIGNAL] = 0.85;
            }
        }

        let cloud = PointCloud::demo_corridor();
        let out_dxf = dir.join("out.dxf");
        let out_qa = dir.join("out-qa.json");
        let out_asprs = dir.join("out-asprs-grid.bin");
        let out_receipt = dir.join("out.receipt.json");

        let summary = vectorize_bev_outputs(
            &scene,
            &probs,
            &cloud,
            &out_dxf,
            &out_qa,
            &out_asprs,
            &out_receipt,
            "corridor-v6.2-onnx",
        )
        .expect("vectorize");

        assert!(summary.polyline_count >= 5, "expected multiple DXF layers");
        assert_eq!(summary.point_count, 3, "1 pole + 1 sign + 1 signal");
        assert_eq!(summary.qa_flag_count, 1, "1 low-conf pole QA flag");

        let dxf = DxfDocument::from_dxf_path(&out_dxf).expect("parse written DXF");
        let poly_layers: std::collections::HashSet<&str> =
            dxf.polylines.iter().map(|p| p.layer.as_str()).collect();
        assert!(poly_layers.contains("PAVEMENT_EDGE"));
        assert!(poly_layers.contains("MARKING"));
        assert!(poly_layers.contains("SIDEWALK_EDGE"));
        assert!(poly_layers.contains("CROSSWALK"));
        assert!(poly_layers.contains("FENCE_BARRIER"));
        assert!(poly_layers.contains("BUILDING_FOOTPRINT"));

        let pt_layers: std::collections::HashSet<&str> =
            dxf.points.iter().map(|p| p.layer.as_str()).collect();
        assert!(pt_layers.contains("POLE"));
        assert!(pt_layers.contains("SIGN"));
        assert!(pt_layers.contains("SIGNAL"));

        let grid = AsprsGrid::from_path(&out_asprs).expect("parse written ASPRS grid");
        assert_eq!(grid.cells.len(), nc);
        assert!(grid.cells.values().any(|&(_, g, _)| g == 11)); // Road
        assert!(grid.cells.values().any(|&(_, _, a)| a == 6)); // Building
        assert!(grid.cells.values().any(|&(_, _, a)| a == 5)); // Vegetation
        assert!(grid.cells.values().any(|&(_, _, a)| a == 15)); // Pole/Sign/Signal

        Receipt::verify_file_for_dxf(&out_receipt, &out_dxf).expect("receipt sha256 valid");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn us_survey_feet_vectorize_maps_dxf_qa_and_asprs_back_to_state_plane_feet() {
        use crate::{apply_asprs_grid_to_cloud, CloudBounds, CloudPointGpu, CrsInfo, QaQueue};
        use glam::DVec3;
        use std::sync::Arc;

        let dir = temp_dir("usft_vectorize");
        let m_per_us_ft = meters_per_linear_unit("us-ft");
        let us_ft_per_m = 1.0 / m_per_us_ft;
        let origin = DVec3::new(2_415_200.0, 1_842_600.0, 2_150.0);

        let mut gpu_pts = Vec::new();
        for ix in 0..100 {
            for iy in 0..80 {
                let lx_ft = ((ix as f64 * 0.10 + 0.05) * us_ft_per_m) as f32;
                let ly_ft = ((iy as f64 * 0.10 + 0.05) * us_ft_per_m) as f32;
                gpu_pts.push(CloudPointGpu::new(
                    [lx_ft, ly_ft, 0.0],
                    0.5,
                    [128, 128, 128, 255],
                    1,
                ));
            }
        }
        // Add elevated vegetation points at +1.0 m (low), +2.0 m (med), +4.0 m (high) in US Survey Feet.
        let veg_x_ft = ((90.0 * 0.10 + 0.05) * us_ft_per_m) as f32;
        let veg_y_ft = ((70.0 * 0.10 + 0.05) * us_ft_per_m) as f32;
        for z_m in [1.0, 2.0, 4.0] {
            gpu_pts.push(CloudPointGpu::new(
                [veg_x_ft, veg_y_ft, (z_m * us_ft_per_m) as f32],
                0.4,
                [40, 140, 40, 255],
                1,
            ));
        }

        let mut cloud = PointCloud {
            source_path: None,
            input_sha256: None,
            name: "idaho_west_usft.laz".into(),
            is_demo: false,
            origin_world: origin,
            bounds: CloudBounds {
                min_world: [origin.x, origin.y, origin.z],
                max_world: [
                    origin.x + 10.0 * us_ft_per_m,
                    origin.y + 8.0 * us_ft_per_m,
                    origin.z + 4.0 * us_ft_per_m,
                ],
                min_local: [0.0, 0.0, 0.0],
                max_local: [
                    (10.0 * us_ft_per_m) as f32,
                    (8.0 * us_ft_per_m) as f32,
                    (4.0 * us_ft_per_m) as f32,
                ],
            },
            crs: CrsInfo {
                label: "EPSG:2243".into(),
                units: "us-ft".into(),
                wkt: None,
            },
            has_rgb: false,
            has_classifications: false,
            points: Arc::new(gpu_pts),
        };

        let scene = build_bev_scene_from_cloud(&cloud).expect("us-ft bev scene");
        assert_eq!(scene.columns.ix.len(), 100 * 80);

        let nc = scene.columns.ix.len();
        let mut probs = vec![0.0f32; nc * NUM_PROBS];
        let min_ix = scene.columns.ix.iter().copied().min().unwrap_or(0);
        let min_iy = scene.columns.iy.iter().copied().min().unwrap_or(0);

        for c in 0..nc {
            let rx = scene.columns.ix[c] - min_ix;
            let ry = scene.columns.iy[c] - min_iy;
            let p = &mut probs[c * NUM_PROBS..(c + 1) * NUM_PROBS];
            if (20..=50).contains(&ry) {
                p[CH_ROAD] = 0.92;
            }
            if ry == 35 && (10..=80).contains(&rx) {
                p[CH_PAINT] = 0.88;
            }
            if (85..=95).contains(&rx) && (65..=75).contains(&ry) {
                p[CH_VEGETATION] = 0.90;
            }
            // High-confidence pole at rx in 15..=16, ry in 15..=17 (center at 1.60 m, 1.65 m)
            if (15..=16).contains(&rx) && (15..=17).contains(&ry) {
                p[CH_POLE] = 0.95;
            }
            // Low-confidence pole QA flag at rx in 55..=56, ry in 15..=17 (center at 5.60 m, 1.65 m)
            if (55..=56).contains(&rx) && (15..=17).contains(&ry) {
                p[CH_POLE] = 0.72;
            }
        }

        let out_dxf = dir.join("usft.dxf");
        let out_qa = dir.join("usft-qa.json");
        let out_asprs = dir.join("usft-asprs-grid.bin");
        let out_receipt = dir.join("usft.receipt.json");

        let summary = vectorize_bev_outputs(
            &scene,
            &probs,
            &cloud,
            &out_dxf,
            &out_qa,
            &out_asprs,
            &out_receipt,
            "corridor-v6.2-onnx",
        )
        .expect("vectorize us-ft");

        assert!(summary.polyline_count >= 2);
        assert_eq!(summary.point_count, 1);
        assert_eq!(summary.qa_flag_count, 1);

        // Verify DXF pole world coordinate maps cleanly back to US Survey Feet within < 1e-3 ft.
        let dxf = DxfDocument::from_dxf_path(&out_dxf).expect("read usft dxf");
        let pole = dxf
            .points
            .iter()
            .find(|p| p.layer == "POLE")
            .expect("POLE point");
        let expected_pole_x = origin.x + 1.60 * us_ft_per_m;
        let expected_pole_y = origin.y + 1.65 * us_ft_per_m;
        assert!(
            (pole.pos[0] - expected_pole_x).abs() < 1e-3,
            "pole x={} expected={}",
            pole.pos[0],
            expected_pole_x
        );
        assert!(
            (pole.pos[1] - expected_pole_y).abs() < 1e-3,
            "pole y={} expected={}",
            pole.pos[1],
            expected_pole_y
        );
        assert!(
            (pole.pos[2] - origin.z).abs() < 1e-3,
            "pole z={} expected={}",
            pole.pos[2],
            origin.z
        );

        // Verify DXF polylines are in State Plane US Survey Feet range (not meters!).
        for pl in &dxf.polylines {
            for v in &pl.vertices {
                assert!(
                    v[0] >= origin.x - 1.0 && v[0] <= origin.x + 10.5 * us_ft_per_m,
                    "polyline x={} out of US Survey Feet bounds",
                    v[0]
                );
                assert!(
                    v[1] >= origin.y - 1.0 && v[1] <= origin.y + 8.5 * us_ft_per_m,
                    "polyline y={} out of US Survey Feet bounds",
                    v[1]
                );
                assert!((v[2] - origin.z).abs() < 1e-3);
            }
        }

        // Verify QA flag world & local coordinates map cleanly back to US Survey Feet within < 1e-3 ft.
        let qa = QaQueue::from_corridor_qa_json(&out_qa, origin).expect("load qa");
        assert_eq!(qa.flags.len(), 1);
        let expected_qa_lx = (5.60 * us_ft_per_m) as f32;
        let expected_qa_ly = (1.65 * us_ft_per_m) as f32;
        assert!(
            (qa.flags[0].pos_local[0] - expected_qa_lx).abs() < 1e-3,
            "qa lx={} expected={}",
            qa.flags[0].pos_local[0],
            expected_qa_lx
        );
        assert!(
            (qa.flags[0].pos_local[1] - expected_qa_ly).abs() < 1e-3,
            "qa ly={} expected={}",
            qa.flags[0].pos_local[1],
            expected_qa_ly
        );

        // Verify ASPRS grid cell size and classification in US Survey Feet (including height-sliced veg 3/4/5).
        let grid = AsprsGrid::from_path(&out_asprs).expect("load asprs grid");
        assert!(
            (grid.cell_size_m as f64 - 0.10 * us_ft_per_m).abs() < 1e-5,
            "grid cell_size={} expected={}",
            grid.cell_size_m,
            0.10 * us_ft_per_m
        );
        let n_pts = cloud.points.len();
        assert_eq!(summary.asprs_classes[n_pts - 3], 3); // +1.0 m -> Low Veg
        assert_eq!(summary.asprs_classes[n_pts - 2], 4); // +2.0 m -> Med Veg
        assert_eq!(summary.asprs_classes[n_pts - 1], 5); // +4.0 m -> High Veg

        let applied = apply_asprs_grid_to_cloud(&mut cloud, &grid, Some(&dxf));
        assert!(applied >= 8000);
        assert_eq!(cloud.points[n_pts - 3].classification(), 3);
        assert_eq!(cloud.points[n_pts - 2].classification(), 4);
        assert_eq!(cloud.points[n_pts - 1].classification(), 5);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "requires local v6.2 ONNX bundle and golden fixture on developer workstation"]
    fn real_v62_onnx_rust_python_parity() {
        let model_dir = Path::new(
            "/home/jim/Projects/northidaholabs/infrastructure/runs/yeg3d/prod-v62-ft-v5vert-ins10/onnx",
        );
        let laz_path = Path::new(
            "/home/jim/.gemini/antigravity-cli/brain/e9e18ae1-6dc6-49a3-84ad-a55cbca5dd15/scratch/onnx-golden-fixture/sample.laz",
        );
        let golden_path = Path::new(
            "/home/jim/.gemini/antigravity-cli/brain/e9e18ae1-6dc6-49a3-84ad-a55cbca5dd15/scratch/onnx-golden-fixture/golden.json",
        );
        let golden: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(golden_path).expect("read golden"))
                .expect("parse golden");

        let bundle = load_and_verify_manifest(model_dir).expect("verify manifest");
        let scene = build_bev_scene_from_las_path(laz_path, true).expect("bev scene");
        assert_eq!(
            scene.columns.ix.len(),
            golden["columns_count"].as_u64().expect("cols") as usize
        );
        assert_eq!(
            scene.columns.ground.iter().filter(|&&g| g).count(),
            golden["ground_columns_count"].as_u64().expect("gcols") as usize
        );

        let (channels, n_ch) = build_channels(&scene, true, true);
        assert_eq!(n_ch, 23);
        let nc = scene.columns.ix.len();
        let mut max_ch_mean_diff = 0.0f64;
        for c_idx in 0..23 {
            let mean: f64 = (0..nc)
                .map(|r| channels[r * 23 + c_idx] as f64)
                .sum::<f64>()
                / nc as f64;
            let expected = golden["channel_mean"][c_idx].as_f64().expect("ch_mean");
            max_ch_mean_diff = max_ch_mean_diff.max((mean - expected).abs());
        }

        let tiles = build_tiles(&scene);
        let cancel = AtomicBool::new(false);
        let probs = infer_tiles_onnx(&bundle, &channels, n_ch, nc, &tiles, &cancel, &mut |_| {})
            .expect("infer");

        let first10 = golden["first_10_columns"].as_array().expect("first10");
        let mut max_ch_diff = 0.0f64;
        let mut max_prob_diff = 0.0f64;
        for (row, exp) in first10.iter().enumerate() {
            let exp_ch = exp["channels"].as_array().expect("exp_ch");
            for (k, v) in exp_ch.iter().enumerate() {
                let d = (channels[row * 23 + k] as f64 - v.as_f64().expect("f")).abs();
                max_ch_diff = max_ch_diff.max(d);
            }
            let exp_p = exp["probs"].as_array().expect("exp_p");
            for (k, v) in exp_p.iter().enumerate() {
                let d = (probs[row * NUM_PROBS + k] as f64 - v.as_f64().expect("f")).abs();
                max_prob_diff = max_prob_diff.max(d);
            }
        }
        eprintln!(
            "PARITY: max_ch_mean_diff={:.3e}, max_first10_ch_diff={:.3e}, max_first10_prob_diff={:.3e}",
            max_ch_mean_diff, max_ch_diff, max_prob_diff
        );
        assert!(
            max_ch_mean_diff < 1e-4,
            "channel_mean drift too large: {max_ch_mean_diff}"
        );
        assert!(
            max_ch_diff < 1e-4,
            "first_10_columns channel drift too large: {max_ch_diff}"
        );
        assert!(
            max_prob_diff < 1e-4,
            "first_10_columns prob drift too large: {max_prob_diff}"
        );
    }
}
