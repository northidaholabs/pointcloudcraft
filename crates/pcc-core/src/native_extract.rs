//! Native ONNX Runtime (`ort`) 1-click corridor extraction engine (zero Docker, zero Python).
//!
//! Discovers and SHA-256-verifies a local model bundle (`model-manifest.json`,
//! `corridor-ground.onnx`, `corridor-vert.onnx`), runs batched 256x256 BEV tile inference
//! with live progress and cancellation, and outputs R12 3D DXF, ASPRS classification grid,
//! Glass-Box `qa_flags.json`, and SHA-256 `receipt.json`.

use crate::bev::{
    build_bev_scene_from_cloud, build_bev_scene_from_las_path_scaled,
    build_channels_with_intensity_mask, build_tiles, meters_per_linear_unit, TILE,
};
use crate::license::VerifiedLicense;
#[cfg(test)]
use crate::native_vectorize::vectorize_bev_outputs_with_license;
use crate::native_vectorize::{
    vectorize_bev_outputs_with_license_and_topo, NativeVectorSummary, NUM_PROBS,
};
use crate::nilabs::{ExtractionArtifacts, ExtractionProgress, NarrowAiWorkflow};
use crate::sensor_profile::{
    detect_sensor_profile_scene, ResolvedProfile, SensorProfile, SensorProfileDecision,
};
use crate::{PccError, PointCloud, Result};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

pub use crate::nilm::{
    decrypt_airborne_in_memory, decrypt_topo_head_in_memory, decrypt_verified_bundle_in_memory,
    load_and_verify_manifest, load_and_verify_manifest_with_key, ModelManifest, OnnxModelEntry,
    VerifiedModelBundle, DEFAULT_GROUND_ONNX, DEFAULT_VERT_ONNX,
};
pub use crate::sensor_profile::{
    discover_native_model_dir, discover_native_model_dir_exact,
    discover_native_model_dir_for_profile, platform_model_data_dir,
    platform_model_data_dir_for_profile, platform_models_root_dir, MANIFEST_FILENAME,
};
const INFER_BATCH_SIZE: usize = 4;

/// Result of a completed native ONNX extraction run.
#[derive(Debug, Clone)]
pub struct NativeExtractionResult {
    pub artifacts: ExtractionArtifacts,
    pub summary: NativeVectorSummary,
    pub model_version: String,
    pub tile_count: usize,
    pub profile_decision: SensorProfileDecision,
    pub active_profile: ResolvedProfile,
    pub fallback_note: Option<String>,
}

/// Run 1-click native ONNX extraction on a `.las`/`.laz` file (auto-routed sensor profile).
pub fn run_native_extraction_path<F>(
    input_path: &Path,
    out_dxf: &Path,
    model_dir: Option<&Path>,
    cancel: &AtomicBool,
    on_progress: F,
) -> Result<NativeExtractionResult>
where
    F: FnMut(ExtractionProgress),
{
    run_native_extraction_path_with_profile(
        input_path,
        out_dxf,
        model_dir,
        SensorProfile::Auto,
        cancel,
        on_progress,
    )
}

/// Run 1-click native ONNX extraction on a `.las`/`.laz` file with explicit sensor profile routing.
pub fn run_native_extraction_path_with_profile<F>(
    input_path: &Path,
    out_dxf: &Path,
    model_dir: Option<&Path>,
    profile: SensorProfile,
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
    run_native_extraction_cloud_with_profile(
        &cloud,
        out_dxf,
        model_dir,
        profile,
        cancel,
        on_progress,
    )
}

/// Run 1-click native ONNX extraction on an already-loaded `PointCloud` (auto-routed sensor profile).
pub fn run_native_extraction_cloud<F>(
    cloud: &PointCloud,
    out_dxf: &Path,
    model_dir: Option<&Path>,
    cancel: &AtomicBool,
    on_progress: F,
) -> Result<NativeExtractionResult>
where
    F: FnMut(ExtractionProgress),
{
    run_native_extraction_cloud_with_profile(
        cloud,
        out_dxf,
        model_dir,
        SensorProfile::Auto,
        cancel,
        on_progress,
    )
}

/// Run 1-click native ONNX extraction on an already-loaded `PointCloud` with sensor profile routing.
pub fn run_native_extraction_cloud_with_profile<F>(
    cloud: &PointCloud,
    out_dxf: &Path,
    model_dir: Option<&Path>,
    profile: SensorProfile,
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
        stage: "bev".into(),
        message: "Building 10 cm BEV grid & routing sensor profile…".into(),
        percent: Some(6.0),
    });
    let meters_per_unit = meters_per_linear_unit(&cloud.crs.units);
    let scene = match cloud.source_path.as_deref() {
        Some(p)
            if p.is_file()
                && p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                    e.eq_ignore_ascii_case("las") || e.eq_ignore_ascii_case("laz")
                }) =>
        {
            build_bev_scene_from_las_path_scaled(p, true, meters_per_unit)?
        }
        _ => build_bev_scene_from_cloud(cloud)?,
    };
    let profile_decision = detect_sensor_profile_scene(&scene, profile);
    let (resolved_dir, active_profile, fallback_note) =
        discover_native_model_dir_for_profile(model_dir, profile_decision.profile).ok_or_else(
            || {
                PccError::EngineUnavailable(
                    "Native ONNX model bundle not found. Set PCC_MODEL_DIR or select a model folder containing model-manifest.json."
                        .into(),
                )
            },
        )?;
    if let Some(note) = &fallback_note {
        eprintln!("[pcc-native] {note}");
    }

    on_progress(ExtractionProgress {
        job_id: "native-onnx".into(),
        stage: "verify".into(),
        message: format!(
            "Profile {} ({}) · Verifying ONNX SHA-256…",
            active_profile.display_name(),
            profile_decision.reason
        ),
        percent: Some(12.0),
    });
    let bundle = load_and_verify_manifest(&resolved_dir)?;

    if cancel.load(Ordering::Relaxed) {
        return Err(PccError::Cancelled("Native extraction cancelled".into()));
    }
    let (channels, n_ch) = build_channels_with_intensity_mask(
        &scene,
        bundle.manifest.include_rgb,
        bundle.manifest.include_phys,
        bundle.manifest.include_intensity_mask,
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

    let license_attr = bundle.license.as_ref().map(VerifiedLicense::attribution);
    let topo_decrypted = if bundle.manifest.is_nilm() && bundle.topo_head_path.is_some() {
        match decrypt_topo_head_in_memory(&bundle) {
            Ok(opt) => opt,
            Err(err) => {
                eprintln!("[pcc-native] topo_head.nilm skipped: {err}");
                None
            }
        }
    } else {
        None
    };
    let topo_fallback_path = if topo_decrypted.is_none() {
        bundle
            .topo_head_path
            .clone()
            .or_else(|| crate::topo_head::discover_topo_head_onnx(Some(&resolved_dir)))
    } else {
        None
    };
    let topo_source = if let Some(ref bytes) = topo_decrypted {
        Some(crate::topo_head::TopoModelSource::Bytes(bytes.as_slice()))
    } else {
        topo_fallback_path
            .as_deref()
            .map(crate::topo_head::TopoModelSource::Path)
    };
    let summary = vectorize_bev_outputs_with_license_and_topo(
        &scene,
        &probs,
        cloud,
        out_dxf,
        &out_qa,
        &out_asprs_grid,
        &out_receipt,
        &bundle.manifest.version,
        license_attr.as_ref(),
        topo_source,
    )?;

    on_progress(ExtractionProgress {
        job_id: "native-onnx".into(),
        stage: "done".into(),
        message: "Native extraction complete".into(),
        percent: Some(100.0),
    });

    let source_path = cloud.source_path.clone().unwrap_or_default();
    let msg = match &fallback_note {
        Some(note) => format!(
            "Native ONNX ({} · {} · {}; {})",
            bundle.manifest.version,
            active_profile.as_str(),
            profile_decision.reason,
            note
        ),
        None => format!(
            "Native ONNX ({} · {} · {})",
            bundle.manifest.version,
            active_profile.as_str(),
            profile_decision.reason
        ),
    };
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
        message: msg,
    };

    Ok(NativeExtractionResult {
        artifacts,
        summary,
        model_version: bundle.manifest.version,
        tile_count,
        profile_decision,
        active_profile,
        fallback_note,
    })
}

/// Slice `[bs, n_ch, H*W]` ground tensor to `[bs, v_in_ch, H*W]` for the vertical head,
/// matching `corridor/bev.py::_vert_input`:
/// when `include_intensity_mask` is true and `v_in_ch < n_ch`, preserves the trailing
/// `has_continuous_intensity` channel (`n_ch - 1`) while omitting ground-only `phys` channels.
pub fn slice_vert_tile_input(
    g_input: &[f32],
    bs: usize,
    n_ch: usize,
    v_in_ch: usize,
    hw: usize,
    include_intensity_mask: bool,
) -> Vec<f32> {
    if v_in_ch >= n_ch {
        return g_input.to_vec();
    }
    let mut sliced = vec![0.0f32; bs * v_in_ch * hw];
    if include_intensity_mask && v_in_ch >= 1 {
        let base_v = v_in_ch - 1;
        for b in 0..bs {
            let src_off = b * n_ch * hw;
            let dst_off = b * v_in_ch * hw;
            sliced[dst_off..dst_off + base_v * hw]
                .copy_from_slice(&g_input[src_off..src_off + base_v * hw]);
            let src_mask = src_off + (n_ch - 1) * hw;
            let dst_mask = dst_off + base_v * hw;
            sliced[dst_mask..dst_mask + hw].copy_from_slice(&g_input[src_mask..src_mask + hw]);
        }
    } else {
        for b in 0..bs {
            let src_off = b * n_ch * hw;
            let dst_off = b * v_in_ch * hw;
            sliced[dst_off..dst_off + v_in_ch * hw]
                .copy_from_slice(&g_input[src_off..src_off + v_in_ch * hw]);
        }
    }
    sliced
}

#[cfg(feature = "native-ai")]
pub(crate) fn ort_env_shared() -> Result<&'static ort::environment::Environment> {
    ort_env()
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
    let (mut ground_sess, mut vert_sess) = if bundle.manifest.is_nilm() {
        let (ground_plain, vert_plain) = decrypt_verified_bundle_in_memory(bundle)?;
        let g = Session::builder(env)
            .map_err(|e| PccError::EngineUnavailable(format!("ORT session builder error: {e}")))?
            .commit_from_memory(&ground_plain)
            .map_err(|e| {
                PccError::EngineUnavailable(format!(
                    "Failed to load decrypted ground model {}: {e}",
                    bundle.ground_path.display()
                ))
            })?;
        let v = Session::builder(env)
            .map_err(|e| PccError::EngineUnavailable(format!("ORT session builder error: {e}")))?
            .commit_from_memory(&vert_plain)
            .map_err(|e| {
                PccError::EngineUnavailable(format!(
                    "Failed to load decrypted vertical model {}: {e}",
                    bundle.vertical_path.display()
                ))
            })?;
        (g, v)
    } else {
        let g = Session::builder(env)
            .map_err(|e| PccError::EngineUnavailable(format!("ORT session builder error: {e}")))?
            .commit_from_file(&bundle.ground_path)
            .map_err(|e| {
                PccError::EngineUnavailable(format!(
                    "Failed to load {}: {e}",
                    bundle.ground_path.display()
                ))
            })?;
        let v = Session::builder(env)
            .map_err(|e| PccError::EngineUnavailable(format!("ORT session builder error: {e}")))?
            .commit_from_file(&bundle.vertical_path)
            .map_err(|e| {
                PccError::EngineUnavailable(format!(
                    "Failed to load {}: {e}",
                    bundle.vertical_path.display()
                ))
            })?;
        (g, v)
    };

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
            slice_vert_tile_input(
                &g_input,
                bs,
                n_ch,
                v_in_ch,
                hw,
                bundle.manifest.include_intensity_mask,
            )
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
    use crate::bev::{
        build_bev_scene, build_bev_scene_from_las_path, build_channels, BevPoint, BANDS,
    };
    use crate::native_vectorize::{
        vectorize_bev_outputs, CH_BUILDING, CH_CROSSWALK, CH_FENCE_BARRIER, CH_PAINT, CH_POLE,
        CH_ROAD, CH_SIDEWALK, CH_SIGN, CH_SIGNAL, CH_VEGETATION,
    };
    use crate::nilm::parse_manifest_json;
    use crate::qa::sha256_file;
    use crate::sensor_profile::detect_continuous_intensity_scene;
    use crate::{AsprsGrid, DxfDocument, Receipt};
    use std::path::PathBuf;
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
            id: crate::next_cloud_id(),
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
            registration: None,
            scalar_fields: Default::default(),
            active_scalar_field: None,
            opaque_extra_bytes: None,
            las_roundtrip: None,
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
    fn bev_golden_fixture_channel_parity() {
        let fixture_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join("bev_golden_fixture.json");
        let golden: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&fixture_path).expect("read bev_golden_fixture.json"),
        )
        .expect("parse bev_golden_fixture.json");

        assert_eq!(
            crate::bev::FEATURE_SPEC_HASH,
            crate::bev::compute_feature_spec_hash(),
            "FEATURE_SPEC_HASH constant must match compute_feature_spec_hash()"
        );
        assert_eq!(
            golden["feature_spec_hash"].as_str(),
            Some(crate::bev::FEATURE_SPEC_HASH),
            "golden fixture FEATURE_SPEC_HASH must match compiled pcc-features crate"
        );

        let pts: Vec<BevPoint> = golden["points"]
            .as_array()
            .expect("points array")
            .iter()
            .map(|p| {
                let rgb = p["rgb"].as_array().map(|a| {
                    [
                        a[0].as_f64().expect("r") as f32,
                        a[1].as_f64().expect("g") as f32,
                        a[2].as_f64().expect("b") as f32,
                    ]
                });
                BevPoint {
                    x: p["x"].as_f64().expect("x"),
                    y: p["y"].as_f64().expect("y"),
                    z: p["z"].as_f64().expect("z"),
                    intensity: p["intensity"].as_f64().expect("intensity"),
                    rgb,
                }
            })
            .collect();

        let scene = build_bev_scene(&pts, true).expect("bev scene");
        let nc = scene.columns.ix.len();
        assert_eq!(
            nc,
            golden["columns_count"].as_u64().expect("columns_count") as usize
        );
        assert_eq!(
            scene.columns.ground.iter().filter(|&&g| g).count(),
            golden["ground_columns_count"]
                .as_u64()
                .expect("ground_columns_count") as usize
        );
        let tiles = build_tiles(&scene);
        assert!(
            tiles.len() >= 2,
            "fixture must span >= 2 tiles to exercise multi-tile partitioning (got {})",
            tiles.len()
        );
        assert_eq!(
            tiles.len(),
            golden["tile_count"].as_u64().expect("tile_count") as usize
        );

        let above_count = scene.above.iter().filter(|&&a| a >= BANDS[0].0).count();
        assert!(
            above_count >= 32,
            "fixture must have >= 32 above-ground voxels to exercise 99.5th percentile s_scale (got {above_count})"
        );
        assert_eq!(
            above_count,
            golden["above_ground_voxels_count"]
                .as_u64()
                .expect("above_ground_voxels_count") as usize
        );

        // 1. 23-channel layout (v6.2 MLS): verify every channel mean and every column/channel value.
        let (channels_23, n_ch_23) = build_channels(&scene, true, true);
        assert_eq!(n_ch_23, 23);
        let exp_means_23 = golden["channel_mean_23"]
            .as_array()
            .expect("channel_mean_23");
        assert_eq!(exp_means_23.len(), 23);
        let mut max_mean_23_diff = 0.0f64;
        for (c_idx, exp_v) in exp_means_23.iter().enumerate() {
            let mean: f64 = (0..nc)
                .map(|r| channels_23[r * 23 + c_idx] as f64)
                .sum::<f64>()
                / nc as f64;
            max_mean_23_diff = max_mean_23_diff.max((mean - exp_v.as_f64().expect("f")).abs());
        }
        assert!(
            max_mean_23_diff < 1e-5,
            "23ch channel_mean drift too large: {max_mean_23_diff:.3e}"
        );

        let exp_cols = golden["columns_23"].as_array().expect("columns_23");
        assert_eq!(exp_cols.len(), nc);
        let mut max_col_diff = 0.0f64;
        for (row, exp_row) in exp_cols.iter().enumerate() {
            let exp_ch = exp_row.as_array().expect("exp_row");
            assert_eq!(exp_ch.len(), 23);
            for (k, v) in exp_ch.iter().enumerate() {
                let d = (channels_23[row * 23 + k] as f64 - v.as_f64().expect("f")).abs();
                max_col_diff = max_col_diff.max(d);
            }
        }
        assert!(
            max_col_diff < 1e-5,
            "23ch per-column channel drift too large: {max_col_diff:.3e}"
        );

        // 2. 24-channel continuous intensity mode (v7-any-sensor).
        assert!(detect_continuous_intensity_scene(&scene));
        let (ch24_cont, n_ch_24) = build_channels_with_intensity_mask(&scene, true, true, true);
        assert_eq!(n_ch_24, 24);
        for r in 0..nc {
            assert_eq!(ch24_cont[r * 24 + 23], 1.0, "continuous mask col {r}");
        }
        let exp_means_24_cont = golden["channel_mean_24_continuous"]
            .as_array()
            .expect("channel_mean_24_continuous");
        assert_eq!(exp_means_24_cont.len(), 24);
        for (c_idx, exp_v) in exp_means_24_cont.iter().enumerate() {
            let mean: f64 = (0..nc)
                .map(|r| ch24_cont[r * 24 + c_idx] as f64)
                .sum::<f64>()
                / nc as f64;
            let d = (mean - exp_v.as_f64().expect("f")).abs();
            assert!(
                d < 1e-5,
                "24ch continuous mean drift at ch {c_idx}: got={mean}, exp={}, diff={d:.3e}",
                exp_v.as_f64().unwrap()
            );
        }

        // 3. 24-channel binary intensity mode (Geiger/discrete intensity zeroing + mask=0).
        let bin_pts: Vec<BevPoint> = pts
            .iter()
            .enumerate()
            .map(|(i, p)| BevPoint {
                intensity: if i % 2 == 0 { 1.0 } else { 0.0 },
                ..*p
            })
            .collect();
        let bin_scene = build_bev_scene(&bin_pts, true).expect("bin bev scene");
        assert!(!detect_continuous_intensity_scene(&bin_scene));
        let (ch24_bin, n_ch_24_bin) =
            build_channels_with_intensity_mask(&bin_scene, true, true, true);
        assert_eq!(n_ch_24_bin, 24);
        for r in 0..nc {
            assert_eq!(ch24_bin[r * 24 + 23], 0.0, "binary mask col {r}");
        }
        let exp_means_24_bin = golden["channel_mean_24_binary"]
            .as_array()
            .expect("channel_mean_24_binary");
        assert_eq!(exp_means_24_bin.len(), 24);
        for (c_idx, exp_v) in exp_means_24_bin.iter().enumerate() {
            let mean: f64 = (0..nc)
                .map(|r| ch24_bin[r * 24 + c_idx] as f64)
                .sum::<f64>()
                / nc as f64;
            let d = (mean - exp_v.as_f64().expect("f")).abs();
            assert!(
                d < 1e-5,
                "24ch binary mean drift at ch {c_idx}: got={mean}, exp={}, diff={d:.3e}",
                exp_v.as_f64().unwrap()
            );
        }
    }

    /// Optional end-to-end ONNX probability parity check against an external real LAZ + golden JSON.
    /// Supply `PCC_PARITY_MODEL_DIR`, `PCC_PARITY_LAZ`, and `PCC_PARITY_GOLDEN` env vars to run.
    #[test]
    #[ignore = "requires PCC_PARITY_MODEL_DIR, PCC_PARITY_LAZ, and PCC_PARITY_GOLDEN env vars"]
    fn real_v62_onnx_rust_python_parity() {
        let model_dir =
            PathBuf::from(std::env::var("PCC_PARITY_MODEL_DIR").expect("PCC_PARITY_MODEL_DIR"));
        let laz_path = PathBuf::from(std::env::var("PCC_PARITY_LAZ").expect("PCC_PARITY_LAZ"));
        let golden_path =
            PathBuf::from(std::env::var("PCC_PARITY_GOLDEN").expect("PCC_PARITY_GOLDEN"));
        let golden: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&golden_path).expect("read golden"))
                .expect("parse golden");

        let bundle = load_and_verify_manifest(&model_dir).expect("verify manifest");
        let scene = build_bev_scene_from_las_path(&laz_path, true).expect("bev scene");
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

    #[test]
    fn build_channels_24ch_intensity_mask_continuous_and_binary() {
        // Continuous multi-level intensity -> 24 channels, mask ch[23] == 1.0, intensity ch[1] > 0.
        let mut cont_pts = Vec::new();
        for ix in 0..20 {
            for iy in 0..20 {
                cont_pts.push(BevPoint {
                    x: 100.0 + ix as f64 * 0.10 + 0.05,
                    y: 200.0 + iy as f64 * 0.10 + 0.05,
                    z: 10.0,
                    intensity: 30.0 + ((ix * 7 + iy * 11) % 180) as f64,
                    rgb: Some([0.4, 0.5, 0.6]),
                });
            }
        }
        // Add an elevated pole/sign return in [1.5, 4.5 m] to exercise band & phys sign intensity.
        cont_pts.push(BevPoint {
            x: 100.55,
            y: 200.55,
            z: 12.2,
            intensity: 190.0,
            rgb: Some([0.9, 0.9, 0.9]),
        });
        let cont_scene = build_bev_scene(&cont_pts, true).expect("cont scene");
        let (cont_ch, cont_n) = build_channels_with_intensity_mask(&cont_scene, true, true, true);
        assert_eq!(cont_n, 24);
        assert!(cont_ch.iter().all(|v| v.is_finite()));
        for c in 0..cont_scene.columns.ix.len() {
            assert_eq!(cont_ch[c * 24 + 23], 1.0, "continuous mask must be 1.0");
        }
        assert!(
            (0..cont_scene.columns.ix.len()).any(|c| cont_ch[c * 24 + 1] > 0.0),
            "continuous ground intensity must be preserved"
        );

        // Binary {0, 1} Geiger-mode intensity -> 24 channels, mask ch[23] == 0.0 and all intensity
        // channels (1, 7, 9, 11, 13, 22) must be cleanly zeroed (matching corridor/bev.py).
        let bin_pts: Vec<BevPoint> = cont_pts
            .iter()
            .enumerate()
            .map(|(i, p)| BevPoint {
                intensity: if i % 2 == 0 { 1.0 } else { 0.0 },
                ..*p
            })
            .collect();
        let bin_scene = build_bev_scene(&bin_pts, true).expect("bin scene");
        let (bin_ch, bin_n) = build_channels_with_intensity_mask(&bin_scene, true, true, true);
        assert_eq!(bin_n, 24);
        assert!(bin_ch.iter().all(|v| v.is_finite()));
        for c in 0..bin_scene.columns.ix.len() {
            let base = c * 24;
            assert_eq!(bin_ch[base + 1], 0.0, "ground intensity must be zeroed");
            assert_eq!(bin_ch[base + 7], 0.0, "band0 intensity must be zeroed");
            assert_eq!(bin_ch[base + 9], 0.0, "band1 intensity must be zeroed");
            assert_eq!(bin_ch[base + 11], 0.0, "band2 intensity must be zeroed");
            assert_eq!(bin_ch[base + 13], 0.0, "band3 intensity must be zeroed");
            assert_eq!(bin_ch[base + 22], 0.0, "phys sign intensity must be zeroed");
            assert_eq!(bin_ch[base + 23], 0.0, "binary intensity mask must be 0.0");
        }
    }

    #[test]
    fn slice_vert_tile_input_preserves_trailing_intensity_mask_for_v7() {
        let bs = 2usize;
        let n_ch = 24usize;
        let v_in_ch = 20usize;
        let hw = 4usize;
        let mut g_input = vec![0.0f32; bs * n_ch * hw];
        for b in 0..bs {
            for c in 0..n_ch {
                for p in 0..hw {
                    g_input[(b * n_ch + c) * hw + p] = (b * 100 + c) as f32 + p as f32 * 0.01;
                }
            }
        }
        let v_in = slice_vert_tile_input(&g_input, bs, n_ch, v_in_ch, hw, true);
        assert_eq!(v_in.len(), bs * v_in_ch * hw);
        for b in 0..bs {
            // Channels 0..19 preserved verbatim (15 base + 4 RGB)
            for c in 0..19 {
                let got = v_in[(b * v_in_ch + c) * hw];
                let exp = (b * 100 + c) as f32;
                assert_eq!(got, exp, "b={b} c={c}");
            }
            // Channel 19 of vertical input must be channel 23 (intensity_mask), skipping phys 19..22!
            let got_mask = v_in[(b * v_in_ch + 19) * hw];
            let exp_mask = (b * 100 + 23) as f32;
            assert_eq!(got_mask, exp_mask, "b={b} trailing intensity_mask");
        }
    }

    #[test]
    fn parse_airborne_v7_manifest_fields() {
        let raw = r#"{
            "schema": "nilabs-corridor-onnx/v1",
            "version": "v7-any-sensor",
            "profile": "airborne",
            "ground_onnx": "corridor-ground.onnx",
            "ground_sha256": "5f782a3cd944f8eb731be622e55e2b6fad9d39fb3372029bbd6b8e52ed4e4af5",
            "ground_in_channels": 24,
            "ground_outputs": 6,
            "vert_onnx": "corridor-vert.onnx",
            "vert_sha256": "c0d263d88a2e6007f48c50978cf8a9498655beaf3d38ec89d0b6180e7ac36a62",
            "vert_in_channels": 20,
            "vert_outputs": 6,
            "include_rgb": true,
            "include_phys": true,
            "include_intensity_mask": true
        }"#;
        let m = parse_manifest_json(raw).expect("parse v7 manifest");
        assert_eq!(m.version, "v7-any-sensor");
        assert_eq!(m.profile.as_deref(), Some("airborne"));
        assert!(m.include_intensity_mask);
        assert_eq!(m.ground.in_channels, Some(24));
        assert_eq!(m.vertical.in_channels, Some(20));
    }

    #[cfg(feature = "native-ai")]
    #[test]
    fn airborne_v7_ort_inference_smoke_when_installed() {
        let Some(air_dir) = discover_native_model_dir_exact(None, ResolvedProfile::Airborne) else {
            eprintln!("Skipping airborne_v7_ort_inference_smoke_when_installed: corridor-airborne bundle not installed");
            return;
        };
        let bundle = load_and_verify_manifest(&air_dir).expect("verify airborne manifest");
        assert_eq!(bundle.manifest.profile.as_deref(), Some("airborne"));
        assert!(bundle.manifest.include_intensity_mask);
        assert_eq!(bundle.manifest.ground.in_channels, Some(24));
        assert_eq!(bundle.manifest.vertical.in_channels, Some(20));

        // Build a synthetic sparse airborne corridor (binary intensity -> auto-routes to Airborne).
        let mut pts = Vec::new();
        for ix in 0..40 {
            for iy in 0..20 {
                pts.push(BevPoint {
                    x: 500_000.0 + ix as f64 * 0.40 + 0.05,
                    y: 4_900_000.0 + iy as f64 * 0.40 + 0.05,
                    z: 100.0,
                    intensity: if (ix + iy) % 2 == 0 { 1.0 } else { 0.0 },
                    rgb: Some([0.3, 0.3, 0.3]),
                });
            }
        }
        let scene = build_bev_scene(&pts, true).expect("scene");
        let decision = detect_sensor_profile_scene(&scene, SensorProfile::Auto);
        assert_eq!(decision.profile, ResolvedProfile::Airborne);

        let (channels, n_ch) = build_channels_with_intensity_mask(
            &scene,
            bundle.manifest.include_rgb,
            bundle.manifest.include_phys,
            bundle.manifest.include_intensity_mask,
        );
        assert_eq!(n_ch, 24);
        let tiles = build_tiles(&scene);
        assert!(!tiles.is_empty());

        let cancel = AtomicBool::new(false);
        let probs = infer_tiles_onnx(
            &bundle,
            &channels,
            n_ch,
            scene.columns.ix.len(),
            &tiles,
            &cancel,
            &mut |_| {},
        )
        .expect("airborne v7 ORT inference");
        assert_eq!(probs.len(), scene.columns.ix.len() * NUM_PROBS);
        assert!(
            probs
                .iter()
                .all(|&p| p.is_finite() && (0.0..=1.0).contains(&p)),
            "all airborne v7 ORT output probabilities must be finite and in [0, 1]"
        );
    }

    #[test]
    fn nilm_manifest_fails_closed_without_or_with_expired_license_and_decrypts_in_memory() {
        use crate::license::{
            LicenseAttribution, LicenseFile, LicensePayload, DEFAULT_LICENSE_FILENAME,
            LICENSE_SCHEMA_V1,
        };
        use crate::nilm::{encrypt_nilm_bytes, sha256_bytes, NILM_FORMAT_V1};
        use ed25519_dalek::{Signer, SigningKey};

        let dir = temp_dir("nilm_integration");
        let signing_key = SigningKey::from_bytes(&[0x77u8; 32]);
        let vk_hex = hex::encode(signing_key.verifying_key().to_bytes());
        let bundle_key = [0x33u8; 32];
        let license_id = "LIC-2026-9901";
        let model_version = "corridor-v7-nilm";

        let g_plain = b"synthetic-ground-onnx-bytes-in-ram";
        let v_plain = b"synthetic-vert-onnx-bytes-in-ram";
        let g_ct = encrypt_nilm_bytes(
            g_plain,
            &bundle_key,
            &[0x01u8; 12],
            license_id,
            model_version,
            "ground",
        )
        .expect("encrypt ground");
        let v_ct = encrypt_nilm_bytes(
            v_plain,
            &bundle_key,
            &[0x02u8; 12],
            license_id,
            model_version,
            "vert",
        )
        .expect("encrypt vert");

        let g_path = dir.join("corridor-ground.nilm");
        let v_path = dir.join("corridor-vert.nilm");
        std::fs::write(&g_path, &g_ct).expect("write ground nilm");
        std::fs::write(&v_path, &v_ct).expect("write vert nilm");

        let manifest = serde_json::json!({
            "schema": "nilabs-corridor-onnx/v1",
            "version": model_version,
            "format": NILM_FORMAT_V1,
            "release_date": "2026-10-01",
            "license_id": license_id,
            "ground_plaintext_sha256": sha256_bytes(g_plain),
            "vert_plaintext_sha256": sha256_bytes(v_plain),
            "ground_component": "ground",
            "vert_component": "vert",
            "ground": { "file": "corridor-ground.nilm", "sha256": sha256_file(&g_path).expect("sha g") },
            "vertical": { "file": "corridor-vert.nilm", "sha256": sha256_file(&v_path).expect("sha v") }
        });
        std::fs::write(
            dir.join(MANIFEST_FILENAME),
            serde_json::to_string_pretty(&manifest).expect("manifest json"),
        )
        .expect("write manifest");

        // 1. Missing nilabs.lic -> fails closed.
        let err_missing = load_and_verify_manifest_with_key(&dir, &vk_hex)
            .expect_err("missing nilabs.lic must fail closed");
        assert!(
            err_missing.to_string().contains("nilabs.lic"),
            "unexpected error: {err_missing}"
        );

        let write_lic = |updates_until: &str| {
            let payload = LicensePayload {
                bundle_key_hex: hex::encode(bundle_key),
                email: "ops@northstar-survey.example".into(),
                firm_name: "Northstar Survey Co".into(),
                issued_at: "2026-01-01".into(),
                license_id: license_id.into(),
                products: vec!["corridor".into()],
                schema: LICENSE_SCHEMA_V1.into(),
                tier: "offline-workstation".into(),
                updates_until: updates_until.into(),
            };
            let canonical = serde_json::to_string(&payload).expect("canonical");
            let sig = signing_key.sign(canonical.as_bytes());
            let lic_file = LicenseFile {
                payload,
                payload_canonical: canonical,
                signature_hex: hex::encode(sig.to_bytes()),
            };
            std::fs::write(
                dir.join(DEFAULT_LICENSE_FILENAME),
                serde_json::to_string_pretty(&lic_file).expect("lic json"),
            )
            .expect("write lic");
        };

        // 2. Expired updates_until (< release_date) -> fails closed with anti-ARR message.
        write_lic("2026-09-30");
        let err_expired = load_and_verify_manifest_with_key(&dir, &vk_hex)
            .expect_err("release_date > updates_until must fail closed");
        assert!(
            err_expired.to_string().contains("update renewal"),
            "unexpected error: {err_expired}"
        );

        // 3. Valid license (updates_until >= release_date) -> verifies & decrypts strictly in RAM.
        write_lic("2026-10-01");
        let bundle =
            load_and_verify_manifest_with_key(&dir, &vk_hex).expect("valid nilabs.lic must pass");
        assert!(bundle.manifest.is_nilm());
        let lic = bundle.license.as_ref().expect("verified license attached");
        assert_eq!(lic.firm_name(), "Northstar Survey Co");
        let (dec_g, dec_v) =
            decrypt_verified_bundle_in_memory(&bundle).expect("in-memory decryption must succeed");
        assert_eq!(dec_g.as_slice(), g_plain);
        assert_eq!(dec_v.as_slice(), v_plain);

        // 4. Verify license attribution flows into DXF 999 comment header and Receipt JSON.
        let pts = vec![
            BevPoint {
                x: 100.0,
                y: 200.0,
                z: 10.0,
                intensity: 50.0,
                rgb: None,
            },
            BevPoint {
                x: 100.1,
                y: 200.0,
                z: 10.0,
                intensity: 50.0,
                rgb: None,
            },
        ];
        let scene = build_bev_scene(&pts, false).expect("scene");
        let probs = vec![0.0f32; scene.columns.ix.len() * NUM_PROBS];
        let cloud = PointCloud::demo_corridor();
        let out_dxf = dir.join("licensed.dxf");
        let out_qa = dir.join("licensed-qa.json");
        let out_grid = dir.join("licensed-asprs.bin");
        let out_receipt = dir.join("licensed.receipt.json");
        let attr = LicenseAttribution {
            licensed_to: lic.firm_name().to_string(),
            license_id: lic.license_id().to_string(),
        };
        vectorize_bev_outputs_with_license(
            &scene,
            &probs,
            &cloud,
            &out_dxf,
            &out_qa,
            &out_grid,
            &out_receipt,
            model_version,
            Some(&attr),
        )
        .expect("vectorize with license");

        let dxf_text = std::fs::read_to_string(&out_dxf).expect("read dxf");
        assert!(
            dxf_text.starts_with(
                "999\nLicensed to Northstar Survey Co (LIC-2026-9901) — North Idaho Labs\n"
            ),
            "DXF must start with 999 license attribution header"
        );
        let receipt = Receipt::verify_file_for_dxf(&out_receipt, &out_dxf).expect("verify receipt");
        assert_eq!(receipt.licensed_to.as_deref(), Some("Northstar Survey Co"));
        assert_eq!(receipt.license_id.as_deref(), Some("LIC-2026-9901"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
