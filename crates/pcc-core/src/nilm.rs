//! In-memory `.nilm` encrypted ONNX model decryptor (Layer 2).
//!
//! Wire format (matches `corridor/package_release.py` bit-for-bit):
//! - Bytes `0..5`: magic `b"NILM\x01"`
//! - Bytes `5..17`: 12-byte ChaCha20-Poly1305 nonce
//! - Bytes `17..`: ciphertext + 16-byte Poly1305 authentication tag
//! - AAD: `"{license_id}|{model_version}|{component}"` as UTF-8 bytes
//!
//! Decrypted ONNX bytes are returned in `Zeroizing<Vec<u8>>` so plaintext model
//! weights are wiped from RAM on drop and never written to disk.

use crate::license::{
    active_verifying_key_hex, discover_and_verify_license_with_key,
    try_load_verified_license_with_key, VerifiedLicense,
};
use crate::qa::sha256_file;
use crate::sensor_profile::MANIFEST_FILENAME;
use crate::{PccError, Result};
use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{ChaCha20Poly1305, Key, Nonce};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use zeroize::Zeroizing;

pub const DEFAULT_GROUND_ONNX: &str = "corridor-ground.onnx";
pub const DEFAULT_VERT_ONNX: &str = "corridor-vert.onnx";
pub const NILM_MAGIC: &[u8; 5] = b"NILM\x01";
pub const NILM_NONCE_LEN: usize = 12;
pub const NILM_HEADER_LEN: usize = NILM_MAGIC.len() + NILM_NONCE_LEN;
pub const NILM_TAG_LEN: usize = 16;
pub const NILM_FORMAT_V1: &str = "nilm-v1";

/// Build the canonical UTF-8 AAD string binding ciphertext to license, model version, and head.
pub fn build_nilm_aad(license_id: &str, model_version: &str, component: &str) -> String {
    format!("{license_id}|{model_version}|{component}")
}

/// Encrypt raw ONNX bytes into the `.nilm` v1 wire format using an explicit 12-byte nonce.
pub fn encrypt_nilm_bytes(
    plaintext: &[u8],
    key: &[u8; 32],
    nonce: &[u8; NILM_NONCE_LEN],
    license_id: &str,
    model_version: &str,
    component: &str,
) -> Result<Vec<u8>> {
    let cipher = ChaCha20Poly1305::new(Key::from_slice(key));
    let aad = build_nilm_aad(license_id, model_version, component);
    let ciphertext = cipher
        .encrypt(
            Nonce::from_slice(nonce),
            Payload {
                msg: plaintext,
                aad: aad.as_bytes(),
            },
        )
        .map_err(|_| PccError::InvalidData("Failed to encrypt .nilm model payload".into()))?;

    let mut out = Vec::with_capacity(NILM_HEADER_LEN + ciphertext.len());
    out.extend_from_slice(NILM_MAGIC);
    out.extend_from_slice(nonce);
    out.extend_from_slice(&ciphertext);
    Ok(out)
}

/// Decrypt a `.nilm` v1 buffer strictly in memory into a `Zeroizing<Vec<u8>>`.
pub fn decrypt_nilm_bytes(
    data: &[u8],
    key: &[u8; 32],
    license_id: &str,
    model_version: &str,
    component: &str,
) -> Result<Zeroizing<Vec<u8>>> {
    if data.len() < NILM_HEADER_LEN + NILM_TAG_LEN {
        return Err(PccError::InvalidData(format!(
            "Truncated .nilm model ({} bytes, minimum {})",
            data.len(),
            NILM_HEADER_LEN + NILM_TAG_LEN
        )));
    }
    if &data[..NILM_MAGIC.len()] != NILM_MAGIC {
        return Err(PccError::InvalidData(
            "Invalid .nilm magic header (expected NILM\\x01)".into(),
        ));
    }

    let nonce = Nonce::from_slice(&data[NILM_MAGIC.len()..NILM_HEADER_LEN]);
    let ciphertext = &data[NILM_HEADER_LEN..];
    let aad = build_nilm_aad(license_id, model_version, component);
    let cipher = ChaCha20Poly1305::new(Key::from_slice(key));

    let plaintext = cipher
        .decrypt(
            nonce,
            Payload {
                msg: ciphertext,
                aad: aad.as_bytes(),
            },
        )
        .map_err(|_| {
            PccError::InvalidData(format!(
                "Failed to decrypt .nilm {component} model (invalid license key, AAD, or corrupted ciphertext)"
            ))
        })?;

    Ok(Zeroizing::new(plaintext))
}

/// Compute lowercase hex SHA-256 of an in-memory byte slice.
pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

/// Strictly verify the lowercase hex SHA-256 of decrypted in-memory bytes.
pub fn verify_sha256_bytes(bytes: &[u8], expected: &str, label: &str) -> Result<()> {
    let expected_norm = expected.trim().to_ascii_lowercase();
    if expected_norm.len() != 64 || !expected_norm.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(PccError::InvalidData(format!(
            "Invalid plaintext SHA-256 in model-manifest.json for {label}: {expected:?}"
        )));
    }
    let actual = sha256_bytes(bytes);
    if actual != expected_norm {
        return Err(PccError::InvalidData(format!(
            "Plaintext SHA-256 mismatch for {label}: expected {expected_norm}, got {actual}"
        )));
    }
    Ok(())
}

/// Read an encrypted `.nilm` file from disk, decrypt strictly in RAM, and optionally verify
/// the decrypted plaintext SHA-256. Plaintext bytes are never written to disk.
pub fn decrypt_nilm_file(
    path: &Path,
    key: &[u8; 32],
    license_id: &str,
    model_version: &str,
    component: &str,
    expected_plaintext_sha256: Option<&str>,
) -> Result<Zeroizing<Vec<u8>>> {
    let ciphertext = std::fs::read(path)?;
    let plaintext = decrypt_nilm_bytes(&ciphertext, key, license_id, model_version, component)?;
    if let Some(expected_sha) = expected_plaintext_sha256 {
        verify_sha256_bytes(&plaintext, expected_sha, component)?;
    }
    Ok(plaintext)
}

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

/// Parsed `model-manifest.json` describing a native ONNX or `.nilm` encrypted corridor bundle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelManifest {
    #[serde(default)]
    pub schema: String,
    #[serde(default = "default_manifest_version")]
    pub version: String,
    #[serde(default)]
    pub profile: Option<String>,
    #[serde(default)]
    pub format: Option<String>,
    #[serde(default)]
    pub release_date: Option<String>,
    #[serde(default)]
    pub license_id: Option<String>,
    /// Optional SHA-256 hash of the canonical BEV feature specification (`pcc_features::FEATURE_SPEC_HASH`).
    /// Legacy manifests omitting this field are accepted with a warning; a mismatched or non-string value is a hard error.
    #[serde(default, deserialize_with = "deserialize_present_string")]
    pub feature_spec_hash: Option<String>,
    #[serde(default)]
    pub ground_plaintext_sha256: Option<String>,
    #[serde(default)]
    pub vert_plaintext_sha256: Option<String>,
    #[serde(default)]
    pub ground_component: Option<String>,
    #[serde(default)]
    pub vert_component: Option<String>,
    #[serde(default)]
    pub topo_head_plaintext_sha256: Option<String>,
    #[serde(default)]
    pub topo_head_component: Option<String>,
    #[serde(default)]
    pub airborne_plaintext_sha256: Option<String>,
    #[serde(default)]
    pub airborne_component: Option<String>,
    #[serde(default = "default_true")]
    pub include_rgb: bool,
    #[serde(default = "default_true")]
    pub include_phys: bool,
    #[serde(default)]
    pub include_intensity_mask: bool,
    /// True when ONNX graphs already include Softmax (ground) / Sigmoid (vertical) outputs
    /// (always true for `nilabs-corridor-onnx/v1`).
    #[serde(default = "default_true")]
    pub outputs_are_probabilities: bool,
    pub ground: OnnxModelEntry,
    pub vertical: OnnxModelEntry,
    #[serde(default)]
    pub topo_head: Option<OnnxModelEntry>,
    #[serde(default)]
    pub airborne: Option<OnnxModelEntry>,
}

fn default_manifest_version() -> String {
    "corridor-native-onnx".to_string()
}

fn default_true() -> bool {
    true
}

/// Rejects explicit `null` or non-string JSON values when `feature_spec_hash` is present,
/// while `#[serde(default)]` still yields `None` when the key is omitted in legacy manifests.
fn deserialize_present_string<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    String::deserialize(deserializer).map(Some)
}

impl ModelManifest {
    /// True when this manifest points to `.nilm` encrypted ONNX model weights.
    pub fn is_nilm(&self) -> bool {
        self.format.as_deref() == Some(NILM_FORMAT_V1)
            || self.ground.file.ends_with(".nilm")
            || self.vertical.file.ends_with(".nilm")
    }
}

/// Verified local ONNX / `.nilm` model bundle ready for inference.
#[derive(Debug, Clone)]
pub struct VerifiedModelBundle {
    pub dir: PathBuf,
    pub manifest: ModelManifest,
    pub ground_path: PathBuf,
    pub vertical_path: PathBuf,
    pub topo_head_path: Option<PathBuf>,
    pub airborne_path: Option<PathBuf>,
    pub license: Option<VerifiedLicense>,
}

/// Parse `model-manifest.json` (accepting canonical nested or flat Track A schemas).
pub(crate) fn parse_manifest_json(raw: &str) -> Result<ModelManifest> {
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
    let opt_str = |k: &str| val.get(k).and_then(|v| v.as_str()).map(String::from);
    let profile = opt_str("profile");
    let format = opt_str("format");
    let release_date = opt_str("release_date");
    let license_id = opt_str("license_id");
    let feature_spec_hash = match val.get("feature_spec_hash") {
        None => None,
        Some(serde_json::Value::String(s)) => Some(s.clone()),
        Some(other) => {
            return Err(PccError::InvalidData(format!(
                "model-manifest.json field `feature_spec_hash` must be a string, got {other}"
            )));
        }
    };
    let ground_plaintext_sha256 = opt_str("ground_plaintext_sha256");
    let vert_plaintext_sha256 = opt_str("vert_plaintext_sha256");
    let ground_component = opt_str("ground_component");
    let vert_component = opt_str("vert_component");
    let topo_head_plaintext_sha256 = opt_str("topo_head_plaintext_sha256");
    let topo_head_component = opt_str("topo_head_component");
    let airborne_plaintext_sha256 = opt_str("airborne_plaintext_sha256");
    let airborne_component = opt_str("airborne_component");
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
    let include_intensity_mask = val
        .get("include_intensity_mask")
        .or_else(|| val.get("intensity_mask"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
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

    let parse_opt_entry = |prefix: &str, nested_key: &str| -> Option<OnnxModelEntry> {
        let nested = models_obj.get(nested_key);
        let file = nested
            .and_then(|o| o.get("file").or_else(|| o.get("filename")))
            .or_else(|| val.get(format!("{prefix}_file")))
            .or_else(|| val.get(format!("{prefix}_onnx")))
            .and_then(|v| v.as_str())?
            .to_string();
        let sha256 = nested
            .and_then(|o| o.get("sha256"))
            .or_else(|| val.get(format!("{prefix}_sha256")))
            .and_then(|v| v.as_str())?
            .to_string();
        let in_channels = nested
            .and_then(|o| o.get("in_channels"))
            .or_else(|| val.get(format!("{prefix}_in_channels")))
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);
        let out_channels = nested
            .and_then(|o| o.get("out_channels").or_else(|| o.get("outputs")))
            .or_else(|| val.get(format!("{prefix}_outputs")))
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);
        Some(OnnxModelEntry {
            file,
            sha256,
            in_channels,
            out_channels,
        })
    };
    let topo_head = parse_opt_entry("topo_head", "topo_head");
    let airborne = parse_opt_entry("airborne", "airborne");

    Ok(ModelManifest {
        schema,
        version,
        profile,
        format,
        release_date,
        license_id,
        feature_spec_hash,
        ground_plaintext_sha256,
        vert_plaintext_sha256,
        ground_component,
        vert_component,
        topo_head_plaintext_sha256,
        topo_head_component,
        airborne_plaintext_sha256,
        airborne_component,
        include_rgb,
        include_phys,
        include_intensity_mask,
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
        topo_head,
        airborne,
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

/// Verify a manifest's optional `feature_spec_hash` against `pcc_features::FEATURE_SPEC_HASH`.
///
/// - If `manifest_hash` is `None` (legacy manifest), logs a clear warning to stderr and returns `Ok(())`.
/// - If `manifest_hash` is `Some(h)` and does not match `pcc_features::FEATURE_SPEC_HASH` (case-insensitive,
///   whitespace-trimmed), returns a hard `PccError::InvalidData` error.
pub fn verify_feature_spec_hash(manifest_hash: Option<&str>, model_version: &str) -> Result<()> {
    match manifest_hash {
        None => {
            eprintln!(
                "[pcc-native] WARNING: model-manifest.json for {:?} omits `feature_spec_hash`; accepting legacy manifest without feature-spec verification (expected {}).",
                model_version,
                pcc_features::FEATURE_SPEC_HASH
            );
            Ok(())
        }
        Some(raw) => {
            let got = raw.trim().to_ascii_lowercase();
            if got != pcc_features::FEATURE_SPEC_HASH {
                return Err(PccError::InvalidData(format!(
                    "feature_spec_hash mismatch for {:?}: manifest specifies {:?}, expected {}",
                    model_version,
                    raw,
                    pcc_features::FEATURE_SPEC_HASH
                )));
            }
            Ok(())
        }
    }
}

/// Load `model-manifest.json` from `model_dir` and verify SHA-256 of both model files.
/// For `.nilm` encrypted bundles, also discovers and verifies `nilabs.lic` against the
/// active Ed25519 verifying key and anti-ARR `release_date <= updates_until` rule.
pub fn load_and_verify_manifest(model_dir: &Path) -> Result<VerifiedModelBundle> {
    let vk = active_verifying_key_hex();
    load_and_verify_manifest_with_key(model_dir, &vk)
}

/// Same as `load_and_verify_manifest`, using an explicit Ed25519 verifying key hex.
pub fn load_and_verify_manifest_with_key(
    model_dir: &Path,
    verifying_key_hex: &str,
) -> Result<VerifiedModelBundle> {
    let manifest_path = model_dir.join(MANIFEST_FILENAME);
    if !manifest_path.is_file() {
        return Err(PccError::EngineUnavailable(format!(
            "No native model manifest found at {}",
            manifest_path.display()
        )));
    }
    let raw = std::fs::read_to_string(&manifest_path)?;
    let manifest = parse_manifest_json(&raw)?;
    verify_feature_spec_hash(manifest.feature_spec_hash.as_deref(), &manifest.version)?;
    validate_safe_rel_filename(&manifest.ground.file)?;
    validate_safe_rel_filename(&manifest.vertical.file)?;

    let ground_path = model_dir.join(&manifest.ground.file);
    let vertical_path = model_dir.join(&manifest.vertical.file);
    verify_sha256_strict(&ground_path, &manifest.ground.sha256, "ground")?;
    verify_sha256_strict(&vertical_path, &manifest.vertical.sha256, "vertical")?;

    let topo_head_path = match manifest.topo_head.as_ref() {
        Some(entry) => {
            validate_safe_rel_filename(&entry.file)?;
            let p = model_dir.join(&entry.file);
            verify_sha256_strict(&p, &entry.sha256, "topo_head")?;
            Some(p)
        }
        None => None,
    };
    let airborne_path = match manifest.airborne.as_ref() {
        Some(entry) => {
            validate_safe_rel_filename(&entry.file)?;
            let p = model_dir.join(&entry.file);
            verify_sha256_strict(&p, &entry.sha256, "airborne")?;
            Some(p)
        }
        None => None,
    };

    let license = if manifest.is_nilm() {
        let lic = discover_and_verify_license_with_key(
            model_dir,
            verifying_key_hex,
            manifest.release_date.as_deref(),
        )?;
        if let Some(expected_id) = manifest.license_id.as_deref() {
            if expected_id != lic.license_id() {
                return Err(PccError::InvalidData(format!(
                    "License ID mismatch: bundle requires {:?}, nilabs.lic is {:?}",
                    expected_id,
                    lic.license_id()
                )));
            }
        }
        Some(lic)
    } else {
        try_load_verified_license_with_key(
            model_dir,
            verifying_key_hex,
            manifest.release_date.as_deref(),
        )
    };

    Ok(VerifiedModelBundle {
        dir: model_dir.to_path_buf(),
        manifest,
        ground_path,
        vertical_path,
        topo_head_path,
        airborne_path,
        license,
    })
}

/// Decrypted in-memory `(ground_onnx_bytes, vert_onnx_bytes)` pair wiped on drop.
pub type DecryptedModelPair = (Zeroizing<Vec<u8>>, Zeroizing<Vec<u8>>);

/// Decrypt a verified `.nilm` model bundle strictly in memory (`Zeroizing<Vec<u8>>`).
/// Plaintext ONNX bytes are never written to disk and are wiped on drop.
pub fn decrypt_verified_bundle_in_memory(
    bundle: &VerifiedModelBundle,
) -> Result<DecryptedModelPair> {
    let lic = bundle.license.as_ref().ok_or_else(|| {
        PccError::InvalidData("Missing verified nilabs.lic for encrypted .nilm model bundle".into())
    })?;
    let license_id = bundle
        .manifest
        .license_id
        .as_deref()
        .unwrap_or_else(|| lic.license_id());
    let g_comp = bundle
        .manifest
        .ground_component
        .as_deref()
        .unwrap_or("ground");
    let v_comp = bundle.manifest.vert_component.as_deref().unwrap_or("vert");
    let ground = decrypt_nilm_file(
        &bundle.ground_path,
        lic.bundle_key(),
        license_id,
        &bundle.manifest.version,
        g_comp,
        bundle.manifest.ground_plaintext_sha256.as_deref(),
    )?;
    let vert = decrypt_nilm_file(
        &bundle.vertical_path,
        lic.bundle_key(),
        license_id,
        &bundle.manifest.version,
        v_comp,
        bundle.manifest.vert_plaintext_sha256.as_deref(),
    )?;
    Ok((ground, vert))
}

/// Decrypt an optional component (e.g. `topo_head.nilm` or `airborne-v1.nilm`) strictly in memory.
pub fn decrypt_optional_component_in_memory(
    bundle: &VerifiedModelBundle,
    path: &Path,
    default_component: &str,
    component_override: Option<&str>,
    expected_plaintext_sha256: Option<&str>,
) -> Result<Zeroizing<Vec<u8>>> {
    let lic = bundle.license.as_ref().ok_or_else(|| {
        PccError::InvalidData("Missing verified nilabs.lic for encrypted .nilm model bundle".into())
    })?;
    let license_id = bundle
        .manifest
        .license_id
        .as_deref()
        .unwrap_or_else(|| lic.license_id());
    let component = component_override.unwrap_or(default_component);
    decrypt_nilm_file(
        path,
        lic.bundle_key(),
        license_id,
        &bundle.manifest.version,
        component,
        expected_plaintext_sha256,
    )
}

/// Decrypt optional `topo_head.nilm` from a verified bundle into `Zeroizing<Vec<u8>>`.
pub fn decrypt_topo_head_in_memory(
    bundle: &VerifiedModelBundle,
) -> Result<Option<Zeroizing<Vec<u8>>>> {
    let Some(path) = bundle.topo_head_path.as_deref() else {
        return Ok(None);
    };
    let bytes = decrypt_optional_component_in_memory(
        bundle,
        path,
        "topo_head",
        bundle.manifest.topo_head_component.as_deref(),
        bundle.manifest.topo_head_plaintext_sha256.as_deref(),
    )?;
    Ok(Some(bytes))
}

/// Decrypt optional `airborne-v1.nilm` from a verified bundle into `Zeroizing<Vec<u8>>`.
pub fn decrypt_airborne_in_memory(
    bundle: &VerifiedModelBundle,
) -> Result<Option<Zeroizing<Vec<u8>>>> {
    let Some(path) = bundle.airborne_path.as_deref() else {
        return Ok(None);
    };
    let bytes = decrypt_optional_component_in_memory(
        bundle,
        path,
        "airborne",
        bundle.manifest.airborne_component.as_deref(),
        bundle.manifest.airborne_plaintext_sha256.as_deref(),
    )?;
    Ok(Some(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nilm_encrypt_decrypt_roundtrip() {
        let key = [0x11u8; 32];
        let nonce = [0x22u8; 12];
        let plaintext = b"fake-onnx-protobuf-weights-payload";
        let ct = encrypt_nilm_bytes(
            plaintext,
            &key,
            &nonce,
            "LIC-2026-0001",
            "corridor-v7-nilm",
            "ground",
        )
        .expect("encrypt");
        assert_eq!(&ct[..5], NILM_MAGIC);
        assert_eq!(&ct[5..17], &nonce);

        let dec = decrypt_nilm_bytes(&ct, &key, "LIC-2026-0001", "corridor-v7-nilm", "ground")
            .expect("decrypt");
        assert_eq!(dec.as_slice(), plaintext);
    }

    #[test]
    fn nilm_rejects_wrong_key() {
        let key = [0x11u8; 32];
        let wrong_key = [0x99u8; 32];
        let nonce = [0x22u8; 12];
        let ct =
            encrypt_nilm_bytes(b"weights", &key, &nonce, "LIC-1", "v1", "ground").expect("encrypt");
        let err = decrypt_nilm_bytes(&ct, &wrong_key, "LIC-1", "v1", "ground")
            .expect_err("wrong key must fail");
        assert!(err.to_string().contains("Failed to decrypt .nilm"), "{err}");
    }

    #[test]
    fn nilm_rejects_wrong_aad_license_version_or_component() {
        let key = [0x11u8; 32];
        let nonce = [0x22u8; 12];
        let ct =
            encrypt_nilm_bytes(b"weights", &key, &nonce, "LIC-1", "v1", "ground").expect("encrypt");
        assert!(decrypt_nilm_bytes(&ct, &key, "LIC-2", "v1", "ground").is_err());
        assert!(decrypt_nilm_bytes(&ct, &key, "LIC-1", "v2", "ground").is_err());
        assert!(decrypt_nilm_bytes(&ct, &key, "LIC-1", "v1", "vert").is_err());
    }

    #[test]
    fn nilm_rejects_truncated_and_bad_magic() {
        let key = [0x11u8; 32];
        let err_short = decrypt_nilm_bytes(b"NILM\x01short", &key, "LIC-1", "v1", "ground")
            .expect_err("truncated must fail");
        assert!(
            err_short.to_string().contains("Truncated .nilm"),
            "{err_short}"
        );

        let mut bad_magic = vec![0u8; NILM_HEADER_LEN + NILM_TAG_LEN + 8];
        bad_magic[..5].copy_from_slice(b"BAD!\x01");
        let err_magic = decrypt_nilm_bytes(&bad_magic, &key, "LIC-1", "v1", "ground")
            .expect_err("bad magic must fail");
        assert!(
            err_magic.to_string().contains("Invalid .nilm magic"),
            "{err_magic}"
        );
    }

    #[test]
    fn feature_spec_hash_verification_accepts_legacy_and_exact_and_rejects_mismatch() {
        // Legacy manifest omitting feature_spec_hash -> accepted (with stderr warning).
        verify_feature_spec_hash(None, "v6.2-legacy").expect("omitted hash allowed for legacy");

        // Exact match (and uppercase/whitespace normalization) -> accepted.
        verify_feature_spec_hash(Some(pcc_features::FEATURE_SPEC_HASH), "v7-current")
            .expect("matching hash must pass");
        let upper = format!(
            "  {}  ",
            pcc_features::FEATURE_SPEC_HASH.to_ascii_uppercase()
        );
        verify_feature_spec_hash(Some(&upper), "v7-upper")
            .expect("case-insensitive trimmed hash must pass");

        // Mismatched hash -> hard error.
        let err = verify_feature_spec_hash(
            Some("deadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeef"),
            "v7-stale",
        )
        .expect_err("mismatched hash must fail");
        assert!(
            err.to_string().contains("feature_spec_hash mismatch"),
            "{err}"
        );

        // Explicit empty string -> hard error (not treated as legacy omitted).
        let err_empty =
            verify_feature_spec_hash(Some(""), "v7-empty").expect_err("empty hash must fail");
        assert!(
            err_empty.to_string().contains("feature_spec_hash mismatch"),
            "{err_empty}"
        );
    }

    #[test]
    fn parse_manifest_rejects_null_and_non_string_feature_spec_hash() {
        let null_raw = r#"{
            "schema": "nilabs-corridor-onnx/v1",
            "version": "v7-null-hash",
            "feature_spec_hash": null,
            "ground_onnx": "corridor-ground.onnx",
            "ground_sha256": "5f782a3cd944f8eb731be622e55e2b6fad9d39fb3372029bbd6b8e52ed4e4af5",
            "vert_onnx": "corridor-vert.onnx",
            "vert_sha256": "c0d263d88a2e6007f48c50978cf8a9498655beaf3d38ec89d0b6180e7ac36a62"
        }"#;
        let err_null = parse_manifest_json(null_raw).expect_err("null feature_spec_hash must fail");
        assert!(
            err_null.to_string().contains("feature_spec_hash"),
            "{err_null}"
        );

        let num_raw = r#"{
            "schema": "nilabs-corridor-onnx/v1",
            "version": "v7-num-hash",
            "feature_spec_hash": 12345,
            "ground_onnx": "corridor-ground.onnx",
            "ground_sha256": "5f782a3cd944f8eb731be622e55e2b6fad9d39fb3372029bbd6b8e52ed4e4af5",
            "vert_onnx": "corridor-vert.onnx",
            "vert_sha256": "c0d263d88a2e6007f48c50978cf8a9498655beaf3d38ec89d0b6180e7ac36a62"
        }"#;
        let err_num =
            parse_manifest_json(num_raw).expect_err("numeric feature_spec_hash must fail");
        assert!(
            err_num.to_string().contains("feature_spec_hash"),
            "{err_num}"
        );
    }

    #[test]
    fn load_and_verify_manifest_enforces_feature_spec_hash() {
        struct CleanupDir(PathBuf);
        impl Drop for CleanupDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir = std::env::temp_dir().join(format!("pcc_nilm_spec_hash_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let _guard = CleanupDir(dir.clone());
        let g_bytes = b"dummy-ground-onnx";
        let v_bytes = b"dummy-vert-onnx";
        std::fs::write(dir.join(DEFAULT_GROUND_ONNX), g_bytes).expect("write g");
        std::fs::write(dir.join(DEFAULT_VERT_ONNX), v_bytes).expect("write v");
        let g_sha = sha256_bytes(g_bytes);
        let v_sha = sha256_bytes(v_bytes);

        // 1. Matching feature_spec_hash passes.
        let good_manifest = serde_json::json!({
            "schema": "nilabs-corridor-onnx/v1",
            "version": "test-spec-ok",
            "feature_spec_hash": pcc_features::FEATURE_SPEC_HASH,
            "ground_onnx": DEFAULT_GROUND_ONNX,
            "ground_sha256": g_sha,
            "vert_onnx": DEFAULT_VERT_ONNX,
            "vert_sha256": v_sha
        });
        std::fs::write(
            dir.join(MANIFEST_FILENAME),
            serde_json::to_string_pretty(&good_manifest).unwrap(),
        )
        .expect("write good manifest");
        let verified = load_and_verify_manifest(&dir).expect("matching feature_spec_hash passes");
        assert_eq!(
            verified.manifest.feature_spec_hash.as_deref(),
            Some(pcc_features::FEATURE_SPEC_HASH)
        );

        // 2. Mismatched feature_spec_hash fails hard.
        let bad_manifest = serde_json::json!({
            "schema": "nilabs-corridor-onnx/v1",
            "version": "test-spec-bad",
            "feature_spec_hash": "0000000000000000000000000000000000000000000000000000000000000000",
            "ground_onnx": DEFAULT_GROUND_ONNX,
            "ground_sha256": g_sha,
            "vert_onnx": DEFAULT_VERT_ONNX,
            "vert_sha256": v_sha
        });
        std::fs::write(
            dir.join(MANIFEST_FILENAME),
            serde_json::to_string_pretty(&bad_manifest).unwrap(),
        )
        .expect("write bad manifest");
        let err = load_and_verify_manifest(&dir).expect_err("mismatched feature_spec_hash fails");
        assert!(
            err.to_string().contains("feature_spec_hash mismatch"),
            "{err}"
        );
    }

    #[test]
    fn manifest_parses_and_decrypts_optional_topo_and_airborne_nilm() {
        use crate::license::{LicenseFile, LicensePayload, LICENSE_SCHEMA_V1};
        use ed25519_dalek::{Signer, SigningKey};

        struct CleanupDir(PathBuf);
        impl Drop for CleanupDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir =
            std::env::temp_dir().join(format!("pcc_nilm_opt_components_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let _guard = CleanupDir(dir.clone());

        let bundle_key = [0xABu8; 32];
        let nonce = [0x22u8; 12];
        let signing_key = SigningKey::from_bytes(&[0x42u8; 32]);
        let verifying_key_hex = hex::encode(signing_key.verifying_key().to_bytes());
        let payload = LicensePayload {
            bundle_key_hex: hex::encode(bundle_key),
            email: "ops@unified.example".into(),
            firm_name: "Unified Survey Co".into(),
            issued_at: "2026-12-30".into(),
            license_id: "LIC-UNIFIED-001".into(),
            products: vec!["corridor".into()],
            schema: LICENSE_SCHEMA_V1.into(),
            tier: "offline-workstation".into(),
            updates_until: "2027-12-31".into(),
        };
        let payload_canonical = serde_json::to_string(&payload).expect("canonical json");
        let sig = signing_key.sign(payload_canonical.as_bytes());
        let lic_file = LicenseFile {
            payload,
            payload_canonical,
            signature_hex: hex::encode(sig.to_bytes()),
        };
        std::fs::write(
            dir.join("nilabs.lic"),
            serde_json::to_string_pretty(&lic_file).unwrap(),
        )
        .expect("write lic");

        let mk_ct = |pt: &[u8], comp: &str| {
            encrypt_nilm_bytes(pt, &bundle_key, &nonce, "LIC-UNIFIED-001", "v6.3", comp)
                .expect("encrypt")
        };
        let g_pt = b"ground-onnx-bytes";
        let v_pt = b"vert-onnx-bytes";
        let t_pt = b"topo-onnx-bytes";
        let a_pt = b"airborne-onnx-bytes";

        let g_ct = mk_ct(g_pt, "ground");
        let v_ct = mk_ct(v_pt, "vert");
        let t_ct = mk_ct(t_pt, "topo_head");
        let a_ct = mk_ct(a_pt, "airborne");

        std::fs::write(dir.join("corridor-ground.nilm"), &g_ct).expect("write g");
        std::fs::write(dir.join("corridor-vert.nilm"), &v_ct).expect("write v");
        std::fs::write(dir.join("topo_head.nilm"), &t_ct).expect("write t");
        std::fs::write(dir.join("airborne-v1.nilm"), &a_ct).expect("write a");

        let manifest = serde_json::json!({
            "schema": "nilabs-corridor-onnx/v1",
            "format": NILM_FORMAT_V1,
            "version": "v6.3",
            "release_date": "2026-12-30",
            "license_id": "LIC-UNIFIED-001",
            "ground": { "file": "corridor-ground.nilm", "sha256": sha256_bytes(&g_ct) },
            "vertical": { "file": "corridor-vert.nilm", "sha256": sha256_bytes(&v_ct) },
            "topo_head": { "file": "topo_head.nilm", "sha256": sha256_bytes(&t_ct) },
            "airborne": { "file": "airborne-v1.nilm", "sha256": sha256_bytes(&a_ct) },
            "ground_plaintext_sha256": sha256_bytes(g_pt),
            "vert_plaintext_sha256": sha256_bytes(v_pt),
            "topo_head_plaintext_sha256": sha256_bytes(t_pt),
            "airborne_plaintext_sha256": sha256_bytes(a_pt),
            "ground_component": "ground",
            "vert_component": "vert",
            "topo_head_component": "topo_head",
            "airborne_component": "airborne"
        });
        std::fs::write(
            dir.join(MANIFEST_FILENAME),
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .expect("write manifest");

        let verified = load_and_verify_manifest_with_key(&dir, &verifying_key_hex)
            .expect("verify unified bundle");
        assert!(verified.topo_head_path.is_some());
        assert!(verified.airborne_path.is_some());
        assert_eq!(
            decrypt_topo_head_in_memory(&verified)
                .expect("decrypt topo")
                .expect("some topo")
                .as_slice(),
            t_pt
        );
        assert_eq!(
            decrypt_airborne_in_memory(&verified)
                .expect("decrypt airborne")
                .expect("some airborne")
                .as_slice(),
            a_pt
        );

        // Wrong component AAD must fail decryption.
        assert!(decrypt_optional_component_in_memory(
            &verified,
            verified.topo_head_path.as_deref().unwrap(),
            "wrong_comp",
            Some("wrong_comp"),
            None,
        )
        .is_err());

        // Tampered optional topo_head.nilm must fail SHA-256 verification.
        let mut bad_t = t_ct.clone();
        *bad_t.last_mut().unwrap() ^= 0xFF;
        std::fs::write(dir.join("topo_head.nilm"), &bad_t).expect("write bad t");
        let err = load_and_verify_manifest_with_key(&dir, &verifying_key_hex)
            .expect_err("tampered topo_head.nilm must fail");
        assert!(err.to_string().contains("SHA-256 mismatch"), "{err}");
    }
}
