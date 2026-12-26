//! Offline Ed25519-signed workstation license verification (`nilabs.lic`, Layer 1).
//!
//! Enforces the anti-ARR perpetual offline rule: models released on or before
//! `updates_until` work offline forever, while newer model releases require an
//! update renewal. Never embeds or writes any private signing key.

use crate::{PccError, Result};
use ed25519_dalek::{Signature, VerifyingKey};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use zeroize::Zeroizing;

pub const LICENSE_SCHEMA_V1: &str = "nilabs-license/v1";
pub const DEFAULT_LICENSE_FILENAME: &str = "nilabs.lic";
pub const ENV_VERIFYING_KEY_HEX: &str = "NILABS_VERIFYING_KEY_HEX";
pub const ENV_LICENSE_PATH: &str = "NILABS_LICENSE_PATH";

/// Production Ed25519 verifying (public) key hex for North Idaho Labs `nilabs.lic` verification.
/// May be overridden at runtime via the `NILABS_VERIFYING_KEY_HEX` environment variable for testing.
pub const DEFAULT_VERIFYING_KEY_HEX: &str =
    "876e18281bdc658d8935ee9761aff6fd13e3ab7ec2e8e213b4ac3ec1e3925a69";

/// Signed payload inside `nilabs.lic` (matches `corridor/package_release.py` bit-for-bit).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LicensePayload {
    pub bundle_key_hex: String,
    pub email: String,
    pub firm_name: String,
    pub issued_at: String,
    pub license_id: String,
    pub products: Vec<String>,
    pub schema: String,
    pub tier: String,
    pub updates_until: String,
}

/// On-disk JSON envelope for `nilabs.lic`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LicenseFile {
    pub payload: LicensePayload,
    pub payload_canonical: String,
    pub signature_hex: String,
}

/// Non-secret license attribution metadata embedded into DXF headers, receipts, and UI badges.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LicenseAttribution {
    pub licensed_to: String,
    pub license_id: String,
}

impl LicenseAttribution {
    /// DXF `999` header comment text.
    pub fn dxf_comment(&self) -> String {
        format!(
            "Licensed to {} ({}) — North Idaho Labs",
            self.licensed_to, self.license_id
        )
    }

    /// UI badge label for the Native ONNX card.
    pub fn badge_label(&self) -> String {
        format!("Licensed to: {} ({})", self.licensed_to, self.license_id)
    }
}

/// Cryptographically verified offline license with zeroized 32-byte bundle decryption key.
#[derive(Debug, Clone)]
pub struct VerifiedLicense {
    pub payload: LicensePayload,
    bundle_key: Zeroizing<[u8; 32]>,
}

impl VerifiedLicense {
    pub fn bundle_key(&self) -> &[u8; 32] {
        &self.bundle_key
    }

    pub fn license_id(&self) -> &str {
        &self.payload.license_id
    }

    pub fn firm_name(&self) -> &str {
        &self.payload.firm_name
    }

    pub fn attribution(&self) -> LicenseAttribution {
        LicenseAttribution {
            licensed_to: self.payload.firm_name.clone(),
            license_id: self.payload.license_id.clone(),
        }
    }
}

/// Return the active Ed25519 public verifying key hex (`NILABS_VERIFYING_KEY_HEX` or default).
pub fn active_verifying_key_hex() -> String {
    match std::env::var(ENV_VERIFYING_KEY_HEX) {
        Ok(val) if !val.trim().is_empty() => val.trim().to_string(),
        _ => DEFAULT_VERIFYING_KEY_HEX.to_string(),
    }
}

fn decode_hex_array<const N: usize>(raw_hex: &str, label: &str) -> Result<[u8; N]> {
    let bytes = hex::decode(raw_hex.trim())
        .map_err(|e| PccError::InvalidData(format!("Invalid hex for {label}: {e}")))?;
    if bytes.len() != N {
        return Err(PccError::InvalidData(format!(
            "Invalid length for {label}: expected {N} bytes, got {}",
            bytes.len()
        )));
    }
    let mut out = [0u8; N];
    out.copy_from_slice(&bytes);
    Ok(out)
}

fn validate_iso_date(date: &str, label: &str) -> Result<()> {
    let b = date.as_bytes();
    let ok = b.len() == 10
        && b[4] == b'-'
        && b[7] == b'-'
        && b[0..4].iter().all(|c| c.is_ascii_digit())
        && b[5..7].iter().all(|c| c.is_ascii_digit())
        && b[8..10].iter().all(|c| c.is_ascii_digit());
    if !ok {
        return Err(PccError::InvalidData(format!(
            "Invalid ISO date for {label}: expected YYYY-MM-DD, got {:?}",
            date
        )));
    }
    Ok(())
}

/// Verify an offline Ed25519-signed `nilabs.lic` JSON document.
///
/// Checks:
/// 1. Ed25519 signature over `payload_canonical.as_bytes()`.
/// 2. `serde_json::from_str::<LicensePayload>(&payload_canonical) == payload`.
/// 3. `payload.schema == "nilabs-license/v1"` and `bundle_key_hex` decodes to 32 bytes.
/// 4. Anti-ARR rule: when `model_release_date` is `Some(rd)`, requires `rd <= payload.updates_until`.
pub fn verify_license_str(
    raw_json: &str,
    verifying_key_hex: &str,
    model_release_date: Option<&str>,
) -> Result<VerifiedLicense> {
    let pk_bytes = decode_hex_array::<32>(verifying_key_hex, "verifying key")?;
    let verifying_key = VerifyingKey::from_bytes(&pk_bytes)
        .map_err(|e| PccError::InvalidData(format!("Invalid Ed25519 verifying key: {e}")))?;

    let file: LicenseFile = serde_json::from_str(raw_json)?;
    let sig_bytes = decode_hex_array::<64>(&file.signature_hex, "license signature")?;
    let signature = Signature::from_bytes(&sig_bytes);

    verifying_key
        .verify_strict(file.payload_canonical.as_bytes(), &signature)
        .map_err(|_| PccError::InvalidData("Invalid Ed25519 signature in nilabs.lic".into()))?;

    let canonical_payload: LicensePayload = serde_json::from_str(&file.payload_canonical)?;
    if canonical_payload != file.payload {
        return Err(PccError::InvalidData(
            "License payload does not match signed payload_canonical".into(),
        ));
    }

    if file.payload.schema != LICENSE_SCHEMA_V1 {
        return Err(PccError::InvalidData(format!(
            "Unsupported license schema {:?} (expected {:?})",
            file.payload.schema, LICENSE_SCHEMA_V1
        )));
    }

    let bundle_key_raw = decode_hex_array::<32>(&file.payload.bundle_key_hex, "bundle_key_hex")?;
    let bundle_key = Zeroizing::new(bundle_key_raw);

    validate_iso_date(&file.payload.updates_until, "updates_until")?;
    if let Some(rd_raw) = model_release_date {
        let rd = rd_raw.trim();
        if !rd.is_empty() {
            validate_iso_date(rd, "model release_date")?;
            if rd > file.payload.updates_until.as_str() {
                return Err(PccError::InvalidData(format!(
                    "Model release date ({rd}) is newer than license updates_until ({until}). \
                     Models released on or before {until} work offline forever; newer releases \
                     require an update renewal.",
                    until = file.payload.updates_until
                )));
            }
        }
    }

    Ok(VerifiedLicense {
        payload: file.payload,
        bundle_key,
    })
}

/// Read and verify a `nilabs.lic` file from disk.
pub fn verify_license_file(
    path: &Path,
    verifying_key_hex: &str,
    model_release_date: Option<&str>,
) -> Result<VerifiedLicense> {
    let raw = std::fs::read_to_string(path)?;
    verify_license_str(&raw, verifying_key_hex, model_release_date)
}

/// Discover `nilabs.lic` checking `NILABS_LICENSE_PATH`, then `model_dir/nilabs.lic`,
/// then `~/.config/nilabs/nilabs.lic`.
pub fn discover_license_path(model_dir: &Path) -> Option<PathBuf> {
    if let Ok(env_path) = std::env::var(ENV_LICENSE_PATH) {
        let trimmed = env_path.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() {
                return Some(p);
            }
        }
    }

    let in_model_dir = model_dir.join(DEFAULT_LICENSE_FILENAME);
    if in_model_dir.is_file() {
        return Some(in_model_dir);
    }

    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)?;
    let user_cfg = home
        .join(".config")
        .join("nilabs")
        .join(DEFAULT_LICENSE_FILENAME);
    if user_cfg.is_file() {
        return Some(user_cfg);
    }

    None
}

/// Discover and cryptographically verify `nilabs.lic` for `model_dir` using `verifying_key_hex`.
/// Fails closed if no license file is found or if verification fails.
pub fn discover_and_verify_license_with_key(
    model_dir: &Path,
    verifying_key_hex: &str,
    model_release_date: Option<&str>,
) -> Result<VerifiedLicense> {
    let lic_path = discover_license_path(model_dir).ok_or_else(|| {
        PccError::InvalidData(format!(
            "Encrypted .nilm model requires a valid {DEFAULT_LICENSE_FILENAME} \
             (set {ENV_LICENSE_PATH}, place {DEFAULT_LICENSE_FILENAME} in {}, or install in ~/.config/nilabs/{DEFAULT_LICENSE_FILENAME})",
            model_dir.display()
        ))
    })?;
    verify_license_file(&lic_path, verifying_key_hex, model_release_date)
}

/// Discover and cryptographically verify `nilabs.lic` for `model_dir`.
/// Fails closed if no license file is found or if verification fails.
pub fn discover_and_verify_license(
    model_dir: &Path,
    model_release_date: Option<&str>,
) -> Result<VerifiedLicense> {
    let verifying_key = active_verifying_key_hex();
    discover_and_verify_license_with_key(model_dir, &verifying_key, model_release_date)
}

/// Best-effort license lookup for optional attribution on plaintext bundles or UI badges.
pub fn try_load_verified_license(
    model_dir: &Path,
    model_release_date: Option<&str>,
) -> Option<VerifiedLicense> {
    discover_and_verify_license(model_dir, model_release_date).ok()
}

/// Best-effort license lookup using an explicit Ed25519 verifying key hex.
pub fn try_load_verified_license_with_key(
    model_dir: &Path,
    verifying_key_hex: &str,
    model_release_date: Option<&str>,
) -> Option<VerifiedLicense> {
    discover_and_verify_license_with_key(model_dir, verifying_key_hex, model_release_date).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ed25519_dalek::{Signer, SigningKey};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_signed_license(updates_until: &str) -> (String, String, SigningKey) {
        let signing_key = SigningKey::from_bytes(&[0x42u8; 32]);
        let verifying_key_hex = hex::encode(signing_key.verifying_key().to_bytes());
        let payload = LicensePayload {
            bundle_key_hex: hex::encode([0xABu8; 32]),
            email: "survey@acme-geo.example".into(),
            firm_name: "Acme Geomatics LLC".into(),
            issued_at: "2026-01-15".into(),
            license_id: "LIC-2026-0042".into(),
            products: vec!["corridor".into()],
            schema: LICENSE_SCHEMA_V1.into(),
            tier: "offline-workstation".into(),
            updates_until: updates_until.into(),
        };
        let payload_canonical = serde_json::to_string(&payload).expect("canonical json");
        let sig = signing_key.sign(payload_canonical.as_bytes());
        let file = LicenseFile {
            payload,
            payload_canonical,
            signature_hex: hex::encode(sig.to_bytes()),
        };
        let raw = serde_json::to_string_pretty(&file).expect("license json");
        (raw, verifying_key_hex, signing_key)
    }

    #[test]
    fn valid_ed25519_license_verifies_and_extracts_key_and_attribution() {
        let (raw, vk_hex, _) = make_signed_license("2027-01-15");
        let verified = verify_license_str(&raw, &vk_hex, Some("2026-12-01"))
            .expect("valid license should verify");
        assert_eq!(verified.license_id(), "LIC-2026-0042");
        assert_eq!(verified.firm_name(), "Acme Geomatics LLC");
        assert_eq!(verified.bundle_key(), &[0xABu8; 32]);
        assert_eq!(
            verified.attribution().badge_label(),
            "Licensed to: Acme Geomatics LLC (LIC-2026-0042)"
        );
        assert_eq!(
            verified.attribution().dxf_comment(),
            "Licensed to Acme Geomatics LLC (LIC-2026-0042) — North Idaho Labs"
        );
    }

    #[test]
    fn tampered_signature_is_rejected() {
        let (raw, vk_hex, _) = make_signed_license("2027-01-15");
        let mut file: LicenseFile = serde_json::from_str(&raw).expect("parse");
        let mut sig = hex::decode(&file.signature_hex).expect("hex");
        sig[0] ^= 0xFF;
        file.signature_hex = hex::encode(sig);
        let tampered = serde_json::to_string(&file).expect("json");
        let err = verify_license_str(&tampered, &vk_hex, None).expect_err("must reject");
        assert!(
            err.to_string().contains("Invalid Ed25519 signature"),
            "{err}"
        );
    }

    #[test]
    fn tampered_payload_mismatch_is_rejected() {
        let (raw, vk_hex, _) = make_signed_license("2027-01-15");
        let mut file: LicenseFile = serde_json::from_str(&raw).expect("parse");
        file.payload.firm_name = "Pirate Corp".into();
        let tampered = serde_json::to_string(&file).expect("json");
        let err = verify_license_str(&tampered, &vk_hex, None).expect_err("must reject");
        assert!(
            err.to_string()
                .contains("does not match signed payload_canonical"),
            "{err}"
        );
    }

    #[test]
    fn anti_arr_release_date_boundary_and_expiry_enforcement() {
        let (raw, vk_hex, _) = make_signed_license("2027-01-15");
        // Exact boundary works offline forever
        verify_license_str(&raw, &vk_hex, Some("2027-01-15"))
            .expect("release_date == updates_until must succeed");
        // Earlier release works offline forever
        verify_license_str(&raw, &vk_hex, Some("2026-06-01"))
            .expect("release_date < updates_until must succeed");
        // Newer release rejected cleanly with anti-ARR explanation
        let err = verify_license_str(&raw, &vk_hex, Some("2027-01-16"))
            .expect_err("release_date > updates_until must fail");
        let msg = err.to_string();
        assert!(msg.contains("work offline forever"), "{msg}");
        assert!(msg.contains("update renewal"), "{msg}");
    }

    #[test]
    fn default_verifying_key_is_valid_non_zero_ed25519_key() {
        let bytes = decode_hex_array::<32>(DEFAULT_VERIFYING_KEY_HEX, "default verifying key")
            .expect("DEFAULT_VERIFYING_KEY_HEX must decode to 32 bytes");
        assert_ne!(
            bytes, [0u8; 32],
            "DEFAULT_VERIFYING_KEY_HEX must not be the all-zeros placeholder"
        );
        VerifyingKey::from_bytes(&bytes)
            .expect("DEFAULT_VERIFYING_KEY_HEX must be a valid Ed25519 public key");
    }

    #[test]
    fn discover_license_path_finds_license_in_model_dir() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir =
            std::env::temp_dir().join(format!("pcc_lic_discover_{}_{}", std::process::id(), nanos));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let lic = dir.join(DEFAULT_LICENSE_FILENAME);
        std::fs::write(&lic, "{}").expect("write");

        let found = discover_license_path(&dir);
        assert_eq!(found.as_deref(), Some(lic.as_path()));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
