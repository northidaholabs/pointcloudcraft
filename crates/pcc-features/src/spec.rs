//! Canonical BEV feature layout constants and deterministic `FEATURE_SPEC_HASH`.

use sha2::{Digest, Sha256};

pub const CELL: f64 = 0.10;
pub const BITS: u32 = 21;
pub const BLOCK: i64 = 10;
pub const LOW_SHARE: f64 = 0.25;
pub const GROUND_REACH: f64 = 0.5;
pub const GROUND_BELOW_REACH: f64 = 0.6;
pub const BLOCK_DROP_REACH: f64 = 0.6;
pub const VOXEL_LOW_REACH: f64 = 0.6;
pub const MIN_BLOCK_COLS: usize = 8;
pub const OWN_REACH: f64 = 1.0;

pub const TILE: usize = 256;
pub const STRIDE: usize = 192;
pub const MARGIN: usize = (TILE - STRIDE) / 2;
pub const BANDS: [(f64, f64); 4] = [(0.5, 1.5), (1.5, 3.0), (3.0, 6.0), (6.0, 10.0)];
pub const BASE_CHANNELS: usize = 6 + 2 * BANDS.len() + 1; // 15
pub const RGB_CHANNELS: usize = 4;
pub const PHYS_CHANNELS: usize = 4;
pub const INTENSITY_MASK_CHANNELS: usize = 1;

pub const MAX_INTENSITY_SAMPLE: usize = 65_536;
pub const INTENSITY_SCALE_MIN_SAMPLE: usize = 32;
pub const GROUND_INTENSITY_PCT: f64 = 50.0;
pub const GROUND_INTENSITY_MULT: f64 = 3.3;
pub const GROUND_INTENSITY_FALLBACK: f64 = 15.0;
pub const ABOVE_INTENSITY_PCT: f64 = 99.5;
pub const ABOVE_INTENSITY_FALLBACK: f64 = 255.0;
pub const CONTINUITY_MIN_POS: usize = 5;
pub const CONTINUITY_MIN_UNIQUE: usize = 5;

pub const GROUND_INTENSITY_MAX: f64 = 2.0;
pub const DZ_LEVEL_MIN: f64 = -0.5;
pub const DZ_LEVEL_MAX: f64 = 1.5;
pub const ROUGHNESS_MULT: f64 = 20.0;
pub const ROUGHNESS_MAX: f64 = 2.0;
pub const LOG_COUNT_DIV: f64 = 4.0;
pub const MAX_ABOVE_CLAMP: f64 = 10.0;
pub const CURB_Z_MIN: f64 = 0.05;
pub const CURB_Z_MAX: f64 = 0.50;
pub const CURB_OCC_MAX: f64 = 2.0;
pub const ABOVE_ZMIN_DIV: f64 = 5.0;
pub const SIGN_Z_MIN: f64 = 1.5;
pub const SIGN_Z_MAX: f64 = 4.5;

/// Deterministic version stamp (lowercase hex SHA-256 of [`feature_spec_descriptor`]).
///
/// Verified by unit test against [`compute_feature_spec_hash`]. This hash covers the
/// canonical constants and descriptor text below (not arbitrary formula edits inside
/// `channels.rs` or `scene.rs` that leave constants unchanged). Any edit to the BEV
/// constants or descriptor text changes this hash and will fail manifests stamped with
/// the old hash; when intentionally bumping the feature spec, update this constant and
/// re-stamp exported ONNX manifests / Python exporters together.
pub const FEATURE_SPEC_HASH: &str =
    "21f350574f859312a2b6ba8806c774ee4e35ab3b645107b2ed7f9d11e14ef6c5";

/// Build the canonical text descriptor of all BEV geometry, scaling, and channel layout constants.
///
/// Float constants use `{:?}` (exact shortest round-trip representation) so no small
/// constant change is hidden by fixed-decimal rounding.
pub fn feature_spec_descriptor() -> String {
    let mut s = String::new();
    s.push_str("pcc-bev-feature-spec/v1\n");
    s.push_str(&format!(
        "grid:cell={CELL:?},bits={BITS},block={BLOCK},low_share={LOW_SHARE:?},ground_reach={GROUND_REACH:?},ground_below_reach={GROUND_BELOW_REACH:?},block_drop_reach={BLOCK_DROP_REACH:?},voxel_low_reach={VOXEL_LOW_REACH:?},min_block_cols={MIN_BLOCK_COLS},own_reach={OWN_REACH:?}\n"
    ));
    s.push_str(&format!(
        "tile:size={TILE},stride={STRIDE},margin={MARGIN}\n"
    ));
    s.push_str("bands:");
    for (i, &(lo, hi)) in BANDS.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!("[{lo:?},{hi:?})"));
    }
    s.push('\n');
    s.push_str(&format!(
        "intensity_scale:min_sample={INTENSITY_SCALE_MIN_SAMPLE},ground_pct={GROUND_INTENSITY_PCT:?},ground_mult={GROUND_INTENSITY_MULT:?},ground_fallback={GROUND_INTENSITY_FALLBACK:?},above_pct={ABOVE_INTENSITY_PCT:?},above_fallback={ABOVE_INTENSITY_FALLBACK:?},max_continuity_sample={MAX_INTENSITY_SAMPLE},continuity_min_pos={CONTINUITY_MIN_POS},continuity_min_unique={CONTINUITY_MIN_UNIQUE}\n"
    ));
    s.push_str(&format!(
        "channel_counts:base={BASE_CHANNELS},rgb={RGB_CHANNELS},phys={PHYS_CHANNELS},intensity_mask={INTENSITY_MASK_CHANNELS}\n"
    ));
    s.push_str(&format!(
        "base:0=ground_flag,1=ground_intensity_norm[0..{GROUND_INTENSITY_MAX:?}],2=dz_level[{DZ_LEVEL_MIN:?}..{DZ_LEVEL_MAX:?}],3=roughness_x{ROUGHNESS_MULT:?}[0..{ROUGHNESS_MAX:?}],4=log1p_n_div{LOG_COUNT_DIV:?},5=non_ground_flag,6=b0_occ,7=b0_top_i[0..1],8=b1_occ,9=b1_top_i[0..1],10=b2_occ,11=b2_top_i[0..1],12=b3_occ,13=b3_top_i[0..1],14=max_above_div{MAX_ABOVE_CLAMP:?}[0..1]\n"
    ));
    s.push_str("rgb:0=r[0..1],1=g[0..1],2=b[0..1],3=rgb_valid\n");
    s.push_str(&format!(
        "phys:0=curb_occ_{CURB_Z_MIN:?}_{CURB_Z_MAX:?}[0..{CURB_OCC_MAX:?}],1=curb_max_z_div{CURB_Z_MAX:?}[0..1],2=above_zmin_div{ABOVE_ZMIN_DIV:?}[0..1],3=sign_mean_i_{SIGN_Z_MIN:?}_{SIGN_Z_MAX:?}[0..1]\n"
    ));
    s.push_str("intensity_mask:0=has_continuous_intensity_zeroes(1,7,9,11,13,phys3)\n");
    s
}

/// Compute the lowercase hex SHA-256 of [`feature_spec_descriptor`].
pub fn compute_feature_spec_hash() -> String {
    let desc = feature_spec_descriptor();
    let mut hasher = Sha256::new();
    hasher.update(desc.as_bytes());
    hex::encode(hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feature_spec_hash_matches_canonical_descriptor() {
        let computed = compute_feature_spec_hash();
        assert_eq!(computed.len(), 64);
        assert_eq!(
            FEATURE_SPEC_HASH, computed,
            "FEATURE_SPEC_HASH constant is out of sync with feature_spec_descriptor(); update FEATURE_SPEC_HASH to {computed}"
        );
    }
}
