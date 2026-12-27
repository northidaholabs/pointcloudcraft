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

/// Deterministic lowercase hex SHA-256 of [`feature_spec_descriptor`].
///
/// Verified by unit test against [`compute_feature_spec_hash`] so any change to BEV
/// constants, height bands, scaling parameters, or channel ordering breaks the test
/// until this hash (and corresponding exported ONNX manifests) are updated together.
pub const FEATURE_SPEC_HASH: &str =
    "36192460a7cb0789ce3c4786d426725a21959f588c325920db52537d8150af91";

/// Build the canonical text descriptor of all BEV geometry, scaling, and channel layout constants.
pub fn feature_spec_descriptor() -> String {
    let mut s = String::new();
    s.push_str("pcc-bev-feature-spec/v1\n");
    s.push_str(&format!(
        "grid:cell={CELL:.6},bits={BITS},block={BLOCK},low_share={LOW_SHARE:.6},ground_reach={GROUND_REACH:.6},ground_below_reach={GROUND_BELOW_REACH:.6},block_drop_reach={BLOCK_DROP_REACH:.6},voxel_low_reach={VOXEL_LOW_REACH:.6},min_block_cols={MIN_BLOCK_COLS},own_reach={OWN_REACH:.6}\n"
    ));
    s.push_str(&format!(
        "tile:size={TILE},stride={STRIDE},margin={MARGIN}\n"
    ));
    s.push_str("bands:");
    for (i, &(lo, hi)) in BANDS.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!("[{lo:.4},{hi:.4})"));
    }
    s.push('\n');
    s.push_str(&format!(
        "intensity_scale:min_sample=32,ground_pct=50.0,ground_mult=3.3,ground_fallback=15.0,above_pct=99.5,above_fallback=255.0,max_continuity_sample={MAX_INTENSITY_SAMPLE},continuity_min_pos=5,continuity_min_unique=5\n"
    ));
    s.push_str(&format!(
        "channel_counts:base={BASE_CHANNELS},rgb={RGB_CHANNELS},phys={PHYS_CHANNELS},intensity_mask={INTENSITY_MASK_CHANNELS}\n"
    ));
    s.push_str("base:0=ground_flag,1=ground_intensity_norm[0..2],2=dz_level[-0.5..1.5],3=roughness_x20[0..2],4=log1p_n_div4,5=non_ground_flag,6=b0_occ,7=b0_top_i[0..1],8=b1_occ,9=b1_top_i[0..1],10=b2_occ,11=b2_top_i[0..1],12=b3_occ,13=b3_top_i[0..1],14=max_above_div10[0..1]\n");
    s.push_str("rgb:0=r[0..1],1=g[0..1],2=b[0..1],3=rgb_valid\n");
    s.push_str("phys:0=curb_occ_0.05_0.50[0..2],1=curb_max_z_div0.50[0..1],2=above_zmin_div5.0[0..1],3=sign_mean_i_1.5_4.5[0..1]\n");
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
