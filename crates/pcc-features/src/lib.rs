//! Canonical 10 cm Bird's-Eye View (BEV) feature extraction crate for PointCloudCraft.
//!
//! Owns the deterministic BEV voxelization, ground-level estimation, 23/24-channel feature
//! tensor builder, overlapping 256x256 tile partitioner, and [`FEATURE_SPEC_HASH`] so Rust
//! inference (`pcc-core`) and Python training/eval (`pcc-features-py`) share one exact
//! compiled implementation.

pub mod channels;
pub mod scene;
pub mod spec;
pub mod tiles;

pub use channels::{build_channels, build_channels_with_intensity_mask, scale_intensity};
pub use scene::{
    build_bev_scene, cell_index, detect_continuous_intensity_scene, inspect_intensity_continuity,
    meters_per_linear_unit, BevColumns, BevPoint, BevScene,
};
pub use spec::{
    compute_feature_spec_hash, feature_spec_descriptor, BANDS, BASE_CHANNELS, BITS, BLOCK,
    BLOCK_DROP_REACH, CELL, FEATURE_SPEC_HASH, GROUND_BELOW_REACH, GROUND_REACH,
    INTENSITY_MASK_CHANNELS, LOW_SHARE, MARGIN, MAX_INTENSITY_SAMPLE, MIN_BLOCK_COLS, OWN_REACH,
    PHYS_CHANNELS, RGB_CHANNELS, STRIDE, TILE, VOXEL_LOW_REACH,
};
pub use tiles::{build_tiles, BevTile, TileEntry};

use thiserror::Error;

/// Errors returned by BEV scene and feature construction.
#[derive(Debug, Error)]
pub enum FeaturesError {
    #[error("Invalid spatial data: {0}")]
    InvalidData(String),
}

pub type Result<T> = std::result::Result<T, FeaturesError>;
