//! Re-exports canonical BEV feature channel builders and tile partitioner from [`pcc_features`].

pub use pcc_features::{
    build_channels, build_channels_with_intensity_mask, build_tiles, scale_intensity,
};
