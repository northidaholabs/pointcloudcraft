pub mod cloud;
pub mod dxf;
pub mod qa;

pub use cloud::{CloudBounds, CloudPointGpu, CloudSummary, CrsInfo, PointCloud};
pub use dxf::{DxfDocument, DxfPolyline3d, DXF_ACADVER, DXF_FORMAT_LABEL};
pub use qa::{QaDecision, QaFlag, QaQueue, QaStatus, Receipt};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum PccError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("LAS/LAZ read error: {0}")]
    Las(#[from] las::Error),
    #[error("Serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Invalid spatial data: {0}")]
    InvalidData(String),
}

pub type Result<T> = std::result::Result<T, PccError>;
