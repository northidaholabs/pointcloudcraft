pub mod cloud;
pub mod copilot;
pub mod dxf;
pub mod qa;

pub use cloud::{CloudBounds, CloudPointGpu, CloudSummary, CrsInfo, PointCloud};
pub use copilot::{
    fallback_parse_intent, parse_copilot_plan, run_copilot_query, CameraViewArg, ColorModeArg,
    CopilotBackend, CopilotConfig, CopilotContext, CopilotPlan, PccAction, PROFILE_DEPTH_MAX,
    PROFILE_DEPTH_MIN,
};
pub use dxf::{DxfDocument, DxfPolyline3d, DXF_ACADVER, DXF_FORMAT_LABEL};
pub use qa::{ExportParameters, QaDecision, QaFlag, QaQueue, QaStatus, Receipt};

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
