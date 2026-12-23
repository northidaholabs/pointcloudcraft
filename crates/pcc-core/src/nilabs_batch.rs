use crate::nilabs::{submit_narrow_ai_job, NarrowAiConfig, NarrowAiWorkflow};
use crate::PointCloud;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NarrowAiPreflight {
    pub ok: bool,
    pub warnings: Vec<String>,
    pub blocking_reason: Option<String>,
}

/// Fast deterministic pre-flight check before submitting a cloud to a Narrow AI workflow,
/// catching obvious workflow-vs-scan mismatches (e.g., running Roadway Extraction AI on a
/// 28m forestry plot, or Canopy & Tree AI on a flat road-only scan).
pub fn preflight_narrow_ai(cloud: &PointCloud, workflow: NarrowAiWorkflow) -> NarrowAiPreflight {
    let mut warnings = Vec::new();
    let mut blocking_reason = None;
    let total = cloud.points.len();
    if total == 0 {
        return NarrowAiPreflight {
            ok: false,
            warnings,
            blocking_reason: Some("Point cloud is empty".into()),
        };
    }

    if cloud.crs.units.eq_ignore_ascii_case("unknown") {
        warnings.push(
            "CRS linear units are unknown — exported CAD coordinates will be unreferenced".into(),
        );
    }

    let dx = (cloud.bounds.max_local[0] - cloud.bounds.min_local[0]).abs();
    let dy = (cloud.bounds.max_local[1] - cloud.bounds.min_local[1]).abs();
    let dz = (cloud.bounds.max_local[2] - cloud.bounds.min_local[2]).abs();
    let xy_span = dx.max(dy);

    let mut veg_count = 0usize;
    let mut road_count = 0usize;
    let mut building_count = 0usize;
    if cloud.has_classifications {
        for p in cloud.points.iter() {
            match p.classification() {
                3..=5 => veg_count += 1,
                11 => road_count += 1,
                6 => building_count += 1,
                _ => {}
            }
        }
    }

    match workflow {
        NarrowAiWorkflow::Corridor => {
            if xy_span < 35.0 {
                blocking_reason = Some(format!(
                    "Cloud extent ({:.1} m) is too small for Roadway Extraction AI (expected >= 35 m corridor)",
                    xy_span
                ));
            } else if cloud.has_classifications && veg_count * 4 > total * 3 && road_count == 0 {
                blocking_reason = Some(
                    "Cloud is >75% vegetation with 0 road points — looks like a forest stand rather than a roadway corridor".into(),
                );
            }
        }
        NarrowAiWorkflow::Canopy => {
            if dz < 2.5 {
                blocking_reason = Some(format!(
                    "Vertical relief ({:.1} m) is too flat for Canopy & Tree AI (expected >= 2.5 m)",
                    dz
                ));
            } else if cloud.has_classifications
                && veg_count == 0
                && (road_count + building_count) * 2 > total
            {
                blocking_reason = Some(
                    "Classified cloud has 0 vegetation points and is mostly road/building — looks like a built roadway rather than canopy".into(),
                );
            }
        }
    }

    NarrowAiPreflight {
        ok: blocking_reason.is_none(),
        warnings,
        blocking_reason,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum BatchItemState {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchQueueItem {
    pub id: usize,
    pub file: PathBuf,
    pub workflow: NarrowAiWorkflow,
    pub state: BatchItemState,
    pub detail: String,
}

/// Expand `(files × workflows)` into an ordered FIFO batch queue.
pub fn build_batch_items(files: &[PathBuf], workflows: &[NarrowAiWorkflow]) -> Vec<BatchQueueItem> {
    let mut items = Vec::with_capacity(files.len() * workflows.len());
    let mut id = 1usize;
    for file in files {
        for &workflow in workflows {
            items.push(BatchQueueItem {
                id,
                file: file.clone(),
                workflow,
                state: BatchItemState::Queued,
                detail: "Queued".to_string(),
            });
            id += 1;
        }
    }
    items
}

/// Execute a FIFO batch queue sequentially, isolating per-item errors so one failed tile
/// never aborts the remaining tiles, and respecting `cancel` between items.
pub fn run_batch_fifo<F>(
    cfg: &NarrowAiConfig,
    mut items: Vec<BatchQueueItem>,
    cancel: &AtomicBool,
    mut on_update: F,
) -> Vec<BatchQueueItem>
where
    F: FnMut(&BatchQueueItem),
{
    for item in &mut items {
        if cancel.load(Ordering::Relaxed) {
            item.state = BatchItemState::Cancelled;
            item.detail = "Cancelled".to_string();
            on_update(item);
            continue;
        }
        item.state = BatchItemState::Running;
        item.detail = format!("Submitting {}…", item.workflow.display_name());
        on_update(item);

        match submit_narrow_ai_job(cfg, item.workflow, &item.file) {
            Ok(out) => {
                item.state = BatchItemState::Completed;
                item.detail = out.message;
            }
            Err(err) => {
                item.state = BatchItemState::Failed;
                item.detail = err.to_string();
            }
        }
        on_update(item);
    }
    items
}
