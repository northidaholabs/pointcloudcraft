//! RAM-scaled unified undo/redo budget accounting for PointCloudCraft v1.3+.
//!
//! Tracks unique retained `Arc` point buffers referenced exclusively by `undo_stack`
//! and/or `redo_stack` (zero live scene references), enforcing:
//! `undo_budget_bytes = clamp(25% of detected host RAM, 256 MiB, 4 GiB)`
//! (overrideable via `PCC_UNDO_BUDGET_MB`).

use crate::CloudPointGpu;
use std::collections::HashSet;

pub const UNDO_BUDGET_MIN_BYTES: usize = 256 * 1024 * 1024;
pub const UNDO_BUDGET_MAX_BYTES: usize = 4 * 1024 * 1024 * 1024;
pub const ENV_UNDO_BUDGET_MB: &str = "PCC_UNDO_BUDGET_MB";

/// Action taken while enforcing the combined Tier-2 undo/redo byte budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UndoBudgetReport {
    pub budget_bytes: usize,
    pub retained_bytes_after: usize,
    pub evicted_undo: usize,
    pub evicted_redo: usize,
    pub dropped_newest: bool,
    pub warning: Option<String>,
}

/// Detect total physical host RAM in bytes using pure-Rust OS interfaces.
/// Returns `None` when unavailable (caller falls back to [`UNDO_BUDGET_MIN_BYTES`]).
pub fn detect_host_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let raw = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in raw.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kb_str = rest.split_whitespace().next()?;
                let kb = kb_str.parse::<u64>().ok()?;
                return kb.checked_mul(1024);
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Compute the active undo/redo byte budget, honoring `PCC_UNDO_BUDGET_MB` when set.
pub fn default_undo_budget_bytes() -> usize {
    if let Ok(raw) = std::env::var(ENV_UNDO_BUDGET_MB) {
        if let Ok(mb) = raw.trim().parse::<usize>() {
            return mb.saturating_mul(1024 * 1024).max(1);
        }
    }
    match detect_host_ram_bytes() {
        Some(ram) => {
            let quarter = ram / 4;
            let clamped = quarter.clamp(UNDO_BUDGET_MIN_BYTES as u64, UNDO_BUDGET_MAX_BYTES as u64);
            usize::try_from(clamped).unwrap_or(UNDO_BUDGET_MAX_BYTES)
        }
        None => UNDO_BUDGET_MIN_BYTES,
    }
}

/// Byte size of a point vector backing `Arc<Vec<CloudPointGpu>>`.
#[inline]
pub fn point_buffer_bytes(point_count: usize) -> usize {
    point_count.saturating_mul(std::mem::size_of::<CloudPointGpu>())
}

/// Compute total unique bytes retained across `(ptr_addr, byte_len)` buffer entries
/// that are NOT present in `live_ptrs`.
pub fn unique_retained_bytes(
    live_ptrs: &HashSet<usize>,
    stack_buffers: impl IntoIterator<Item = (usize, usize)>,
) -> usize {
    let mut seen = HashSet::new();
    let mut total = 0usize;
    for (ptr, bytes) in stack_buffers {
        if ptr == 0 || bytes == 0 || live_ptrs.contains(&ptr) {
            continue;
        }
        if seen.insert(ptr) {
            total = total.saturating_add(bytes);
        }
    }
    total
}

fn measure_stacks<T>(
    live_ptrs: &HashSet<usize>,
    undo: &[T],
    redo: &[T],
    extract_buffers: &impl Fn(&T) -> Vec<(usize, usize)>,
) -> usize {
    let mut seen = HashSet::new();
    let mut total = 0usize;
    for entry in undo.iter().chain(redo.iter()) {
        for (ptr, bytes) in extract_buffers(entry) {
            if ptr == 0 || bytes == 0 || live_ptrs.contains(&ptr) {
                continue;
            }
            if seen.insert(ptr) {
                total = total.saturating_add(bytes);
            }
        }
    }
    total
}

/// Enforce the unified Tier-2 byte budget across `undo` and `redo`.
///
/// Oldest entries from `undo` (front) are evicted first; if still over budget,
/// oldest entries from `redo` (front) are evicted next. If the newest `undo`
/// entry alone exceeds `budget_bytes`, it is popped and a warning is returned
/// so undo never exceeds budget or OOMs.
pub fn enforce_tier2_undo_budget<T>(
    budget_bytes: usize,
    live_ptrs: &HashSet<usize>,
    undo: &mut Vec<T>,
    redo: &mut Vec<T>,
    extract_buffers: impl Fn(&T) -> Vec<(usize, usize)>,
) -> UndoBudgetReport {
    let mut evicted_undo = 0usize;
    let mut evicted_redo = 0usize;
    let mut dropped_newest = false;
    let mut warning = None;

    // Check if the newest undo entry alone exceeds budget BEFORE evicting any valid history.
    if let Some(newest) = undo.last() {
        let newest_bytes = unique_retained_bytes(live_ptrs, extract_buffers(newest));
        if newest_bytes > budget_bytes {
            undo.pop();
            dropped_newest = true;
            warning = Some(format!(
                "Undo skipped: snapshot requires {:.1} MiB, exceeding undo budget {:.1} MiB (set PCC_UNDO_BUDGET_MB to raise).",
                newest_bytes as f64 / (1024.0 * 1024.0),
                budget_bytes as f64 / (1024.0 * 1024.0),
            ));
        }
    }

    // Drop oversized individual redo entries BEFORE evicting valid undo history.
    let mut idx = redo.len();
    while idx > 0 {
        idx -= 1;
        let entry_bytes = unique_retained_bytes(live_ptrs, extract_buffers(&redo[idx]));
        if entry_bytes > budget_bytes {
            redo.remove(idx);
            evicted_redo += 1;
            if warning.is_none() {
                warning = Some(format!(
                    "Redo entry dropped: snapshot requires {:.1} MiB, exceeding undo budget {:.1} MiB (set PCC_UNDO_BUDGET_MB to raise).",
                    entry_bytes as f64 / (1024.0 * 1024.0),
                    budget_bytes as f64 / (1024.0 * 1024.0),
                ));
            }
        }
    }

    let mut retained = measure_stacks(live_ptrs, undo, redo, &extract_buffers);
    while retained > budget_bytes {
        if undo.len() > 1 {
            undo.remove(0);
            evicted_undo += 1;
            retained = measure_stacks(live_ptrs, undo, redo, &extract_buffers);
        } else if !redo.is_empty() {
            redo.remove(0);
            evicted_redo += 1;
            retained = measure_stacks(live_ptrs, undo, redo, &extract_buffers);
        } else if undo.len() == 1 {
            undo.pop();
            evicted_undo += 1;
            retained = measure_stacks(live_ptrs, undo, redo, &extract_buffers);
        } else {
            break;
        }
    }

    UndoBudgetReport {
        budget_bytes,
        retained_bytes_after: retained,
        evicted_undo,
        evicted_redo,
        dropped_newest,
        warning,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn unique_retained_excludes_live_and_deduplicates_shared_arcs() {
        let live_buf = Arc::new(vec![0u8; 1024]);
        let dead_buf = Arc::new(vec![0u8; 2048]);
        let mut live = HashSet::new();
        live.insert(live_buf.as_ptr() as usize);

        let bytes = unique_retained_bytes(
            &live,
            [
                (live_buf.as_ptr() as usize, live_buf.len()),
                (dead_buf.as_ptr() as usize, dead_buf.len()),
                (dead_buf.as_ptr() as usize, dead_buf.len()),
            ],
        );
        assert_eq!(bytes, 2048);
    }

    #[test]
    fn enforce_budget_evicts_oldest_undo_then_redo_and_drops_oversized_entry() {
        let live = HashSet::new();
        let mut undo = vec![(1usize, 600usize), (2, 600), (3, 600)];
        let mut redo = vec![(4usize, 600usize)];

        let rep = enforce_tier2_undo_budget(1200, &live, &mut undo, &mut redo, |e| vec![*e]);
        assert_eq!(rep.evicted_undo, 2);
        assert_eq!(rep.evicted_redo, 0);
        assert!(!rep.dropped_newest);
        assert_eq!(undo.len(), 1);
        assert_eq!(undo[0].0, 3);
        assert_eq!(redo.len(), 1);
        assert_eq!(rep.retained_bytes_after, 1200);

        let mut big_undo = vec![(10usize, 2048usize)];
        let mut empty_redo = Vec::new();
        let rep2 =
            enforce_tier2_undo_budget(1024, &live, &mut big_undo, &mut empty_redo, |e| vec![*e]);
        assert!(rep2.dropped_newest);
        assert!(rep2.warning.is_some());
        assert!(big_undo.is_empty());
        assert_eq!(rep2.retained_bytes_after, 0);

        // [small, small, huge] must drop only huge and keep both small entries intact.
        let mut mixed = vec![(1usize, 300usize), (2, 300), (3, 2048)];
        let mut mixed_redo = Vec::new();
        let rep3 =
            enforce_tier2_undo_budget(1024, &live, &mut mixed, &mut mixed_redo, |e| vec![*e]);
        assert!(rep3.dropped_newest);
        assert_eq!(rep3.evicted_undo, 0);
        assert_eq!(mixed, vec![(1, 300), (2, 300)]);
        assert_eq!(rep3.retained_bytes_after, 600);
    }

    #[test]
    fn oversized_redo_dropped_without_evicting_valid_undo_history() {
        let live = HashSet::new();
        let mut undo = vec![(1usize, 300usize), (2, 300)];
        let mut redo = vec![(3usize, 2048usize)];
        let rep = enforce_tier2_undo_budget(1024, &live, &mut undo, &mut redo, |e| vec![*e]);
        assert!(redo.is_empty());
        assert_eq!(undo.len(), 2);
        assert_eq!(rep.evicted_undo, 0);
        assert_eq!(rep.evicted_redo, 1);
        assert_eq!(rep.retained_bytes_after, 600);
        assert!(rep.warning.is_some());
    }

    #[test]
    fn host_ram_budget_stays_within_spec_bounds() {
        let b = default_undo_budget_bytes();
        if std::env::var(ENV_UNDO_BUDGET_MB).is_err() {
            assert!(b >= UNDO_BUDGET_MIN_BYTES);
            assert!(b <= UNDO_BUDGET_MAX_BYTES);
        }
    }
}
