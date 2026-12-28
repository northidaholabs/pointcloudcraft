# Practitioner Feature-Gap Backlog

Observations logged while running, reviewing, and filming real surveyor workflows in PointCloudCraft (bugs go to `pcc_bug_bridge.py report`; missing practitioner UX lands here).

## Shipped (Dec 2026)

| Feature | Surveyor Workflow | Status |
|---|---|---|
| DXF vertex/segment snapping + `-> Nearest DXF` offset readout in Measure (`M`) | Spot-check cloud-to-DXF fit directly on curbs and road markings | PR #47 |
| GPU Intensity contrast stretch (`Min / Max` + 1-click `Paint` preset, EDL off) | Suppress low-level asphalt noise so painted stripes pop cleanly | PR #48 |
| 1-click `Road Z-Slab` clip-box preset (`-0.45 m .. +0.65 m`) | Hide trees, poles, and overhead clutter during planimetric QA | PR #48 |
| Sibling `*-asprs-grid.bin` auto-load in `pcc.load_overlay` | Open classified corridor scans immediately without manual class import | PR #48 |
| `intensity_range`, `edl`, `point_size`, `auto_point_size`, `slice_z`, `road_z_slab` RPC/MCP controls | Script repeatable, low-noise practitioner views via CLI/MCP | PR #48 |

## Open Ranked Gaps

| Priority | Gap | Surveyor Workflow & Impact |
|---:|---|---|
| 1 | **Inline `Modify / Edit` inside `QA Flags` review and on point assets (`POLE`, `SIGN`, `SIGNAL`)** | Achieves Accept / Reject / Modify QA parity with Mach9, TopoDOT, and LiDAR360; lets drafters fix ~80%-right AI hits in place instead of Reject + redraw, feeding cleaner corrected ground truth into Local Adapt. |
| 2 | **True Orthographic projection toggle (`O` / `Top Ortho`)** | Perspective distortion tilts tall poles and slightly offsets curb edges away from viewport center during planimetric QA. |
| 3 | **Statistical Outlier Removal (SOR) / Noise-Class (`7`, `18`) 1-click hide** | Multi-pass urban MLS scans carry atmospheric spray, multipath, and moving-car ghost points that add visual static. |
| 4 | **DXF overlay + click-to-measure inside the 2D Cross-Section pane** | Checking curb flowline elevation error is fastest by snapping directly to the DXF vertex inside the vertical slice pane. |
| 5 | **Intensity colormap presets (`Grayscale`, `Paint`, `Ironbow`)** | Faded paint markings and wet asphalt separate faster under perceptually uniform ramps than plain grayscale. |
| 6 | **1-click `Ground + Road` (`2, 11`) class isolation preset in top bar** | Eliminates opening the `Classes` dropdown on every corridor tile when inspecting pavement markings and curb lines. |

### Inline QA Modify / Edit Scope

- **Gap:** Inline **Modify / Edit** directly inside `QA Flags` review and on point assets (`POLE`, `SIGN`, `SIGNAL`): 1-click **Move/Nudge** on the point cloud, **Reclassify (`POLE <-> SIGN <-> SIGNAL`)**, and **direct 3D vertex drag** on flagged polylines.
- **Existing foundation:** `All Features` already supports Layer reassign, `Del Vtx`, `Split`, `Join`, `+Point (P)`, and `move_vertex` via RPC.
- **Surveyor Workflow & Impact:** Achieves Accept / Reject / Modify QA parity with Mach9, TopoDOT, and LiDAR360. When an AI hit is ~80% right (pole shifted ~15 cm, sign mislabeled as a pole, curb clipped by a parked car), drafters fix it in place instead of Reject + redraw — and feed cleaner corrected ground-truth geometry into Local Adapt.
