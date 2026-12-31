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
| Inline `Modify / Edit` in `QA Flags` & on point assets (`POLE`, `SIGN`, `SIGNAL`) + 3D vertex drag | Fix ~80%-right AI hits in place (move/nudge, Pick-on-Cloud, reclassify, 3D vertex drag) with full Undo/Redo for cleaner Local Adapt truth | Merged (PR #55) |
| True Orthographic projection toggle (`O` / `Top Ortho`) + ortho-aware EDL | Zero perspective tilt on tall poles and curb edges during planimetric QA | Merged (PR #56) |
| Statistical Outlier Removal (SOR, bit 8) + 1-click Noise-Class (`7`, `18`) hide | Suppress atmospheric spray, multipath, and moving-car ghost points in GPU shaders | Merged (PR #56) |
| Intensity colormap presets (`Grayscale`, `Paint`, `Ironbow`) | Pop faded road markings and wet asphalt faster with perceptually uniform ramps | Merged (PR #56) |
| 1-click `Ground+Road` (`2, 11`) class isolation preset in top bar & palette | Isolate pavement markings and curb lines without opening the `Classes` menu | Merged (PR #56) |
| DXF overlay + click-to-measure inside 2D Cross-Section pane | Snap directly to DXF curb/breakline piercings or cloud points inside the vertical slice for instant ΔZ / grade% checks | Merged (PR #57) |
| Segment and crop box extract to a new scene cloud | Isolate a fence, screen polygon, selection, or oriented box as its own cloud, then export LAS/LAZ with attributes preserved | Merged (PR #95) |
| XYZ / ASCII text import (`.xyz`, `.txt`, `.csv`, `.asc`, `.pts`) with column mapping | Open survey XYZ, PTS, and CSV clouds without converting to LAS first | Unreleased |

## Open Ranked Gaps

| Feature | Surveyor Workflow | Impact | Status |
|---|---|---|---|
| On-screen point-pair picking for Helmert registration | Click matching points on a reference cloud and an aligned cloud instead of typing CSV pairs | Faster coarse alignment before ICP on overlapping scans | Merged (PR #94) |

None currently open. Log newly observed surveyor gaps here with workflow, impact, and status.
