# PointCloudCraft (PCC) by North Idaho Labs

A free, cross-platform, zero-browser, AI-native point-cloud-to-CAD desktop workbench built in **Pure Rust + `wgpu` + `egui`** for **Windows (DX12/Vulkan)**, **macOS (Metal / Apple Silicon)**, and **Linux (Vulkan)**.

## Why PointCloudCraft
- **Zero-browser native performance:** Single native binary, `< 200 ms` cold start, direct-to-VRAM `wgpu` point-cloud rendering with **16-byte quantized spatial chunks** (`< 1 mm` error for `<= 64 m` spans), **Adaptive Screen-Space Error (SSE) LOD**, **single-pass 64-bit atomic compute rasterization** (automatic 32-bit fallback), **out-of-core COPC 1.0 LRU streaming** (`PCC_COPC_VRAM_BUDGET_MB`, default `2 GiB`), `f64` world-space precision with camera-relative `f32` rendering (zero State Plane coordinate jitter), and GPU real-time cross-section slicing.
- **File handling and shortcuts:** `File` menu with `Cmd/Ctrl+S/O` shortcuts, extension-routed drag-and-drop for point clouds (`.las`/`.laz`/`.ply`/`.tzf`/`.e57`/`.xyz`/`.txt`/`.csv`/`.asc`/`.pts`, including ASCII column mapping and pure-Rust ASTM `.e57` multi-scan import and multi-tile cloud loading in a shared `f64` frame with CRS/duplicate guards and a `Loaded Tiles` popover), `.dxf` overlays, and `.pcc.json` workspaces straight onto the canvas, universal `Cmd/Ctrl+K` command palette, and an interactive **QA Review Queue** (`A` Accept, `R` Reject, `E` inline Modify/Edit with Move/Nudge, Pick-on-Cloud, Reclassify, and 3D vertex drag + Undo/Redo, `Space` Next) with SHA-256 `receipt.json` provenance (`input_tiles` for composite clouds).
- **On-screen registration:** `Survey -> Align by Point Pairs...` lets you choose a reference cloud and an aligned cloud, click matching points with snap to the nearest real point, edit or delete pairs, review live residuals and RMS, apply Helmert with undo, optionally refine with ICP, and save or load the same correspondences CSV used by `pcc align --correspondences`.
- **Lossless Scalar Fields & non-mutating deviation display:** `Survey -> Scalar Fields…` (and `Scalar` lens / shortcut `5`) renders typed LAS Extra Bytes / PLY / ASCII scalar fields and C2C/C2S or BIM Cloud-to-Mesh deviations (`diff_delta`, `mesh_diff_signed`, `mesh_diff_abs`, `mesh_diff_element_idx`) without mutating RGB channels, with a live histogram, colormap/clamp sliders, `f64` arithmetic, range filtering, and opt-in RGB baking on export.
- **Practitioner planimetric & cross-section tools:** `Road Z-Slab`, GPU Intensity contrast stretch, DXF vertex/segment snapping in Measure (`M`), and released in `v1.0.0` (PRs #55 to #57, #62 to #66, #68 to #73): True Orthographic (`O` / `Top Ortho`), 1-click `Ground+Road` (`2, 11`), Statistical Outlier Removal (SOR) + `Hide Noise` (`7, 18`), perceptual Intensity colormaps (`Grayscale / Paint / Ironbow`), 2D Cross-Section DXF overlay with piercing markers and `ΔZ / ΔCross / Slope Dist / grade%` click-to-measure, arbitrary-bearing / 2-point baseline cross-section profiles (`pcc_profile_section`), custom R12-validated layer codes (persisted in `.pcc.json`), closed polygon drafting (`C` / `Close Polygon`) with live 2D area readout, GCP/check-shot residual pins (`RMSE_Z` / `NSSDA 95%`), a clickable top-bar CRS/units override chip (`m` / `us-ft` / `intl-ft`) with non-mutating DXF export unit conversion, 2D polygon `Fence (X)` reclassify/hide/crop with reversible Undo/Redo, segment or crop box extract to a new scene cloud (`Survey -> Segment to New Cloud`, `Survey -> Crop Box`), and bare-earth TIN DTM contours with the `Surface & Contours` modal and LandXML 1.2 + R12 DXF export.
- **Survey engineering tools in v1.2.0:** Cloth Simulation Filter ground classification, GCP vertical datum shift (`pcc align --gcp --ground-only`), 3D Helmert alignment from a correspondences CSV, point-to-plane ICP, earthwork volumes, cloud-to-cloud and cloud-to-surface diff, LandXML 1.2 surface reading, corridor alignment and curb template stepping, overhead clearance, and GeoTIFF raster export.
- **Saved camera viewpoints, smooth flythroughs & MP4 export:** `Survey -> Camera & Flythrough…` (or `Export -> Flythrough Video (.mp4)…`) lets you save, name, reorder, update, and delete camera viewpoints stored in `.pcc.json` workspaces, play smooth real-time flythroughs without resetting undo history, and export frame-exact H.264 `.mp4` videos at chosen resolution and FPS (using `ffmpeg` on PATH or `PCC_FFMPEG_BIN`). Full MCP parity via `pcc_get_camera`, `pcc_set_camera`, `pcc_list_viewpoints`, `pcc_add_viewpoint`, `pcc_update_viewpoint`, `pcc_delete_viewpoint`, `pcc_play_camera_path`, `pcc_stop_camera_path`, and `pcc_export_flythrough`.
- **Dual-surface (Human GUI + Agent/MCP + Headless CLI):** Run interactively via `pcc-ui` or automate via `pcc` CLI (`inspect`, `classify-ground`, `align`, `volume`, `diff`, `alignment`, `template-step`, `clearance`, `raster`, `subsample`, `gcp-check`, `surface`, `export`, `export-ifc`, `export-bcf`, `ifc-audit`, `ifc-fix`, `export-sim`, `crop`, `segment`, `merge`, `transform`, `demo-export`, `mcp`) and `pcc mcp` stdio MCP server (`pcc.live_view`, `pcc.edit`, `pcc.measure`, `pcc_profile_section`, `pcc.append_clouds` / `pcc_append_clouds`, `pcc.export_survey` / `pcc_export_survey`, `pcc.export_ifc` / `pcc_export_ifc`, `pcc.load_mesh` / `pcc_load_mesh`, `pcc.diff_mesh` / `pcc_diff_mesh`, `pcc.export_bcf` / `pcc_export_bcf`, `pcc.ifc_audit` / `pcc_ifc_audit`, `pcc_ifc_fix`, `pcc.export_sim` / `pcc_export_sim`, `pcc_classify_ground`, `pcc_align`, `pcc_volume`, `pcc_diff`, `pcc_alignment`, `pcc_template_step`, `pcc_clearance`, `pcc_export_raster`, `pcc_subsample`, `pcc_crop_box`, `pcc_segment`, `pcc_scene_list`, `pcc_scene_select`, `pcc_scene_mutate`, `pcc_scene_merge`, `pcc_scene_transform`, `pcc_load_gcp`, `pcc.build_surface` / `pcc_build_surface`, `pcc.set_units` / `pcc_set_units`, `pcc_fence_edit`, `pcc.report_bug`, and more).
- **Survey exports with receipt provenance:** Export classified/cropped `.laz`/`.las`, `PNEZD`/`PENZD` CSV, and 3D Survey GeoJSON via the UI `Export` menu, CLI `pcc export`, or `pcc_export_survey` MCP tool.
- **Open-core local-first AI:** The desktop workbench, CLI, and MCP server are **Apache-2.0** and free forever. Plug in North Idaho Labs' local air-gapped workstation engine (`$1,499` one-time for 365 days of updates, downloaded weights keep working offline with zero annual seat lock-in, zero-copy local path handoff) or pay-as-you-go cloud GPU runs (`$79 / $199` at `https://cad.northidaholabs.com/`) for automated LiDAR corridor, Thermal PV, GPR, and Sonar extraction.

## Workspace Layout
- `crates/pcc-core`: `f64` spatial engine, streamed LAS/LAZ, ASCII/XYZ text, and pure-Rust ASTM `.e57` multi-scan readers, R12 (AC1009) 3D DXF I/O, QA Review Queue, streaming SHA-256 `receipt.json` provenance, and `nilabs` local/cloud client interface.
- `crates/pcc-render`: `wgpu` point-cloud renderer, WGSL GPU colormapping and real-time cross-section clipping, orbit/pan/zoom camera.
- `crates/pcc-ui`: `egui` native desktop application (drag-and-drop, `Cmd/Ctrl+K` palette, QA Review Queue, live slicer).
- `crates/pcc-cli`: `pcc` headless CLI (`inspect`, `classify-ground`, `align`, `volume`, `diff`, `alignment`, `template-step`, `clearance`, `raster`, `subsample`, `gcp-check`, `surface`, `export`, `crop`, `segment`, `merge`, `transform`, `demo-export`, `mcp`).

## Quickstart

```bash
# Launch the native desktop app (pass an optional .las/.laz/.xyz file or use the built-in demo corridor)
cargo run --release -p pcc-ui -- [path/to/corridor.laz]

# Inspect a point cloud from the CLI (JSON summary)
cargo run --release -p pcc-cli -- inspect path/to/corridor.laz

# Start the stdio MCP server for Claude Code / Cursor / Antigravity
cargo run --release -p pcc-cli -- mcp

# Generate a redacted local bug report bundle (air-gap default; add --submit with human approval)
cargo run --release -p pcc-cli -- report-bug \
  --title "Short summary" \
  --description "Expected vs actual behavior" \
  --component native_extract \
  --severity high
```

## Agent & CLI Bug Reporting
Agents and users can report bugs via `pcc report-bug` (alias `pcc bug-report`), the `pcc_report_bug` MCP tool, or the [Agent Bug Report GitHub template](https://github.com/northidaholabs/pointcloudcraft/issues/new?template=agent_bug_report.yml).
- **Air-gap safe by default:** Reports are written locally (`pcc.bug_report.v1`). Structured metadata never reads or attaches raw point clouds, cloud filenames, or 3D coordinates, and automated redaction scrubs local paths, spatial/CAD/data filenames, tokens (`nilc_*`, `ghp_*`, `Bearer`, bare 64-hex control tokens), and free-text emails. Review the local JSON before submitting.
- **Explicit opt-in submission:** Pass `--submit` (CLI) or `submit: true` (MCP) only after human approval to POST the redacted payload over HTTPS to `https://cad.northidaholabs.com/api/corridor/bugs`.

## Update Checks
On desktop startup, PointCloudCraft performs at most one non-blocking HTTPS GET per launch and per 24 hours to the GitHub Releases `latest` endpoint for `northidaholabs/pointcloudcraft` (3s timeout, no retries, silent when offline). It sends only `User-Agent: PointCloudCraft/<version>` and `Accept: application/vnd.github+json` with no telemetry. Drafts and prereleases are ignored. When a newer stable release exists, a dismissible banner offers `Open release page` (no silent download or self-replace), `Skip this version`, and `winget upgrade NorthIdahoLabs.PointCloudCraft` on WinGet installs. Turn checks off via `Settings -> Check for updates`, `PCC_NO_UPDATE_CHECK=1`, `--offline`, or `PCC_OFFLINE=1` / `PCC_AIRGAP=1` / `PCC_AIR_GAPPED=1`. Update checks are always off in `pcc` CLI and `pcc mcp` headless runs.
## Model Updates

PointCloudCraft makes no network call for model updates. On launch, and every hour while it runs, it reads `update-status.json` from the nilabs config folder (`~/.config/nilabs/`, or next to `NILABS_CONFIG`). nilabs writes that file when you run `nilabs update --check` or turn on the daily check.

When a newer model is available, a small banner says "New model available (vX)." with an Update button. Update runs `nilabs update`, shows progress and the result, and reloads the installed model. When model updates end within 30 days, the banner shows the date, plus a renewal link when the license server sends one. If the status file is missing, no banner shows. Dismiss hides the banner for that model version only.

PointCloudCraft shows one update notice at a time in the update banner. An expired model update entitlement comes first, then a PointCloudCraft app update, then a model update, then an upcoming renewal reminder. "+1 more" shows the next notice. Dismiss removes the current notice and shows the next.

PointCloudCraft loads the models nilabs installs for it. It uses the active version recorded in `~/.nilabs/models/latest.json`, then the highest-versioned `corridor-*` folder, then the `corridor` folder. `nilabs update --rollback` switches PointCloudCraft back to the previous model.

## License
`PointCloudCraft` (`pcc-core`, `pcc-render`, `pcc-ui`, `pcc-cli`) is licensed under the **Apache-2.0 License**. North Idaho Labs' trained AI model weights and local inference engine are proprietary and licensed separately.
