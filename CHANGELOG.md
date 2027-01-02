# Changelog

All notable changes to PointCloudCraft are documented in this file.

## [Unreleased]

### Added
- **Saved camera viewpoints, smooth flythroughs, and MP4 export (`Survey -> Camera & Flythrough…`, `Export -> Flythrough Video (.mp4)…`, #142):** save, name, reorder, update, and delete camera viewpoints (eye, target, up, vertical FOV, and leg duration) inside `.pcc.json` workspaces. Play viewpoints or inline station sequences in real time with smooth spline, linear, or step interpolation without reloading the workspace or clearing undo. Export frame-exact H.264 `.mp4` videos at custom resolution and FPS (requires `ffmpeg` on PATH or `PCC_FFMPEG_BIN`). Matching RPC and MCP tools: `pcc_get_camera`, `pcc_set_camera`, `pcc_list_viewpoints`, `pcc_add_viewpoint`, `pcc_update_viewpoint`, `pcc_delete_viewpoint`, `pcc_play_camera_path`, `pcc_stop_camera_path`, and `pcc_export_flythrough`.
- **Scalar Fields panel (`Survey -> Scalar Fields…`, `Scalar` lens, shortcut `5`):** view LAS Extra Bytes, PLY and ASCII scalar fields with a live histogram, five colormaps and clamp sliders. Do `f64` math on fields and filter a value range to a new cloud or an ASPRS class, with Undo. Colors go into exported RGB only if you tick "Bake active colormap into RGB on export" (`bake_rgb`). JSON-RPC and MCP: `pcc.scalar_list`, `pcc.scalar_display`, `pcc.scalar_filter`, `pcc.scalar_calc`.
- **Cloud-to-Mesh deviation as scalar fields:** BIM deviation runs attach `mesh_diff_signed` and `mesh_diff_abs` (meters) plus `mesh_diff_element_idx`. Headless `pcc_diff_mesh` can write them with `out_cloud` and bake colors with `bake_rgb`.

### Changed
- **Deviation colors no longer overwrite RGB:** Cloud-to-Mesh BIM deviation and Surface / Epoch Diff now keep results as scalar fields (`mesh_diff_signed`, `diff_delta`) and show them with the Diverging colormap. Your original colors stay unless you opt in with `bake_rgb: true`.

## [1.4.1] - 2027-01-01

### Added
- **App update notice (#120)**: PointCloudCraft tells you when a newer version is available. This notice is on by default and is opt-out: turn it off in Settings with **Check for updates**, or run PointCloudCraft with `--offline`. When enabled, the desktop app checks GitHub Releases at startup, at most once every 24 hours. The notice opens the release page. PointCloudCraft doesn't download or install the update itself.
- **Model update banner (#123)**: PointCloudCraft reads the local `update-status.json` file that nilabs writes, both on launch and every hour, and makes no network call. The banner shows "New model available (vX)." with an Update button that runs `nilabs update`, shows progress and the result, and reloads the installed model. When model updates end within 30 days, the banner shows the date, plus a renewal link when the license server sends one. The banner shows nothing when the file is missing. Dismiss hides the banner for that model version only. It needs nilabs 0.2.3 or later.
- **One update notice at a time (#123)**: the update banner shows an expired entitlement first, then a PointCloudCraft app update, then a model update, then an upcoming renewal reminder, with a "+N more" button for the other notices.
- **Versioned model discovery (#123)**: loads the active nilabs model from `latest.json`, then the highest-versioned `corridor-*` folder, then `corridor`. Updates and `nilabs update --rollback` change the model PointCloudCraft loads.
- **Tests for matching RPC and MCP tools (#121)**: automated tests check that the command interfaces offer the same operations. The description of the scene change tool now says that deleting a cloud removes it from the live scene.
- **WinGet manifests for v1.4.0 (#117)**: the repository includes the packaging files needed to submit the previous release to WinGet.

### Changed
- **Renderer support for scalar-field coloring (#115)**: the renderer can now color points by a numeric value attached to each point. The viewer does not offer this display mode yet.

### Fixed
- **OpenUSD exports (#116)**: exported `.usda` files now put IFC identifiers where other programs expect them, so OpenUSD can open the scene.
- **BCF exports (#116)**: BCF 2.1 and 3.0 files now follow their format rules more closely, including camera and visibility information.
- **IFC audit (#116)**: alignment segments that belong to a road or rail alignment are no longer wrongly reported as having no parent.

## [1.4.0] - 2026-12-31

### Added
- **Pure-Rust Survey-Locked Sim & Robotics Export Pack (`Export -> Sim / Robotics Pack (.usda + Nav2)…` / `pcc export-sim` / `pcc.export_sim` / `pcc_export_sim`)**: compiles a registered scene into plain-text OpenUSD (`scene.usda` with `metersPerUnit = 1.0`, `upAxis = "Z"`, `UsdPhysics.CollisionAPI`, `ifcGuid`, `worldOrigin`, and `receiptSha256`), binary glTF 2.0 (`scene.glb` preserving `extras.ifc_guid`), ROS 2 / Nav2 2D occupancy grid(s) (`map.pgm` + `map.yaml` or multi-floor `map_floor_<N>.*`, ignoring overhead beams above `z_max` and noise classes `7, 18`), voxelized `anchor_static.laz` ICP localization prior, `sim_manifest.json`, and `receipt.json`; also gives the BIM modal windows opaque panel fills and staggered default positions.
- **Pure-Rust IFC / IDS 1.0 Pre-Flight Auditor & Non-Destructive Metadata Fixer (`Survey -> IFC / IDS Pre-Flight Audit…` / `pcc ifc-audit` / `pcc ifc-fix` / `pcc.ifc_audit` / `pcc_ifc_audit` / `pcc_ifc_fix`)**: parses `IFC2X3`, `IFC4`, and `IFC4X3_ADD2` STEP files (comments, multiline, escaped strings, typed selects) into an indexed graph, evaluates structural hygiene (duplicate/malformed GUIDs, missing/non-finite CRS/MapConversion, unit mismatch, orphan elements, empty `Pset_*`) and buildingSMART **IDS 1.0 XML** (all 6 core facets + `xs:restriction` bounds/enum/pattern), emits `pcc.ifc_audit.v1` JSON, standalone HTML, and optional `.bcfzip` decks, and performs opt-in non-destructive metadata fixes preserving geometry entities byte-identical with `old_guid -> new_guid` patch logs (`pcc.ifc_fix_patch.v1`) and `receipt.json`.
- **Lossless 10-variant `ScalarField` core engine & LAS/PLY/ASCII scalar I/O (`crates/pcc-core/src/scalar_field.rs`, `scalar_io.rs`, `scalar_las_vlr.rs`, `scalar_merge.rs`, `scalar_text_io.rs`)**: adds 1:1 `I8`/`U8`/`I16`/`U16`/`I32`/`U32`/`I64`/`U64`/`F32`/`F64` typed scalar storage with packed 1-bit `valid_mask`, LAS 1.4 Extra Bytes (`data_type 1..=10`, multi-channel `11..=30`, opaque `data_type 0`, unnamed descriptors preserved as opaque, streaming chunk decoder with graceful fallback warning on non-conformant VLRs, `no_data_bit` or companion `<name>_valid` fallback, per-point LAS attribute preservation for Extra Bytes round-trips with 0 B/pt overhead on files without Extra Bytes, 32-byte name & collision checks), PLY/ASCII custom scalar round-trips (safe header checks, range-checked `mask_fill`, lossless masked text import, streaming ASCII reader with unified row validation), lossless heterogeneous `merge_clouds` (fail-closed on mismatched scale/offset, unit, or incompatible types unless `allow_lossy_scalar_widen`), `subset_cloud`/`split_cloud`/`subsample_point_cloud` 1:1 slicing, `ScalarOp` `f64` arithmetic, `bake_scalar_rgb` (fail-closed on missing field), `encode_aux_u32` (`SCALAR_NODATA_U32 = 0x7FC0_0001u32`), and `attach_diff_scalar_field` core API (PR 2a; GPU `aux_u32`, UI panel, CLI/MCP, and `pcc diff` migration + `### Changed` note land in PR 2b).
- **Pure-Rust Reference Mesh / Explicit-Mesh IFC reader, Cloud-to-Mesh Deviation & BCF 2.1/3.0 Export (`Survey -> BIM Reference Mesh / Deviation…` / `Export -> BCF Issues (.bcfzip)…` / `pcc diff --mesh` / `pcc export-bcf` / `pcc_load_mesh` / `pcc_diff_mesh` / `pcc_export_bcf`)**: loads `.obj`, `.glb`/`.gltf` 2.0 (preserving node transforms and `extras.ifc_guid`), and explicit tessellated `.ifc` (`IfcTriangulatedFaceSet`, `IfcPolygonalFaceSet`, `IfcFacetedBrep` with `IfcLocalPlacement` and `IfcMapConversion`), emitting structured `unsupported_implicit_ifc_solids_skipped` warnings for implicit CSG/swept solids; computes parallel `f64` AABB BVH signed distances with per-element `P50`/`P95`/`RMSE` stats and wireframe viewport overlay; exports pure-Rust `.bcfzip` issue archives with XML viewpoints, IFC GUID selections, PNG snapshots, and SHA-256 `receipt.json`.
- **Pure-Rust `IFC4X3_ADD2` corridor, surface & feature export (`Export -> IFC 4.3 (.ifc)…` / `pcc export-ifc` / `pcc.export_ifc` / `pcc_export_ifc`)**: exports bare-earth TIN surfaces (`IfcGeographicElement` / `IfcTriangulatedFaceSet`), corridor alignments (`IfcAlignment` / `IfcAlignmentHorizontal` + `IfcPolyline` fallback), and DXF/QA features (`IfcKerb`, `IfcPavement`, `IfcSign`, `IfcSignal`, `IfcDistributionElement`, `IfcRamp`, `IfcPipeFitting`) with `IfcMapConversion` `f64` georeferencing, `m`/`us-ft`/`intl-ft` unit conversion, `Pset_PccExtraction` metadata, deterministic 22-char `IfcGloballyUniqueId`s, and sibling SHA-256 `receipt.json` provenance.
- **Multi-object Scene Tree, 4×4 affine transforms & streaming LAS/LAZ merge (`pcc merge`, `pcc transform`, `pcc_scene_*`, `Survey -> Scene Tree…`)**: manage up to 32 clouds each with its own `f64` `origin_world` (visibility, active selection, rename, clone, delete, merge, and 4×4 affine transform with bottom-row `[0,0,0,1]` and singularity checks plus midpoint re-origining and `8,192 m` half-extent guard). Streaming `pcc merge` enforces CRS/unit compatibility, preserves exact `i32` coordinates when inputs share identical `(scale, offset)`, and reconciles differing grids to the finest scale with grid-snapped offsets. Tier-2 undo uses a RAM-scaled unified undo/redo budget (`clamp(25% RAM, 256 MiB, 4 GiB)`, overrideable via `PCC_UNDO_BUDGET_MB`) for bit-exact transform undo on large scans.
- **On-screen point-pair picking for registration (`Survey -> Align by Point Pairs...`)**: choose an aligned cloud and a reference cloud, click matching points in the 3D view with snap to the nearest real point, edit or delete numbered pairs, watch live per-pair residuals and RMS, fix or allow scale, optionally lock Z rotation, apply the Helmert transform with undo, optionally refine with the existing point-to-plane ICP, save or load the same correspondences CSV the CLI uses, and export the 4x4 matrix.
- **XYZ and ASCII text point cloud import (`.xyz`, `.txt`, `.csv`, `.asc`, `.pts`)**: stream-parses space, comma, semicolon, or tab delimited files with optional headers and comment lines, a column-mapping dialog for X/Y/Z/RGB/intensity/classification, remembered last mapping, locale comma-decimal detection, `f64` global-shift precision, and File Open, drag-and-drop, CLI `inspect`/`audit`, and MCP `pcc_inspect_cloud` / `pcc_live_open` wiring.

### Fixed
- **LandXML import of ISO-8859-1 and UTF-16 files**: surface and alignment readers now decode LandXML that is not UTF-8, including files declared as ISO-8859-1.
- **LandXML surface import**: reads the first TIN surface only, skips non-TIN surface records, resolves `<P pntRef>` points from `<CgPoint>`, and skips faces marked invisible.
- **LandXML alignment import**: resolves `<Start>` / `<End>` / `<Center>` points stored as `pntRef`, and uses a curve `length` attribute to choose the matching arc when `rot` disagrees.

## [1.2.0] - 2026-12-31

### Added
- **Bare-earth ground classification (`pcc classify-ground` / `pcc_classify_ground` / `Survey -> Bare-Earth Ground (CSF)`)**: classifies unclassified scans into ASPRS Class 2 (Ground) and non-ground in place, keeps point order, and records undoable class deltas so Ground+Road, Road Z-Slab, and TIN DTM work on raw scans.
- **Datum shift, 3D Helmert registration, and point-to-plane ICP (`pcc align` / `pcc_align` / `GCP -> Apply ΔZ Bias` / `Survey -> Datum & 3D Align / ICP`)**: removes vertical bias from GCP check-shots, solves 6-parameter rigid or 7-parameter Helmert alignment from a correspondences CSV, and fine-aligns with voxelized point-to-plane ICP. Before/after RMSE and the transform are stored in `receipt.json`.
- **Earthwork volumes (`pcc volume` / `pcc_volume` / `Survey -> Earthwork Volumes`)**: computes Cut, Fill, and Net volume plus 2D/3D area against a best-fit plane, fixed datum Z, LandXML 1.2 TIN, or reference cloud, in cubic meters, cubic yards, or cubic feet, with CSV, JSON, DXF boundary, and `receipt.json` export.
- **Cloud-to-cloud and cloud-to-surface change detection (`pcc diff` / `pcc_diff` / `Survey -> Surface / Epoch Diff`)**: reads LandXML 1.2 surfaces and reports C2C (`ΔZ` / `Δ3D`) and C2S deviations with a histogram, P50/P95/RMSE, and optional QA flags. Display colors restore on export or clear.
- **Corridor alignment, stationing, and curb template stepping (`pcc alignment` / `pcc template-step` / `pcc_alignment` / `pcc_template_step` / `Survey -> Corridor Alignment & Curb Stepping`)**: imports DXF or LandXML 1.2 alignments, reports live station and offset, steps a curb template along the alignment, and exports station/offset CSV plus multi-station cross-section DXF.
- **Overhead clearance analysis (`pcc clearance` / `pcc_clearance` / `Survey -> Clearance Analysis`)**: measures vertical clearance and horizontal obstructions against a corridor alignment or XY grid, flags violations, and exports CSV, 3D DXF vectors, and `receipt.json`.
- **GeoTIFF raster export (`pcc raster` / `pcc_export_raster` / `Export -> GeoTIFF Raster`)**: writes georeferenced DSM, DTM, canopy height, hillshade, ortho RGB, and ortho intensity GeoTIFFs with a `.tfw` worldfile and SHA-256 `receipt.json`.
- **Point cloud subsampling (`pcc subsample` / `pcc_subsample` / `Survey -> Subsample Cloud…`)**: writes a new LAS/LAZ cloud and leaves the source unchanged. Methods are random by target count or percent, spatial by minimum point spacing in cloud units, and voxel grid. Classification, intensity, RGB, and GPS time are kept. LAS/LAZ/COPC inputs stream without loading the full source. The desktop action is undoable.
- **Steadier topography AI results**: the optional topography model now checks each patch in all 8 rotations and flips and averages the results before it scores confidence.
- **Segment and crop to a new cloud (`pcc segment` / `pcc crop` / `pcc_segment` / `pcc_crop_box` / `Survey -> Segment to New Cloud` / `Survey -> Crop Box`)**: screen-space polygon segment, fence or current-selection segment, keep inside or outside, optional undoable cut, and an oriented 3D crop box with drag handles plus numeric center, size, and rotation. Extracted clouds keep XYZ, RGB, intensity, and ASPRS class and export through the existing LAS/LAZ path. With COPC streaming you can load a crop region in full. Cut stays unavailable until that region is loaded.
- Licensed AI model bundles (`.nilm`) now include the optional topography and airborne models. PointCloudCraft checks each bundle and loads it in memory, so decrypted model files never touch your disk.

### Changed
- JSON and DXF exports no longer include drafting or survey disclaimer fields.
- Plainer wording in the README and changelog. Performance notes keep their numbers.
- The `pcc audit` CLI help and `pcc_audit_scan` MCP description now list 1-unit grid density, P10 density, and CRS warnings.

### Fixed
- **GCP vertical alignment class filter (`pcc align --gcp --ground-only` / `pcc_align`)**: check-shot sampling can now restrict to ASPRS Ground (2) and Road (11), matching `pcc gcp-check --ground-only`, so roof and canopy returns no longer pull the datum shift.

## [1.1.0] - 2026-12-30

### Performance
- **16-byte quantized compute rasterization & GUI adoption**: added `cs_raster_u64_q16` (single-pass 64-bit `atomicMin`) plus `cs_depth_q16` / `cs_color_q16` (32-bit fallback) so `Compute Rasterizer` runs directly on 16-byte quantized spatial chunks without falling back to hardware raster, switched desktop spatial uploads to `upload_spatial_quantized_chunks`, which cut wall time and VRAM (`compute_u64_q16_sse_pt2.0`: `0.612 ms` wall / `0.374 ms` GPU / `1,633 FPS` with `-18.4%` VRAM on a 200 m public corridor LiDAR dataset; `1.608 ms` wall / `0.715 ms` GPU / `621.8 FPS` with `-7.0%` VRAM on USGS 28.8M).
- **COPC 1.0 region-materialize bridge**: added `CopcStreamSource::materialize_region` (coarse-to-fine parallel batch decode with early point cap), `MaterializedRegion`, async `Load Region` / `Load Sliced Region` controls when streaming `.copc.laz`, and the `copc:materialize` palette command so Fence, Surface, Profile, and Native ONNX extract work on cropped sub-regions of massive COPC files.
- **CI workflow hardening**: added non-test file-size ratchet check and CPU-only `pcc-render --lib` / `pcc-ui --lib` tests to `.github/workflows/ci.yml`.
- **16-byte quantized spatial chunks & out-of-core COPC 1.0 LRU streaming**: added `shader_q16.wgsl` quantized chunk rendering (`<= 64 m` span, `< 1 mm` precision error; `18.4%` VRAM saved on a 200 m public corridor LiDAR dataset and `7.0%` on USGS 28.8M at identical `0.247 ms` / `0.332 ms` SSE LOD frame times) and `CopcStreamSource` + root-pinned `CopcLruStreamer` (`PCC_COPC_VRAM_BUDGET_MB`, default `2 GiB`) for instant COPC 1.0 open (`0.7 ms` open, `35.7 ms` root first frame, `8.29 MB` VRAM for 65/2,093 nodes at `2,618 FPS` steady state on a 6.28M-point fixture) with resident-node picking and status-bar telemetry.
- **Spatial chunk index, SSE LOD, and chunk-accelerated ray picking**: added non-mutating parallel `SpatialIndex` (`<= 131k` pts/leaf with golden-ratio intra-chunk shuffle), per-chunk Screen-Space Error (SSE) LOD (`Adaptive SSE LOD` toggle in `Engine` menu, auto-active `>2M` pts), and front-to-back AABB ray picking (`0.319 ms` vs `9.32 ms` on a 20M-point public corridor LiDAR dataset; `hw_persp_sse_lod` at `0.334 ms` / `1,681 FPS` on a public corridor LiDAR dataset and `0.247 ms` / `2,253 FPS` on USGS 28.8M; `spatial_hw_zslab` `2.97×` faster on USGS).
- **Single-pass 64-bit atomic compute rasterizer (`SHADER_INT64_ATOMIC_MIN_MAX`)**: automatically enables `compute_raster_u64.wgsl` when supported by Vulkan/DX12/Metal adapters with automatic 32-bit 2-pass fallback, cutting a public corridor LiDAR dataset `compute_pt2.0` to `0.642 ms` GPU (`1,067 FPS`) and USGS `compute_pt2.0` to `1.696 ms` GPU (`544 FPS`).
- **Decoupled 3D line-overlay render cache**: Measure/Draft/Fence/QA line updates now composite over the cached point-cloud color + depth buffers (`0` point-cloud re-rasterizations), cutting USGS 28.8M line updates from `15.79 ms` to `0.11 ms` wall (`0.014 ms` GPU).
- **Per-chunk CPU culling (`class_mask`, `slice`, `hide_sor_outliers`)**: tracks per-chunk class bitmasks and non-outlier flags at upload time to skip hidden/out-of-slice chunks before issuing draw or compute work (`1.83×` faster Z-slab and `1.34×` faster `Ground+Road` on USGS 28.8M; `589×` on an unclassified public corridor LiDAR dataset `Ground+Road`).
- **Compute rasterizer quick wins**: added read-first `atomicLoad` early-out before `atomicMin` (`1.25×` faster `compute_pt2.0` on USGS 28.8M), 2-pass separable min-depth dilation (`cs_dilate_h` + `fs_resolve_v`) for large splats (`r >= 3`), and lazy VRAM allocation of compute framebuffers.
- **Hardware Early-Z fast path & HiDPI drag scaling**: added no-`discard` `fs_points_fast` pipeline for `<= 2.5 px` splats, plus default-on `HiDPI Drag Scale` (`1.0×` logical resolution while dragging, full DPI when idle) in the `Engine` menu.
- **Headless GPU benchmark & `pcc-render` modularization**: added `RenderMetrics`, optional `TIMESTAMP_QUERY` `GpuTimer`, `examples/render_bench.rs`, and split `renderer.rs` into focused modules (`frustum`, `lines`, `types`, `metrics`, `compute`, `targets`, `renderer`, all `<= 800` non-test lines).

## [1.0.0] - 2026-12-29

### Added
- **Unified `.e57` and multi-tile drag-and-drop routing**: routes `.e57` drops straight to the pure-Rust ASTM E57 reader and unifies multi-file cloud drops through `file_actions.rs` with loading guards, pathless-entry skip notices, and failure-safe queue cleanup (#73).
- **Top-bar v1.0.0 spacing polish**: shortened `+ Tiles` and `Export` stepper pills for clean breathing room at 1440x900 and 1280x720.
- **Pure-Rust ASTM `.e57` multi-scan point cloud import**: direct `.e57` import with `f64` pose transforms and RGB support (#65).
- **Multi-tile point cloud loader**: append multiple `.las`/`.laz`/`.ply`/`.tzf` tiles into a shared `f64` `origin_world` frame with CRS/unit mismatch and duplicate-tile guards, a `Loaded Tiles` popover, composite `Receipt.input_tiles` provenance, and `pcc.append_clouds` / `pcc_append_clouds` RPC/MCP parity (#71).
- **GUI `File` menu, workspace Save/Load, and DXF/workspace drag-and-drop**: `File` menu, `Cmd/Ctrl+S/O` shortcuts, async Save/Load `.pcc.json` workspace and Open DXF overlay dialogs, and extension-routed drag-and-drop (#64).
- **Custom R12-validated layer codes & closed polygon drafting**: add custom R12-validated layer codes (persisted in `.pcc.json`) and closed polygon drafting (`C` / `Close Polygon`) with live 2D area readout (#62).
- **Survey exports (`.laz`/`.las`, `PNEZD`/`PENZD` CSV, 3D GeoJSON)**: classified/cropped `.laz`/`.las`, `PNEZD`/`PENZD` CSV, and 3D Survey GeoJSON exports with atomic writes, receipt provenance, CLI `pcc export`, and `pcc.export_survey` / `pcc_export_survey` parity (#63).
- **Arbitrary-bearing & 2-point baseline 2D cross-section profiles**: oriented 3D section box, perpendicular cross-track sampling with `class_mask` filtering, interactive 2-point baseline picking, and `pcc.profile_section` / `pcc_profile_section` RPC/MCP parity (#66).
- **GCP / check-shot vertical residuals (`pcc gcp-check`)**: GCP/check-shot CSV import (`PNEZD`/`PENZD`/auto), 3D residual pins, ASPRS 2014 `RMSE_Z`/`NSSDA 95%` accuracy stats, receipt summary, CLI `pcc gcp-check`, and `pcc.load_gcp` / `pcc_load_gcp` RPC/MCP parity (#68).
- **Non-mutating CRS/linear-unit override (`m` / `us-ft` / `intl-ft`)**: unit-converted DXF export, clickable top-bar CRS/units popover, and `pcc.set_units` / `pcc_set_units` RPC/MCP parity (#69).
- **2D polygon fence reclassify and hide/crop (`X`)**: interactive polygon fence tool with compact reversible Undo/Redo and `pcc.fence_edit` / `pcc_fence_edit` RPC/MCP parity (#70).
- **Bare-earth TIN DTM surface, contours & LandXML 1.2 export**: bare-earth TIN DTM surface builder, triangle-exact contours, LandXML 1.2 and R12 DXF contour export, `Surface & Contours` modal, CLI `pcc surface`, and `pcc.build_surface` / `pcc_build_surface` RPC/MCP parity (#72).
- **Inline QA `Modify / Edit` (`E`), point-asset editing, 3D vertex drag, and Undo/Redo safety**: edit ~80%-right AI detections in place (move/nudge, Pick-on-Cloud, reclassify, and 3D vertex drag) across `QA Flags` and point assets (`POLE`, `SIGN`, `SIGNAL`) with full Undo/Redo snapshot support and `pcc.edit` / `pcc_edit_feature` RPC/MCP parity (#55).
- **Practitioner quick wins**: 1-click `Ground+Road` (`2, 11`) preset, perceptual Intensity colormaps (`Grayscale / Paint / Ironbow`), deterministic Statistical Outlier Removal (SOR) + `Hide Noise` (`7, 18`), True Orthographic projection (`O` / `Top Ortho`) with ortho-aware EDL, and `pcc_live_view` schema parity (#56).
- **2D Cross-Section DXF overlay & click-to-measure**: Liang-Barsky slab clipping and cyan piercing markers inside the 2D profile pane, click-to-measure `ΔZ / ΔCross / Slope Dist / grade%`, and `pcc.measure` validation (#57).
- **Selected-feature 3D highlight & 2D profile marker**: highlights the active QA/feature item in 3D with a label pill, oblique tilt, and 2D profile marker (#52).
- **Viewer practitioner controls**: GPU Intensity contrast stretch (`Min / Max` + `Paint` preset), 1-click `Road Z-Slab` clip-box preset, sibling `*-asprs-grid.bin` auto-load, and RPC/MCP controls (#48).
- **DXF vertex/segment snapping in Measure (`M`)**: `-> Nearest DXF` offset readout directly on curbs and road markings (#47).
- **Air-gap-safe agent bug reporting (`pcc.bug_report.v1`)**: `pcc report-bug` CLI, `pcc_report_bug` MCP tool, and automated path/filename/token/email redaction (#35).
- **Canonical `pcc-features` BEV crate**: shared feature extraction with `FEATURE_SPEC_HASH` verification, PyO3 bindings, and golden parity fixture (#34).
- **Packaging & registry distribution**: WinGet 1.6.0 manifests (`v0.6.0`), MCP `server.json`, `smithery.yaml`, GHCR Dockerfile (`ubuntu:26.04`), and Official MCP Registry publish workflow (#44, #49, #50, #51).

### Fixed
- **Windows contour DXF export (`os error 5` / `Access is denied`)**: open the staged contour DXF temp file with write access (`OpenOptions::new().write(true)`) before `sync_all()` so Windows `FlushFileBuffers` succeeds during `pcc surface` / LandXML+DXF export.
- **Measure (`M`) DXF-snap readout wrapping**: prevent the Measure (`M`) DXF-snap readout from wrapping mid-token (#77).
- **QA flag card reason on reclassify**: update the QA flag card reason when `reclassify_qa_flag` changes a flag's classification (#76).
- **GUI CLI flags (`--version`/`-V`, `--help`/`-h`, unknown flags)**: `pointcloudcraft --version`/`-V`, `--help`/`-h`, and invalid CLI flags now print version/usage or a usage error and exit cleanly (0 for version/help, 2 for invalid flags) instead of launching the GUI window (#75).
- **2D profile `class_mask` filtering**: respects active ASPRS class visibility mask in 2D cross-section sampling and cache keys (#53).

## [0.6.0] - 2026-12-27

### Added
- **Native Stage-2 `TopoPatchNet` ONNX inference**: embedded native curb-ramp / storm-inlet classification with `ADA_CURB_RAMP` and `STORM_INLET` DXF block output (#33).

## [0.5.1] - 2026-12-26

### Changed
- **Production Ed25519 verifying key**: compiled the North Idaho Labs production release Ed25519 public key into `pcc-core` (`DEFAULT_VERIFYING_KEY_HEX`) so offline `nilabs.lic` + encrypted `.nilm` bundles verify out of the box without setting `NILABS_VERIFYING_KEY_HEX`.

## [0.5.0] - 2026-12-26

### Added
- **Auto-routed multi-profile native zero-Docker ONNX** (`MLS v6.2` + `Airborne v7-any-sensor`): automatic profile routing plus explicit `Auto / MLS / Airborne` UI pills and `--profile` support across CLI, MCP, and JSON-RPC (#27).
- **Native `.tzf` support, live X9 Bridge 3D field cockpit, and 23-tool MCP parity**: direct Trimble `.tzf` loading, live X9 Bridge field cockpit integration, and expanded 23-tool MCP server parity (#29).
- **Offline Ed25519 license verification & in-memory `.nilm` ONNX loading**: offline cryptographic license checks, encrypted in-memory `.nilm` model loading, and license attribution in the UI (#30).

## [0.4.1] - 2026-12-26

### Added
- US Survey Feet unit support and 21-tool MCP parity (`pcc.extract_native` RPC and `pcc_extract_native` tool) (#26, #28).
