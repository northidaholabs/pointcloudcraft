# PointCloudCraft (PCC) by North Idaho Labs

A free, cross-platform, zero-browser, AI-native point-cloud-to-CAD desktop workbench built in **Pure Rust + `wgpu` + `egui`** for **Windows (DX12/Vulkan)**, **macOS (Metal / Apple Silicon)**, and **Linux (Vulkan)**.

## Why PointCloudCraft
- **Zero-browser native performance:** Single native binary, `< 200 ms` cold start, direct-to-VRAM `wgpu` point-cloud rendering, `f64` world-space precision with camera-relative `f32` rendering (zero State Plane coordinate jitter), and GPU real-time cross-section slicing.
- **Zero-friction UX:** Drag-and-drop `.las`/`.laz` straight onto the canvas, universal `Cmd/Ctrl+K` command palette, and an interactive **Glass-Box QA Review Queue** (`A` Accept, `R` Reject, `Space` Next) with cryptographic `receipt.json` provenance.
- **Dual-surface (Human GUI + Agent/MCP + Headless CLI):** Run interactively via `pcc-ui` or automate via `pcc` CLI and `pcc mcp` stdio MCP server.
- **Open-core local-first AI:** The desktop workbench, CLI, and MCP server are **Apache-2.0** and free forever. Plug in North Idaho Labs' local air-gapped workstation engine (`$1,499` one-time for 365 days of updates, downloaded weights keep working offline with zero annual seat lock-in, zero-copy local path handoff) or pay-as-you-go cloud GPU runs (`$79 / $199` at `https://cad.northidaholabs.com/`) for automated LiDAR corridor, Thermal PV, GPR, and Sonar extraction.

## Workspace Layout
- `crates/pcc-core` — `f64` spatial engine, streamed LAS/LAZ reader, R12 (AC1009) 3D DXF I/O, QA Review Queue, streaming SHA-256 `receipt.json` provenance, and `nilabs` local/cloud client interface.
- `crates/pcc-render` — `wgpu` point-cloud renderer, WGSL GPU colormapping & real-time cross-section clipping, orbit/pan/zoom camera.
- `crates/pcc-ui` — `egui` native desktop application (drag-and-drop, `Cmd/Ctrl+K` palette, QA Review Queue, live slicer).
- `crates/pcc-cli` — `pcc` headless CLI (`inspect`, `demo-export`, `mcp`).

## Quickstart

```bash
# Launch the native desktop app (pass an optional .las/.laz file or use the built-in demo corridor)
cargo run --release -p pcc-ui -- [path/to/corridor.laz]

# Inspect a point cloud from the CLI (JSON summary)
cargo run --release -p pcc-cli -- inspect path/to/corridor.laz

# Start the stdio MCP server for Claude Code / Cursor / Antigravity
cargo run --release -p pcc-cli -- mcp
```

## License
`PointCloudCraft` (`pcc-core`, `pcc-render`, `pcc-ui`, `pcc-cli`) is licensed under the **Apache-2.0 License**. North Idaho Labs' trained AI model weights and local inference engine are proprietary and licensed separately.
