# Changelog

All notable changes to PointCloudCraft are documented in this file.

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
