## Summary
<!-- What changed, why, and linked bug ID (`pcc-...`) or backlog gap -->

## Testing
- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --workspace --all-targets -- -D warnings`
- [ ] `cargo test --workspace -q` (includes `real_laz_e2e` and `real_cli_e2e`)
- [ ] If touching `crates/pcc-ui/**`: ran `python3 -m cad.harness ux-walkthrough` (from `~/Projects/northidaholabs`) and visually inspected the captured PNG screenshots

## Feature Docs & Marketing Sync
- [ ] `CHANGELOG.md` updated under `## [Unreleased]`
- [ ] `README.md` updated if shortcuts, formats, UI workflows, or CLI/MCP tools changed
- [ ] `docs/marketing-manifest.yaml` updated with `since: "unreleased"`, target `marketing_surfaces`, and `required_terms` (for user-facing features)
- [ ] `docs/practitioner-feature-gaps.md` status updated if closing a backlog gap
- [ ] If release-ready: companion `northidaholabs` marketing PR linked (`cad/pointcloudcraft/index.html`, comparison/guide pages, `cad/harness/objectives.yaml`, `deal/pipeline.md`, and refreshed screenshots if UI changed)
