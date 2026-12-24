# PointCloudCraft — Agent Rules

- **Use a PR for every change.** Never commit directly to `main`.
- **Mechanical critic before merge:** `cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace -q`.
- **Rust file-size ratchet:** Keep non-test lines `<= 800` per `.rs` file (`crates/pcc-ui/src/main.rs <= 600`).
- **UX workflow critique trigger (UI PRs only):** On any PR touching `crates/pcc-ui/**`, run `python3 -m cad.harness ux-walkthrough` (from `~/Projects/northidaholabs`) and visually inspect the captured screenshots between mechanical checks and merge. Skip on pure CLI/core/render/doc PRs.
- **No proactive UX polish without buyer signal:** Prioritize real-user / blind `.laz` feedback and release blockers over speculative UI tweaks.
