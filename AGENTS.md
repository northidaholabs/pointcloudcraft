# PointCloudCraft — Agent Rules

- **Use a PR for every change.** Never commit directly to `main`.
- **Proactive testing is always on (3 layers):**
  1. **Every PR (before merge):** `cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace -q` (including `real_laz_e2e` and `real_cli_e2e`). On any PR touching `crates/pcc-ui/**`, also run `python3 -m cad.harness ux-walkthrough` (from `~/Projects/northidaholabs`) and visually inspect the captured screenshots before merge.
  2. **Every release tag or site deploy:** Full `python3 -m cad.harness run` (`pkg_sync`, `dist_live`, `rust_quality`, `eval_quality`) + `persona --live` + full 3-journey `ux-walkthrough`.
  3. **Scheduled daily sweep:** Unattended `cad.harness run` + `ux-walkthrough` catches silent drift (broken release links, UI regressions, eval drops) before a user hits them.
- **Rust file-size ratchet:** Keep non-test lines `<= 800` per `.rs` file (`crates/pcc-ui/src/main.rs <= 600`).
- **Buyer-driven feature scope:** Keep testing proactive and continuous, while letting real surveyor/buyer signal drive new features and redesigns.
