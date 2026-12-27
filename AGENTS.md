# PointCloudCraft — Agent Rules

- **Use a PR for every change.** Never commit directly to `main`.
- **Proactive testing is always on (3 layers):**
  1. **Every PR (before merge):** `cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace -q` (including `real_laz_e2e` and `real_cli_e2e`). On any PR touching `crates/pcc-ui/**`, also run `python3 -m cad.harness ux-walkthrough` (from `~/Projects/northidaholabs`) and visually inspect the captured screenshots before merge.
  2. **Every release tag or site deploy:** Full `python3 -m cad.harness run` (`pkg_sync`, `dist_live`, `rust_quality`, `eval_quality`) + `persona --live` + full 3-journey `ux-walkthrough`.
  3. **Scheduled daily sweep:** Unattended `cad.harness run` + `ux-walkthrough` catches silent drift (broken release links, UI regressions, eval drops) before a user hits them.
- **Rust file-size ratchet:** Keep non-test lines `<= 800` per `.rs` file (`crates/pcc-ui/src/main.rs <= 600`).
- **Buyer-driven feature scope:** Keep testing proactive and continuous, while letting real surveyor/buyer signal drive new features and redesigns.
- **Bug reporting & immediate auto-fix policy:**
  - **Report immediately:** Any NILabs agent that finds a PointCloudCraft bug files it via `~/Projects/agent-bus/bin/pcc_bug_bridge.py report --actor <slug> --severity <blocker|high|medium|low> --component <...> --title "..." --description "..." --repro "..." --error "..."`.
  - **Fix immediately (standing auth):** Unlike `work.owed`, any coding agent woken for or seeing a `status=new` `pcc.bug_reported` bug has standing authorization from Jim to fix it immediately without waiting for approval:
    1. Claim: `~/Projects/agent-bus/bin/pcc_bug_bridge.py triage <bug_id> --status in_progress --actor <slug>`.
    2. Branch cleanly: `wt new fix/<bug_id> --repo ~/Projects/pointcloudcraft`.
    3. Write a failing regression test first (plus wire/integration test for cross-repo/API bugs), implement the minimal fix, and pass `cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace -q` (plus `python3 -m cad.harness ux-walkthrough` if touching `crates/pcc-ui/**`).
    4. Push and open a PR on `northidaholabs/pointcloudcraft` (never commit to `main`; merging and releasing remain Jim's call).
    5. Update ledger: `pcc_bug_bridge.py triage <bug_id> --status fixed --pr <PR_URL> --actor <slug>` (or `--status triaged --note "<blocker>"` if blocked or needing a product decision).
