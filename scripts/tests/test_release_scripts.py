"""Unit tests for scripts/bump_version.py and scripts/generate_winget_manifests.py."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


bump_version = _load("bump_version")
winget_gen = _load("generate_winget_manifests")


TEST_CRATES = ("pcc-cli", "pcc-core", "pcc-features", "pcc-render", "pcc-ui")


def _seed_repo(root: Path, version: str = "1.0.0") -> None:
    members = ", ".join(f'"crates/{c}"' for c in TEST_CRATES)
    (root / "Cargo.toml").write_text(
        f'[workspace]\nmembers = [{members}]\n\n[workspace.package]\nversion = "{version}"\n\n[workspace.dependencies]\nserde = "1.0"\n',
        encoding="utf-8",
    )
    for c in TEST_CRATES:
        c_dir = root / "crates" / c
        c_dir.mkdir(parents=True, exist_ok=True)
        (c_dir / "Cargo.toml").write_text(
            f'[package]\nname = "{c}"\nversion.workspace = true\n',
            encoding="utf-8",
        )
    py_dir = root / "crates" / "pcc-features-py"
    py_dir.mkdir(parents=True)
    (py_dir / "Cargo.toml").write_text(
        f'[package]\nname = "pcc-features-py"\nversion = "{version}"\n',
        encoding="utf-8",
    )
    (py_dir / "pyproject.toml").write_text(
        f'[project]\nname = "pcc-features"\nversion = "{version}"\n',
        encoding="utf-8",
    )
    (root / "server.json").write_text(
        json.dumps(
            {
                "version": version,
                "packages": [
                    {
                        "registryType": "oci",
                        "identifier": f"ghcr.io/northidaholabs/pointcloudcraft:{version}",
                    }
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    wf = root / ".github" / "workflows"
    wf.mkdir(parents=True)
    (wf / "publish-mcp.yml").write_text(
        f'on:\n  workflow_dispatch:\n    inputs:\n      version:\n        default: "{version}"\n',
        encoding="utf-8",
    )
    tpl = root / ".github" / "ISSUE_TEMPLATE"
    tpl.mkdir(parents=True)
    (tpl / "agent_bug_report.yml").write_text(
        f'  - type: input\n    id: app_version\n    attributes:\n      label: App Version\n      placeholder: "{version}"\n',
        encoding="utf-8",
    )
    lock_blocks = "\n".join(
        f'[[package]]\nname = "{c}"\nversion = "{version}"\n'
        for c in TEST_CRATES
    )
    (root / "Cargo.lock").write_text(lock_blocks, encoding="utf-8")
    (root / "CHANGELOG.md").write_text(
        "# Changelog\n\n## [Unreleased]\n\n### Added\n- Great feature.\n\n## [1.0.0] - 2026-12-29\n",
        encoding="utf-8",
    )
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "marketing-manifest.yaml").write_text(
        '# --- Unreleased (v1.2 test stack) ---\nfeatures:\n  - id: "old"\n    since: "1.0.0"\n  - id: "new"\n    since: "unreleased"\n',
        encoding="utf-8",
    )


class TestBumpVersion(unittest.TestCase):
    def test_rejects_bad_semver(self) -> None:
        for bad in ("v1.2.3", "1.2", "1.2.3-rc1", "", "abc"):
            with self.assertRaises(ValueError):
                bump_version.validate_semver(bad)

    def test_bump_check_drift_and_promotions(self) -> None:
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _seed_repo(root, "1.0.0")
            self.assertEqual(bump_version.main(["--verify-current", "--repo-root", str(root)]), 0)
            self.assertEqual(bump_version.main(["1.2.0", "--check", "--repo-root", str(root)]), 1)

            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc = bump_version.main(
                    [
                        "1.2.0",
                        "--promote-changelog",
                        "--promote-manifest",
                        "--date",
                        "2026-12-30",
                        "--repo-root",
                        str(root),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("Cargo.lock", err_buf.getvalue())
            self.assertIn("warning:", err_buf.getvalue())

            # Cargo.lock wasn't refreshed yet so --check must flag it, while all other files pass.
            issues = bump_version.sync_or_check(root, "1.2.0", apply=False)
            self.assertTrue(issues and all(i.startswith("Cargo.lock") for i in issues))

            # Simulate lock refresh and verify everything is consistent.
            lock_blocks = "\n".join(
                f'[[package]]\nname = "{c}"\nversion = "1.2.0"\n'
                for c in TEST_CRATES
            )
            (root / "Cargo.lock").write_text(lock_blocks, encoding="utf-8")
            self.assertEqual(bump_version.main(["--verify-current", "--repo-root", str(root)]), 0)
            self.assertEqual(bump_version.main(["1.2.0", "--check", "--repo-root", str(root)]), 0)

            # Verify changelog promotion + idempotency.
            cl = (root / "CHANGELOG.md").read_text(encoding="utf-8")
            self.assertIn("## [Unreleased]\n\n## [1.2.0] - 2026-12-30\n", cl)
            self.assertIsNone(
                bump_version._compute_promoted_changelog(root / "CHANGELOG.md", "1.2.0", "2026-12-30")
            )

            # Verify marketing manifest flipped only "unreleased" and updated header comment.
            mm = (root / "docs" / "marketing-manifest.yaml").read_text(encoding="utf-8")
            self.assertIn("# --- Shipped in v1.2.0 ---", mm)
            self.assertIn('since: "1.0.0"', mm)
            self.assertIn('since: "1.2.0"', mm)
            self.assertNotIn("unreleased", mm.lower())

            # Introduce drift in server.json and confirm detection.
            sj = json.loads((root / "server.json").read_text(encoding="utf-8"))
            sj["packages"][0]["identifier"] = "ghcr.io/northidaholabs/pointcloudcraft:0.9.9"
            (root / "server.json").write_text(json.dumps(sj), encoding="utf-8")
            self.assertEqual(bump_version.main(["--verify-current", "--repo-root", str(root)]), 1)

    def test_atomic_failure_leaves_cargo_toml_unchanged_and_preserves_utf8(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _seed_repo(root, "1.0.0")
            # Seed non-ASCII text in server.json and break agent_bug_report.yml.
            sj = json.loads((root / "server.json").read_text(encoding="utf-8"))
            sj["description"] = "LiDAR → DXF workbench"
            (root / "server.json").write_text(json.dumps(sj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            cargo_before = (root / "Cargo.toml").read_text(encoding="utf-8")
            (root / ".github" / "ISSUE_TEMPLATE" / "agent_bug_report.yml").write_text(
                "broken: true\n", encoding="utf-8"
            )
            self.assertEqual(bump_version.main(["1.2.0", "--repo-root", str(root)]), 1)
            self.assertEqual((root / "Cargo.toml").read_text(encoding="utf-8"), cargo_before)

            # Fix template and verify UTF-8 arrow survives unescaped.
            (root / ".github" / "ISSUE_TEMPLATE" / "agent_bug_report.yml").write_text(
                '  - type: input\n    id: app_version\n    attributes:\n      placeholder: "1.0.0"\n',
                encoding="utf-8",
            )
            self.assertEqual(bump_version.main(["1.2.0", "--repo-root", str(root)]), 0)
            self.assertIn("LiDAR → DXF workbench", (root / "server.json").read_text(encoding="utf-8"))

    def test_extra_workspace_member_checked_in_cargo_lock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _seed_repo(root, "1.0.0")
            extra_dir = root / "crates" / "pcc-extra"
            extra_dir.mkdir(parents=True)
            (extra_dir / "Cargo.toml").write_text(
                '[package]\nname = "pcc-extra"\nversion.workspace = true\n',
                encoding="utf-8",
            )
            cargo_path = root / "Cargo.toml"
            cargo_path.write_text(
                cargo_path.read_text(encoding="utf-8").replace(
                    '"crates/pcc-ui"]', '"crates/pcc-ui", "crates/pcc-extra"]'
                ),
                encoding="utf-8",
            )
            issues = bump_version.sync_or_check(root, "1.0.0", apply=False)
            self.assertTrue(any("pcc-extra" in i for i in issues))
            self.assertEqual(bump_version.main(["--verify-current", "--repo-root", str(root)]), 1)

            lock_path = root / "Cargo.lock"
            lock_path.write_text(
                lock_path.read_text(encoding="utf-8") + '\n[[package]]\nname = "pcc-extra"\nversion = "1.0.0"\n',
                encoding="utf-8",
            )
            self.assertEqual(bump_version.main(["--verify-current", "--repo-root", str(root)]), 0)

    def test_glob_workspace_members_resolved(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _seed_repo(root, "1.0.0")
            cargo_path = root / "Cargo.toml"
            cargo_path.write_text(
                '[workspace]\nmembers = ["crates/*"]\nexclude = ["crates/pcc-features-py"]\n\n[workspace.package]\nversion = "1.0.0"\n',
                encoding="utf-8",
            )
            self.assertEqual(sorted(bump_version._read_workspace_crates(root)), sorted(TEST_CRATES))
            self.assertEqual(bump_version.main(["--verify-current", "--repo-root", str(root)]), 0)

    def test_missing_member_manifest_reports_issue_not_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _seed_repo(root, "1.0.0")
            cargo_path = root / "Cargo.toml"
            cargo_path.write_text(
                cargo_path.read_text(encoding="utf-8").replace(
                    '"crates/pcc-ui"]', '"crates/pcc-ui", "crates/pcc-ghost"]'
                ),
                encoding="utf-8",
            )
            issues = bump_version.sync_or_check(root, "1.0.0", apply=False)
            self.assertTrue(any("pcc-ghost" in i for i in issues))
            self.assertEqual(bump_version.main(["--verify-current", "--repo-root", str(root)]), 1)

    def test_member_with_independent_version_skipped_in_cargo_lock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _seed_repo(root, "1.0.0")
            xtask_dir = root / "crates" / "xtask"
            xtask_dir.mkdir(parents=True)
            (xtask_dir / "Cargo.toml").write_text(
                '[package]\nname = "xtask"\nversion = "0.1.0"\n',
                encoding="utf-8",
            )
            cargo_path = root / "Cargo.toml"
            cargo_path.write_text(
                cargo_path.read_text(encoding="utf-8").replace(
                    '"crates/pcc-ui"]', '"crates/pcc-ui", "crates/xtask"]'
                ),
                encoding="utf-8",
            )
            lock_path = root / "Cargo.lock"
            lock_path.write_text(
                lock_path.read_text(encoding="utf-8") + '\n[[package]]\nname = "xtask"\nversion = "0.1.0"\n',
                encoding="utf-8",
            )
            self.assertEqual(bump_version.main(["--verify-current", "--repo-root", str(root)]), 0)

    def test_absolute_member_pattern_reports_issue_not_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _seed_repo(root, "1.0.0")
            cargo_path = root / "Cargo.toml"
            cargo_path.write_text(
                '[workspace]\nmembers = ["/abs/crates/*"]\n\n[workspace.package]\nversion = "1.0.0"\n',
                encoding="utf-8",
            )
            issues = bump_version.sync_or_check(root, "1.0.0", apply=False)
            self.assertTrue(issues and issues[0].startswith("Cargo.toml:"))
            self.assertEqual(bump_version.main(["--verify-current", "--repo-root", str(root)]), 1)

    def test_apply_with_ghost_member_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _seed_repo(root, "1.0.0")
            cargo_path = root / "Cargo.toml"
            cargo_path.write_text(
                cargo_path.read_text(encoding="utf-8").replace(
                    '"crates/pcc-ui"]', '"crates/pcc-ui", "crates/pcc-ghost"]'
                ),
                encoding="utf-8",
            )
            self.assertEqual(bump_version.main(["1.2.0", "--repo-root", str(root)]), 1)

    def test_exclude_skips_workspace_versioned_crate_and_nested_children(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _seed_repo(root, "1.0.0")
            sub = root / "crates" / "legacy" / "subcrate"
            sub.mkdir(parents=True)
            (sub / "Cargo.toml").write_text(
                '[package]\nname = "pcc-legacy-sub"\nversion.workspace = true\n',
                encoding="utf-8",
            )
            cargo_path = root / "Cargo.toml"
            cargo_path.write_text(
                '[workspace]\nmembers = ["crates/*", "crates/*/*"]\nexclude = ["crates/legacy", "crates/pcc-features-py"]\n\n[workspace.package]\nversion = "1.0.0"\n',
                encoding="utf-8",
            )
            crates = bump_version._read_workspace_crates(root)
            self.assertNotIn("pcc-legacy-sub", crates)
            self.assertEqual(bump_version.main(["--verify-current", "--repo-root", str(root)]), 0)

    def test_cargo_lock_ignores_registry_dep_with_same_name(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _seed_repo(root, "1.0.0")
            lock_path = root / "Cargo.lock"
            registry_block = (
                '[[package]]\nname = "pcc-core"\nversion = "0.1.0"\n'
                'source = "registry+https://github.com/rust-lang/crates.io-index"\n\n'
            )
            orig_lock = lock_path.read_text(encoding="utf-8")
            lock_path.write_text(registry_block + orig_lock, encoding="utf-8")
            self.assertEqual(bump_version.main(["--verify-current", "--repo-root", str(root)]), 0)

            drifted = orig_lock.replace(
                'name = "pcc-core"\nversion = "1.0.0"',
                'name = "pcc-core"\nversion = "0.9.0"',
            )
            lock_path.write_text(registry_block + drifted, encoding="utf-8")
            self.assertEqual(bump_version.main(["--verify-current", "--repo-root", str(root)]), 1)


class TestGenerateWingetManifests(unittest.TestCase):
    def test_generate_check_tamper_and_readme_update(self) -> None:
        digest = "d7156819956961a8c2de2f4877d9c9e07617c66d7adb0c33afac6359621a361e"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sums = root / "SHA256SUMS.txt"
            sums.write_text(
                f"{'0' * 64}  pointcloudcraft-v1.1.0-linux-x86_64.tar.gz\n"
                f"{digest}  pointcloudcraft-v1.1.0-windows-x86_64.zip\n",
                encoding="utf-8",
            )
            pkg_readme = root / "packaging" / "README.md"
            pkg_readme.parent.mkdir(parents=True)
            pkg_readme.write_text(
                "Manifests for `v1.0.0` live in:\n"
                "`packaging/winget/manifests/n/NorthIdahoLabs/PointCloudCraft/1.0.0/`\n\n"
                "Validated SHA-256 for `pointcloudcraft-v1.0.0-windows-x86_64.zip`:\n"
                f"`{'A' * 64}`\n",
                encoding="utf-8",
            )

            rc = winget_gen.main(
                [
                    "--version",
                    "1.1.0",
                    "--sha256sums-file",
                    str(sums),
                    "--update-readme",
                    "--repo-root",
                    str(root),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(
                winget_gen.main(["--version", "1.1.0", "--check", "--repo-root", str(root)]),
                0,
            )

            readme_after = pkg_readme.read_text(encoding="utf-8")
            self.assertIn("`v1.1.0`", readme_after)
            self.assertIn(digest.upper(), readme_after)

            # Tampering fails --check.
            inst = root / winget_gen.MANIFEST_BASE / "1.1.0" / "NorthIdahoLabs.PointCloudCraft.installer.yaml"
            inst.write_text(inst.read_text(encoding="utf-8") + "# tamper\n", encoding="utf-8")
            self.assertEqual(
                winget_gen.main(["--version", "1.1.0", "--check", "--repo-root", str(root)]),
                1,
            )

    def test_rejects_missing_asset_and_bad_digest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sums = root / "SHA256SUMS.txt"
            sums.write_text(f"{'a' * 64}  other.zip\n", encoding="utf-8")
            self.assertEqual(
                winget_gen.main(
                    ["--version", "1.1.0", "--sha256sums-file", str(sums), "--repo-root", str(root)]
                ),
                1,
            )
            self.assertEqual(
                winget_gen.main(["--version", "1.1.0", "--sha256", "not-a-hash", "--repo-root", str(root)]),
                1,
            )

    def test_update_readme_fails_when_anchors_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pkg_readme = root / "packaging" / "README.md"
            pkg_readme.parent.mkdir(parents=True)
            pkg_readme.write_text("# Reworded README with no anchors\n", encoding="utf-8")
            self.assertEqual(
                winget_gen.main(
                    [
                        "--version",
                        "1.1.0",
                        "--sha256",
                        "A" * 64,
                        "--update-readme",
                        "--repo-root",
                        str(root),
                    ]
                ),
                1,
            )

    def test_update_readme_skips_older_hotfix_version(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pkg_readme = root / "packaging" / "README.md"
            pkg_readme.parent.mkdir(parents=True)
            original = (
                "Manifests for `v1.1.0` live in:\n"
                "`packaging/winget/manifests/n/NorthIdahoLabs/PointCloudCraft/1.1.0/`\n\n"
                "Validated SHA-256 for `pointcloudcraft-v1.1.0-windows-x86_64.zip`:\n"
                f"`{'A' * 64}`\n"
            )
            pkg_readme.write_text(original, encoding="utf-8")
            rc = winget_gen.main(
                [
                    "--version",
                    "1.0.1",
                    "--sha256",
                    "B" * 64,
                    "--update-readme",
                    "--repo-root",
                    str(root),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(
                (root / winget_gen.MANIFEST_BASE / "1.0.1" / "NorthIdahoLabs.PointCloudCraft.yaml").is_file()
            )
            self.assertEqual(pkg_readme.read_text(encoding="utf-8"), original)

    def test_check_with_sha256sums_file_catches_digest_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertEqual(
                winget_gen.main(
                    ["--version", "1.1.0", "--sha256", "A" * 64, "--repo-root", str(root)]
                ),
                0,
            )
            sums_ok = root / "SHA256SUMS_ok.txt"
            sums_ok.write_text(
                f"{'A' * 64}  pointcloudcraft-v1.1.0-windows-x86_64.zip\n",
                encoding="utf-8",
            )
            self.assertEqual(
                winget_gen.main(
                    [
                        "--version",
                        "1.1.0",
                        "--sha256sums-file",
                        str(sums_ok),
                        "--check",
                        "--repo-root",
                        str(root),
                    ]
                ),
                0,
            )
            sums = root / "SHA256SUMS.txt"
            sums.write_text(
                f"{'B' * 64}  pointcloudcraft-v1.1.0-windows-x86_64.zip\n",
                encoding="utf-8",
            )
            self.assertEqual(
                winget_gen.main(
                    [
                        "--version",
                        "1.1.0",
                        "--sha256sums-file",
                        str(sums),
                        "--check",
                        "--repo-root",
                        str(root),
                    ]
                ),
                1,
            )

    def test_update_readme_same_version_refreshes_sha(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pkg_readme = root / "packaging" / "README.md"
            pkg_readme.parent.mkdir(parents=True)
            pkg_readme.write_text(
                "Manifests for `v1.1.0` live in:\n"
                "`packaging/winget/manifests/n/NorthIdahoLabs/PointCloudCraft/1.1.0/`\n\n"
                "Validated SHA-256 for `pointcloudcraft-v1.1.0-windows-x86_64.zip`:\n"
                f"`{'A' * 64}`\n",
                encoding="utf-8",
            )
            rc = winget_gen.main(
                [
                    "--version",
                    "1.1.0",
                    "--sha256",
                    "B" * 64,
                    "--update-readme",
                    "--repo-root",
                    str(root),
                ]
            )
            self.assertEqual(rc, 0)
            after = pkg_readme.read_text(encoding="utf-8")
            self.assertIn("B" * 64, after)
            self.assertNotIn("A" * 64, after)

    def test_update_readme_rejects_duplicate_anchors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pkg_readme = root / "packaging" / "README.md"
            pkg_readme.parent.mkdir(parents=True)
            block = (
                "Manifests for `v1.1.0` live in:\n"
                "`packaging/winget/manifests/n/NorthIdahoLabs/PointCloudCraft/1.1.0/`\n\n"
                "Validated SHA-256 for `pointcloudcraft-v1.1.0-windows-x86_64.zip`:\n"
                f"`{'A' * 64}`\n"
            )
            dup = block + "\n" + block
            pkg_readme.write_text(dup, encoding="utf-8")
            self.assertEqual(
                winget_gen.main(
                    ["--version", "1.2.0", "--sha256", "B" * 64, "--update-readme", "--repo-root", str(root)]
                ),
                1,
            )
            self.assertEqual(pkg_readme.read_text(encoding="utf-8"), dup)

    def test_locale_copy_matches_reviewed_winget_text(self) -> None:
        short = (
            "Free, open-source desktop editor for 3D point clouds, "
            "with a command-line tool and an MCP server."
        )
        description = (
            "PointCloudCraft is a free, open-source (Apache-2.0) desktop editor "
            "for 3D point clouds. It runs on Windows, Linux and macOS on Apple Silicon.\n"
            "It shows 80.5M points at 60 FPS, cuts 2D cross-sections and lets you "
            "review DXF layers against the cloud. Exports carry SHA-256 receipts. "
            "You can script it with the pcc command-line tool or the pcc mcp server."
        )
        banned = (
            "Glass-Box QA",
            "Rust + wgpu",
            "workbench",
            "f64 State Plane precision",
        )
        rendered = winget_gen.render_manifests("1.2.0", "A" * 64)
        locale = rendered["NorthIdahoLabs.PointCloudCraft.locale.en-US.yaml"]
        self.assertIn(f"ShortDescription: {short}\n", locale)
        self.assertIn(
            "Description: |-\n"
            "  PointCloudCraft is a free, open-source (Apache-2.0) desktop editor "
            "for 3D point clouds. It runs on Windows, Linux and macOS on Apple Silicon.\n"
            "  It shows 80.5M points at 60 FPS, cuts 2D cross-sections and lets you "
            "review DXF layers against the cloud. Exports carry SHA-256 receipts. "
            "You can script it with the pcc command-line tool or the pcc mcp server.\n",
            locale,
        )
        for phrase in banned:
            self.assertNotIn(phrase, locale)
            for content in rendered.values():
                self.assertNotIn(phrase, content)

        committed = (
            Path(__file__).resolve().parents[2]
            / winget_gen.MANIFEST_BASE
            / "1.2.0"
            / "NorthIdahoLabs.PointCloudCraft.locale.en-US.yaml"
        )
        text = committed.read_text(encoding="utf-8")
        self.assertIn(f"ShortDescription: {short}\n", text)
        self.assertIn(description.split("\n", 1)[0], text)
        self.assertIn(description.split("\n", 1)[1], text)
        for phrase in banned:
            self.assertNotIn(phrase, text)


if __name__ == "__main__":
    unittest.main()
