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


def _seed_repo(root: Path, version: str = "1.0.0") -> None:
    (root / "Cargo.toml").write_text(
        f'[workspace]\nmembers = []\n\n[workspace.package]\nversion = "{version}"\n\n[workspace.dependencies]\nserde = "1.0"\n',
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
        for c in bump_version.WORKSPACE_CRATES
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
                for c in bump_version.WORKSPACE_CRATES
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


if __name__ == "__main__":
    unittest.main()
