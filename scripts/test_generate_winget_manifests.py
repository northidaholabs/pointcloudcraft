"""Unit tests for WinGet 1.28.0 schema output in scripts/generate_winget_manifests.py."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "generate_winget_manifests",
    SCRIPTS_DIR / "generate_winget_manifests.py",
)
assert SPEC and SPEC.loader
winget_gen = importlib.util.module_from_spec(SPEC)
sys.modules["generate_winget_manifests"] = winget_gen
SPEC.loader.exec_module(winget_gen)

V141_SHA256 = "B8C0CF687FDDE83F93BC0CA20187A619B57108663998DD30FBEAADB70B98D78F"
EXPECTED_HEADERS = {
    "NorthIdahoLabs.PointCloudCraft.yaml": (
        "# yaml-language-server: $schema=https://aka.ms/winget-manifest.version.1.28.0.schema.json\n"
    ),
    "NorthIdahoLabs.PointCloudCraft.installer.yaml": (
        "# yaml-language-server: $schema=https://aka.ms/winget-manifest.installer.1.28.0.schema.json\n"
    ),
    "NorthIdahoLabs.PointCloudCraft.locale.en-US.yaml": (
        "# yaml-language-server: $schema=https://aka.ms/winget-manifest.defaultLocale.1.28.0.schema.json\n"
    ),
}


class TestWingetSchema128(unittest.TestCase):
    def test_renders_1_28_0_schema_headers_and_manifest_version(self) -> None:
        rendered = winget_gen.render_manifests("1.4.1", V141_SHA256)
        self.assertEqual(set(rendered.keys()), set(EXPECTED_HEADERS.keys()))
        for fname, header in EXPECTED_HEADERS.items():
            content = rendered[fname]
            self.assertTrue(content.startswith(header), f"{fname} missing schema header")
            self.assertIn("ManifestVersion: 1.28.0\n", content)
            self.assertNotIn("1.6.0", content)
        self.assertIn(
            "# Created with North Idaho Labs release packaging (WinGet 1.28.0)\n",
            rendered["NorthIdahoLabs.PointCloudCraft.yaml"],
        )

    def test_cli_generate_and_check_pass(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertEqual(
                winget_gen.main(
                    ["--version", "1.4.1", "--sha256", V141_SHA256, "--repo-root", str(root)]
                ),
                0,
            )
            self.assertEqual(
                winget_gen.main(["--version", "1.4.1", "--check", "--repo-root", str(root)]),
                0,
            )

    def test_check_detects_schema_and_version_drift(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertEqual(
                winget_gen.main(
                    ["--version", "1.4.1", "--sha256", V141_SHA256, "--repo-root", str(root)]
                ),
                0,
            )
            out_dir = root / winget_gen.MANIFEST_BASE / "1.4.1"
            version_path = out_dir / "NorthIdahoLabs.PointCloudCraft.yaml"
            installer_path = out_dir / "NorthIdahoLabs.PointCloudCraft.installer.yaml"

            orig_version = version_path.read_text(encoding="utf-8")
            version_path.write_text(
                orig_version.replace("ManifestVersion: 1.28.0", "ManifestVersion: 1.6.0"),
                encoding="utf-8",
            )
            self.assertEqual(
                winget_gen.main(["--version", "1.4.1", "--check", "--repo-root", str(root)]),
                1,
            )
            version_path.write_text(orig_version, encoding="utf-8")

            orig_installer = installer_path.read_text(encoding="utf-8")
            installer_path.write_text(
                orig_installer.replace(
                    "installer.1.28.0.schema.json",
                    "installer.1.6.0.schema.json",
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                winget_gen.main(["--version", "1.4.1", "--check", "--repo-root", str(root)]),
                1,
            )

    def test_committed_1_4_1_manifests_pass_check(self) -> None:
        self.assertEqual(winget_gen.main(["--version", "1.4.1", "--check"]), 0)


if __name__ == "__main__":
    unittest.main()
