"""Unit tests for scripts/extract_changelog_notes.py (issue #129)."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "extract_changelog_notes.py"
REPO_CHANGELOG = Path(__file__).resolve().parents[2] / "CHANGELOG.md"
SPEC = importlib.util.spec_from_file_location("extract_changelog_notes", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


class ExtractChangelogNotesTests(unittest.TestCase):
    def test_extracts_v141_from_repo_changelog(self) -> None:
        text = REPO_CHANGELOG.read_text(encoding="utf-8")
        notes = MOD.extract_section(text, "v1.4.1")
        self.assertIn("App update notice (#120)", notes)
        self.assertNotIn("## [Unreleased]", notes)
        self.assertNotIn("## [1.4.0]", notes)
        self.assertNotIn("Scalar Fields panel", notes)

    def test_fails_on_missing_version(self) -> None:
        text = REPO_CHANGELOG.read_text(encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "not found"):
            MOD.extract_section(text, "v9.9.9")

    def test_fails_on_empty_section(self) -> None:
        sample = "## [Unreleased]\n\n## [1.4.9] - 2027-01-01\n\n## [1.4.1] - 2027-01-01\n- item\n"
        with self.assertRaisesRegex(ValueError, "empty"):
            MOD.extract_section(sample, "v1.4.9")

    def test_rejects_prefix_collision(self) -> None:
        sample = "## [1.4.1] - 2027-01-01\n- item\n"
        with self.assertRaisesRegex(ValueError, "invalid release tag"):
            MOD.extract_section(sample, "1.4")
        with self.assertRaisesRegex(ValueError, "not found"):
            MOD.extract_section(sample, "1.4.0")


if __name__ == "__main__":
    unittest.main()
