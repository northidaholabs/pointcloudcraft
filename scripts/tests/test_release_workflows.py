"""Regression tests for .github/workflows/release.yml WinGet PR visibility (issue #128)."""

from __future__ import annotations

import unittest
from pathlib import Path

RELEASE_YML = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "release.yml"


class ReleaseWorkflowWingetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.text = RELEASE_YML.read_text(encoding="utf-8")

    def test_no_stale_winget_160_references(self) -> None:
        self.assertNotIn("1.6.0", self.text)
        self.assertIn("WinGet 1.28.0", self.text)

    def test_winget_pr_failure_is_visible_and_fails_packaging_job(self) -> None:
        self.assertIn("if: steps.winget_pr.outcome != 'success'", self.text)
        self.assertIn("::error title=WinGet manifest PR failed::", self.text)
        self.assertIn("exit 1", self.text)

    def test_winget_job_permissions_unchanged(self) -> None:
        self.assertIn("publish-winget:", self.text)
        winget_section = self.text.split("publish-winget:", 1)[1]
        self.assertIn("contents: write", winget_section)
        self.assertIn("pull-requests: write", winget_section)


if __name__ == "__main__":
    unittest.main()
