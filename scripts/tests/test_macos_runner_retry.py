"""Unit tests for scripts/macos_runner_retry.py (issue #130)."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "macos_runner_retry.py"
SPEC = importlib.util.spec_from_file_location("macos_runner_retry", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


CAPACITY_NOTE = (
    "The job was not acquired by Runner of type hosted even after multiple attempts"
)


class MacosRunnerRetryTests(unittest.TestCase):
    def test_reruns_on_capacity_cancellation_under_limit(self) -> None:
        jobs = [
            {"id": 1, "name": "Build, Lint & Test (ubuntu-latest)", "conclusion": "success", "steps": [{"name": "x"}]},
            {"id": 2, "name": "Build, Lint & Test (windows-latest)", "conclusion": "success", "steps": [{"name": "x"}]},
            {"id": 3, "name": "Build, Lint & Test (macos-latest)", "conclusion": "cancelled", "steps": []},
        ]
        anns = [{"job_id": 3, "message": CAPACITY_NOTE}]
        rerun, reason = MOD.should_rerun_macos_capacity(1, 3, jobs, anns)
        self.assertTrue(rerun, reason)

    def test_skips_when_retry_limit_reached(self) -> None:
        jobs = [{"id": 3, "name": "Build, Lint & Test (macos-latest)", "conclusion": "cancelled", "steps": []}]
        rerun, reason = MOD.should_rerun_macos_capacity(3, 3, jobs, [])
        self.assertFalse(rerun)
        self.assertIn("limit", reason)

    def test_skips_when_non_macos_job_failed(self) -> None:
        jobs = [
            {"id": 1, "name": "Build, Lint & Test (ubuntu-latest)", "conclusion": "failure", "steps": [{"name": "x"}]},
            {"id": 3, "name": "Build, Lint & Test (macos-latest)", "conclusion": "cancelled", "steps": []},
        ]
        rerun, reason = MOD.should_rerun_macos_capacity(1, 3, jobs, [])
        self.assertFalse(rerun)
        self.assertIn("non-macOS", reason)

    def test_skips_when_macos_cancelled_after_steps_without_capacity_note(self) -> None:
        jobs = [
            {"id": 3, "name": "Build, Lint & Test (macos-latest)", "conclusion": "cancelled", "steps": [{"name": "Clippy"}]},
        ]
        rerun, reason = MOD.should_rerun_macos_capacity(1, 3, jobs, [])
        self.assertFalse(rerun)
        self.assertIn("after steps started", reason)


if __name__ == "__main__":
    unittest.main()
