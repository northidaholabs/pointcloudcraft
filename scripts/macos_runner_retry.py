#!/usr/bin/env python3
"""Decide whether a cancelled CI run should be rerun for macOS runner capacity.

Returns rerun=True only when:
- run_attempt < max_attempts (bounded retry budget),
- at least one macOS job was cancelled with zero steps started or matching the
  GitHub hosted-runner acquisition annotation ("not acquired by Runner"), and
- no non-macOS job failed or was cancelled.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

CAPACITY_PHRASE = "not acquired by runner"


def _is_macos_job(job: dict[str, Any]) -> bool:
    name = str(job.get("name", "")).lower()
    labels = [str(lb).lower() for lb in (job.get("labels") or [])]
    return "macos" in name or any("macos" in lb for lb in labels)


def _has_capacity_annotation(job_id: int, annotations: list[dict[str, Any]]) -> bool:
    for ann in annotations:
        if ann.get("job_id") not in (None, job_id):
            continue
        msg = str(ann.get("message", "")).lower()
        if CAPACITY_PHRASE in msg:
            return True
    return False


def should_rerun_macos_capacity(
    run_attempt: int,
    max_attempts: int,
    jobs: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
) -> tuple[bool, str]:
    """Return (should_rerun, reason) for a completed CI workflow run."""
    if run_attempt >= max_attempts:
        return False, f"attempt {run_attempt} reached retry limit {max_attempts}"
    if not jobs:
        return False, "no jobs found in workflow run"

    macos_capacity_hits = 0
    for job in jobs:
        conclusion = str(job.get("conclusion") or "").lower()
        is_macos = _is_macos_job(job)
        if not is_macos:
            if conclusion in ("failure", "timed_out", "cancelled", "action_required"):
                return False, f"non-macOS job {job.get('name')!r} ended with {conclusion}"
            continue

        if conclusion == "cancelled":
            steps = job.get("steps") or []
            job_id = int(job.get("id", -1))
            if len(steps) == 0 or _has_capacity_annotation(job_id, annotations):
                macos_capacity_hits += 1
            else:
                return False, f"macOS job {job.get('name')!r} was cancelled after steps started"
        elif conclusion in ("failure", "timed_out"):
            return False, f"macOS job {job.get('name')!r} ended with {conclusion}"

    if macos_capacity_hits == 0:
        return False, "no macOS runner-acquisition cancellation detected"
    return True, f"{macos_capacity_hits} macOS job(s) cancelled due to runner acquisition (attempt {run_attempt}/{max_attempts})"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Check if a CI run should retry for macOS runner capacity.")
    p.add_argument("--run-attempt", type=int, required=True)
    p.add_argument("--max-attempts", type=int, default=3)
    p.add_argument("--jobs-json", type=Path, required=True)
    p.add_argument("--annotations-json", type=Path)
    args = p.parse_args(argv)

    jobs_payload = json.loads(args.jobs_json.read_text(encoding="utf-8"))
    jobs = jobs_payload.get("jobs", jobs_payload) if isinstance(jobs_payload, dict) else jobs_payload
    annotations: list[dict[str, Any]] = []
    if args.annotations_json and args.annotations_json.is_file():
        ann_payload = json.loads(args.annotations_json.read_text(encoding="utf-8"))
        if isinstance(ann_payload, list):
            annotations = ann_payload

    rerun, reason = should_rerun_macos_capacity(args.run_attempt, args.max_attempts, jobs, annotations)
    print(json.dumps({"rerun": rerun, "reason": reason}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
