#!/usr/bin/env python3
"""Extract the release-notes section for a version tag from CHANGELOG.md.

Usage:
  python3 scripts/extract_changelog_notes.py --tag v1.4.1 --changelog CHANGELOG.md --out dist/RELEASE_NOTES.md
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

SEMVER_RE = re.compile(r"^v?(\d+\.\d+\.\d+)$")
HEADING_RE = re.compile(r"^##\s+\[([^\]]+)\](?:\s*-\s*.*)?\s*$")


def normalize_version(tag: str) -> str:
    m = SEMVER_RE.match(tag.strip())
    if not m:
        raise ValueError(f"invalid release tag {tag!r} (expected vX.Y.Z or X.Y.Z)")
    return m.group(1)


def extract_section(changelog_text: str, version: str) -> str:
    """Return trimmed body for exact `## [<version>]` section; raise ValueError if missing/empty."""
    target = normalize_version(version)
    lines = changelog_text.splitlines()
    start_idx: int | None = None
    for idx, line in enumerate(lines):
        m = HEADING_RE.match(line)
        if not m:
            continue
        label = m.group(1).strip()
        if start_idx is None:
            if label == target:
                start_idx = idx + 1
        else:
            body = "\n".join(lines[start_idx:idx]).strip()
            if not body:
                raise ValueError(f"CHANGELOG section [{target}] is empty")
            return body + "\n"

    if start_idx is None:
        raise ValueError(f"CHANGELOG section [{target}] not found")

    body = "\n".join(lines[start_idx:]).strip()
    if not body:
        raise ValueError(f"CHANGELOG section [{target}] is empty")
    return body + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Extract a version's release notes section from CHANGELOG.md."
    )
    p.add_argument("--tag", required=True, help="Release tag (vX.Y.Z or X.Y.Z).")
    p.add_argument(
        "--changelog",
        type=Path,
        default=Path("CHANGELOG.md"),
        help="Path to CHANGELOG.md (default: CHANGELOG.md).",
    )
    p.add_argument(
        "--out",
        type=Path,
        help="Optional output file path (stdout if omitted).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        version = normalize_version(args.tag)
        if not args.changelog.is_file():
            raise ValueError(f"CHANGELOG file not found: {args.changelog}")
        text = args.changelog.read_text(encoding="utf-8")
        notes = extract_section(text, version)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(notes, encoding="utf-8")
            print(f"extract_changelog_notes: wrote {len(notes)} bytes for [{version}] to {args.out}")
        else:
            sys.stdout.write(notes)
        return 0
    except (ValueError, OSError) as exc:
        print(f"extract_changelog_notes error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
