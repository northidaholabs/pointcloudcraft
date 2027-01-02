#!/usr/bin/env python3
"""Verify Linux ELF binaries do not require GLIBC symbol versions newer than --max-glibc.

Usage:
  python3 scripts/check_glibc_symbols.py --max-glibc 2.35 target/release/pointcloudcraft target/release/pcc
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

GLIBC_VERSION_RE = re.compile(r"\(\s*(GLIBC_[A-Za-z0-9_.]+)\s*\)\s*(\S+)\s*$")
NUMERIC_GLIBC_RE = re.compile(r"^GLIBC_(\d+)\.(\d+)(?:\.(\d+))?$")


def parse_version_tuple(raw: str) -> tuple[int, int, int]:
    """Parse '2.35' or 'GLIBC_2.35' or '2.35.1' into a (major, minor, patch) tuple."""
    cleaned = raw.strip()
    if cleaned.startswith("GLIBC_"):
        cleaned = cleaned[len("GLIBC_") :]
    parts = cleaned.split(".")
    if len(parts) not in (2, 3) or not all(p.isdigit() for p in parts):
        raise ValueError(f"invalid GLIBC version {raw!r} (expected M.N or M.N.P)")
    major = int(parts[0])
    minor = int(parts[1])
    patch = int(parts[2]) if len(parts) == 3 else 0
    return (major, minor, patch)


def parse_glibc_versions(objdump_output: str) -> dict[str, list[str]]:
    """Return mapping of GLIBC_* version label -> sorted list of unique symbol names."""
    by_version: dict[str, set[str]] = defaultdict(set)
    for line in objdump_output.splitlines():
        if "GLIBC_" not in line:
            continue
        m = GLIBC_VERSION_RE.search(line)
        if not m:
            continue
        version_label, symbol_name = m.group(1), m.group(2)
        by_version[version_label].add(symbol_name)
    return {ver: sorted(syms) for ver, syms in sorted(by_version.items())}


def find_glibc_violations(
    versions_by_label: dict[str, list[str]],
    max_version: tuple[int, int, int],
) -> list[tuple[str, list[str]]]:
    """Return offending (version_label, symbols) pairs exceeding max_version or GLIBC_PRIVATE."""
    violations: list[tuple[str, list[str]]] = []
    for label, syms in sorted(versions_by_label.items()):
        if label == "GLIBC_PRIVATE":
            violations.append((label, syms))
            continue
        m = NUMERIC_GLIBC_RE.match(label)
        if not m:
            violations.append((label, syms))
            continue
        ver = (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0))
        if ver > max_version:
            violations.append((label, syms))
    return violations


def max_numeric_glibc(versions_by_label: dict[str, list[str]]) -> str:
    """Return the highest numeric GLIBC_M.N[.P] label seen, or 'none'."""
    best_tuple: tuple[int, int, int] | None = None
    best_label = "none"
    for label in versions_by_label:
        m = NUMERIC_GLIBC_RE.match(label)
        if not m:
            continue
        ver = (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0))
        if best_tuple is None or ver > best_tuple:
            best_tuple = ver
            best_label = label
    return best_label


def run_objdump(binary: Path) -> str:
    proc = subprocess.run(
        ["objdump", "-T", str(binary)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"objdump -T failed for {binary} (exit {proc.returncode}): {detail}")
    return proc.stdout


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Fail if any listed Linux binary requires GLIBC symbols newer than --max-glibc."
    )
    p.add_argument(
        "--max-glibc",
        default="2.35",
        help="Maximum allowed GLIBC version (default: 2.35).",
    )
    p.add_argument(
        "binaries",
        nargs="+",
        type=Path,
        help="Paths to ELF binaries to inspect with objdump -T.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        max_ver = parse_version_tuple(args.max_glibc)
    except ValueError as exc:
        print(f"check_glibc_symbols error: {exc}", file=sys.stderr)
        return 2

    max_label = f"GLIBC_{max_ver[0]}.{max_ver[1]}" + (f".{max_ver[2]}" if max_ver[2] else "")
    failed = False
    for binary in args.binaries:
        if not binary.is_file():
            print(f"check_glibc_symbols: FAIL {binary}: file not found", file=sys.stderr)
            failed = True
            continue
        try:
            out = run_objdump(binary)
        except (OSError, RuntimeError) as exc:
            print(f"check_glibc_symbols: FAIL {binary}: {exc}", file=sys.stderr)
            failed = True
            continue

        versions = parse_glibc_versions(out)
        violations = find_glibc_violations(versions, max_ver)
        highest = max_numeric_glibc(versions)
        if violations:
            failed = True
            print(
                f"check_glibc_symbols: FAIL {binary}: exceeds {max_label} (max={highest})",
                file=sys.stderr,
            )
            for label, syms in violations:
                print(f"  {label}: {', '.join(syms)}", file=sys.stderr)
        else:
            print(f"check_glibc_symbols: OK {binary} (max={highest}, limit={max_label})")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
