#!/usr/bin/env python3
"""Enforce non-test Rust panic and discarded-result ceilings across crates/.

Ceilings match northidaholabs/cad/harness/objectives.yaml (rust_quality.panic_ceilings).
Excludes comments, string literals, #[cfg(test)] blocks, and test/bench/example files.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

PANIC_CEILINGS: dict[str, int] = {
    "unwrap": 10,
    "expect": 0,
    "panic": 0,
    "todo": 0,
    "unimplemented": 0,
    "let_discard": 41,
}

PANIC_PATTERNS: dict[str, re.Pattern[str]] = {
    "unwrap": re.compile(r"\.unwrap\s*\("),
    "expect": re.compile(r"\.expect\s*\("),
    "panic": re.compile(r"\bpanic!\s*\("),
    "todo": re.compile(r"\btodo!\s*\("),
    "unimplemented": re.compile(r"\bunimplemented!\s*\("),
    "let_discard": re.compile(r"\blet\s+_\s*="),
}

_CFG_TEST_RE = re.compile(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]")
_INNER_CFG_TEST_RE = re.compile(r"#!\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]")
_TEST_DIR_NAMES = frozenset({"tests", "benches", "examples"})


def strip_comments_and_strings(src: str) -> str:
    """Strip Rust comments and string/char literal bodies while preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""

        if ch == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue

        if ch == "/" and nxt == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if src[i] == "/" and i + 1 < n and src[i + 1] == "*":
                    depth += 1
                    i += 2
                elif src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
            out.append(" ")
            continue

        raw_start = i + 1 if ch == "b" and nxt == "r" else i
        if raw_start < n and src[raw_start] == "r":
            j = raw_start + 1
            hashes = 0
            while j < n and src[j] == "#":
                hashes += 1
                j += 1
            if j < n and src[j] == '"':
                end_delim = '"' + "#" * hashes
                end_idx = src.find(end_delim, j + 1)
                raw_end = n if end_idx == -1 else end_idx + len(end_delim)
                out.append('""' + "\n" * src[i:raw_end].count("\n"))
                i = raw_end
                continue

        if ch == '"' or (ch == "b" and nxt == '"'):
            start = i
            i += 2 if ch == "b" else 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == '"':
                    i += 1
                    break
                i += 1
            out.append('""' + "\n" * src[start:i].count("\n"))
            continue

        if ch == "'":
            if i + 2 < n and src[i + 1] != "\\" and src[i + 2] == "'":
                out.append("' '")
                i += 3
                continue
            if i + 1 < n and src[i + 1] == "\\":
                end = src.find("'", i + 2)
                if end != -1 and end - i <= 10:
                    out.append("' '")
                    i = end + 1
                    continue

        out.append(ch)
        i += 1
    return "".join(out)


def is_test_only_rust_file(rs_path: Path, src_root: Path, src_text: str) -> bool:
    rel_parts = rs_path.relative_to(src_root).parts
    if any(part in _TEST_DIR_NAMES for part in rel_parts):
        return True
    name = rs_path.name
    if name == "tests.rs" or name.endswith("_tests.rs") or name.startswith("test_"):
        return True
    cleaned = strip_comments_and_strings(src_text)
    return bool(_INNER_CFG_TEST_RE.search(cleaned))


def strip_cfg_test(cleaned: str) -> str:
    """Remove #[cfg(test)] items (braced blocks or single-statement items)."""
    out: list[str] = []
    pos = 0
    n = len(cleaned)
    while True:
        m = _CFG_TEST_RE.search(cleaned, pos)
        if not m:
            out.append(cleaned[pos:])
            break
        out.append(cleaned[pos : m.start()])
        j = m.end()
        while j < n and cleaned[j].isspace():
            j += 1
        # Skip chained attributes like #[allow(...)]
        while j < n and cleaned[j] == "#":
            depth_b = 0
            while j < n:
                if cleaned[j] == "[":
                    depth_b += 1
                elif cleaned[j] == "]":
                    depth_b -= 1
                    if depth_b == 0:
                        j += 1
                        break
                j += 1
            while j < n and cleaned[j].isspace():
                j += 1
        # Advance to ';' or '{'
        brace_idx = -1
        semi_idx = -1
        k = j
        while k < n:
            if cleaned[k] == "{":
                brace_idx = k
                break
            if cleaned[k] == ";":
                semi_idx = k
                break
            k += 1
        if semi_idx != -1:
            end_pos = semi_idx + 1
        elif brace_idx != -1:
            depth = 0
            end_pos = n
            for t in range(brace_idx, n):
                if cleaned[t] == "{":
                    depth += 1
                elif cleaned[t] == "}":
                    depth -= 1
                    if depth == 0:
                        end_pos = t + 1
                        break
        else:
            end_pos = n
        out.append("\n" * cleaned[m.start() : end_pos].count("\n"))
        pos = end_pos
    return "".join(out)


def scan_panic_counts(src_root: Path) -> dict[str, int]:
    counts = {k: 0 for k in PANIC_PATTERNS}
    for rs_path in sorted(src_root.rglob("*.rs")):
        txt = rs_path.read_text(encoding="utf-8")
        if is_test_only_rust_file(rs_path, src_root, txt):
            continue
        prod = strip_cfg_test(strip_comments_and_strings(txt))
        for key, pat in PANIC_PATTERNS.items():
            counts[key] += len(pat.findall(prod))
    return counts


def evaluate_ceilings(
    counts: dict[str, int],
    ceilings: dict[str, int] = PANIC_CEILINGS,
) -> list[str]:
    violations: list[str] = []
    for key, limit in ceilings.items():
        got = counts.get(key, 0)
        if got > limit:
            violations.append(f"{key}={got} exceeds ceiling {limit}")
    return violations


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Check non-test Rust panic and discard ratchets.")
    p.add_argument(
        "--src-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "crates",
        help="Path to crates directory (default: repo crates/).",
    )
    args = p.parse_args(argv)
    if not args.src_root.is_dir():
        print(f"check_rust_ratchets error: missing src root {args.src_root}", file=sys.stderr)
        return 2
    counts = scan_panic_counts(args.src_root)
    violations = evaluate_ceilings(counts)
    summary = ", ".join(f"{k}={counts[k]}/{PANIC_CEILINGS[k]}" for k in PANIC_CEILINGS)
    if violations:
        print(f"check_rust_ratchets: FAIL ({summary})", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    print(f"check_rust_ratchets: OK ({summary})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
