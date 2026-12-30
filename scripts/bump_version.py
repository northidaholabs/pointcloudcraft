#!/usr/bin/env python3
"""Single-command version bumper and drift gate for PointCloudCraft.

Managed files (anchored to structured sections/keys, never blind global replace):
  - Cargo.toml                              ([workspace.package] version)
  - crates/pcc-features-py/Cargo.toml       ([package] version)
  - crates/pcc-features-py/pyproject.toml   ([project] version)
  - server.json                             (version + GHCR OCI identifier tag)
  - .github/workflows/publish-mcp.yml       (workflow_dispatch default version)
  - .github/ISSUE_TEMPLATE/agent_bug_report.yml (app_version placeholder)
  - Cargo.lock                              (verified for all workspace crates from [workspace] members)

Usage:
  python3 scripts/bump_version.py --verify-current
  python3 scripts/bump_version.py 1.2.0 --check
  python3 scripts/bump_version.py 1.2.0 [--promote-changelog] [--promote-manifest] [--refresh-lock]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
OCI_PREFIX = "ghcr.io/northidaholabs/pointcloudcraft:"

REPO_ROOT = Path(__file__).resolve().parents[1]


def validate_semver(version: str) -> str:
    v = version.strip()
    if not SEMVER_RE.match(v):
        raise ValueError(f"invalid semver {version!r} (expected X.Y.Z without leading 'v')")
    return v


def validate_date(date_str: str) -> str:
    s = date_str.strip()
    if not DATE_RE.match(s):
        raise ValueError(f"invalid date {date_str!r} (expected YYYY-MM-DD)")
    return s


def _replace_toml_section_version(text: str, section: str, new_version: str) -> tuple[str, str]:
    """Return (updated_text, current_version) for `version = "..."` inside `[section]`."""
    sec_re = re.compile(rf"(?m)^\[{re.escape(section)}\]\s*$")
    m_sec = sec_re.search(text)
    if not m_sec:
        raise ValueError(f"missing TOML section [{section}]")
    start = m_sec.end()
    next_sec = re.search(r"(?m)^\[", text[start:])
    end = start + next_sec.start() if next_sec else len(text)
    body = text[start:end]

    ver_re = re.compile(r'(?m)^(version\s*=\s*")(\d+\.\d+\.\d+)(")')
    matches = list(ver_re.finditer(body))
    if len(matches) != 1:
        raise ValueError(f"expected exactly 1 version key in [{section}], found {len(matches)}")
    cur = matches[0].group(2)
    new_body = body[: matches[0].start()] + f"{matches[0].group(1)}{new_version}{matches[0].group(3)}" + body[matches[0].end() :]
    return text[:start] + new_body + text[end:], cur


def _replace_single_regex(text: str, pattern: re.Pattern[str], new_version: str, label: str) -> tuple[str, str]:
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        raise ValueError(f"expected exactly 1 match for {label}, found {len(matches)}")
    m = matches[0]
    cur = m.group(2)
    updated = text[: m.start()] + f"{m.group(1)}{new_version}{m.group(3)}" + text[m.end() :]
    return updated, cur


def _read_workspace_crates(repo_root: Path) -> list[str]:
    """Return sorted [package].name values for workspace crates using `version.workspace = true`."""
    cargo_toml = repo_root / "Cargo.toml"
    if not cargo_toml.is_file():
        raise ValueError(f"missing {cargo_toml}")
    data = tomllib.loads(cargo_toml.read_text(encoding="utf-8"))
    ws = data.get("workspace") or {}
    members = ws.get("members")
    if not isinstance(members, list) or not members or not all(isinstance(m, str) and m.strip() for m in members):
        raise ValueError("Cargo.toml [workspace] members must be a non-empty list of paths")
    excludes = ws.get("exclude") or []
    if not isinstance(excludes, list) or not all(isinstance(e, str) and e.strip() for e in excludes):
        raise ValueError("Cargo.toml [workspace] exclude must be a list of paths")
    excluded_paths: set[Path] = set()
    for raw in excludes:
        p = raw.strip()
        if Path(p).is_absolute():
            raise ValueError(f"workspace exclude path must be relative: {p!r}")
        excluded_paths.add((repo_root / p).resolve())
    member_dirs: set[Path] = set()
    for raw in members:
        p = raw.strip()
        if Path(p).is_absolute():
            raise ValueError(f"workspace member pattern must be relative: {p!r}")
        if any(ch in p for ch in "*?["):
            matched = [m.resolve() for m in repo_root.glob(p) if m.is_dir() and (m / "Cargo.toml").is_file()]
            if not matched:
                raise ValueError(f"workspace member glob {p!r} matched no crate directories")
            member_dirs.update(matched)
        else:
            member_dir = (repo_root / p).resolve()
            if not (member_dir / "Cargo.toml").is_file():
                raise ValueError(f"missing workspace member manifest {repo_root / p / 'Cargo.toml'}")
            member_dirs.add(member_dir)
    active_dirs = [d for d in sorted(member_dirs) if not any(d.is_relative_to(ex) for ex in excluded_paths)]
    # Include root crate if this is a non-virtual workspace whose [package].version inherits workspace.
    if isinstance(data.get("package"), dict):
        active_dirs = sorted(set(active_dirs) | {repo_root.resolve()})
    if not active_dirs:
        raise ValueError("Cargo.toml [workspace] resolved to zero active member crates")
    crates: list[str] = []
    for member_dir in active_dirs:
        member_toml = member_dir / "Cargo.toml"
        member_data = tomllib.loads(member_toml.read_text(encoding="utf-8"))
        pkg = member_data.get("package") or {}
        name = pkg.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"missing [package] name in {member_toml}")
        ver = pkg.get("version")
        if isinstance(ver, dict) and ver.get("workspace") is True:
            crates.append(name.strip())
    return sorted(set(crates))


def _check_cargo_lock(repo_root: Path, expected: str) -> list[str]:
    lock_path = repo_root / "Cargo.lock"
    if not lock_path.is_file():
        return ["Cargo.lock: missing file"]
    try:
        crates = _read_workspace_crates(repo_root)
    except (ValueError, tomllib.TOMLDecodeError, OSError) as exc:
        # Use "Cargo.toml:" prefix so --apply never suppresses broken workspace config errors.
        return [f"Cargo.toml: {exc}"]
    text = lock_path.read_text(encoding="utf-8")
    blocks = re.split(r"(?m)^\[\[package\]\]\s*$", text)[1:]
    local_versions: dict[str, list[str]] = {}
    for blk in blocks:
        m_name = re.search(r'(?m)^name\s*=\s*"([^"]+)"\s*$', blk)
        m_ver = re.search(r'(?m)^version\s*=\s*"([^"]+)"\s*$', blk)
        has_source = re.search(r"(?m)^source\s*=", blk) is not None
        if m_name and m_ver and not has_source:
            local_versions.setdefault(m_name.group(1), []).append(m_ver.group(1))
    issues: list[str] = []
    for crate in crates:
        vers = local_versions.get(crate, [])
        if not vers:
            issues.append(f"Cargo.lock: missing local workspace package entry for {crate}")
        elif len(vers) > 1:
            issues.append(f"Cargo.lock ({crate}): expected 1 local package entry, found {len(vers)}")
        elif vers[0] != expected:
            issues.append(f"Cargo.lock ({crate}): expected {expected}, found {vers[0]}")
    return issues


def _process_server_json(path: Path, target: str) -> tuple[list[str], str | None]:
    if not path.is_file():
        return ["server.json: missing file"], None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("server.json top-level JSON value must be an object")
    issues: list[str] = []
    cur_ver = str(data.get("version", ""))
    if cur_ver != target:
        issues.append(f"server.json (version): expected {target}, found {cur_ver}")
        data["version"] = target
    oci_found = 0
    for pkg in data.get("packages", []):
        if pkg.get("registryType") == "oci":
            oci_found += 1
            ident = str(pkg.get("identifier", ""))
            want = f"{OCI_PREFIX}{target}"
            if ident != want:
                issues.append(f"server.json (oci identifier): expected {want}, found {ident}")
                pkg["identifier"] = want
    if oci_found == 0:
        issues.append("server.json: missing OCI package entry")
    updated = (json.dumps(data, indent=2, ensure_ascii=False) + "\n") if issues else None
    return issues, updated


def _compute_promoted_changelog(path: Path, version: str, release_date: str) -> str | None:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8")
    if re.search(rf"(?m)^## \[{re.escape(version)}\]", text):
        return None
    m = re.search(r"(?m)^## \[Unreleased\]\s*$", text)
    if not m:
        raise ValueError("CHANGELOG.md missing '## [Unreleased]' header")
    rest = text[m.end() :]
    next_h = re.search(r"(?m)^## \[", rest)
    unrel_body = rest[: next_h.start()] if next_h else rest
    if not unrel_body.strip():
        raise ValueError("CHANGELOG.md '## [Unreleased]' section is empty; nothing to promote")
    return (
        text[: m.end()].rstrip("\r\n")
        + f"\n\n## [{version}] - {release_date}\n\n"
        + unrel_body.lstrip("\r\n")
        + (rest[next_h.start() :] if next_h else "")
    )


def _compute_promoted_marketing_manifest(path: Path, version: str) -> str | None:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8")
    pat = re.compile(r'(?m)^(\s*since:\s*)"unreleased"(\s*)$')
    updated, count = pat.subn(rf'\1"{version}"\2', text)
    if count == 0:
        return None
    return re.sub(
        r"(?m)^#\s*---\s*Unreleased.*---\s*$",
        f"# --- Shipped in v{version} ---",
        updated,
    )


def read_workspace_version(repo_root: Path) -> str:
    cargo_toml = repo_root / "Cargo.toml"
    if not cargo_toml.is_file():
        raise ValueError(f"missing {cargo_toml}")
    _, cur = _replace_toml_section_version(cargo_toml.read_text(encoding="utf-8"), "workspace.package", "0.0.0")
    return validate_semver(cur)


def sync_or_check(
    repo_root: Path,
    target_version: str,
    *,
    apply: bool,
    promote_changelog: bool = False,
    promote_manifest: bool = False,
    release_date: str | None = None,
    refresh_lock: bool = False,
) -> list[str]:
    version = validate_semver(target_version)
    issues: list[str] = []
    # Stage all file edits in memory first so a validation failure never leaves a half-bumped repo.
    staged_writes: list[tuple[Path, str]] = []

    toml_targets = [
        ("Cargo.toml", "workspace.package"),
        ("crates/pcc-features-py/Cargo.toml", "package"),
        ("crates/pcc-features-py/pyproject.toml", "project"),
    ]
    for rel, section in toml_targets:
        p = repo_root / rel
        if not p.is_file():
            issues.append(f"{rel}: missing file")
            continue
        raw = p.read_text(encoding="utf-8")
        updated, cur = _replace_toml_section_version(raw, section, version)
        if cur != version:
            issues.append(f"{rel} ([{section}] version): expected {version}, found {cur}")
            if apply:
                staged_writes.append((p, updated))

    regex_targets = [
        (
            ".github/workflows/publish-mcp.yml",
            re.compile(r'(?m)(^\s*default:\s*")(\d+\.\d+\.\d+)("\s*$)'),
            "publish-mcp default version",
        ),
        (
            ".github/ISSUE_TEMPLATE/agent_bug_report.yml",
            re.compile(r'(?ms)(id:\s*app_version\b.*?placeholder:\s*")(\d+\.\d+\.\d+)(")'),
            "agent_bug_report app_version placeholder",
        ),
    ]
    for rel, pat, label in regex_targets:
        p = repo_root / rel
        if not p.is_file():
            issues.append(f"{rel}: missing file")
            continue
        raw = p.read_text(encoding="utf-8")
        updated, cur = _replace_single_regex(raw, pat, version, label)
        if cur != version:
            issues.append(f"{rel} ({label}): expected {version}, found {cur}")
            if apply:
                staged_writes.append((p, updated))

    sj_path = repo_root / "server.json"
    sj_issues, sj_updated = _process_server_json(sj_path, version)
    issues.extend(sj_issues)
    if apply and sj_updated is not None:
        staged_writes.append((sj_path, sj_updated))

    if apply:
        if promote_changelog:
            d = validate_date(release_date or dt.date.today().isoformat())
            cl_path = repo_root / "CHANGELOG.md"
            cl_updated = _compute_promoted_changelog(cl_path, version, d)
            if cl_updated is not None:
                staged_writes.append((cl_path, cl_updated))
        if promote_manifest:
            mm_path = repo_root / "docs" / "marketing-manifest.yaml"
            mm_updated = _compute_promoted_marketing_manifest(mm_path, version)
            if mm_updated is not None:
                staged_writes.append((mm_path, mm_updated))

        for path, content in staged_writes:
            path.write_text(content, encoding="utf-8")

        if refresh_lock:
            subprocess.run(
                ["cargo", "update", "--workspace", "--offline"],
                cwd=str(repo_root),
                check=True,
            )
        # Re-verify after applying; warn explicitly if Cargo.lock was not refreshed yet.
        post_issues = sync_or_check(repo_root, version, apply=False)
        if not refresh_lock:
            lock_issues = [i for i in post_issues if i.startswith("Cargo.lock")]
            for li in lock_issues:
                print(
                    f"warning: {li} (pass --refresh-lock or run 'cargo update --workspace --offline')",
                    file=sys.stderr,
                )
            post_issues = [i for i in post_issues if not i.startswith("Cargo.lock")]
        return post_issues

    issues.extend(_check_cargo_lock(repo_root, version))
    return issues


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Bump or verify PointCloudCraft version across managed files.")
    p.add_argument("version", nargs="?", help="Target semver X.Y.Z (omit when using --verify-current).")
    p.add_argument("--verify-current", action="store_true", help="Verify all files match Cargo.toml workspace version.")
    p.add_argument("--check", action="store_true", help="Check only (exit 1 on drift; write nothing).")
    p.add_argument("--promote-changelog", action="store_true", help="Promote ## [Unreleased] into ## [X.Y.Z] - DATE.")
    p.add_argument("--promote-manifest", action="store_true", help='Flip since: "unreleased" to "X.Y.Z" in marketing-manifest.yaml.')
    p.add_argument("--date", help="Release date YYYY-MM-DD for --promote-changelog (default: today).")
    p.add_argument("--refresh-lock", action="store_true", help="Run cargo update --workspace --offline after bumping.")
    p.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Override repository root.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = args.repo_root.resolve()
    try:
        if args.verify_current:
            if args.version:
                raise ValueError("cannot pass both a positional version and --verify-current")
            target = read_workspace_version(root)
            issues = sync_or_check(root, target, apply=False)
        else:
            if not args.version:
                raise ValueError("provide a version X.Y.Z or --verify-current")
            target = validate_semver(args.version)
            issues = sync_or_check(
                root,
                target,
                apply=not args.check,
                promote_changelog=args.promote_changelog,
                promote_manifest=args.promote_manifest,
                release_date=args.date,
                refresh_lock=args.refresh_lock,
            )
    except (ValueError, subprocess.CalledProcessError, OSError, json.JSONDecodeError) as exc:
        print(f"bump_version error: {exc}", file=sys.stderr)
        return 1

    if issues:
        for msg in issues:
            print(f"version drift: {msg}", file=sys.stderr)
        return 1

    mode = "verified" if (args.check or args.verify_current) else "bumped"
    print(f"bump_version: {mode} PointCloudCraft v{target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
