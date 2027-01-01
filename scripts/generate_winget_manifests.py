#!/usr/bin/env python3
"""Generate or verify WinGet 1.28.0 manifests for PointCloudCraft releases.

Usage:
  python3 scripts/generate_winget_manifests.py --version 1.1.0 --sha256 <64-hex> [--update-readme]
  python3 scripts/generate_winget_manifests.py --version 1.1.0 --sha256sums-file dist/SHA256SUMS.txt [--update-readme]
  python3 scripts/generate_winget_manifests.py --version 1.1.0 --check
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_BASE = Path("packaging/winget/manifests/n/NorthIdahoLabs/PointCloudCraft")


def validate_semver(version: str) -> str:
    v = version.strip()
    if not SEMVER_RE.match(v):
        raise ValueError(f"invalid semver {version!r} (expected X.Y.Z without leading 'v')")
    return v


def _semver_tuple(version: str) -> tuple[int, int, int]:
    a, b, c = validate_semver(version).split(".")
    return int(a), int(b), int(c)


def validate_sha256(digest: str) -> str:
    d = digest.strip()
    if d.lower().startswith("sha256:"):
        d = d[7:].strip()
    if not SHA256_RE.match(d):
        raise ValueError(f"invalid SHA-256 digest {digest!r} (expected 64 hex chars)")
    return d.upper()


def parse_sha256sums(path: Path, asset_name: str) -> str:
    if not path.is_file():
        raise ValueError(f"SHA256SUMS file not found: {path}")
    matches: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        digest, fname = parts[0], parts[1].lstrip("*").strip()
        if Path(fname).name == asset_name:
            matches.append(validate_sha256(digest))
    if len(matches) != 1:
        raise ValueError(f"expected exactly 1 checksum line for {asset_name} in {path}, found {len(matches)}")
    return matches[0]


def render_manifests(version: str, sha256_upper: str) -> dict[str, str]:
    v = validate_semver(version)
    h = validate_sha256(sha256_upper)
    zip_name = f"pointcloudcraft-v{v}-windows-x86_64.zip"
    stage = f"pointcloudcraft-v{v}-windows-x86_64"

    version_yaml = (
        "# yaml-language-server: $schema=https://aka.ms/winget-manifest.version.1.28.0.schema.json\n"
        "# Created with North Idaho Labs release packaging (WinGet 1.28.0)\n"
        "PackageIdentifier: NorthIdahoLabs.PointCloudCraft\n"
        f"PackageVersion: {v}\n"
        "DefaultLocale: en-US\n"
        "ManifestType: version\n"
        "ManifestVersion: 1.28.0\n"
    )
    installer_yaml = (
        "# yaml-language-server: $schema=https://aka.ms/winget-manifest.installer.1.28.0.schema.json\n"
        "PackageIdentifier: NorthIdahoLabs.PointCloudCraft\n"
        f"PackageVersion: {v}\n"
        "InstallerType: zip\n"
        "NestedInstallerType: portable\n"
        "NestedInstallerFiles:\n"
        f"  - RelativeFilePath: {stage}\\pointcloudcraft.exe\n"
        "    PortableCommandAlias: pointcloudcraft\n"
        f"  - RelativeFilePath: {stage}\\pcc.exe\n"
        "    PortableCommandAlias: pcc\n"
        "UpgradeBehavior: install\n"
        "Commands:\n"
        "  - pointcloudcraft\n"
        "  - pcc\n"
        "FileExtensions:\n"
        "  - las\n"
        "  - laz\n"
        "  - dxf\n"
        "  - e57\n"
        "Installers:\n"
        "  - Architecture: x64\n"
        f"    InstallerUrl: https://github.com/northidaholabs/pointcloudcraft/releases/download/v{v}/{zip_name}\n"
        f"    InstallerSha256: {h}\n"
        "ManifestType: installer\n"
        "ManifestVersion: 1.28.0\n"
    )
    locale_yaml = (
        "# yaml-language-server: $schema=https://aka.ms/winget-manifest.defaultLocale.1.28.0.schema.json\n"
        "PackageIdentifier: NorthIdahoLabs.PointCloudCraft\n"
        f"PackageVersion: {v}\n"
        "PackageLocale: en-US\n"
        "Publisher: North Idaho Labs LLC\n"
        "PublisherUrl: https://northidaholabs.com/\n"
        "PublisherSupportUrl: https://github.com/northidaholabs/pointcloudcraft/issues\n"
        "Author: North Idaho Labs LLC\n"
        "PackageName: PointCloudCraft\n"
        "PackageUrl: https://cad.northidaholabs.com/pointcloudcraft/\n"
        "License: Apache-2.0\n"
        "LicenseUrl: https://github.com/northidaholabs/pointcloudcraft/blob/main/LICENSE\n"
        "PrivacyUrl: https://cad.northidaholabs.com/privacy/\n"
        "ShortDescription: Free, open-source desktop editor for 3D point clouds, with a command-line tool and an MCP server.\n"
        "Description: |-\n"
        "  PointCloudCraft is a free, open-source (Apache-2.0) desktop editor for 3D point clouds. It runs on Windows, Linux and macOS on Apple Silicon.\n"
        "  It shows 80.5M points at 60 FPS, cuts 2D cross-sections and lets you review DXF layers against the cloud. Exports carry SHA-256 receipts. You can script it with the pcc command-line tool or the pcc mcp server.\n"
        "Moniker: pointcloudcraft\n"
        "Tags:\n"
        "  - lidar\n"
        "  - point-cloud\n"
        "  - cad\n"
        "  - dxf\n"
        "  - las\n"
        "  - laz\n"
        "  - mcp\n"
        "  - surveying\n"
        "  - gis\n"
        "  - rust\n"
        f"ReleaseNotesUrl: https://github.com/northidaholabs/pointcloudcraft/releases/tag/v{v}\n"
        "ManifestType: defaultLocale\n"
        "ManifestVersion: 1.28.0\n"
    )
    return {
        "NorthIdahoLabs.PointCloudCraft.yaml": version_yaml,
        "NorthIdahoLabs.PointCloudCraft.installer.yaml": installer_yaml,
        "NorthIdahoLabs.PointCloudCraft.locale.en-US.yaml": locale_yaml,
    }


def _extract_existing_sha256(installer_path: Path) -> str:
    if not installer_path.is_file():
        raise ValueError(f"missing installer manifest: {installer_path}")
    m = re.search(r"(?m)^\s*InstallerSha256:\s*(\S+)\s*$", installer_path.read_text(encoding="utf-8"))
    if not m:
        raise ValueError(f"missing InstallerSha256 in {installer_path}")
    return validate_sha256(m.group(1))


def update_packaging_readme(readme_path: Path, version: str, sha256_upper: str) -> bool:
    if not readme_path.is_file():
        raise ValueError(f"missing packaging README: {readme_path}")
    text = readme_path.read_text(encoding="utf-8")
    dir_re = re.compile(
        r"Manifests for `v(\d+\.\d+\.\d+)` live in:\n`packaging/winget/manifests/n/NorthIdahoLabs/PointCloudCraft/(\d+\.\d+\.\d+)/`"
    )
    sha_re = re.compile(
        r"Validated SHA-256 for `pointcloudcraft-v(\d+\.\d+\.\d+)-windows-x86_64\.zip`:\n`[0-9a-fA-F]{64}`"
    )
    dir_matches = list(dir_re.finditer(text))
    sha_matches = list(sha_re.finditer(text))
    if len(dir_matches) != 1 or len(sha_matches) != 1:
        raise ValueError(
            f"packaging/README.md expected exactly 1 of each anchor (manifest_dir={len(dir_matches)}, sha256={len(sha_matches)})"
        )
    m_dir, m_sha = dir_matches[0], sha_matches[0]
    if not (m_dir.group(1) == m_dir.group(2) == m_sha.group(1)):
        raise ValueError(
            f"packaging/README.md anchors disagree on version "
            f"(heading=v{m_dir.group(1)}, dir={m_dir.group(2)}, sha=v{m_sha.group(1)})"
        )
    existing_ver = m_dir.group(1)
    if _semver_tuple(version) < _semver_tuple(existing_ver):
        print(
            f"skipping packaging/README.md update: existing v{existing_ver} is newer than v{version}",
            file=sys.stderr,
        )
        return False
    text = dir_re.sub(
        f"Manifests for `v{version}` live in:\n`packaging/winget/manifests/n/NorthIdahoLabs/PointCloudCraft/{version}/`",
        text,
    )
    text = sha_re.sub(
        f"Validated SHA-256 for `pointcloudcraft-v{version}-windows-x86_64.zip`:\n`{sha256_upper}`",
        text,
    )
    text = re.sub(
        r"manifests/n/NorthIdahoLabs/PointCloudCraft/\d+\.\d+\.\d+/",
        f"manifests/n/NorthIdahoLabs/PointCloudCraft/{version}/",
        text,
    )
    text = re.sub(
        r"packaging\\winget\\manifests\\n\\NorthIdahoLabs\\PointCloudCraft\\\d+\.\d+\.\d+",
        rf"packaging\\winget\\manifests\\n\\NorthIdahoLabs\\PointCloudCraft\\{version}",
        text,
    )
    readme_path.write_text(text, encoding="utf-8")
    return True


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate or verify WinGet 1.28.0 manifests for PointCloudCraft.")
    p.add_argument("--version", required=True, help="Release version X.Y.Z (without leading 'v').")
    p.add_argument("--sha256", help="Windows zip SHA-256 (64 hex chars).")
    p.add_argument("--sha256sums-file", type=Path, help="Path to SHA256SUMS.txt.")
    p.add_argument("--check", action="store_true", help="Verify existing manifests match canonical output.")
    p.add_argument("--update-readme", action="store_true", help="Update packaging/README.md to point to this version.")
    p.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Override repository root.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        version = validate_semver(args.version)
        if args.sha256 and args.sha256sums_file:
            raise ValueError("pass either --sha256 or --sha256sums-file, not both")
        out_dir = args.repo_root.resolve() / MANIFEST_BASE / version
        zip_name = f"pointcloudcraft-v{version}-windows-x86_64.zip"

        if args.sha256sums_file:
            digest = parse_sha256sums(args.sha256sums_file, zip_name)
        elif args.sha256:
            digest = validate_sha256(args.sha256)
        elif args.check:
            digest = _extract_existing_sha256(out_dir / "NorthIdahoLabs.PointCloudCraft.installer.yaml")
        else:
            raise ValueError("provide --sha256 or --sha256sums-file")

        expected = render_manifests(version, digest)
        if args.check:
            issues: list[str] = []
            for fname, want in expected.items():
                fp = out_dir / fname
                if not fp.is_file():
                    issues.append(f"missing {fp}")
                    continue
                got = fp.read_text(encoding="utf-8")
                if got != want:
                    issues.append(f"drift in {fp}")
            if issues:
                for msg in issues:
                    print(f"winget check: {msg}", file=sys.stderr)
                return 1
            print(f"winget check: ok ({version}, sha256={digest})")
            return 0

        out_dir.mkdir(parents=True, exist_ok=True)
        for fname, content in expected.items():
            (out_dir / fname).write_text(content, encoding="utf-8")
        readme_note = ""
        if args.update_readme:
            updated = update_packaging_readme(args.repo_root.resolve() / "packaging" / "README.md", version, digest)
            readme_note = f", readme={'updated' if updated else 'unchanged'}"
        print(f"winget manifests written: {out_dir} (sha256={digest}{readme_note})")
        return 0
    except (ValueError, OSError) as exc:
        print(f"generate_winget_manifests error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
