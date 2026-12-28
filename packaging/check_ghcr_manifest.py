#!/usr/bin/env python3
"""Anonymously verify that a GHCR tag is publicly pullable.

Accepts OCI image indexes, Docker manifest lists, and single-image manifests.
GHCR returns HTTP 404 MANIFEST_UNKNOWN when an OCI index exists but the
request Accept header omits index/list media types.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from typing import Any

OCI_INDEX = "application/vnd.oci.image.index.v1+json"
DOCKER_LIST = "application/vnd.docker.distribution.manifest.list.v2+json"
OCI_MANIFEST = "application/vnd.oci.image.manifest.v1+json"
DOCKER_MANIFEST = "application/vnd.docker.distribution.manifest.v2+json"

INDEX_MEDIA_TYPES = frozenset({OCI_INDEX, DOCKER_LIST})
IMAGE_MEDIA_TYPES = frozenset({OCI_MANIFEST, DOCKER_MANIFEST})
ACCEPTED_MEDIA_TYPES = INDEX_MEDIA_TYPES | IMAGE_MEDIA_TYPES
ACCEPT_HEADER = ", ".join(
    (OCI_INDEX, DOCKER_LIST, OCI_MANIFEST, DOCKER_MANIFEST)
)

PUBLIC_VISIBILITY_HINT = (
    "Switch package visibility to Public at "
    "https://github.com/orgs/northidaholabs/packages/container/package/pointcloudcraft/settings "
    "and re-run this workflow."
)


class ManifestCheckError(Exception):
    """Raised when the GHCR tag is missing, private, or not a recognized manifest."""


def normalize_media_type(value: str | None) -> str:
    if not value:
        return ""
    return value.split(";", 1)[0].strip().lower()


def classify_manifest(media_type: str, payload: Any) -> str:
    """Return 'index' or 'image' for a recognized manifest payload."""
    normalized = normalize_media_type(media_type)
    body_type = ""
    if isinstance(payload, dict):
        body_type = normalize_media_type(payload.get("mediaType"))

    resolved = normalized or body_type
    if body_type and normalized and body_type != normalized:
        # Prefer the registry Content-Type; still require a recognized type.
        if normalized not in ACCEPTED_MEDIA_TYPES:
            resolved = body_type

    if resolved in INDEX_MEDIA_TYPES or (
        not resolved and isinstance(payload, dict) and "manifests" in payload
    ):
        if not isinstance(payload, dict) or not isinstance(payload.get("manifests"), list):
            raise ManifestCheckError(
                f"OCI index/list response is missing a manifests array (media type {resolved or 'unknown'})."
            )
        if not payload["manifests"]:
            raise ManifestCheckError("OCI index/list contains no platform manifests.")
        return "index"

    if resolved in IMAGE_MEDIA_TYPES or (
        not resolved
        and isinstance(payload, dict)
        and ("config" in payload or "layers" in payload)
    ):
        if not isinstance(payload, dict):
            raise ManifestCheckError("Single-image manifest response is not a JSON object.")
        if "config" not in payload and "layers" not in payload:
            raise ManifestCheckError(
                f"Single-image manifest is missing config/layers (media type {resolved or 'unknown'})."
            )
        return "image"

    raise ManifestCheckError(
        "Unrecognized manifest media type "
        f"{resolved or 'unknown'}; expected an OCI index, Docker manifest list, "
        "or single-image manifest."
    )


def fetch_anonymous_token(repository: str, timeout: float = 30.0) -> str:
    url = f"https://ghcr.io/token?scope=repository:{repository}:pull"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise ManifestCheckError(f"Failed to fetch anonymous GHCR pull token: {exc}") from exc
    token = data.get("token") or data.get("access_token") or ""
    if not token:
        raise ManifestCheckError("Anonymous GHCR token response did not include a token.")
    return str(token)


def fetch_manifest(
    repository: str, reference: str, token: str, timeout: float = 30.0
) -> tuple[int, str, bytes]:
    url = f"https://ghcr.io/v2/{repository}/manifests/{reference}"
    request = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": ACCEPT_HEADER,
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            content_type = response.headers.get("Content-Type", "")
            return int(response.status), content_type, response.read()
    except urllib.error.HTTPError as exc:
        body = exc.read() if exc.fp is not None else b""
        content_type = exc.headers.get("Content-Type", "") if exc.headers else ""
        return int(exc.code), content_type, body
    except (urllib.error.URLError, TimeoutError) as exc:
        raise ManifestCheckError(f"GHCR manifest request failed: {exc}") from exc


def check_tag(repository: str, reference: str) -> str:
    token = fetch_anonymous_token(repository)
    status, content_type, body = fetch_manifest(repository, reference, token)
    print(f"GHCR anonymous manifest check {repository}:{reference} -> HTTP {status}")

    if status in (401, 403):
        raise ManifestCheckError(
            f"ghcr.io/{repository} is not publicly pullable (HTTP {status}). {PUBLIC_VISIBILITY_HINT}"
        )
    if status != 200:
        detail = body.decode("utf-8", errors="replace").strip()
        suffix = f" Response: {detail}" if detail else ""
        raise ManifestCheckError(
            f"Unexpected HTTP status {status} checking GHCR manifest {repository}:{reference}.{suffix}"
        )

    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManifestCheckError(f"GHCR manifest response was not valid JSON: {exc}") from exc

    kind = classify_manifest(content_type, payload)
    media = normalize_media_type(content_type) or normalize_media_type(
        payload.get("mediaType") if isinstance(payload, dict) else ""
    )
    print(f"GHCR manifest {repository}:{reference} is a public {kind} ({media}).")
    return kind


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repository",
        default="northidaholabs/pointcloudcraft",
        help="GHCR repository path without the ghcr.io/ prefix",
    )
    parser.add_argument(
        "--tag",
        action="append",
        dest="tags",
        required=True,
        help="Tag or digest to check; repeat to check multiple references",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        for tag in args.tags:
            check_tag(args.repository, tag)
    except ManifestCheckError as exc:
        print(f"::error::{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
