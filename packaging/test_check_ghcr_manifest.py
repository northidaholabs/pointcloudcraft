#!/usr/bin/env python3
"""Unit tests for GHCR manifest media-type handling."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_ghcr_manifest import (
    ACCEPT_HEADER,
    DOCKER_LIST,
    DOCKER_MANIFEST,
    OCI_INDEX,
    OCI_MANIFEST,
    ManifestCheckError,
    classify_manifest,
    normalize_media_type,
)


INDEX_PAYLOAD = {
    "schemaVersion": 2,
    "mediaType": OCI_INDEX,
    "manifests": [
        {
            "mediaType": OCI_MANIFEST,
            "digest": "sha256:4f136b7d3d747fb909d743b7188695a3133c814d9ff73c64bd380a6055898958",
            "size": 863,
            "platform": {"architecture": "amd64", "os": "linux"},
        }
    ],
}

DOCKER_LIST_PAYLOAD = {
    "schemaVersion": 2,
    "mediaType": DOCKER_LIST,
    "manifests": [
        {
            "mediaType": DOCKER_MANIFEST,
            "digest": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "size": 123,
            "platform": {"architecture": "amd64", "os": "linux"},
        }
    ],
}

OCI_IMAGE_PAYLOAD = {
    "schemaVersion": 2,
    "mediaType": OCI_MANIFEST,
    "config": {
        "mediaType": "application/vnd.oci.image.config.v1+json",
        "digest": "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        "size": 10,
    },
    "layers": [],
}

DOCKER_IMAGE_PAYLOAD = {
    "schemaVersion": 2,
    "mediaType": DOCKER_MANIFEST,
    "config": {
        "mediaType": "application/vnd.docker.container.image.v1+json",
        "digest": "sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
        "size": 10,
    },
    "layers": [],
}


class AcceptHeaderTests(unittest.TestCase):
    def test_accept_header_includes_indexes_lists_and_single_image_manifests(self) -> None:
        for media_type in (OCI_INDEX, DOCKER_LIST, OCI_MANIFEST, DOCKER_MANIFEST):
            self.assertIn(media_type, ACCEPT_HEADER)


class ClassifyManifestTests(unittest.TestCase):
    def test_oci_index(self) -> None:
        self.assertEqual(classify_manifest(OCI_INDEX, INDEX_PAYLOAD), "index")

    def test_oci_index_with_charset(self) -> None:
        self.assertEqual(
            classify_manifest(f"{OCI_INDEX}; charset=utf-8", INDEX_PAYLOAD),
            "index",
        )

    def test_docker_manifest_list(self) -> None:
        self.assertEqual(classify_manifest(DOCKER_LIST, DOCKER_LIST_PAYLOAD), "index")

    def test_oci_single_image_manifest(self) -> None:
        self.assertEqual(classify_manifest(OCI_MANIFEST, OCI_IMAGE_PAYLOAD), "image")

    def test_docker_single_image_manifest(self) -> None:
        self.assertEqual(classify_manifest(DOCKER_MANIFEST, DOCKER_IMAGE_PAYLOAD), "image")

    def test_falls_back_to_body_media_type(self) -> None:
        self.assertEqual(classify_manifest("", INDEX_PAYLOAD), "index")
        self.assertEqual(classify_manifest("", OCI_IMAGE_PAYLOAD), "image")

    def test_rejects_empty_index(self) -> None:
        payload = dict(INDEX_PAYLOAD)
        payload["manifests"] = []
        with self.assertRaises(ManifestCheckError):
            classify_manifest(OCI_INDEX, payload)

    def test_rejects_unknown_media_type(self) -> None:
        with self.assertRaises(ManifestCheckError):
            classify_manifest("application/json", {"hello": "world"})

    def test_normalize_media_type_strips_parameters(self) -> None:
        self.assertEqual(
            normalize_media_type("Application/vnd.oci.image.index.v1+json; charset=utf-8"),
            OCI_INDEX,
        )


class LiveFixtureShapeTests(unittest.TestCase):
    def test_current_ghcr_index_shape_classifies_as_index(self) -> None:
        # Shape returned by ghcr.io/northidaholabs/pointcloudcraft:0.6.0
        payload = json.loads(
            """
            {
              "schemaVersion": 2,
              "mediaType": "application/vnd.oci.image.index.v1+json",
              "manifests": [
                {
                  "mediaType": "application/vnd.oci.image.manifest.v1+json",
                  "digest": "sha256:4f136b7d3d747fb909d743b7188695a3133c814d9ff73c64bd380a6055898958",
                  "size": 863,
                  "platform": {"architecture": "amd64", "os": "linux"}
                },
                {
                  "mediaType": "application/vnd.oci.image.manifest.v1+json",
                  "digest": "sha256:db9864439b1e817d58b3e4712fbd4b098b964f20c2ecc0192edd42a305697b89",
                  "size": 564,
                  "annotations": {
                    "vnd.docker.reference.digest": "sha256:4f136b7d3d747fb909d743b7188695a3133c814d9ff73c64bd380a6055898958",
                    "vnd.docker.reference.type": "attestation-manifest"
                  },
                  "platform": {"architecture": "unknown", "os": "unknown"}
                }
              ]
            }
            """
        )
        self.assertEqual(classify_manifest(OCI_INDEX, payload), "index")


if __name__ == "__main__":
    unittest.main()
