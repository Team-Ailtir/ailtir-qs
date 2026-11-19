"""Content-addressed storage for generated scientific bundles."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def write_content_addressed_payload(
    payload: dict[str, object], output_root: Path, claim_boundary: str
) -> Path:
    """Write canonical JSON and a member manifest under the payload SHA-256 identity."""

    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    bundle_hash = hashlib.sha256(canonical.encode()).hexdigest()
    destination = output_root / bundle_hash
    destination.mkdir(parents=True, exist_ok=True)
    bundle_path = destination / "bundle.json"
    bundle_path.write_text(canonical + "\n", encoding="utf-8")
    manifest = {
        "bundle_sha256": bundle_hash,
        "claim_boundary": claim_boundary,
        "members": {"bundle.json": hashlib.sha256(bundle_path.read_bytes()).hexdigest()},
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return destination
