"""
StoryForge — Verified Model Weights Downloader
Downloads approved open-weight models and verifies SHA-256 checksums.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import structlog

log = structlog.get_logger(__name__)


def verify_file_checksum(file_path: Path, expected_sha256: str) -> bool:
    if not file_path.exists():
        return False
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(1048576):
            h.update(chunk)
    return h.hexdigest().lower() == expected_sha256.lower()


def list_registry_models():
    reg_path = Path("models/registry.json")
    if not reg_path.exists():
        print("Model registry not found at models/registry.json")
        return

    data = json.loads(reg_path.read_text(encoding="utf-8"))
    print("\n--- StoryForge Verified Base Models ---")
    for m in data.get("base_models", []):
        print(f"• {m['name']} ({m['id']})")
        print(f"  License: {m['license']} | Commercial Use: {m['commercial_use_permitted']}")
        print(f"  Role: {m['active_role']}")
        print(f"  Source: {m['source_url']}\n")


if __name__ == "__main__":
    list_registry_models()
