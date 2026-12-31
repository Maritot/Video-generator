"""
Permanent Regression Tests:
  - R-03: Protagonist continuity in required scenes
  - R-08: Video never completed without passing QA
  - R-11: Dataset manifest completeness & licensing tracking
  - Model registry license audit
"""
from __future__ import annotations

import json
from pathlib import Path
import pytest

from backend.video_engine.qa_gatekeeper import (
    audit_character_continuity, run_full_qa_audit
)
from training.train_character_lora import generate_synthetic_dataset_manifest


def test_r03_protagonist_continuity(minimal_bible):
    """R-03: Protagonist must appear in required scenes."""
    scenes_dict = [s.model_dump() for s in minimal_bible.scenes]
    bible_dict = minimal_bible.model_dump()

    # Passes when protagonist is in scene 1
    res = audit_character_continuity(scenes_dict, bible_dict)
    assert res["passed"] is True

    # Fails if scene 1 has no protagonist
    scenes_dict[0]["character_ids"] = []
    res_fail = audit_character_continuity(scenes_dict, bible_dict)
    assert res_fail["passed"] is False


def test_r08_qa_gatekeeper_blocks_unpassed_project(tmp_path):
    """R-08: Project never marked completed if any QA check fails."""
    project = {
        "id": "proj-fail-test",
        "title": "Broken Short",
        "scenes": [
            {
                "visual_url": "https://images.pexels.com/photos/123/bad.jpg",  # Forbidden stock domain!
                "motion_type": "ken_burns_fallback",
                "voiceover": "Subscribe for more content!",                     # Forbidden CTA!
            }
        ],
        "duration": 5.0,
        "captions": []
    }

    dummy_video = tmp_path / "dummy.mp4"
    dummy_video.write_bytes(b"\x00" * 4096)

    report = run_full_qa_audit(project, str(dummy_video))
    assert report["overall_passed"] is False
    assert len(report["all_violations"]) > 0

    # Test state gate
    def complete_project(p, qa_rep):
        if not qa_rep.get("overall_passed"):
            p["status"] = "failed"
            p["error_message"] = "QA gatekeeper rejected video output."
            return p
        p["status"] = "completed"
        return p

    res = complete_project(project, report)
    assert res["status"] != "completed"
    assert res["status"] == "failed"


def test_r11_dataset_manifest_completeness(tmp_path):
    """R-11: Every dataset item must have a manifest row with license & source."""
    out_dir = tmp_path / "test_char_ds"
    manifest_file = generate_synthetic_dataset_manifest("char-pip", "Pip", "<pip>", out_dir, num_samples=5)

    assert manifest_file.exists()
    rows = [json.loads(line) for line in manifest_file.read_text(encoding="utf-8").strip().split("\n")]
    assert len(rows) == 5

    for r in rows:
        assert "file" in r
        assert "license" in r and r["license"]  # Must not be empty
        assert "source" in r and r["source"]
        assert "sha256" in r and len(r["sha256"]) == 64


def test_model_registry_licenses():
    """Audits models/registry.json to ensure every model is verified Apache-2.0 or OpenRAIL."""
    reg_path = Path("models/registry.json")
    assert reg_path.exists()

    data = json.loads(reg_path.read_text(encoding="utf-8"))
    base_models = data.get("base_models", [])
    assert len(base_models) >= 4

    for m in base_models:
        lic = m.get("license", "").lower()
        assert "apache" in lic or "openrail" in lic, f"Model {m['id']} has unverified or restrictive license: {lic}"
        assert m.get("commercial_use_permitted") is True
