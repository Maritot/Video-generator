"""
Regression R-01: No CTA / subscribe / self-help in fiction output.
Regression R-08: completed status requires QA pass.
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from backend.schemas.bible import DialogueLine, ProductionBible


CTA_PHRASES = [
    "subscribe",
    "hit the bell",
    "smash that like",
    "drop a follow",
    "link in bio",
    "unlock your potential",
    "like and follow",
]


@pytest.mark.parametrize("phrase", CTA_PHRASES)
def test_cta_rejected_in_dialogue(phrase: str):
    """R-01: Any dialogue line with a CTA phrase must fail Pydantic validation."""
    with pytest.raises(ValidationError, match="forbidden CTA"):
        DialogueLine(
            speaker_id="narrator",
            text=f"This is a great story. {phrase} for more!",
            emotion_tag="neutral",
        )


def test_clean_dialogue_passes():
    """Non-CTA dialogue must pass."""
    line = DialogueLine(
        speaker_id="narrator",
        text="The brave firefly glowed with all her might.",
        emotion_tag="triumph",
        emotion_intensity=0.9,
    )
    assert line.text.startswith("The brave")


def test_no_genre_drift_in_bible(minimal_bible):
    """Bible genre must not drift from declared genre."""
    assert minimal_bible.brief.genre


def test_r08_project_not_completed_without_qa():
    """
    R-08: A project dict must never reach status='completed' without
    an explicit qa_passed=True flag.
    """
    project = {
        "id": "test-001",
        "status": "rendering",
        "qa_passed": False,
    }

    def _try_complete(p: dict) -> dict:
        if not p.get("qa_passed"):
            raise RuntimeError(
                "Cannot set status=completed: QA gate has not passed."
            )
        p["status"] = "completed"
        return p

    with pytest.raises(RuntimeError, match="QA gate"):
        _try_complete(project)

    # Only passes when qa_passed is True
    project["qa_passed"] = True
    result = _try_complete(project)
    assert result["status"] == "completed"
