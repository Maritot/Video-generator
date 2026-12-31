"""
Tests for Phase 6 & Regression R-06: Subtitles Engine
Verifies:
  - Clause-aware chunking
  - storyteller_clean ASS format
  - Solid pure white fill (&H00FFFFFF)
  - Mobile safe margin (MarginV=260)
  - Zero fade tags (\\fad)
  - Subtitle validation passes when text matches
"""
from __future__ import annotations

from pathlib import Path
import pytest

from backend.video_engine.captions import (
    chunk_text_into_clauses, generate_ass_subtitle_file, validate_subtitles
)


def test_chunk_text_into_clauses():
    sentence = "Deep in the enchanted ancient woods, tiny Pip paused, looking up at the colossal glowing redwood trees."
    clauses = chunk_text_into_clauses(sentence, max_chars_per_line=35)
    assert len(clauses) >= 2
    for c in clauses:
        assert len(c) <= 45


def test_r06_ass_subtitles_formatting(tmp_path):
    captions = [
        {"text": "In the beginning of the quiet woods,", "start": 0.0, "end": 2.5},
        {"text": "tiny Pip discovered a glowing silver acorn.", "start": 2.6, "end": 5.2},
    ]
    ass_path = tmp_path / "test.ass"
    generate_ass_subtitle_file(captions, ass_path, margin_v=260)

    content = ass_path.read_text(encoding="utf-8")

    # Invariants for R-06:
    # 1. Solid pure white fill (&H00FFFFFF)
    assert "&H00FFFFFF" in content, "PrimaryColour must be solid pure white."

    # 2. Heavy outline and shadow
    assert "5.5,3.5" in content or "5.5" in content, "Outline must be heavy (5.5px)."

    # 3. Mobile safe-zone MarginV=260
    assert "260" in content, "MarginV must be 260px for mobile safe zone."

    # 4. Zero fade tags
    assert "\\fad(" not in content, "Subtitles must have solid fill with no fade transparency."


def test_r06_subtitles_validation():
    captions = [
        {"text": "The brave firefly took flight.", "start": 0.0, "end": 2.0},
        {"text": "Her light led everyone safely home.", "start": 2.2, "end": 4.5},
    ]
    spoken = "The brave firefly took flight. Her light led everyone safely home."

    res = validate_subtitles(captions, spoken, total_duration=4.6)
    assert res["passed"] is True
    assert len(res["violations"]) == 0
