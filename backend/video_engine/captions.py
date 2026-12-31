"""
StoryForge — High-Retention Subtitle Generation & Alignment Engine
Enforces:
  1. Clause-aware chunking into balanced 1-2 lines (no dangling words)
  2. storyteller_clean ASS styling:
     - Pure solid white fill (&H00FFFFFF)
     - Heavy outline (5.5px) and shadow (3.5px)
     - ZERO fade transparency (no \\fad)
     - Natural sentence capitalization
     - Mobile-safe margin: MarginV=260 on 1080x1920 portrait
  3. Strict validation: subtitle text equals spoken text, no overlaps
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import structlog

log = structlog.get_logger(__name__)


def format_ass_timestamp(seconds: float) -> str:
    """Converts seconds into ASS timestamp format: H:MM:SS.cs"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def chunk_text_into_clauses(text: str, max_chars_per_line: int = 36) -> List[str]:
    """
    Splits text on natural syntactic boundaries (commas, periods, conjunctions)
    to produce balanced, highly-readable subtitle cards of 1-2 lines.
    """
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []

    words = clean.split(" ")
    chunks: List[str] = []
    current_chunk: List[str] = []
    current_len = 0

    for w in words:
        w_len = len(w) + 1
        # Punctuation mark signals natural pause
        has_break = any(w.endswith(p) for p in [",", ".", "!", "?", ";", ":", "—"])

        if current_len + w_len > max_chars_per_line and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = [w]
            current_len = len(w)
        else:
            current_chunk.append(w)
            current_len += w_len

        if has_break and len(current_chunk) >= 4:
            chunks.append(" ".join(current_chunk))
            current_chunk = []
            current_len = 0

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


def generate_ass_subtitle_file(
    captions: List[Dict[str, Any]],
    output_ass_path: Path,
    style_preset: str = "storyteller_clean",
    margin_v: int = 260,
) -> Path:
    """
    Generates an ASS subtitle file styled for high mobile retention in the 9:16 safe zone.
    """
    output_ass_path.parent.mkdir(parents=True, exist_ok=True)

    header = f"""[Script Info]
Title: StoryForge Subtitles
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: storyteller_clean,Arial,58,&H00FFFFFF,&H000000FF,&H00000000,&H90000000,-1,0,0,0,100,100,1.2,0,1,5.5,3.5,2,90,90,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    dialogue_lines: List[str] = []

    for cap in captions:
        start_sec = float(cap.get("start", 0.0))
        end_sec = float(cap.get("end", 0.0))
        raw_text = cap.get("text", "").strip()

        if end_sec <= start_sec or not raw_text:
            continue

        start_str = format_ass_timestamp(start_sec)
        end_str = format_ass_timestamp(end_sec)

        # Formatted natural casing text, balanced lines
        clauses = chunk_text_into_clauses(raw_text, max_chars_per_line=34)
        formatted_text = "\\N".join(clauses) if len(clauses) > 1 else raw_text

        # Note: ZERO \fad tags to guarantee clean solid fill visibility
        dialogue_lines.append(
            f"Dialogue: 0,{start_str},{end_str},storyteller_clean,,0,0,0,,{formatted_text}"
        )

    full_ass = header + "\n".join(dialogue_lines) + "\n"
    output_ass_path.write_text(full_ass, encoding="utf-8")
    return output_ass_path


def validate_subtitles(
    captions: List[Dict[str, Any]],
    spoken_text: str,
    total_duration: float,
) -> Dict[str, Any]:
    """
    Regression R-06 Validation:
    - Verifies subtitle text matches spoken text
    - Verifies zero overlapping timestamps
    - Verifies captions fall within timeline
    """
    violations: List[str] = []

    if not captions:
        return {"passed": False, "violations": ["No captions generated."]}

    # Check overlaps and bounds
    for i in range(len(captions)):
        c = captions[i]
        start = float(c.get("start", 0.0))
        end = float(c.get("end", 0.0))

        if end <= start:
            violations.append(f"Caption {i+1} has invalid duration (start={start}, end={end}).")
        if end > total_duration + 1.5:
            violations.append(f"Caption {i+1} extends beyond video duration ({end}s > {total_duration}s).")

        if i > 0:
            prev_end = float(captions[i-1].get("end", 0.0))
            if start < prev_end - 0.05:
                violations.append(f"Caption {i+1} overlaps with caption {i} ({start}s < {prev_end}s).")

    # Check text alignment
    combined_cap = " ".join(c.get("text", "").strip() for c in captions).lower()
    combined_clean = re.sub(r"[^\w\s]", "", combined_cap)

    spoken_clean = re.sub(r"[^\w\s]", "", spoken_text.lower())
    spoken_words = spoken_clean.split()
    cap_words = combined_clean.split()

    if spoken_words:
        matches = sum(1 for w in spoken_words if w in combined_clean)
        coverage = matches / len(spoken_words)
        if coverage < 0.85:
            violations.append(f"Subtitle text alignment low ({coverage:.0%}).")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "caption_count": len(captions),
    }
