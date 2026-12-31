"""
Regression R-05: No sinusoidal camera shake.
Regression R-10: generated_motion clips show measurable motion.
"""
from __future__ import annotations

import re
import pytest

from backend.providers.base import VideoCapabilities


# ---------------------------------------------------------------------------
# R-05 — No sin() in Ken Burns vf_string
# ---------------------------------------------------------------------------

FORBIDDEN_KB_PATTERNS = [
    r"\bsin\b",
    r"\bcos\b",
    r"\btan\b",
    r"sinusoidal",
    r"wobble",
    r"handheld",
]


def _assert_no_sinusoidal(vf_string: str, context: str = ""):
    for pattern in FORBIDDEN_KB_PATTERNS:
        assert not re.search(pattern, vf_string, re.IGNORECASE), (
            f"R-05 FAIL: Sinusoidal/wobble expression '{pattern}' found in Ken Burns "
            f"vf_string{': ' + context if context else ''}.\n"
            f"vf_string: {vf_string}"
        )


@pytest.mark.parametrize("camera_movement,expected_vf_fragment", [
    ("slow_push_in",  "zoompan"),
    ("pull_back",     "zoompan"),
    ("pan_left",      "zoompan"),
    ("steady",        "crop"),
])
def test_r05_ken_burns_vf_string_no_sin(camera_movement, expected_vf_fragment):
    """R-05: Ken Burns vf_string must never contain sin(), cos(), or wobble."""
    from backend.providers.video.ken_burns_provider import build_ken_burns_vf_string
    vf = build_ken_burns_vf_string(
        camera_movement=camera_movement,
        width=1080,
        height=1920,
        frames=120,
    )
    _assert_no_sinusoidal(vf, context=f"camera_movement={camera_movement}")
    assert expected_vf_fragment in vf, (
        f"Expected '{expected_vf_fragment}' in vf_string for camera_movement='{camera_movement}'"
    )


def test_r05_no_sin_in_any_known_vf():
    """R-05: Global check across all camera movements."""
    from backend.providers.video.ken_burns_provider import build_ken_burns_vf_string
    movements = ["slow_push_in", "pull_back", "pan_left", "pan_right", "steady", "overhead"]
    for mv in movements:
        vf = build_ken_burns_vf_string(mv, 1080, 1920, 90)
        _assert_no_sinusoidal(vf, context=mv)


# ---------------------------------------------------------------------------
# R-10 — motion_type metadata must be valid
# ---------------------------------------------------------------------------

def test_r10_motion_type_valid(mock_video_generator, tmp_path, minimal_bible):
    """R-10: Every generated clip must have motion_type in the valid set."""
    valid_types = {"generated_motion", "ken_burns_fallback"}
    for i, scene in enumerate(minimal_bible.scenes):
        out = tmp_path / f"clip_{i}.mp4"
        result = mock_video_generator.text_to_video(
            prompt=scene.motion_description,
            output_path=out,
            duration_seconds=scene.duration_seconds,
            width=1080,
            height=1920,
        )
        assert result.motion_type in valid_types, (
            f"Scene '{scene.scene_id}' clip has invalid motion_type='{result.motion_type}'. "
            f"Must be one of: {valid_types}"
        )


def test_r10_ken_burns_always_labeled():
    """R-10: Ken Burns clips must be labeled 'ken_burns_fallback', never 'generated_motion'."""
    from backend.providers.video.ken_burns_provider import KenBurnsProvider
    provider = KenBurnsProvider()
    caps = provider.capabilities()
    assert caps.motion_type == "ken_burns_fallback", (
        "KenBurnsProvider.capabilities().motion_type must be 'ken_burns_fallback'"
    )
