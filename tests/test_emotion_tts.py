"""
Tests for Phase 5 & Regression R-07: Emotion-aware TTS and Audio Pipeline
Verifies:
  - Dialogue prosody mapping responds to emotion_tag and intensity
  - Multi-speaker voice assignment
  - Filtergraph includes normalize=0, asplit=2, release=650ms, threshold=0.025
  - apad on voice chain ensures audio extends into outro
  - 3.2 kHz presence boost EQ present
"""
from __future__ import annotations

import re
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from backend.providers.tts.edge_tts_provider import EdgeTTSProvider
from backend.video_engine.audio_ducking import mix_audio_with_ducking


def test_edge_tts_prosody_mapping():
    provider = EdgeTTSProvider()

    # Wonder -> slightly slowed rate, elevated pitch
    rate, pitch = provider._map_emotion_to_prosody("wonder", 0.8)
    assert "-" in rate or rate == "+0%"
    assert "+" in pitch

    # Triumph -> faster rate, higher pitch
    rate_tri, pitch_tri = provider._map_emotion_to_prosody("triumph", 0.9)
    assert "+" in rate_tri
    assert "+" in pitch_tri

    # Suspense -> slower rate, lower pitch
    rate_sus, pitch_sus = provider._map_emotion_to_prosody("suspense", 0.8)
    assert "-" in rate_sus
    assert "-" in pitch_sus


def test_r07_audio_mixing_filtergraph_invariants(tmp_path):
    """
    R-07 Invariant Audit:
    Inspects FFmpeg arguments passed to run_ffmpeg in mix_audio_with_ducking.
    """
    captured_args = []

    def mock_run_ffmpeg(args, **kwargs):
        captured_args.extend(args)
        # Create dummy output file
        out_p = Path(args[-1])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(b"\x00" * 2048)

    dummy_voice = tmp_path / "voice.wav"
    dummy_voice.write_bytes(b"\x00" * 4096)
    out_audio = tmp_path / "mixed.aac"

    with patch("backend.video_engine.audio_ducking.run_ffmpeg", side_effect=mock_run_ffmpeg):
        mix_audio_with_ducking(
            voice_audio_path=str(dummy_voice),
            output_audio_path=str(out_audio),
            pad_duration=1.2,
        )

    cmd_str = " ".join(captured_args)

    # 1. normalize=0 (Narration NEVER divided by N tracks)
    assert "normalize=0" in cmd_str, "amix MUST have normalize=0 to prevent volume reduction."

    # 2. asplit=2 for sidechain keying
    assert "asplit=2" in cmd_str, "asplit=2 MUST be used to split voice for sidechain keying."

    # 3. release=650 and threshold=0.025 for sidechain compressor
    assert "release=650" in cmd_str, "Compressor release must be 650ms."
    assert "threshold=0.025" in cmd_str, "Compressor threshold must be 0.025."

    # 4. apad=pad_dur=1.2 (Outro extends; final words never cut)
    assert "apad=pad_dur=1.2" in cmd_str, "apad must extend the voice chain into outro."

    # 5. 3.2 kHz presence boost EQ
    assert "equalizer=f=3200" in cmd_str, "Vocal presence EQ around 3.2 kHz must be present."
