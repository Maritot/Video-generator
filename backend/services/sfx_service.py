"""
StoryForge — Procedural SFX & Music Synthesis Engine
Zero Stock Retrieval. 100% Procedurally Synthesized Audio Assets.
Generates:
  - High-impact cinematic sound effects (whoosh, boom, heartbeat, chime, tick, glitch)
  - Atmospheric procedural background soundtracks
  - Multi-track timeline SFX audio stream aligned to scene cues
"""
from __future__ import annotations

import math
import struct
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import structlog

from backend.config import settings

log = structlog.get_logger(__name__)

SAMPLE_RATE = 44100


def _save_wav(samples: np.ndarray, output_path: Path, sample_rate: int = SAMPLE_RATE):
    """Saves 1D float32 numpy array [-1.0, 1.0] to 16-bit PCM WAV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Clip and scale to 16-bit integers
    clipped = np.clip(samples, -1.0, 1.0)
    int16_samples = (clipped * 32767.0).astype(np.int16)

    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16_samples.tobytes())


def synthesize_whoosh(duration: float = 0.8) -> np.ndarray:
    """Fast cinematic air whoosh transition."""
    n = int(SAMPLE_RATE * duration)
    t = np.linspace(0, duration, n)
    # Filtered white noise with bell curve envelope
    noise = np.random.uniform(-1.0, 1.0, n)
    envelope = np.sin(np.pi * (t / duration)) ** 2
    # Pitch modulation
    carrier = np.sin(2 * np.pi * (150 + 400 * (t / duration)) * t)
    return 0.7 * noise * envelope + 0.3 * carrier * envelope


def synthesize_heartbeat(duration: float = 1.2) -> np.ndarray:
    """Sub-bass double pulse lub-dub."""
    n = int(SAMPLE_RATE * duration)
    samples = np.zeros(n, dtype=np.float32)
    t = np.linspace(0, duration, n)

    # First pulse (lub)
    p1 = np.exp(-((t - 0.2) ** 2) / 0.005) * np.sin(2 * np.pi * 55 * t)
    # Second pulse (dub)
    p2 = 0.7 * np.exp(-((t - 0.45) ** 2) / 0.005) * np.sin(2 * np.pi * 50 * t)
    return (p1 + p2).astype(np.float32)


def synthesize_cinematic_boom(duration: float = 2.5) -> np.ndarray:
    """Deep sub-bass impact drop for plot reveals."""
    n = int(SAMPLE_RATE * duration)
    t = np.linspace(0, duration, n)
    freq = np.maximum(20.0, 120.0 * np.exp(-3.0 * t))
    carrier = np.sin(2 * np.pi * freq * t)
    decay = np.exp(-1.5 * t)
    noise = np.random.uniform(-0.15, 0.15, n) * np.exp(-5.0 * t)
    return ((carrier + noise) * decay).astype(np.float32)


def synthesize_chime(duration: float = 1.5) -> np.ndarray:
    """Bright two-tone magical chime."""
    n = int(SAMPLE_RATE * duration)
    t = np.linspace(0, duration, n)
    f1 = np.sin(2 * np.pi * 880 * t) * np.exp(-3.0 * t)
    f2 = np.sin(2 * np.pi * 1320 * t) * np.exp(-2.5 * t)
    return (0.5 * f1 + 0.5 * f2).astype(np.float32)


def synthesize_procedural_bgm(duration: float = 35.0) -> np.ndarray:
    """
    Synthesizes a lush, gentle storybook orchestral chord progression
    using harmonic sine waves and slow breathing envelopes.
    """
    n = int(SAMPLE_RATE * duration)
    t = np.linspace(0, duration, n)
    track = np.zeros(n, dtype=np.float32)

    # Chords (e.g. C - G - Am - F progression in gentle warm voicing)
    chord_freqs = [
        [130.81, 164.81, 196.00, 261.63], # C maj
        [98.00, 146.83, 196.00, 246.94],  # G maj
        [110.00, 164.81, 220.00, 261.63], # A min
        [87.31, 130.81, 174.61, 220.00],  # F maj
    ]
    chord_len = 4.0

    for i, c in enumerate(chord_freqs):
        start_t = (i * chord_len)
        while start_t < duration:
            end_t = min(duration, start_t + chord_len)
            mask = (t >= start_t) & (t < end_t)
            t_sub = t[mask] - start_t
            # Smooth raised cosine window for seamless breathing
            win = 0.5 * (1 - np.cos(2 * np.pi * t_sub / chord_len))

            chord_signal = np.zeros_like(t_sub)
            for f in c:
                chord_signal += np.sin(2 * np.pi * f * t_sub)
            track[mask] += (0.15 * chord_signal * win).astype(np.float32)
            start_t += len(chord_freqs) * chord_len

    # Gentle high shimmer
    shimmer = 0.04 * np.sin(2 * np.pi * 880 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.25 * t))
    track += shimmer.astype(np.float32)
    return track


class SFXService:
    """Manages procedural SFX synthesis and timeline cue mixing."""

    def __init__(self):
        self.library = {
            "whoosh_transition": synthesize_whoosh,
            "heartbeat": synthesize_heartbeat,
            "cinematic_boom": synthesize_cinematic_boom,
            "phone_chime": synthesize_chime,
            "chime": synthesize_chime,
        }

    def build_timeline_sfx_track(
        self,
        scenes: List[Dict[str, Any]],
        total_duration: float,
        output_path: Path
    ) -> Path:
        """
        Builds a single synchronous multi-cue SFX track aligned with scene boundaries.
        """
        n_total = int(SAMPLE_RATE * total_duration)
        master_sfx = np.zeros(n_total, dtype=np.float32)

        current_offset = 0.0
        for sc in scenes:
            scene_dur = float(sc.get("duration_seconds", 4.5))
            cues = sc.get("sfx_cues", [])

            for cue in cues:
                name = cue.get("sound_name") if isinstance(cue, dict) else getattr(cue, "sound_name", "whoosh_transition")
                cue_off = float(cue.get("offset_seconds", 0.0) if isinstance(cue, dict) else getattr(cue, "offset_seconds", 0.0))
                vol = float(cue.get("volume", 0.8) if isinstance(cue, dict) else getattr(cue, "volume", 0.8))

                synth_fn = self.library.get(name, synthesize_whoosh)
                sfx_samples = synth_fn() * vol

                insert_start = int((current_offset + cue_off) * SAMPLE_RATE)
                if insert_start < n_total:
                    insert_end = min(n_total, insert_start + len(sfx_samples))
                    actual_len = insert_end - insert_start
                    master_sfx[insert_start:insert_end] += sfx_samples[:actual_len]

            current_offset += scene_dur

        _save_wav(master_sfx, output_path)
        return output_path


# Global instance
sfx_service = SFXService()
