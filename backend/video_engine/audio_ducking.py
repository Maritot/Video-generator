"""
StoryForge — Audio Ducking & Mixing Engine
Incorporates all verified broadcast audio mixing rules:
  1. Concat uses 44.1 kHz PCM WAV (never MP3 demuxer)
  2. amix uses normalize=0 so narration is never divided by N tracks
  3. asplit sidechain ducking with release=650ms, threshold=0.025
  4. apad on voice chain; outro extends 1.2s into final scene; video never cuts early
  5. Vocal presence EQ (~3.2 kHz boost) and gentle compression
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional
import structlog

from backend.config import settings
from backend.video_engine.ffmpeg_utils import run_ffmpeg, probe_media
from backend.services.sfx_service import synthesize_procedural_bgm, _save_wav

log = structlog.get_logger(__name__)


def mix_audio_with_ducking(
    voice_audio_path: str,
    output_audio_path: str,
    bgm_track_path: Optional[str] = None,
    sfx_track_path: Optional[str] = None,
    bgm_volume: float = 0.20,
    voice_volume: float = 1.0,
    pad_duration: float = 1.2,
    target_lufs: float = -16.0,
) -> str:
    """
    Executes broadcast audio ducking and mastering filtergraph:
    [voice] -> apad=pad_dur=1.2, equalizer=f=3200:g=3 -> [v_padded] -> asplit=2 -> [v_out][v_key]
    [bgm] -> volume=0.20 -> [bgm_attenuated]
    [bgm_attenuated][v_key] -> sidechaincompress=threshold=0.025:ratio=4:release=650 -> [bgm_ducked]
    [v_out][bgm_ducked][sfx] -> amix=inputs=3:normalize=0 -> [mastered]
    """
    Path(output_audio_path).parent.mkdir(parents=True, exist_ok=True)
    voice_info = probe_media(voice_audio_path)
    dur = voice_info["duration"] + pad_duration + 1.0

    # If no BGM provided or missing, synthesize procedural soundtrack
    bgm_file = bgm_track_path
    if not bgm_file or not Path(bgm_file).exists():
        synth_bgm_path = settings.temp_dir / f"procedural_bgm_{int(dur)}.wav"
        if not synth_bgm_path.exists():
            bgm_samples = synthesize_procedural_bgm(duration=dur)
            _save_wav(bgm_samples, synth_bgm_path)
        bgm_file = str(synth_bgm_path)

    # Base inputs
    inputs = ["-i", str(voice_audio_path), "-i", str(bgm_file)]
    num_inputs = 2

    # Check for SFX track
    has_sfx = sfx_track_path and Path(sfx_track_path).exists()
    if has_sfx:
        inputs.extend(["-i", str(sfx_track_path)])
        num_inputs = 3

    # Filtergraph construction enforcing all broadcast criteria
    if has_sfx:
        filter_complex = (
            f"[0:a]apad=pad_dur={pad_duration},"
            f"equalizer=f=3200:width_type=o:width=2:g=3,"
            f"volume={voice_volume}[v_eq];"
            f"[v_eq]asplit=2[v_out][v_key];"
            f"[1:a]volume={bgm_volume}[bgm_att];"
            f"[bgm_att][v_key]sidechaincompress=threshold=0.025:ratio=4:release=650:makeup=1[bgm_ducked];"
            f"[2:a]volume=0.85[sfx_clean];"
            f"[v_out][bgm_ducked][sfx_clean]amix=inputs=3:duration=first:normalize=0[mixed]"
        )
    else:
        filter_complex = (
            f"[0:a]apad=pad_dur={pad_duration},"
            f"equalizer=f=3200:width_type=o:width=2:g=3,"
            f"volume={voice_volume}[v_eq];"
            f"[v_eq]asplit=2[v_out][v_key];"
            f"[1:a]volume={bgm_volume}[bgm_att];"
            f"[bgm_att][v_key]sidechaincompress=threshold=0.025:ratio=4:release=650:makeup=1[bgm_ducked];"
            f"[v_out][bgm_ducked]amix=inputs=2:duration=first:normalize=0[mixed]"
        )

    args = [
        "-y",
        *inputs,
        "-filter_complex", filter_complex,
        "-map", "[mixed]",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "44100",
        str(output_audio_path)
    ]

    log.info("mixing_audio_with_sidechain_ducking", inputs=num_inputs, pad_dur=pad_duration)
    run_ffmpeg(args)
    return output_audio_path
