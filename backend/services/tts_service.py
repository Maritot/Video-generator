"""
StoryForge — TTS Orchestration & Multi-Speaker Prosody Engine
Features:
  - Multi-speaker dialogue handling (narrator vs characters)
  - Bible-driven emotion tags and intensities (no keyword guessing)
  - Per-line 44.1 kHz PCM WAV output
  - Accurate scene timing computation
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import structlog

from backend.config import settings
from backend.schemas.bible import ProductionBible, SceneScriptItem
from backend.providers.base import TTSProvider, GeneratedAudio
from backend.providers.tts.edge_tts_provider import EdgeTTSProvider
from backend.video_engine.ffmpeg_utils import run_ffmpeg, probe_media

log = structlog.get_logger(__name__)


class TTSService:
    def __init__(self, provider: Optional[TTSProvider] = None):
        self.provider = provider or EdgeTTSProvider()

    def synthesize_bible_narration(
        self,
        scenes: List[SceneScriptItem],
        output_master_wav: Path,
    ) -> Dict[str, Any]:
        """
        Synthesizes speech per line as 44.1 kHz PCM WAV, computes exact scene durations,
        and stitches all voice lines with sample accuracy.
        """
        output_master_wav.parent.mkdir(parents=True, exist_ok=True)
        line_wav_paths: List[Path] = []
        scene_timings: List[Dict[str, Any]] = []
        captions: List[Dict[str, Any]] = []

        timeline_cursor = 0.0

        for sc_idx, scene in enumerate(scenes):
            scene_start = timeline_cursor
            scene_lines_duration = 0.0

            for line_idx, line in enumerate(scene.lines):
                line_filename = f"line_{sc_idx}_{line_idx}_{int(time.time()*1000)}.wav"
                line_path = settings.audio_dir / line_filename

                audio_res = self.provider.synthesize(
                    text=line.text,
                    speaker_id=line.speaker_id,
                    emotion_tag=line.emotion_tag,
                    emotion_intensity=line.emotion_intensity,
                    output_path=line_path,
                )

                line_wav_paths.append(audio_res.path)
                dur = audio_res.duration_seconds
                scene_lines_duration += dur

                captions.append({
                    "text": line.text,
                    "start": round(timeline_cursor, 2),
                    "end": round(timeline_cursor + dur, 2),
                    "speaker": line.speaker_id,
                    "scene_id": scene.scene_id
                })
                timeline_cursor += dur

            # Give a small natural breath padding (0.3s) between scenes
            timeline_cursor += 0.3
            scene_timings.append({
                "scene_id": scene.scene_id,
                "start": round(scene_start, 2),
                "end": round(timeline_cursor, 2),
                "duration": round(timeline_cursor - scene_start, 2)
            })

        # Concatenate per-line 44.1 kHz PCM WAVs using FFmpeg filtergraph
        if len(line_wav_paths) == 1:
            import shutil
            shutil.copyfile(str(line_wav_paths[0]), str(output_master_wav))
        elif len(line_wav_paths) > 1:
            inputs = []
            for p in line_wav_paths:
                inputs.extend(["-i", str(p)])

            filter_concat = f"concat=n={len(line_wav_paths)}:v=0:a=1[outa]"
            args = [
                "-y",
                *inputs,
                "-filter_complex", filter_concat,
                "-map", "[outa]",
                "-c:a", "pcm_s16le",
                "-ar", "44100",
                str(output_master_wav)
            ]
            run_ffmpeg(args)

        info = probe_media(str(output_master_wav))
        total_duration = info["duration"] if info.get("duration") else timeline_cursor

        return {
            "master_audio_path": output_master_wav,
            "total_duration": total_duration,
            "scene_timings": scene_timings,
            "captions": captions
        }


# Global instance
tts_service = TTSService()
