"""
StoryForge — Labeled Cloud TTS Provider (Edge-TTS)
Free, high-definition neural narration with Bible-driven emotion adjustments.
STRICT RULE: Labeled clearly as 'cloud_tts: microsoft_edge'.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Optional
import structlog

from backend.config import settings
from backend.providers.base import TTSProvider, GeneratedAudio, GenerationError

log = structlog.get_logger(__name__)


class EdgeTTSProvider(TTSProvider):
    """
    Microsoft Edge neural speech provider with emotion prosody mapping.
    """

    def __init__(self, default_voice: Optional[str] = None):
        self.default_voice = default_voice or settings.default_voice

    @property
    def provider_name(self) -> str:
        return "Edge-TTS (Cloud / Microsoft Neural)"

    @property
    def is_cloud(self) -> bool:
        return True

    @property
    def is_available(self) -> bool:
        return True

    def _map_emotion_to_prosody(self, emotion_tag: str, intensity: float) -> tuple[str, str]:
        """
        Maps Bible emotion tag and intensity to Edge-TTS rate and pitch adjustments.
        No keyword matching — purely driven by Bible metadata.
        """
        tag = (emotion_tag or "neutral").lower()
        rate = "+0%"
        pitch = "+0Hz"

        if tag in ("wonder", "curiosity"):
            rate = f"-{int(5 * intensity)}%"
            pitch = f"+{int(8 * intensity)}Hz"
        elif tag in ("triumph", "joy", "excitement"):
            rate = f"+{int(8 * intensity)}%"
            pitch = f"+{int(12 * intensity)}Hz"
        elif tag in ("suspense", "fear"):
            rate = f"-{int(12 * intensity)}%"
            pitch = f"-{int(8 * intensity)}Hz"
        elif tag in ("determination", "anger"):
            rate = f"+{int(4 * intensity)}%"
            pitch = f"-{int(4 * intensity)}Hz"
        elif tag in ("sadness", "relief", "calm"):
            rate = f"-{int(8 * intensity)}%"
            pitch = f"-{int(6 * intensity)}Hz"

        return rate, pitch

    def synthesize(
        self,
        text: str,
        speaker_id: str,
        emotion_tag: str,
        emotion_intensity: float,
        output_path: Path,
        language: str = "en",
    ) -> GeneratedAudio:
        import edge_tts
        from backend.video_engine.ffmpeg_utils import convert_to_pcm_wav, probe_media

        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_mp3 = output_path.with_suffix(".temp.mp3")

        rate_str, pitch_str = self._map_emotion_to_prosody(emotion_tag, emotion_intensity)
        voice = self.default_voice

        # Distinct voice for non-narrator characters
        if speaker_id != "narrator":
            voice = "en-US-AriaNeural"

        async def _run_tts():
            communicate = edge_tts.Communicate(
                text=text,
                voice=voice,
                rate=rate_str,
                pitch=pitch_str
            )
            await communicate.save(str(temp_mp3))

        try:
            asyncio.run(_run_tts())
            # Convert immediately to 44.1 kHz PCM WAV (never store MP3 for concatenation)
            convert_to_pcm_wav(str(temp_mp3), str(output_path), sample_rate=44100)
            if temp_mp3.exists():
                temp_mp3.unlink()

            info = probe_media(str(output_path))
            return GeneratedAudio(
                path=output_path,
                duration_seconds=info["duration"],
                sample_rate=44100,
                provider=self.provider_name,
                speaker_id=speaker_id,
                emotion_tag=emotion_tag,
                emotion_intensity=emotion_intensity,
            )
        except Exception as e:
            raise GenerationError("tts", f"Edge-TTS synthesis error: {e}")
