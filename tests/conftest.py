"""
StoryForge — pytest fixtures and mock providers.
All fixtures use mocked/tiny configs — no GPU or network required.
"""
from __future__ import annotations

import io
import hashlib
import struct
import wave
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from backend.schemas.bible import (
    ProductionBible, BriefModel, CharacterBibleItem,
    EnvironmentBibleItem, StoryOutlineModel, SceneScriptItem, DialogueLine,
)
from backend.providers.base import (
    GeneratedImage, GeneratedAudio, GeneratedVideo,
    VideoCapabilities, ResourceEstimate, WordTimestamp,
)


# ---------------------------------------------------------------------------
# Minimal valid Production Bible fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def minimal_bible() -> ProductionBible:
    return ProductionBible(
        title="The Brave Little Spark",
        premise="A tiny firefly learns that even a small light can guide others through darkness.",
        brief=BriefModel(
            genre="fantasy",
            tone="hopeful",
            theme="Small acts of courage illuminate the world",
        ),
        characters=[
            CharacterBibleItem(
                character_id="char-spark",
                name="Spark",
                species_or_age="tiny firefly",
                anatomy_identifiers=(
                    "translucent wings with golden shimmer, glowing amber abdomen, "
                    "large compound eyes, delicate antennae, small rounded body"
                ),
                clothing="",
                colors=["amber", "gold", "pale green"],
                negative_descriptors=[
                    "no human hands",
                    "no mushroom body",
                    "no abstract blobs",
                    "no extra wings",
                ],
                fixed_seed=1234567,
            )
        ],
        environments=[
            EnvironmentBibleItem(
                env_id="env-dark-forest",
                name="Dark Ancient Forest",
                location="A dense, moonlit forest floor with towering ferns and mossy logs",
                lighting="deep indigo moonlight filtered through canopy, warm amber firefly glow",
                palette=["deep indigo", "forest green", "warm amber", "silver moonlight"],
                time_of_day="night",
            )
        ],
        story_outline=StoryOutlineModel(
            beginning="Spark wakes alone in the dark forest, afraid to shine.",
            development="Spark discovers other lost creatures needing light to find their way home.",
            climax="Spark summons courage and glows at full brightness, lighting the entire clearing.",
            ending="All creatures reach safety. Spark realizes true bravery means shining anyway.",
        ),
        scenes=[
            SceneScriptItem(
                scene_id="scene-01",
                scene_title="Awakening in Darkness",
                character_ids=["char-spark"],
                env_id="env-dark-forest",
                lines=[DialogueLine(
                    speaker_id="narrator",
                    text="In the oldest part of the forest, where moonlight barely reached, a tiny firefly named Spark woke up afraid.",
                    emotion_tag="wonder",
                    emotion_intensity=0.5,
                )],
                visual_description=(
                    "A tiny firefly with translucent wings with golden shimmer, glowing amber abdomen, "
                    "large compound eyes, delicate antennae, small rounded body sits on a mossy log in a deep indigo moonlit forest. "
                    "3D Pixar animation style, dramatic rim lighting."
                ),
                camera_direction="slow_push_in",
                motion_description="Camera slowly pushes toward the glowing firefly resting on the moss.",
                duration_seconds=5.0,
            ),
            SceneScriptItem(
                scene_id="scene-02",
                scene_title="The Lost Creatures",
                character_ids=["char-spark"],
                env_id="env-dark-forest",
                lines=[DialogueLine(
                    speaker_id="narrator",
                    text="Around her, small animals stumbled in the darkness, searching for the path home.",
                    emotion_tag="suspense",
                    emotion_intensity=0.6,
                )],
                visual_description=(
                    "Wide shot of the dark forest floor with translucent wings with golden shimmer, glowing amber abdomen. "
                    "Spark watches small lost animals stumbling in the shadows of the ancient ferns. "
                    "Deep indigo moonlight, silver highlights."
                ),
                camera_direction="pull_back",
                motion_description="Camera slowly pulls back to reveal the dark forest and the lost creatures.",
                duration_seconds=5.0,
            ),
            SceneScriptItem(
                scene_id="scene-03",
                scene_title="Spark Shines",
                character_ids=["char-spark"],
                env_id="env-dark-forest",
                lines=[DialogueLine(
                    speaker_id="narrator",
                    text="Spark took a deep breath, closed her eyes, and let her light pour out into the night.",
                    emotion_tag="triumph",
                    emotion_intensity=0.9,
                )],
                visual_description=(
                    "Spark the tiny firefly with translucent wings with golden shimmer, glowing amber abdomen, "
                    "large compound eyes, delicate antennae hovers in the center of the clearing, radiating brilliant golden light. "
                    "3D Pixar style, magical glow effect, deep indigo sky above."
                ),
                camera_direction="orbit_shot",
                motion_description="Camera orbits around the glowing firefly as golden light expands outward.",
                duration_seconds=6.0,
            ),
        ],
    )


# ---------------------------------------------------------------------------
# Mock Image Generator
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_image_generator(tmp_path: Path):
    """Returns a mock ImageGenerator that writes a real minimal JPEG."""
    from backend.providers.base import ImageGenerator

    MINIMAL_JPEG = (
        b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
        b"\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t"
        b"\x08\n\x0c\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a"
        b"\x1f\x1e\x1d\x1a\x1c\x1c $.' \",#\x1c\x1c(7),01444\x1f'9=82<.342\x1e\xc3"
        b"\xff\xc0\x00\x0b\x08\x00\x01\x00\x01\x01\x01\x11\x00\xff\xc4\x00"
        b"\x1f\x00\x00\x01\x05\x01\x01\x01\x01\x01\x01\x00\x00\x00\x00\x00"
        b"\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\t\n\x0b\xff\xda\x00"
        b"\x08\x01\x01\x00\x00?\x00\xfb\x00\xff\xd9"
    )

    call_count = 0

    class _MockGen(ImageGenerator):
        @property
        def provider_name(self) -> str:
            return "mock_image_generator"

        def generate(self, prompt, negative_prompt, seed, width, height, **kwargs) -> GeneratedImage:
            nonlocal call_count
            call_count += 1
            if "output_path" in kwargs and kwargs["output_path"]:
                img_path = Path(kwargs["output_path"])
                img_path.parent.mkdir(parents=True, exist_ok=True)
            else:
                img_path = tmp_path / f"mock_scene_{call_count}_{seed}.jpg"

            # Create a valid portrait image with PIL
            from PIL import Image, ImageDraw
            img = Image.new("RGB", (width, height), color=(10 + call_count * 5, 20 + call_count * 3, 40 + call_count * 2))
            draw = ImageDraw.Draw(img)
            draw.text((50, 100), f"Mock Scene {call_count} Seed {seed}", fill=(255, 255, 255))
            img.save(img_path, format="JPEG", quality=90)

            data = img_path.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            return GeneratedImage(
                path=img_path,
                width=width,
                height=height,
                seed=seed,
                provider="mock_image_generator",
                prompt_used=prompt,
                clip_score=0.75,
                sha256=sha,
            )

    return _MockGen()


# ---------------------------------------------------------------------------
# Mock TTS Provider
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_tts_provider(tmp_path: Path):
    """Returns a mock TTSProvider that writes a real 44100 Hz PCM WAV."""
    from backend.providers.base import TTSProvider

    call_count = 0

    class _MockTTS(TTSProvider):
        @property
        def provider_name(self) -> str:
            return "mock_tts"

        def synthesize(self, text, speaker_id, emotion_tag, emotion_intensity,
                       output_path, language="en") -> GeneratedAudio:
            nonlocal call_count
            call_count += 1
            n_frames = 22050  # 0.5 sec at 44100 Hz
            with wave.open(str(output_path), "w") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(44100)
                wf.writeframes(b"\x00" * n_frames * 2)
            return GeneratedAudio(
                path=output_path,
                duration_seconds=0.5,
                sample_rate=44100,
                provider="mock_tts",
                speaker_id=speaker_id,
                emotion_tag=emotion_tag,
                emotion_intensity=emotion_intensity,
            )

    return _MockTTS()


# ---------------------------------------------------------------------------
# Mock Video Generator
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_video_generator(tmp_path: Path):
    """Returns a mock VideoGenerator."""
    from backend.providers.base import VideoGenerator

    class _MockVidGen(VideoGenerator):
        def image_to_video(self, image_path, motion_prompt, output_path,
                           duration_seconds, camera_movement="slow_push_in") -> GeneratedVideo:
            output_path.write_bytes(b"\x00" * 1024)
            return GeneratedVideo(
                path=output_path,
                duration_seconds=duration_seconds,
                width=1080, height=1920,
                provider="mock_video",
                motion_type="ken_burns_fallback",
                real_ai_motion=False,
            )

        def text_to_video(self, prompt, output_path, duration_seconds,
                          width, height) -> GeneratedVideo:
            output_path.write_bytes(b"\x00" * 1024)
            return GeneratedVideo(
                path=output_path, duration_seconds=duration_seconds,
                width=width, height=height, provider="mock_video",
                motion_type="ken_burns_fallback", real_ai_motion=False,
            )

        def capabilities(self) -> VideoCapabilities:
            return VideoCapabilities(
                provider_name="mock_video",
                supports_i2v=True,
                supports_t2v=True,
                max_duration_seconds=10.0,
                min_vram_gb=0.0,
                license="MIT",
                motion_type="ken_burns_fallback",
            )

        def estimate_resources(self) -> ResourceEstimate:
            return ResourceEstimate(vram_gb=0, ram_gb=0.1, estimated_seconds_per_clip=0.1)

    return _MockVidGen()
