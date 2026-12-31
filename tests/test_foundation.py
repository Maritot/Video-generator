"""
Foundation tests — schema validation, provider interfaces, hardware profiler.
These run in CI with zero GPU/network requirements.
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from backend.schemas.bible import (
    ProductionBible, DialogueLine, CharacterBibleItem,
    EnvironmentBibleItem, StoryOutlineModel, SceneScriptItem, BriefModel,
    VALID_EMOTIONS,
)
from backend.providers.base import (
    StockRetrievalError, CapabilityError, GenerationError,
    LLMProvider, ImageGenerator, VideoGenerator, TTSProvider,
)
from backend.hardware_profiler import probe_hardware, HardwareProfile
from backend.config import settings


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def test_settings_loads():
    assert settings is not None
    assert isinstance(settings.clip_score_threshold, float)
    assert 0.0 <= settings.clip_score_threshold <= 1.0


def test_settings_resolution():
    w, h = settings.resolution_wh
    assert w > 0 and h > 0


# ---------------------------------------------------------------------------
# Hardware Profiler
# ---------------------------------------------------------------------------

def test_hardware_profiler_returns_profile():
    profile = probe_hardware()
    assert isinstance(profile, HardwareProfile)
    assert profile.tier in {"cpu_only", "8gb", "12gb", "16gb", "24gb_plus"}
    assert profile.ram_gb > 0
    assert profile.cpu_threads > 0


def test_hardware_profiler_describe():
    profile = probe_hardware()
    desc = profile.describe()
    assert "StoryForge Hardware Profile" in desc
    assert profile.tier in desc


# ---------------------------------------------------------------------------
# Production Bible schema
# ---------------------------------------------------------------------------

def test_bible_valid(minimal_bible):
    assert minimal_bible.schema_version == "1.0.0"
    assert len(minimal_bible.characters) >= 1
    assert len(minimal_bible.scenes) >= 3


def test_bible_character_auto_seed(minimal_bible):
    char = minimal_bible.characters[0]
    assert char.fixed_seed != 0


def test_bible_character_by_id(minimal_bible):
    char = minimal_bible.character_by_id("char-spark")
    assert char is not None
    assert char.name == "Spark"


def test_bible_invalid_scene_ref():
    """Scene referencing a nonexistent character_id must fail validation."""
    with pytest.raises(ValidationError, match="unknown character_id"):
        ProductionBible(
            title="Invalid Bible",
            premise="A story with an unreferenced character in a scene.",
            brief=BriefModel(
                genre="fantasy",
                tone="hopeful",
                theme="testing validation",
            ),
            characters=[
                CharacterBibleItem(
                    character_id="char-spark",
                    name="Spark",
                    species_or_age="firefly",
                    anatomy_identifiers="translucent wings, glowing abdomen",
                )
            ],
            environments=[
                EnvironmentBibleItem(
                    env_id="env-forest",
                    name="Forest",
                    location="Dense woods",
                    lighting="daylight",
                )
            ],
            story_outline=StoryOutlineModel(
                beginning="b", development="d", climax="c", ending="e"
            ),
            scenes=[
                SceneScriptItem(
                    scene_id="scene-01",
                    scene_title="S1",
                    character_ids=["char-nonexistent"],  # Invalid!
                    env_id="env-forest",
                    lines=[DialogueLine(speaker_id="narrator", text="Once upon a time.")],
                    visual_description="A firefly glows.",
                    motion_description="Camera pushes.",
                ),
                SceneScriptItem(
                    scene_id="scene-02",
                    scene_title="S2",
                    character_ids=["char-spark"],
                    env_id="env-forest",
                    lines=[DialogueLine(speaker_id="narrator", text="A second scene.")],
                    visual_description="A firefly rests.",
                    motion_description="Camera pans.",
                ),
                SceneScriptItem(
                    scene_id="scene-03",
                    scene_title="S3",
                    character_ids=["char-spark"],
                    env_id="env-forest",
                    lines=[DialogueLine(speaker_id="narrator", text="The end.")],
                    visual_description="A firefly shines.",
                    motion_description="Camera zooms.",
                ),
            ],
        )


def test_dialogue_cta_rejected():
    """Dialogue line containing 'subscribe' must fail validation."""
    with pytest.raises(ValidationError, match="forbidden CTA"):
        DialogueLine(
            speaker_id="narrator",
            text="Don't forget to subscribe to this channel!",
            emotion_tag="neutral",
        )


def test_dialogue_valid_emotions():
    for em in VALID_EMOTIONS:
        line = DialogueLine(speaker_id="narrator", text="Test line.", emotion_tag=em)
        assert line.emotion_tag == em


def test_dialogue_invalid_emotion():
    with pytest.raises(ValidationError, match="not in allowed set"):
        DialogueLine(speaker_id="narrator", text="Test.", emotion_tag="cringe")


# ---------------------------------------------------------------------------
# Provider ABCs — concrete subclass contract tests
# ---------------------------------------------------------------------------

def test_stock_retrieval_error_is_exception():
    err = StockRetrievalError("fetch_wikimedia called")
    assert isinstance(err, Exception)
    assert "wikimedia" in str(err).lower()


def test_capability_error_shows_options():
    err = CapabilityError(
        "Cannot run I2V: no GPU",
        options=["Set up Colab bridge", "Switch to Ken Burns mode"],
    )
    assert "Colab bridge" in str(err)
    assert "Ken Burns" in str(err)


def test_generation_error_includes_scene():
    err = GenerationError("image_generation", "CLIP score too low", scene_id="scene-03")
    assert "scene-03" in str(err)
    assert "image_generation" in str(err)
