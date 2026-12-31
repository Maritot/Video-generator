"""
StoryForge Production Bible — Pydantic v2 Schema
Single source of truth governing every stage of generation.
Schema version 1.0.0
"""
from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Brief
# ---------------------------------------------------------------------------

class BriefModel(BaseModel):
    genre: str = Field(..., description="e.g. 'fantasy', 'sci-fi', 'mystery', 'adventure'")
    audience: str = Field(default="General Audience")
    tone: str = Field(..., description="e.g. 'hopeful', 'suspenseful', 'whimsical', 'dramatic'")
    language: str = Field(default="en")
    duration_seconds: int = Field(default=30, ge=10, le=120)
    aspect_ratio: str = Field(default="9:16", pattern=r"^\d+:\d+$")
    visual_style: str = Field(
        default="3d_pixar",
        description="3d_pixar | cinematic | cyberpunk | dark_fantasy | minimalist | anime",
    )
    pacing: str = Field(default="storybook_engaging")
    theme: str = Field(..., description="Core moral, message or dramatic thesis")


# ---------------------------------------------------------------------------
# Character Bible
# ---------------------------------------------------------------------------

class CharacterBibleItem(BaseModel):
    character_id: str = Field(..., description="Unique slug, e.g. 'char-pip'")
    name: str
    species_or_age: str = Field(
        ..., description="Species (animals) or demographic/age (humans)"
    )
    anatomy_identifiers: str = Field(
        ...,
        description="Explicit physical features: fur/skin color, ear shape, eye color, body size, tail, etc.",
    )
    clothing: str = Field(default="", description="Specific apparel with colors")
    colors: list[str] = Field(default_factory=list)
    proportions: str = Field(default="medium build")
    voice_traits: str = Field(default="warm, curious, gentle storybook narrator")
    negative_descriptors: list[str] = Field(
        default_factory=lambda: [
            "no extra limbs",
            "no distorted anatomy",
            "no human hands on animals",
            "no abstract blobs",
            "no mushroom body",
        ]
    )
    fixed_seed: int = Field(
        default=0,
        description="Reproducible seed derived from character_id hash at Bible creation",
    )

    @model_validator(mode="after")
    def _auto_seed(self) -> "CharacterBibleItem":
        if self.fixed_seed == 0:
            self.fixed_seed = abs(hash(self.character_id)) % 10_000_000
        return self


# ---------------------------------------------------------------------------
# Environment Bible
# ---------------------------------------------------------------------------

class EnvironmentBibleItem(BaseModel):
    env_id: str = Field(..., description="Unique slug, e.g. 'env-forest-floor'")
    name: str
    location: str = Field(..., description="Physical setting description")
    lighting: str = Field(..., description="e.g. 'dappled golden-hour sunlight, soft blue shadows'")
    palette: list[str] = Field(default_factory=list)
    time_of_day: str = Field(default="day")


# ---------------------------------------------------------------------------
# Story Outline
# ---------------------------------------------------------------------------

class StoryOutlineModel(BaseModel):
    beginning: str = Field(..., description="Act I — opening hook and world establishment")
    development: str = Field(..., description="Act II — rising action and progression")
    climax: str = Field(..., description="Act III — peak conflict, breakthrough or discovery")
    ending: str = Field(..., description="Act IV — resolution and emotional payoff")


# ---------------------------------------------------------------------------
# Per-scene Line (Dialogue / Narration)
# ---------------------------------------------------------------------------

VALID_EMOTIONS = {
    "neutral", "wonder", "curiosity", "joy", "determination",
    "suspense", "fear", "sadness", "triumph", "relief",
    "anger", "surprise", "calm", "excitement",
}

FORBIDDEN_CTA_PHRASES = {
    "subscribe", "hit the bell", "like and follow", "smash that like",
    "drop a follow", "link in bio", "unlock your potential", "sub to",
    "smash the like",
}


class DialogueLine(BaseModel):
    speaker_id: str = Field(
        default="narrator",
        description="'narrator' or a character_id from the Character Bible",
    )
    text: str = Field(..., min_length=1)
    emotion_tag: str = Field(default="neutral")
    emotion_intensity: float = Field(default=0.6, ge=0.0, le=1.0)

    @field_validator("emotion_tag")
    @classmethod
    def _valid_emotion(cls, v: str) -> str:
        v_clean = v.strip().lower()
        if v_clean not in VALID_EMOTIONS:
            raise ValueError(
                f"emotion_tag '{v}' not in allowed set: {sorted(VALID_EMOTIONS)}"
            )
        return v_clean

    @field_validator("text")
    @classmethod
    def _no_cta(cls, v: str) -> str:
        low = v.lower()
        for phrase in FORBIDDEN_CTA_PHRASES:
            if phrase in low:
                raise ValueError(
                    f"Dialogue line contains forbidden CTA phrase: '{phrase}'"
                )
        return v


# ---------------------------------------------------------------------------
# SFX Cue
# ---------------------------------------------------------------------------

class SFXCue(BaseModel):
    sound_name: str = Field(..., description="e.g. 'heartbeat', 'whoosh_transition', 'chime'")
    offset_seconds: float = Field(default=0.0, ge=0.0)
    volume: float = Field(default=0.8, ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Scene Script Item
# ---------------------------------------------------------------------------

VALID_CAMERA = {
    "slow_push_in", "pull_back", "pan_left", "pan_right",
    "pan_up", "orbit_shot", "overhead", "steady", "static",
}
VALID_TRANSITIONS = {"cut", "crossfade", "whoosh", "fade_to_black"}
VALID_MOTION_TYPES = {"generated_motion", "ken_burns_fallback"}


class SceneScriptItem(BaseModel):
    scene_id: str = Field(..., description="Unique slug, e.g. 'scene-01'")
    scene_title: str
    character_ids: list[str] = Field(default_factory=list)
    env_id: str
    lines: list[DialogueLine] = Field(..., min_length=1)
    visual_description: str = Field(
        ...,
        description="Full diffusion prompt for this shot — must include char anatomy and env details",
    )
    camera_direction: str = Field(default="slow_push_in")
    motion_description: str = Field(
        ..., description="Physical motion prompt for I2V model"
    )
    duration_seconds: float = Field(default=4.5, ge=1.5, le=15.0)
    transition: str = Field(default="cut")
    sfx_cues: list[SFXCue] = Field(default_factory=list)
    music_mood: str = Field(default="adventure_gentle")
    subtitle_text: str | None = Field(default=None)

    # Set by video generator
    motion_type: str = Field(
        default="ken_burns_fallback",
        description="'generated_motion' or 'ken_burns_fallback' — strictly tracked",
    )

    @field_validator("camera_direction")
    @classmethod
    def _valid_camera(cls, v: str) -> str:
        v_clean = v.strip().lower()
        if v_clean not in VALID_CAMERA:
            return "steady"
        return v_clean

    @field_validator("transition")
    @classmethod
    def _valid_transition(cls, v: str) -> str:
        v_clean = v.strip().lower()
        return v_clean if v_clean in VALID_TRANSITIONS else "cut"

    @property
    def full_voiceover(self) -> str:
        return " ".join(line.text.strip() for line in self.lines if line.text.strip())


# ---------------------------------------------------------------------------
# Production Bible (Top-Level Single Source of Truth)
# ---------------------------------------------------------------------------

class ProductionBible(BaseModel):
    """
    StoryForge Production Bible v1.0.0
    Machine-validated, versioned document governing the entire generative pipeline.
    """

    schema_version: str = Field(default="1.0.0")
    title: str = Field(..., min_length=1)
    premise: str = Field(..., min_length=10)

    brief: BriefModel
    characters: list[CharacterBibleItem] = Field(..., min_length=1)
    environments: list[EnvironmentBibleItem] = Field(..., min_length=1)
    story_outline: StoryOutlineModel
    scenes: list[SceneScriptItem] = Field(..., min_length=3, max_length=12)

    global_negative_constraints: list[str] = Field(
        default_factory=lambda: [
            "no promotional calls to action",
            "no subscribe or bell reminders",
            "no generic motivational coaching clichés",
            "no stock photo retrieval",
            "no modern traffic in nature or fantasy themes",
        ]
    )

    @field_validator("scenes")
    @classmethod
    def _validate_scene_refs(
        cls, scenes: list[SceneScriptItem], info: Any
    ) -> list[SceneScriptItem]:
        """Validates that each scene references existing characters and environments."""
        data = info.data if hasattr(info, "data") else {}
        char_ids = {c.character_id for c in data.get("characters", [])}
        env_ids = {e.env_id for e in data.get("environments", [])}

        errors: list[str] = []
        for scene in scenes:
            for cid in scene.character_ids:
                if char_ids and cid not in char_ids:
                    errors.append(
                        f"Scene '{scene.scene_id}' references unknown character_id '{cid}'"
                    )
            if env_ids and scene.env_id not in env_ids:
                errors.append(
                    f"Scene '{scene.scene_id}' references unknown env_id '{scene.env_id}'"
                )

        if errors:
            raise ValueError("\n".join(errors))
        return scenes

    @field_validator("scenes")
    @classmethod
    def _no_duplicate_scene_ids(
        cls, scenes: list[SceneScriptItem]
    ) -> list[SceneScriptItem]:
        ids = [s.scene_id for s in scenes]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate scene_id values in scene list")
        return scenes

    def character_by_id(self, cid: str) -> CharacterBibleItem | None:
        return next((c for c in self.characters if c.character_id == cid), None)

    def env_by_id(self, eid: str) -> EnvironmentBibleItem | None:
        return next((e for e in self.environments if e.env_id == eid), None)
