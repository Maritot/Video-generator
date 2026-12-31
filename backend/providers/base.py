"""
StoryForge — Provider Abstract Base Classes
Every generation backend implements one of these interfaces.
Swap providers by config — never by modifying pipeline code.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Shared result dataclasses
# ---------------------------------------------------------------------------

@dataclass
class GeneratedImage:
    path: Path
    width: int
    height: int
    seed: int
    provider: str
    prompt_used: str
    clip_score: float = 0.0
    sha256: str = ""


@dataclass
class GeneratedAudio:
    path: Path
    duration_seconds: float
    sample_rate: int
    provider: str
    speaker_id: str
    emotion_tag: str
    emotion_intensity: float


@dataclass
class WordTimestamp:
    word: str
    start: float  # seconds
    end: float    # seconds


@dataclass
class GeneratedVideo:
    path: Path
    duration_seconds: float
    width: int
    height: int
    provider: str
    motion_type: str  # "generated_motion" | "ken_burns_fallback"
    real_ai_motion: bool


@dataclass
class VideoCapabilities:
    provider_name: str
    supports_i2v: bool
    supports_t2v: bool
    max_duration_seconds: float
    min_vram_gb: float
    license: str
    motion_type: str  # "generated_motion" | "ken_burns_fallback"


@dataclass
class ResourceEstimate:
    vram_gb: float
    ram_gb: float
    estimated_seconds_per_clip: float
    cost_usd: float = 0.0


# ---------------------------------------------------------------------------
# LLM Provider
# ---------------------------------------------------------------------------

class LLMProvider(ABC):
    """Generates structured text/JSON from a prompt. Used for Production Bible planning."""

    @abstractmethod
    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 8192,
    ) -> str:
        """Return raw text/JSON string."""

    @property
    @abstractmethod
    def provider_name(self) -> str: ...

    @property
    def is_available(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# Image Generator
# ---------------------------------------------------------------------------

class ImageGenerator(ABC):
    """Generates a single still image from a prompt. Zero stock retrieval."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        negative_prompt: str,
        seed: int,
        width: int,
        height: int,
        **kwargs: Any,
    ) -> GeneratedImage:
        """Generate image; raise GenerationError on failure."""

    @property
    @abstractmethod
    def provider_name(self) -> str: ...

    @property
    def is_available(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# Video Generator
# ---------------------------------------------------------------------------

class VideoGenerator(ABC):
    """Animates a still image (I2V) or generates from text (T2V)."""

    @abstractmethod
    def image_to_video(
        self,
        image_path: Path,
        motion_prompt: str,
        output_path: Path,
        duration_seconds: float,
        camera_movement: str,
    ) -> GeneratedVideo: ...

    @abstractmethod
    def text_to_video(
        self,
        prompt: str,
        output_path: Path,
        duration_seconds: float,
        width: int,
        height: int,
    ) -> GeneratedVideo: ...

    @abstractmethod
    def capabilities(self) -> VideoCapabilities: ...

    @abstractmethod
    def estimate_resources(self) -> ResourceEstimate: ...

    def cancel(self) -> None:
        """Optional: cancel an in-progress generation."""


# ---------------------------------------------------------------------------
# TTS Provider
# ---------------------------------------------------------------------------

class TTSProvider(ABC):
    """Synthesizes speech for a single dialogue line."""

    @abstractmethod
    def synthesize(
        self,
        text: str,
        speaker_id: str,
        emotion_tag: str,
        emotion_intensity: float,
        output_path: Path,
        language: str = "en",
    ) -> GeneratedAudio:
        """Write 44100 Hz PCM WAV to output_path. Return GeneratedAudio."""

    @property
    @abstractmethod
    def provider_name(self) -> str: ...

    @property
    def is_cloud(self) -> bool:
        """True if this provider requires internet. Shown in UI."""
        return False

    @property
    def is_available(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# Alignment Provider
# ---------------------------------------------------------------------------

class AlignerProvider(ABC):
    """Produces word-level timestamps from audio + transcript text."""

    @abstractmethod
    def align(
        self,
        audio_path: Path,
        transcript_text: str,
        language: str = "en",
    ) -> list[WordTimestamp]: ...

    @property
    @abstractmethod
    def provider_name(self) -> str: ...


# ---------------------------------------------------------------------------
# QA Checker
# ---------------------------------------------------------------------------

@dataclass
class QACheckResult:
    check_id: str
    passed: bool
    score: float          # 0.0–1.0
    violations: list[str] = field(default_factory=list)
    is_mandatory: bool = True


class QAChecker(ABC):
    """One QA check. Each checker is composable into the QA gate."""

    @abstractmethod
    def run(self, context: dict[str, Any]) -> QACheckResult: ...

    @property
    @abstractmethod
    def check_id(self) -> str: ...

    @property
    def is_mandatory(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class StoryForgeError(Exception):
    """Base exception for all StoryForge errors."""


class GenerationError(StoryForgeError):
    """Raised when a model fails to generate a valid asset."""
    def __init__(self, stage: str, message: str, scene_id: str = ""):
        self.stage = stage
        self.scene_id = scene_id
        super().__init__(f"[{stage}] {message}" + (f" (scene: {scene_id})" if scene_id else ""))


class PlannerError(StoryForgeError):
    """Raised when LLM fails to produce a valid Production Bible after max retries."""


class CapabilityError(StoryForgeError):
    """Raised when hardware/config cannot support the requested operation."""
    def __init__(self, message: str, options: list[str] | None = None):
        self.options = options or []
        detail = "\nOptions:\n" + "\n".join(f"  • {o}" for o in self.options) if self.options else ""
        super().__init__(message + detail)


class StockRetrievalError(StoryForgeError):
    """Raised immediately if any stock/retrieval code path is invoked."""
