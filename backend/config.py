"""
StoryForge — Central Configuration
All settings loaded from environment via pydantic-settings.
Secrets live only in .env — never in source code.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Project root
    base_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parent.parent)

    # --- LLM ---
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    ollama_host: str = Field(default="http://localhost:11434", alias="OLLAMA_HOST")
    ollama_model: str = Field(default="gemma3:4b", alias="OLLAMA_MODEL")

    # --- Image ---
    image_provider: Literal["pollinations", "sdxl_turbo"] = Field(
        default="pollinations", alias="IMAGE_PROVIDER"
    )
    replicate_api_key: str = Field(default="", alias="REPLICATE_API_KEY")

    # --- Video ---
    video_provider: Literal["composite", "colab", "ltx_video", "ken_burns"] = Field(
        default="composite", alias="VIDEO_PROVIDER"
    )
    colab_bridge_url: str = Field(default="", alias="COLAB_BRIDGE_URL")

    # --- TTS ---
    tts_provider: Literal["kokoro", "parler", "edge_tts"] = Field(
        default="kokoro", alias="TTS_PROVIDER"
    )
    default_voice: str = Field(default="en-US-ChristopherNeural", alias="DEFAULT_VOICE")

    # --- Quality ---
    clip_score_threshold: float = Field(default=0.20, alias="CLIP_SCORE_THRESHOLD")
    max_scene_retries: int = Field(default=3, alias="MAX_SCENE_RETRIES")
    target_lufs: float = Field(default=-16.0, alias="TARGET_LUFS")

    # --- Output ---
    default_resolution: str = Field(default="1080x1920", alias="DEFAULT_RESOLUTION")
    default_aspect_ratio: str = Field(default="9:16", alias="DEFAULT_ASPECT_RATIO")
    default_language: str = Field(default="en", alias="DEFAULT_LANGUAGE")
    storage_dir: str = Field(default="storage", alias="STORAGE_DIR")

    @field_validator("gemini_api_key", mode="before")
    @classmethod
    def _strip_key(cls, v: str) -> str:
        return (v or "").strip()

    # --- Derived paths (not from env) ---
    @property
    def storage_path(self) -> Path:
        p = Path(self.storage_dir)
        return p if p.is_absolute() else self.base_dir / p

    @property
    def videos_dir(self) -> Path:
        return self.storage_path / "videos"

    @property
    def images_dir(self) -> Path:
        return self.storage_path / "images"

    @property
    def audio_dir(self) -> Path:
        return self.storage_path / "audio"

    @property
    def references_dir(self) -> Path:
        return self.storage_path / "references"

    @property
    def temp_dir(self) -> Path:
        return self.storage_path / "temp"

    def ensure_dirs(self) -> None:
        """Create all storage directories on startup."""
        for d in [
            self.videos_dir, self.images_dir, self.audio_dir,
            self.references_dir, self.temp_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)

    @property
    def ffmpeg_path(self) -> str:
        try:
            import imageio_ffmpeg
            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return "ffmpeg"

    @property
    def resolution_wh(self) -> tuple[int, int]:
        parts = self.default_resolution.split("x")
        if len(parts) == 2:
            return int(parts[0]), int(parts[1])
        return 1080, 1920


# Module-level singleton
settings = Settings()
settings.ensure_dirs()
