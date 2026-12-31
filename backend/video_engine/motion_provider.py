"""
StoryForge — Composite Video Generator & Smart Motion Router
Routes between:
  1. Colab/Kaggle GPU bridge (Wan 2.1 I2V / LTX-Video) -> 'generated_motion'
  2. Procedural 4K Ken Burns fallback -> 'ken_burns_fallback'
Always tags metadata honestly.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional
import structlog

from backend.config import settings
from backend.hardware_profiler import probe_hardware
from backend.providers.base import (
    VideoGenerator, VideoCapabilities, ResourceEstimate, GeneratedVideo
)
from backend.providers.video.colab_bridge_provider import ColabBridgeVideoGenerator
from backend.providers.video.ken_burns_provider import KenBurnsProvider

log = structlog.get_logger(__name__)


class CompositeVideoGenerator(VideoGenerator):
    """Smart motion router selecting the highest available free motion tier."""

    def __init__(self):
        self.hw = probe_hardware()
        self.colab_gen = ColabBridgeVideoGenerator()
        self.ken_burns = KenBurnsProvider()

    def image_to_video(
        self,
        image_path: Path,
        motion_prompt: str,
        output_path: Path,
        duration_seconds: float = 4.0,
        camera_movement: str = "slow_push_in",
    ) -> GeneratedVideo:
        # Tier 1: Colab / External GPU Bridge if active
        if self.colab_gen.is_available:
            try:
                log.info("routing_i2v_to_colab_bridge", bridge_url=self.colab_gen.bridge_url)
                return self.colab_gen.image_to_video(
                    image_path=image_path,
                    motion_prompt=motion_prompt,
                    output_path=output_path,
                    duration_seconds=duration_seconds,
                    camera_movement=camera_movement,
                )
            except Exception as e:
                log.warning("colab_bridge_motion_error_falling_back", error=str(e))

        # Tier 2: Procedural 4K Ken Burns Motion Fallback
        log.info("using_ken_burns_motion_fallback", camera=camera_movement, hardware=self.hw.device_name)
        return self.ken_burns.image_to_video(
            image_path=image_path,
            motion_prompt=motion_prompt,
            output_path=output_path,
            duration_seconds=duration_seconds,
            camera_movement=camera_movement,
        )

    def text_to_video(
        self,
        prompt: str,
        output_path: Path,
        duration_seconds: float = 4.0,
        width: int = 1080,
        height: int = 1920,
    ) -> GeneratedVideo:
        if self.colab_gen.is_available:
            try:
                return self.colab_gen.text_to_video(
                    prompt=prompt,
                    output_path=output_path,
                    duration_seconds=duration_seconds,
                    width=width,
                    height=height,
                )
            except Exception as e:
                log.warning("colab_t2v_error", error=str(e))

        raise NotImplementedError("Text-to-video requires an active Colab GPU bridge.")

    def capabilities(self) -> VideoCapabilities:
        if self.colab_gen.is_available:
            return self.colab_gen.capabilities()
        return self.ken_burns.capabilities()

    def estimate_resources(self) -> ResourceEstimate:
        if self.colab_gen.is_available:
            return self.colab_gen.estimate_resources()
        return self.ken_burns.estimate_resources()


# Global Singleton
_GLOBAL_ROUTER: Optional[VideoGenerator] = None


def get_video_generator() -> VideoGenerator:
    global _GLOBAL_ROUTER
    if _GLOBAL_ROUTER is None:
        _GLOBAL_ROUTER = CompositeVideoGenerator()
    return _GLOBAL_ROUTER
