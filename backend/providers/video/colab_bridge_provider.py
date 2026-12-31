"""
StoryForge — Free Google Colab / Kaggle T4 GPU Bridge Video Generator
Connects to an external free T4 GPU worker running Wan 2.1 1.3B or LTX-Video.
Zero local VRAM required; provides real 100% generative AI motion.
"""
from __future__ import annotations

import base64
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional
import httpx
import structlog

from backend.config import settings
from backend.providers.base import (
    VideoGenerator, VideoCapabilities, ResourceEstimate, GeneratedVideo, GenerationError
)

log = structlog.get_logger(__name__)


class ColabBridgeVideoGenerator(VideoGenerator):
    """
    Client connecting to a free Google Colab or Kaggle worker.
    """

    def __init__(self, bridge_url: Optional[str] = None):
        self.bridge_url = (bridge_url or settings.colab_bridge_url).rstrip("/")

    @property
    def is_available(self) -> bool:
        if not self.bridge_url:
            return False
        try:
            r = httpx.get(f"{self.bridge_url}/health", timeout=3.0)
            return r.status_code == 200 and r.json().get("status") == "healthy"
        except Exception:
            return False

    def capabilities(self) -> VideoCapabilities:
        return VideoCapabilities(
            provider_name="ColabBridge (Wan 2.1 I2V / LTX-Video)",
            supports_i2v=True,
            supports_t2v=True,
            max_duration_seconds=10.0,
            min_vram_gb=0.0,
            license="Apache-2.0",
            motion_type="generated_motion",
        )

    def estimate_resources(self) -> ResourceEstimate:
        return ResourceEstimate(
            vram_gb=0.0,
            ram_gb=0.2,
            estimated_seconds_per_clip=35.0,
            cost_usd=0.0,
        )

    def image_to_video(
        self,
        image_path: Path,
        motion_prompt: str,
        output_path: Path,
        duration_seconds: float = 4.0,
        camera_movement: str = "slow_push_in",
    ) -> GeneratedVideo:
        if not self.is_available:
            raise GenerationError(
                "video_motion",
                f"Colab GPU bridge at '{self.bridge_url}' is unreachable."
            )

        with open(image_path, "rb") as f:
            b64_image = base64.b64encode(f.read()).decode()

        payload = {
            "image_base64": b64_image,
            "motion_prompt": motion_prompt,
            "camera_movement": camera_movement,
            "duration": duration_seconds,
            "width": 1080,
            "height": 1920
        }

        try:
            with httpx.Client(timeout=180.0) as client:
                resp = client.post(f"{self.bridge_url}/image_to_video", json=payload)
                if resp.status_code != 200 or len(resp.content) < 10000:
                    raise GenerationError(
                        "video_motion",
                        f"Colab bridge error (status={resp.status_code}): {resp.text[:200]}"
                    )
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_bytes(resp.content)

                return GeneratedVideo(
                    path=output_path,
                    duration_seconds=duration_seconds,
                    width=1080,
                    height=1920,
                    provider="colab_gpu_worker (Wan 2.1 I2V)",
                    motion_type="generated_motion",
                    real_ai_motion=True,
                )
        except Exception as e:
            raise GenerationError("video_motion", f"Colab bridge call failed: {e}")

    def text_to_video(
        self,
        prompt: str,
        output_path: Path,
        duration_seconds: float = 4.0,
        width: int = 1080,
        height: int = 1920,
    ) -> GeneratedVideo:
        payload = {
            "prompt": prompt,
            "duration": duration_seconds,
            "width": width,
            "height": height,
        }
        try:
            with httpx.Client(timeout=180.0) as client:
                resp = client.post(f"{self.bridge_url}/text_to_video", json=payload)
                if resp.status_code != 200 or len(resp.content) < 10000:
                    raise GenerationError("video_motion", f"Colab bridge T2V error: {resp.text[:200]}")
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_bytes(resp.content)

                return GeneratedVideo(
                    path=output_path,
                    duration_seconds=duration_seconds,
                    width=width,
                    height=height,
                    provider="colab_gpu_worker (Wan 2.1 T2V)",
                    motion_type="generated_motion",
                    real_ai_motion=True,
                )
        except Exception as e:
            raise GenerationError("video_motion", f"Colab bridge T2V failed: {e}")
