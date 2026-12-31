"""
StoryForge — Ken Burns Procedural Motion Provider
Honest fallback: smooth 4K sub-pixel camera easing using FFmpeg zoompan.
Rules:
  - NEVER uses sin(), cos(), or any sinusoidal expression.
  - Always tagged motion_type = "ken_burns_fallback".
  - Uses cubic min/max ramp only.
  - Never presented as AI-generated motion.
"""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

import structlog

from backend.config import settings
from backend.providers.base import (
    VideoGenerator, VideoCapabilities, ResourceEstimate, GeneratedVideo,
)

log = structlog.get_logger(__name__)


def build_ken_burns_vf_string(
    camera_movement: str,
    width: int,
    height: int,
    frames: int,
) -> str:
    """
    Build an FFmpeg video filter string for smooth Ken Burns motion.
    INVARIANT: Must never contain sin(), cos(), tan(), or 'sinusoidal'.
    Uses only min()/max() ramp expressions for smooth linear motion.
    """
    cam = (camera_movement or "steady").lower()

    # --- Static / no motion ---
    if any(k in cam for k in ("steady", "static", "none", "overhead")):
        return (
            f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},"
            f"setsar=1,"
            f"eq=contrast=1.05:saturation=1.04,"
            f"format=yuv420p"
        )

    # --- Zoom out / pull back / reveal ---
    if any(k in cam for k in ("zoom_out", "pull_back", "pull", "reveal")):
        zoom_expr = f"max(1.08-(on/{frames})*0.08,1.00)"
        pan_x = "(iw-iw/zoom)/2"
        pan_y = "(ih-ih/zoom)/2"

    # --- Pan left ---
    elif "pan_left" in cam:
        zoom_expr = "1.06"
        pan_x = f"(iw-iw/zoom)*(1.0-(on/{frames}))"
        pan_y = "(ih-ih/zoom)/2"

    # --- Pan right ---
    elif "pan_right" in cam:
        zoom_expr = "1.06"
        pan_x = f"(iw-iw/zoom)*(on/{frames})"
        pan_y = "(ih-ih/zoom)/2"

    # --- Pan up ---
    elif "pan_up" in cam:
        zoom_expr = "1.06"
        pan_x = "(iw-iw/zoom)/2"
        pan_y = f"(ih-ih/zoom)*(1.0-(on/{frames}))"

    # --- Orbit / arc (approximated as gentle zoom + horizontal drift) ---
    elif "orbit" in cam:
        zoom_expr = f"min(1.00+(on/{frames})*0.05,1.06)"
        pan_x = f"(iw-iw/zoom)*(on/{frames})*0.5"
        pan_y = "(ih-ih/zoom)/2"

    # --- Default: slow push-in ---
    else:
        zoom_expr = f"min(1.00+(on/{frames})*0.08,1.10)"
        pan_x = "(iw-iw/zoom)/2"
        pan_y = "(ih-ih/zoom)/2"

    return (
        f"scale=2160:3840:force_original_aspect_ratio=increase,"
        f"crop=2160:3840,"
        f"zoompan=z='{zoom_expr}':x='{pan_x}':y='{pan_y}'"
        f":d={frames}:s={width}x{height}:fps=30,"
        f"eq=contrast=1.05:saturation=1.04,"
        f"format=yuv420p"
    )


class KenBurnsProvider(VideoGenerator):
    """
    Procedural 4K Ken Burns motion generator.
    Always honest: clips tagged 'ken_burns_fallback'.
    No GPU required.
    """

    def image_to_video(
        self,
        image_path: Path,
        motion_prompt: str,
        output_path: Path,
        duration_seconds: float,
        camera_movement: str = "slow_push_in",
    ) -> GeneratedVideo:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fps = 30
        frames = max(30, int(duration_seconds * fps))
        vf = build_ken_burns_vf_string(camera_movement, 1080, 1920, frames)

        args = [
            settings.ffmpeg_path, "-y",
            "-loop", "1",
            "-i", str(image_path),
            "-vf", vf,
            "-t", str(duration_seconds),
            "-r", str(fps),
            "-c:v", "libx264",
            "-preset", "faster",
            "-crf", "19",
            "-colorspace", "bt709",
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
            "-color_range", "tv",
            "-an",
            str(output_path),
        ]

        log.info("ken_burns_render_start", camera=camera_movement, duration=duration_seconds)
        result = subprocess.run(args, capture_output=True, timeout=120)
        if result.returncode != 0:
            raise RuntimeError(
                f"Ken Burns FFmpeg failed (rc={result.returncode}): "
                f"{result.stderr.decode(errors='replace')[-500:]}"
            )

        return GeneratedVideo(
            path=output_path,
            duration_seconds=duration_seconds,
            width=1080,
            height=1920,
            provider="ken_burns_procedural",
            motion_type="ken_burns_fallback",
            real_ai_motion=False,
        )

    def text_to_video(
        self,
        prompt: str,
        output_path: Path,
        duration_seconds: float,
        width: int = 1080,
        height: int = 1920,
    ) -> GeneratedVideo:
        raise NotImplementedError(
            "KenBurnsProvider requires an input image (image_to_video). "
            "Use the ImageGenerator first, then pass the result here."
        )

    def capabilities(self) -> VideoCapabilities:
        return VideoCapabilities(
            provider_name="KenBurnsProcedural",
            supports_i2v=True,
            supports_t2v=False,
            max_duration_seconds=60.0,
            min_vram_gb=0.0,
            license="FFmpeg LGPL 2.1",
            motion_type="ken_burns_fallback",
        )

    def estimate_resources(self) -> ResourceEstimate:
        return ResourceEstimate(
            vram_gb=0.0,
            ram_gb=0.5,
            estimated_seconds_per_clip=3.0,
        )
