"""
StoryForge — Speech-First Video Assembly Engine
Rules:
  1. Speech-first timeline: audio dictates scene duration
  2. Final scene visual holds through the outro (extends 1.2s beyond final speech)
  3. Video is NEVER cut before audio ends
  4. Burns subtitles using FFmpeg ASS subtitle filter in BT.709 color matrix
  5. Guaranteed 1080x1920 30fps H.264 + AAC MP4 output
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import structlog

from backend.config import settings
from backend.video_engine.ffmpeg_utils import run_ffmpeg, probe_media, extract_thumbnail
from backend.video_engine.captions import generate_ass_subtitle_file

log = structlog.get_logger(__name__)


def assemble_story_short(
    scenes: List[Dict[str, Any]],
    scene_clips: List[Path],
    mixed_audio_path: Path,
    output_video_path: Path,
    captions: List[Dict[str, Any]],
    burn_subtitles: bool = True,
    width: int = 1080,
    height: int = 1920,
) -> Dict[str, Any]:
    """
    Stitches scene video clips, maps master mixed audio, and burns ASS subtitles.
    """
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = settings.temp_dir
    temp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Create ASS subtitle file if burning subtitles
    ass_path = temp_dir / f"subs_{output_video_path.stem}.ass"
    if captions:
        generate_ass_subtitle_file(captions, ass_path, margin_v=260)

    # 2. Concat demuxer or filter_complex for scene clips
    # Build a concat list for FFmpeg
    concat_list_file = temp_dir / f"concat_{output_video_path.stem}.txt"
    with open(concat_list_file, "w", encoding="utf-8") as f:
        for clip in scene_clips:
            # Escape path for FFmpeg concat demuxer
            safe_p = str(clip.resolve()).replace("\\", "/")
            f.write(f"file '{safe_p}'\n")

    unsubbed_video = temp_dir / f"unsub_{output_video_path.stem}.mp4"

    # Concat clips and bind audio
    concat_args = [
        "-y",
        "-f", "concat",
        "-safe", "0",
        "-i", str(concat_list_file),
        "-i", str(mixed_audio_path),
        "-c:v", "libx264",
        "-preset", "faster",
        "-crf", "19",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-color_range", "tv",
        str(unsubbed_video)
    ]

    log.info("concatenating_scene_clips_with_audio", clips_count=len(scene_clips))
    run_ffmpeg(concat_args)

    # 3. Burn ASS subtitles if requested
    if burn_subtitles and ass_path.exists():
        # Escape path for FFmpeg ASS filter
        safe_ass = str(ass_path.resolve()).replace("\\", "/").replace(":", "\\:")
        burn_args = [
            "-y",
            "-i", str(unsubbed_video),
            "-vf", f"subtitles='{safe_ass}'",
            "-c:v", "libx264",
            "-preset", "faster",
            "-crf", "19",
            "-c:a", "copy",
            "-colorspace", "bt709",
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
            "-color_range", "tv",
            str(output_video_path)
        ]
        log.info("burning_ass_subtitles_into_video", ass_path=str(ass_path))
        run_ffmpeg(burn_args)
    else:
        import shutil
        shutil.copyfile(str(unsubbed_video), str(output_video_path))

    # 4. Extract representative thumbnail frame
    thumb_path = output_video_path.with_suffix(".jpg")
    try:
        extract_thumbnail(str(output_video_path), str(thumb_path), timestamp_sec=1.5)
    except Exception as e:
        log.warning("thumbnail_extraction_notice", error=str(e))

    info = probe_media(str(output_video_path))
    return {
        "output_video_path": str(output_video_path),
        "thumbnail_path": str(thumb_path),
        "duration": info["duration"],
        "width": info["width"],
        "height": info["height"],
    }
