"""
StoryForge — End-to-End Pipeline Integration Test
Executes the full generative chain from prompt to completed short video with QA verification.
Fast, CI-safe test running on CPU without network dependencies.
"""
from __future__ import annotations

import json
from pathlib import Path
import pytest

from backend.config import settings
from backend.services.story_service import create_deterministic_fallback_bible
from backend.services.continuity_manager import ContinuityManager
from backend.services.image_service import ImageService
from backend.services.tts_service import TTSService
from backend.services.sfx_service import sfx_service
from backend.video_engine.audio_ducking import mix_audio_with_ducking
from backend.video_engine.assembler import assemble_story_short
from backend.video_engine.qa_gatekeeper import run_full_qa_audit
from backend.database import save_project, get_project


def test_full_generative_pipeline_e2e(
    tmp_path,
    mock_image_generator,
    mock_tts_provider,
    mock_video_generator,
    minimal_bible
):
    # 1. Prompt -> Story Understanding & Production Bible
    bible = minimal_bible
    assert bible.title == "The Brave Little Spark"
    assert len(bible.scenes) == 3

    project_id = "test_e2e_short_001"
    project_data = {
        "id": project_id,
        "title": bible.title,
        "premise": bible.premise,
        "status": "generating",
        "production_bible": bible.model_dump(),
        "scenes": [s.model_dump() for s in bible.scenes]
    }
    save_project(project_data)

    # 2. Character Reference Sheet Generation
    continuity = ContinuityManager(image_generator=mock_image_generator)
    char = bible.characters[0]
    ref_dir = tmp_path / "references" / char.character_id
    ref_sheet = continuity.generate_character_reference_sheet(char, output_dir=ref_dir)
    assert "front" in ref_sheet
    assert ref_sheet["front"].exists()

    # 3. Scene Image Generation with Character Anchoring
    img_service = ImageService(provider=mock_image_generator)
    scene_images: list[Path] = []
    seen_hashes: set[str] = set()

    for idx, sc in enumerate(bible.scenes):
        img_out = tmp_path / f"scene_{idx}.jpg"
        gen_img = img_service.generate_scene_image(
            scene=sc,
            characters=bible.characters,
            environment=bible.env_by_id(sc.env_id),
            visual_style=bible.brief.visual_style,
            output_path=img_out,
            seen_hashes=seen_hashes,
        )
        assert gen_img.path.exists()
        scene_images.append(gen_img.path)
        project_data["scenes"][idx]["visual_url"] = str(gen_img.path)
        project_data["scenes"][idx]["visual_web_url"] = str(gen_img.path)

    # 4. Motion Generation (I2V / Ken Burns fallback)
    scene_clips: list[Path] = []
    for idx, sc in enumerate(bible.scenes):
        clip_out = tmp_path / f"clip_{idx}.mp4"
        vid_res = mock_video_generator.image_to_video(
            image_path=scene_images[idx],
            motion_prompt=sc.motion_description,
            output_path=clip_out,
            duration_seconds=sc.duration_seconds,
            camera_movement=sc.camera_direction,
        )
        scene_clips.append(vid_res.path)
        project_data["scenes"][idx]["video_url"] = str(vid_res.path)
        project_data["scenes"][idx]["motion_type"] = vid_res.motion_type

    # 5. Emotion-aware TTS Narration Synthesis
    tts = TTSService(provider=mock_tts_provider)
    master_voice_wav = tmp_path / "master_voice.wav"
    narration_res = tts.synthesize_bible_narration(bible.scenes, master_voice_wav)
    assert narration_res["master_audio_path"].exists()
    project_data["captions"] = narration_res["captions"]
    project_data["duration"] = narration_res["total_duration"]

    # 6. Procedural SFX & Music Mixing with Sidechain Ducking
    sfx_track = tmp_path / "sfx_track.wav"
    sfx_service.build_timeline_sfx_track(
        project_data["scenes"], narration_res["total_duration"], sfx_track
    )

    mixed_audio = tmp_path / "mixed_soundtrack.aac"
    # Using mock run_ffmpeg for audio mixing step in CI
    from unittest.mock import patch

    def mock_run_ffmpeg(args, **kwargs):
        out_p = Path(args[-1])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(b"\x00" * 50000)

    with patch("backend.video_engine.audio_ducking.run_ffmpeg", side_effect=mock_run_ffmpeg):
        mix_audio_with_ducking(
            voice_audio_path=str(master_voice_wav),
            output_audio_path=str(mixed_audio),
            sfx_track_path=str(sfx_track),
            pad_duration=1.2,
        )
    assert mixed_audio.exists()

    # 7. Video Assembly & Subtitle Burn
    final_video = tmp_path / "final_short.mp4"
    with patch("backend.video_engine.assembler.run_ffmpeg", side_effect=mock_run_ffmpeg):
        assembly_res = assemble_story_short(
            scenes=project_data["scenes"],
            scene_clips=scene_clips,
            mixed_audio_path=mixed_audio,
            output_video_path=final_video,
            captions=project_data["captions"],
            burn_subtitles=True,
        )
    assert final_video.exists()

    # 8. Full Automated QA Audit
    # Mock probe_media for the dummy video
    with patch("backend.video_engine.qa_gatekeeper.probe_media", return_value={
        "exists": True, "has_video": True, "has_audio": True,
        "width": 1080, "height": 1920, "duration": narration_res["total_duration"]
    }):
        qa_report = run_full_qa_audit(project_data, str(final_video))

    assert qa_report["overall_passed"] is True
    assert qa_report["overall_score"] >= 0.85

    # 9. Gatekeeper Completion Transition
    if qa_report["overall_passed"]:
        project_data["status"] = "completed"
        project_data["qa_report"] = qa_report
        save_project(project_data)

    retrieved = get_project(project_id)
    assert retrieved["status"] == "completed"
    assert retrieved["qa_report"]["overall_passed"] is True
