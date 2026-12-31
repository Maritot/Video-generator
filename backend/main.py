"""
StoryForge — Generative AI Video Studio Backend API
Built with FastAPI, Pydantic v2, SSE-Starlette, and SQLite persistence.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, BackgroundTasks, Form, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse
import structlog

from backend.config import settings
from backend.hardware_profiler import probe_hardware
from backend.job_queue import job_queue, JobStatus
from backend.database import (
    save_project, get_project, list_projects, delete_project,
    get_setting, set_setting
)
from backend.schemas.bible import ProductionBible, SceneScriptItem
from backend.services.story_service import ProductionBiblePlanner
from backend.services.continuity_manager import ContinuityManager
from backend.services.image_service import ImageService
from backend.services.tts_service import tts_service
from backend.services.sfx_service import sfx_service
from backend.video_engine.motion_provider import get_video_generator
from backend.video_engine.audio_ducking import mix_audio_with_ducking
from backend.video_engine.assembler import assemble_story_short
from backend.video_engine.qa_gatekeeper import run_full_qa_audit

log = structlog.get_logger(__name__)

app = FastAPI(
    title="StoryForge Studio API",
    version="1.0.0",
    description="Generative, Free-Model AI Video Studio Built From Scratch",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static media mounts
settings.ensure_dirs()
app.mount("/media/videos", StaticFiles(directory=str(settings.videos_dir)), name="videos")
app.mount("/media/images", StaticFiles(directory=str(settings.images_dir)), name="images")
app.mount("/media/audio", StaticFiles(directory=str(settings.audio_dir)), name="audio")
app.mount("/media/references", StaticFiles(directory=str(settings.references_dir)), name="references")


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------

class StoryPlanRequest(BaseModel):
    prompt: str = Field(..., min_length=3)
    visual_style: str = "3d_pixar"
    target_duration: int = 30
    tone: str = "Inspiring"
    niche: str = "Animation & Adventure"


class StoryGenerateRequest(BaseModel):
    project_id: Optional[str] = None
    production_bible: Optional[Dict[str, Any]] = None
    prompt: Optional[str] = None
    visual_style: str = "3d_pixar"
    mode: str = "cinematic_stills"  # "cinematic_stills" or "generated_motion"


class SceneRegenerateRequest(BaseModel):
    project_id: str
    scene_id: str
    new_prompt: Optional[str] = None
    new_seed: Optional[int] = None


# ---------------------------------------------------------------------------
# Background Video Generation Task
# ---------------------------------------------------------------------------

async def _execute_full_video_pipeline(
    job_id: str,
    project_id: str,
    bible: ProductionBible,
    mode: str = "cinematic_stills",
):
    """Asynchronous worker executing the full generative pipeline with SSE updates."""
    log.info("starting_pipeline_job", job_id=job_id, project_id=project_id)
    project = get_project(project_id) or {
        "id": project_id,
        "title": bible.title,
        "premise": bible.premise,
        "status": "rendering",
        "production_bible": bible.model_dump(),
        "scenes": [s.model_dump() for s in bible.scenes],
        "mode": mode,
    }

    try:
        # Step 1: Character Reference Sheets
        job_queue.emit_progress(job_id, "character_references", 0.15, "Generating Character Reference Sheets...")
        continuity = ContinuityManager()
        for char in bible.characters:
            if job_queue.get_job(job_id).cancel_requested:
                return
            continuity.generate_character_reference_sheet(char)

        # Step 2: Per-Scene Generative Image Diffusion
        job_queue.emit_progress(job_id, "scene_images", 0.35, "Generating scene visuals with diffusion anchoring...")
        img_service = ImageService()
        seen_hashes: set[str] = set()
        scene_images: List[Path] = []

        for idx, scene in enumerate(bible.scenes):
            if job_queue.get_job(job_id).cancel_requested:
                return
            img_path = settings.images_dir / f"scene_{project_id}_{scene.scene_id}.jpg"
            gen_img = img_service.generate_scene_image(
                scene=scene,
                characters=bible.characters,
                environment=bible.env_by_id(scene.env_id),
                visual_style=bible.brief.visual_style,
                output_path=img_path,
                seen_hashes=seen_hashes,
            )
            scene_images.append(gen_img.path)
            project["scenes"][idx]["visual_url"] = str(gen_img.path)
            project["scenes"][idx]["visual_web_url"] = f"/media/images/{img_path.name}"
            save_project(project)

        # Step 3: Motion Generation (I2V / Ken Burns)
        job_queue.emit_progress(job_id, "motion_generation", 0.55, f"Rendering camera motion ({mode})...")
        video_gen = get_video_generator()
        scene_clips: List[Path] = []

        for idx, scene in enumerate(bible.scenes):
            if job_queue.get_job(job_id).cancel_requested:
                return
            clip_path = settings.videos_dir / f"clip_{project_id}_{scene.scene_id}.mp4"
            vid_res = video_gen.image_to_video(
                image_path=scene_images[idx],
                motion_prompt=scene.motion_description,
                output_path=clip_path,
                duration_seconds=scene.duration_seconds,
                camera_movement=scene.camera_direction,
            )
            scene_clips.append(vid_res.path)
            project["scenes"][idx]["video_url"] = str(vid_res.path)
            project["scenes"][idx]["video_web_url"] = f"/media/videos/{clip_path.name}"
            project["scenes"][idx]["motion_type"] = vid_res.motion_type
            save_project(project)

        # Step 4: Emotion-aware TTS Narration
        job_queue.emit_progress(job_id, "tts_synthesis", 0.70, "Synthesizing emotion-aware narration lines...")
        master_voice_wav = settings.audio_dir / f"voice_{project_id}.wav"
        tts_res = tts_service.synthesize_bible_narration(bible.scenes, master_voice_wav)
        project["captions"] = tts_res["captions"]
        project["duration"] = tts_res["total_duration"]
        save_project(project)

        # Step 5: Procedural SFX & Ducked Mixing
        job_queue.emit_progress(job_id, "audio_mastering", 0.80, "Mastering procedural audio & sidechain ducking...")
        sfx_track = settings.temp_dir / f"sfx_{project_id}.wav"
        sfx_service.build_timeline_sfx_track(project["scenes"], tts_res["total_duration"], sfx_track)

        mixed_audio = settings.temp_dir / f"mixed_{project_id}.aac"
        mix_audio_with_ducking(
            voice_audio_path=str(master_voice_wav),
            output_audio_path=str(mixed_audio),
            sfx_track_path=str(sfx_track),
            pad_duration=1.2,
        )

        # Step 6: Assembly & Subtitle Burn
        job_queue.emit_progress(job_id, "assembly", 0.90, "Assembling speech-first timeline & subtitles...")
        final_video = settings.videos_dir / f"short_{project_id}.mp4"
        assembly_res = assemble_story_short(
            scenes=project["scenes"],
            scene_clips=scene_clips,
            mixed_audio_path=mixed_audio,
            output_video_path=final_video,
            captions=project["captions"],
            burn_subtitles=True,
        )
        project["output_video_path"] = str(final_video)
        project["output_video_url"] = f"/media/videos/{final_video.name}"
        project["thumbnail_url"] = f"/media/videos/{final_video.stem}.jpg"
        project["duration"] = assembly_res["duration"]

        # Step 7: QA Gatekeeper Verification
        job_queue.emit_progress(job_id, "qa_audit", 0.96, "Running 14-check Quality Assurance Gatekeeper...")
        qa_report = run_full_qa_audit(project, str(final_video))
        project["qa_report"] = qa_report

        if qa_report["overall_passed"]:
            project["status"] = "completed"
            save_project(project)
            job_queue.emit_progress(job_id, "completed", 1.0, "Video completed and verified by QA Gatekeeper!", data=project)
        else:
            project["status"] = "failed"
            project["error_message"] = "QA Gatekeeper rejected video: " + "; ".join(qa_report["all_violations"][:3])
            save_project(project)
            job_queue.emit_progress(job_id, "failed", 1.0, project["error_message"], data=project)

    except Exception as e:
        log.error("pipeline_job_exception", error=str(e), exc_info=True)
        project["status"] = "failed"
        project["error_message"] = str(e)
        save_project(project)
        job_queue.emit_progress(job_id, "failed", 1.0, f"Error: {e}")


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------

@app.get("/api/system/hardware")
def get_hardware_status():
    hw = probe_hardware()
    vid_gen = get_video_generator()
    caps = vid_gen.capabilities()
    return {
        "hardware": {
            "device_name": hw.device_name,
            "vram_gb": hw.vram_gb,
            "ram_gb": hw.ram_gb,
            "cpu_threads": hw.cpu_threads,
            "tier": hw.tier,
            "has_cuda": hw.has_cuda,
        },
        "active_motion_provider": caps.provider_name,
        "active_motion_type": caps.motion_type,
        "colab_bridge_configured": bool(settings.colab_bridge_url),
        "colab_bridge_url": settings.colab_bridge_url,
    }


@app.get("/api/models/registry")
def get_models_registry():
    reg_path = Path("models/registry.json")
    if reg_path.exists():
        import json
        return json.loads(reg_path.read_text(encoding="utf-8"))
    return {"base_models": [], "character_loras": []}


@app.post("/api/story/plan")
async def plan_story_bible(req: StoryPlanRequest):
    """Step 1: Understand user prompt and generate validated Production Bible."""
    planner = ProductionBiblePlanner()
    try:
        bible = await planner.plan_bible(
            prompt=req.prompt,
            niche=req.niche,
            target_duration=req.target_duration,
            visual_style=req.visual_style,
            tone=req.tone,
        )
        return bible.model_dump()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Story planning error: {e}")


@app.post("/api/story/generate")
async def start_video_generation(
    req: StoryGenerateRequest,
    background_tasks: BackgroundTasks,
):
    """Step 2: Spawns asynchronous video generation job."""
    project_id = req.project_id or str(uuid.uuid4())
    job_id = str(uuid.uuid4())

    # Build or load Production Bible
    if req.production_bible:
        bible = ProductionBible.model_validate(req.production_bible)
    elif req.prompt:
        planner = ProductionBiblePlanner()
        bible = await planner.plan_bible(req.prompt, visual_style=req.visual_style)
    else:
        raise HTTPException(status_code=400, detail="Must provide production_bible or prompt.")

    # Create job in queue
    job = job_queue.create_job(job_id=job_id, prompt=bible.premise, seed=42)

    # Save draft project
    project = {
        "id": project_id,
        "title": bible.title,
        "premise": bible.premise,
        "status": "rendering",
        "production_bible": bible.model_dump(),
        "scenes": [s.model_dump() for s in bible.scenes],
        "mode": req.mode,
    }
    save_project(project)

    # Launch background pipeline
    background_tasks.add_task(
        _execute_full_video_pipeline,
        job_id=job_id,
        project_id=project_id,
        bible=bible,
        mode=req.mode,
    )

    return {
        "job_id": job_id,
        "project_id": project_id,
        "status": "queued",
        "events_url": f"/api/jobs/{job_id}/events",
    }


@app.get("/api/jobs/{job_id}/events")
async def job_progress_events(job_id: str):
    """Server-Sent Events (SSE) stream for real-time progress."""
    async def event_generator():
        async for event in job_queue.subscribe(job_id):
            import json
            yield {
                "event": "progress",
                "data": json.dumps({
                    "job_id": event.job_id,
                    "stage": event.stage,
                    "progress": event.progress,
                    "message": event.message,
                    "data": event.data,
                })
            }

    return EventSourceResponse(event_generator())


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    success = job_queue.request_cancel(job_id)
    return {"cancelled": success, "job_id": job_id}


@app.get("/api/projects")
def get_all_projects():
    return list_projects()


@app.get("/api/projects/{project_id}")
def get_single_project(project_id: str):
    p = get_project(project_id)
    if not p:
        raise HTTPException(status_code=404, detail="Project not found")
    return p


@app.delete("/api/projects/{project_id}")
def delete_single_project(project_id: str):
    success = delete_project(project_id)
    if not success:
        raise HTTPException(status_code=404, detail="Project not found")
    return {"deleted": True, "id": project_id}


@app.post("/api/scene/regenerate")
def regenerate_scene(req: SceneRegenerateRequest):
    """Per-scene regeneration action."""
    project = get_project(req.project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    scenes = project.get("scenes", [])
    target_idx = next((i for i, s in enumerate(scenes) if s.get("scene_id") == req.scene_id), -1)
    if target_idx == -1:
        raise HTTPException(status_code=404, detail="Scene ID not found")

    target_scene = scenes[target_idx]
    if req.new_prompt:
        target_scene["visual_description"] = req.new_prompt

    bible_dict = project.get("production_bible") or {}
    bible = ProductionBible.model_validate(bible_dict)
    scene_obj = SceneScriptItem.model_validate(target_scene)

    img_service = ImageService()
    new_img_path = settings.images_dir / f"scene_{req.project_id}_{req.scene_id}_{int(time.time()*1000)}.jpg"
    gen_img = img_service.generate_scene_image(
        scene=scene_obj,
        characters=bible.characters,
        environment=bible.env_by_id(scene_obj.env_id),
        visual_style=bible.brief.visual_style,
        output_path=new_img_path,
    )

    target_scene["visual_url"] = str(gen_img.path)
    target_scene["visual_web_url"] = f"/media/images/{new_img_path.name}"
    scenes[target_idx] = target_scene
    project["scenes"] = scenes
    save_project(project)

    return {"project": project, "scene": target_scene}


# Serve built frontend if dist exists
frontend_dist = Path("frontend/dist")
if frontend_dist.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")
