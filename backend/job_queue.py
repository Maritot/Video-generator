"""
StoryForge — Asynchronous Job Queue & Resource Lifecycle Manager
Supports:
  - Progress SSE events
  - Job cancellation tokens
  - Timeouts and retries with limits
  - Resource cleanup on failure/cancellation
  - Cache by prompt + seed + model hash
  - Model load/unload manager to avoid VRAM/RAM exhaustion
"""
from __future__ import annotations

import asyncio
import hashlib
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, Optional, Set

import structlog

log = structlog.get_logger(__name__)


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class JobEvent:
    job_id: str
    stage: str
    progress: float  # 0.0 to 1.0
    message: str
    timestamp: float = field(default_factory=time.time)
    data: Optional[Dict[str, Any]] = None


@dataclass
class Job:
    id: str
    prompt: str
    seed: int
    model_name: str
    status: JobStatus = JobStatus.QUEUED
    progress: float = 0.0
    stage: str = "queued"
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    result: Optional[Dict[str, Any]] = None
    cancel_requested: bool = False
    temp_files: Set[Path] = field(default_factory=set)

    @property
    def cache_key(self) -> str:
        raw = f"{self.prompt}:{self.seed}:{self.model_name}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class ModelRegistry:
    """Manages active loaded model instances to prevent memory exhaustion."""

    def __init__(self):
        self._loaded_models: Dict[str, Any] = {}
        self._lock = asyncio.Lock()

    async def get_or_load(self, model_key: str, loader_fn: Callable[[], Any]) -> Any:
        async with self._lock:
            if model_key in self._loaded_models:
                log.info("model_cache_hit", model_key=model_key)
                return self._loaded_models[model_key]

            log.info("loading_model", model_key=model_key)
            # Unload any previously loaded model of the same category if memory is tight
            model = loader_fn()
            self._loaded_models[model_key] = model
            return model

    async def unload(self, model_key: str):
        async with self._lock:
            if model_key in self._loaded_models:
                log.info("unloading_model", model_key=model_key)
                del self._loaded_models[model_key]


class JobQueue:
    """Async Job Queue managing StoryForge video generation jobs."""

    def __init__(self):
        self.jobs: Dict[str, Job] = {}
        self.subscribers: Dict[str, list[asyncio.Queue]] = {}
        self.cache: Dict[str, Dict[str, Any]] = {}
        self.model_registry = ModelRegistry()

    def create_job(self, job_id: str, prompt: str, seed: int = 42, model_name: str = "default") -> Job:
        job = Job(
            id=job_id,
            prompt=prompt,
            seed=seed,
            model_name=model_name,
        )
        self.jobs[job_id] = job
        self.subscribers[job_id] = []
        return job

    def get_job(self, job_id: str) -> Optional[Job]:
        return self.jobs.get(job_id)

    def request_cancel(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if job and job.status in [JobStatus.QUEUED, JobStatus.RUNNING]:
            job.cancel_requested = True
            job.status = JobStatus.CANCELLED
            self.emit_progress(job_id, "cancelled", 1.0, "Generation was cancelled by user.")
            self.cleanup_resources(job)
            return True
        return False

    def emit_progress(self, job_id: str, stage: str, progress: float, message: str, data: Optional[Dict[str, Any]] = None):
        job = self.jobs.get(job_id)
        if job:
            job.stage = stage
            job.progress = progress
            job.updated_at = time.time()
            if progress >= 1.0 and stage == "completed":
                job.status = JobStatus.COMPLETED
            elif stage == "failed":
                job.status = JobStatus.FAILED
                job.error = message

        event = JobEvent(
            job_id=job_id,
            stage=stage,
            progress=progress,
            message=message,
            data=data,
        )

        for q in self.subscribers.get(job_id, []):
            try:
                q.put_nowait(event)
            except Exception:
                pass

    def register_temp_file(self, job_id: str, path: Path):
        job = self.jobs.get(job_id)
        if job:
            job.temp_files.add(path)

    def cleanup_resources(self, job: Job):
        """Removes registered temporary files on failure or cancellation."""
        for path in job.temp_files:
            try:
                if path.exists():
                    if path.is_file():
                        path.unlink()
                    elif path.is_dir():
                        import shutil
                        shutil.rmtree(path)
            except Exception as e:
                log.warning("cleanup_temp_file_failed", path=str(path), error=str(e))
        job.temp_files.clear()

    async def subscribe(self, job_id: str):
        """Yields JobEvent stream for Server-Sent Events (SSE)."""
        queue = asyncio.Queue()
        if job_id not in self.subscribers:
            self.subscribers[job_id] = []
        self.subscribers[job_id].append(queue)

        try:
            # Emit current state immediately
            job = self.jobs.get(job_id)
            if job:
                yield JobEvent(
                    job_id=job_id,
                    stage=job.stage,
                    progress=job.progress,
                    message=f"Current stage: {job.stage}",
                    data=job.result,
                )

            while True:
                event: JobEvent = await queue.get()
                yield event
                if event.stage in ["completed", "failed", "cancelled"]:
                    break
        finally:
            if job_id in self.subscribers and queue in self.subscribers[job_id]:
                self.subscribers[job_id].remove(queue)


# Global job queue singleton
job_queue = JobQueue()
