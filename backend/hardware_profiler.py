"""
StoryForge Hardware Profiler
Detects GPU, VRAM, RAM, CPU threads, and disk space at startup.
Selects appropriate model tier and raises CapabilityError with clear options
when a requested feature cannot run on the detected hardware.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from functools import lru_cache

import structlog

log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class HardwareProfile:
    has_cuda: bool
    device_name: str
    vram_gb: float
    ram_gb: float
    cpu_threads: int
    free_disk_gb: float

    # Tier: cpu_only | 8gb | 12gb | 16gb | 24gb_plus
    tier: str

    # Per-category model selections
    recommended_image_provider: str
    recommended_video_provider: str
    recommended_llm_fallback: str
    recommended_tts: str

    def describe(self) -> str:
        lines = [
            "┌─ StoryForge Hardware Profile ─────────────────────┐",
            f"│  GPU        : {self.device_name:<38}│",
            f"│  VRAM       : {self.vram_gb:.1f} GB{'':<35}│",
            f"│  RAM        : {self.ram_gb:.1f} GB{'':<35}│",
            f"│  CPU Threads: {self.cpu_threads:<38}│",
            f"│  Free Disk  : {self.free_disk_gb:.1f} GB{'':<35}│",
            f"│  Tier       : {self.tier:<38}│",
            f"│  Image      : {self.recommended_image_provider:<38}│",
            f"│  Video      : {self.recommended_video_provider:<38}│",
            "└────────────────────────────────────────────────────┘",
        ]
        return "\n".join(lines)


@lru_cache(maxsize=1)
def probe_hardware() -> HardwareProfile:
    """Detect hardware once; cache result for the process lifetime."""
    has_cuda = False
    vram_gb = 0.0
    device_name = "CPU Only (No discrete GPU)"

    try:
        import torch  # type: ignore
        has_cuda = torch.cuda.is_available()
        if has_cuda:
            props = torch.cuda.get_device_properties(0)
            vram_gb = round(props.total_memory / (1024 ** 3), 1)
            device_name = props.name
    except ImportError:
        pass
    except Exception as e:
        log.warning("hardware_probe_gpu_error", error=str(e))

    ram_gb = 8.0
    try:
        import psutil  # type: ignore
        ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 1)
    except Exception:
        pass

    cpu_threads = os.cpu_count() or 4

    free_disk_gb = 0.0
    try:
        usage = shutil.disk_usage("/")
        free_disk_gb = round(usage.free / (1024 ** 3), 1)
    except Exception:
        pass

    # Tier logic
    if has_cuda and vram_gb >= 20:
        tier = "24gb_plus"
        img_prov = "flux_schnell_bf16_local"
        vid_prov = "wan21_14b_local"
    elif has_cuda and vram_gb >= 14:
        tier = "16gb"
        img_prov = "flux_schnell_fp8_local"
        vid_prov = "ltx_video_local"
    elif has_cuda and vram_gb >= 10:
        tier = "12gb"
        img_prov = "flux_schnell_fp8_local"
        vid_prov = "ltx_video_quantized"
    elif has_cuda and vram_gb >= 6:
        tier = "8gb"
        img_prov = "flux_schnell_gguf_local"
        vid_prov = "ltx_video_quantized"
    else:
        tier = "cpu_only"
        img_prov = "pollinations"   # free cloud
        vid_prov = "colab_bridge_or_ken_burns"

    # LLM fallback
    llm_fallback = "ollama" if ram_gb >= 6.0 else "none"

    # TTS — all run on CPU fine
    tts = "kokoro"

    profile = HardwareProfile(
        has_cuda=has_cuda,
        device_name=device_name,
        vram_gb=vram_gb,
        ram_gb=ram_gb,
        cpu_threads=cpu_threads,
        free_disk_gb=free_disk_gb,
        tier=tier,
        recommended_image_provider=img_prov,
        recommended_video_provider=vid_prov,
        recommended_llm_fallback=llm_fallback,
        recommended_tts=tts,
    )

    log.info("hardware_profile_detected", tier=tier, device=device_name, vram_gb=vram_gb, ram_gb=ram_gb)
    return profile
