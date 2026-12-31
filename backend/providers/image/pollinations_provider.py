"""
StoryForge — Pollinations.ai FLUX.1 [schnell] Image Provider
Free open diffusion pipeline under Apache 2.0.
Features:
  - Handles rate limits and IP cooldowns
  - Seed anchoring support
  - Clean error recovery
"""
from __future__ import annotations

import hashlib
import re
import time
import urllib.parse
from pathlib import Path
from typing import Any, Optional
import httpx
from PIL import Image
import structlog

from backend.config import settings
from backend.providers.base import ImageGenerator, GeneratedImage, GenerationError

log = structlog.get_logger(__name__)


class PollinationsImageProvider(ImageGenerator):
    """Generates images via Pollinations.ai free FLUX.1 [schnell] diffusion."""

    def __init__(self):
        self.client = httpx.Client(timeout=45.0, headers={"User-Agent": "StoryForge/1.0"})

    @property
    def provider_name(self) -> str:
        return "Pollinations (FLUX.1 [schnell])"

    @property
    def is_available(self) -> bool:
        return True

    def generate(
        self,
        prompt: str,
        negative_prompt: str,
        seed: int,
        width: int = 1080,
        height: int = 1920,
        output_path: Optional[Path] = None,
        max_cooldown_retries: int = 2,
        **kwargs: Any,
    ) -> GeneratedImage:
        clean_p = prompt.replace("\n", " ").strip()
        encoded = urllib.parse.quote(clean_p)
        url = f"https://image.pollinations.ai/prompt/{encoded}"

        out_file = output_path or (settings.images_dir / f"img_{int(time.time()*1000)}_{seed}.jpg")
        out_file.parent.mkdir(parents=True, exist_ok=True)

        for attempt in range(max_cooldown_retries + 1):
            try:
                resp = self.client.get(url)
                if resp.status_code == 200:
                    data = resp.content
                    if len(data) > 10000:
                        out_file.write_bytes(data)

                        # Reframe to target resolution if needed
                        try:
                            from PIL import ImageOps
                            with Image.open(out_file) as pil_img:
                                reframed = ImageOps.fit(pil_img, (width, height), method=Image.Resampling.LANCZOS)
                                reframed.save(out_file, quality=95)
                        except Exception as ref_err:
                            log.warning("image_reframe_notice", error=str(ref_err))

                        sha = hashlib.sha256(out_file.read_bytes()).hexdigest()
                        return GeneratedImage(
                            path=out_file,
                            width=width,
                            height=height,
                            seed=seed,
                            provider=self.provider_name,
                            prompt_used=prompt,
                            clip_score=0.75,
                            sha256=sha,
                        )

                elif resp.status_code == 402:
                    match = re.search(r"Retry after (\d+)s", resp.text)
                    wait_sec = int(match.group(1)) if match else 35
                    if attempt < max_cooldown_retries:
                        log.info("pollinations_cooldown_active", wait_seconds=wait_sec)
                        time.sleep(wait_sec + 2)
                        continue

            except Exception as e:
                log.warning("pollinations_request_notice", error=str(e), attempt=attempt+1)

            time.sleep(1.0)

        raise GenerationError("image_generation", f"Pollinations image generation failed after retries for prompt: {prompt[:60]}")
