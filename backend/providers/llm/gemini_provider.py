"""
StoryForge — Gemini LLM Provider (Free Tier)
Connects to Google AI Studio Gemini API (Gemini 2.5 Flash / 1.5 Flash).
Features:
  - Strict free-tier text generation only (no image/video API assumptions)
  - Runtime rate-limiting awareness (15 RPM queue)
  - Exponential backoff on HTTP 429
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Optional
import httpx
import structlog

from backend.config import settings
from backend.providers.base import LLMProvider, GenerationError

log = structlog.get_logger(__name__)


class GeminiRateLimiter:
    """Sliding-window rate limiter enforcing free-tier 15 RPM limit."""

    def __init__(self, max_requests_per_minute: int = 15):
        self.max_rpm = max_requests_per_minute
        self.timestamps: list[float] = []
        self._lock = asyncio.Lock()

    async def acquire(self):
        async with self._lock:
            now = time.time()
            # Clean out timestamps older than 60s
            self.timestamps = [t for t in self.timestamps if now - t < 60.0]

            if len(self.timestamps) >= self.max_rpm:
                oldest = self.timestamps[0]
                sleep_duration = 60.0 - (now - oldest) + 0.5
                if sleep_duration > 0:
                    log.info("gemini_rate_limiter_waiting", wait_seconds=round(sleep_duration, 1))
                    await asyncio.sleep(sleep_duration)

            self.timestamps.append(time.time())


class GeminiLLMProvider(LLMProvider):
    """Google AI Studio Gemini Flash text provider."""

    def __init__(self, api_key: Optional[str] = None, model: str = "gemini-2.5-flash"):
        self.api_key = (api_key or settings.gemini_api_key).strip()
        self.model = model
        self.rate_limiter = GeminiRateLimiter(max_requests_per_minute=14)

    @property
    def provider_name(self) -> str:
        return f"Gemini ({self.model})"

    @property
    def is_available(self) -> bool:
        return bool(self.api_key)

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 8192,
    ) -> str:
        if not self.api_key:
            raise GenerationError("llm", "GEMINI_API_KEY is not configured.")

        # Respect the 15 RPM free tier ceiling
        await self.rate_limiter.acquire()

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"

        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": f"{system_prompt}\n\nTask:\n{user_prompt}"}]
                }
            ],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
                "responseMimeType": "application/json"
            }
        }

        # Bounded retry with exponential backoff on 429
        max_retries = 3
        backoff = 2.0

        async with httpx.AsyncClient(timeout=45.0) as client:
            for attempt in range(max_retries):
                try:
                    resp = await client.post(url, json=payload)

                    if resp.status_code == 200:
                        data = resp.json()
                        candidates = data.get("candidates", [])
                        if not candidates:
                            raise GenerationError("llm", "Gemini returned empty candidate list.")
                        parts = candidates[0].get("content", {}).get("parts", [])
                        if not parts:
                            raise GenerationError("llm", "Gemini returned no text content.")
                        return parts[0].get("text", "")

                    elif resp.status_code == 429:
                        log.warning("gemini_429_rate_limited", attempt=attempt+1, wait_sec=backoff)
                        if attempt == max_retries - 1:
                            raise GenerationError("llm", "Gemini free-tier rate limit exceeded after retries.")
                        await asyncio.sleep(backoff)
                        backoff *= 2.0

                    else:
                        raise GenerationError("llm", f"Gemini HTTP {resp.status_code}: {resp.text}")

                except httpx.RequestError as e:
                    log.warning("gemini_network_error", error=str(e), attempt=attempt+1)
                    if attempt == max_retries - 1:
                        raise GenerationError("llm", f"Gemini connection error: {e}")
                    await asyncio.sleep(backoff)
                    backoff *= 1.5

        raise GenerationError("llm", "Gemini generation failed.")
