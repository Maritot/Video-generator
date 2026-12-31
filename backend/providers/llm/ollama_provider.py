"""
StoryForge — Local Ollama LLM Provider (Free Local Fallback)
Connects to local Ollama server running Gemma-3, Llama 3, or Mistral.
"""
from __future__ import annotations

from typing import Any, Optional
import httpx
import structlog

from backend.config import settings
from backend.providers.base import LLMProvider, GenerationError

log = structlog.get_logger(__name__)


class OllamaLLMProvider(LLMProvider):
    """Local Ollama instance fallback."""

    def __init__(self, host: Optional[str] = None, model: Optional[str] = None):
        self.host = (host or settings.ollama_host).rstrip("/")
        self.model = model or settings.ollama_model

    @property
    def provider_name(self) -> str:
        return f"Ollama ({self.model})"

    @property
    def is_available(self) -> bool:
        # Check if ollama server is reachable
        try:
            r = httpx.get(f"{self.host}/api/tags", timeout=1.5)
            return r.status_code == 200
        except Exception:
            return False

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 8192,
    ) -> str:
        url = f"{self.host}/api/generate"
        payload = {
            "model": self.model,
            "system": system_prompt,
            "prompt": user_prompt,
            "format": "json",
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens
            }
        }

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(url, json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    return data.get("response", "")
                raise GenerationError("llm", f"Ollama HTTP {resp.status_code}: {resp.text}")
        except Exception as e:
            raise GenerationError("llm", f"Ollama generation failed: {e}")
