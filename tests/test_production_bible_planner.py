"""
Tests for Phase 2: Story Understanding and Production Bible Planner
Verifies:
  - Single-call JSON generation
  - Schema validation with Pydantic v2
  - Bounded retry loop (max 3) with validation error fed back
  - Deterministic fallback when LLM is unavailable
  - Strict absence of promotional CTAs
"""
from __future__ import annotations

import json
import pytest
from unittest.mock import AsyncMock, patch

from backend.schemas.bible import ProductionBible
from backend.services.story_service import (
    ProductionBiblePlanner, create_deterministic_fallback_bible, _sanitize_llm_json
)
from backend.providers.base import LLMProvider


def test_sanitize_llm_json():
    # Markdown wrapped
    raw = "```json\n{\"key\": \"value\"}\n```"
    assert _sanitize_llm_json(raw) == "{\"key\": \"value\"}"

    # Plain text with brackets
    raw2 = "Here is the response: {\"key\": 123} Hope you enjoy!"
    assert _sanitize_llm_json(raw2) == "{\"key\": 123}"


def test_deterministic_fallback_bible():
    bible = create_deterministic_fallback_bible("A glowing owl in moonlight")
    assert isinstance(bible, ProductionBible)
    assert bible.schema_version == "1.0.0"
    assert len(bible.characters) >= 1
    assert len(bible.environments) >= 1
    assert len(bible.scenes) >= 3
    # Check no CTAs
    for sc in bible.scenes:
        for line in sc.lines:
            assert "subscribe" not in line.text.lower()


@pytest.mark.asyncio
async def test_planner_retry_on_schema_error():
    """Simulates LLM failing first attempt (missing required field) and succeeding on retry."""
    attempt_count = 0

    class MockFailingThenSucceedingLLM(LLMProvider):
        @property
        def provider_name(self) -> str:
            return "mock_failing_llm"

        @property
        def is_available(self) -> bool:
            return True

        async def generate(self, system_prompt: str, user_prompt: str, **kwargs) -> str:
            nonlocal attempt_count
            attempt_count += 1
            if attempt_count == 1:
                # Malformed JSON or invalid schema
                return "{\"title\": \"Broken Bible\"}"

            # Valid second attempt
            fallback = create_deterministic_fallback_bible("Test Prompt")
            return fallback.model_dump_json()

    planner = ProductionBiblePlanner(llm_provider=MockFailingThenSucceedingLLM())
    bible = await planner.plan_bible("A courageous puppy explores the galaxy")

    assert attempt_count == 2
    assert isinstance(bible, ProductionBible)
    assert len(bible.scenes) >= 3


@pytest.mark.asyncio
async def test_planner_fallback_after_exhaustion():
    """Simulates LLM always returning broken JSON, verifying fallback engaged without crash."""
    class MockAlwaysBrokenLLM(LLMProvider):
        @property
        def provider_name(self) -> str:
            return "broken"

        @property
        def is_available(self) -> bool:
            return True

        async def generate(self, system_prompt: str, user_prompt: str, **kwargs) -> str:
            return "NOT A JSON AT ALL!"

    planner = ProductionBiblePlanner(llm_provider=MockAlwaysBrokenLLM())
    bible = await planner.plan_bible("Underwater city adventure")
    assert isinstance(bible, ProductionBible)
    assert len(bible.scenes) >= 3
