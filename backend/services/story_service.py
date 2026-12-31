"""
StoryForge — Story Understanding & Production Bible Planner
An LLM first understands the prompt, then emits ONE validated, versioned JSON Production Bible.
On schema failure, retries with the validation error fed back (max 3).
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional
import structlog
from pydantic import ValidationError

from backend.config import settings
from backend.schemas.bible import (
    ProductionBible, BriefModel, CharacterBibleItem,
    EnvironmentBibleItem, StoryOutlineModel, SceneScriptItem,
    DialogueLine, SFXCue,
)
from backend.providers.base import LLMProvider, PlannerError
from backend.providers.llm.gemini_provider import GeminiLLMProvider
from backend.providers.llm.ollama_provider import OllamaLLMProvider

log = structlog.get_logger(__name__)

SYSTEM_PROMPT = """You are a Senior Story Architect and AI Video Production Director for StoryForge.
Your job is to understand the user's prompt and transform it into ONE comprehensive, machine-validated, versioned JSON "Production Bible" (v1.0.0).

STRICT RULES:
1. Output MUST be ONLY valid JSON matching the exact schema below. Do not wrap in markdown or backticks if possible, or use standard ```json.
2. NO unsolicited calls to action (subscribe, like, bell, follow, link in bio) in any line.
3. Every scene MUST reference character_ids and env_id that exist in your Character Bible and Environment Bible.
4. Each character MUST have explicit anatomy_identifiers (fur/skin color, eye shape, ear type, body scale, tail) and negative_descriptors.
5. In each scene:
   - Provide emotion_tag ('wonder', 'curiosity', 'determination', 'triumph', 'relief', 'joy', 'suspense', 'fear', 'calm') and emotion_intensity (0.0 to 1.0).
   - In visual_description, incorporate the character's exact anatomy identifiers and the environment lighting/palette.
   - In motion_description, describe physical camera and character movement for Image-to-Video models.
6. Number of scenes: between 3 and 6 scenes for short vertical storytelling.

SCHEMA REQUIREMENT:
{
  "schema_version": "1.0.0",
  "title": "Title string",
  "premise": "Premise string (at least 10 chars)",
  "brief": {
    "genre": "fantasy",
    "audience": "General Audience",
    "tone": "hopeful",
    "language": "en",
    "duration_seconds": 30,
    "aspect_ratio": "9:16",
    "visual_style": "3d_pixar",
    "pacing": "storybook_engaging",
    "theme": "Theme string"
  },
  "characters": [
    {
      "character_id": "char-pip",
      "name": "Pip",
      "species_or_age": "tiny field mouse",
      "anatomy_identifiers": "amber-brown fur, large round ears, delicate pink nose, dark bead eyes, slender tail",
      "clothing": "snug knitted cobalt-blue leaf scarf",
      "colors": ["amber-brown", "cobalt blue", "cream"],
      "proportions": "palm-sized, rounded chubby cheeks",
      "voice_traits": "gentle, earnest, inquisitive",
      "negative_descriptors": ["no human hands", "no mushroom body", "no abstract blobs", "no extra ears"],
      "fixed_seed": 739210
    }
  ],
  "environments": [
    {
      "env_id": "env-forest-floor",
      "name": "Ancient Redwood Understory",
      "location": "Lush mossy forest floor beneath towering ferns",
      "lighting": "dappled golden-hour sunlight through towering canopy",
      "palette": ["emerald green", "moss amber", "golden light"],
      "time_of_day": "golden hour"
    }
  ],
  "story_outline": {
    "beginning": "Act I opening hook",
    "development": "Act II rising action",
    "climax": "Act III breakthrough or discovery",
    "ending": "Act IV resolution and emotional payoff"
  },
  "scenes": [
    {
      "scene_id": "scene-01",
      "scene_title": "Awakening",
      "character_ids": ["char-pip"],
      "env_id": "env-forest-floor",
      "lines": [
        {
          "speaker_id": "narrator",
          "text": "Deep in the quiet forest, tiny Pip discovered an ancient silver acorn.",
          "emotion_tag": "wonder",
          "emotion_intensity": 0.7
        }
      ],
      "visual_description": "Pixar 3D animated character, Pip, a tiny field mouse with amber-brown fur, large round ears, delicate pink nose, and dark bead eyes, wearing a snug knitted cobalt-blue leaf scarf, inspecting a glowing silver acorn on a lush mossy forest floor beneath towering ferns, dappled golden-hour sunlight, cinematic lighting, 8k",
      "camera_direction": "slow_push_in",
      "motion_description": "Camera slowly pushes in toward the tiny mouse as his whiskers twitch with curiosity.",
      "duration_seconds": 4.5,
      "transition": "cut",
      "sfx_cues": [{"sound_name": "whoosh_transition", "offset_seconds": 0.0, "volume": 0.5}],
      "music_mood": "adventure_gentle"
    }
  ],
  "global_negative_constraints": [
    "no promotional calls to action",
    "no subscribe or bell reminders",
    "no stock photo retrieval"
  ]
}
"""


def _sanitize_llm_json(raw: str) -> str:
    """Extracts JSON block from LLM response if wrapped in markdown."""
    text = raw.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if match:
        return match.group(1).strip()
    # Check if string starts with {
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        return text[start:end+1]
    return text


def create_deterministic_fallback_bible(prompt: str, visual_style: str = "3d_pixar") -> ProductionBible:
    """
    Offline/deterministic fallback Production Bible guaranteeing the studio
    never crashes even when LLM keys or network are unavailable.
    """
    clean_p = prompt.strip() or "A tiny brave explorer on an epic journey"
    title = clean_p[:40].title()

    char = CharacterBibleItem(
        character_id="char-hero",
        name="Pip",
        species_or_age="curious adventurous creature",
        anatomy_identifiers="soft amber fur, large expressive eyes, nimble paws, round ears",
        clothing="adventurer's snug teal vest",
        colors=["amber", "teal", "warm cream"],
        proportions="compact, endearing, expressive",
        voice_traits="warm, vibrant storybook narrator",
        negative_descriptors=["no human hands", "no extra limbs", "no mushroom body", "no abstract blobs"],
        fixed_seed=abs(hash(clean_p)) % 10_000_000,
    )

    env = EnvironmentBibleItem(
        env_id="env-realm",
        name="The Wonder Woods",
        location="Enchanted mossy forest filled with glowing lantern plants",
        lighting="warm golden hour rim light and soft cyan twilight glow",
        palette=["deep emerald", "warm gold", "cyan twilight"],
        time_of_day="sunset",
    )

    scenes = [
        SceneScriptItem(
            scene_id="scene-01",
            scene_title="The Discovery",
            character_ids=["char-hero"],
            env_id="env-realm",
            lines=[
                DialogueLine(
                    speaker_id="narrator",
                    text=f"Every great legend begins with a single curious step: {clean_p[:60]}.",
                    emotion_tag="wonder",
                    emotion_intensity=0.7,
                )
            ],
            visual_description=f"3D Pixar animated character Pip with soft amber fur, large expressive eyes, adventurer's snug teal vest, discovering a glowing trail in an enchanted mossy forest, warm golden hour rim light, 8k",
            camera_direction="slow_push_in",
            motion_description="Camera smoothly pushes in toward Pip looking forward with bright anticipation.",
            duration_seconds=5.0,
            transition="cut",
            sfx_cues=[SFXCue(sound_name="whoosh_transition", offset_seconds=0.1, volume=0.5)],
            music_mood="adventure_gentle",
        ),
        SceneScriptItem(
            scene_id="scene-02",
            scene_title="The Challenge",
            character_ids=["char-hero"],
            env_id="env-realm",
            lines=[
                DialogueLine(
                    speaker_id="narrator",
                    text="The path ahead was steep and shadowed, but courage outshined the darkest night.",
                    emotion_tag="determination",
                    emotion_intensity=0.8,
                )
            ],
            visual_description=f"3D Pixar animated character Pip with soft amber fur and large expressive eyes leaping across giant mossy roots toward a beacon of light, dynamic angle, dramatic rim light, 8k",
            camera_direction="pan_up",
            motion_description="Camera pans upward as Pip climbs bravely across the ancient root bridge.",
            duration_seconds=5.0,
            transition="crossfade",
            sfx_cues=[SFXCue(sound_name="heartbeat", offset_seconds=0.2, volume=0.4)],
            music_mood="adventure_gentle",
        ),
        SceneScriptItem(
            scene_id="scene-03",
            scene_title="The Summit",
            character_ids=["char-hero"],
            env_id="env-realm",
            lines=[
                DialogueLine(
                    speaker_id="narrator",
                    text="At the summit, the entire horizon glowed in victory, proving no dream is ever too vast.",
                    emotion_tag="triumph",
                    emotion_intensity=0.9,
                )
            ],
            visual_description=f"Wide panoramic hero shot, 3D Pixar animated character Pip standing triumphant on a sunlit cliff overlooking a golden valley of glowing lantern trees, radiant horizon, 8k",
            camera_direction="orbit_shot",
            motion_description="Camera smoothly orbits around the triumphant character overlooking the vast sunlit valley.",
            duration_seconds=5.5,
            transition="cut",
            sfx_cues=[SFXCue(sound_name="cinematic_boom", offset_seconds=0.5, volume=0.7)],
            music_mood="adventure_gentle",
        ),
    ]

    return ProductionBible(
        title=title,
        premise=f"A story of bravery and discovery based on: {clean_p}",
        brief=BriefModel(
            genre="adventure",
            tone="inspiring",
            theme="Courage turns the smallest explorer into a hero",
            visual_style=visual_style,
        ),
        characters=[char],
        environments=[env],
        story_outline=StoryOutlineModel(
            beginning=f"Pip sets out on the quest: {clean_p[:50]}",
            development="Pip navigates rising obstacles and unexpected beauty",
            climax="Pip conquers the challenge with resilience",
            ending="The journey reaches triumphant payoff",
        ),
        scenes=scenes,
    )


class ProductionBiblePlanner:
    """Plans and validates the Production Bible with bounded retries."""

    def __init__(self, llm_provider: Optional[LLMProvider] = None):
        if llm_provider:
            self.llm = llm_provider
        elif settings.gemini_api_key:
            self.llm = GeminiLLMProvider()
        else:
            self.llm = OllamaLLMProvider()

    async def plan_bible(
        self,
        prompt: str,
        niche: str = "Animation & Adventure",
        target_duration: int = 30,
        visual_style: str = "3d_pixar",
        tone: str = "Inspiring",
        max_retries: int = 3,
    ) -> ProductionBible:
        """
        Creates a validated Production Bible from prompt.
        Feeds back schema errors on retry (up to max_retries).
        """
        user_prompt = (
            f"Create a Production Bible for a short vertical video.\n"
            f"Concept / Prompt: {prompt}\n"
            f"Niche: {niche}\n"
            f"Target Duration: {target_duration} seconds\n"
            f"Visual Style: {visual_style}\n"
            f"Tone: {tone}\n"
        )

        validation_feedback = ""

        for attempt in range(max_retries):
            current_prompt = user_prompt
            if validation_feedback:
                current_prompt += f"\n\nPREVIOUS ATTEMPT FAILED WITH SCHEMA ERROR:\n{validation_feedback}\nFix these exact validation errors and return only the corrected valid JSON."

            try:
                if not self.llm.is_available:
                    log.info("llm_unavailable_using_deterministic_fallback")
                    return create_deterministic_fallback_bible(prompt, visual_style=visual_style)

                raw_response = await self.llm.generate(
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=current_prompt,
                    temperature=0.7,
                )

                clean_json_str = _sanitize_llm_json(raw_response)
                parsed_data = json.loads(clean_json_str)

                # Validate with Pydantic v2
                bible = ProductionBible.model_validate(parsed_data)
                log.info("production_bible_validated_successfully", title=bible.title, scenes_count=len(bible.scenes))
                return bible

            except (json.JSONDecodeError, ValidationError, ValueError) as err:
                validation_feedback = str(err)
                log.warning("production_bible_validation_retry", attempt=attempt+1, error=validation_feedback[:200])

            except Exception as e:
                log.warning("production_bible_planner_exception", error=str(e))
                break

        # If LLM retries exhausted or network failed, fallback gracefully
        log.warning("llm_retries_exhausted_fallback_engaged")
        return create_deterministic_fallback_bible(prompt, visual_style=visual_style)
