"""
StoryForge — Character Continuity & Reference Sheet Manager
Ensures cross-scene character identity preservation via:
  - Persistent Character Reference Sheets (front, side profile, action pose)
  - Fixed-seed anchoring
  - Strict anatomical and negative prompt injection
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Optional
import structlog

from backend.config import settings
from backend.schemas.bible import CharacterBibleItem, EnvironmentBibleItem, SceneScriptItem
from backend.providers.base import ImageGenerator, GeneratedImage

log = structlog.get_logger(__name__)


class ContinuityManager:
    """Maintains cross-scene visual and anatomical consistency."""

    def __init__(self, image_generator: Optional[ImageGenerator] = None):
        self.image_gen = image_generator

    def build_shot_prompt(
        self,
        scene: SceneScriptItem,
        characters: List[CharacterBibleItem],
        environment: Optional[EnvironmentBibleItem] = None,
        visual_style: str = "3d_pixar"
    ) -> str:
        """
        Synthesizes a rich, anchored diffusion prompt combining:
        1. Character anatomy identifiers & clothing
        2. World environment lighting & palette
        3. Shot action & camera framing
        """
        char_descriptions = []
        for cid in scene.character_ids:
            char = next((c for c in characters if c.character_id == cid), None)
            if char:
                desc = (
                    f"{char.name}, a {char.species_or_age} with {char.anatomy_identifiers}"
                )
                if char.clothing:
                    desc += f", wearing {char.clothing}"
                if char.colors:
                    desc += f", palette of {', '.join(char.colors)}"
                char_descriptions.append(desc)

        char_prompt_chunk = "; ".join(char_descriptions)

        env_chunk = ""
        if environment:
            env_chunk = f"in {environment.name} ({environment.location}), lit by {environment.lighting}"

        # Combine into master scene prompt
        prompt_parts = []
        if visual_style:
            prompt_parts.append(f"{visual_style} style")
        if char_prompt_chunk:
            prompt_parts.append(char_prompt_chunk)
        if scene.visual_description:
            prompt_parts.append(scene.visual_description)
        if env_chunk:
            prompt_parts.append(env_chunk)

        prompt_parts.append("cinematic composition, 8k, detailed textures")
        return ", ".join(p for p in prompt_parts if p)

    def generate_character_reference_sheet(
        self,
        character: CharacterBibleItem,
        output_dir: Optional[Path] = None,
    ) -> Dict[str, Path]:
        """
        Generates front view, side profile view, and action pose for a character.
        Saves anchor images into storage/references/{character_id}/.
        """
        target_dir = output_dir or (settings.references_dir / character.character_id)
        target_dir.mkdir(parents=True, exist_ok=True)

        poses = {
            "front": f"Character design turn-around sheet, front view, {character.name}, a {character.species_or_age}, {character.anatomy_identifiers}, wearing {character.clothing}, Pixar 3D animation style, neutral lighting, studio gray background, 8k",
            "side": f"Character design reference sheet, side profile view, {character.name}, a {character.species_or_age}, {character.anatomy_identifiers}, wearing {character.clothing}, Pixar 3D animation style, studio background, 8k",
            "action": f"Full body expressive action shot, {character.name}, a {character.species_or_age}, {character.anatomy_identifiers}, wearing {character.clothing}, leaping forward joyfully, Pixar 3D animation style, dramatic lighting, 8k",
        }

        reference_files: Dict[str, Path] = {}
        neg = ", ".join(character.negative_descriptors)

        for pose_name, prompt in poses.items():
            out_file = target_dir / f"{pose_name}.jpg"
            if not out_file.exists() and self.image_gen:
                try:
                    res = self.image_gen.generate(
                        prompt=prompt,
                        negative_prompt=neg,
                        seed=character.fixed_seed + len(pose_name),
                        width=1080,
                        height=1920,
                        output_path=out_file,
                    )
                    if res and res.path.exists() and res.path != out_file:
                        import shutil
                        shutil.copyfile(str(res.path), str(out_file))
                except Exception as e:
                    log.warning("reference_sheet_pose_gen_error", pose=pose_name, error=str(e))

            reference_files[pose_name] = out_file

        return reference_files
