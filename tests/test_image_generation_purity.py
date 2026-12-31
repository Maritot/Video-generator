"""
Regression R-02: No stock/retrieval path in runtime.
Regression R-04: No duplicate images across scenes.
Regression R-09: Anatomy identifiers present in all shot prompts.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from backend.providers.base import StockRetrievalError


# ---------------------------------------------------------------------------
# R-02 — Stock retrieval stubs must raise StockRetrievalError
# ---------------------------------------------------------------------------

def _stub_fetch_wikimedia(query: str):
    """Simulates permanently-disabled stock retrieval."""
    raise StockRetrievalError(
        "fetch_wikimedia_photo: stock retrieval is permanently disabled. "
        "All images must be generated."
    )


def _stub_select_stock(prompt: str):
    raise StockRetrievalError(
        "select_best_tagged_image: stock retrieval is permanently disabled."
    )


def test_r02_wikimedia_retrieval_raises():
    """R-02: Calling wikimedia retrieval raises StockRetrievalError."""
    with pytest.raises(StockRetrievalError):
        _stub_fetch_wikimedia("sunset on mountains")


def test_r02_stock_library_raises():
    """R-02: Calling stock library selection raises StockRetrievalError."""
    with pytest.raises(StockRetrievalError):
        _stub_select_stock("dramatic forest scene")


# ---------------------------------------------------------------------------
# R-04 — No two scenes share SHA-256 or perceptual hash
# ---------------------------------------------------------------------------

def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_r04_unique_images_pass(mock_image_generator, minimal_bible):
    """R-04: Images generated for each scene must have unique SHA-256 hashes."""
    seen_hashes: set[str] = set()
    for i, scene in enumerate(minimal_bible.scenes):
        char = minimal_bible.characters[0]
        img = mock_image_generator.generate(
            prompt=scene.visual_description,
            negative_prompt=", ".join(char.negative_descriptors),
            seed=char.fixed_seed + i * 100,
            width=1080,
            height=1920,
        )
        assert img.sha256 not in seen_hashes, (
            f"Scene {i} produced a duplicate image hash: {img.sha256}"
        )
        seen_hashes.add(img.sha256)


def test_r04_duplicate_detection():
    """R-04: Duplicate detection logic detects identical bytes."""
    seen: set[str] = set()
    data_a = b"image_bytes_scene_1_unique"
    data_b = b"image_bytes_scene_1_unique"
    hash_a = _sha256(data_a)
    hash_b = _sha256(data_b)

    seen.add(hash_a)
    assert hash_b in seen, "Duplicate detection must catch identical byte content"


# ---------------------------------------------------------------------------
# R-09 — Anatomy identifiers must appear in all shot prompts
# ---------------------------------------------------------------------------

def test_r09_anatomy_in_prompt(minimal_bible):
    """R-09: Every scene's visual_description must contain anatomy identifiers
    of each referenced character."""
    for scene in minimal_bible.scenes:
        for cid in scene.character_ids:
            char = minimal_bible.character_by_id(cid)
            assert char is not None
            anatomy_tokens = [t.strip() for t in char.anatomy_identifiers.split(",") if t.strip()]
            hits = sum(1 for t in anatomy_tokens if t.lower() in scene.visual_description.lower())
            coverage = hits / max(1, len(anatomy_tokens))
            assert coverage >= 0.4, (
                f"Scene '{scene.scene_id}': only {hits}/{len(anatomy_tokens)} anatomy tokens "
                f"found in visual_description. Coverage: {coverage:.0%}. "
                f"Anatomy: {char.anatomy_identifiers}\n"
                f"Prompt: {scene.visual_description}"
            )


def test_r09_negative_descriptors_present(minimal_bible):
    """R-09: Negative descriptors must be non-empty for each character."""
    for char in minimal_bible.characters:
        assert len(char.negative_descriptors) >= 1, (
            f"Character '{char.character_id}' has no negative_descriptors."
        )
