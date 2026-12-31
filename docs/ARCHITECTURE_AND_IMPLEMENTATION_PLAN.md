# StoryForge — Architecture & Implementation Plan
## Generative, Free-Model AI Video Studio

**Version:** 3.0.0 (StoryForge)
**Date:** 2026-10-28
**Status:** Phase 0 — Approved for Implementation
**Supersedes:** ShortsAI Studio v2.0.0

---

## Table of Contents

1. [Executive Context & Baseline Audit](#1-executive-context--baseline-audit)
2. [Target Architecture & Data Flow](#2-target-architecture--data-flow)
3. [Model Selection Matrix (Verified)](#3-model-selection-matrix-verified)
4. [Hardware Detection & Tiering Strategy](#4-hardware-detection--tiering-strategy)
5. [Staged Implementation Plan](#5-staged-implementation-plan)
6. [Fine-Tuning Plan (Phase 9)](#6-fine-tuning-plan-phase-9)
7. [Test & QA Strategy — Appendix A Regression Suite](#7-test--qa-strategy--appendix-a-regression-suite)
8. [Risks, Free-Tier Limits & Known Limitations](#8-risks-free-tier-limits--known-limitations)
9. [Repo Layout](#9-repo-layout)

---

## 1. Executive Context & Baseline Audit

### 1.1 What Exists Today

The current workspace contains **ShortsAI Studio v2.0.0** — a functional short-video production platform. A full source audit was conducted on 2026-10-28. Key findings:

| Component | File | Current State | StoryForge Action |
|---|---|---|---|
| FastAPI backend | `backend/main.py` | Functional, Python 3.13 | **KEEP** skeleton, add SSE progress, job queue |
| Production Bible schema | `backend/schemas/bible.py` | Pydantic v2, good base | **EXTEND** — add `brief`, `dataset_manifest` fields |
| Story planner | `backend/services/story_service.py` | Gemini call, no retry schema validation loop | **REPLACE** with bounded-retry planner |
| Image generator | `backend/services/image_service.py` | Pollinations HTTP endpoint (no local model) | **UPGRADE** — multi-provider ABC, CLIP/VLM gate |
| Motion provider | `backend/video_engine/motion_provider.py` | ABC + Colab bridge + Ken Burns | **UPGRADE** — add LTX-Video local provider |
| TTS | `backend/services/tts_service.py` | edge-tts only | **UPGRADE** — Kokoro primary, edge-tts labeled |
| QA gatekeeper | `backend/video_engine/qa_gatekeeper.py` | 7 checks, some shallow | **EXTEND** — perceptual hash, motion diff, LUFS |
| Audio pipeline | `backend/video_engine/audio_ducking.py` | Verified fixes in place | **KEEP** all verified fixes, add loudness gate |
| Subtitle engine | `backend/video_engine/captions.py` | ASS storyteller_clean | **KEEP** style, add forced-alignment timestamps |
| Stock retrieval | `image_service.py`, `video_provider.py` | Disabled with RuntimeError stubs | **HARDEN** — add test that calls must raise |
| Frontend | `frontend/` | React 19 + Tailwind v4 | **EXTEND** — StoryForge Studio UI |
| Dataset / training | absent | Not started | **NEW** — Phase 9 |

### 1.2 Host Hardware (Detected 2026-10-28)

| Parameter | Value | Engineering Implication |
|---|---|---|
| OS | Windows 11 Pro Build 26100 | Native FFmpeg, Python 3.13, PyTorch CPU |
| CPU Threads | 20 (detected) | Can run Kokoro TTS, faster-whisper tiny, ONNX SD |
| System RAM | 16.5 GB | Fits Ollama Gemma-3 4B/7B quantized as local LLM fallback |
| GPU | Intel UHD Graphics 770 (integrated) | **No CUDA.** `torch.cuda.is_available() == False` |
| VRAM | Shared ~2 GB (OS-allocated) | Cannot run any GPU diffusion model locally |
| FFmpeg | imageio-ffmpeg 7.1 | Full filtergraph, ASS burn, BT.709 |
| Python | 3.13.0 | Supports all target libraries |

> [!IMPORTANT]
> This host machine has **no discrete GPU**. Every local model path must use CPU-offload or ONNX. All heavy generative inference runs via the free Pollinations hosted endpoint (image), the Colab/Kaggle bridge (I2V), and Kokoro TTS on CPU. The architecture is explicitly designed for this constraint.

---

## 2. Target Architecture & Data Flow

### 2.1 Pipeline Overview

```
User Prompt + Style Settings
        │
        ▼
┌─────────────────────────────────┐
│  Stage 1: LLM Planner           │  ← Gemini Flash free tier (primary)
│  → Production Bible JSON        │  ← Ollama local (fallback, CPU)
│  Pydantic validation, 3 retries │
└────────────┬────────────────────┘
             │ ProductionBible v1.0
             ▼
┌────────────────────────────────────────────────────────┐
│  Stage 2A: Character Reference Sheet Generator         │
│  Per character: front / side / expression views        │
│  Provider: Pollinations FLUX.1 schnell (free)         │
│  Fallback: SDXL-Turbo ONNX (CPU)                      │
│  Output: anchored seed + descriptor tokens per char    │
└────────────┬───────────────────────────────────────────┘
             │ Reference images + char tokens
             ▼
┌────────────────────────────────────────────────────────┐
│  Stage 2B: Per-Scene Image Generator                   │
│  Prompt = char anchor + env bible + scene description  │
│  Vision QA gate: CLIP score + decodability + no-dup   │
│  Max 3 retries with new seed; fail scene on 3rd fail  │
└────────────┬───────────────────────────────────────────┘
             │ Scene images (1080×1920 JPEG)
             ▼
┌────────────────────────────────────────────────────────┐
│  Stage 3: Image-to-Video Motion (VideoGenerator ABC)   │
│  Tier 1: Colab/Kaggle T4 bridge → Wan 2.1 I2V 1.3B   │
│  Tier 2: LTX-Video (if ≥16 GB VRAM detected)         │
│  Tier 3: Ken Burns procedural (honest fallback)        │
│  Tag: motion_type = "generated_motion" | "ken_burns"   │
└────────────┬───────────────────────────────────────────┘
             │ Scene video clips (.mp4)
             ▼
┌────────────────────────────────────────────────────────┐
│  Stage 4: Emotion-Aware TTS + Procedural Sound        │
│  TTS: Kokoro-82M (Apache-2.0, CPU) — primary          │
│  Fallback: Parler-TTS mini / edge-tts (labeled)       │
│  Per-line emotion_tag + emotion_intensity from Bible   │
│  Multi-speaker: narrator voice ≠ character voices      │
│  Output: per-line 44.1 kHz PCM WAV                    │
│  Audio pipeline: asplit, amix normalize=0,            │
│    release=650ms, apad 1.2s, vocal EQ 3.2kHz         │
└────────────┬───────────────────────────────────────────┘
             │ Mixed AAC audio track
             ▼
┌────────────────────────────────────────────────────────┐
│  Stage 5: Forced Alignment & Subtitles                 │
│  faster-whisper tiny (MIT, CPU) → word timestamps      │
│  Clause-aware chunking → 1-2 lines, 260px margin      │
│  ASS: storyteller_clean, solid fill, heavy outline     │
│  Validate: text == spoken, no overlap, in-scene range  │
└────────────┬───────────────────────────────────────────┘
             │ Timed .ass subtitle file
             ▼
┌────────────────────────────────────────────────────────┐
│  Stage 6: Video Assembly (Speech-First Timeline)       │
│  Clip stitching with last-frame→next-shot transition   │
│  Subtitle burn via FFmpeg ASS filter                   │
│  Outro: audio extends 1.2s beyond last visual cut      │
└────────────┬───────────────────────────────────────────┘
             │ Raw assembled .mp4
             ▼
┌────────────────────────────────────────────────────────┐
│  Stage 7: Full QA Gate (14 mandatory checks)           │
│  Deterministic: SHA-256, perceptual hash, codec probe  │
│  Signal-based: frame-diff motion, LUFS loudness        │
│  Status → "completed" ONLY if all mandatory pass       │
└────────────┬───────────────────────────────────────────┘
             │
             ▼
        Final Export
   (storage/videos/ + QA report JSON)
```

### 2.2 Detailed Data Flow Diagram

```mermaid
flowchart TD
    UP["User Prompt + Settings"] --> LLM["Stage 1: LLM Planner\n(Gemini Flash Free / Ollama)"]

    subgraph PB["Production Bible (Pydantic v2, versioned)"]
        Brief["Brief: genre, tone, duration, aspect, language, style"]
        CharBible["Character Bible: id, anatomy, clothing, seed, voice"]
        EnvBible["Environment Bible: location, palette, lighting"]
        Outline["Story Outline: beginning→development→climax→ending"]
        Scenes["Scene List: lines+emotion_tag+camera+motion+sfx"]
    end
    LLM --> PB

    PB --> RefSheet["Stage 2A: Character Reference Sheet\nfront / side / expression per character"]
    RefSheet --> ImgQA{"CLIP + decodability\ngate"}
    ImgQA -->|retry ≤3| RefSheet
    ImgQA -->|approved| SceneImg["Stage 2B: Scene Image Generator\nanchored seed + char tokens + env"]
    SceneImg --> VisionGate{"Vision QA Gate\nCLIP score + hash + portrait check"}
    VisionGate -->|retry ≤3| SceneImg
    VisionGate -->|fail 3x| SceneError["❌ Scene Error\n(actionable message)"]
    VisionGate -->|pass| MotionStage["Stage 3: VideoGenerator I2V\nColab Bridge / LTX-Video / Ken Burns"]

    MotionStage --> MotionTag["Tag: generated_motion OR ken_burns_fallback"]

    PB --> TTS["Stage 4: Emotion TTS\n(Kokoro-82M / Parler / edge-tts)"]
    TTS --> AudioPipe["Audio Pipeline\nasplit + amix normalize=0\nrelease=650ms, apad 1.2s, EQ 3.2kHz"]

    AudioPipe --> Align["Stage 5: Forced Alignment\n(faster-whisper tiny)"]
    Align --> Subs["ASS Subtitles\nstoryteller_clean, 260px margin"]

    MotionTag --> Assemble["Stage 6: Assembly\nSpeech-First Timeline + Outro Hold"]
    AudioPipe --> Assemble
    Subs --> Assemble

    Assemble --> QAGate{"Stage 7: QA Gate\n14 mandatory checks"}
    QAGate -->|all pass| Export["✅ completed\nFinal MP4 + QA Report"]
    QAGate -->|any fail| RetryStage["Retry failing stage only\n(with retry limits)"]
    RetryStage --> QAGate
```

---

## 3. Model Selection Matrix (Verified)

All entries below were verified against public sources as of 2026-10-28. Commercial use columns reflect the model's own license, not third-party hosting terms.

### 3.1 LLM (Story Planning / Production Bible)

| Model | License | Commercial | VRAM / RAM | RPM Free | Fallback Tier | Notes |
|---|---|---|---|---|---|---|
| **Gemini 2.5 Flash** (primary) | Gemini API Free Terms | Yes (free tier) | Cloud — 0 local | ~15 RPM / 1500 RPD | ✅ Primary | Rate-limit queue + exponential backoff on HTTP 429 |
| **Gemini 1.5 Flash** | Gemini API Free Terms | Yes | Cloud — 0 local | ~15 RPM / 1500 RPD | ✅ Fallback 1 | Used if 2.5 Flash quota exhausted |
| **Ollama: Gemma-3 4B (Q4_K_M)** | Apache-2.0 / Gemma Terms | Yes (open weights) | CPU, ~4 GB RAM | Unlimited local | ✅ Fallback 2 | Local. Requires Ollama installed. Slower but offline. |

> [!NOTE]
> Gemini image and video generation models are **not** on the free tier. This plan uses Gemini exclusively for text (LLM story planning). Image and video generation use separate free providers listed below.

### 3.2 Image Generation

| Model | License | Commercial | VRAM / RAM (local) | Speed | Consistency Tool | Role |
|---|---|---|---|---|---|---|
| **FLUX.1 [schnell]** via Pollinations.ai | Apache-2.0 (model); Pollinations free-tier (hosting) | Yes | 0 local (hosted) | ~8–15s/image | Seed anchoring | ✅ Primary (this host, no GPU) |
| **FLUX.1 [schnell] GGUF Q4** | Apache-2.0 | Yes | ~6–8 GB VRAM or CPU slow | ~90–300s CPU | Seed anchoring | ✅ Local fallback for 8 GB GPU hosts |
| **SDXL-Turbo (ONNX INT8)** | OpenRAIL-M (commercial permitted with attribution) | Yes | ~4 GB RAM CPU | ~120–180s CPU | Seed anchoring | ✅ CPU-only fallback (this host Tier 3) |
| **SD 3.5 Medium** | Stability AI Community License | Non-commercial by default unless paid | — | — | — | ❌ **Excluded** — non-commercial default; do not use |

> [!WARNING]
> Stable Diffusion 3.5's Community License restricts commercial use without a paid plan. It is excluded from this pipeline. FLUX.1 [schnell] (Apache-2.0) and SDXL-Turbo (OpenRAIL-M) are the approved image generation models.

**Character Consistency Approach (no IP-Adapter on this host):**
- Fixed seed per character (derived from `hash(character_id)`)
- Full anatomy descriptor tokens in every shot prompt
- Negative prompts with anatomical guards (e.g., "no mushroom body, no human hands")
- Phase 9 LoRA trained on character reference sheet images (offline fine-tuning)
- IP-Adapter / PuLID available as optional enhancement for hosts with ≥12 GB VRAM

### 3.3 Image-to-Video (I2V Motion)

| Model | License | Commercial | VRAM Required | Speed | I2V Support | Role |
|---|---|---|---|---|---|---|
| **Wan 2.1 I2V 1.3B** | Apache-2.0 | Yes | ~8 GB (Colab T4) | ~25–40s/clip | ✅ Native I2V | ✅ Primary via Colab/Kaggle bridge |
| **Wan 2.1 I2V 14B** | Apache-2.0 | Yes | ~22 GB FP8 (A100) | ~60–90s/clip | ✅ Native I2V | ✅ Colab Pro / Kaggle A100 |
| **LTX-Video 0.9.x** | Apache-2.0 | Yes (commercial ≤$1M rev) | ~12–16 GB | Fastest open model | ✅ Native I2V | ✅ Local for ≥16 GB VRAM hosts |
| **CogVideoX-5B-I2V** | CogVideoX License (open research) | Check specific version | ~12–15 GB | Moderate | ✅ Native I2V | ✅ Colab fallback if Wan unavailable |
| **HunyuanVideo** | Tencent Community License | ⚠️ **Geo-restricted** (excludes EU, UK, South Korea) | 60 GB native; 24 GB quantized | Slow | ✅ | ❌ **Excluded** — restrictive geo license |
| **Stable Video Diffusion 1.1** | SVD Research License | Non-commercial | ~12 GB | Moderate | ✅ | ❌ **Excluded** — non-commercial |
| **Ken Burns Procedural** | FFmpeg LGPL (built-in) | Yes | 0 VRAM | ~2–3s/clip | ❌ (2D only) | ✅ Honest fallback — always labeled |

> [!IMPORTANT]
> HunyuanVideo and Stable Video Diffusion are **excluded** due to license restrictions. Only Apache-2.0 or equivalent permissive models are used.

### 3.4 TTS (Voice Synthesis)

| Model | License | Commercial | Hardware | Emotion Control | Multi-Speaker | Role |
|---|---|---|---|---|---|---|
| **Kokoro-82M** | Apache-2.0 | Yes | CPU, ~100 MB RAM | Rate/pitch/style control | ✅ (voice profiles) | ✅ **Primary** |
| **Parler-TTS Mini** | Apache-2.0 | Yes | CPU, ~400 MB RAM | Natural language style prompt | ✅ | ✅ Fallback 1 |
| **Chatterbox TTS** | Apache-2.0 (check repo) | Yes (verify) | CPU / GPU | Emotion exaggeration, zero-shot clone | ✅ | ✅ Fallback 2 |
| **Piper TTS** | MIT | Yes | CPU, ~50 MB | Speed/pitch | ✅ (voice models) | ✅ Fallback 3 |
| **edge-tts** | Microsoft Service Terms (unofficial) | Labeled cloud | Cloud — 0 local | Limited | ✅ | ✅ Optional, labeled "Cloud TTS" |

### 3.5 Forced Alignment & Subtitles

| Model | License | Commercial | Hardware | Accuracy |
|---|---|---|---|---|
| **faster-whisper tiny** | MIT | Yes | CPU, ~75 MB RAM | Word-level, good for narration |
| **faster-whisper base** | MIT | Yes | CPU, ~140 MB RAM | Better, slower |
| **WhisperX** | MIT | Yes | CPU/GPU | Best word-level, requires GPU for full speed |

> Faster-whisper tiny is the default. Base activates on ≥8 GB RAM. WhisperX activates on ≥8 GB VRAM (Colab only).

### 3.6 Visual Validation (CLIP / VLM)

| Model | License | Commercial | Hardware | Use |
|---|---|---|---|---|
| **CLIP ViT-B/32** (OpenAI) | MIT | Yes | CPU, ~350 MB RAM | Image-prompt cosine similarity gate |
| **SigLIP** (Google) | Apache-2.0 | Yes | CPU, ~400 MB | Alternative CLIP scorer |
| **Florence-2 Base** | MIT | Yes | CPU, ~1.6 GB RAM | VLM caption for per-shot validation |

### 3.7 Music & SFX

| Approach | License | Notes |
|---|---|---|
| **Procedural synthesis** (`sfx_service.py`) | Self-generated (no license needed) | Existing synthesized SFX library (heartbeat, glitch, cinematic_boom, etc.) |
| **audiocraft MusicGen small** | MIT | Mood-conditioned music generation; 4 GB RAM CPU; optional |
| **Local CC0 audio files** | CC0 | Manifest-tracked; offline only |

---

## 4. Hardware Detection & Tiering Strategy

The hardware profiler runs at startup (`/api/system/hardware`) and selects tier-appropriate models. No model is silently swapped without logging.

```
┌─────────────────────────────────────────────────────────────┐
│ Startup: probe_hardware()                                   │
│   detect: CUDA, VRAM GB, RAM GB, CPU threads, disk free     │
│   result: HardwareProfile (dataclass, logged to console)    │
└──────────────────────┬──────────────────────────────────────┘
                       │
         ┌─────────────▼─────────────┐
         │  Tier Selection Matrix    │
         └───────────────────────────┘
```

| Tier | Condition | Image Provider | I2V Provider | TTS | LLM |
|---|---|---|---|---|---|
| **CPU-Only** | No CUDA (this host) | Pollinations FLUX.1 (cloud) | Ken Burns OR Colab bridge | Kokoro CPU | Gemini API |
| **8 GB VRAM** | CUDA, VRAM 6–10 GB | FLUX.1 GGUF Q4 local | LTX-Video (quantized) | Kokoro GPU | Gemini API |
| **12 GB VRAM** | CUDA, VRAM 10–14 GB | FLUX.1 FP8 local | LTX-Video full | Kokoro GPU | Gemini API / Ollama |
| **16 GB VRAM** | CUDA, VRAM 14–20 GB | FLUX.1 FP8 local | LTX-Video full + Wan 2.1 1.3B | Kokoro GPU | Gemini API / Ollama |
| **24 GB+ VRAM** | CUDA, VRAM ≥20 GB | FLUX.1 BF16 local | Wan 2.1 I2V 14B (FP8) | All providers | All |

### Colab/Kaggle Bridge (applies at any local tier)

When the user configures `COLAB_BRIDGE_URL` in `.env`, the bridge is pinged at startup. If healthy, it upgrades I2V to Wan 2.1 regardless of local VRAM. The notebook (`notebooks/colab_gpu_worker.ipynb`) is provided and pre-configured.

**Cannot run — explicit messages:**
- CPU-only + no bridge + user selects "Generated Motion": UI shows *"I2V requires a GPU. Options: (1) Set up free Colab bridge — see docs/COLAB_SETUP.md. (2) Switch to Cinematic Stills mode."*
- Insufficient RAM for Ollama: *"Local LLM requires 6 GB free RAM. Falling back to Gemini API."*

---

## 5. Staged Implementation Plan

Dependencies flow strictly top-to-bottom. Each stage has acceptance criteria that must pass before the next begins.

### Stage 0 — Plan (✅ This Document)
**Acceptance:** Plan reviewed; model licenses verified; hardware profiled; no application code written.

---

### Stage 1 — Project Foundation
**Files:** `backend/`, `backend/providers/`, `backend/schemas/`, `configs/`, `.env.example`, `pyproject.toml`

**Deliverables:**
- Full repo layout per spec (see §9)
- `pyproject.toml` with Python 3.11+ constraint, Pydantic v2, pydantic-settings, structured logging (`structlog`)
- Abstract provider interfaces (ABCs) for: `LLMProvider`, `ImageGenerator`, `VideoGenerator`, `TTSProvider`, `MusicSFXProvider`, `AlignerProvider`, `QAChecker`
- `pydantic-settings` `Settings` class loading all env vars from `.env`; secrets **never** hardcoded
- `.env.example` documenting every variable with safe defaults
- Job queue: `asyncio` queue with progress SSE events, cancellation tokens, per-job timeout, exponential retry (max 3), resource cleanup on cancel/failure
- `HardwareProfiler` dataclass; selects models, quantization, resolution, frame count; logs reasoning; raises clear `CapabilityError` with options when a model cannot run
- Model load/unload lifecycle: `ModelRegistry` holds one model per category at a time; LRU unload on VRAM pressure

**Acceptance Criteria:**
- `pytest tests/test_foundation.py` passes (provider interface contracts, settings loading, hardware profiler output schema)
- No secrets in source; `.env.example` contains all keys
- `HardwareProfiler` correctly detects CPU-only on this host and logs the exact tier

---

### Stage 2 — Story Understanding & Production Bible
**Files:** `backend/schemas/bible.py`, `backend/services/story_service.py`, `backend/providers/llm/`

**Deliverables:**
- Extend `ProductionBible` Pydantic v2 schema with:
  - `brief`: genre, audience, tone, language, duration, aspect_ratio, visual_style, pacing, theme
  - `character_bible`: id, name, species/age, anatomy_identifiers, clothing, colors, proportions, voice_traits, negative_descriptors, fixed_seed
  - `environment_bible`: location, lighting, palette, time_of_day
  - `story_outline`: beginning, development, climax, ending
  - Per-scene: character_ids, env_id, lines (speaker_id + text + emotion_tag + emotion_intensity), visual_description, camera_direction, motion_description, duration, transition, sfx_cues, music_mood, subtitle_text
  - `global_negative_constraints` list
  - `schema_version: str = "1.0.0"`
- `GeminiLLMProvider`: single-call JSON generation with system prompt; rate-limit queue (15 RPM bucket); HTTP 429 exponential backoff; logs RPM/RPD usage
- `OllamaLLMProvider`: local fallback; auto-sized model from `HardwareProfile`
- `ProductionBiblePlanner`: calls LLM, validates Pydantic, feeds `ValidationError` back on retry (max 3 attempts); raises `PlannerError` with the final validation error on 3rd failure
- `validate_bible_constraints()`: checks global_negative_constraints are not violated in any scene text

**Acceptance Criteria:**
- `pytest tests/test_production_bible_planner.py` passes
- Valid Bible generated end-to-end from a test prompt
- Retry logic triggers on injected malformed JSON and succeeds within 3 attempts
- Bible containing "subscribe" in any line fails `validate_bible_constraints`
- Schema version field present in every emitted Bible

---

### Stage 3 — Image Generation with Character Consistency
**Files:** `backend/services/image_service.py`, `backend/services/continuity_manager.py`, `backend/providers/image/`

**Deliverables:**
- `ImageGenerator` ABC: `generate(prompt, seed, width, height, negative_prompt, **kwargs) -> GeneratedImage`
- `PollinationsImageProvider`: free hosted FLUX.1 schnell endpoint; cooldown-aware retry (detect 402, parse `Retry after Ns`); no query-param seed (current API limitation documented)
- `SDXLTurboONNXProvider`: CPU ONNX runtime fallback; seed-reproducible
- `CharacterReferenceSheetGenerator`: for each character in Bible, generate front/side/expression views with fixed seed; store to `storage/references/{char_id}/`; return `ReferenceSheet` dataclass
- `ContinuityManager`: maintains `{char_id: ReferenceSheet}` across a project; builds enriched per-shot prompt from character tokens + env tokens + scene visual description
- `PerShotVisionValidator`: CLIP ViT-B/32 cosine similarity vs scene prompt (threshold configurable, default 0.20); decodability check; aspect ratio check (portrait required); SHA-256 + perceptual hash dedup
- Bounded retry: max 3 new seeds per shot; on 3rd failure → `SceneGenerationError(scene_id, last_error)` — **never substitutes a duplicate**
- Hard block: `audit_stock_retrieval_absence()` test verifies all retrieval stubs still raise `RuntimeError`

**Acceptance Criteria:**
- `pytest tests/test_image_generation_purity.py` passes (all 11 regression sub-tests)
- No two scenes in a 6-scene test share SHA-256 hash
- A scene whose 3 attempts all fail returns `SceneGenerationError`, not a duplicate image
- Stock retrieval stubs raise `RuntimeError` when called

---

### Stage 4 — Motion (Image-to-Video)
**Files:** `backend/video_engine/motion_provider.py`, `backend/providers/video/`, `notebooks/colab_gpu_worker.ipynb`

**Deliverables:**
- `VideoGenerator` ABC: `text_to_video()`, `image_to_video()`, `capabilities()`, `estimate_resources()`, `cancel()`
- `ColabBridgeVideoGenerator`: webhook client; health check with 3s timeout; base64 image upload; 180s clip timeout; validates returned bytes > 10 KB; tags `motion_type="generated_motion"`
- `LTXVideoProvider` (local, requires ≥12 GB VRAM): loads via `diffusers`; uses `HardwareProfiler` gate; unloads after job
- `KenBurnsMotionGenerator`: smooth easing (cubic `min/max` ramp, **no `sin()`**); tags `motion_type="ken_burns_fallback"`; never labeled as AI motion
- `CompositeVideoGenerator`: router selecting Colab bridge → LTX-Video → Ken Burns; logs each selection decision
- Colab notebook: self-contained; downloads Wan 2.1 1.3B, exposes `/health`, `/image_to_video`, `/text_to_video` via ngrok; instructions in `docs/COLAB_SETUP.md`
- Last-frame→next-shot conditioning: export last frame of each clip; pass as init image to next clip's I2V if provider supports it

**Acceptance Criteria:**
- `pytest tests/test_video_motion_provider.py` passes
- Ken Burns clips never contain `sin(` in their FFmpeg filter string (regression test reads the vf_string)
- Every clip's metadata has `motion_type` in `{"generated_motion", "ken_burns_fallback"}`
- `KenBurnsMotionGenerator` clips verified non-identical to input (frame-diff > 0 threshold)

---

### Stage 5 — Emotion-Aware Voice & Sound
**Files:** `backend/services/tts_service.py`, `backend/services/sfx_service.py`, `backend/providers/tts/`

**Deliverables:**
- `TTSProvider` ABC: `synthesize(text, speaker_id, emotion_tag, emotion_intensity, output_path) -> AudioInfo`
- `KokoroTTSProvider`: Apache-2.0; maps `emotion_tag` to Kokoro style tokens; `emotion_intensity` scales speed/energy; per-speaker voice profiles (narrator ≠ character)
- `ParlerTTSProvider`: Apache-2.0 fallback; emotion via natural-language prompt prefix
- `EdgeTTSProvider`: labeled `"cloud_tts: microsoft_edge"` in metadata; must be explicit opt-in
- Per-line 44.1 kHz PCM WAV output (never MP3 for concatenation)
- `build_final_audio_track()`:
  - Sample-accurate filter-graph concat of per-line WAVs
  - `asplit` for sidechain ducking
  - `amix` with `normalize=0` (explicit gain staging) — never default normalize
  - Compressor: `acompressor=threshold=0.025:ratio=4:release=650:makeup=1`
  - Vocal presence EQ: `equalizer=f=3200:width_type=o:width=2:g=3`
  - `apad=pad_dur=1.2` on voice chain; outro extends into final scene
  - LUFS normalization target: -16 LUFS (broadcast standard for short-form)
- `MusicSFXService`: scene mood → procedural soundtrack; SFX cues from Bible placed at exact millisecond offsets

**Acceptance Criteria:**
- `pytest tests/test_emotion_tts.py` passes
- Final narration is never attenuated by amix N-division (test with 2-track mix; verify voice level)
- No sentence-ending clipping (audio tail > 200ms silence after last word)
- All per-line WAV files are 44100 Hz PCM (not MP3)
- `edge-tts` provider metadata correctly labeled

---

### Stage 6 — Subtitles (Forced Alignment)
**Files:** `backend/video_engine/captions.py`, `backend/providers/alignment/`

**Deliverables:**
- `AlignerProvider` ABC: `align(audio_path, transcript_text) -> List[WordTimestamp]`
- `FasterWhisperAligner`: tiny model default; base on ≥8 GB RAM
- `TTSTimestampAligner`: fallback using TTS-internal timestamps when Whisper is unavailable
- Clause-aware chunking: split on punctuation + breath groups; target 1–2 lines, ≤42 chars/line; balanced lines
- ASS generation: `storyteller_clean` style — white solid fill (`\c&HFFFFFF&`), 5.5px black border, 3.5px drop shadow, natural casing, `MarginV=260`, no fade tags
- `validate_subtitles()`: checks text == spoken transcript; no caption overlaps; each caption within scene time range; empty text → error

**Acceptance Criteria:**
- `pytest tests/test_subtitles.py` passes
- Subtitle text matches spoken lines character-for-character (after normalization)
- Zero captions overlap in time
- All captions within their scene boundary ± 0.1s
- ASS file contains no `\fad(` fade tags
- `MarginV` = 260 in ASS styles section

---

### Stage 7 — Assembly & QA Gate
**Files:** `backend/video_engine/assembler.py`, `backend/video_engine/qa_gatekeeper.py`

**Deliverables:**

**Assembler:**
- Speech-first timeline: audio duration dictates scene clip lengths; clips looped/trimmed to match
- Final scene holds through outro (audio `apad` 1.2s visible as extended last frame)
- Crossfade/whoosh/cut transitions per Bible `transition` field
- Subtitle ASS burn: `subtitles=file.ass:force_style=...` in filtergraph
- Output: H.264 + AAC in MP4; BT.709 color space; 1080×1920 30fps

**QA Gatekeeper — 14 Mandatory Checks:**

| # | Check | Type | Mandatory | Failure → |
|---|---|---|---|---|
| 1 | No CTA / promo text in any scene line | Deterministic string match | ✅ | Reject |
| 2 | No stock/retrieval path invoked | Runtime audit + test | ✅ | Reject |
| 3 | Protagonist present in all required scenes | Character_id cross-ref | ✅ | Reject |
| 4 | No two scenes share SHA-256 OR perceptual hash | Hash comparison | ✅ | Reject |
| 5 | No sinusoidal camera shake (`sin(` absent from Ken Burns vf) | String search in metadata | ✅ | Reject |
| 6 | Subtitles: clause-aware, solid fill, safe margins, text == audio | ASS parse + align diff | ✅ | Reject |
| 7 | Narration not attenuated; final word not clipped; audio extends through outro | Signal analysis (amplitude tail) | ✅ | Reject |
| 8 | Status `completed` only if all mandatory checks pass | State machine gate | ✅ | Reject |
| 9 | Anatomy identifiers present in every shot prompt | Prompt string search | ✅ | Reject |
| 10 | `generated_motion` clips show measurable motion (frame-diff > threshold) | Frame analysis | ✅ | Reject |
| 11 | Dataset manifest row present for every training item (Phase 9) | Manifest schema check | ✅ (Phase 9) | Reject |
| 12 | Output codec H.264, container MP4, 30fps, 1080×1920 | ffprobe | ✅ | Reject |
| 13 | Audio loudness within [-20, -12] LUFS | LUFS measurement | ✅ | Reject |
| 14 | File decodable (ffprobe exit 0) | Process exit code | ✅ | Reject |

- Heuristic scores (CLIP, LUFS) are labeled as non-guarantees of human quality
- JSON QA report + human-readable summary emitted per project
- Retry: failing stage only, with per-stage retry limits; no infinite loops

**Acceptance Criteria:**
- `pytest tests/test_pipeline.py` full integration passes on a mock low-res config
- A project with a CTA in scene 2 never reaches `completed`
- Frame-diff test: a static duplicate clip fails check #10
- A project with sinusoidal shake in vf_string fails check #5

---

### Stage 8 — Frontend Studio
**Files:** `frontend/src/`

**Deliverables:**
- Prompt input + style controls (duration, aspect ratio, language, visual style, voice, subtitle toggle)
- Mode selector: **Cinematic Stills (Ken Burns)** vs **Generated Motion (AI I2V)**
- Hardware & model capability badge (reads `/api/system/hardware`)
- Production Bible storyboard view: per-scene cards with image thumbnail, motion clip preview, dialogue lines, subtitle text, emotion tags
- Per-scene regenerate actions: image only / motion only / dialogue only
- Character reference viewer: shows front/side/expression sheets per character
- Job progress: SSE-based live progress bar + stage label + cancel button
- Error display: stage-specific, actionable messages (not generic "something went wrong")
- Audio preview player + subtitle preview overlay
- Final playback (9:16 player with safe-zone overlay) + export button
- QA report modal: color-coded pass/fail per check
- Generation history list with status badges

**Acceptance Criteria:**
- `npm run build` exits 0
- No console errors at load
- Hardware badge correctly shows "CPU Only — Cinematic Stills mode" on this host
- SSE progress events arrive within 500ms of stage transition

---

### Stage 9 — Dataset Curation & Fine-Tuning

See §6 below for full plan.

---

### Stage 10 — Testing, Docs & Deployment
**Files:** `tests/`, `docs/`, `README.md`, `scripts/download_models.py`

**Deliverables:**
- Unit tests: every provider interface, schema validator, audio pipeline function
- Integration tests: full pipeline with mocked/tiny-model config (CI-safe)
- Hardware tests: labeled `@pytest.mark.requires_gpu`; skipped in CI unless flag set
- README: install steps, env-var reference, model download commands, hardware guide, troubleshooting, free-tier limits, architecture diagram, sample output + QA report
- `scripts/download_models.py`: downloads all approved models; verifies SHA checksums; respects license file
- `docs/COLAB_SETUP.md`: step-by-step Colab bridge setup
- `docs/HARDWARE_GUIDE.md`: per-tier capabilities and limitations

---

## 6. Fine-Tuning Plan (Phase 9)

> [!NOTE]
> Fine-tuning improves character consistency and species realism. **No model is trained from scratch.** All LoRAs are lightweight adaptations of pretrained open-weight models.

### 9A. Character LoRA (Image)

**Dataset construction:**
1. Generate 30–60 candidate images per character from the base model (FLUX.1 schnell) using the anchored descriptor + diverse pose/angle/lighting prompts
2. Filter by CLIP-I identity similarity (threshold 0.75) + manual review checklist
3. Keep 20–40 diverse approved images per character
4. Caption each with VLM (Florence-2 Base) + human review; add unique trigger token (e.g., `<pip_mouse>`)
5. Manifest entry per image: `{source: "self_generated", license: "apache-2.0", base_model: "flux-schnell", trigger_token, date, sha256}`

**Training:**
- Framework: `ai-toolkit` (preferred for FLUX LoRA) or `kohya_ss` (SDXL)
- Rank: 8–16; LR: 1e-4; Steps: 1000–2000; Save: `.safetensors`
- Colab/Kaggle notebook: `notebooks/character_lora_train.ipynb`
- Local script: `training/train_character_lora.py`; quantized / CPU-offload settings for 8 GB VRAM

**Evaluation:**
- Held-out 8-prompt test set per character
- Metrics: CLIP-I identity similarity (base vs LoRA), prompt adherence (CLIP text-image), human review sheet
- Report stored in `training/reports/{character_id}_lora_eval.json`
- Base vs LoRA comparison images stored in `training/reports/{character_id}_comparison/`

### 9B. Species/Domain Boost (Optional)

One-time **offline** script (`scripts/collect_species_dataset.py`):
- Fetches from iNaturalist (CC-licensed observations), Wikimedia Commons (CC-BY / CC0), Open Images (CC-BY)
- License filter: reject anything without explicit `CC0`, `CC-BY`, or `CC-BY-SA` tag
- De-duplication by perceptual hash
- Manifest row: `{source, license, author, url, date, sha256}` — **no item without a complete row is included**
- This script **never runs at inference time**; it is a one-time data collection tool

### 9C. Motion LoRA (Optional)

Triggered only if Wan 2.1 / LTX-Video animates a character species poorly.
- Source: self-generated clips + openly licensed CC0 clips
- Caption: motion description per clip
- Train small LoRA on chosen video model
- Evaluate with Phase 7 motion checks (frame-diff, pixel displacement)

### 9D. Model Registry

`models/registry.json`:
```json
{
  "models": [
    {
      "id": "flux-schnell-base",
      "type": "image",
      "version": "1.0",
      "license": "apache-2.0",
      "source": "https://huggingface.co/black-forest-labs/FLUX.1-schnell",
      "commercial_use": true,
      "loras": []
    },
    {
      "id": "char-pip-lora",
      "type": "image_lora",
      "base_model": "flux-schnell-base",
      "character_id": "char-pip",
      "version": "1.0.0",
      "license": "apache-2.0",
      "training_config": "training/configs/pip_lora.yaml",
      "dataset_manifest_hash": "<sha256 of manifest>",
      "eval_scores": {"clip_i": 0.82, "prompt_adherence": 0.79}
    }
  ]
}
```

The Production Bible references LoRAs by `character_id`. The `ImageGenerator` loads the matching LoRA if present.

---

## 7. Test & QA Strategy — Appendix A Regression Suite

### 7.1 Test Categories

| Category | Run in CI | Requires GPU | Timeout |
|---|---|---|---|
| Unit (schemas, providers, audio) | ✅ | No | 30s |
| Integration (full pipeline, mocked models) | ✅ | No | 120s |
| Hardware (real model inference) | Labeled skip | Yes | 600s |
| Regression (Appendix A, 11 invariants) | ✅ | No (mocked) | 60s |

### 7.2 Appendix A — 11 Permanent Regression Tests

These 11 tests **must pass on every commit**. They use mocked/tiny-model configurations and never require a real GPU.

| ID | Invariant | Test File | What It Verifies |
|---|---|---|---|
| R-01 | No CTA/subscribe/self-help in fiction output | `test_narrative_drift_regression.py` | Scene lines from a test Bible containing "subscribe" fail `validate_bible_constraints` |
| R-02 | No stock/retrieval path in runtime | `test_image_generation_purity.py` | `fetch_wikimedia_photo()` and `select_best_tagged_image()` raise `RuntimeError`; no `urllib.request` call to Pexels/Wikimedia/Unsplash domains reaches the network in any code path |
| R-03 | Protagonist in all required scenes | `test_production_architecture.py` | A 6-scene Bible missing char_id from scene 3 fails QA check #3 |
| R-04 | No identical image bytes or perceptual hash across scenes | `test_image_generation_purity.py` | Duplicate image file raises `SceneGenerationError`; QA fails |
| R-05 | No sinusoidal camera shake | `test_video_motion_provider.py` | Ken Burns vf_string inspected; `sin(` absent; test fails if `sin(` appears |
| R-06 | Subtitles: clause-aware, solid fill, safe margins, text == audio | `test_pipeline.py` | ASS file parsed; `MarginV=260`; `\c&HFFFFFF&`; no `\fad`; text diff == 0 |
| R-07 | Narration not attenuated; final word not clipped; outro extends | `test_emotion_tts.py` | amix with normalize=0 verified in FFmpeg args; audio tail > 200ms after last word; `apad` present in args |
| R-08 | `completed` status requires QA pass | `test_production_architecture.py` | Project with a failing QA check never transitions to `completed` state |
| R-09 | Anatomy identifiers in all character scene prompts | `test_image_generation_purity.py` | `ContinuityManager.build_shot_prompt()` includes `anatomy_identifiers` string; negative prompts include `negative_descriptors` |
| R-10 | `generated_motion` clips show measurable motion | `test_video_motion_provider.py` | Frame-diff between frame 0 and frame N of a generated clip is > pixel threshold; a static duplicate clip fails this check |
| R-11 | Dataset manifest completeness | `test_production_architecture.py` | Every item in `models/registry.json` loras list has `dataset_manifest_hash`; manifest file exists and each row has `{source, license, author, url, date, sha256}` |

### 7.3 CI Configuration

```yaml
# .github/workflows/ci.yml (excerpt)
test:
  runs-on: ubuntu-latest
  steps:
    - uses: actions/setup-python@v5
      with: {python-version: "3.11"}
    - run: pip install -e ".[test]"
    - run: pytest tests/ -m "not requires_gpu" --timeout=120 -v
```

No real model weights are downloaded in CI. Providers are mocked via `conftest.py` fixtures returning minimal valid outputs.

---

## 8. Risks, Free-Tier Limits & Known Limitations

### 8.1 Free-Tier Limits

| Service | Limit | Mitigation |
|---|---|---|
| Gemini API free tier | ~15 RPM, ~1500 RPD (varies by model/region) | Rate-limit queue; exponential backoff; Ollama fallback |
| Pollinations.ai image | Shared pool; 402 "Retry after Ns" on saturation | Cooldown-aware retry loop; SDXL-Turbo CPU fallback |
| Colab free T4 | ~4h/session; disconnects; limited concurrent notebooks | Document session limits; Kaggle as alternative; Ken Burns fallback |
| Colab Pro / Kaggle GPU | Limited GPU hours per month | Documented; warn user when budget low |

### 8.2 Known Limitations

| Limitation | Impact | Mitigation |
|---|---|---|
| No discrete GPU on this host | Cannot run local diffusion or I2V | Pollinations (image) + Colab bridge (I2V); documented clearly |
| No IP-Adapter/PuLID locally | Character consistency is seed-based only | Phase 9 LoRA; improve via fine-tuning |
| Pollinations seed parameter | Current endpoint ignores seed param | Fixed descriptor tokens + retry are primary consistency mechanism |
| Kokoro multi-lingual coverage | Limited to English + a few European languages | Parler-TTS / edge-tts for other languages |
| faster-whisper word timestamps | ±50–150ms accuracy on fast speech | Acceptable for short-form; base model if RAM allows |
| CLIP validation threshold | CLIP ViT-B/32 scores are noisy; 0.20 may be too loose | Make threshold configurable; log all scores; human review in frontend |
| Colab bridge latency | Each I2V call: 25–90s depending on GPU | Progress events; user can cancel; Ken Burns shown while waiting |

### 8.3 Risk Register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Pollinations.ai changes API | Medium | High | SDXL-Turbo ONNX CPU fallback; abstract provider |
| Gemini free tier deprecation | Low | High | Ollama local LLM fallback |
| Wan 2.1 license change | Low | Medium | CogVideoX-5B fallback; provider is swappable |
| Colab disconnects mid-generation | High | Medium | Retry mechanism; Ken Burns fallback on timeout |
| RAM exhaustion on 16 GB host | Medium | Medium | HardwareProfiler gates; model unload after job |
| Character drift across scenes | High | Medium | Phase 9 LoRA; seed anchoring; negative prompts |

---

## 9. Repo Layout

```
storyforge/                          (project root = "Video generator")
├── backend/
│   ├── main.py                      # FastAPI app + SSE job queue
│   ├── config.py                    # pydantic-settings Settings
│   ├── database.py                  # SQLite project store
│   ├── providers/
│   │   ├── base.py                  # ABCs: LLMProvider, ImageGenerator, etc.
│   │   ├── llm/
│   │   │   ├── gemini_provider.py
│   │   │   └── ollama_provider.py
│   │   ├── image/
│   │   │   ├── pollinations_provider.py
│   │   │   └── sdxl_turbo_provider.py
│   │   ├── video/
│   │   │   ├── colab_bridge_provider.py
│   │   │   ├── ltx_video_provider.py
│   │   │   └── ken_burns_provider.py
│   │   ├── tts/
│   │   │   ├── kokoro_provider.py
│   │   │   ├── parler_provider.py
│   │   │   └── edge_tts_provider.py
│   │   └── alignment/
│   │       └── faster_whisper_provider.py
│   ├── schemas/
│   │   └── bible.py                 # ProductionBible + all sub-schemas
│   ├── services/
│   │   ├── story_service.py         # ProductionBiblePlanner
│   │   ├── image_service.py         # CharacterRefSheetGenerator + SceneImageGen
│   │   ├── continuity_manager.py    # ContinuityManager + prompt builder
│   │   ├── tts_service.py           # Emotion-aware multi-speaker TTS
│   │   └── sfx_service.py           # Procedural SFX timeline
│   └── video_engine/
│       ├── assembler.py             # Speech-first assembly + ASS burn
│       ├── audio_ducking.py         # Verified audio pipeline (KEEP)
│       ├── captions.py              # ASS generator + forced-align integration
│       ├── ffmpeg_utils.py          # probe_media, run_ffmpeg, helpers
│       ├── motion_provider.py       # CompositeVideoGenerator (router)
│       ├── qa_gatekeeper.py         # 14-check QA gate
│       └── hardware_profiler.py     # HardwareProfiler dataclass
├── frontend/
│   ├── src/
│   │   ├── views/
│   │   │   ├── StoryForgeView.tsx   # Main studio view
│   │   │   └── HistoryView.tsx
│   │   ├── components/
│   │   │   ├── BibleStoryboard.tsx
│   │   │   ├── SceneCard.tsx
│   │   │   ├── HardwareBadge.tsx
│   │   │   ├── QAReport.tsx
│   │   │   └── VideoPlayer.tsx
│   │   └── api.ts
│   └── package.json
├── training/
│   ├── train_character_lora.py      # Local LoRA training script
│   ├── configs/                     # YAML training configs
│   └── reports/                     # Eval reports per character
├── models/
│   ├── registry.json                # Model + LoRA registry
│   └── .gitignore                   # Exclude all weight files
├── notebooks/
│   ├── colab_gpu_worker.ipynb       # Free Colab I2V worker
│   └── character_lora_train.ipynb   # Colab LoRA training
├── tests/
│   ├── conftest.py                  # Mocked providers + fixtures
│   ├── test_foundation.py
│   ├── test_production_bible_planner.py
│   ├── test_image_generation_purity.py
│   ├── test_video_motion_provider.py
│   ├── test_emotion_tts.py
│   ├── test_subtitles.py
│   ├── test_pipeline.py             # Full integration (mocked)
│   ├── test_production_architecture.py
│   └── test_narrative_drift_regression.py
├── scripts/
│   ├── download_models.py           # Verified SHA checksum downloads
│   └── collect_species_dataset.py   # Offline dataset collector (Phase 9B)
├── docs/
│   ├── ARCHITECTURE_AND_IMPLEMENTATION_PLAN.md  (this file)
│   ├── COLAB_SETUP.md
│   ├── HARDWARE_GUIDE.md
│   └── audit/
├── configs/
│   └── models_config.yaml           # Per-tier model selections
├── storage/
│   ├── videos/
│   ├── images/
│   ├── audio/
│   ├── references/                  # Character reference sheets
│   └── temp/
├── .env                             # Local secrets (gitignored)
├── .env.example                     # Template — no real secrets
├── pyproject.toml                   # Python 3.11+, deps, test config
├── README.md
└── run_studio.py                    # Uvicorn launcher
```

---

## Appendix B — Environment Variables Reference

| Variable | Required | Description | Default |
|---|---|---|---|
| `GEMINI_API_KEY` | Yes (for Gemini LLM) | Google AI Studio API key | — |
| `COLAB_BRIDGE_URL` | No | ngrok URL of running Colab I2V worker | — |
| `OLLAMA_HOST` | No | Ollama server URL | `http://localhost:11434` |
| `OLLAMA_MODEL` | No | Ollama model name | `gemma3:4b` |
| `IMAGE_PROVIDER` | No | `pollinations` \| `sdxl_turbo` | `pollinations` |
| `VIDEO_PROVIDER` | No | `composite` \| `ken_burns` \| `colab` \| `ltx_video` | `composite` |
| `TTS_PROVIDER` | No | `kokoro` \| `parler` \| `edge_tts` | `kokoro` |
| `CLIP_SCORE_THRESHOLD` | No | Min CLIP score for image acceptance | `0.20` |
| `MAX_SCENE_RETRIES` | No | Image generation retries per scene | `3` |
| `TARGET_LUFS` | No | Audio loudness target | `-16` |
| `DEFAULT_RESOLUTION` | No | `1080x1920` \| `720x1280` | `1080x1920` |
| `DEFAULT_ASPECT_RATIO` | No | `9:16` \| `16:9` \| `1:1` | `9:16` |
| `REPLICATE_API_KEY` | No | Optional Replicate API key (paid) | — |

---

*End of Phase 0 — Architecture & Implementation Plan.*
*Implementation begins with Stage 1: Project Foundation.*
