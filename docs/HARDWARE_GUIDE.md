# StoryForge — Hardware Guide & Model Sizing

StoryForge features an automated hardware profiler at startup (`backend/hardware_profiler.py`). It detects CUDA availability, VRAM, system RAM, CPU cores, and disk space, dynamically selecting the appropriate model quantization, resolution, and motion engine.

---

## Hardware Sizing & Recommended Tiers

| Hardware Tier | Detected Specs | Image Generation | Video / Motion Generation | TTS Speech | Story Planning (LLM) |
|---|---|---|---|---|---|
| **Tier 1: CPU-Only** *(This Host)* | Integrated GPU / No CUDA, 16 GB RAM | Pollinations FLUX.1 [schnell] (Cloud Free API) / SDXL-Turbo ONNX | Ken Burns 4K Procedural OR Free Colab T4 Bridge | Kokoro-82M (CPU) / Edge-TTS | Gemini API Free Tier / Ollama Gemma-3 (CPU) |
| **Tier 2: 8 GB VRAM** | NVIDIA RTX 3060 / 4060 (6–10 GB) | FLUX.1 [schnell] GGUF Q4 | LTX-Video (Distilled / Quantized) | Kokoro-82M | Gemini API / Ollama Gemma-3 |
| **Tier 3: 12 GB VRAM** | NVIDIA RTX 3060 12GB / RTX 4070 | FLUX.1 [schnell] FP8 | LTX-Video Native / Wan 2.1 1.3B (quantized) | Kokoro-82M | Gemini API / Ollama Gemma-3 |
| **Tier 4: 16 GB VRAM** | NVIDIA RTX 4080 / 3080 16GB | FLUX.1 [schnell] FP8 | Wan 2.1 I2V 1.3B Native / LTX-Video | Kokoro-82M | Ollama 7B / Gemini API |
| **Tier 5: 24 GB+ VRAM** | NVIDIA RTX 3090 / 4090 / A100 | FLUX.1 [schnell] BF16 | Wan 2.1 I2V 14B (FP8) | Kokoro-82M | Local 14B+ / Gemini API |

---

## Memory Exhaustion Protections

1. **LRU Model Unloading (`backend/job_queue.py`):** Holds only one heavy model in VRAM at a time. Models are unloaded when moving from image generation to video motion.
2. **Deterministic Fallbacks:** When a model fails or cannot run due to memory limits, StoryForge states the options clearly and falls back gracefully.
3. **Never Fakes Success:** Fallbacks are permanently tagged in metadata and reports (`ken_burns_fallback` vs `generated_motion`).
