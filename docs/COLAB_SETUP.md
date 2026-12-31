# StoryForge — Google Colab Free GPU Bridge Setup

StoryForge is designed to run 100% locally or seamlessly bridge with Google Colab's **free NVIDIA T4 GPU** (15 GB VRAM) for heavy Image-to-Video generation (Wan 2.1 1.3B / LTX-Video).

---

## 1. Quick Setup (3 Minutes)

1. Open [Google Colab](https://colab.research.google.com/) and upload `notebooks/colab_gpu_worker.ipynb`.
2. Go to **Runtime → Change runtime type** and select **T4 GPU** (Free tier).
3. Run the cells in the notebook.
4. The notebook will print a public ngrok tunnel URL:
   ```
   🔥 COPY THIS URL INTO YOUR LOCAL .env (COLAB_BRIDGE_URL):
   https://abcd-1234.ngrok-free.app
   ```
5. In your local `.env` file, set:
   ```env
   COLAB_BRIDGE_URL=https://abcd-1234.ngrok-free.app
   ```
6. Start or restart your local studio:
   ```powershell
   python run_studio.py
   ```
7. The hardware badge in the studio UI will automatically recognize the Colab GPU worker and route generative Image-to-Video tasks to Wan 2.1 on the cloud GPU.

---

## 2. Limits & Fallback
- **Free Colab Session Limit:** Typically ~4–6 hours before timeout.
- **Automatic Fallback:** If the Colab notebook disconnects or is not configured, StoryForge automatically falls back to **Procedural 4K Ken Burns Motion** on CPU with honest metadata labeling (`ken_burns_fallback`).
