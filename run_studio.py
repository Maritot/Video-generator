"""
StoryForge — Studio Launcher
Starts the FastAPI application and backend job queue.
Auto-detects open port if 8000 is occupied.
"""
from __future__ import annotations

import os
import socket
import sys
import uvicorn
from backend.config import settings


def is_port_free(port: int, host: str = "0.0.0.0") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def find_available_port(preferred: int = 8000, fallback_range: int = 10) -> int:
    env_port = os.environ.get("PORT")
    if env_port:
        try:
            return int(env_port)
        except ValueError:
            pass

    for p in range(preferred, preferred + fallback_range):
        if is_port_free(p):
            return p
    return preferred


if __name__ == "__main__":
    if sys.stdout.encoding != "utf-8":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    port = find_available_port(preferred=8000)

    print("\n" + "=" * 60)
    print("[*] StoryForge Studio - Generative AI Video Platform")
    print("=" * 60)
    print(f"API & Studio: http://localhost:{port}")
    print(f"API Docs:     http://localhost:{port}/docs")
    print(f"Storage:      {settings.storage_path.resolve()}\n")

    uvicorn.run("backend.main:app", host="0.0.0.0", port=port, reload=False)
