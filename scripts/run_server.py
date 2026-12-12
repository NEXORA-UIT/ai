"""Run local FastAPI service with environment loaded from .env without Docker."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import uvicorn

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.local_env import load_local_env  # noqa: E402


def main() -> None:
    load_local_env(_REPO_ROOT / ".env")
    port = int(os.environ.get("NEXORA_AI_PORT", "8000"))
    print(f"Starting Nexora AI service on http://127.0.0.1:{port}...")
    uvicorn.run("src.main:app", host="127.0.0.1", port=port, reload=False)


if __name__ == "__main__":
    main()
