"""Process-local default embedding runtime shared by ingestion and retrieval."""

from functools import lru_cache
from threading import Lock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.embedding.gemini import GeminiEmbedder

_initialization_lock = Lock()


def get_default_embedder() -> "GeminiEmbedder":
    with _initialization_lock:
        return _cached_embedder()


@lru_cache(maxsize=1)
def _cached_embedder() -> "GeminiEmbedder":
    from src.embedding.gemini import GeminiEmbedder

    return GeminiEmbedder()


def close_default_embedder() -> None:
    """Release an initialized client without creating one during shutdown."""
    with _initialization_lock:
        if _cached_embedder.cache_info().currsize:
            try:
                _cached_embedder().close()
            finally:
                _cached_embedder.cache_clear()
