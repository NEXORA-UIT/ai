"""Bounded Gemini embedding adapter; no client or network work at import time."""

import asyncio
import math
import os
from collections.abc import Callable
from threading import Event
from time import monotonic
from typing import Any

from google import genai
from google.genai import errors, types

from src.documents.models import Chunk, EmbeddedChunk
from src.embedding.config import (
    DEFAULT_DENSE_DIMENSION,
    GEMINI_BATCH_DEADLINE_SECONDS,
    GEMINI_DEFAULT_BATCH_SIZE,
    GEMINI_MAX_ATTEMPTS,
    GEMINI_MODEL_ID,
    GEMINI_MODEL_REVISION,
    GEMINI_REQUEST_TIMEOUT_SECONDS,
)
from src.embedding.exceptions import (
    InferenceError,
    ModelLoadError,
    VectorValidationError,
)


class GeminiEmbedder:
    """Embed documents and queries in the pinned, normalized retrieval space."""

    model_name = GEMINI_MODEL_ID
    revision = GEMINI_MODEL_REVISION
    dimension = DEFAULT_DENSE_DIMENSION

    def __init__(
        self,
        *,
        client_factory: Callable[[], Any] | None = None,
        clock: Callable[[], float] = monotonic,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        if client_factory is None:
            api_key = os.environ.get("GEMINI_API_KEY", "").strip()
            if not api_key:
                raise ModelLoadError("GEMINI_API_KEY is not configured")

            def client_factory():
                return genai.Client(
                    api_key=api_key,
                    http_options=types.HttpOptions(
                        timeout=15_000,
                        retry_options=types.HttpRetryOptions(attempts=1),
                    ),
                )

        self._client_factory = client_factory
        self._clock = clock
        self._sleep = sleep
        self._closed = False

    def embed_texts(
        self,
        texts: list[str],
        batch_size: int | None = None,
        *,
        cancel_event: Event | None = None,
        deadline: float | None = None,
    ) -> list[list[float]]:
        """Embed document text in input order with one deadline per batch."""
        return self._embed(
            texts, "RETRIEVAL_DOCUMENT", batch_size, cancel_event, deadline
        )

    def embed_query(self, text: str) -> list[float]:
        """Use the query side of the same retrieval embedding contract."""
        return self._embed([text], "RETRIEVAL_QUERY", 1)[0]

    def embed_chunks(
        self, chunks: list[Chunk], batch_size: int | None = None
    ) -> list[EmbeddedChunk]:
        vectors = self.embed_texts([chunk.content for chunk in chunks], batch_size)
        return [
            EmbeddedChunk(chunk, vector)
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]

    def close(self) -> None:
        # Each request already closes its SDK clients in their owning event loop.
        self._closed = True

    def _embed(
        self,
        texts: list[str],
        task: str,
        batch_size: int | None,
        cancel_event: Event | None = None,
        deadline: float | None = None,
    ) -> list[list[float]]:
        if self._closed:
            raise InferenceError("Gemini embedding adapter is closed")
        size = GEMINI_DEFAULT_BATCH_SIZE if batch_size is None else batch_size
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ValueError("batch_size must be a positive integer")
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Embedding input must contain non-empty text")
        vectors: list[list[float]] = []
        for offset in range(0, len(texts), size):
            vectors.extend(
                self._embed_batch(
                    texts[offset : offset + size], task, cancel_event, deadline
                )
            )
        return vectors

    def _embed_batch(
        self,
        texts: list[str],
        task: str,
        cancel_event: Event | None,
        deadline: float | None,
    ) -> list[list[float]]:
        """Sync facade: production callers execute in a worker thread or CLI."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise InferenceError("Run synchronous embedding outside the event loop")
        try:
            return asyncio.run(self._bounded_batch(texts, task, cancel_event, deadline))
        except TimeoutError:
            raise InferenceError("Gemini embedding deadline exceeded") from None

    async def _bounded_batch(
        self,
        texts: list[str],
        task: str,
        cancel_event: Event | None,
        deadline: float | None,
    ) -> list[list[float]]:
        batch_deadline = self._clock() + GEMINI_BATCH_DEADLINE_SECONDS
        if deadline is not None:
            batch_deadline = min(batch_deadline, deadline)
        async with asyncio.timeout(max(0, batch_deadline - self._clock())):
            return await self._embed_batch_async(
                texts, task, cancel_event, batch_deadline
            )

    async def _embed_batch_async(
        self, texts: list[str], task: str, cancel_event: Event | None, deadline: float
    ) -> list[list[float]]:
        for attempt in range(GEMINI_MAX_ATTEMPTS):
            if cancel_event is not None and cancel_event.is_set():
                raise InferenceError("Gemini embedding cancelled")
            remaining = deadline - self._clock()
            if remaining <= 0:
                raise InferenceError("Gemini embedding batch deadline exceeded")
            timeout_ms = int(min(GEMINI_REQUEST_TIMEOUT_SECONDS, remaining) * 1000)
            if timeout_ms < 1:
                raise InferenceError("Gemini embedding batch deadline exceeded")
            try:
                config = types.EmbedContentConfig(
                    task_type=task,
                    output_dimensionality=self.dimension,
                    http_options=types.HttpOptions(
                        timeout=timeout_ms,
                        retry_options=types.HttpRetryOptions(attempts=1),
                    ),
                )
                # A fresh async context avoids reusing a client across asyncio loops.
                with self._client_factory() as client:
                    async with client.aio as async_client:
                        async with asyncio.timeout(timeout_ms / 1000):
                            result = await async_client.models.embed_content(
                                model=GEMINI_MODEL_ID, contents=texts, config=config
                            )
            except errors.APIError as exc:
                retryable = exc.code == 429 or 500 <= exc.code <= 599
                if not retryable or attempt == GEMINI_MAX_ATTEMPTS - 1:
                    raise InferenceError("Gemini embedding request failed") from None
                if cancel_event is not None and cancel_event.is_set():
                    raise InferenceError("Gemini embedding cancelled") from None
                delay = float(2**attempt)
                if self._clock() + delay >= deadline:
                    raise InferenceError(
                        "Gemini embedding batch deadline exceeded"
                    ) from None
                if self._sleep is None:
                    await asyncio.sleep(delay)
                else:
                    self._sleep(delay)
                continue
            except Exception:
                # Provider/network exceptions may contain request data or credentials.
                raise InferenceError("Gemini embedding request failed") from None
            if self._clock() > deadline:
                raise InferenceError("Gemini embedding batch deadline exceeded")
            embeddings = getattr(result, "embeddings", None)
            if embeddings is None or len(embeddings) != len(texts):
                raise VectorValidationError(
                    "Gemini embedding count does not match input"
                )
            return [
                self._normalize(getattr(item, "values", None)) for item in embeddings
            ]
        raise InferenceError("Gemini embedding request failed")

    def _normalize(self, values: Any) -> list[float]:
        try:
            if values is None or len(values) != self.dimension:
                raise ValueError
            vector = [float(value) for value in values]
            if not all(math.isfinite(value) for value in vector):
                raise ValueError
            norm = math.hypot(*vector)
            if not math.isfinite(norm) or norm == 0:
                raise ValueError
        except (ValueError, TypeError, OverflowError):
            raise VectorValidationError("Invalid Gemini embedding vector") from None
        return [value / norm for value in vector]
