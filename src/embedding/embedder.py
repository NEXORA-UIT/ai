"""Lightweight embedding protocol shared by Gemini and test doubles."""

from typing import Protocol

from src.documents.models import Chunk, EmbeddedChunk


class Embedder(Protocol):
    """Protocol for dense vector embedding components."""

    @property
    def model_name(self) -> str:
        """Identifier of the underlying model."""
        ...

    @property
    def revision(self) -> str | None:
        """Model commit revision hash."""
        ...

    @property
    def dimension(self) -> int:
        """Dimensionality of the dense output vectors."""
        ...

    def embed_texts(
        self, texts: list[str], batch_size: int | None = None
    ) -> list[list[float]]:
        """Encode raw text strings into L2-normalized dense vectors."""
        ...

    def embed_chunks(
        self, chunks: list[Chunk], batch_size: int | None = None
    ) -> list[EmbeddedChunk]:
        """Encode Chunk objects and pair them with their dense vector embeddings."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Encode a search question with the retrieval-query task profile."""
        ...
