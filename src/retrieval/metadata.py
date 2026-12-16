"""Embedding metadata used to keep dense retrieval model-compatible."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from importlib.metadata import version

from src.embedding.config import (
    DEFAULT_DENSE_DIMENSION,
    DEFAULT_NORMALIZE_EMBEDDINGS,
    GEMINI_MODEL_ID,
    GEMINI_MODEL_REVISION,
)


@dataclass(frozen=True)
class EmbeddingFingerprint:
    """Describe the model contract used to create a document embedding."""

    model_id: str
    model_revision: str
    dimension: int = DEFAULT_DENSE_DIMENSION
    normalized: bool = DEFAULT_NORMALIZE_EMBEDDINGS
    embedding_provider: str = "google"
    task_profile: str = "document:RETRIEVAL_DOCUMENT/query:RETRIEVAL_QUERY"
    tokenizer_name: str = "cl100k_base"
    tokenizer_revision: str = field(default_factory=lambda: version("tiktoken"))
    chunk_size: int = 512
    chunk_overlap: int = 64
    chunking_version: str = "2.0.0"

    def as_metadata(self) -> dict[str, object]:
        return asdict(self)

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id must contain non-whitespace text")
        if not isinstance(self.model_revision, str) or not self.model_revision.strip():
            raise ValueError("model_revision must contain non-whitespace text")
        if (
            isinstance(self.dimension, bool)
            or not isinstance(self.dimension, int)
            or self.dimension < 1
        ):
            raise ValueError("dimension must be a positive integer")
        if not isinstance(self.normalized, bool):
            raise ValueError("normalized must be a boolean")


DEFAULT_EMBEDDING_FINGERPRINT = EmbeddingFingerprint(
    model_id=GEMINI_MODEL_ID,
    model_revision=GEMINI_MODEL_REVISION,
)
