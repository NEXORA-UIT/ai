"""Explicit whole-board reindex from a complete local export of original files."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID, uuid4

from src.embedding.runtime import get_default_embedder
from src.ingestion.config import REINDEX_MAX_FILE_SIZE_BYTES
from src.ingestion.extraction.file_validator import validate_file
from src.ingestion.pipeline import ingest_file_to_storage
from src.persistence.board_index import board_kb_session
from src.persistence.document_storage import DocumentStorage
from src.persistence.reindex_storage import OriginalDocument, ReindexStorage
from src.retrieval.metadata import DEFAULT_EMBEDDING_FINGERPRINT


class ReindexPreflightError(ValueError):
    """No document has been claimed or changed by preflight."""


@dataclass(frozen=True)
class ReindexSummary:
    board_id: UUID
    document_count: int
    succeeded: int
    failed_document_id: str | None = None


def _preflight(manifest: Path, documents: list[OriginalDocument]) -> dict[str, Path]:
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        entries = payload["documents"]
        if not isinstance(entries, list):
            raise ValueError
        paths = {}
        for entry in entries:
            doc_id = str(UUID(entry["document_id"]))
            if doc_id in paths or not isinstance(entry["path"], str):
                raise ValueError
            path = Path(entry["path"])
            paths[doc_id] = path if path.is_absolute() else manifest.parent / path
        if set(paths) != {document.id for document in documents}:
            raise ValueError
        for document in documents:
            path, mime, size = validate_file(
                paths[document.id], max_size_bytes=REINDEX_MAX_FILE_SIZE_BYTES
            )
            with path.open("rb") as source:
                checksum = hashlib.file_digest(source, "sha256").hexdigest()
            if (path.name, mime, size, checksum) != (
                document.file_name,
                document.mime_type,
                document.file_size,
                document.checksum,
            ):
                raise ValueError
            paths[document.id] = path
        return paths
    except Exception as exc:
        raise ReindexPreflightError(
            "Preflight failed: provide exactly the board's original documents "
            "with matching name, type, size and SHA-256"
        ) from exc


def _smoke(embedder):
    expected = DEFAULT_EMBEDDING_FINGERPRINT.as_metadata()
    if (embedder.model_name, embedder.revision, embedder.dimension) != (
        expected["model_id"],
        expected["model_revision"],
        expected["dimension"],
    ):
        raise ValueError("Reindex requires the configured Gemini embedding model")
    vectors = embedder.embed_texts(["Nexora maintenance embedding readiness"])
    if len(vectors) != 1 or len(vectors[0]) != 1024:
        raise ValueError("Embedding readiness dimension mismatch")
    vector = vectors[0]
    if not all(math.isfinite(v) for v in vector) or not math.isclose(
        sum(v * v for v in vector),
        1.0,
        abs_tol=1e-4,
    ):
        raise ValueError("Embedding readiness requires normalized finite vectors")


def reindex_board(
    board_id: UUID,
    sources_manifest: Path,
    *,
    check_only: bool = False,
    storage: DocumentStorage | None = None,
    embedder=None,
) -> ReindexSummary:
    """Hold one board lock; failed runs stay pending until an explicit full rerun."""
    board_id = UUID(str(board_id))
    storage = storage if storage is not None else DocumentStorage()
    repository = ReindexStorage(storage)
    with board_kb_session(board_id, mode="reindex", storage=storage):
        documents = repository.documents(board_id)
        paths = _preflight(Path(sources_manifest), documents)
        if check_only or not documents:
            return ReindexSummary(board_id, len(documents), 0)
        embedder = embedder if embedder is not None else get_default_embedder()
        _smoke(embedder)
        run_id = str(uuid4())
        repository.mark_pending(board_id, documents, run_id)
        succeeded = 0
        for document in documents:
            try:
                ingest_file_to_storage(
                    paths[document.id],
                    board_id,
                    document.uploaded_by,
                    storage=storage,
                    document_id=document.id,
                    processing_generation=document.processing_generation,
                    reclaim=True,
                    embedder=embedder,
                    source_metadata=document,
                    max_file_size_bytes=REINDEX_MAX_FILE_SIZE_BYTES,
                    max_pages=None,
                    max_extracted_chars=None,
                )
            except Exception:
                return ReindexSummary(board_id, len(documents), succeeded, document.id)
            succeeded += 1
        repository.mark_complete(board_id, documents, run_id)
        return ReindexSummary(board_id, len(documents), succeeded)
