"""Board-scoped Python BM25 candidate search over PostgreSQL chunks."""

from __future__ import annotations

from uuid import UUID

from src.persistence.board_index import board_kb_operation
from src.persistence.chunk_reader import read_corpus_chunks, read_lexical_chunks
from src.persistence.postgres import ConnectionProvider
from src.retrieval.bm25 import rank_sparse, tokenize_lexical
from src.retrieval.config import (
    DEFAULT_CANDIDATE_K,
    DEFAULT_SPARSE_CORPUS_LIMIT,
)
from src.retrieval.metadata import (
    DEFAULT_EMBEDDING_FINGERPRINT,
    EmbeddingFingerprint,
)
from src.retrieval.schemas import SparseHit, SparseSearchResult
from src.validation import (
    BOARD_ID_INVALID_UUID,
    QUESTION_TEXT_REQUIRED,
    TOP_K_POSITIVE_INTEGER_REQUIRED,
)


class CorpusTooLargeError(RuntimeError):
    """Raised when a Board corpus exceeds the explicit in-memory BM25 cap."""


def _validate_inputs(
    question: str,
    board_id: str | UUID,
    top_k: int,
    max_corpus_chunks: int,
) -> tuple[UUID, list[str]]:
    if not isinstance(question, str) or not question.strip():
        raise ValueError(QUESTION_TEXT_REQUIRED)
    try:
        board_uuid = UUID(str(board_id))
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError(BOARD_ID_INVALID_UUID) from exc
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError(TOP_K_POSITIVE_INTEGER_REQUIRED)
    if (
        isinstance(max_corpus_chunks, bool)
        or not isinstance(max_corpus_chunks, int)
        or max_corpus_chunks < 1
    ):
        raise ValueError("max_corpus_chunks must be a positive integer")
    return board_uuid, tokenize_lexical(question)


def search_sparse(
    question: str,
    board_id: str | UUID,
    *,
    top_k: int = DEFAULT_CANDIDATE_K,
    max_corpus_chunks: int = DEFAULT_SPARSE_CORPUS_LIMIT,
    fingerprint: EmbeddingFingerprint | None = None,
    storage: ConnectionProvider | None = None,
) -> list[SparseHit]:
    """Rank eligible chunks from one Board without loading embedding vectors."""
    return search_sparse_with_stats(
        question,
        board_id,
        top_k=top_k,
        max_corpus_chunks=max_corpus_chunks,
        fingerprint=fingerprint,
        storage=storage,
    ).hits


@board_kb_operation
def search_sparse_with_stats(
    question: str,
    board_id: str | UUID,
    *,
    top_k: int = DEFAULT_CANDIDATE_K,
    max_corpus_chunks: int = DEFAULT_SPARSE_CORPUS_LIMIT,
    fingerprint: EmbeddingFingerprint | None = None,
    storage: ConnectionProvider | None = None,
    use_sql_lexical: bool = False,
) -> SparseSearchResult:
    """Return lexical hits using SQL tsvector (when enabled) or Python BM25."""
    board_uuid, query_tokens = _validate_inputs(
        question, board_id, top_k, max_corpus_chunks
    )
    if not query_tokens:
        return SparseSearchResult(hits=[], corpus_size=None)

    selected_fingerprint = (
        DEFAULT_EMBEDDING_FINGERPRINT if fingerprint is None else fingerprint
    )
    if not isinstance(selected_fingerprint, EmbeddingFingerprint):
        raise ValueError("fingerprint must be an EmbeddingFingerprint")

    if use_sql_lexical:
        lexical_rows = read_lexical_chunks(
            board_uuid,
            selected_fingerprint,
            question,
            top_k=top_k,
            storage=storage,
        )
        hits = [
            SparseHit(source=chunk, sparse_score=score)
            for chunk, score in lexical_rows
        ]
        return SparseSearchResult(hits=hits, corpus_size=len(hits))

    corpus = read_corpus_chunks(
        board_uuid, selected_fingerprint, limit=max_corpus_chunks + 1, storage=storage
    )
    if len(corpus) > max_corpus_chunks:
        raise CorpusTooLargeError(
            f"Board BM25 corpus exceeds the configured limit of "
            f"{max_corpus_chunks} chunks"
        )

    if not corpus:
        return SparseSearchResult(hits=[], corpus_size=0)
    return SparseSearchResult(
        hits=rank_sparse(question, corpus, top_k=top_k),
        corpus_size=len(corpus),
    )
