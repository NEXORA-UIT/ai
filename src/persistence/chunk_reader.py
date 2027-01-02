"""Read eligible source chunks for dense and lexical retrieval."""

import json
import re
from collections.abc import Sequence
from typing import Any
from uuid import UUID

import psycopg
from pgvector import Vector

from src.documents.status import DocumentStatus
from src.persistence.postgres import ConnectionProvider, open_connection
from src.retrieval.bm25 import tokenize_lexical
from src.retrieval.metadata import EmbeddingFingerprint
from src.retrieval.schemas import RetrievedChunk, SourceChunk

DEFAULT_HNSW_EF_SEARCH = 100
MAX_LEXICAL_QUERY_TOKENS = 16
_TSQUERY_SAFE_TOKEN_RE = re.compile(r"[^\w]+", re.UNICODE)
_LEXICAL_STOPWORDS = frozenset(
    {
        "cua",
        "của",
        "la",
        "là",
        "va",
        "và",
        "co",
        "có",
        "cho",
        "voi",
        "với",
        "nao",
        "nào",
        "khi",
        "nay",
        "này",
        "khong",
        "không",
        "duoc",
        "được",
        "cac",
        "các",
        "nhung",
        "những",
        "the",
        "is",
        "are",
        "was",
        "were",
        "of",
        "to",
        "in",
        "for",
        "on",
        "at",
        "a",
        "an",
        "and",
        "or",
        "what",
        "when",
        "how",
        "which",
    }
)

_SOURCE_COLUMNS = """
    dc.id, dc.document_id, d.board_id, dc.chunk_index, d.file_name,
    d.storage_key, dc.content, dc.page_number, dc.start_offset, dc.end_offset
"""

_ELIGIBLE_CHUNKS = """
    FROM document_chunks AS dc
    JOIN documents AS d ON d.id = dc.document_id
    WHERE d.board_id = %(board_id)s
      AND d.status = %(ready_status)s::"DocumentStatus"
      AND d.deleted_at IS NULL
      AND d.metadata @> %(index_fingerprint)s::jsonb
      AND d.metadata -> 'model_id' = to_jsonb(%(model_id)s::text)
      AND d.metadata -> 'model_revision' = to_jsonb(%(model_revision)s::text)
      AND d.metadata -> 'dimension' = to_jsonb(%(dimension)s::integer)
      AND d.metadata -> 'normalized' = to_jsonb(%(normalized)s::boolean)
"""

_DENSE_QUERY = f"""
    SELECT {_SOURCE_COLUMNS},
           dc.embedding <=> %(query_vector)s::vector AS cosine_distance
    {_ELIGIBLE_CHUNKS}
    ORDER BY cosine_distance ASC, dc.id ASC
    LIMIT %(top_k)s;
"""

_CORPUS_QUERY = f"""
    SELECT {_SOURCE_COLUMNS}
    {_ELIGIBLE_CHUNKS}
    ORDER BY dc.id ASC
    LIMIT %(corpus_limit)s;
"""

# NOTE (Vietnamese accent-insensitive FTS — docs only, no migration here):
# Postgres 'simple' config does not fold Vietnamese diacritics, so unaccented
# queries like "dang nhap" miss indexed "đăng nhập" tokens.
# Recommended future zero-downtime migration: enable `unaccent`, create an
# `IMMUTABLE` wrapper `immutable_unaccent(text)`, add a GIN index on
# `to_tsvector('simple', immutable_unaccent(coalesce(content, '')))`, and
# fold `tsquery_text` in Python/SQL via the same wrapper.
_LEXICAL_QUERY = f"""
    SELECT {_SOURCE_COLUMNS},
           ts_rank_cd(
               to_tsvector('simple', coalesce(dc.content, '')),
               to_tsquery('simple', %(tsquery_text)s)
           ) AS lexical_score
    {_ELIGIBLE_CHUNKS}
      AND to_tsvector('simple', coalesce(dc.content, ''))
          @@ to_tsquery('simple', %(tsquery_text)s)
    ORDER BY lexical_score DESC, dc.id ASC
    LIMIT %(top_k)s;
"""


def build_or_tsquery(query: str, *, max_tokens: int = MAX_LEXICAL_QUERY_TOKENS) -> str:
    """Build a safe parameterized OR tsquery string from natural-language text."""
    seen: set[str] = set()
    all_tokens: list[str] = []
    filtered_tokens: list[str] = []
    for raw in tokenize_lexical(query):
        cleaned = _TSQUERY_SAFE_TOKEN_RE.sub("", raw).strip().casefold()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        all_tokens.append(cleaned)
        if cleaned not in _LEXICAL_STOPWORDS:
            filtered_tokens.append(cleaned)
    chosen = filtered_tokens if filtered_tokens else all_tokens
    return " | ".join(chosen[:max_tokens])


def _fetch(
    query: str,
    board_id: UUID,
    fingerprint: EmbeddingFingerprint,
    storage: ConnectionProvider | None,
    *,
    hnsw_ef_search: int | None = None,
    **params: object,
) -> list[tuple[Any, ...]]:
    with open_connection(storage) as connection:
        with connection, connection.cursor() as cursor:
            if hnsw_ef_search is not None and isinstance(
                connection, psycopg.Connection
            ):
                cursor.execute(f"SET LOCAL hnsw.ef_search = {int(hnsw_ef_search)};")
            cursor.execute(
                query,
                {
                    "board_id": board_id,
                    "ready_status": DocumentStatus.READY.value,
                    "model_id": fingerprint.model_id,
                    "model_revision": fingerprint.model_revision,
                    "dimension": fingerprint.dimension,
                    "normalized": fingerprint.normalized,
                    "index_fingerprint": json.dumps(fingerprint.as_metadata()),
                    **params,
                },
            )
            return cursor.fetchall()


def _source_fields(row: Sequence[Any]) -> dict[str, Any]:
    (
        chunk_id,
        document_id,
        board_id,
        chunk_index,
        file_name,
        storage_key,
        content,
        page_number,
        start_offset,
        end_offset,
    ) = row
    return {
        "chunk_id": str(chunk_id),
        "document_id": str(document_id),
        "board_id": str(board_id),
        "chunk_index": chunk_index,
        "file_name": file_name,
        "storage_key": storage_key,
        "content": content,
        "page_number": page_number,
        "start_offset": start_offset,
        "end_offset": end_offset,
    }


def read_dense_chunks(
    board_id: UUID,
    fingerprint: EmbeddingFingerprint,
    vector: Sequence[float],
    *,
    top_k: int,
    storage: ConnectionProvider | None,
) -> list[RetrievedChunk]:
    rows = _fetch(
        _DENSE_QUERY,
        board_id,
        fingerprint,
        storage,
        hnsw_ef_search=DEFAULT_HNSW_EF_SEARCH,
        query_vector=Vector(vector),
        top_k=top_k,
    )
    return [
        RetrievedChunk(**_source_fields(row[:-1]), cosine_distance=float(row[-1]))
        for row in rows
    ]


def read_corpus_chunks(
    board_id: UUID,
    fingerprint: EmbeddingFingerprint,
    *,
    limit: int,
    storage: ConnectionProvider | None,
) -> list[SourceChunk]:
    rows = _fetch(_CORPUS_QUERY, board_id, fingerprint, storage, corpus_limit=limit)
    return [SourceChunk(**_source_fields(row)) for row in rows]


def read_lexical_chunks(
    board_id: UUID,
    fingerprint: EmbeddingFingerprint,
    query: str,
    *,
    top_k: int,
    storage: ConnectionProvider | None,
) -> list[tuple[SourceChunk, float]]:
    """SQL-native full-text search using the GIN tsvector index on document_chunks."""
    tsquery_text = build_or_tsquery(query)
    if not tsquery_text:
        return []
    rows = _fetch(
        _LEXICAL_QUERY,
        board_id,
        fingerprint,
        storage,
        tsquery_text=tsquery_text,
        top_k=top_k,
    )
    return [(SourceChunk(**_source_fields(row[:-1])), float(row[-1])) for row in rows]
