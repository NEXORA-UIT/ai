"""Gemini index SQL and final RRF ordering contracts."""

import json
from unittest.mock import MagicMock
from uuid import UUID

import pytest

from src.persistence.chunk_reader import read_corpus_chunks, read_dense_chunks
from src.retrieval.metadata import DEFAULT_EMBEDDING_FINGERPRINT
from src.retrieval.ranking import rerank_fused_candidates
from src.retrieval.schemas import FusedChunk, SourceChunk

BOARD = UUID("11111111-1111-4111-8111-111111111111")


@pytest.mark.parametrize("dense", [True, False])
def test_dense_and_bm25_sql_have_identical_full_index_filters(dense):
    provider = MagicMock()
    cursor = (
        provider.get_connection.return_value.cursor.return_value.__enter__.return_value
    )
    cursor.fetchall.return_value = []
    if dense:
        read_dense_chunks(
            BOARD,
            DEFAULT_EMBEDDING_FINGERPRINT,
            [1.0] + [0.0] * 1023,
            top_k=5,
            storage=provider,
        )
    else:
        read_corpus_chunks(
            BOARD, DEFAULT_EMBEDDING_FINGERPRINT, limit=20, storage=provider
        )
    sql, params = cursor.execute.call_args.args
    assert '::"DocumentStatus"' in sql
    assert "d.deleted_at IS NULL" in sql
    assert params["board_id"] == BOARD
    fingerprint = json.loads(params["index_fingerprint"])
    assert fingerprint["model_id"] == "gemini-embedding-001"
    assert fingerprint["embedding_provider"] == "google"
    assert (
        fingerprint["task_profile"]
        == "document:RETRIEVAL_DOCUMENT/query:RETRIEVAL_QUERY"
    )
    assert fingerprint["tokenizer_name"] == "cl100k_base"
    assert fingerprint["tokenizer_revision"]
    assert fingerprint["chunking_version"] == "2.0.0"
    assert fingerprint["chunk_size"] == 512
    assert fingerprint["chunk_overlap"] == 64


def test_final_order_uses_rrf_without_calling_cross_encoder():
    fused = []
    for doc_id, index in [("doc-b", 0), ("doc-a", 1), ("doc-a", 0)]:
        source = SourceChunk(
            str(BOARD),
            f"{doc_id}-{index}",
            doc_id,
            index,
            "demo.txt",
            "private://file",
            "source",
            None,
            0,
            6,
        )
        fused.append(FusedChunk(source, 1 / 61, ("dense",)))
    model = MagicMock()
    model.score_pairs.side_effect = AssertionError("Cross encoder is no longer used")
    hits = rerank_fused_candidates("hello", BOARD, fused, top_k=3, reranker=model)
    assert [hit.source.chunk_id for hit in hits] == ["doc-a-0", "doc-a-1", "doc-b-0"]
    assert all(hit.rerank_score == hit.rrf_score for hit in hits)
    model.score_pairs.assert_not_called()
