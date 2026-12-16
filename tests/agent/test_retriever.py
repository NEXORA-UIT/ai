"""Unit tests for HybridSearchRetriever adapter."""

from __future__ import annotations

from unittest.mock import MagicMock, patch
from uuid import UUID

import pytest

from src.agent.retriever import HybridSearchRetriever
from src.agent.tools import EvidenceChunk
from src.retrieval.schemas import SearchChunk, SearchResult

BOARD_ID = "11111111-1111-4111-8111-111111111111"
DOC_ID = "22222222-2222-4222-8222-222222222222"
CHUNK_ID = "33333333-3333-4333-8333-333333333333"


def _sample_search_result(chunks: list[SearchChunk] | None = None) -> SearchResult:
    if chunks is None:
        chunks = [
            SearchChunk(
                chunk_id=CHUNK_ID,
                document_id=DOC_ID,
                chunk_index=0,
                file_name="policy.pdf",
                content="Project documentation content.",
                page_number=2,
                start_offset=0,
                end_offset=28,
                rerank_score=0.95,
                rrf_score=0.032,
            )
        ]
    return SearchResult(
        question="test query",
        board_id=BOARD_ID,
        chunks=tuple(chunks),
    )


def test_hybrid_search_retriever_projects_to_evidence_chunks():
    retriever = HybridSearchRetriever()
    expected_result = _sample_search_result()

    with patch(
        "src.retrieval.search_documents.search_documents",
        return_value=expected_result,
    ) as mock_search:
        chunks = retriever.search("annual leave", board_id=BOARD_ID, top_k=3)

        mock_search.assert_called_once_with(
            question="annual leave",
            board_id=UUID(BOARD_ID),
            top_k=3,
        )

    assert len(chunks) == 1
    chunk = chunks[0]
    assert isinstance(chunk, EvidenceChunk)
    assert chunk.board_id == BOARD_ID
    assert chunk.document_id == DOC_ID
    assert chunk.chunk_id == CHUNK_ID
    assert chunk.file_name == "policy.pdf"
    assert chunk.content == "Project documentation content."
    assert chunk.page_number == 2
    # Verify internal ranking fields are not on EvidenceChunk
    assert not hasattr(chunk, "rerank_score")
    assert not hasattr(chunk, "rrf_score")
    assert not hasattr(chunk, "storage_key")


def test_hybrid_search_retriever_handles_empty_results():
    retriever = HybridSearchRetriever()
    empty_result = _sample_search_result(chunks=[])

    with patch(
        "src.retrieval.search_documents.search_documents",
        return_value=empty_result,
    ):
        chunks = retriever.search("unknown topic", board_id=BOARD_ID, top_k=5)

    assert chunks == ()


def test_hybrid_search_retriever_forwards_candidate_k_and_dependencies():
    mock_embedder = MagicMock()
    mock_storage = MagicMock()
    mock_reranker = MagicMock()
    retriever = HybridSearchRetriever(
        candidate_k=15,
        embedder=mock_embedder,
        storage=mock_storage,
        reranker=mock_reranker,
    )
    result = _sample_search_result()

    with patch(
        "src.retrieval.search_documents.search_documents",
        return_value=result,
    ) as mock_search:
        retriever.search("query", board_id=BOARD_ID, top_k=5)

        mock_search.assert_called_once_with(
            question="query",
            board_id=UUID(BOARD_ID),
            top_k=5,
            candidate_k=15,
            embedder=mock_embedder,
            storage=mock_storage,
            reranker=mock_reranker,
        )


def test_hybrid_search_retriever_ensures_candidate_k_at_least_top_k():
    retriever = HybridSearchRetriever(candidate_k=3)
    result = _sample_search_result()

    with patch(
        "src.retrieval.search_documents.search_documents",
        return_value=result,
    ) as mock_search:
        retriever.search("query", board_id=BOARD_ID, top_k=7)

        mock_search.assert_called_once_with(
            question="query",
            board_id=UUID(BOARD_ID),
            top_k=7,
            candidate_k=7,
        )


def test_hybrid_search_retriever_rejects_invalid_uuid():
    retriever = HybridSearchRetriever()
    with pytest.raises(ValueError):
        retriever.search("query", board_id="not-a-uuid", top_k=5)
