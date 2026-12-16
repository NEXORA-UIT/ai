"""RRF replaces local cross-encoder scores with deterministic scoped top-k."""

from uuid import UUID

import pytest

from src.retrieval.ranking import rerank_fused_candidates
from src.retrieval.schemas import FusedChunk, SourceChunk

BOARD = UUID("11111111-1111-4111-8111-111111111111")


def candidate(document, index, score):
    return FusedChunk(
        source=SourceChunk(
            chunk_id=f"{document}-{index}",
            document_id=document,
            board_id=str(BOARD),
            chunk_index=index,
            file_name="guide.txt",
            storage_key="original://guide",
            content="Evidence",
            page_number=None,
            start_offset=0,
            end_offset=8,
        ),
        rrf_score=score,
        channels=("dense",),
    )


def test_rrf_top_k_ties_are_stable_and_scores_remain_compatible():
    hits = [
        candidate("b", 0, 0.02),
        candidate("a", 1, 0.02),
        candidate("a", 0, 0.02),
        candidate("z", 0, 0.03),
    ]
    result = rerank_fused_candidates(
        "question", BOARD, hits, top_k=3, reranker=object()
    )
    assert [(hit.source.document_id, hit.source.chunk_index) for hit in result] == [
        ("z", 0),
        ("a", 0),
        ("a", 1),
    ]
    assert all(hit.rerank_score == hit.rrf_score for hit in result)


def test_rrf_cannot_forward_cross_board_evidence():
    with pytest.raises(ValueError, match="outside"):
        rerank_fused_candidates(
            "question", UUID(int=2), [candidate("a", 0, 0.02)], top_k=1
        )


def test_rrf_empty_needs_no_model():
    assert rerank_fused_candidates("question", BOARD, [], top_k=5) == []
