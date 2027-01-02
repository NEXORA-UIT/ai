"""Shared fusion and reranking stages for search and evaluation."""

from __future__ import annotations

from uuid import UUID

from src.retrieval.fusion import fuse_rrf
from src.retrieval.schemas import FusedChunk, HybridCandidates, RerankedChunk


def fuse_candidates(
    candidates: HybridCandidates, *, candidate_k: int
) -> list[FusedChunk]:
    """Fuse the full candidate pool before applying a reranking budget."""
    return fuse_rrf(candidates, top_k=candidate_k)


def rerank_fused_candidates(
    question: str,
    board_id: UUID,
    fused: list[FusedChunk],
    *,
    top_k: int,
    reranker: object | None = None,
) -> list[RerankedChunk]:
    """Select RRF top-k chunks.

    Note: ``reranker`` is intentionally retained as a deprecated compatibility
    parameter because evaluation adapters and retrieval contract tests still
    pass it explicitly; its value is ignored.
    """
    if any(hit.source.board_id != str(board_id) for hit in fused):
        raise ValueError("retrieval returned a chunk outside the requested Board scope")
    ordered = sorted(
        fused,
        key=lambda hit: (
            -hit.rrf_score,
            hit.source.document_id,
            hit.source.chunk_index,
            hit.source.chunk_id,
        ),
    )
    return [
        RerankedChunk(hit.source, hit.rrf_score, hit.rrf_score)
        for hit in ordered[:top_k]
    ]
