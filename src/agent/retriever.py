"""Bridge between the Agent Retriever Protocol and hybrid search_documents."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING
from uuid import UUID

from src.agent.tools import EvidenceChunk, Retriever

if TYPE_CHECKING:
    from src.embedding.embedder import Embedder
    from src.persistence.postgres import ConnectionProvider
    from src.reranking.cross_encoder import Reranker


class HybridSearchRetriever(Retriever):
    """Adapter invoking search_documents and projecting into EvidenceChunk instances.

    Only board_id, document_id, chunk_id, content, and nullable page_number
    are forwarded to the Agent runner. Storage keys and internal ranking
    scores are explicitly excluded.
    """

    def __init__(
        self,
        *,
        candidate_k: int | None = None,
        embedder: Embedder | None = None,
        storage: ConnectionProvider | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self._candidate_k = candidate_k
        self._embedder = embedder
        self._storage = storage
        self._reranker = reranker

    def search(
        self, query: str, *, board_id: str, top_k: int = 5
    ) -> Sequence[EvidenceChunk]:
        """Retrieve and rerank Board documents for query."""
        from src.retrieval.search_documents import search_documents as _search_documents

        board_uuid = UUID(str(board_id))
        kwargs: dict[str, object] = {
            "question": query,
            "board_id": board_uuid,
            "top_k": top_k,
        }
        if self._candidate_k is not None:
            kwargs["candidate_k"] = max(self._candidate_k, top_k)
        if self._embedder is not None:
            kwargs["embedder"] = self._embedder
        if self._storage is not None:
            kwargs["storage"] = self._storage
        if self._reranker is not None:
            kwargs["reranker"] = self._reranker

        result = _search_documents(**kwargs)

        return tuple(
            EvidenceChunk(
                board_id=result.board_id,
                document_id=c.document_id,
                chunk_id=c.chunk_id,
                content=c.content,
                page_number=c.page_number,
            )
            for c in result.chunks
        )
