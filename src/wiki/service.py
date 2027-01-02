"""Service orchestration for Living Wiki indexing and 1-hop GraphRAG queries."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from src.documents.citations import build_citation_snippet
from src.embedding.runtime import get_default_embedder
from src.wiki.chunker import chunk_wiki_markdown
from src.wiki.storage import (
    GraphContextItem,
    HybridHit,
    WikiIndexPagePayload,
    WikiRagScope,
    delete_wiki_page_chunks,
    expand_one_hop_graph_context,
    hybrid_search_with_rbac,
    replace_wiki_page_chunks,
)

EmbedTextsFn = Callable[[list[str]], list[list[float]]]


def _default_embed_texts(texts: list[str]) -> list[list[float]]:
    return get_default_embedder().embed_texts(texts)


def index_wiki_page(
    payload: WikiIndexPagePayload,
    content_markdown: str,
    *,
    embed_texts: EmbedTextsFn | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Chunk Markdown by headings, embed sections, and atomically swap wiki_chunks."""
    chunks = chunk_wiki_markdown(content_markdown)
    if not chunks:
        replace_wiki_page_chunks(payload, [], [], database_url=database_url)
        return {"page_id": payload.page_id, "chunk_count": 0, "status": "READY"}

    embed_fn = embed_texts or _default_embed_texts
    embeddings = embed_fn([chunk.content for chunk in chunks])
    chunk_count = replace_wiki_page_chunks(
        payload, chunks, embeddings, database_url=database_url
    )
    return {"page_id": payload.page_id, "chunk_count": chunk_count, "status": "READY"}


def remove_wiki_page_index(
    page_id: str,
    *,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Remove all indexed chunks for a deleted wiki page."""
    deleted = delete_wiki_page_chunks(page_id, database_url=database_url)
    return {"page_id": page_id, "deleted_chunks": deleted}


def _build_extractive_answer(
    question: str,
    hits: list[HybridHit],
    graph_context: list[GraphContextItem],
) -> str:
    if not hits:
        return "No authorized wiki pages or documents matched your question."

    lines = [f'Based on authorized sources for "{question}":']
    for idx, hit in enumerate(hits, start=1):
        label = f"S{idx}"
        snippet = build_citation_snippet(hit.content, max_chars=220)
        heading = f" ({hit.heading_anchor})" if hit.heading_anchor else ""
        lines.append(f"- [{label}] **{hit.title}**{heading}: {snippet}")

    if graph_context:
        related_titles = ", ".join(item.title for item in graph_context)
        lines.append(f"\nRelated linked context: {related_titles}.")

    return "\n".join(lines)


def run_wiki_rag_query(
    question: str,
    scope: WikiRagScope,
    *,
    top_k: int = 6,
    embed_texts: EmbedTextsFn | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Run RBAC-filtered hybrid search + 1-hop GraphRAG with [S1] citations."""
    embed_fn = embed_texts or _default_embed_texts
    vectors = embed_fn([question])
    if not vectors:
        raise ValueError("Embedding provider returned no query vector")
    query_vector = vectors[0]

    hits = hybrid_search_with_rbac(
        question,
        query_vector,
        scope,
        top_k=top_k,
        database_url=database_url,
    )

    seed_page_ids = [
        hit.page_id for hit in hits if hit.source_type == "wiki_page" and hit.page_id
    ]
    graph_context = expand_one_hop_graph_context(
        seed_page_ids,
        scope,
        max_neighbors=3,
        database_url=database_url,
    )

    citations = [
        {
            "label": f"S{idx}",
            "source_type": hit.source_type,
            "source_id": hit.source_id,
            "pageId": hit.page_id,
            "boardId": hit.board_id,
            "title": hit.title,
            "slug": hit.slug,
            "heading_anchor": hit.heading_anchor,
            "snippet": build_citation_snippet(hit.content),
            "score": hit.score,
        }
        for idx, hit in enumerate(hits, start=1)
    ]

    graph_payload = [
        {
            "type": item.type,
            "id": item.id,
            "title": item.title,
            "slug": item.slug,
            "snippet": item.snippet,
        }
        for item in graph_context
    ]

    answer = _build_extractive_answer(question, hits, graph_context)
    return {
        "answer": answer,
        "citations": citations,
        "graph_context": graph_payload,
    }
