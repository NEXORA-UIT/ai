"""PostgreSQL + pgvector storage, hard SQL RBAC hybrid retrieval, and 1-hop GraphRAG."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from pgvector import Vector

from src.documents.citations import build_citation_snippet
from src.embedding.config import (
    DEFAULT_DENSE_DIMENSION,
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    DEFAULT_NORMALIZE_EMBEDDINGS,
)
from src.persistence.chunk_reader import build_or_tsquery
from src.persistence.postgres import connection_context
from src.wiki.chunker import WikiHeadingChunk

EMBEDDING_DIM = 1024
RRF_K = 60

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS wiki_chunks (
    id UUID PRIMARY KEY,
    page_id UUID NOT NULL,
    workspace_id UUID NOT NULL,
    board_id UUID,
    slug TEXT,
    title TEXT,
    visibility TEXT NOT NULL,
    allowed_user_ids TEXT[] NOT NULL DEFAULT '{}',
    allowed_functional_roles TEXT[] NOT NULL DEFAULT '{}',
    created_by UUID NOT NULL,
    source_type TEXT NOT NULL DEFAULT 'wiki_page',
    chunk_index INT NOT NULL,
    heading_anchor TEXT,
    heading_path TEXT,
    char_start INT NOT NULL,
    char_end INT NOT NULL,
    content TEXT NOT NULL,
    embedding vector(1024) NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_wiki_chunks_page_id ON wiki_chunks (page_id);
CREATE INDEX IF NOT EXISTS idx_wiki_chunks_workspace_vis
    ON wiki_chunks (workspace_id, visibility);
CREATE INDEX IF NOT EXISTS idx_wiki_chunks_board_id ON wiki_chunks (board_id);
CREATE INDEX IF NOT EXISTS idx_wiki_chunks_content_fts
    ON wiki_chunks USING GIN (to_tsvector('simple', content));
CREATE INDEX IF NOT EXISTS idx_wiki_chunks_embedding_hnsw
    ON wiki_chunks USING hnsw (embedding vector_cosine_ops);
"""

_WIKI_RBAC_WHERE = """
    workspace_id = %(workspace_id)s::uuid
    AND (
        %(is_workspace_owner)s = TRUE
        OR p.visibility::text = 'WORKSPACE'
        OR (
            p.visibility::text = 'BOARD'
            AND p."boardId" = ANY(%(accessible_board_ids)s::uuid[])
        )
        OR (
            p.visibility::text = 'RESTRICTED'
            AND (
                p."createdBy" = %(user_id)s::uuid
                OR EXISTS (
                    SELECT 1 FROM unnest(p."allowedUserIds") AS allowed_ids(allowed_id)
                    WHERE lower(allowed_id) = lower(%(user_id)s::text)
                )
                OR (
                    p."allowedFunctionalRoles" && %(functional_roles)s::text[]
                    AND (
                        p."boardId" IS NULL
                        OR p."boardId" = ANY(%(accessible_board_ids)s::uuid[])
                    )
                )
            )
        )
    )
"""


@dataclass(frozen=True)
class WikiIndexPagePayload:
    page_id: str
    workspace_id: str
    board_id: str | None
    slug: str | None
    title: str
    visibility: str
    allowed_user_ids: list[str]
    allowed_functional_roles: list[str]
    created_by: str


@dataclass(frozen=True)
class WikiRagScope:
    workspace_id: str
    user_id: str
    is_workspace_owner: bool
    accessible_board_ids: list[str]
    functional_roles: list[str]
    accessible_wiki_page_ids: list[str] | None = None
    page_id: str | None = None
    board_id: str | None = None


@dataclass(frozen=True)
class HybridHit:
    source_type: str  # "wiki_page" | "document"
    source_id: str
    page_id: str | None
    board_id: str | None
    title: str
    slug: str | None
    heading_anchor: str | None
    content: str
    score: float


@dataclass(frozen=True)
class GraphContextItem:
    type: str  # "wiki_page" | "card"
    id: str
    title: str
    snippet: str
    slug: str | None = None


def ensure_wiki_chunks_schema(*, database_url: str | None = None) -> None:
    """Ensure wiki_chunks table and indexes exist (idempotent)."""
    with connection_context(database_url=database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(_SCHEMA_SQL)
        conn.commit()


def replace_wiki_page_chunks(
    page: WikiIndexPagePayload,
    chunks: list[WikiHeadingChunk],
    embeddings: list[list[float]],
    *,
    database_url: str | None = None,
) -> int:
    """Atomically replace chunks for page_id in a single transaction."""
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings lengths must match")

    with connection_context(database_url=database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM wiki_chunks WHERE page_id = %s::uuid", (page.page_id,)
            )

            for chunk, vector in zip(chunks, embeddings, strict=True):
                cur.execute(
                    """
                    INSERT INTO wiki_chunks (
                        id, page_id, workspace_id, board_id, slug, title,
                        visibility, allowed_user_ids, allowed_functional_roles,
                        created_by, source_type, chunk_index, heading_anchor,
                        heading_path, char_start, char_end, content,
                        embedding, updated_at
                    ) VALUES (
                        %s::uuid, %s::uuid, %s::uuid, %s::uuid, %s, %s,
                        %s, %s::text[], %s::text[],
                        %s::uuid, 'wiki_page', %s, %s,
                        %s, %s, %s, %s, %s, NOW()
                    )
                    """,
                    (
                        str(uuid4()),
                        page.page_id,
                        page.workspace_id,
                        page.board_id,
                        page.slug,
                        page.title,
                        page.visibility,
                        page.allowed_user_ids,
                        page.allowed_functional_roles,
                        page.created_by,
                        chunk.chunk_index,
                        chunk.heading_anchor,
                        chunk.heading_path,
                        chunk.char_start,
                        chunk.char_end,
                        chunk.content,
                        Vector(vector),
                    ),
                )
        conn.commit()

    return len(chunks)


def delete_wiki_page_chunks(
    page_id: str,
    *,
    database_url: str | None = None,
) -> int:
    """Delete all wiki_chunks rows for a given page_id."""
    with connection_context(database_url=database_url) as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM wiki_chunks WHERE page_id = %s::uuid", (page_id,))
            deleted = cur.rowcount or 0
        conn.commit()
    return deleted


def _build_wiki_params(
    scope: WikiRagScope,
    query_text: str,
    query_vector: list[float],
    limit: int,
) -> tuple[str, dict[str, Any]]:
    filters = [_WIKI_RBAC_WHERE]
    params: dict[str, Any] = {
        "workspace_id": scope.workspace_id,
        "user_id": scope.user_id,
        "is_workspace_owner": scope.is_workspace_owner,
        "accessible_board_ids": scope.accessible_board_ids,
        "functional_roles": scope.functional_roles,
        "query_text": query_text,
        "tsquery_text": build_or_tsquery(query_text),
        "query_vec": Vector(query_vector),
        "limit": limit,
    }

    if scope.page_id:
        filters.append("page_id = %(page_id)s::uuid")
        params["page_id"] = scope.page_id

    if scope.board_id:
        filters.append("board_id = %(board_id)s::uuid")
        params["board_id"] = scope.board_id

    if scope.accessible_wiki_page_ids is not None:
        filters.append("page_id = ANY(%(accessible_wiki_page_ids)s::uuid[])")
        params["accessible_wiki_page_ids"] = scope.accessible_wiki_page_ids

    return " AND ".join(filters), params


def hybrid_search_with_rbac(
    question: str,
    query_vector: list[float],
    scope: WikiRagScope,
    *,
    top_k: int = 6,
    database_url: str | None = None,
) -> list[HybridHit]:
    """Run RBAC-filtered dense+sparse RRF search across wiki and doc chunks."""
    candidate_limit = max(top_k * 3, 18)
    fused: dict[tuple[str, str, str], tuple[float, HybridHit]] = {}

    def _add_rank(rank: int, hit: HybridHit, key_suffix: str) -> None:
        key = (hit.source_type, hit.source_id, key_suffix)
        rrf = 1.0 / (RRF_K + rank)
        existing = fused.get(key)
        if existing is None:
            fused[key] = (rrf, hit)
        else:
            prev_score, prev_hit = existing
            next_score = prev_score + rrf
            fused[key] = (
                next_score,
                HybridHit(
                    source_type=prev_hit.source_type,
                    source_id=prev_hit.source_id,
                    page_id=prev_hit.page_id,
                    board_id=prev_hit.board_id,
                    title=prev_hit.title,
                    slug=prev_hit.slug,
                    heading_anchor=prev_hit.heading_anchor,
                    content=prev_hit.content,
                    score=next_score,
                ),
            )

    with connection_context(database_url=database_url) as conn:
        with conn.cursor() as cur:
            cur.execute("SET LOCAL hnsw.ef_search = 100")

            # 1. Wiki pages (skip if caller passed empty allowlist)
            if (
                scope.accessible_wiki_page_ids is None
                or len(scope.accessible_wiki_page_ids) > 0
            ):
                where_sql, params = _build_wiki_params(
                    scope, question, query_vector, candidate_limit
                )

                # Dense cosine search with hard RBAC WHERE before ranking/LIMIT
                cur.execute(
                    f"""
                    SELECT wc.page_id::text, wc.board_id::text, wc.title, wc.slug,
                           wc.heading_anchor, wc.content, wc.chunk_index,
                           (1 - (wc.embedding <=> %(query_vec)s)) AS sim
                                        FROM wiki_chunks wc
                    JOIN "WikiPage" p ON p.id = wc.page_id
                    WHERE p."deletedAt" IS NULL
                      AND p."workspaceId" = %(workspace_id)s::uuid
                      AND {where_sql}
                    ORDER BY wc.embedding <=> %(query_vec)s ASC
                    LIMIT %(limit)s
                    """,
                    params,
                )
                for rank, row in enumerate(cur.fetchall(), start=1):
                    page_id, board_id, title, slug, anchor, content, cidx, _sim = row
                    _add_rank(
                        rank,
                        HybridHit(
                            source_type="wiki_page",
                            source_id=page_id,
                            page_id=page_id,
                            board_id=board_id,
                            title=title or slug or "Wiki Page",
                            slug=slug,
                            heading_anchor=anchor,
                            content=content,
                            score=0.0,
                        ),
                        str(cidx),
                    )

                # Sparse FTS search with hard RBAC WHERE before ranking/LIMIT
                if params["tsquery_text"]:
                    cur.execute(
                        f"""
                        SELECT wc.page_id::text, wc.board_id::text, wc.title, wc.slug,
                               wc.heading_anchor, wc.content, wc.chunk_index,
                               ts_rank_cd(
                                   to_tsvector('simple', wc.content),
                                   to_tsquery('simple', %(tsquery_text)s)
                               ) AS rank_score
                                            FROM wiki_chunks wc
                        JOIN "WikiPage" p ON p.id = wc.page_id
                        WHERE p."deletedAt" IS NULL
                          AND p."workspaceId" = %(workspace_id)s::uuid
                          AND {where_sql}
                          AND to_tsvector('simple', wc.content)
                              @@ to_tsquery('simple', %(tsquery_text)s)
                        ORDER BY rank_score DESC
                        LIMIT %(limit)s
                        """,
                        params,
                    )
                    for rank, row in enumerate(cur.fetchall(), start=1):
                        page_id, board_id, title, slug, anchor, content, cidx, _rs = row
                        _add_rank(
                            rank,
                            HybridHit(
                                source_type="wiki_page",
                                source_id=page_id,
                                page_id=page_id,
                                board_id=board_id,
                                title=title or slug or "Wiki Page",
                                slug=slug,
                                heading_anchor=anchor,
                                content=content,
                                score=0.0,
                            ),
                            str(cidx),
                        )

            # 2. Knowledge documents (only if not narrowed to a single wiki page)
            if not scope.page_id and (
                scope.is_workspace_owner or scope.accessible_board_ids
            ):
                doc_filters = [
                    "d.deleted_at IS NULL",
                    "d.status = 'READY'::\"DocumentStatus\"",
                    "d.metadata ->> 'model_id' = %(model_id)s",
                    "d.metadata ->> 'model_revision' = %(model_revision)s",
                    "d.metadata ->> 'dimension' = %(dimension)s::text",
                    "d.metadata ->> 'normalized' = %(normalized)s::text",
                    'b."workspaceId" = %(workspace_id)s::uuid',
                    "(%(is_workspace_owner)s = TRUE "
                    "OR d.board_id = ANY(%(accessible_board_ids)s::uuid[]))",
                ]
                doc_params: dict[str, Any] = {
                    "workspace_id": scope.workspace_id,
                    "is_workspace_owner": scope.is_workspace_owner,
                    "accessible_board_ids": scope.accessible_board_ids,
                    "query_vec": Vector(query_vector),
                    "limit": candidate_limit,
                    "model_id": DEFAULT_MODEL_ID,
                    "model_revision": DEFAULT_MODEL_REVISION,
                    "dimension": DEFAULT_DENSE_DIMENSION,
                    "normalized": DEFAULT_NORMALIZE_EMBEDDINGS,
                    "tsquery_text": build_or_tsquery(question),
                    "query_text": question,
                }
                if scope.board_id:
                    doc_filters.append("d.board_id = %(board_id)s::uuid")
                    doc_params["board_id"] = scope.board_id

                doc_where = " AND ".join(doc_filters)
                cur.execute("SET LOCAL hnsw.ef_search = 100")
                cur.execute(
                    f"""
                    SELECT d.id::text, d.board_id::text, d.file_name,
                           dc.content, dc.chunk_index
                    FROM document_chunks dc
                    JOIN documents d ON d.id = dc.document_id
                    JOIN "Board" b ON b.id = d.board_id
                    WHERE {doc_where}
                    ORDER BY dc.embedding <=> %(query_vec)s ASC
                    LIMIT %(limit)s
                    """,
                    doc_params,
                )
                for rank, row in enumerate(cur.fetchall(), start=1):
                    doc_id, board_id, file_name, content, cidx = row
                    _add_rank(
                        rank,
                        HybridHit(
                            source_type="document",
                            source_id=doc_id,
                            page_id=None,
                            board_id=board_id,
                            title=file_name,
                            slug=None,
                            heading_anchor=None,
                            content=content,
                            score=0.0,
                        ),
                        str(cidx),
                    )

                if doc_params["tsquery_text"]:
                    cur.execute(
                        f"""
                        SELECT d.id::text, d.board_id::text, d.file_name,
                               dc.content, dc.chunk_index,
                               ts_rank_cd(
                                   to_tsvector('simple', coalesce(dc.content, '')),
                                   to_tsquery('simple', %(tsquery_text)s)
                               ) AS lexical_score
                        FROM document_chunks dc
                        JOIN documents d ON d.id = dc.document_id
                        JOIN "Board" b ON b.id = d.board_id
                        WHERE {doc_where}
                          AND to_tsvector('simple', coalesce(dc.content, ''))
                              @@ to_tsquery('simple', %(tsquery_text)s)
                        ORDER BY lexical_score DESC, dc.id ASC
                        LIMIT %(limit)s
                        """,
                        doc_params,
                    )
                    for rank, row in enumerate(cur.fetchall(), start=1):
                        doc_id, board_id, file_name, content, cidx, _score = row
                        _add_rank(
                            rank,
                            HybridHit(
                                source_type="document",
                                source_id=doc_id,
                                page_id=None,
                                board_id=board_id,
                                title=file_name,
                                slug=None,
                                heading_anchor=None,
                                content=content,
                                score=0.0,
                            ),
                            str(cidx),
                        )
        conn.commit()

    ranked = sorted(fused.values(), key=lambda pair: pair[0], reverse=True)
    return [
        HybridHit(
            source_type=hit.source_type,
            source_id=hit.source_id,
            page_id=hit.page_id,
            board_id=hit.board_id,
            title=hit.title,
            slug=hit.slug,
            heading_anchor=hit.heading_anchor,
            content=hit.content,
            score=round(score, 6),
        )
        for score, hit in ranked[:top_k]
    ]


def expand_one_hop_graph_context(
    seed_page_ids: list[str],
    scope: WikiRagScope,
    *,
    max_neighbors: int = 3,
    database_url: str | None = None,
) -> list[GraphContextItem]:
    """Fetch up to max_neighbors RBAC-permitted linked pages or cards."""
    unique_seeds = list(dict.fromkeys(pid for pid in seed_page_ids if pid))
    if not unique_seeds or max_neighbors <= 0:
        return []

    neighbors: list[GraphContextItem] = []
    seen_ids = set(unique_seeds)
    has_page_allowlist = scope.accessible_wiki_page_ids is not None
    page_allowlist_sql = (
        "AND p.id = ANY(%(accessible_wiki_page_ids)s::uuid[])"
        if has_page_allowlist
        else ""
    )

    with connection_context(database_url=database_url) as conn:
        with conn.cursor() as cur:
            # 1-hop linked WikiPages (re-check exact RBAC predicate)
            if not has_page_allowlist or len(scope.accessible_wiki_page_ids or []) > 0:
                cur.execute(
                    f"""
                    SELECT DISTINCT p.id::text, p.title, p.slug, p."contentMarkdown"
                    FROM "WikiLink" wl
                    JOIN "WikiPage" p ON (
                        (
                            wl."sourcePageId" = ANY(%(seeds)s::uuid[])
                            AND wl."targetPageId" = p.id
                        )
                        OR (
                            wl."targetPageId" = ANY(%(seeds)s::uuid[])
                            AND wl."sourcePageId" = p.id
                        )
                    )
                    WHERE wl."linkType" = 'WIKI_PAGE'
                      AND p."deletedAt" IS NULL
                      AND p."workspaceId" = %(workspace_id)s::uuid
                      AND NOT (p.id = ANY(%(seeds)s::uuid[]))
                      {page_allowlist_sql}
                      AND (
                          %(is_workspace_owner)s = TRUE
                          OR p.visibility::text = 'WORKSPACE'
                          OR (
                              p.visibility::text = 'BOARD'
                              AND p."boardId" = ANY(%(accessible_board_ids)s::uuid[])
                          )
                          OR (
                              p.visibility::text = 'RESTRICTED'
                              AND (
                                  p."createdBy" = %(user_id)s::uuid
                                  OR EXISTS (
                    SELECT 1 FROM unnest(p."allowedUserIds") AS allowed_ids(allowed_id)
                    WHERE lower(allowed_id) = lower(%(user_id)s::text)
                )
                                  OR (
                                      p."allowedFunctionalRoles"
                                          && %(functional_roles)s::text[]
                                      AND (
                                          p."boardId" IS NULL
                                          OR p."boardId"
                                              = ANY(%(accessible_board_ids)s::uuid[])
                                      )
                                  )
                              )
                          )
                      )
                    LIMIT %(limit)s
                    """,
                    {
                        "seeds": unique_seeds,
                        "workspace_id": scope.workspace_id,
                        "user_id": scope.user_id,
                        "is_workspace_owner": scope.is_workspace_owner,
                        "accessible_board_ids": scope.accessible_board_ids,
                        "functional_roles": scope.functional_roles,
                        "accessible_wiki_page_ids": (
                            scope.accessible_wiki_page_ids or []
                        ),
                        "limit": max_neighbors,
                    },
                )
                for row in cur.fetchall():
                    pid, title, slug, content_md = row
                    if pid in seen_ids:
                        continue
                    seen_ids.add(pid)
                    neighbors.append(
                        GraphContextItem(
                            type="wiki_page",
                            id=pid,
                            title=title,
                            slug=slug,
                            snippet=build_citation_snippet(content_md or ""),
                        )
                    )

            remaining = max_neighbors - len(neighbors)
            if remaining > 0 and (
                scope.is_workspace_owner or scope.accessible_board_ids
            ):
                cur.execute(
                    """
                    SELECT DISTINCT c.id::text, c."cardKey", c.title,
                                    COALESCE(c.description, '')
                    FROM "WikiLink" wl
                    JOIN "Card" c ON wl."targetCardId" = c.id
                    JOIN "Board" b ON b.id = c."boardId"
                    WHERE wl."sourcePageId" = ANY(%(seeds)s::uuid[])
                      AND wl."linkType" = 'CARD'
                      AND c."deletedAt" IS NULL
                      AND b."workspaceId" = %(workspace_id)s::uuid
                      AND (
                          %(is_workspace_owner)s = TRUE
                          OR c."boardId" = ANY(%(accessible_board_ids)s::uuid[])
                      )
                    LIMIT %(limit)s
                    """,
                    {
                        "seeds": unique_seeds,
                        "workspace_id": scope.workspace_id,
                        "is_workspace_owner": scope.is_workspace_owner,
                        "accessible_board_ids": scope.accessible_board_ids,
                        "limit": remaining,
                    },
                )
                for row in cur.fetchall():
                    cid, card_key, title, description = row
                    neighbors.append(
                        GraphContextItem(
                            type="card",
                            id=cid,
                            title=f"{card_key}: {title}",
                            snippet=build_citation_snippet(description or title),
                        )
                    )

    return neighbors[:max_neighbors]
