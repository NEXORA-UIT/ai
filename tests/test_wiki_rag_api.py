"""Auth and live PostgreSQL+pgvector tests for Wiki indexing and 1-hop GraphRAG."""

from __future__ import annotations

import os
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.wiki import router as wiki_router
from src.persistence.postgres import close_all_pools, connection_context
from src.wiki.service import index_wiki_page, remove_wiki_page_index, run_wiki_rag_query
from src.wiki.storage import (
    WikiIndexPagePayload,
    WikiRagScope,
    ensure_wiki_chunks_schema,
)


def _unit_vec(slot: int = 0) -> list[float]:
    vec = [0.0] * 1024
    vec[slot % 1024] = 1.0
    return vec


def _fake_embed(texts: list[str]) -> list[list[float]]:
    return [_unit_vec(0) for _ in texts]


def _get_db_url() -> str:
    db_url = os.environ.get("TEST_WIKI_DATABASE_URL")
    if not db_url:
        pytest.skip("TEST_WIKI_DATABASE_URL must name a disposable wiki test database")
    return db_url


def test_wiki_endpoints_enforce_internal_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    app = FastAPI()
    app.include_router(wiki_router)
    client = TestClient(app)

    monkeypatch.delenv("AI_SERVICE_API_KEY", raising=False)
    monkeypatch.delenv("INTERNAL_SERVICE_KEY", raising=False)
    monkeypatch.delenv("AI_INTERNAL_SECRET", raising=False)
    res_unconfigured = client.post(
        "/api/v1/wiki/rag/query",
        json={
            "question": "hello",
            "scope": {"workspaceId": str(uuid4()), "userId": str(uuid4())},
        },
    )
    assert res_unconfigured.status_code == 503

    monkeypatch.setenv("AI_SERVICE_API_KEY", "super-secret-wiki-key")
    res_missing = client.post(
        "/api/v1/wiki/rag/query",
        json={
            "question": "hello",
            "scope": {"workspaceId": str(uuid4()), "userId": str(uuid4())},
        },
    )
    assert res_missing.status_code == 401

    res_wrong = client.delete(
        f"/v1/wiki/pages/{uuid4()}",
        headers={"X-Internal-Service-Key": "wrong"},
    )
    assert res_wrong.status_code == 401


def test_live_pgvector_reindex_rbac_and_one_hop_graph_expansion() -> None:
    db_url = _get_db_url()
    ensure_wiki_chunks_schema(database_url=db_url)
    suffix = uuid4().hex[:8]
    ws_id = str(uuid4())
    board_a = str(uuid4())
    board_b = str(uuid4())
    owner_id = str(uuid4())
    member_a = str(uuid4())
    allowed_user = str(uuid4())

    page_ws = str(uuid4())
    page_board_a = str(uuid4())
    page_board_b = str(uuid4())
    page_restricted_role = str(uuid4())
    page_restricted_user = str(uuid4())
    page_restricted_hidden = str(uuid4())
    page_restricted_board_b = str(uuid4())
    page_linked_ok = str(uuid4())

    try:
        with connection_context(database_url=db_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    'INSERT INTO "User" (id, email, "fullName", "updatedAt") VALUES '
                    "(%s, %s, 'Owner', NOW()), "
                    "(%s, %s, 'Member A', NOW()), "
                    "(%s, %s, 'Allowed', NOW())",
                    (
                        owner_id,
                        f"ai-owner-{suffix}@test.local",
                        member_a,
                        f"ai-ma-{suffix}@test.local",
                        allowed_user,
                        f"ai-au-{suffix}@test.local",
                    ),
                )
                cur.execute(
                    'INSERT INTO "Workspace" (id, name, "updatedAt") '
                    "VALUES (%s, %s, NOW())",
                    (ws_id, f"AI Wiki WS {suffix}"),
                )
                cur.execute(
                    'INSERT INTO "Board" '
                    '(id, "workspaceId", name, "updatedAt") VALUES '
                    "(%s, %s, 'Board A', NOW()), (%s, %s, 'Board B', NOW())",
                    (board_a, ws_id, board_b, ws_id),
                )
                for pid, slug, title, bid, vis, ausers, aroles, md in [
                    (
                        page_ws,
                        "handbook",
                        "Workspace Handbook",
                        None,
                        "WORKSPACE",
                        [],
                        [],
                        "# Handbook\nCompany deployment architecture notes.",
                    ),
                    (
                        page_linked_ok,
                        "linked-guide",
                        "Linked Guide",
                        None,
                        "WORKSPACE",
                        [],
                        [],
                        "# Linked Guide\nHelpful cross-page architecture guide.",
                    ),
                    (
                        page_board_a,
                        "board-a",
                        "Board A Runbook",
                        board_a,
                        "BOARD",
                        [],
                        [],
                        "# Board A\nDeployment steps for Board A architecture.",
                    ),
                    (
                        page_board_b,
                        "board-b",
                        "Board B Secret",
                        board_b,
                        "BOARD",
                        [],
                        [],
                        "# Board B\nPrivate Board B architecture notes.",
                    ),
                    (
                        page_restricted_role,
                        "qa-only",
                        "QA Only Notes",
                        None,
                        "RESTRICTED",
                        [],
                        ["QA_TESTER"],
                        "# QA\nTesting architecture checklist.",
                    ),
                    (
                        page_restricted_user,
                        "vip-only",
                        "VIP Notes",
                        None,
                        "RESTRICTED",
                        [allowed_user],
                        [],
                        "# VIP\nVIP architecture notes.",
                    ),
                    (
                        page_restricted_hidden,
                        "exec-only",
                        "Exec Secret",
                        None,
                        "RESTRICTED",
                        [],
                        ["DESIGNER"],
                        "# Exec\nConfidential architecture secret.",
                    ),
                    (
                        page_restricted_board_b,
                        "board-b-qa-secret",
                        "Board B QA Secret",
                        board_b,
                        "RESTRICTED",
                        [],
                        ["QA_TESTER"],
                        "# Board B QA\nRestricted architecture notes for Board B QA.",
                    ),
                ]:
                    cur.execute(
                        'INSERT INTO "WikiPage" '
                        '(id, "workspaceId", "boardId", slug, title, '
                        '"contentMarkdown", visibility, "allowedUserIds", '
                        '"allowedFunctionalRoles", "createdBy", "updatedBy", '
                        '"updatedAt") VALUES '
                        "(%s, %s, %s, %s, %s, %s, "
                        '%s::"WikiVisibility", %s::text[], %s::text[], '
                        "%s, %s, NOW())",
                        (
                            pid,
                            ws_id,
                            bid,
                            slug,
                            title,
                            md,
                            vis,
                            ausers,
                            aroles,
                            owner_id,
                            owner_id,
                        ),
                    )
                # Link page_ws -> permitted page + forbidden pages
                cur.execute(
                    'INSERT INTO "WikiLink" '
                    '(id, "sourcePageId", "targetPageId", "linkType") VALUES '
                    "(%s, %s, %s, 'WIKI_PAGE'), "
                    "(%s, %s, %s, 'WIKI_PAGE'), "
                    "(%s, %s, %s, 'WIKI_PAGE')",
                    (
                        str(uuid4()),
                        page_ws,
                        page_linked_ok,
                        str(uuid4()),
                        page_ws,
                        page_restricted_hidden,
                        str(uuid4()),
                        page_ws,
                        page_restricted_board_b,
                    ),
                )
            conn.commit()

        # Index pages
        index_specs = [
            (
                page_ws,
                None,
                "handbook",
                "Workspace Handbook",
                "WORKSPACE",
                [],
                [],
                "# Handbook\nCompany deployment architecture notes.\n"
                "## Old Section\nStale content.",
            ),
            (
                page_board_a,
                board_a,
                "board-a",
                "Board A Runbook",
                "BOARD",
                [],
                [],
                "# Board A\n## Deploy\nDeployment steps for Board A architecture.",
            ),
            (
                page_board_b,
                board_b,
                "board-b",
                "Board B Secret",
                "BOARD",
                [],
                [],
                "# Board B\nPrivate Board B architecture notes.",
            ),
            (
                page_restricted_role,
                None,
                "qa-only",
                "QA Only Notes",
                "RESTRICTED",
                [],
                ["QA_TESTER"],
                "# QA\nTesting architecture checklist.",
            ),
            (
                page_restricted_user,
                None,
                "vip-only",
                "VIP Notes",
                "RESTRICTED",
                [allowed_user],
                [],
                "# VIP\nVIP architecture notes.",
            ),
            (
                page_restricted_hidden,
                None,
                "exec-only",
                "Exec Secret",
                "RESTRICTED",
                [],
                ["DESIGNER"],
                "# Exec\nConfidential architecture secret.",
            ),
            (
                page_restricted_board_b,
                board_b,
                "board-b-qa-secret",
                "Board B QA Secret",
                "RESTRICTED",
                [],
                ["QA_TESTER"],
                "# Board B QA\nRestricted architecture notes for Board B QA.",
            ),
        ]
        for pid, bid, slug, title, vis, ausers, aroles, md in index_specs:
            res = index_wiki_page(
                WikiIndexPagePayload(
                    page_id=pid,
                    workspace_id=ws_id,
                    board_id=bid,
                    slug=slug,
                    title=title,
                    visibility=vis,
                    allowed_user_ids=ausers,
                    allowed_functional_roles=aroles,
                    created_by=owner_id,
                ),
                md,
                embed_texts=_fake_embed,
                database_url=db_url,
            )
            assert res["status"] == "READY"
            assert res["chunk_count"] >= 1

        # Atomic re-index replaces old chunks (Old Section must disappear)
        reindexed = index_wiki_page(
            WikiIndexPagePayload(
                page_id=page_ws,
                workspace_id=ws_id,
                board_id=None,
                slug="handbook",
                title="Workspace Handbook",
                visibility="WORKSPACE",
                allowed_user_ids=[],
                allowed_functional_roles=[],
                created_by=owner_id,
            ),
            "# Handbook\nFresh deployment architecture notes.",
            embed_texts=_fake_embed,
            database_url=db_url,
        )
        assert reindexed["chunk_count"] == 1

        # Member A (Board A, QA_TESTER): must only see permitted pages
        member_scope = WikiRagScope(
            workspace_id=ws_id,
            user_id=member_a,
            is_workspace_owner=False,
            accessible_board_ids=[board_a],
            functional_roles=["QA_TESTER"],
        )
        member_result = run_wiki_rag_query(
            "architecture",
            member_scope,
            top_k=10,
            embed_texts=_fake_embed,
            database_url=db_url,
        )
        returned_page_ids = {c["pageId"] for c in member_result["citations"]}
        assert page_ws in returned_page_ids
        assert page_board_a in returned_page_ids
        assert page_restricted_role in returned_page_ids
        assert page_board_b not in returned_page_ids
        assert page_restricted_user not in returned_page_ids
        assert page_restricted_hidden not in returned_page_ids
        assert page_restricted_board_b not in returned_page_ids
        assert member_result["citations"][0]["label"] == "S1"
        assert member_result["citations"][0]["source_type"] == "wiki_page"

        # 1-hop graph includes permitted link, excludes forbidden links
        graph_ids = {g["id"] for g in member_result["graph_context"]}
        assert page_linked_ok in graph_ids
        assert page_restricted_hidden not in graph_ids
        assert page_restricted_board_b not in graph_ids

        # Allowed VIP user sees vip-only page
        vip_scope = WikiRagScope(
            workspace_id=ws_id,
            user_id=allowed_user,
            is_workspace_owner=False,
            accessible_board_ids=[],
            functional_roles=[],
        )
        vip_result = run_wiki_rag_query(
            "architecture",
            vip_scope,
            top_k=10,
            embed_texts=_fake_embed,
            database_url=db_url,
        )
        vip_page_ids = {c["pageId"] for c in vip_result["citations"]}
        assert page_restricted_user in vip_page_ids
        assert page_restricted_hidden not in vip_page_ids

        # Owner sees all indexed pages
        owner_scope = WikiRagScope(
            workspace_id=ws_id,
            user_id=owner_id,
            is_workspace_owner=True,
            accessible_board_ids=[board_a, board_b],
            functional_roles=[],
        )
        owner_result = run_wiki_rag_query(
            "architecture",
            owner_scope,
            top_k=10,
            embed_texts=_fake_embed,
            database_url=db_url,
        )
        owner_page_ids = {c["pageId"] for c in owner_result["citations"]}
        assert {
            page_ws,
            page_board_a,
            page_board_b,
            page_restricted_role,
            page_restricted_user,
            page_restricted_hidden,
        }.issubset(owner_page_ids)

        # Delete removes chunks cleanly
        deleted = remove_wiki_page_index(page_ws, database_url=db_url)
        assert deleted["deleted_chunks"] == 1
    finally:
        with connection_context(database_url=db_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM wiki_chunks WHERE workspace_id = %s::uuid", (ws_id,)
                )
                cur.execute('DELETE FROM "Workspace" WHERE id = %s::uuid', (ws_id,))
                cur.execute(
                    'DELETE FROM "User" WHERE id = ANY(%s::uuid[])',
                    ([owner_id, member_a, allowed_user],),
                )
            conn.commit()
        close_all_pools()
