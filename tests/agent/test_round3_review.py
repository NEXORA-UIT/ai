"""Round-3 review fixes for AI#27: embed outside lock, pagination truncation,
retriever pre-check, Gemini stale client cleanup, lazy embedder fallback."""

from __future__ import annotations

import asyncio
import threading
import time
from contextlib import nullcontext
from unittest.mock import MagicMock
from uuid import UUID

import src.agent.service as service
from src.agent.models import (
    BoardListSummary,
    BoardSummary,
    CardSearchResult,
    CardSummary,
)
from src.agent.runner import Limits, RequestContext
from src.agent.service import build_default_tool_registry
from src.providers.gemini.client import GeminiLlmProvider

BOARD = "11111111-1111-1111-1111-111111111111"
CREATE = '{"actionType":"CREATE_CARD","summary":"s","payload":{"title":"%s"}}'


def _summary(board_id: str) -> BoardSummary:
    return BoardSummary(
        board_id=board_id,
        title="Sprint",
        total_cards=1,
        overdue_cards=0,
        status_counts={"TODO": 1},
        lists=(BoardListSummary("l1", "Todo", "TODO", 1),),
    )


class _Provider:
    def __init__(self, cards=(), pages=None):
        self.cards = tuple(cards)
        self.pages = pages
        self.calls: list[int] = []

    def get_board_summary(self, board_id):
        return _summary(board_id)

    def search_board_cards(self, board_id, *, limit=20, offset=0, **kw):
        self.calls.append(offset)
        if self.pages is not None:
            return self.pages(offset)
        return CardSearchResult(
            cards=self.cards, total_count=len(self.cards), has_more=False
        )


def _propose(registry, title):
    return registry.execute(
        "propose_board_action", CREATE % title, RequestContext("r", BOARD), Limits()
    )


def test_pre_embed_runs_outside_state_lock_and_in_single_call() -> None:
    calls: list[list[str]] = []
    registry_box: dict = {}
    other_done = threading.Event()

    class _Embedder:
        def embed_texts(self, texts):
            calls.append(list(texts))

            # While embedding, a sibling tool needing state_lock must proceed.
            def _sibling():
                registry_box["r"].execute(
                    "get_board_summary", "{}", RequestContext("r2", BOARD), Limits()
                )
                other_done.set()

            t = threading.Thread(target=_sibling)
            t.start()
            assert other_done.wait(3.0), "state_lock held during embed"
            t.join()
            return [[1.0, 0.0] for _ in texts]

    cards = tuple(
        CardSummary(f"c{i}", f"Existing task {i}", "MEDIUM", "TODO", "")
        for i in range(30)
    )
    registry = build_default_tool_registry(
        retriever=MagicMock(),
        board_provider=_Provider(cards),
        user_role="PM",
        proposal_embedder=_Embedder(),
    )
    registry_box["r"] = registry
    res = _propose(registry, "Brand new unrelated work")
    assert res.proposed_actions
    assert len(calls) == 1  # one pre-embed call: new title + candidates
    assert "Brand new unrelated work" in calls[0]
    assert len(calls[0]) == 31


def test_pre_embed_deadline_falls_back_to_lexical(monkeypatch) -> None:
    monkeypatch.setattr(service, "PROPOSAL_EMBED_DEADLINE_SECONDS", 0.2)
    release = threading.Event()
    n_calls = 0

    class _Slow:
        def embed_texts(self, texts):
            nonlocal n_calls
            n_calls += 1
            release.wait(5.0)
            return [[1.0] for _ in texts]

    cards = (CardSummary("c1", "Fix login bug", "HIGH", "TODO", ""),)
    registry = build_default_tool_registry(
        retriever=MagicMock(),
        board_provider=_Provider(cards),
        user_role="PM",
        proposal_embedder=_Slow(),
    )
    start = time.monotonic()
    res = _propose(registry, "Fix login bug")  # lexical hard duplicate
    elapsed = time.monotonic() - start
    release.set()
    assert elapsed < 2.0
    assert not res.proposed_actions and "duplicate_card" in res.content
    # Embedder is disabled for the rest of the turn after one failure.
    res2 = _propose(registry, "Another totally different item")
    assert res2.proposed_actions
    assert n_calls == 1


def test_embedder_failure_logs_once_per_turn(caplog) -> None:
    class _Boom:
        def embed_texts(self, texts):
            raise RuntimeError("no key")

    cards = (CardSummary("c1", "Alpha beta gamma", "HIGH", "TODO", ""),)
    registry = build_default_tool_registry(
        retriever=MagicMock(),
        board_provider=_Provider(cards),
        user_role="PM",
        proposal_embedder=_Boom(),
    )
    with caplog.at_level("WARNING"):
        for i in range(4):
            assert _propose(registry, f"Distinct task number {i} zeta").proposed_actions
    warnings = [r for r in caplog.records if "pre-embed unavailable" in r.getMessage()]
    assert len(warnings) == 1


def test_lazy_proposal_embedder_missing_key_falls_back(monkeypatch, caplog) -> None:
    from src.embedding import runtime

    runtime._cached_embedder.cache_clear()
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    cards = (CardSummary("c1", "Alpha beta gamma", "HIGH", "TODO", ""),)
    registry = build_default_tool_registry(
        retriever=MagicMock(),
        board_provider=_Provider(cards),
        user_role="PM",
        proposal_embedder=service._LazyProposalEmbedder(),
    )
    with caplog.at_level("WARNING"):
        for i in range(3):
            assert _propose(registry, f"Unique work item {i} omega").proposed_actions
    warnings = [r for r in caplog.records if "pre-embed unavailable" in r.getMessage()]
    assert len(warnings) == 1  # no per-proposal traceback spam
    assert all(r.exc_info is None for r in warnings)


def test_truncated_pagination_does_not_mark_all_cards_loaded(caplog) -> None:
    # Backend ignores offset and keeps returning page 1 with has_more=True.
    page = tuple(
        CardSummary(f"c{i}", f"Card {i} topic", "LOW", "TODO", "") for i in range(5)
    )
    provider = _Provider(
        pages=lambda off: CardSearchResult(cards=page, total_count=500, has_more=True)
    )
    registry = build_default_tool_registry(
        retriever=MagicMock(), board_provider=provider, user_role="PM"
    )
    with caplog.at_level("WARNING"):
        assert _propose(registry, "Sixth distinct widget").proposed_actions
        assert _propose(registry, "Seventh distinct gadget").proposed_actions
    assert any("truncated" in r.getMessage() for r in caplog.records)
    assert len(provider.calls) == 2  # first fetch: page + repeat -> stop; no refetch


def test_complete_pagination_is_not_flagged_truncated(caplog) -> None:
    def pages(off):
        cards = tuple(
            CardSummary(f"c{off + i}", f"Card {off + i} topic", "LOW", "TODO", "")
            for i in range(3)
        )
        return CardSearchResult(cards=cards, total_count=6, has_more=off == 0)

    provider = _Provider(pages=pages)
    registry = build_default_tool_registry(
        retriever=MagicMock(), board_provider=provider, user_role="PM"
    )
    with caplog.at_level("WARNING"):
        assert _propose(registry, "Seventh distinct gadget").proposed_actions
    assert provider.calls == [0, 3]
    assert not any("truncated" in r.getMessage() for r in caplog.records)


def test_runner_retriever_precheck_failure_runs_no_calls() -> None:
    from src.agent.runner import Limits, ModelReply, RequestContext, ToolCall, run

    class _FakeRetriever:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def search(self, query: str, *, board_id: str, top_k: int):
            self.calls.append(query)
            return ()

    class _RepeatedQueryModel:
        def complete(self, messages, *, tools=None, tool=None, timeout_seconds=30.0):
            return ModelReply(
                tool_calls=(
                    ToolCall("call_1", "search_board_documents", '{"query": "same"}'),
                    ToolCall("call_2", "search_board_documents", '{"query": "same"}'),
                )
            )

    retriever = _FakeRetriever()
    result = run(
        "question",
        context=RequestContext("req-r3", "11111111-1111-4111-8111-111111111111"),
        model=_RepeatedQueryModel(),
        retriever=retriever,
        limits=Limits(max_corrections=0),
    )
    assert result.reason_code == "repeated_query"
    assert retriever.calls == []


class _FakeAio:
    def __init__(self):
        self.closed = 0

    async def aclose(self):
        self.closed += 1


class _FakeClient:
    def __init__(self):
        self.aio = _FakeAio()
        self.sync_closed = 0

    def close(self):
        self.sync_closed += 1


def test_acquire_client_cleans_aio_of_stale_closed_loop_client() -> None:
    clients: list[_FakeClient] = []

    def factory(**kwargs):
        c = _FakeClient()
        clients.append(c)
        return c

    provider = GeminiLlmProvider(api_key="k", client_factory=factory, reuse_client=True)

    async def _acquire():
        return await provider._acquire_client(
            timeout_seconds=5.0, diagnostic=MagicMock()
        )

    first, _ = asyncio.run(_acquire())  # loop closes afterwards
    assert first is clients[0]
    second, _ = asyncio.run(_acquire())  # stale client from closed loop
    assert second is clients[1] and second is not first
    assert clients[0].sync_closed == 1
    assert clients[0].aio.closed == 1  # aio half is not leaked
    provider.close()
    assert clients[1].sync_closed == 1


def test_hnsw_ef_search_set_local_executed_before_query(monkeypatch) -> None:
    import psycopg

    from src.persistence import chunk_reader

    executed: list[str] = []
    cursor = MagicMock()
    cursor.execute.side_effect = lambda sql, *a: executed.append(str(sql))
    cursor.fetchall.return_value = []
    conn = MagicMock(spec=psycopg.Connection)
    conn.__enter__.return_value = conn
    conn.cursor.return_value.__enter__.return_value = cursor
    monkeypatch.setattr(
        chunk_reader, "open_connection", lambda storage: nullcontext(conn)
    )
    fingerprint = MagicMock()
    fingerprint.as_metadata.return_value = {}
    chunk_reader._fetch("SELECT 1", UUID(BOARD), fingerprint, None, hnsw_ef_search=77)
    assert executed[0] == "SET LOCAL hnsw.ef_search = 77;"
    assert executed[1] == "SELECT 1"

    executed.clear()
    chunk_reader._fetch("SELECT 2", UUID(BOARD), fingerprint, None)
    assert executed == ["SELECT 2"]
