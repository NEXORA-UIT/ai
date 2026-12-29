"""Tests for #24: psycopg_pool, OR tsvector, Gemini history/reuse, races, dedup."""

from __future__ import annotations

import asyncio
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from unittest.mock import MagicMock
from uuid import UUID

import httpx
import psycopg
import pytest
from google import genai

from src.agent.board_context_provider import MemberWorkloadItem
from src.agent.models import (
    BoardListSummary,
    BoardSummary,
    CardSearchResult,
    CardSummary,
)
from src.agent.proposal_tools import (
    build_proposed_action,
    check_duplicate_card,
    find_duplicate_card,
)
from src.agent.runner import Limits, Message, ModelReply, RequestContext, ToolCall
from src.agent.service import build_default_tool_registry, chat_with_agent
from src.embedding.config import (
    DEFAULT_DENSE_DIMENSION,
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    DEFAULT_NORMALIZE_EMBEDDINGS,
)
from src.persistence import postgres
from src.persistence.chunk_reader import build_or_tsquery
from src.persistence.document_storage import DocumentStorage
from src.providers.gemini.client import GeminiLlmProvider, _history
from src.providers.llm.budget import LlmBudget
from src.providers.llm.contracts import LlmRequest, ProviderFactory
from src.providers.llm.session import RequestLlmSession
from src.retrieval.hybrid import search_candidates
from src.retrieval.metadata import EmbeddingFingerprint
from src.retrieval.schemas import RetrievedChunk
from src.retrieval.sparse import search_sparse_with_stats

_BOARD_A = "11111111-1111-1111-1111-111111111111"
_FP = EmbeddingFingerprint(
    model_id=DEFAULT_MODEL_ID,
    model_revision=DEFAULT_MODEL_REVISION,
    dimension=DEFAULT_DENSE_DIMENSION,
    normalized=DEFAULT_NORMALIZE_EMBEDDINGS,
)


def _lexical_row(chunk_id: str, content: str, score: float) -> tuple[object, ...]:
    return (
        UUID(chunk_id),
        UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"),
        UUID(_BOARD_A),
        0,
        "spec.md",
        "internal://spec",
        content,
        1,
        0,
        len(content),
        score,
    )


def test_psycopg_pool_reused_and_caller_sql_errors_not_masked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_conn = MagicMock()
    created_pools: list[dict[str, object]] = []

    class _FakePool:
        def __init__(self, **kwargs):
            created_pools.append(kwargs)
            self.closed = False

        @contextmanager
        def connection(self):
            yield fake_conn

        def close(self):
            self.closed = True

    postgres.close_all_pools()
    monkeypatch.setattr(postgres, "ConnectionPool", _FakePool)
    try:
        storage = DocumentStorage(database_url="postgresql://user:pass@localhost/db")
        with storage.connection() as conn1:
            assert conn1 is fake_conn
        with postgres.open_connection(storage) as conn2:
            assert conn2 is fake_conn
        assert len(created_pools) == 1
        assert created_pools[0]["conninfo"] == "postgresql://user:pass@localhost/db"

        # Caller SQL errors (e.g., ForeignKeyViolation) must propagate untouched
        with pytest.raises(psycopg.errors.ForeignKeyViolation):
            with postgres.connection_context(
                database_url="postgresql://user:pass@localhost/db"
            ):
                raise psycopg.errors.ForeignKeyViolation("fk_board_id")
    finally:
        postgres.close_all_pools()


def test_sql_lexical_search_uses_or_tsquery_for_vietnamese_without_loading_corpus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = MagicMock()
    conn = MagicMock()
    cursor = MagicMock()
    chunk_id = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    cursor.fetchall.return_value = [
        _lexical_row(chunk_id, "Deadline đăng nhập sprint 3", 0.75)
    ]
    conn.__enter__.return_value = conn
    conn.cursor.return_value.__enter__.return_value = cursor
    storage.get_connection.return_value = conn

    def _forbid_corpus(*args, **kwargs):
        raise AssertionError("read_corpus_chunks must not be called in SQL mode")

    monkeypatch.setattr("src.retrieval.sparse.read_corpus_chunks", _forbid_corpus)

    vi_question = "Hôm nay deadline của task đăng nhập là khi nào?"
    tsq = build_or_tsquery(vi_question)
    assert " | " in tsq
    assert "deadline" in tsq
    # Common Vietnamese stopwords are filtered out of OR tsquery
    assert "của" not in tsq.split(" | ")
    assert "là" not in tsq.split(" | ")

    result = search_sparse_with_stats(
        vi_question,
        _BOARD_A,
        top_k=5,
        fingerprint=_FP,
        storage=storage,
        use_sql_lexical=True,
    )
    assert len(result.hits) == 1
    assert result.hits[0].source.chunk_id == chunk_id
    assert result.hits[0].sparse_score == pytest.approx(0.75)
    assert result.corpus_size is None
    sql, params = cursor.execute.call_args.args
    assert "to_tsvector('simple'" in sql
    assert "to_tsquery('simple'" in sql
    assert "plainto_tsquery" not in sql
    assert " | " in params["tsquery_text"]
    assert params["top_k"] == 5


def test_hybrid_search_enables_sql_lexical_for_postgres_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedder = MagicMock()
    embedder.model_name = DEFAULT_MODEL_ID
    embedder.revision = DEFAULT_MODEL_REVISION
    embedder.dimension = DEFAULT_DENSE_DIMENSION
    embedder.embed_texts.return_value = [[1.0] + [0.0] * (DEFAULT_DENSE_DIMENSION - 1)]

    dense_hit = RetrievedChunk(
        chunk_id="c-1",
        document_id="d-1",
        board_id=_BOARD_A,
        chunk_index=0,
        file_name="a.md",
        storage_key="k",
        content="a",
        page_number=None,
        start_offset=0,
        end_offset=1,
        cosine_distance=0.1,
    )
    monkeypatch.setattr(
        "src.retrieval.hybrid.search_by_vector", lambda *a, **k: [dense_hit]
    )
    captured: dict[str, object] = {}

    def _fake_sparse(*args, **kwargs):
        captured.update(kwargs)
        return MagicMock(hits=[], corpus_size=None)

    monkeypatch.setattr("src.retrieval.hybrid.search_sparse_with_stats", _fake_sparse)

    pg_storage = DocumentStorage(database_url="postgresql://localhost/test")
    search_candidates(
        "roadmap",
        _BOARD_A,
        candidate_k=10,
        embedder=embedder,
        storage=pg_storage,
    )
    assert captured.get("use_sql_lexical") is True


@pytest.mark.parametrize(
    ("existing_title", "new_title", "expected_severity"),
    [
        ("Sửa lỗi đăng nhập", "Sua loi dang nhap", "hard"),
        ("Fix login bug", "Sửa lỗi đăng nhập", "hard"),
        ("Thêm kiểm thử đăng nhập", "Add login test", "hard"),
        ("Fix payment gateway timeout bug in checkout", "Fix bug", "soft"),
        ("Cập nhật tài liệu", "Cấp quyền truy cập", None),
        ("Đăng nhập hệ thống", "Nhập kho hàng hóa", None),
        ("Tính năng khác biệt", "Tính năng fix", None),
        ("Tạo trang thanh toán", "Create payment page", None),
    ],
)
def test_duplicate_card_bilingual_phrases_and_no_false_positives(
    existing_title: str,
    new_title: str,
    expected_severity: str | None,
) -> None:
    existing = [CardSummary("card-1", existing_title, "HIGH", "TODO", "Backlog")]
    card, severity = check_duplicate_card(new_title, existing)
    assert severity == expected_severity
    assert (card is not None) is (expected_severity is not None)


def test_semantic_duplicate_uses_dynamic_vectors_cache_and_soft_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    existing = [
        CardSummary("card-1", "Implement OAuth2 SSO flow", "HIGH", "TODO", "Backlog"),
        CardSummary("card-2", "Design landing page hero", "LOW", "TODO", "Backlog"),
    ]
    vec_map = {
        "Implement OAuth2 SSO flow": [0.95, 0.05, 0.0],
        "Triển khai đăng nhập một lần cho doanh nghiệp": [0.94, 0.06, 0.0],
        "Design landing page hero": [0.0, 0.0, 1.0],
        "Write database backup runbook": [0.0, 1.0, 0.0],
    }
    embed_calls: list[list[str]] = []

    class _DynamicEmbedder:
        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            embed_calls.append(list(texts))
            return [vec_map.get(t, [0.1, 0.1, 0.1]) for t in texts]

    cache: dict[str, list[float]] = {}
    match = find_duplicate_card(
        "Triển khai đăng nhập một lần cho doanh nghiệp",
        existing,
        embedder=_DynamicEmbedder(),
        embedding_cache=cache,
    )
    assert match is not None
    assert match.id == "card-1"
    assert len(embed_calls) == 1

    # Second call with same cache should NOT re-embed existing titles
    action = build_proposed_action(
        '{"actionType":"CREATE_CARD","summary":"Add SSO",'
        '"payload":{"title":"Triển khai đăng nhập một lần cho doanh nghiệp"}}',
        proposal_index=1,
        board_lists=[BoardListSummary("list-1", "Backlog", "TODO", 0)],
        existing_cards=existing,
        members=[],
        embedder=_DynamicEmbedder(),
        embedding_cache=cache,
    )
    # Semantic-only match emits soft duplicateWarning rather than hard-rejecting
    assert "duplicateWarning" in action.payload_json
    assert "Implement OAuth2 SSO flow" in str(action.payload_json["duplicateWarning"])
    assert len(embed_calls) == 1  # 100% cache hit

    # Embedder failure degrades gracefully AND logs warning
    class _BrokenEmbedder:
        def embed_texts(self, texts: list[str]):
            raise RuntimeError("embedder offline")

    with caplog.at_level(logging.WARNING):
        assert (
            find_duplicate_card(
                "Completely unrelated card",
                existing,
                embedder=_BrokenEmbedder(),
            )
            is None
        )
    assert "Semantic duplicate check embedder failed" in caplog.text


def test_service_proposal_card_fetch_paginates_even_when_page0_already_cached() -> None:
    calls_seen: list[tuple[int, int]] = []
    cards_250 = tuple(
        CardSummary(f"card-{i}", f"Task number {i}", "MEDIUM", "TODO", "Backlog")
        for i in range(250)
    )

    class _ClampedBoardProvider:
        def get_board_summary(self, board_id: str):
            return BoardSummary(
                board_id=board_id,
                title="Sprint",
                total_cards=250,
                overdue_cards=0,
                status_counts={"TODO": 250},
                lists=(BoardListSummary("l1", "Todo", "TODO", 250),),
            )

        def search_board_cards(
            self,
            board_id: str,
            *,
            limit: int = 20,
            offset: int = 0,
            **kwargs,
        ):
            # Enforce the exact same 200-card clamp as HttpBoardDataProvider / BE#23
            clamped = min(max(limit, 1), 200)
            calls_seen.append((clamped, offset))
            subset = cards_250[offset : offset + clamped]
            return CardSearchResult(
                cards=subset,
                total_count=len(cards_250),
                has_more=(offset + len(subset)) < len(cards_250),
            )

    registry = build_default_tool_registry(
        retriever=MagicMock(),
        board_provider=_ClampedBoardProvider(),
        user_role="PM",
    )
    ctx = RequestContext("req-big", _BOARD_A)
    lim = Limits()
    # Pre-load first 50 cards into cards_by_id via search_board_cards first;
    # proposal pagination must NOT break early at offset=0!
    registry.execute("search_board_cards", '{"limit": 50}', ctx, lim)
    calls_seen.clear()

    res = registry.execute(
        "propose_board_action",
        '{"actionType":"CREATE_CARD","summary":"Dup",'
        '"payload":{"title":"Task number 240"}}',
        ctx,
        lim,
    )
    assert calls_seen == [(200, 0), (200, 200)]
    assert "duplicate_card" in res.content


def test_create_cards_batch_rolls_back_assigned_deltas_when_duplicate_skipped() -> None:
    existing = [CardSummary("card-1", "Fix login bug", "HIGH", "TODO", "Backlog")]
    member = MemberWorkloadItem(
        user_id="user-1",
        display_name="Alice",
        role="MEMBER",
        active_cards=4,
        overdue_cards=0,
        username="alice",
        specialty="backend",
        skills=("python",),
        max_active_cards=5,
    )
    # Item 1 is a hard duplicate (skipped); Item 2 must still receive user-1!
    args = (
        '{"actionType":"CREATE_CARDS_BATCH","summary":"Batch",'
        '"payload":{"items":['
        '{"title":"Fix login bug","suggestedAssigneeIds":["user-1"]},'
        '{"title":"Add payment webhook","suggestedAssigneeIds":["user-1"]}'
        "]}}"
    )
    action = build_proposed_action(
        args,
        proposal_index=1,
        board_lists=[BoardListSummary("l1", "Backlog", "TODO", 1)],
        existing_cards=existing,
        members=[member],
    )
    items = action.payload_json["items"]
    assert len(items) == 1
    assert items[0]["title"] == "Add payment webhook"
    assert items[0]["suggestedAssigneeIds"] == ["user-1"]
    assert not items[0].get("assignmentWarning")


def test_chat_with_agent_wires_proposal_embedder_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext

    monkeypatch.setattr(
        "src.persistence.board_index.board_kb_session",
        lambda *_a, **_k: nullcontext(),
    )
    embedded_batches: list[list[str]] = []

    class _SpyEmbedder:
        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            embedded_batches.append(list(texts))
            return [[0.95, 0.05] for _ in texts]

    class _BoardProv:
        def get_board_summary(self, board_id: str):
            return BoardSummary(
                board_id=board_id,
                title="Sprint",
                total_cards=1,
                overdue_cards=0,
                status_counts={"TODO": 1},
                lists=(BoardListSummary("l1", "Todo", "TODO", 1),),
            )

        def search_board_cards(
            self, board_id: str, *, limit: int = 20, offset: int = 0, **k
        ):
            return CardSearchResult(
                cards=(
                    CardSummary("c1", "Implement OAuth2 SSO", "HIGH", "TODO", "Todo"),
                ),
                total_count=1,
                has_more=False,
            )

    class _FakeModel:
        def __init__(self):
            self._replies = [
                ModelReply(
                    tool_calls=(
                        ToolCall(
                            "tc-1",
                            "propose_board_action",
                            '{"actionType":"CREATE_CARD","summary":"Add SSO",'
                            '"payload":{"title":"Triển khai đăng nhập một lần"}}',
                        ),
                    )
                ),
                ModelReply(text="Proposal created with duplicate warning."),
            ]

        def complete(self, messages, *, tools=None, tool=None):
            return self._replies.pop(0)

    res = chat_with_agent(
        "Create a card for SSO login on board",
        _BOARD_A,
        model=_FakeModel(),
        retriever=MagicMock(),
        board_provider=_BoardProv(),
        user_role="PM",
        proposal_embedder=_SpyEmbedder(),
    )
    assert res.status == "answered"
    assert len(embedded_batches) == 1
    assert len(res.proposed_actions) == 1
    assert "duplicateWarning" in res.proposed_actions[0].payload_json


def test_parallel_propose_and_summary_tools_are_thread_safe() -> None:
    barrier = threading.Barrier(3, timeout=3.0)

    class _ThreadSafeProvider:
        def get_board_summary(self, board_id: str):
            barrier.wait()
            return BoardSummary(
                board_id=board_id,
                title="Sprint",
                total_cards=1,
                overdue_cards=0,
                status_counts={"TODO": 1},
                lists=(BoardListSummary("l1", "Todo", "TODO", 1),),
            )

        def search_board_cards(
            self, board_id: str, *, limit: int = 20, offset: int = 0, **kwargs
        ):
            return CardSearchResult(cards=(), total_count=0, has_more=False)

    registry = build_default_tool_registry(
        retriever=MagicMock(),
        board_provider=_ThreadSafeProvider(),
        user_role="PM",
    )
    ctx = RequestContext("req-race", _BOARD_A)
    lim = Limits()

    def _call_summary():
        return registry.execute("get_board_summary", "{}", ctx, lim)

    def _call_propose(title: str):
        barrier.wait()
        return registry.execute(
            "propose_board_action",
            f'{{"actionType":"CREATE_CARD","summary":"Create {title}",'
            f'"payload":{{"title":"{title}"}}}}',
            ctx,
            lim,
        )

    with ThreadPoolExecutor(max_workers=3) as pool:
        f_sum = pool.submit(_call_summary)
        f_p1 = pool.submit(_call_propose, "Unique task alpha")
        f_p2 = pool.submit(_call_propose, "Unique task alpha")
        r_sum, r_p1, r_p2 = f_sum.result(), f_p1.result(), f_p2.result()

    assert "Sprint" in r_sum.content
    # Exactly one proposal succeeds; the concurrent duplicate is rejected!
    succeeded = [r for r in (r_p1, r_p2) if r.proposed_actions]
    rejected = [r for r in (r_p1, r_p2) if "duplicate_card" in r.content]
    assert len(succeeded) == 1
    assert len(rejected) == 1
    assert succeeded[0].proposed_actions[0].client_proposal_id == "prop-1"


def test_gemini_history_merges_consecutive_tool_responses_into_one_user_content():
    messages = (
        Message("user", "Check summary and cards"),
        Message(
            "assistant",
            "",
            tool_calls=(
                ToolCall("call-1", "get_board_summary", "{}"),
                ToolCall("call-2", "search_board_cards", '{"query":"auth"}'),
            ),
        ),
        Message("tool", '{"total": 5}', tool_call_id="call-1"),
        Message("tool", '{"cards": []}', tool_call_id="call-2"),
    )
    contents, _instructions = _history(messages)
    assert len(contents) == 3
    assert contents[0].role == "user"
    assert contents[1].role == "model"
    assert contents[2].role == "user"
    assert len(contents[2].parts) == 2
    assert contents[2].parts[0].function_response.name == "get_board_summary"
    assert contents[2].parts[1].function_response.name == "search_board_cards"


def test_gemini_client_reuse_across_session_turns_and_separate_asyncio_runs() -> None:
    created_clients = []

    async def _handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": "OK"}]},
                        "finishReason": "STOP",
                    }
                ]
            },
        )

    def _factory(**kwargs):
        options = kwargs["http_options"].model_copy(deep=True)
        options.client_args = {"trust_env": False}
        options.async_client_args = {
            "trust_env": False,
            "transport": httpx.MockTransport(_handle),
        }
        client = genai.Client(**{**kwargs, "http_options": options})
        created_clients.append(client)
        return client

    req = LlmRequest("agent", (Message("user", "Hi"),))

    # 1. Multi-turn RequestLlmSession reuses a single genai.Client and closes on exit
    provider = GeminiLlmProvider(
        api_key="test-key", client_factory=_factory, reuse_client=True
    )
    with RequestLlmSession(
        ProviderFactory("gemini", lambda: provider), budget=LlmBudget(30.0)
    ) as session:
        assert session.complete(req).text == "OK"
        assert session.complete(req).text == "OK"
        assert len(created_clients) == 1
    assert created_clients[0]._api_client._async_httpx_client.is_closed

    # 2. Separate asyncio.run() calls do NOT raise RuntimeError: Event loop is closed
    provider2 = GeminiLlmProvider(
        api_key="test-key", client_factory=_factory, reuse_client=True
    )
    assert asyncio.run(provider2.generate(req, timeout_seconds=10.0)).text == "OK"
    assert asyncio.run(provider2.generate(req, timeout_seconds=10.0)).text == "OK"
    provider2.close()
