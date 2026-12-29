"""Tests for #24: psycopg_pool, SQL tsvector lexical search, semantic duplicates."""

from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import MagicMock
from uuid import UUID

import pytest

from src.agent.models import BoardListSummary, CardSearchResult, CardSummary
from src.agent.proposal_tools import build_proposed_action, find_duplicate_card
from src.agent.runner import Limits, RequestContext
from src.agent.service import build_default_tool_registry
from src.embedding.config import (
    DEFAULT_DENSE_DIMENSION,
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    DEFAULT_NORMALIZE_EMBEDDINGS,
)
from src.persistence import postgres
from src.persistence.document_storage import DocumentStorage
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


def test_psycopg_pool_is_used_by_connection_context_and_document_storage(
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
        # Pool is reused across calls for the same URL
        assert len(created_pools) == 1
        assert created_pools[0]["conninfo"] == "postgresql://user:pass@localhost/db"
    finally:
        postgres.close_all_pools()


def test_sql_lexical_search_uses_tsvector_without_loading_corpus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = MagicMock()
    conn = MagicMock()
    cursor = MagicMock()
    chunk_id = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    cursor.fetchall.return_value = [
        _lexical_row(chunk_id, "Authentication timeout fix", 0.75)
    ]
    conn.__enter__.return_value = conn
    conn.cursor.return_value.__enter__.return_value = cursor
    storage.connection = None
    storage.get_connection.return_value = conn

    def _forbid_corpus(*args, **kwargs):
        raise AssertionError("read_corpus_chunks must not be called in SQL mode")

    monkeypatch.setattr("src.retrieval.sparse.read_corpus_chunks", _forbid_corpus)

    result = search_sparse_with_stats(
        "authentication timeout",
        _BOARD_A,
        top_k=5,
        fingerprint=_FP,
        storage=storage,
        use_sql_lexical=True,
    )
    assert len(result.hits) == 1
    assert result.hits[0].source.chunk_id == chunk_id
    assert result.hits[0].sparse_score == pytest.approx(0.75)
    sql, params = cursor.execute.call_args.args
    assert "to_tsvector('simple'" in sql
    assert "plainto_tsquery('simple'" in sql
    assert params["query_text"] == "authentication timeout"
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
        return MagicMock(hits=[], corpus_size=0)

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
    ("existing_title", "new_title", "expected_match"),
    [
        ("Sửa lỗi đăng nhập", "Sua loi dang nhap", True),
        ("Fix login bug", "Sửa lỗi đăng nhập", True),
        ("Tạo trang thanh toán", "Create payment page", False),
        ("Cập nhật tài liệu API", "Update API documentation", False),
        ("Thêm kiểm thử đăng nhập", "Add login test", True),
    ],
)
def test_find_duplicate_card_bilingual_diacritics_and_synonyms(
    existing_title: str,
    new_title: str,
    expected_match: bool,
) -> None:
    existing = [CardSummary("card-1", existing_title, "HIGH", "TODO", "Backlog")]
    match = find_duplicate_card(new_title, existing)
    assert (match is not None) is expected_match


def test_find_duplicate_card_semantic_embedding_similarity_and_fallback() -> None:
    existing = [
        CardSummary("card-1", "Implement OAuth2 SSO flow", "HIGH", "TODO", "Backlog"),
        CardSummary("card-2", "Design landing page hero", "LOW", "TODO", "Backlog"),
    ]

    class _FakeEmbedder:
        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            # Query matches card-1 semantically, orthogonal to card-2
            return [
                [0.95, 0.05, 0.0],
                [0.94, 0.06, 0.0],
                [0.0, 0.0, 1.0],
            ]

    match = find_duplicate_card(
        "Triển khai đăng nhập một lần cho doanh nghiệp",
        existing,
        embedder=_FakeEmbedder(),
    )
    assert match is not None
    assert match.id == "card-1"

    # Embedder failure degrades gracefully to lexical check without crashing
    class _BrokenEmbedder:
        def embed_texts(self, texts: list[str]):
            raise RuntimeError("embedder offline")

    assert (
        find_duplicate_card(
            "Completely unrelated card",
            existing,
            embedder=_BrokenEmbedder(),
        )
        is None
    )

    # build_proposed_action forwards embedder and raises duplicate_card
    args = (
        '{"actionType":"CREATE_CARD","summary":"Add SSO",'
        '"payload":{"title":"Triển khai đăng nhập một lần cho doanh nghiệp"}}'
    )
    with pytest.raises(ValueError, match="Similar card already exists"):
        build_proposed_action(
            args,
            proposal_index=1,
            board_lists=[BoardListSummary("list-1", "Backlog", "TODO", 0)],
            existing_cards=existing,
            members=[],
            embedder=_FakeEmbedder(),
        )


def test_service_proposal_card_fetch_expands_past_initial_200_cap() -> None:
    limits_seen: list[int] = []
    cards_250 = tuple(
        CardSummary(f"card-{i}", f"Task number {i}", "MEDIUM", "TODO", "Backlog")
        for i in range(250)
    )

    class _BigBoardProvider:
        def get_board_summary(self, board_id: str):
            return MagicMock(
                board_id=board_id,
                lists=(BoardListSummary("l1", "Todo", "TODO", 0),),
            )

        def search_board_cards(self, board_id: str, *, limit: int = 20, **kwargs):
            limits_seen.append(limit)
            subset = cards_250[:limit]
            return CardSearchResult(
                cards=subset,
                total_count=len(cards_250),
                has_more=len(subset) < len(cards_250),
            )

    registry = build_default_tool_registry(
        retriever=MagicMock(),
        board_provider=_BigBoardProvider(),
        user_role="PM",
    )
    # Try to create a duplicate of card #240 (beyond the old 200 cap)
    res = registry.execute(
        "propose_board_action",
        '{"actionType":"CREATE_CARD","summary":"Dup",'
        '"payload":{"title":"Task number 240"}}',
        RequestContext("req-big", _BOARD_A),
        Limits(),
    )
    assert limits_seen == [200, 250]
    assert "duplicate_card" in res.content
