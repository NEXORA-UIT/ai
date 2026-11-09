from __future__ import annotations

from typing import Any

import pytest

from src.agent.postgres_board_provider import PostgresBoardDataProvider


class FakeCursor:
    def __init__(
        self,
        executions: list[tuple[Any, list[Any]]] | None = None,
    ) -> None:
        self.executions = list(executions) if executions is not None else []
        self.current_fetchone: Any = None
        self.current_fetchall: list[Any] = []
        self.executed_queries: list[tuple[str, Any]] = []

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(self, *args: Any) -> None:
        pass

    def execute(self, query: str, params: Any = None) -> FakeCursor:
        self.executed_queries.append((query, params))
        if self.executions:
            self.current_fetchone, self.current_fetchall = self.executions.pop(0)
        else:
            self.current_fetchone, self.current_fetchall = None, []
        return self

    def fetchone(self) -> Any:
        return self.current_fetchone

    def fetchall(self) -> list[Any]:
        return self.current_fetchall


class FakeConnection:
    def __init__(self, cursor_instance: FakeCursor) -> None:
        self.cursor_instance = cursor_instance
        self.opened = False
        self.closed = False

    def __enter__(self) -> FakeConnection:
        self.opened = True
        return self

    def __exit__(self, *args: Any) -> None:
        self.closed = True

    def cursor(self) -> FakeCursor:
        return self.cursor_instance


def test_get_board_summary_success(monkeypatch: pytest.MonkeyPatch) -> None:
    board_cursor = FakeCursor(
        executions=[
            # 1. Fetch board
            (
                {
                    "id": "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
                    "name": "Sprint 3 - Core Features",
                },
                [],
            ),
            # 2. Fetch list summaries
            (
                None,
                [
                    {
                        "id": "l1",
                        "name": "Backlog",
                        "statusGroup": "TODO",
                        "card_count": 8,
                    },
                    {
                        "id": "l2",
                        "name": "Developing",
                        "statusGroup": "IN_PROGRESS",
                        "card_count": 12,
                    },
                    {
                        "id": "l3",
                        "name": "Finished",
                        "statusGroup": "DONE",
                        "card_count": 5,
                    },
                ],
            ),
            # 3. Fetch overdue count
            ({"overdue_count": 3}, []),
        ]
    )

    fake_conn = FakeConnection(board_cursor)
    monkeypatch.setattr(
        "src.agent.postgres_board_provider.psycopg.connect",
        lambda *args, **kwargs: fake_conn,
    )

    provider = PostgresBoardDataProvider("postgresql://dummy:5432/test")
    summary = provider.get_board_summary("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")

    assert summary.board_id == "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    assert summary.title == "Sprint 3 - Core Features"
    assert summary.total_cards == 25
    assert summary.overdue_cards == 3
    assert summary.status_counts == {"TODO": 8, "IN_PROGRESS": 12, "DONE": 5}
    assert len(summary.lists) == 3
    assert summary.lists[0].name == "Backlog"

    # Verify Prisma quoted identifiers in queries
    board_query = board_cursor.executed_queries[0][0]
    assert '"Board"' in board_query
    assert '"archivedAt" IS NULL' in board_query

    list_query = board_cursor.executed_queries[1][0]
    assert '"List"' in list_query
    assert '"Card"' in list_query
    assert '"statusGroup"' in list_query
    assert '"archivedAt" IS NULL' in list_query


def test_get_board_summary_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    board_cursor = FakeCursor(executions=[(None, [])])
    fake_conn = FakeConnection(board_cursor)
    monkeypatch.setattr(
        "src.agent.postgres_board_provider.psycopg.connect",
        lambda *args, **kwargs: fake_conn,
    )

    provider = PostgresBoardDataProvider("postgresql://dummy:5432/test")
    with pytest.raises(ValueError, match="not found or archived"):
        provider.get_board_summary("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")


def test_search_board_cards_with_filters(monkeypatch: pytest.MonkeyPatch) -> None:
    search_cursor = FakeCursor(
        executions=[
            # 1. Board check
            ({"id": "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"}, []),
            # 2. Card search
            (
                None,
                [
                    {
                        "id": "c1",
                        "title": "Fix login authentication",
                        "priority": "HIGH",
                        "statusGroup": "IN_PROGRESS",
                        "list_name": "Developing",
                        "dueDate": "2026-11-12T10:00:00Z",
                        "is_overdue": False,
                        "full_count": 1,
                    }
                ],
            ),
        ]
    )
    fake_conn = FakeConnection(search_cursor)
    monkeypatch.setattr(
        "src.agent.postgres_board_provider.psycopg.connect",
        lambda *args, **kwargs: fake_conn,
    )

    provider = PostgresBoardDataProvider("postgresql://dummy:5432/test")
    result = provider.search_board_cards(
        "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
        query="login",
        status_group="IN_PROGRESS",
        priority="HIGH",
        is_overdue=False,
        limit=10,
    )

    assert result.total_count == 1
    assert not result.has_more
    assert len(result.cards) == 1
    card = result.cards[0]
    assert card.id == "c1"
    assert card.title == "Fix login authentication"
    assert card.priority == "HIGH"
    assert card.status_group == "IN_PROGRESS"

    board_check_query, board_params = search_cursor.executed_queries[0]
    assert '"Board"' in board_check_query
    assert '"archivedAt" IS NULL' in board_check_query
    assert board_params["board_id"] == "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"

    query_str, params = search_cursor.executed_queries[1]
    assert '"Card"' in query_str
    assert '"List"' in query_str
    assert 'c."boardId" = %(board_id)s::uuid' in query_str
    assert 'c."archivedAt" IS NULL' in query_str
    assert 'c."deletedAt" IS NULL' in query_str
    assert 'ORDER BY c."position" ASC, c."createdAt" ASC, c."id" ASC' in query_str
    assert params["q_0"] == "%login%"
    assert params["status_group"] == "IN_PROGRESS"
    assert params["priority"] == "HIGH"


def test_search_board_cards_empty_result(monkeypatch: pytest.MonkeyPatch) -> None:
    search_cursor = FakeCursor(
        executions=[
            # 1. Board check (board exists and is active)
            ({"id": "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"}, []),
            # 2. Card search returns 0 matching cards
            (None, []),
        ]
    )
    fake_conn = FakeConnection(search_cursor)
    monkeypatch.setattr(
        "src.agent.postgres_board_provider.psycopg.connect",
        lambda *args, **kwargs: fake_conn,
    )

    provider = PostgresBoardDataProvider("postgresql://dummy:5432/test")
    result = provider.search_board_cards(
        "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
        query="nonexistent",
    )

    assert result.total_count == 0
    assert not result.has_more
    assert len(result.cards) == 0


def test_search_board_cards_board_not_found_or_archived(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    search_cursor = FakeCursor(
        executions=[
            # 1. Board check fails (None returned)
            (None, []),
        ]
    )
    fake_conn = FakeConnection(search_cursor)
    monkeypatch.setattr(
        "src.agent.postgres_board_provider.psycopg.connect",
        lambda *args, **kwargs: fake_conn,
    )

    provider = PostgresBoardDataProvider("postgresql://dummy:5432/test")
    with pytest.raises(ValueError, match="not found or archived"):
        provider.search_board_cards(
            "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
            query="test",
        )
