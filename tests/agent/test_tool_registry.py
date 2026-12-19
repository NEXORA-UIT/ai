from __future__ import annotations

import json

import pytest

from src.agent.board_tools import (
    SEARCH_CARDS_TOOL_NAME,
    SUMMARY_TOOL_NAME,
    format_board_summary,
    format_card_search_result,
    search_cards_tool_schema,
    summary_tool_schema,
    validate_search_cards_args,
    validate_summary_args,
)
from src.agent.models import (
    BoardListSummary,
    BoardSummary,
    CardSearchResult,
    CardSummary,
)
from src.agent.runner import Limits, RequestContext
from src.agent.tool_registry import ToolExecutionResult, ToolRegistry
from src.agent.tools import InvalidArguments

TEST_BOARD_ID = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
CONTEXT = RequestContext("test-req", TEST_BOARD_ID)
LIMITS = Limits()


class FakeBoardProvider:
    def __init__(self) -> None:
        self.summary = BoardSummary(
            board_id=TEST_BOARD_ID,
            title="Sprint 3 - Core Features",
            total_cards=10,
            overdue_cards=2,
            status_counts={"TODO": 4, "IN_PROGRESS": 4, "DONE": 2},
            lists=(
                BoardListSummary("l1", "Backlog", "TODO", 4),
                BoardListSummary("l2", "Developing", "IN_PROGRESS", 4),
                BoardListSummary("l3", "Finished", "DONE", 2),
            ),
        )
        self.search_result = CardSearchResult(
            cards=(
                CardSummary(
                    id="c1",
                    title="Fix login authentication",
                    priority="HIGH",
                    status_group="IN_PROGRESS",
                    list_name="Developing",
                    due_date="2026-11-12T10:00:00Z",
                    is_overdue=False,
                ),
            ),
            total_count=1,
            has_more=False,
        )

    def get_board_summary(self, board_id: str) -> BoardSummary:
        assert board_id == TEST_BOARD_ID
        return self.summary

    def search_board_cards(
        self,
        board_id: str,
        *,
        query: str | None = None,
        status_group: str | None = None,
        priority: str | None = None,
        is_overdue: bool | None = None,
        limit: int = 20,
    ) -> CardSearchResult:
        assert board_id == TEST_BOARD_ID
        return self.search_result


def test_summary_tool_schema() -> None:
    schema = summary_tool_schema()
    assert schema["name"] == SUMMARY_TOOL_NAME
    params = schema["parameters"]
    assert isinstance(params, dict)
    assert params.get("additionalProperties") is False


def test_search_cards_tool_schema() -> None:
    schema = search_cards_tool_schema(max_query_chars=300)
    assert schema["name"] == SEARCH_CARDS_TOOL_NAME
    params = schema["parameters"]
    assert isinstance(params, dict)
    props = params["properties"]
    assert "query" in props
    assert props["status_group"]["enum"] == ["TODO", "IN_PROGRESS", "DONE"]
    assert props["priority"]["enum"] == ["LOW", "MEDIUM", "HIGH", "URGENT"]
    assert "is_overdue" in props
    assert "limit" in props


def test_validate_summary_args() -> None:
    validate_summary_args("{}")
    validate_summary_args("")
    validate_summary_args("   ")
    with pytest.raises(InvalidArguments):
        validate_summary_args('{"unexpected": 123}')


def test_validate_search_cards_args() -> None:
    args = validate_search_cards_args(
        json.dumps({"query": "auth", "priority": "HIGH", "is_overdue": False}),
        max_query_chars=100,
    )
    assert args["query"] == "auth"
    assert args["priority"] == "HIGH"
    assert args["is_overdue"] is False
    assert args["limit"] == 20

    with pytest.raises(InvalidArguments):
        validate_search_cards_args('{"priority": "SUPER_HIGH"}')

    with pytest.raises(InvalidArguments):
        validate_search_cards_args('{"status_group": "UNKNOWN"}')

    with pytest.raises(InvalidArguments):
        validate_search_cards_args('{"extra_field": "disallowed"}')


def test_format_board_summary() -> None:
    provider = FakeBoardProvider()
    formatted = format_board_summary(provider.summary)
    assert "Sprint 3 - Core Features" in formatted
    assert "Total Active Cards: 10" in formatted
    assert "Overdue Cards: 2" in formatted
    assert "Backlog" in formatted
    assert "listId:" not in formatted
    with_ids = format_board_summary(provider.summary, include_ids=True)
    assert "listId: l1" in with_ids


def test_format_card_search_result() -> None:
    provider = FakeBoardProvider()
    formatted, cards = format_card_search_result(provider.search_result)
    assert "[C1] Fix login authentication" in formatted
    assert "Developing" in formatted
    assert len(cards) == 1
    assert cards[0].id == "c1"

    empty_res = CardSearchResult(cards=(), total_count=0, has_more=False)
    empty_fmt, empty_cards = format_card_search_result(empty_res)
    assert "No cards found" in empty_fmt
    assert len(empty_cards) == 0


def test_tool_registry_registration_and_execution() -> None:
    provider = FakeBoardProvider()
    registry = ToolRegistry()

    registry.register(
        SUMMARY_TOOL_NAME,
        lambda limits: summary_tool_schema(),
        lambda ctx, args, limits: ToolExecutionResult(
            content=format_board_summary(provider.get_board_summary(ctx.board_id))
        ),
    )

    registry.register(
        SEARCH_CARDS_TOOL_NAME,
        lambda limits: search_cards_tool_schema(limits.max_query_chars),
        lambda ctx, args, limits: _handle_search_cards(provider, ctx, args, limits),
    )

    schemas = registry.get_schemas(LIMITS)
    assert len(schemas) == 2
    assert schemas[0]["name"] == SUMMARY_TOOL_NAME
    assert schemas[1]["name"] == SEARCH_CARDS_TOOL_NAME

    # Execute summary
    res_summary = registry.execute(SUMMARY_TOOL_NAME, "{}", CONTEXT, LIMITS)
    assert "Sprint 3 - Core Features" in res_summary.content
    assert not res_summary.is_empty_result

    # Execute search cards
    res_search = registry.execute(
        SEARCH_CARDS_TOOL_NAME, '{"query": "login"}', CONTEXT, LIMITS
    )
    assert "[C1] Fix login authentication" in res_search.content
    assert len(res_search.evidence_cards) == 1
    assert not res_search.is_empty_result


def _handle_search_cards(
    provider: FakeBoardProvider,
    ctx: RequestContext,
    args: str,
    limits: Limits,
) -> ToolExecutionResult:
    parsed = validate_search_cards_args(args, max_query_chars=limits.max_query_chars)
    search_res = provider.search_board_cards(
        ctx.board_id,
        query=parsed.get("query"),
        status_group=parsed.get("status_group"),
        priority=parsed.get("priority"),
        is_overdue=parsed.get("is_overdue"),
        limit=parsed.get("limit", 20),
    )
    content, cards = format_card_search_result(search_res)
    return ToolExecutionResult(
        content=content,
        evidence_cards=cards,
        is_empty_result=search_res.total_count == 0,
    )
