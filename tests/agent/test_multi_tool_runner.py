from __future__ import annotations

import json

from src.agent.board_tools import (
    SEARCH_CARDS_TOOL_NAME,
    SUMMARY_TOOL_NAME,
    format_board_summary,
    format_card_search_result,
    search_cards_tool_schema,
    summary_tool_schema,
    validate_search_cards_args,
)
from src.agent.models import (
    BoardListSummary,
    BoardSummary,
    CardSearchResult,
    CardSummary,
)
from src.agent.runner import (
    Message,
    ModelReply,
    RequestContext,
    ToolCall,
    run,
)
from src.agent.tool_registry import ToolExecutionResult, ToolRegistry

TEST_BOARD_ID = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
CONTEXT = RequestContext("multi-tool-test", TEST_BOARD_ID)


class FakeScriptedModel:
    def __init__(self, *replies: ModelReply) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[Message, ...]] = []

    def complete(self, messages, *, tools=None, tool=None) -> ModelReply:
        self.calls.append(messages)
        assert self.replies, "No more replies configured"
        return self.replies.pop(0)


def _build_test_registry(
    summary: BoardSummary | None = None,
    card_result: CardSearchResult | None = None,
) -> ToolRegistry:
    registry = ToolRegistry()

    if summary is not None:
        registry.register(
            SUMMARY_TOOL_NAME,
            lambda limits: summary_tool_schema(),
            lambda ctx, args, limits: ToolExecutionResult(
                content=format_board_summary(summary)
            ),
        )

    if card_result is not None:

        def _handle_search(ctx, args, limits):
            validate_search_cards_args(args, max_query_chars=limits.max_query_chars)
            content, cards = format_card_search_result(card_result)
            return ToolExecutionResult(
                content=content,
                evidence_cards=cards,
                is_empty_result=card_result.total_count == 0,
            )

        registry.register(
            SEARCH_CARDS_TOOL_NAME,
            lambda limits: search_cards_tool_schema(limits.max_query_chars),
            _handle_search,
        )

    return registry


def test_runner_board_summary_answers_without_document_citations() -> None:
    summary = BoardSummary(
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
    registry = _build_test_registry(summary=summary)

    model = FakeScriptedModel(
        ModelReply(tool_calls=(ToolCall("call_1", SUMMARY_TOOL_NAME, "{}"),)),
        ModelReply(text="Board có tổng cộng 10 thẻ, 2 thẻ quá hạn và 4 thẻ đang làm."),
    )

    result = run(
        "Cho tôi biết tổng quan về Board hiện tại",
        CONTEXT,
        model=model,
        tool_registry=registry,
    )

    assert result.status == "answered"
    assert result.reason_code == "answered"
    assert result.answer is not None
    assert "10 thẻ" in result.answer
    assert len(result.citations) == 0
    assert len(result.referenced_cards) == 0


def test_runner_card_search_answers_with_card_references() -> None:
    card1 = CardSummary(
        id="c1",
        title="Fix login authentication",
        priority="HIGH",
        status_group="IN_PROGRESS",
        list_name="Developing",
        due_date="2026-11-12T10:00:00Z",
        is_overdue=False,
    )
    card2 = CardSummary(
        id="c2",
        title="Setup CI/CD deployment pipeline",
        priority="MEDIUM",
        status_group="IN_PROGRESS",
        list_name="Developing",
        due_date="2026-11-01T10:00:00Z",
        is_overdue=True,
    )
    search_result = CardSearchResult(
        cards=(card1, card2), total_count=2, has_more=False
    )
    registry = _build_test_registry(card_result=search_result)

    model = FakeScriptedModel(
        ModelReply(
            tool_calls=(
                ToolCall(
                    "call_1",
                    SEARCH_CARDS_TOOL_NAME,
                    json.dumps({"query": "pipeline"}),
                ),
            )
        ),
        ModelReply(text="Tìm thấy 2 thẻ liên quan: [C1] và thẻ quá hạn [C2]."),
    )

    result = run(
        "Tìm các thẻ liên quan đến pipeline",
        CONTEXT,
        model=model,
        tool_registry=registry,
    )

    assert result.status == "answered"
    assert len(result.referenced_cards) == 2
    assert result.referenced_cards[0].label == "[C1]"
    assert result.referenced_cards[0].card_id == "c1"
    assert result.referenced_cards[0].title == "Fix login authentication"
    assert result.referenced_cards[1].label == "[C2]"
    assert result.referenced_cards[1].card_id == "c2"
    assert result.referenced_cards[1].title == "Setup CI/CD deployment pipeline"


def test_runner_empty_card_search_allows_negative_answer() -> None:
    empty_result = CardSearchResult(cards=(), total_count=0, has_more=False)
    registry = _build_test_registry(card_result=empty_result)

    model = FakeScriptedModel(
        ModelReply(
            tool_calls=(
                ToolCall(
                    "call_1",
                    SEARCH_CARDS_TOOL_NAME,
                    json.dumps({"query": "nonexistent"}),
                ),
            )
        ),
        ModelReply(text="Không tìm thấy thẻ nào phù hợp với từ khóa 'nonexistent'."),
    )

    result = run(
        "Tìm thẻ nonexistent",
        CONTEXT,
        model=model,
        tool_registry=registry,
    )

    assert result.status == "answered"
    assert result.answer is not None
    assert "Không tìm thấy thẻ nào" in result.answer
    assert len(result.referenced_cards) == 0


def test_runner_rejects_hallucinated_card_reference() -> None:
    card1 = CardSummary(
        id="c1",
        title="Fix login authentication",
        priority="HIGH",
        status_group="IN_PROGRESS",
        list_name="Developing",
        due_date="2026-11-12T10:00:00Z",
        is_overdue=False,
    )
    search_result = CardSearchResult(cards=(card1,), total_count=1, has_more=False)
    registry = _build_test_registry(card_result=search_result)

    model = FakeScriptedModel(
        ModelReply(tool_calls=(ToolCall("call_1", SEARCH_CARDS_TOOL_NAME, "{}"),)),
        ModelReply(text="Thẻ tìm được là [C1] và [C99]."),
    )

    result = run(
        "Tìm thẻ",
        CONTEXT,
        model=model,
        tool_registry=registry,
    )

    assert result.status == "invalid_citation"


def test_runner_multi_tool_deduping_by_tool_and_normalized_args() -> None:
    summary = BoardSummary(
        board_id=TEST_BOARD_ID,
        title="Sprint 3",
        total_cards=5,
        overdue_cards=0,
        status_counts={"TODO": 5},
        lists=(),
    )
    registry = _build_test_registry(summary=summary)

    model = FakeScriptedModel(
        ModelReply(tool_calls=(ToolCall("call_1", SUMMARY_TOOL_NAME, "{}"),)),
        ModelReply(tool_calls=(ToolCall("call_2", SUMMARY_TOOL_NAME, "{}"),)),
    )

    result = run(
        "Cho tôi summary",
        CONTEXT,
        model=model,
        tool_registry=registry,
    )

    assert result.status == "budget_exhausted"
    assert result.reason_code == "repeated_query"
