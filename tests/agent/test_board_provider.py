from __future__ import annotations

from src.agent.board_provider import BoardDataProvider
from src.agent.models import (
    BoardListSummary,
    BoardSummary,
    CardSearchResult,
    CardSummary,
)


class FakeBoardDataProvider:
    def __init__(self) -> None:
        self.summary = BoardSummary(
            board_id="11111111-1111-1111-1111-111111111111",
            title="Sprint 3 - Core Features",
            total_cards=25,
            overdue_cards=3,
            status_counts={"TODO": 8, "IN_PROGRESS": 12, "DONE": 5},
            lists=(
                BoardListSummary(
                    id="l1",
                    name="Backlog",
                    status_group="TODO",
                    card_count=8,
                ),
                BoardListSummary(
                    id="l2",
                    name="In Dev",
                    status_group="IN_PROGRESS",
                    card_count=12,
                ),
                BoardListSummary(
                    id="l3",
                    name="Done",
                    status_group="DONE",
                    card_count=5,
                ),
            ),
        )
        self.search_result = CardSearchResult(
            cards=(
                CardSummary(
                    id="c1",
                    title="Fix login bug",
                    priority="HIGH",
                    status_group="IN_PROGRESS",
                    list_name="In Dev",
                    due_date="2026-11-10T12:00:00Z",
                    is_overdue=False,
                ),
            ),
            total_count=1,
            has_more=False,
        )

    def get_board_summary(self, board_id: str) -> BoardSummary:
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
        return self.search_result


def test_board_data_provider_protocol_conformance() -> None:
    provider: BoardDataProvider = FakeBoardDataProvider()
    summary = provider.get_board_summary("11111111-1111-1111-1111-111111111111")
    assert summary.board_id == "11111111-1111-1111-1111-111111111111"
    assert summary.total_cards == 25
    assert len(summary.lists) == 3
    assert summary.status_counts["DONE"] == 5

    res = provider.search_board_cards(
        "11111111-1111-1111-1111-111111111111",
        query="Fix",
    )
    assert res.total_count == 1
    assert not res.has_more
    assert len(res.cards) == 1
    assert res.cards[0].title == "Fix login bug"
