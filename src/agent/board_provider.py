from __future__ import annotations

from typing import Protocol, runtime_checkable

from src.agent.models import BoardSummary, CardSearchResult


@runtime_checkable
class BoardDataProvider(Protocol):
    """Protocol for fetching Board and Card operational data."""

    def get_board_summary(self, board_id: str) -> BoardSummary:
        """Fetch high-level board summary metrics (card counts, overdue, lists)."""
        ...

    def search_board_cards(
        self,
        board_id: str,
        *,
        query: str | None = None,
        status_group: str | None = None,
        priority: str | None = None,
        is_overdue: bool | None = None,
        due_from: str | None = None,
        due_to: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> CardSearchResult:
        """Search and filter board cards within the designated board."""
        ...
