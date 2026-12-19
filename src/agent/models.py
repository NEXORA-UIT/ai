from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BoardListSummary:
    id: str
    name: str
    status_group: str
    card_count: int


@dataclass(frozen=True, slots=True)
class BoardSummary:
    board_id: str
    title: str
    total_cards: int
    overdue_cards: int
    status_counts: dict[str, int]
    lists: tuple[BoardListSummary, ...]


@dataclass(frozen=True, slots=True)
class CardSummary:
    id: str
    title: str
    priority: str
    status_group: str
    list_name: str
    due_date: str | None = None
    is_overdue: bool = False
    card_key: str | None = None
    list_id: str | None = None
    updated_at: str | None = None


@dataclass(frozen=True, slots=True)
class CardSearchResult:
    cards: tuple[CardSummary, ...]
    total_count: int
    has_more: bool
