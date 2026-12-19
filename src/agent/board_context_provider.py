"""Provider-neutral read-only Board context models (quick notes & workload)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class BoardContextToolError(RuntimeError):
    """Safe typed failure raised by Board context providers or tool validation."""

    def __init__(self, code: str, safe_message: str) -> None:
        self.code = code
        self.safe_message = safe_message
        super().__init__(safe_message)


@dataclass(frozen=True)
class QuickNoteItem:
    id: str
    content: str
    title: str | None = None
    updated_at: str | None = None
    author_name: str | None = None


@dataclass(frozen=True)
class QuickNotesResult:
    board_id: str
    items: tuple[QuickNoteItem, ...]
    total_count: int = 0
    truncated: bool = False


@dataclass(frozen=True)
class MemberWorkloadItem:
    user_id: str
    display_name: str
    role: str
    active_cards: int
    overdue_cards: int
    username: str | None = None
    specialty: str | None = None
    skills: tuple[str, ...] = ()
    max_active_cards: int | None = None
    headline: str | None = None
    user_skills: tuple[str, ...] = ()


@dataclass(frozen=True)
class MembersWorkloadResult:
    board_id: str
    members: tuple[MemberWorkloadItem, ...]


class BoardContextProvider(Protocol):
    def get_quick_notes(
        self,
        board_id: str,
        *,
        query: str | None = None,
        limit: int = 20,
    ) -> QuickNotesResult: ...

    def get_members_workload(self, board_id: str) -> MembersWorkloadResult: ...
