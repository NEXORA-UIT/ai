from __future__ import annotations

from dataclasses import dataclass
from typing import Any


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
    is_placeholder: bool = False


@dataclass(frozen=True, slots=True)
class CardSearchResult:
    cards: tuple[CardSummary, ...]
    total_count: int
    has_more: bool


@dataclass(frozen=True, slots=True)
class CardAttachmentMeta:
    id: str
    file_name: str
    file_size: int
    mime_type: str
    uploaded_by_name: str
    created_at: str


@dataclass(frozen=True, slots=True)
class CardTaskItem:
    id: str
    title: str
    is_completed: bool
    position: float


@dataclass(frozen=True, slots=True)
class CardDependencyItem:
    id: str
    card_id: str
    card_key: str | None
    title: str
    status_group: str


@dataclass(frozen=True, slots=True)
class CardLabelItem:
    id: str
    name: str
    color: str | None = None


@dataclass(frozen=True, slots=True)
class CardAssigneeDetail:
    user_id: str
    display_name: str
    username: str | None = None
    role: str | None = None


@dataclass(frozen=True, slots=True)
class CardGitActivityBrief:
    id: str
    repository: str
    kind: str
    identifier: str
    title: str
    author: str | None = None
    branch: str | None = None
    state: str | None = None
    url: str | None = None
    timestamp: str | None = None


@dataclass(frozen=True, slots=True)
class CardDetail:
    board_id: str
    id: str
    card_key: str | None
    title: str
    description: str | None
    priority: str
    status_group: str
    list_id: str | None
    list_name: str
    start_date: str | None
    due_date: str | None
    archived_at: str | None
    updated_at: str | None
    is_overdue: bool
    assignees: tuple[CardAssigneeDetail, ...] = ()
    labels: tuple[CardLabelItem, ...] = ()
    tasks: tuple[CardTaskItem, ...] = ()
    dependencies: tuple[CardDependencyItem, ...] = ()
    attachments_meta: tuple[CardAttachmentMeta, ...] = ()
    git_activities: tuple[CardGitActivityBrief, ...] = ()


@dataclass(frozen=True, slots=True)
class CardCommentItem:
    id: str
    content: str
    author_id: str
    author_name: str
    metadata: dict[str, Any] | None
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class CardCommentsResult:
    board_id: str
    card_id: str
    comments: tuple[CardCommentItem, ...]
    total_count: int
    has_more: bool


@dataclass(frozen=True, slots=True)
class CardActivityItem:
    id: str
    action: str
    actor_id: str
    actor_name: str
    details: dict[str, Any] | None
    created_at: str


@dataclass(frozen=True, slots=True)
class CardActivityResult:
    board_id: str
    card_id: str
    items: tuple[CardActivityItem, ...]
    total_count: int
    has_more: bool


@dataclass(frozen=True, slots=True)
class BoardPlaybook:
    board_id: str
    playbook_template: str | None
    playbook_markdown: str | None


@dataclass(frozen=True, slots=True)
class CardAttachmentContent:
    file_name: str
    mime_type: str
    content_bytes: bytes


@dataclass(frozen=True, slots=True)
class BoardEvidenceSource:
    key: str
    board_id: str
    title: str
