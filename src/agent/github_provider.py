"""Provider-neutral read-only GitHub repository models and protocol."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class GitHubToolError(RuntimeError):
    """Safe typed failure raised by GitHub provider or tool validation."""

    def __init__(self, code: str, safe_message: str) -> None:
        self.code = code
        self.safe_message = safe_message
        super().__init__(safe_message)


@dataclass(frozen=True)
class GitHubRepoSummary:
    repository: str
    default_branch: str
    webhook_status: str
    is_active: bool
    last_synced_at: str | None = None


@dataclass(frozen=True)
class GitHubTreeEntry:
    path: str
    type: str


@dataclass(frozen=True)
class GitHubRepoOverview:
    board_id: str
    repository: str
    branch: str
    path: str
    truncated: bool
    entries: tuple[GitHubTreeEntry, ...]


@dataclass(frozen=True)
class GitHubFileSlice:
    board_id: str
    repository: str
    branch: str
    path: str
    content: str
    start_line: int | None = None
    end_line: int | None = None
    truncated: bool = False
    url: str | None = None


@dataclass(frozen=True)
class GitHubActivityItem:
    repository: str
    kind: str
    identifier: str
    title: str
    author: str | None = None
    branch: str | None = None
    state: str | None = None
    url: str | None = None
    timestamp: str | None = None


@dataclass(frozen=True)
class GitHubActivityResult:
    board_id: str
    repository: str | None
    items: tuple[GitHubActivityItem, ...]


@dataclass(frozen=True)
class GitHubPullDiff:
    board_id: str
    repo: str
    pull_number: int
    title: str
    state: str | None
    url: str | None
    diff_text: str
    truncated: bool = False


class GitHubDataProvider(Protocol):
    def list_active_repos(self, board_id: str) -> tuple[GitHubRepoSummary, ...]: ...

    def get_repo_tree(
        self, board_id: str, repo: str, *, path: str = ""
    ) -> GitHubRepoOverview: ...

    def read_repo_file(
        self,
        board_id: str,
        repo: str,
        path: str,
        *,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> GitHubFileSlice: ...

    def get_recent_activity(
        self,
        board_id: str,
        *,
        repo: str | None = None,
        limit: int = 20,
    ) -> GitHubActivityResult: ...
