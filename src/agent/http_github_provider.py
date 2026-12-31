"""HTTP adapter for Backend internal read-only GitHub APIs."""

from __future__ import annotations

import math
import os
from types import TracebackType
from typing import Any, Self

import httpx

from src.agent.github_provider import (
    GitHubActivityItem,
    GitHubActivityResult,
    GitHubDataProvider,
    GitHubFileSlice,
    GitHubPullDiff,
    GitHubRepoOverview,
    GitHubRepoSummary,
    GitHubToolError,
    GitHubTreeEntry,
)
from src.agent.tools import check_board_scope

DEFAULT_TIMEOUT_SECONDS = 10.0


class HttpGitHubDataProvider(GitHubDataProvider):
    """Read-only client using Backend's X-Internal-Service-Key contract."""

    def __init__(
        self,
        base_url: str,
        service_key: str,
        timeout_seconds: float | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url is required")
        if not isinstance(service_key, str) or not service_key.strip():
            raise ValueError("service_key is required")

        resolved_timeout = timeout_seconds
        if resolved_timeout is None:
            raw_timeout = os.environ.get("BACKEND_INTERNAL_TIMEOUT_SECONDS")
            if raw_timeout and raw_timeout.strip():
                try:
                    parsed_timeout = float(raw_timeout.strip())
                    if math.isfinite(parsed_timeout) and parsed_timeout > 0:
                        resolved_timeout = parsed_timeout
                    else:
                        resolved_timeout = DEFAULT_TIMEOUT_SECONDS
                except ValueError:
                    resolved_timeout = DEFAULT_TIMEOUT_SECONDS
            else:
                resolved_timeout = DEFAULT_TIMEOUT_SECONDS

        self._client = httpx.Client(
            base_url=base_url.strip().rstrip("/"),
            headers={
                "X-Internal-Service-Key": service_key.strip(),
                "Accept": "application/json",
            },
            timeout=resolved_timeout,
            transport=transport,
            follow_redirects=False,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def _get(
        self,
        endpoint: str,
        board_id: str,
        params: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        try:
            response = self._client.get(endpoint, params=params)
        except httpx.TimeoutException as exc:
            raise GitHubToolError(
                "timeout", "GitHub backend request timed out."
            ) from exc
        except httpx.RequestError as exc:
            raise GitHubToolError(
                "unavailable", "GitHub backend service is unavailable."
            ) from exc

        if response.status_code in (401, 403):
            raise GitHubToolError(
                "revoked",
                "GitHub connection authorization failed or was revoked.",
            )
        if response.status_code == 404:
            raise GitHubToolError(
                "not_found", "Requested GitHub resource was not found."
            )
        if response.status_code == 413:
            raise GitHubToolError(
                "file_too_large", "Requested file exceeds the allowed size limit."
            )
        if response.status_code == 429:
            raise GitHubToolError(
                "rate_limit", "GitHub API rate limit reached. Try again later."
            )
        if not response.is_success:
            raise GitHubToolError(
                "unavailable", "GitHub backend service returned an error."
            )

        try:
            data = response.json()
        except Exception as exc:
            raise GitHubToolError(
                "unavailable", "GitHub backend returned an invalid response."
            ) from exc

        if not isinstance(data, dict):
            raise GitHubToolError(
                "unavailable", "GitHub backend returned an invalid response."
            )

        check_board_scope(data.get("board_id"), board_id)
        return data

    def list_active_repos(self, board_id: str) -> tuple[GitHubRepoSummary, ...]:
        data = self._get(
            f"/api/v1/internal/boards/{board_id}/github/repos",
            board_id=board_id,
        )
        raw_repos = data.get("repos")
        if not isinstance(raw_repos, list):
            raise GitHubToolError(
                "unavailable", "GitHub backend returned an invalid response."
            )
        repos: list[GitHubRepoSummary] = []
        for entry in raw_repos:
            if not isinstance(entry, dict):
                continue
            repo_name = entry.get("repository")
            is_active = bool(entry.get("is_active", False))
            if not is_active or not isinstance(repo_name, str) or not repo_name.strip():
                continue
            repos.append(
                GitHubRepoSummary(
                    repository=repo_name.strip(),
                    default_branch=str(entry.get("default_branch") or "main"),
                    webhook_status=str(entry.get("webhook_status") or "LOCAL_SKIPPED"),
                    is_active=True,
                    last_synced_at=(
                        str(entry["last_synced_at"])
                        if entry.get("last_synced_at") is not None
                        else None
                    ),
                )
            )
        return tuple(repos)

    def get_repo_tree(
        self, board_id: str, repo: str, *, path: str = ""
    ) -> GitHubRepoOverview:
        params: dict[str, str] = {"repo": repo}
        if path:
            params["path"] = path
        data = self._get(
            f"/api/v1/internal/boards/{board_id}/github/tree",
            board_id=board_id,
            params=params,
        )
        raw_entries = data.get("entries")
        if not isinstance(raw_entries, list):
            raise GitHubToolError(
                "unavailable", "GitHub backend returned an invalid response."
            )
        entries = tuple(
            GitHubTreeEntry(
                path=str(item["path"]),
                type=str(item.get("type") or "file"),
            )
            for item in raw_entries
            if isinstance(item, dict) and isinstance(item.get("path"), str)
        )
        return GitHubRepoOverview(
            board_id=str(data["board_id"]),
            repository=str(data.get("repository") or repo),
            branch=str(data.get("branch") or "main"),
            path=str(data.get("path") or path),
            truncated=bool(data.get("truncated", False)),
            entries=entries,
        )

    def read_repo_file(
        self,
        board_id: str,
        repo: str,
        path: str,
        *,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> GitHubFileSlice:
        params: dict[str, str] = {"repo": repo, "path": path}
        if start_line is not None:
            params["start_line"] = str(start_line)
        if end_line is not None:
            params["end_line"] = str(end_line)
        data = self._get(
            f"/api/v1/internal/boards/{board_id}/github/file",
            board_id=board_id,
            params=params,
        )
        content = data.get("content")
        if not isinstance(content, str):
            raise GitHubToolError(
                "unavailable", "GitHub backend returned an invalid response."
            )
        return GitHubFileSlice(
            board_id=str(data["board_id"]),
            repository=str(data.get("repository") or repo),
            branch=str(data.get("branch") or "main"),
            path=str(data.get("path") or path),
            content=content,
            start_line=(
                int(data["start_line"]) if data.get("start_line") is not None else None
            ),
            end_line=(
                int(data["end_line"]) if data.get("end_line") is not None else None
            ),
            truncated=bool(data.get("truncated", False)),
            url=str(data["url"]) if data.get("url") is not None else None,
        )

    def get_recent_activity(
        self,
        board_id: str,
        *,
        repo: str | None = None,
        limit: int = 20,
    ) -> GitHubActivityResult:
        params: dict[str, str] = {"limit": str(limit)}
        if repo is not None:
            params["repo"] = repo
        data = self._get(
            f"/api/v1/internal/boards/{board_id}/github/activity",
            board_id=board_id,
            params=params,
        )
        raw_items = data.get("items")
        if not isinstance(raw_items, list):
            raise GitHubToolError(
                "unavailable", "GitHub backend returned an invalid response."
            )
        items = tuple(
            GitHubActivityItem(
                repository=str(item["repository"]),
                kind=str(item["kind"]),
                identifier=str(item["identifier"]),
                title=str(item.get("title") or ""),
                author=(
                    str(item["author"]) if item.get("author") is not None else None
                ),
                branch=(
                    str(item["branch"]) if item.get("branch") is not None else None
                ),
                state=str(item["state"]) if item.get("state") is not None else None,
                url=str(item["url"]) if item.get("url") is not None else None,
                timestamp=(
                    str(item["timestamp"])
                    if item.get("timestamp") is not None
                    else None
                ),
            )
            for item in raw_items
            if isinstance(item, dict)
            and isinstance(item.get("repository"), str)
            and isinstance(item.get("kind"), str)
            and isinstance(item.get("identifier"), str)
        )
        return GitHubActivityResult(
            board_id=str(data["board_id"]),
            repository=(
                str(data["repository"]) if data.get("repository") is not None else None
            ),
            items=items,
        )

    def get_pull_diff(
        self,
        board_id: str,
        pull_number: int,
        *,
        repo: str | None = None,
    ) -> GitHubPullDiff:
        if (
            type(pull_number) is not int
            or pull_number < 1
            or pull_number > 2_147_483_647
        ):
            raise GitHubToolError(
                "invalid_arguments", "pull_number must be a positive integer."
            )
        params: dict[str, str] = {}
        if repo is not None:
            params["repo"] = repo
        data = self._get(
            f"/api/v1/internal/boards/{board_id}/github/pulls/{pull_number}/diff",
            board_id=board_id,
            params=params or None,
        )
        diff_text = data.get("diff_text")
        if not isinstance(diff_text, str):
            raise GitHubToolError(
                "unavailable", "GitHub backend returned an invalid response."
            )
        return GitHubPullDiff(
            board_id=str(data["board_id"]),
            repo=str(data.get("repo") or repo or ""),
            pull_number=int(data.get("pull_number", pull_number)),
            title=str(data.get("title") or ""),
            state=str(data["state"]) if data.get("state") is not None else None,
            url=str(data["url"]) if data.get("url") is not None else None,
            diff_text=diff_text,
            truncated=bool(data.get("truncated", False)),
        )
