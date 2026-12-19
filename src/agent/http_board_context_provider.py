"""HTTP adapter for Backend internal quick-notes and members-workload APIs."""

from __future__ import annotations

import math
import os
from types import TracebackType
from typing import Any, Self

import httpx

from src.agent.board_context_provider import (
    BoardContextProvider,
    BoardContextToolError,
    MembersWorkloadResult,
    MemberWorkloadItem,
    QuickNoteItem,
    QuickNotesResult,
)
from src.agent.tools import check_board_scope

DEFAULT_TIMEOUT_SECONDS = 10.0


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


class HttpBoardContextProvider(BoardContextProvider):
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
                    parsed = float(raw_timeout.strip())
                    resolved_timeout = (
                        parsed
                        if math.isfinite(parsed) and parsed > 0
                        else DEFAULT_TIMEOUT_SECONDS
                    )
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
            raise BoardContextToolError(
                "timeout", "Board context backend request timed out."
            ) from exc
        except httpx.RequestError as exc:
            raise BoardContextToolError(
                "unavailable", "Board context backend service is unavailable."
            ) from exc

        if response.status_code in (401, 403):
            raise BoardContextToolError(
                "unauthorized", "Board context backend authorization failed."
            )
        if response.status_code == 404:
            raise BoardContextToolError(
                "not_found", "Requested Board context resource was not found."
            )
        if response.status_code == 429:
            raise BoardContextToolError(
                "rate_limit", "Board context API rate limit reached."
            )
        if not response.is_success:
            raise BoardContextToolError(
                "unavailable", "Board context backend service returned an error."
            )

        try:
            data = response.json()
        except Exception as exc:
            raise BoardContextToolError(
                "unavailable", "Board context backend returned an invalid response."
            ) from exc

        if not isinstance(data, dict):
            raise BoardContextToolError(
                "unavailable", "Board context backend returned an invalid response."
            )

        check_board_scope(data.get("board_id"), board_id)
        return data

    def get_quick_notes(
        self,
        board_id: str,
        *,
        query: str | None = None,
        limit: int = 20,
    ) -> QuickNotesResult:
        clamped_limit = min(max(limit, 1), 50)
        params: dict[str, str] = {"limit": str(clamped_limit)}
        if query and query.strip():
            params["query"] = query.strip()
        data = self._get(
            f"/api/v1/internal/boards/{board_id}/quick-notes",
            board_id=board_id,
            params=params,
        )
        raw_items = data.get("items")
        if not isinstance(raw_items, list):
            raise BoardContextToolError(
                "unavailable", "Board context backend returned an invalid response."
            )
        items = tuple(
            QuickNoteItem(
                id=str(item["id"]),
                title=str(item["title"]) if item.get("title") is not None else None,
                content=str(item.get("content") or ""),
                updated_at=(
                    str(item["updated_at"])
                    if item.get("updated_at") is not None
                    else None
                ),
                author_name=(
                    str(item["author_name"])
                    if item.get("author_name") is not None
                    else None
                ),
            )
            for item in raw_items
            if isinstance(item, dict) and item.get("id") is not None
        )
        total = _optional_int(data.get("total_count"))
        return QuickNotesResult(
            board_id=str(data["board_id"]),
            items=items,
            total_count=total if total is not None and total >= 0 else len(items),
            truncated=bool(data.get("truncated", False)),
        )

    def get_members_workload(self, board_id: str) -> MembersWorkloadResult:
        data = self._get(
            f"/api/v1/internal/boards/{board_id}/members-workload",
            board_id=board_id,
        )
        raw_members = data.get("members")
        if not isinstance(raw_members, list):
            raise BoardContextToolError(
                "unavailable", "Board context backend returned an invalid response."
            )
        members: list[MemberWorkloadItem] = []
        for entry in raw_members:
            if not isinstance(entry, dict) or entry.get("user_id") is None:
                continue
            raw_skills = entry.get("skills")
            skills = (
                tuple(
                    str(s).strip()
                    for s in raw_skills
                    if isinstance(s, str) and s.strip()
                )
                if isinstance(raw_skills, list)
                else ()
            )
            raw_user_skills = entry.get("user_skills")
            user_skills = (
                tuple(
                    str(s).strip()
                    for s in raw_user_skills
                    if isinstance(s, str) and s.strip()
                )
                if isinstance(raw_user_skills, list)
                else ()
            )
            active_cards = _optional_int(entry.get("active_cards"))
            overdue_cards = _optional_int(entry.get("overdue_cards"))
            # Intentionally omit email or other PII fields from the model context.
            members.append(
                MemberWorkloadItem(
                    user_id=str(entry["user_id"]),
                    display_name=str(entry.get("display_name") or "Unknown member"),
                    username=(
                        str(entry["username"])
                        if entry.get("username") is not None
                        else None
                    ),
                    role=str(entry.get("role") or "MEMBER"),
                    specialty=(
                        str(entry["specialty"])
                        if entry.get("specialty") is not None
                        else None
                    ),
                    skills=skills,
                    active_cards=max(0, active_cards or 0),
                    overdue_cards=max(0, overdue_cards or 0),
                    max_active_cards=_optional_int(entry.get("max_active_cards")),
                    headline=(
                        str(entry["headline"])
                        if entry.get("headline") is not None
                        else None
                    ),
                    user_skills=user_skills,
                )
            )
        return MembersWorkloadResult(
            board_id=str(data["board_id"]),
            members=tuple(members),
        )
