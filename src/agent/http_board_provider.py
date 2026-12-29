from __future__ import annotations

import os
from types import TracebackType
from typing import Any, Self

import httpx

from src.agent.board_provider import BoardDataProvider
from src.agent.models import (
    BoardListSummary,
    BoardSummary,
    CardSearchResult,
    CardSummary,
)
from src.agent.tools import check_board_scope

DEFAULT_TIMEOUT_SECONDS = 10.0


class HttpBoardDataProvider(BoardDataProvider):
    """HTTP client implementation of BoardDataProvider connecting to
    Backend Internal APIs.
    """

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

        self._base_url = base_url.strip().rstrip("/")
        self._service_key = service_key.strip()

        resolved_timeout = timeout_seconds
        if resolved_timeout is None:
            raw_timeout = os.environ.get("BACKEND_INTERNAL_TIMEOUT_SECONDS")
            if raw_timeout and raw_timeout.strip():
                try:
                    resolved_timeout = float(raw_timeout.strip())
                except ValueError:
                    resolved_timeout = DEFAULT_TIMEOUT_SECONDS
            else:
                resolved_timeout = DEFAULT_TIMEOUT_SECONDS

        self._client = httpx.Client(
            base_url=self._base_url,
            headers={
                "X-Internal-Service-Key": self._service_key,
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
            raise RuntimeError("Backend internal API request timed out") from exc
        except httpx.ConnectError as exc:
            raise RuntimeError("Backend internal API connection failed") from exc
        except httpx.RequestError as exc:
            raise RuntimeError(f"Backend internal API request failed: {exc}") from exc

        if response.status_code == 404:
            raise ValueError(f"Board {board_id} not found or archived")
        if response.status_code in (401, 403):
            raise PermissionError("Internal service authentication failed")
        if not response.is_success:
            raise RuntimeError(
                f"Backend internal API error: {response.status_code} {response.text}"
            )

        try:
            return response.json()
        except Exception as exc:
            raise RuntimeError(
                f"Backend internal API returned invalid JSON: {exc}"
            ) from exc

    def get_board_summary(self, board_id: str) -> BoardSummary:
        """Fetch high-level board summary metrics via Backend Internal API."""
        endpoint = f"/api/v1/internal/boards/{board_id}/summary"
        data = self._get(endpoint, board_id=board_id)
        scoped_board_id = check_board_scope(data.get("board_id"), board_id)

        lists = tuple(
            BoardListSummary(
                id=str(lst["id"]),
                name=str(lst["name"]),
                status_group=str(lst["status_group"]),
                card_count=int(lst.get("card_count", 0)),
            )
            for lst in (data.get("lists") or ())
        )
        return BoardSummary(
            board_id=scoped_board_id,
            title=str(data.get("title", "")),
            total_cards=int(data.get("total_cards", 0)),
            overdue_cards=int(data.get("overdue_cards", 0)),
            status_counts=dict(data.get("status_counts") or {}),
            lists=lists,
        )

    def search_board_cards(
        self,
        board_id: str,
        *,
        query: str | None = None,
        status_group: str | None = None,
        priority: str | None = None,
        is_overdue: bool | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> CardSearchResult:
        """Search and filter board cards within the designated board via
        Backend Internal API.
        """
        clamped_limit = min(max(limit, 1), 200)
        params: dict[str, str] = {"limit": str(clamped_limit)}
        if offset > 0:
            params["offset"] = str(offset)

        if query and query.strip():
            params["query"] = query.strip()
        if status_group and status_group.strip():
            params["status_group"] = status_group.strip()
        if priority and priority.strip():
            params["priority"] = priority.strip()
        if is_overdue is not None:
            params["is_overdue"] = "true" if is_overdue else "false"

        endpoint = f"/api/v1/internal/boards/{board_id}/cards/search"
        data = self._get(endpoint, board_id=board_id, params=params)

        cards = tuple(
            CardSummary(
                id=str(c["id"]),
                title=str(c["title"]),
                priority=str(c.get("priority", "MEDIUM")),
                status_group=str(c.get("status_group", "TODO")),
                list_name=str(c.get("list_name", "")),
                due_date=str(c["due_date"]) if c.get("due_date") else None,
                is_overdue=bool(c.get("is_overdue", False)),
                card_key=str(c["card_key"]) if c.get("card_key") else None,
                list_id=str(c["list_id"]) if c.get("list_id") else None,
                updated_at=str(c["updated_at"]) if c.get("updated_at") else None,
            )
            for c in (data.get("cards") or ())
        )
        return CardSearchResult(
            cards=cards,
            total_count=int(data.get("total_count", len(cards))),
            has_more=bool(data.get("has_more", False)),
        )
