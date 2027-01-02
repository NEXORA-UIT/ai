from __future__ import annotations

import os
import re
from pathlib import Path
from types import TracebackType
from typing import Any, Self
from urllib.parse import unquote
from uuid import UUID

import httpx

from src.agent.attachment_tools import validate_attachment_mime
from src.agent.board_provider import BoardDataProvider
from src.agent.models import (
    BoardListSummary,
    BoardPlaybook,
    BoardSummary,
    CardActivityItem,
    CardActivityResult,
    CardAssigneeDetail,
    CardAttachmentContent,
    CardAttachmentMeta,
    CardCommentItem,
    CardCommentsResult,
    CardDependencyItem,
    CardDetail,
    CardGitActivityBrief,
    CardLabelItem,
    CardSearchResult,
    CardSummary,
    CardTaskItem,
)
from src.agent.tools import check_board_scope

DEFAULT_TIMEOUT_SECONDS = 10.0
DEFAULT_MAX_ATTACHMENT_BYTES = 5 * 1024 * 1024
_FILENAME_STAR_RE = re.compile(r"filename\*\s*=\s*UTF-8''([^;]+)", re.IGNORECASE)
_FILENAME_RE = re.compile(r'filename\s*=\s*"?([^";]+)"?', re.IGNORECASE)
_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_EXT_BY_MIME: dict[str, str] = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "text/plain": ".txt",
    "text/markdown": ".md",
    "text/csv": ".csv",
    "application/json": ".json",
}


def _validate_uuid(raw: str, label: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{label} must be a valid UUID")
    return str(UUID(raw.strip()))


def _sanitize_filename(raw: str, fallback: str) -> str:
    cleaned = _CTRL_CHARS_RE.sub("", unquote(raw)).replace("\\", "/")
    base = Path(cleaned).name.strip()
    return base if base and base not in (".", "..") else fallback


def _extract_filename(
    content_disposition: str | None, fallback: str, mime_type: str = ""
) -> str:
    extracted: str | None = None
    if content_disposition:
        match = _FILENAME_STAR_RE.search(content_disposition)
        if match:
            extracted = _sanitize_filename(match.group(1), fallback)
        else:
            match = _FILENAME_RE.search(content_disposition)
            if match:
                extracted = _sanitize_filename(match.group(1), fallback)
    name = extracted or fallback
    if not Path(name).suffix and mime_type in _EXT_BY_MIME:
        return f"{name}{_EXT_BY_MIME[mime_type]}"
    return name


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
        due_from: str | None = None,
        due_to: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> CardSearchResult:
        """Search and filter board cards within the designated board."""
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
        if due_from and due_from.strip():
            params["due_from"] = due_from.strip()
        if due_to and due_to.strip():
            params["due_to"] = due_to.strip()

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

    def get_card_details(self, board_id: str, card_id: str) -> CardDetail:
        safe_board_id = _validate_uuid(board_id, "board_id")
        safe_card_id = _validate_uuid(card_id, "card_id")
        data = self._get(
            f"/api/v1/internal/boards/{safe_board_id}/cards/{safe_card_id}",
            board_id=safe_board_id,
        )
        scoped_board_id = check_board_scope(data.get("board_id"), safe_board_id)
        return CardDetail(
            board_id=scoped_board_id,
            id=str(data["id"]),
            card_key=str(data["card_key"]) if data.get("card_key") else None,
            title=str(data.get("title", "")),
            description=(
                str(data["description"])
                if data.get("description") is not None
                else None
            ),
            priority=str(data.get("priority", "MEDIUM")),
            status_group=str(data.get("status_group", "TODO")),
            list_id=str(data["list_id"]) if data.get("list_id") else None,
            list_name=str(data.get("list_name", "")),
            start_date=str(data["start_date"]) if data.get("start_date") else None,
            due_date=str(data["due_date"]) if data.get("due_date") else None,
            archived_at=str(data["archived_at"]) if data.get("archived_at") else None,
            updated_at=str(data["updated_at"]) if data.get("updated_at") else None,
            is_overdue=bool(data.get("is_overdue", False)),
            assignees=tuple(
                CardAssigneeDetail(
                    user_id=str(a["user_id"]),
                    display_name=str(a.get("display_name", "")),
                    username=str(a["username"]) if a.get("username") else None,
                    role=str(a["role"]) if a.get("role") else None,
                )
                for a in (data.get("assignees") or ())
                if isinstance(a, dict) and a.get("user_id")
            ),
            labels=tuple(
                CardLabelItem(
                    id=str(lbl["id"]),
                    name=str(lbl.get("name", "")),
                    color=str(lbl["color"]) if lbl.get("color") else None,
                )
                for lbl in (data.get("labels") or ())
                if isinstance(lbl, dict) and lbl.get("id")
            ),
            tasks=tuple(
                CardTaskItem(
                    id=str(t["id"]),
                    title=str(t.get("title", "")),
                    is_completed=bool(t.get("is_completed", False)),
                    position=float(t.get("position", 0)),
                )
                for t in (data.get("tasks") or ())
                if isinstance(t, dict) and t.get("id")
            ),
            dependencies=tuple(
                CardDependencyItem(
                    id=str(d["id"]),
                    card_id=str(d["card_id"]),
                    card_key=str(d["card_key"]) if d.get("card_key") else None,
                    title=str(d.get("title", "")),
                    status_group=str(d.get("status_group", "TODO")),
                )
                for d in (data.get("dependencies") or ())
                if isinstance(d, dict) and d.get("id") and d.get("card_id")
            ),
            attachments_meta=tuple(
                CardAttachmentMeta(
                    id=str(att["id"]),
                    file_name=str(att.get("file_name", "")),
                    file_size=int(att.get("file_size", 0)),
                    mime_type=str(att.get("mime_type", "application/octet-stream")),
                    uploaded_by_name=str(att.get("uploaded_by_name", "")),
                    created_at=str(att.get("created_at", "")),
                )
                for att in (data.get("attachments_meta") or ())
                if isinstance(att, dict) and att.get("id")
            ),
            git_activities=tuple(
                CardGitActivityBrief(
                    id=str(g["id"]),
                    repository=str(g.get("repository", "")),
                    kind=str(g.get("kind", "")),
                    identifier=str(g.get("identifier", "")),
                    title=str(g.get("title", "")),
                    author=str(g["author"]) if g.get("author") else None,
                    branch=str(g["branch"]) if g.get("branch") else None,
                    state=str(g["state"]) if g.get("state") else None,
                    url=str(g["url"]) if g.get("url") else None,
                    timestamp=str(g["timestamp"]) if g.get("timestamp") else None,
                )
                for g in (data.get("git_activities") or ())
                if isinstance(g, dict) and g.get("id")
            ),
        )

    def get_card_comments(
        self,
        board_id: str,
        card_id: str,
        *,
        limit: int = 30,
        offset: int = 0,
    ) -> CardCommentsResult:
        safe_board_id = _validate_uuid(board_id, "board_id")
        safe_card_id = _validate_uuid(card_id, "card_id")
        clamped_limit = min(max(limit, 1), 50)
        params: dict[str, str] = {"limit": str(clamped_limit)}
        if offset > 0:
            params["offset"] = str(offset)
        data = self._get(
            f"/api/v1/internal/boards/{safe_board_id}/cards/{safe_card_id}/comments",
            board_id=safe_board_id,
            params=params,
        )
        scoped_board_id = check_board_scope(data.get("board_id"), safe_board_id)
        comments = tuple(
            CardCommentItem(
                id=str(c["id"]),
                content=str(c.get("content", "")),
                author_id=str(c.get("author_id", "")),
                author_name=str(c.get("author_name", "")),
                metadata=c["metadata"] if isinstance(c.get("metadata"), dict) else None,
                created_at=str(c.get("created_at", "")),
                updated_at=str(c.get("updated_at", "")),
            )
            for c in (data.get("comments") or ())
            if isinstance(c, dict) and c.get("id")
        )
        return CardCommentsResult(
            board_id=scoped_board_id,
            card_id=str(data.get("card_id", safe_card_id)),
            comments=comments,
            total_count=int(data.get("total_count", len(comments))),
            has_more=bool(data.get("has_more", False)),
        )

    def get_card_activity(
        self,
        board_id: str,
        card_id: str,
        *,
        limit: int = 30,
        offset: int = 0,
    ) -> CardActivityResult:
        safe_board_id = _validate_uuid(board_id, "board_id")
        safe_card_id = _validate_uuid(card_id, "card_id")
        clamped_limit = min(max(limit, 1), 50)
        params: dict[str, str] = {"limit": str(clamped_limit)}
        if offset > 0:
            params["offset"] = str(offset)
        data = self._get(
            f"/api/v1/internal/boards/{safe_board_id}/cards/{safe_card_id}/activity",
            board_id=safe_board_id,
            params=params,
        )
        scoped_board_id = check_board_scope(data.get("board_id"), safe_board_id)
        items = tuple(
            CardActivityItem(
                id=str(item["id"]),
                action=str(item.get("action", "")),
                actor_id=str(item.get("actor_id", "")),
                actor_name=str(item.get("actor_name", "")),
                details=(
                    item["details"] if isinstance(item.get("details"), dict) else None
                ),
                created_at=str(item.get("created_at", "")),
            )
            for item in (data.get("items") or ())
            if isinstance(item, dict) and item.get("id")
        )
        return CardActivityResult(
            board_id=scoped_board_id,
            card_id=str(data.get("card_id", safe_card_id)),
            items=items,
            total_count=int(data.get("total_count", len(items))),
            has_more=bool(data.get("has_more", False)),
        )

    def get_board_playbook(self, board_id: str) -> BoardPlaybook:
        safe_board_id = _validate_uuid(board_id, "board_id")
        data = self._get(
            f"/api/v1/internal/boards/{safe_board_id}/playbook",
            board_id=safe_board_id,
        )
        scoped_board_id = check_board_scope(data.get("board_id"), safe_board_id)
        return BoardPlaybook(
            board_id=scoped_board_id,
            playbook_template=(
                str(data["playbook_template"])
                if data.get("playbook_template") is not None
                else None
            ),
            playbook_markdown=(
                str(data["playbook_markdown"])
                if data.get("playbook_markdown") is not None
                else None
            ),
        )

    def get_board_labels(self, board_id: str) -> tuple[CardLabelItem, ...]:
        safe_board_id = _validate_uuid(board_id, "board_id")
        data = self._get(
            f"/api/v1/internal/boards/{safe_board_id}/labels",
            board_id=safe_board_id,
        )
        check_board_scope(data.get("board_id"), safe_board_id)
        return tuple(
            CardLabelItem(
                id=str(lbl["id"]),
                name=str(lbl.get("name", "")),
                color=str(lbl["color"]) if lbl.get("color") else None,
            )
            for lbl in (data.get("labels") or ())
            if isinstance(lbl, dict) and lbl.get("id")
        )

    def read_card_attachment_bytes(
        self,
        board_id: str,
        card_id: str,
        attachment_id: str,
        *,
        max_bytes: int = DEFAULT_MAX_ATTACHMENT_BYTES,
        allowed_extensions: frozenset[str] | None = None,
    ) -> CardAttachmentContent:
        safe_board_id = _validate_uuid(board_id, "board_id")
        safe_card_id = _validate_uuid(card_id, "card_id")
        safe_attachment_id = _validate_uuid(attachment_id, "attachment_id")
        endpoint = (
            f"/api/v1/internal/boards/{safe_board_id}/cards/{safe_card_id}"
            f"/attachments/{safe_attachment_id}/content"
        )
        try:
            with self._client.stream(
                "GET", endpoint, headers={"Accept": "*/*"}
            ) as response:
                if response.status_code == 404:
                    raise ValueError("Attachment not found on this card.")
                if response.status_code == 413:
                    raise ValueError("Attachment exceeds the size limit.")
                if response.status_code in (401, 403):
                    raise PermissionError("Internal service authentication failed")
                if not response.is_success:
                    raise RuntimeError(
                        f"Backend internal API error: {response.status_code}"
                    )

                content_type = (
                    (response.headers.get("Content-Type") or "application/octet-stream")
                    .split(";", 1)[0]
                    .strip()
                    .lower()
                )
                file_name = _extract_filename(
                    response.headers.get("Content-Disposition"),
                    safe_attachment_id,
                    mime_type=content_type,
                )
                if allowed_extensions is not None:
                    ext = Path(file_name).suffix.lower()
                    if ext not in allowed_extensions:
                        allowed = ", ".join(sorted(allowed_extensions))
                        raise ValueError(
                            f"Unsupported attachment type '{ext or 'unknown'}'. "
                            f"Allowed types: {allowed}."
                        )
                    validate_attachment_mime(ext, content_type)

                raw_cl = response.headers.get("Content-Length")
                if raw_cl:
                    try:
                        declared_size = int(raw_cl)
                    except ValueError:
                        declared_size = 0
                    if declared_size > max_bytes:
                        raise ValueError(
                            f"Attachment exceeds the {max_bytes} byte read limit."
                        )

                chunks: list[bytes] = []
                total = 0
                for chunk in response.iter_bytes():
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError(
                            f"Attachment exceeds the {max_bytes} byte read limit."
                        )
                    chunks.append(chunk)

                return CardAttachmentContent(
                    file_name=file_name,
                    mime_type=content_type or "application/octet-stream",
                    content_bytes=b"".join(chunks),
                )
        except httpx.TimeoutException as exc:
            raise RuntimeError("Backend internal API request timed out") from exc
        except httpx.ConnectError as exc:
            raise RuntimeError("Backend internal API connection failed") from exc
        except httpx.RequestError as exc:
            raise RuntimeError(f"Backend internal API request failed: {exc}") from exc
