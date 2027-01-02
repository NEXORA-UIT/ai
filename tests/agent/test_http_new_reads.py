"""Unit tests for additive HTTP board/GitHub read methods and streaming caps."""

from __future__ import annotations

import json

import httpx
import pytest

from src.agent.github_provider import GitHubToolError
from src.agent.http_board_provider import HttpBoardDataProvider
from src.agent.http_github_provider import HttpGitHubDataProvider
from src.agent.tools import EvidenceScopeError

BOARD_ID = "11111111-1111-4111-8111-111111111111"
OTHER_BOARD_ID = "22222222-2222-4222-8222-222222222222"
CARD_ID = "33333333-3333-4333-8333-333333333333"
ATTACH_ID = "44444444-4444-4444-8444-444444444444"


def _board_provider(handler) -> HttpBoardDataProvider:
    return HttpBoardDataProvider(
        base_url="http://be.test",
        service_key="secret",
        transport=httpx.MockTransport(handler),
    )


def _github_provider(handler) -> HttpGitHubDataProvider:
    return HttpGitHubDataProvider(
        base_url="http://be.test",
        service_key="secret",
        transport=httpx.MockTransport(handler),
    )


def test_get_card_details_parses_all_sections_and_enforces_scope() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == f"/api/v1/internal/boards/{BOARD_ID}/cards/{CARD_ID}"
        return httpx.Response(
            200,
            json={
                "board_id": BOARD_ID,
                "id": CARD_ID,
                "card_key": "CARD-007",
                "title": "Build auth",
                "description": "Use HttpOnly cookies",
                "priority": "HIGH",
                "status_group": "IN_PROGRESS",
                "list_id": "55555555-5555-4555-8555-555555555555",
                "list_name": "Doing",
                "start_date": "2026-12-01T00:00:00.000Z",
                "due_date": "2026-12-10T00:00:00.000Z",
                "archived_at": None,
                "updated_at": "2026-12-05T12:00:00.000Z",
                "is_overdue": False,
                "assignees": [
                    {
                        "user_id": "66666666-6666-4666-8666-666666666666",
                        "display_name": "Alice",
                        "username": "alice",
                        "role": "PM",
                    }
                ],
                "labels": [
                    {
                        "id": "77777777-7777-4777-8777-777777777777",
                        "name": "Bug",
                        "color": "#ef4444",
                    }
                ],
                "tasks": [
                    {
                        "id": "88888888-8888-4888-8888-888888888888",
                        "title": "Write tests",
                        "is_completed": False,
                        "position": 1024,
                    }
                ],
                "dependencies": [
                    {
                        "id": "dep-1",
                        "card_id": "99999999-9999-4999-8999-999999999999",
                        "card_key": "CARD-001",
                        "title": "Setup",
                        "status_group": "DONE",
                    }
                ],
                "attachments_meta": [
                    {
                        "id": ATTACH_ID,
                        "file_name": "spec.pdf",
                        "file_size": 1234,
                        "mime_type": "application/pdf",
                        "uploaded_by_name": "Alice",
                        "created_at": "2026-12-02T00:00:00.000Z",
                    }
                ],
                "git_activities": [
                    {
                        "id": "git-1",
                        "repository": "NEXORA-UIT/be",
                        "kind": "pull_request",
                        "identifier": "12",
                        "title": "Fix auth",
                        "author": "alice",
                        "branch": "feat/auth",
                        "state": "open",
                        "url": "https://github.com/NEXORA-UIT/be/pull/12",
                        "timestamp": "2026-12-03T00:00:00.000Z",
                    }
                ],
            },
        )

    detail = _board_provider(handler).get_card_details(BOARD_ID, CARD_ID)
    assert detail.card_key == "CARD-007"
    assert detail.updated_at == "2026-12-05T12:00:00.000Z"
    assert detail.labels[0].name == "Bug"
    assert detail.attachments_meta[0].file_name == "spec.pdf"
    assert detail.git_activities[0].identifier == "12"


def test_get_card_details_rejects_mismatched_board_scope_and_invalid_uuid() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"board_id": OTHER_BOARD_ID, "id": CARD_ID, "title": "x"}
        )

    provider = _board_provider(handler)
    with pytest.raises(ValueError, match="UUID"):
        provider.get_card_details(BOARD_ID, "../etc/passwd")
    with pytest.raises(EvidenceScopeError):
        provider.get_card_details(BOARD_ID, CARD_ID)


def test_comments_activity_playbook_labels_and_date_search() -> None:
    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        p = request.url.path
        if p.endswith("/comments"):
            return httpx.Response(
                200,
                json={
                    "board_id": BOARD_ID,
                    "card_id": CARD_ID,
                    "comments": [
                        {
                            "id": "c-1",
                            "content": "Hello",
                            "author_id": "u-1",
                            "author_name": "Bob",
                            "metadata": None,
                            "created_at": "2026-12-01T00:00:00Z",
                            "updated_at": "2026-12-01T00:00:00Z",
                        }
                    ],
                    "total_count": 1,
                    "has_more": False,
                },
            )
        if p.endswith("/activity"):
            return httpx.Response(
                200,
                json={
                    "board_id": BOARD_ID,
                    "card_id": CARD_ID,
                    "items": [
                        {
                            "id": "a-1",
                            "action": "CARD_MOVED",
                            "actor_id": "u-1",
                            "actor_name": "Bob",
                            "details": {"from": "Todo"},
                            "created_at": "2026-12-01T01:00:00Z",
                        }
                    ],
                    "total_count": 1,
                    "has_more": False,
                },
            )
        if p.endswith("/playbook"):
            return httpx.Response(
                200,
                json={
                    "board_id": BOARD_ID,
                    "playbook_template": "SCRUM",
                    "playbook_markdown": "# Rules",
                },
            )
        if p.endswith("/labels"):
            return httpx.Response(
                200,
                json={
                    "board_id": BOARD_ID,
                    "labels": [{"id": "l-1", "name": "Bug", "color": "#f00"}],
                },
            )
        if p.endswith("/cards/search"):
            assert request.url.params["due_from"] == "2026-12-01"
            assert request.url.params["due_to"] == "2026-12-31"
            return httpx.Response(
                200,
                json={
                    "board_id": BOARD_ID,
                    "cards": [],
                    "total_count": 0,
                    "has_more": False,
                },
            )
        raise AssertionError(f"Unexpected path {p}")

    provider = _board_provider(handler)
    comments = provider.get_card_comments(BOARD_ID, CARD_ID, limit=15, offset=5)
    activity = provider.get_card_activity(BOARD_ID, CARD_ID, limit=10)
    playbook = provider.get_board_playbook(BOARD_ID)
    labels = provider.get_board_labels(BOARD_ID)
    search_res = provider.search_board_cards(
        BOARD_ID, due_from="2026-12-01", due_to="2026-12-31"
    )

    assert comments.comments[0].author_name == "Bob"
    assert activity.items[0].action == "CARD_MOVED"
    assert playbook.playbook_markdown == "# Rules"
    assert labels[0].id == "l-1"
    assert search_res.total_count == 0
    assert seen_requests[0].url.params["limit"] == "15"
    assert seen_requests[0].url.params["offset"] == "5"


def test_read_card_attachment_bytes_streams_and_enforces_max_bytes() -> None:
    def ok_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={
                "Content-Type": "text/plain; charset=utf-8",
                "Content-Disposition": 'attachment; filename="notes.txt"',
            },
            content=b"hello world",
        )

    res = _board_provider(ok_handler).read_card_attachment_bytes(
        BOARD_ID, CARD_ID, ATTACH_ID, max_bytes=100
    )
    assert res.content_bytes == b"hello world"
    assert res.file_name == "notes.txt"

    def cl_too_big_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Content-Length": "500"}, content=b"small")

    with pytest.raises(ValueError, match="limit"):
        _board_provider(cl_too_big_handler).read_card_attachment_bytes(
            BOARD_ID, CARD_ID, ATTACH_ID, max_bytes=100
        )

    class ChunkedStream(httpx.SyncByteStream):
        def __iter__(self):
            yield b"a" * 60
            yield b"b" * 60

    def chunked_too_big_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"Content-Type": "text/plain"}, stream=ChunkedStream()
        )

    with pytest.raises(ValueError, match="limit"):
        _board_provider(chunked_too_big_handler).read_card_attachment_bytes(
            BOARD_ID, CARD_ID, ATTACH_ID, max_bytes=100
        )

    with pytest.raises(ValueError, match="UUID"):
        _board_provider(ok_handler).read_card_attachment_bytes(
            BOARD_ID, CARD_ID, "bad-id"
        )


def test_github_get_pull_diff_parses_and_validates() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert (
            request.url.path
            == f"/api/v1/internal/boards/{BOARD_ID}/github/pulls/42/diff"
        )
        assert request.url.params["repo"] == "NEXORA-UIT/be"
        return httpx.Response(
            200,
            json={
                "board_id": BOARD_ID,
                "repo": "NEXORA-UIT/be",
                "pull_number": 42,
                "title": "feat: add diff",
                "state": "open",
                "url": "https://github.com/NEXORA-UIT/be/pull/42",
                "diff_text": "@@ -1 +1 @@\n-a\n+b",
                "truncated": False,
            },
        )

    gh = _github_provider(handler)
    diff = gh.get_pull_diff(BOARD_ID, 42, repo="NEXORA-UIT/be")
    assert diff.pull_number == 42
    assert diff.diff_text == "@@ -1 +1 @@\n-a\n+b"

    with pytest.raises(GitHubToolError):
        gh.get_pull_diff(BOARD_ID, True)  # type: ignore[arg-type]
    with pytest.raises(GitHubToolError):
        gh.get_pull_diff(BOARD_ID, 0)

    def mismatch_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=json.dumps({"board_id": OTHER_BOARD_ID}))

    with pytest.raises(EvidenceScopeError):
        _github_provider(mismatch_handler).get_pull_diff(BOARD_ID, 42)


def test_read_card_attachment_ext_check_before_stream_and_sanitizes_name() -> None:
    iterated = False

    class GuardedStream(httpx.SyncByteStream):
        def __iter__(self):
            nonlocal iterated
            iterated = True
            yield b"\x89PNG"

    def png_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={
                "Content-Type": "image/png",
                "Content-Disposition": 'attachment; filename="../../photo.png"',
            },
            stream=GuardedStream(),
        )

    with pytest.raises(ValueError, match="Unsupported"):
        _board_provider(png_handler).read_card_attachment_bytes(
            BOARD_ID,
            CARD_ID,
            ATTACH_ID,
            allowed_extensions=frozenset(
                {".pdf", ".docx", ".txt", ".md", ".csv", ".json"}
            ),
        )
    assert iterated is False

    def dirty_name_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={
                "Content-Type": "text/plain",
                "Content-Disposition": 'attachment; filename="../../notes.txt%00"',
            },
            content=b"ok",
        )

    res = _board_provider(dirty_name_handler).read_card_attachment_bytes(
        BOARD_ID, CARD_ID, ATTACH_ID
    )
    assert res.file_name == "notes.txt"
    assert "/" not in res.file_name
    assert "\x00" not in res.file_name

    def no_cd_pdf_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Type": "application/pdf"},
            content=b"%PDF-1.4",
        )

    pdf_res = _board_provider(no_cd_pdf_handler).read_card_attachment_bytes(
        BOARD_ID,
        CARD_ID,
        ATTACH_ID,
        allowed_extensions=frozenset({".pdf", ".docx", ".txt", ".md", ".csv", ".json"}),
    )
    assert pdf_res.file_name.endswith(".pdf")


def test_read_card_attachment_rejects_mismatched_mime_before_streaming() -> None:
    iterated = False

    class GuardedStream(httpx.SyncByteStream):
        def __iter__(self):
            nonlocal iterated
            iterated = True
            yield b"plain text"

    def mismatch_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={
                "Content-Type": "image/png",
                "Content-Disposition": 'attachment; filename="notes.txt"',
            },
            stream=GuardedStream(),
        )

    with pytest.raises(ValueError, match="does not match extension"):
        _board_provider(mismatch_handler).read_card_attachment_bytes(
            BOARD_ID,
            CARD_ID,
            ATTACH_ID,
            allowed_extensions=frozenset(
                {".pdf", ".docx", ".txt", ".md", ".csv", ".json"}
            ),
        )
    assert iterated is False
