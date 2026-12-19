"""Contract tests for HttpBoardContextProvider over MockTransport."""

from __future__ import annotations

import json

import httpx
import pytest

from src.agent.board_context_provider import BoardContextToolError
from src.agent.http_board_context_provider import (
    DEFAULT_TIMEOUT_SECONDS,
    HttpBoardContextProvider,
)
from src.agent.tools import EvidenceScopeError

BOARD_ID = "11111111-1111-4111-8111-111111111111"
OTHER_BOARD_ID = "22222222-2222-4222-8222-222222222222"


def _provider(handler) -> HttpBoardContextProvider:
    return HttpBoardContextProvider(
        base_url="http://backend.local:3000",
        service_key="internal-secret-key",
        transport=httpx.MockTransport(handler),
    )


def test_get_quick_notes_sends_internal_header_and_query_params() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "board_id": BOARD_ID,
                "items": [
                    {
                        "id": "n-1",
                        "title": "Launch checklist",
                        "content": "Finalize landing copy.",
                        "updated_at": "2026-12-19T03:00:00Z",
                        "author_name": "Lan",
                    }
                ],
                "total_count": 1,
                "truncated": False,
            },
        )

    with _provider(handler) as provider:
        res = provider.get_quick_notes(BOARD_ID, query="launch", limit=15)

    req = captured[0]
    assert req.headers["X-Internal-Service-Key"] == "internal-secret-key"
    assert req.url.path == f"/api/v1/internal/boards/{BOARD_ID}/quick-notes"
    assert req.url.params["query"] == "launch"
    assert req.url.params["limit"] == "15"
    assert res.board_id == BOARD_ID
    assert len(res.items) == 1
    assert res.items[0].title == "Launch checklist"
    assert res.items[0].author_name == "Lan"


def test_get_members_workload_omits_email_and_pii() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert (
            request.url.path == f"/api/v1/internal/boards/{BOARD_ID}/members-workload"
        )
        return httpx.Response(
            200,
            json={
                "board_id": BOARD_ID,
                "members": [
                    {
                        "user_id": "u-1",
                        "display_name": "Nguyen Van A",
                        "username": "nva",
                        "email": "secret-pii@example.com",
                        "role": "MEMBER",
                        "specialty": "Marketing Lead",
                        "skills": ["SEO", "Content"],
                        "active_cards": 3,
                        "overdue_cards": 1,
                        "max_active_cards": 5,
                    }
                ],
            },
        )

    with _provider(handler) as provider:
        res = provider.get_members_workload(BOARD_ID)

    assert len(res.members) == 1
    member = res.members[0]
    assert member.specialty == "Marketing Lead"
    assert member.skills == ("SEO", "Content")
    assert member.active_cards == 3
    assert member.overdue_cards == 1
    assert member.max_active_cards == 5
    assert member.headline is None
    assert member.user_skills == ()
    assert "secret-pii@example.com" not in repr(member)


def test_get_members_workload_parses_user_fallback_profile_fields() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "board_id": BOARD_ID,
                "members": [
                    {
                        "user_id": "u-2",
                        "display_name": "Tran Thi B",
                        "role": "MEMBER",
                        "specialty": None,
                        "skills": [],
                        "headline": "Senior Business Analyst",
                        "user_skills": ["SRS", "  Stakeholder Mapping  "],
                        "active_cards": 1,
                        "overdue_cards": 0,
                        "max_active_cards": 5,
                    }
                ],
            },
        )

    with _provider(handler) as provider:
        res = provider.get_members_workload(BOARD_ID)

    member = res.members[0]
    assert member.specialty is None
    assert member.skills == ()
    assert member.headline == "Senior Business Analyst"
    assert member.user_skills == ("SRS", "Stakeholder Mapping")


@pytest.mark.parametrize(
    ("status", "expected_code"),
    [
        (401, "unauthorized"),
        (403, "unauthorized"),
        (404, "not_found"),
        (429, "rate_limit"),
        (500, "unavailable"),
        (302, "unavailable"),
    ],
)
def test_http_errors_map_safely_without_leaking_body(
    status: int, expected_code: str
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            headers={"Location": "http://evil.invalid"} if status == 302 else None,
            text="SUPER_SECRET_BACKEND_BODY",
        )

    with _provider(handler) as provider:
        with pytest.raises(BoardContextToolError) as exc_info:
            provider.get_quick_notes(BOARD_ID)
    assert exc_info.value.code == expected_code
    assert "SUPER_SECRET_BACKEND_BODY" not in str(exc_info.value)


def test_timeout_invalid_json_and_wrong_board_scope() -> None:
    def timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    with _provider(timeout_handler) as provider:
        with pytest.raises(BoardContextToolError) as exc_info:
            provider.get_members_workload(BOARD_ID)
    assert exc_info.value.code == "timeout"

    def bad_json(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"{invalid")

    with _provider(bad_json) as provider:
        with pytest.raises(BoardContextToolError) as exc_info:
            provider.get_members_workload(BOARD_ID)
    assert exc_info.value.code == "unavailable"

    def foreign_board(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=json.dumps({"board_id": OTHER_BOARD_ID, "members": []})
        )

    with _provider(foreign_board) as provider:
        with pytest.raises(EvidenceScopeError):
            provider.get_members_workload(BOARD_ID)


@pytest.mark.parametrize("raw_timeout", ["0", "-5", "inf", "nan", "abc"])
def test_invalid_timeout_env_falls_back_to_default(
    monkeypatch: pytest.MonkeyPatch, raw_timeout: str
) -> None:
    monkeypatch.setenv("BACKEND_INTERNAL_TIMEOUT_SECONDS", raw_timeout)
    with HttpBoardContextProvider("http://localhost:3000", "key") as provider:
        assert provider._client.timeout.read == DEFAULT_TIMEOUT_SECONDS
