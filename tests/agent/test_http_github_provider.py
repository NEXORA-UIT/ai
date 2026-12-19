"""Unit tests for HttpGitHubDataProvider using httpx.MockTransport."""

from __future__ import annotations

import json

import httpx
import pytest

from src.agent.github_provider import GitHubToolError
from src.agent.http_github_provider import HttpGitHubDataProvider
from src.agent.tools import EvidenceScopeError

BOARD_ID = "11111111-1111-4111-8111-111111111111"
OTHER_BOARD_ID = "22222222-2222-4222-8222-222222222222"


def _provider(handler) -> HttpGitHubDataProvider:
    return HttpGitHubDataProvider(
        base_url="http://mock-backend",
        service_key="internal-secret-key",
        transport=httpx.MockTransport(handler),
    )


def test_list_active_repos_sends_internal_key_and_filters_inactive() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "board_id": BOARD_ID,
                "repos": [
                    {
                        "repository": "NEXORA-UIT/ai",
                        "default_branch": "staging",
                        "webhook_status": "LOCAL_SKIPPED",
                        "is_active": True,
                        "last_synced_at": "2026-12-19T00:00:00Z",
                    },
                    {
                        "repository": "NEXORA-UIT/old",
                        "default_branch": "main",
                        "webhook_status": "REVOKED",
                        "is_active": False,
                    },
                ],
            },
        )

    with _provider(handler) as provider:
        repos = provider.list_active_repos(BOARD_ID)

    assert len(captured) == 1
    assert captured[0].headers["X-Internal-Service-Key"] == "internal-secret-key"
    assert captured[0].url.path == f"/api/v1/internal/boards/{BOARD_ID}/github/repos"
    assert [r.repository for r in repos] == ["NEXORA-UIT/ai"]
    assert repos[0].webhook_status == "LOCAL_SKIPPED"


def test_tree_file_and_activity_forward_query_params() -> None:
    seen: list[tuple[str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, dict(request.url.params)))
        if request.url.path.endswith("/tree"):
            return httpx.Response(
                200,
                json={
                    "board_id": BOARD_ID,
                    "repository": "NEXORA-UIT/be",
                    "branch": "staging",
                    "path": "src",
                    "truncated": False,
                    "entries": [{"path": "src/app.ts", "type": "file"}],
                },
            )
        if request.url.path.endswith("/file"):
            return httpx.Response(
                200,
                json={
                    "board_id": BOARD_ID,
                    "repository": "NEXORA-UIT/be",
                    "branch": "staging",
                    "path": "src/app.ts",
                    "start_line": 10,
                    "end_line": 50,
                    "truncated": False,
                    "content": "export const app = true;",
                    "url": "https://github.com/NEXORA-UIT/be/blob/staging/src/app.ts",
                },
            )
        return httpx.Response(
            200,
            json={
                "board_id": BOARD_ID,
                "repository": "NEXORA-UIT/be",
                "items": [
                    {
                        "repository": "NEXORA-UIT/be",
                        "kind": "commit",
                        "identifier": "abc1234",
                        "title": "feat: add webhook",
                        "author": "dev",
                        "branch": "staging",
                        "state": None,
                        "url": "https://github.com/NEXORA-UIT/be/commit/abc1234",
                        "timestamp": "2026-12-19T01:00:00Z",
                    }
                ],
            },
        )

    with _provider(handler) as provider:
        overview = provider.get_repo_tree(BOARD_ID, "NEXORA-UIT/be", path="src")
        file_slice = provider.read_repo_file(
            BOARD_ID, "NEXORA-UIT/be", "src/app.ts", start_line=10, end_line=50
        )
        activity = provider.get_recent_activity(
            BOARD_ID, repo="NEXORA-UIT/be", limit=15
        )

    assert overview.entries[0].path == "src/app.ts"
    assert file_slice.content == "export const app = true;"
    assert activity.items[0].identifier == "abc1234"
    assert seen[0][1] == {"repo": "NEXORA-UIT/be", "path": "src"}
    assert seen[1][1] == {
        "repo": "NEXORA-UIT/be",
        "path": "src/app.ts",
        "start_line": "10",
        "end_line": "50",
    }
    assert seen[2][1] == {"repo": "NEXORA-UIT/be", "limit": "15"}


@pytest.mark.parametrize(
    ("status_code", "expected_code"),
    [
        (401, "revoked"),
        (403, "revoked"),
        (404, "not_found"),
        (413, "file_too_large"),
        (429, "rate_limit"),
        (500, "unavailable"),
        (503, "unavailable"),
    ],
)
def test_http_errors_map_to_safe_github_tool_error(
    status_code: int, expected_code: str
) -> None:
    secret = "ghp_SUPER_SECRET_RAW_TOKEN"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, text=f"raw leak {secret}")

    with _provider(handler) as provider:
        with pytest.raises(GitHubToolError) as exc_info:
            provider.read_repo_file(BOARD_ID, "NEXORA-UIT/be", "README.md")

    assert exc_info.value.code == expected_code
    assert secret not in str(exc_info.value)


def test_timeout_redirect_and_invalid_json_map_safely() -> None:
    def timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    with _provider(timeout_handler) as provider:
        with pytest.raises(GitHubToolError) as exc_info:
            provider.list_active_repos(BOARD_ID)
    assert exc_info.value.code == "timeout"

    def redirect_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "http://evil.invalid"})

    with _provider(redirect_handler) as provider:
        with pytest.raises(GitHubToolError) as exc_info:
            provider.list_active_repos(BOARD_ID)
    assert exc_info.value.code == "unavailable"

    def bad_json_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"{not-json")

    with _provider(bad_json_handler) as provider:
        with pytest.raises(GitHubToolError) as exc_info:
            provider.list_active_repos(BOARD_ID)
    assert exc_info.value.code == "unavailable"


def test_cross_board_response_raises_evidence_scope_error() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=json.dumps({"board_id": OTHER_BOARD_ID, "repos": []}),
        )

    with _provider(handler) as provider:
        with pytest.raises(EvidenceScopeError):
            provider.list_active_repos(BOARD_ID)


def test_constructor_rejects_empty_config() -> None:
    with pytest.raises(ValueError):
        HttpGitHubDataProvider("", "key")
    with pytest.raises(ValueError):
        HttpGitHubDataProvider("http://localhost", "   ")


@pytest.mark.parametrize("raw_timeout", ["0", "-5", "inf", "-inf", "nan", "abc"])
def test_invalid_timeout_env_falls_back_to_default(
    monkeypatch: pytest.MonkeyPatch, raw_timeout: str
) -> None:
    from src.agent.http_github_provider import DEFAULT_TIMEOUT_SECONDS

    monkeypatch.setenv("BACKEND_INTERNAL_TIMEOUT_SECONDS", raw_timeout)
    with HttpGitHubDataProvider("http://localhost:3000", "key") as provider:
        assert provider._client.timeout.read == DEFAULT_TIMEOUT_SECONDS
