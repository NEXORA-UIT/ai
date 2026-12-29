import httpx
import pytest

from src.agent.board_provider import BoardDataProvider
from src.agent.http_board_provider import HttpBoardDataProvider
from src.agent.models import BoardSummary


def test_implements_board_data_provider_protocol():
    provider = HttpBoardDataProvider(
        base_url="http://test-backend", service_key="secret-key"
    )
    assert isinstance(provider, BoardDataProvider)


def test_get_board_summary_success():
    board_id = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == f"/api/v1/internal/boards/{board_id}/summary"
        assert request.headers["x-internal-service-key"] == "secret-key"
        return httpx.Response(
            200,
            json={
                "board_id": board_id,
                "title": "Sprint 1",
                "total_cards": 8,
                "overdue_cards": 2,
                "status_counts": {"TODO": 3, "IN_PROGRESS": 3, "DONE": 2},
                "lists": [
                    {
                        "id": "list-1",
                        "name": "To Do",
                        "status_group": "TODO",
                        "card_count": 3,
                    }
                ],
            },
        )

    transport = httpx.MockTransport(handler)
    provider = HttpBoardDataProvider(
        base_url="http://test-backend",
        service_key="secret-key",
        transport=transport,
    )

    summary = provider.get_board_summary(board_id)

    assert isinstance(summary, BoardSummary)
    assert summary.board_id == board_id
    assert summary.title == "Sprint 1"
    assert summary.total_cards == 8
    assert summary.overdue_cards == 2
    assert summary.status_counts == {"TODO": 3, "IN_PROGRESS": 3, "DONE": 2}
    assert len(summary.lists) == 1
    assert summary.lists[0].name == "To Do"
    assert summary.lists[0].card_count == 3


def test_search_board_cards_success():
    board_id = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == f"/api/v1/internal/boards/{board_id}/cards/search"
        assert request.headers["x-internal-service-key"] == "secret-key"
        assert request.url.params["query"] == "ci/cd"
        assert request.url.params["status_group"] == "IN_PROGRESS"
        assert request.url.params["priority"] == "MEDIUM"
        assert request.url.params["is_overdue"] == "true"
        assert request.url.params["limit"] == "15"

        return httpx.Response(
            200,
            json={
                "cards": [
                    {
                        "id": "c0000000-0000-0000-0000-000000000002",
                        "title": "Setup CI/CD",
                        "priority": "MEDIUM",
                        "status_group": "IN_PROGRESS",
                        "list_name": "In Development",
                        "due_date": "2026-11-06T10:36:57.019Z",
                        "is_overdue": True,
                    }
                ],
                "total_count": 1,
                "has_more": False,
            },
        )

    transport = httpx.MockTransport(handler)
    provider = HttpBoardDataProvider(
        base_url="http://test-backend",
        service_key="secret-key",
        transport=transport,
    )

    res = provider.search_board_cards(
        board_id,
        query="ci/cd",
        status_group="IN_PROGRESS",
        priority="MEDIUM",
        is_overdue=True,
        limit=15,
    )

    assert res.total_count == 1
    assert res.has_more is False
    assert len(res.cards) == 1
    c = res.cards[0]
    assert c.id == "c0000000-0000-0000-0000-000000000002"
    assert c.title == "Setup CI/CD"
    assert c.priority == "MEDIUM"
    assert c.status_group == "IN_PROGRESS"
    assert c.is_overdue is True


def test_search_board_cards_empty_result():
    board_id = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"cards": [], "total_count": 0, "has_more": False}
        )

    transport = httpx.MockTransport(handler)
    provider = HttpBoardDataProvider(
        base_url="http://test-backend",
        service_key="secret-key",
        transport=transport,
    )

    res = provider.search_board_cards(board_id, query="nonexistent")
    assert res.total_count == 0
    assert res.has_more is False
    assert res.cards == ()


def test_raises_value_error_on_empty_base_url_or_service_key():
    with pytest.raises(ValueError, match="base_url is required"):
        HttpBoardDataProvider(base_url="  ", service_key="key")

    with pytest.raises(ValueError, match="service_key is required"):
        HttpBoardDataProvider(base_url="http://test", service_key="  ")


def test_raises_value_error_on_404_board_not_found():
    board_id = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"message": "Board not found or archived"})

    transport = httpx.MockTransport(handler)
    provider = HttpBoardDataProvider(
        base_url="http://test-backend",
        service_key="secret-key",
        transport=transport,
    )

    with pytest.raises(ValueError, match=f"Board {board_id} not found or archived"):
        provider.get_board_summary(board_id)

    with pytest.raises(ValueError, match=f"Board {board_id} not found or archived"):
        provider.search_board_cards(board_id, query="test")


def test_raises_permission_error_on_401_or_403():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"message": "Forbidden"})

    transport = httpx.MockTransport(handler)
    provider = HttpBoardDataProvider(
        base_url="http://test-backend",
        service_key="invalid-key",
        transport=transport,
    )

    with pytest.raises(PermissionError, match="Internal service authentication failed"):
        provider.get_board_summary("b1")


def test_raises_runtime_error_on_timeout():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Request timed out")

    transport = httpx.MockTransport(handler)
    provider = HttpBoardDataProvider(
        base_url="http://test-backend",
        service_key="secret-key",
        transport=transport,
    )

    with pytest.raises(RuntimeError, match="Backend internal API request timed out"):
        provider.get_board_summary("b1")


def test_raises_runtime_error_on_connect_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    transport = httpx.MockTransport(handler)
    provider = HttpBoardDataProvider(
        base_url="http://test-backend",
        service_key="secret-key",
        transport=transport,
    )

    with pytest.raises(RuntimeError, match="Backend internal API connection failed"):
        provider.get_board_summary("b1")


def test_raises_runtime_error_on_500_server_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="Internal Server Error")

    transport = httpx.MockTransport(handler)
    provider = HttpBoardDataProvider(
        base_url="http://test-backend",
        service_key="secret-key",
        transport=transport,
    )

    with pytest.raises(RuntimeError, match="Backend internal API error: 500"):
        provider.get_board_summary("b1")


def test_handles_null_cards_and_lists():
    board_id = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/summary"):
            return httpx.Response(
                200,
                json={
                    "board_id": board_id,
                    "title": "Null Fields Board",
                    "total_cards": 0,
                    "overdue_cards": 0,
                    "status_counts": None,
                    "lists": None,
                },
            )
        return httpx.Response(
            200,
            json={"cards": None, "total_count": 0, "has_more": False},
        )

    transport = httpx.MockTransport(handler)
    provider = HttpBoardDataProvider(
        base_url="http://test-backend",
        service_key="secret-key",
        transport=transport,
    )

    summary = provider.get_board_summary(board_id)
    assert summary.lists == ()
    assert summary.status_counts == {}

    search_res = provider.search_board_cards(board_id)
    assert search_res.cards == ()
    assert search_res.total_count == 0


def test_raises_runtime_error_on_redirect_3xx():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            301,
            headers={"Location": "https://test-backend/redirected"},
            text="Moved Permanently",
        )

    transport = httpx.MockTransport(handler)
    provider = HttpBoardDataProvider(
        base_url="http://test-backend",
        service_key="secret-key",
        transport=transport,
    )

    with pytest.raises(RuntimeError, match="Backend internal API error: 301"):
        provider.get_board_summary("b1")


def test_handles_empty_or_invalid_timeout_env(monkeypatch):
    monkeypatch.setenv("BACKEND_INTERNAL_TIMEOUT_SECONDS", "   ")
    p1 = HttpBoardDataProvider(base_url="http://test", service_key="key")
    assert p1._client.timeout.read == 10.0

    monkeypatch.setenv("BACKEND_INTERNAL_TIMEOUT_SECONDS", "not-a-number")
    p2 = HttpBoardDataProvider(base_url="http://test", service_key="key")
    assert p2._client.timeout.read == 10.0


def test_closes_client_on_context_exit_and_close():
    provider = HttpBoardDataProvider(base_url="http://test", service_key="key")
    assert not provider._client.is_closed

    with provider as p:
        assert p is provider
        assert not p._client.is_closed

    assert provider._client.is_closed

    p2 = HttpBoardDataProvider(base_url="http://test", service_key="key")
    assert not p2._client.is_closed
    p2.close()
    assert p2._client.is_closed


def test_raises_runtime_error_on_invalid_json():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not valid json")

    transport = httpx.MockTransport(handler)
    provider = HttpBoardDataProvider(
        base_url="http://test-backend",
        service_key="secret-key",
        transport=transport,
    )

    with pytest.raises(
        RuntimeError, match="Backend internal API returned invalid JSON"
    ):
        provider.get_board_summary("b1")


def test_search_board_cards_clamps_limit_and_serializes_false_overdue():
    board_id = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["limit"] == "200"
        assert request.url.params["is_overdue"] == "false"
        return httpx.Response(200, json={"cards": [], "total_count": 0})

    transport = httpx.MockTransport(handler)
    provider = HttpBoardDataProvider(
        base_url="http://test-backend",
        service_key="secret-key",
        transport=transport,
    )

    res = provider.search_board_cards(board_id, is_overdue=False, limit=999)
    assert res.total_count == 0


@pytest.mark.parametrize(
    "returned_board", ["bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb", "malformed", None]
)
def test_summary_rejects_wrong_or_invalid_board_scope(returned_board):
    with HttpBoardDataProvider(
        "http://test-backend",
        "synthetic-key",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                json={"board_id": returned_board, "title": "Foreign secret"},
            )
        ),
    ) as provider:
        with pytest.raises(ValueError, match="^evidence_scope_error$"):
            provider.get_board_summary("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")


def test_summary_normalizes_equivalent_uuid_before_returning_scope():
    with HttpBoardDataProvider(
        "http://test-backend",
        "synthetic-key",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                json={
                    "board_id": "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
                    "title": "Same Board",
                },
            )
        ),
    ) as provider:
        summary = provider.get_board_summary("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
    assert summary.board_id == "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"


def test_search_board_cards_parses_optional_occ_fields():
    board_id = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "cards": [
                    {
                        "id": "c-1",
                        "card_key": "NX-12",
                        "list_id": "l-1",
                        "title": "Finalize landing copy",
                        "priority": "HIGH",
                        "status_group": "TODO",
                        "list_name": "To Do",
                        "due_date": "2026-12-28T00:00:00Z",
                        "updated_at": "2026-12-19T05:00:00Z",
                        "is_overdue": False,
                    }
                ],
                "total_count": 1,
                "has_more": False,
            },
        )

    with HttpBoardDataProvider(
        "http://test-backend",
        "synthetic-key",
        transport=httpx.MockTransport(handler),
    ) as provider:
        res = provider.search_board_cards(board_id, limit=10)

    card = res.cards[0]
    assert card.card_key == "NX-12"
    assert card.list_id == "l-1"
    assert card.updated_at == "2026-12-19T05:00:00Z"
