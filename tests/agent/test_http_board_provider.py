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
