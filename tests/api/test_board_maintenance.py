"""API maintenance responses run the real guard and only substitute its DB I/O."""

from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from src.main import create_app
from tests.persistence.test_board_index import BOARD, Connection, module


@pytest.mark.parametrize(
    "endpoint,target",
    [
        ("search", "src.api.search.search_documents"),
        ("answer", "src.api.answers.answer_question"),
        ("agent/chat", "src.api.agent.chat_with_agent"),
    ],
)
def test_busy_board_returns_503_before_cloud_or_runner(monkeypatch, endpoint, target):
    guard = module()
    monkeypatch.setenv("AI_SERVICE_API_KEY", "test-key")
    monkeypatch.setattr(guard, "_connect_index", lambda storage: Connection([(False,)]))
    operation = MagicMock(side_effect=AssertionError("Cloud/runner must not be called"))
    monkeypatch.setattr(target, operation)
    result = TestClient(create_app()).post(
        f"/v1/{endpoint}",
        headers={"Authorization": "Bearer test-key"},
        json={"board_id": str(BOARD), "question": "hello", "top_k": 3},
    )
    assert result.status_code == 503
    assert result.json()["detail"]["code"] == "KB_REINDEXING"
    operation.assert_not_called()


def test_busy_upload_stops_before_staging_a_file(monkeypatch):
    guard = module()
    monkeypatch.setenv("AI_SERVICE_API_KEY", "test-key")
    monkeypatch.setattr(guard, "_connect_index", lambda storage: Connection([(False,)]))
    stage = MagicMock(side_effect=AssertionError("No file mutation during maintenance"))
    monkeypatch.setattr("src.api.documents.stage_upload", stage)
    result = TestClient(create_app()).post(
        "/v1/documents",
        headers={"Authorization": "Bearer test-key"},
        data={"board_id": str(BOARD), "uploaded_by": str(BOARD)},
        files={"file": ("demo.txt", b"hello", "text/plain")},
    )
    assert result.status_code == 503
    assert result.json()["detail"]["code"] == "KB_REINDEXING"
    stage.assert_not_called()


def test_legacy_index_has_distinct_rebuild_required_response(monkeypatch):
    guard = module()
    monkeypatch.setenv("AI_SERVICE_API_KEY", "test-key")
    monkeypatch.setattr(
        guard, "_connect_index", lambda storage: Connection([(True,), (False, True)])
    )
    result = TestClient(create_app()).post(
        "/v1/search",
        headers={"Authorization": "Bearer test-key"},
        json={"board_id": str(BOARD), "question": "hello", "top_k": 3},
    )
    assert result.status_code == 503
    assert result.json()["detail"]["code"] == "KB_REINDEX_REQUIRED"
