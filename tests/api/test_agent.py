"""Unit and integration tests for the /v1/agent/chat HTTP endpoint."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from src.agent.runner import Citation, RunResult
from src.agent.service import AgentModelConfigurationError
from src.main import create_app
from src.persistence.errors import DatabaseConnectionError

API_KEY = "test-service-key"
BOARD_ID = "11111111-1111-4111-8111-111111111111"
DOC_ID = "22222222-2222-4222-8222-222222222222"
CHUNK_ID = "33333333-3333-4333-8333-333333333333"


def _post(client: TestClient, **overrides):
    payload = {
        "question": "What is the policy for vacation?",
        "board_id": BOARD_ID,
        "top_k": 5,
    }
    payload.update(overrides)
    headers = overrides.pop("headers", {"Authorization": f"Bearer {API_KEY}"})
    return client.post("/v1/agent/chat", headers=headers, json=payload)


def test_agent_chat_requires_service_key(monkeypatch):
    monkeypatch.setenv("AI_SERVICE_API_KEY", API_KEY)
    with TestClient(create_app()) as client:
        res_no_auth = client.post(
            "/v1/agent/chat",
            json={"question": "q", "board_id": BOARD_ID},
        )
        assert res_no_auth.status_code == 401

        res_wrong_auth = client.post(
            "/v1/agent/chat",
            headers={"Authorization": "Bearer wrong-key"},
            json={"question": "q", "board_id": BOARD_ID},
        )
        assert res_wrong_auth.status_code == 401


def test_agent_chat_unconfigured_service_key(monkeypatch):
    monkeypatch.delenv("AI_SERVICE_API_KEY", raising=False)
    with TestClient(create_app()) as client:
        res = client.post(
            "/v1/agent/chat",
            headers={"Authorization": "Bearer any-key"},
            json={"question": "q", "board_id": BOARD_ID},
        )
        assert res.status_code == 503
        assert "not configured" in res.json()["detail"]


@pytest.mark.parametrize(
    ("payload", "expected_msg"),
    [
        ({"question": "   ", "board_id": BOARD_ID}, "question"),
        ({"question": "valid?", "board_id": "bad-uuid"}, "uuid"),
        ({"question": "valid?", "board_id": BOARD_ID, "top_k": 0}, "top_k"),
        ({"question": "valid?", "board_id": BOARD_ID, "top_k": 50}, "top_k"),
    ],
)
def test_agent_chat_validates_request_body(monkeypatch, payload, expected_msg):
    monkeypatch.setenv("AI_SERVICE_API_KEY", API_KEY)
    with TestClient(create_app()) as client:
        res = client.post(
            "/v1/agent/chat",
            headers={"Authorization": f"Bearer {API_KEY}"},
            json=payload,
        )
        assert res.status_code == 422


def test_agent_chat_successful_answer(monkeypatch):
    monkeypatch.setenv("AI_SERVICE_API_KEY", API_KEY)
    run_result = RunResult(
        request_id="req-123",
        status="answered",
        reason_code="answered",
        answer="Employees get 15 days of vacation per year [S1].",
        citations=(
            Citation(
                label="[S1]",
                document_id=DOC_ID,
                chunk_id=CHUNK_ID,
                page_number=4,
                file_name="vacation_policy.pdf",
                snippet="Employees get 15 days of annual leave.",
            ),
        ),
    )

    with patch("src.api.agent.chat_with_agent", return_value=run_result):
        with TestClient(create_app()) as client:
            res = _post(client)

    assert res.status_code == 200
    data = res.json()
    assert data["request_id"] == "req-123"
    assert data["board_id"] == BOARD_ID
    assert data["status"] == "answered"
    assert data["reason_code"] == "answered"
    assert data["answer"] == "Employees get 15 days of vacation per year [S1]."
    assert len(data["citations"]) == 1
    assert data["citations"][0] == {
        "label": "[S1]",
        "document_id": DOC_ID,
        "chunk_id": CHUNK_ID,
        "page_number": 4,
        "file_name": "vacation_policy.pdf",
        "snippet": "Employees get 15 days of annual leave.",
    }


def test_agent_chat_insufficient_evidence(monkeypatch):
    monkeypatch.setenv("AI_SERVICE_API_KEY", API_KEY)
    run_result = RunResult(
        request_id="req-456",
        status="insufficient_evidence",
        reason_code="insufficient_evidence",
        answer=None,
        citations=(),
    )

    with patch("src.api.agent.chat_with_agent", return_value=run_result):
        with TestClient(create_app()) as client:
            res = _post(client)

    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "insufficient_evidence"
    assert data["answer"] is None
    assert data["citations"] == []


def test_agent_chat_returns_503_when_model_not_configured(monkeypatch):
    monkeypatch.setenv("AI_SERVICE_API_KEY", API_KEY)

    with patch(
        "src.api.agent.chat_with_agent",
        side_effect=AgentModelConfigurationError("GEMINI_API_KEY missing"),
    ):
        with TestClient(create_app()) as client:
            res = _post(client)

    assert res.status_code == 503
    assert "AI model is not configured" in res.json()["detail"]


def test_agent_chat_returns_503_when_db_unavailable(monkeypatch):
    monkeypatch.setenv("AI_SERVICE_API_KEY", API_KEY)

    with patch(
        "src.api.agent.chat_with_agent",
        side_effect=DatabaseConnectionError("Connection lost"),
    ):
        with TestClient(create_app()) as client:
            res = _post(client)

    assert res.status_code == 503
    assert "database is unavailable" in res.json()["detail"]


def test_agent_chat_with_referenced_cards(monkeypatch):
    from src.agent.runner import CardReference

    monkeypatch.setenv("AI_SERVICE_API_KEY", API_KEY)
    run_result = RunResult(
        request_id="req-789",
        status="answered",
        reason_code="answered",
        answer="Có 2 thẻ liên quan: [C1] và [C2].",
        citations=(),
        referenced_cards=(
            CardReference(label="[C1]", card_id="c1", title="Card 1"),
            CardReference(label="[C2]", card_id="c2", title="Card 2"),
        ),
    )

    with patch("src.api.agent.chat_with_agent", return_value=run_result):
        with TestClient(create_app()) as client:
            res = _post(client)

    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "answered"
    assert len(data["referenced_cards"]) == 2
    assert data["referenced_cards"][0] == {
        "label": "[C1]",
        "card_id": "c1",
        "title": "Card 1",
    }


def test_agent_chat_with_board_summary_response(monkeypatch):
    monkeypatch.setenv("AI_SERVICE_API_KEY", API_KEY)
    run_result = RunResult(
        request_id="req-summary",
        status="answered",
        reason_code="answered",
        answer="Board có 10 thẻ đang làm và 2 thẻ quá hạn.",
        citations=(),
        referenced_cards=(),
    )

    with patch("src.api.agent.chat_with_agent", return_value=run_result):
        with TestClient(create_app()) as client:
            res = _post(client, question="Tóm tắt Board hiện tại")

    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "answered"
    assert data["answer"] == "Board có 10 thẻ đang làm và 2 thẻ quá hạn."
    assert data["citations"] == []
    assert data["referenced_cards"] == []
    assert data["github_references"] == []
    assert data["board_references"] == []


def test_agent_chat_maps_board_references(monkeypatch):
    from src.agent.runner import BoardSourceReference

    monkeypatch.setenv("AI_SERVICE_API_KEY", API_KEY)
    run_result = RunResult(
        request_id="req-pb",
        status="answered",
        reason_code="answered",
        answer="Follow the Scrum playbook rules [B1].",
        board_references=(
            BoardSourceReference(
                label="[B1]",
                key="playbook",
                board_id=BOARD_ID,
                title="Board Playbook (SCRUM)",
            ),
        ),
    )

    with patch("src.api.agent.chat_with_agent", return_value=run_result):
        with TestClient(create_app()) as client:
            res = _post(client, question="What are the board rules?")

    assert res.status_code == 200
    assert res.json()["board_references"] == [
        {
            "label": "[B1]",
            "key": "playbook",
            "board_id": BOARD_ID,
            "title": "Board Playbook (SCRUM)",
        }
    ]


def test_agent_chat_forwards_github_enabled_and_maps_github_references(monkeypatch):
    from src.agent.runner import GitHubReference

    monkeypatch.setenv("AI_SERVICE_API_KEY", API_KEY)
    run_result = RunResult(
        request_id="req-gh",
        status="answered",
        reason_code="answered",
        answer="Endpoint lives in src/api/agent.py [G1].",
        github_references=(
            GitHubReference(
                label="[G1]",
                repository="NEXORA-UIT/ai",
                kind="file",
                path="src/api/agent.py",
                url="https://github.com/NEXORA-UIT/ai/blob/staging/src/api/agent.py",
                title="src/api/agent.py",
            ),
        ),
    )

    with patch("src.api.agent.chat_with_agent", return_value=run_result) as mock_chat:
        with TestClient(create_app()) as client:
            res = _post(client, github_enabled=True)

    assert res.status_code == 200
    assert mock_chat.call_args.kwargs["github_enabled"] is True
    assert res.json()["github_references"] == [
        {
            "label": "[G1]",
            "repository": "NEXORA-UIT/ai",
            "kind": "file",
            "identifier": None,
            "path": "src/api/agent.py",
            "url": "https://github.com/NEXORA-UIT/ai/blob/staging/src/api/agent.py",
            "title": "src/api/agent.py",
        }
    ]


def test_agent_chat_maps_github_permission_error_to_502(monkeypatch):
    monkeypatch.setenv("AI_SERVICE_API_KEY", API_KEY)
    with patch(
        "src.api.agent.chat_with_agent",
        side_effect=PermissionError("internal_key_mismatch"),
    ):
        with TestClient(create_app()) as client:
            res = _post(client, github_enabled=True)

    assert res.status_code == 502
    assert res.json() == {"detail": "GitHub integration authentication failed"}
    assert "internal_key_mismatch" not in res.text


def test_agent_chat_maps_evidence_scope_error_to_502_not_422(monkeypatch):
    from src.agent.tools import EvidenceScopeError

    monkeypatch.setenv("AI_SERVICE_API_KEY", API_KEY)
    with patch(
        "src.api.agent.chat_with_agent",
        side_effect=EvidenceScopeError("evidence_scope_error"),
    ):
        with TestClient(create_app()) as client:
            res = _post(client, github_enabled=True)
            schema = client.get("/openapi.json").json()

    assert res.status_code == 502
    assert res.json() == {"detail": "Upstream evidence scope validation failed"}
    post_responses = schema["paths"]["/v1/agent/chat"]["post"]["responses"]
    assert "502" in post_responses
