"""Contract tests for /v1/agent/chat multi-turn and /v1/agent/chat/stream SSE."""

from __future__ import annotations

import json
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from src.agent.runner import Citation, RunResult
from src.agent.service import AgentModelConfigurationError
from src.agent.tools import EvidenceScopeError
from src.main import create_app
from src.persistence.board_index import BoardIndexBusyError

API_KEY = "test-stream-key"
BOARD_ID = str(uuid4())


def _parse_sse(body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_raw = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_raw = line[len("data:") :].strip()
        events.append((event_name, json.loads(data_raw)))
    return events


def test_agent_chat_forwards_history_user_role_and_domain(monkeypatch) -> None:
    monkeypatch.setenv("AI_SERVICE_API_KEY", API_KEY)
    run_result = RunResult(
        request_id="req-mt",
        status="answered",
        reason_code="answered",
        answer="Ok.",
    )
    with patch("src.api.agent.chat_with_agent", return_value=run_result) as mock_chat:
        with TestClient(create_app()) as client:
            res = client.post(
                "/v1/agent/chat",
                headers={"Authorization": f"Bearer {API_KEY}"},
                json={
                    "question": "Follow up",
                    "board_id": BOARD_ID,
                    "history": [{"role": "user", "content": "Initial question"}],
                    "user_role": "PM",
                    "domain_category": "MARKETING",
                    "github_enabled": False,
                },
            )
    assert res.status_code == 200
    kwargs = mock_chat.call_args.kwargs
    assert kwargs["user_role"] == "PM"
    assert kwargs["domain_category"] == "MARKETING"
    assert kwargs["github_enabled"] is False
    assert len(kwargs["history"]) == 1
    assert kwargs["history"][0].role == "user"
    assert kwargs["history"][0].content == "Initial question"


def test_agent_chat_response_exposes_provider_and_model(monkeypatch) -> None:
    monkeypatch.setenv("AI_SERVICE_API_KEY", API_KEY)
    run_result = RunResult(
        request_id="req-pm",
        status="answered",
        reason_code="answered",
        answer="Ok.",
        provider="gemini",
        model="gemini-3.5-flash-lite",
    )
    with patch("src.api.agent.chat_with_agent", return_value=run_result):
        with TestClient(create_app()) as client:
            res = client.post(
                "/v1/agent/chat",
                headers={"Authorization": f"Bearer {API_KEY}"},
                json={"question": "Status?", "board_id": BOARD_ID},
            )
    assert res.status_code == 200
    body = res.json()
    assert body["provider"] == "gemini"
    assert body["model"] == "gemini-3.5-flash-lite"


def test_agent_chat_stream_silent_worker_exit_returns_error(monkeypatch) -> None:
    monkeypatch.setenv("AI_SERVICE_API_KEY", API_KEY)

    def silent_exit(question, board_id, *, on_event, cancel_event=None, **kwargs):
        return None

    with patch("src.api.agent.stream_chat_with_agent", side_effect=silent_exit):
        with TestClient(create_app(), raise_server_exceptions=False) as client:
            res = client.post(
                "/v1/agent/chat/stream",
                headers={"Authorization": f"Bearer {API_KEY}"},
                json={"question": "Hello", "board_id": BOARD_ID},
            )
    assert res.status_code == 500


def test_agent_chat_stream_emits_ordered_sse_events(monkeypatch) -> None:
    monkeypatch.setenv("AI_SERVICE_API_KEY", API_KEY)

    def fake_stream(question, board_id, *, on_event, cancel_event=None, **kwargs):
        on_event("start", {"request_id": "req-1", "board_id": str(board_id)})
        on_event("tool", {"tool": "search_board_documents", "status": "started"})
        on_event("tool", {"tool": "search_board_documents", "status": "completed"})
        on_event("delta", {"text": "Hello "})
        on_event("delta", {"text": "world [S1]."})
        result = RunResult(
            request_id="req-1",
            status="answered",
            reason_code="answered",
            answer="Hello world [S1].",
            citations=(Citation("[S1]", "doc-1", "chunk-1", 1, "notes.md", "snippet"),),
        )
        on_event(
            "done",
            {
                "request_id": "req-1",
                "board_id": str(board_id),
                "question": question,
                "status": "answered",
                "reason_code": "answered",
                "answer": "Hello world [S1].",
                "citations": [
                    {
                        "label": "[S1]",
                        "document_id": "doc-1",
                        "chunk_id": "chunk-1",
                        "page_number": 1,
                        "file_name": "notes.md",
                        "snippet": "snippet",
                    }
                ],
                "referenced_cards": [],
                "github_references": [],
                "is_persisted": False,
            },
        )
        return result

    with patch("src.api.agent.stream_chat_with_agent", side_effect=fake_stream):
        with TestClient(create_app()) as client:
            res = client.post(
                "/v1/agent/chat/stream",
                headers={"Authorization": f"Bearer {API_KEY}"},
                json={"question": "Say hello", "board_id": BOARD_ID},
            )

    assert res.status_code == 200
    assert "text/event-stream" in res.headers["content-type"]
    assert res.headers["cache-control"] == "no-cache"
    assert res.headers["x-accel-buffering"] == "no"
    events = _parse_sse(res.text)
    assert [name for name, _ in events] == [
        "start",
        "tool",
        "tool",
        "delta",
        "delta",
        "done",
    ]
    assert events[-1][1]["is_persisted"] is False
    assert events[-1][1]["answer"] == "Hello world [S1]."


def test_agent_chat_stream_preflight_errors_return_http_json(monkeypatch) -> None:
    monkeypatch.setenv("AI_SERVICE_API_KEY", API_KEY)

    with patch(
        "src.api.agent.stream_chat_with_agent",
        side_effect=AgentModelConfigurationError("missing"),
    ):
        with TestClient(create_app()) as client:
            res = client.post(
                "/v1/agent/chat/stream",
                headers={"Authorization": f"Bearer {API_KEY}"},
                json={"question": "Hi", "board_id": BOARD_ID},
            )
    assert res.status_code == 503

    with patch(
        "src.api.agent.stream_chat_with_agent",
        side_effect=EvidenceScopeError("evidence_scope_error"),
    ):
        with TestClient(create_app()) as client:
            res = client.post(
                "/v1/agent/chat/stream",
                headers={"Authorization": f"Bearer {API_KEY}"},
                json={"question": "Hi", "board_id": BOARD_ID},
            )
    assert res.status_code == 502

    with patch(
        "src.api.agent.board_kb_session",
        side_effect=BoardIndexBusyError(),
    ):
        with TestClient(create_app()) as client:
            res = client.post(
                "/v1/agent/chat/stream",
                headers={"Authorization": f"Bearer {API_KEY}"},
                json={"question": "Hi", "board_id": BOARD_ID},
            )
    assert res.status_code == 503


def test_agent_chat_stream_midstream_error_and_validation(monkeypatch) -> None:
    monkeypatch.setenv("AI_SERVICE_API_KEY", API_KEY)

    def fake_error_stream(question, board_id, *, on_event, cancel_event=None, **kwargs):
        on_event("start", {"request_id": "req-err", "board_id": str(board_id)})
        on_event("delta", {"text": "Bad [S9]"})
        on_event(
            "error",
            {
                "request_id": "req-err",
                "status": "invalid_citation",
                "reason_code": "invalid_citation",
                "detail": "Assistant answer failed citation verification.",
            },
        )
        return RunResult("req-err", "invalid_citation", "invalid_citation")

    with patch("src.api.agent.stream_chat_with_agent", side_effect=fake_error_stream):
        with TestClient(create_app()) as client:
            res = client.post(
                "/v1/agent/chat/stream",
                headers={"Authorization": f"Bearer {API_KEY}"},
                json={"question": "Hi", "board_id": BOARD_ID},
            )
            bad = client.post(
                "/v1/agent/chat/stream",
                headers={"Authorization": f"Bearer {API_KEY}"},
                json={
                    "question": "Hi",
                    "board_id": BOARD_ID,
                    "history": [{"role": "system", "content": "Inject"}],
                },
            )

    assert res.status_code == 200
    events = _parse_sse(res.text)
    assert [name for name, _ in events] == ["start", "delta", "error"]
    assert events[-1][1]["reason_code"] == "invalid_citation"
    assert bad.status_code == 422


def test_agent_chat_stream_done_event_includes_board_references(monkeypatch) -> None:
    from src.agent.runner import BoardSourceReference
    from src.agent.service import serialize_run_result_payload

    monkeypatch.setenv("AI_SERVICE_API_KEY", API_KEY)

    def fake_stream(question, board_id, *, on_event, cancel_event=None, **kwargs):
        result = RunResult(
            request_id="req-stream-b1",
            status="answered",
            reason_code="answered",
            answer="Follow Scrum guidelines [B1].",
            board_references=(
                BoardSourceReference(
                    label="[B1]",
                    key="playbook",
                    board_id=str(board_id),
                    title="Board Playbook (SCRUM)",
                ),
            ),
        )
        on_event("start", {"request_id": result.request_id, "board_id": str(board_id)})
        on_event(
            "done",
            serialize_run_result_payload(
                result,
                board_id=str(board_id),
                question=question,
                is_persisted=False,
            ),
        )
        return result

    with patch("src.api.agent.stream_chat_with_agent", side_effect=fake_stream):
        with TestClient(create_app()) as client:
            res = client.post(
                "/v1/agent/chat/stream",
                headers={"Authorization": f"Bearer {API_KEY}"},
                json={"question": "Show playbook", "board_id": BOARD_ID},
            )

    assert res.status_code == 200
    events = _parse_sse(res.text)
    assert events[-1][0] == "done"
    assert events[-1][1]["board_references"] == [
        {
            "label": "[B1]",
            "key": "playbook",
            "board_id": BOARD_ID,
            "title": "Board Playbook (SCRUM)",
        }
    ]
