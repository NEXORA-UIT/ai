"""API contract tests for proposed_actions on chat and SSE endpoints."""

from __future__ import annotations

import json
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from src.agent.proposal_tools import ProposedAction
from src.agent.runner import RunResult
from src.agent.service import serialize_run_result_payload
from src.main import create_app

API_KEY = "test-proposal-api-key"
BOARD_ID = str(uuid4())


def _sample_action() -> ProposedAction:
    return ProposedAction(
        client_proposal_id="prop-1",
        action_type="CREATE_CARD",
        summary="Create Q4 landing copy card",
        payload_json={
            "title": "Write Q4 landing copy",
            "priority": "HIGH",
            "suggestedAssigneeIds": ["u-mkt"],
            "assignmentWarning": None,
        },
        target_snapshots_json=(),
    )


def test_agent_chat_serializes_proposed_actions_and_defaults_empty(monkeypatch) -> None:
    monkeypatch.setenv("AI_SERVICE_API_KEY", API_KEY)
    action = _sample_action()
    with patch(
        "src.api.agent.chat_with_agent",
        return_value=RunResult(
            request_id="req-prop",
            status="answered",
            reason_code="answered",
            answer="Proposed 1 card for review.",
            proposed_actions=(action,),
        ),
    ):
        with TestClient(create_app()) as client:
            res = client.post(
                "/v1/agent/chat",
                headers={"Authorization": f"Bearer {API_KEY}"},
                json={
                    "question": "Create landing copy card",
                    "board_id": BOARD_ID,
                    "user_role": "PM",
                },
            )
    assert res.status_code == 200
    assert res.json()["proposed_actions"] == [action.to_dict()]

    # Empty default stays backward-compatible.
    with patch(
        "src.api.agent.chat_with_agent",
        return_value=RunResult("req-empty", "answered", "answered", "Hi"),
    ):
        with TestClient(create_app()) as client:
            res_empty = client.post(
                "/v1/agent/chat",
                headers={"Authorization": f"Bearer {API_KEY}"},
                json={"question": "Hi", "board_id": BOARD_ID},
            )
    assert res_empty.status_code == 200
    assert res_empty.json()["proposed_actions"] == []


def test_agent_chat_stream_done_event_includes_proposed_actions(monkeypatch) -> None:
    monkeypatch.setenv("AI_SERVICE_API_KEY", API_KEY)
    action = _sample_action()

    def fake_stream(question, board_id, *, on_event, cancel_event=None, **kwargs):
        result = RunResult(
            request_id="req-stream-prop",
            status="answered",
            reason_code="answered",
            answer="Proposed 1 card.",
            proposed_actions=(action,),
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
                json={
                    "question": "Create card",
                    "board_id": BOARD_ID,
                    "user_role": "OWNER",
                },
            )
    assert res.status_code == 200
    blocks = [b for b in res.text.strip().split("\n\n") if b.strip()]
    done_lines = [line for line in blocks[-1].splitlines() if line.startswith("data:")]
    done_payload = json.loads(done_lines[0][len("data:") :].strip())
    assert done_payload["is_persisted"] is False
    assert done_payload["proposed_actions"] == [action.to_dict()]
