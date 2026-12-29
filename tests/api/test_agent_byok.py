"""Tests for BYOK llm_config handling on Agent chat endpoints."""

from __future__ import annotations

import json
from contextlib import nullcontext
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.agent.runner import RunResult
from src.api.schemas import AgentChatRequest, AgentLlmConfig
from src.main import app
from src.providers.llm.factory import (
    LlmRuntimeConfig,
    UnsupportedByokProviderError,
    resolve_llm_target,
)

SERVICE_KEY = "test-internal-service-key"
HEADERS = {"Authorization": f"Bearer {SERVICE_KEY}"}
SECRET_KEY = "AIzaSyByokSecretKeyShouldNeverLeak1234"


def test_agent_llm_config_masks_secret_and_rejects_extra_fields():
    req = AgentChatRequest(
        question="Summarize sprint progress",
        board_id=uuid4(),
        llm_config={
            "provider": "gemini",
            "fallback_provider": "deepseek",
            "model_name": " gemini-2.5-flash ",
            "fallback_model_name": "deepseek-chat",
            "api_key": SECRET_KEY,
        },
    )
    assert req.llm_config is not None
    assert req.llm_config.model_name == "gemini-2.5-flash"
    assert req.llm_config.api_key.get_secret_value() == SECRET_KEY
    assert SECRET_KEY not in repr(req)
    assert SECRET_KEY not in str(req.llm_config)

    # Reject arbitrary base_url (SSRF protection)
    with pytest.raises(ValidationError):
        AgentLlmConfig(
            provider="gemini",
            api_key=SECRET_KEY,
            base_url="https://evil.example.com",  # type: ignore[call-arg]
        )

    # Reject control characters in model_name
    with pytest.raises(ValidationError):
        AgentLlmConfig(
            provider="gemini",
            model_name="gemini-2.5-flash\nInjected",
            api_key=SECRET_KEY,
        )


def test_resolve_llm_target_uses_byok_without_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_CHAT_MODEL", raising=False)

    provider, model, key = resolve_llm_target(
        LlmRuntimeConfig(
            provider="gemini",
            model_name="gemini-2.5-flash",
            api_key=SECRET_KEY,
        )
    )
    assert provider == "gemini"
    assert model == "gemini-2.5-flash"
    assert key == SECRET_KEY


def test_resolve_llm_target_supports_openai_and_deepseek_and_rejects_unknown(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("GEMINI_API_KEY", "platform-key-must-not-be-used")

    provider, model, key = resolve_llm_target(
        LlmRuntimeConfig(
            provider="deepseek",
            model_name="deepseek-chat",
            api_key=SECRET_KEY,
        )
    )
    assert (provider, model, key) == ("deepseek", "deepseek-chat", SECRET_KEY)

    provider, model, key = resolve_llm_target(
        LlmRuntimeConfig(
            provider="openai",
            model_name="gpt-4o-mini",
            api_key=SECRET_KEY,
        )
    )
    assert (provider, model, key) == ("openai", "gpt-4o-mini", SECRET_KEY)

    with pytest.raises(UnsupportedByokProviderError) as exc_info:
        resolve_llm_target(
            LlmRuntimeConfig(
                provider="unknown-provider",
                model_name="some-model",
                api_key=SECRET_KEY,
            )
        )
    assert SECRET_KEY not in str(exc_info.value)


def test_stream_endpoint_passes_llm_config_and_emits_provider_model(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("AI_SERVICE_API_KEY", SERVICE_KEY)
    monkeypatch.setattr(
        "src.api.agent.board_kb_session", lambda _board_id: nullcontext()
    )
    board_id = uuid4()
    captured: dict[str, object] = {}

    def fake_stream_chat_with_agent(
        question, board_id, *, on_event, llm_config=None, **kwargs
    ):
        captured["llm_config"] = llm_config
        on_event("start", {"request_id": "req-1", "board_id": str(board_id)})
        on_event(
            "done",
            {
                "request_id": "req-1",
                "board_id": str(board_id),
                "question": question,
                "status": "answered",
                "reason_code": "answered",
                "answer": "All tasks on track.",
                "provider": llm_config.provider if llm_config else "gemini",
                "model": (
                    llm_config.model_name
                    if llm_config
                    else "gemini-3.5-flash-lite"
                ),
                "citations": [],
                "referenced_cards": [],
                "github_references": [],
                "proposed_actions": [],
                "is_persisted": False,
            },
        )
        return RunResult("req-1", "answered", "answered", "All tasks on track.")

    monkeypatch.setattr(
        "src.api.agent.stream_chat_with_agent", fake_stream_chat_with_agent
    )

    client = TestClient(app)
    res = client.post(
        "/v1/agent/chat/stream",
        headers=HEADERS,
        json={
            "question": "How is the sprint?",
            "board_id": str(board_id),
            "llm_config": {
                "provider": "gemini",
                "model_name": "gemini-2.5-flash",
                "api_key": SECRET_KEY,
            },
        },
    )
    assert res.status_code == 200
    assert SECRET_KEY not in res.text
    assert isinstance(captured["llm_config"], LlmRuntimeConfig)
    assert captured["llm_config"].provider == "gemini"
    assert captured["llm_config"].model_name == "gemini-2.5-flash"

    done_line = [
        line.removeprefix("data: ")
        for line in res.text.splitlines()
        if line.startswith("data: ") and '"provider"' in line
    ]
    assert len(done_line) == 1
    payload = json.loads(done_line[0])
    assert payload["provider"] == "gemini"
    assert payload["model"] == "gemini-2.5-flash"


def test_chat_endpoint_returns_422_for_unsupported_byok_provider_without_leaking_key(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("AI_SERVICE_API_KEY", SERVICE_KEY)
    monkeypatch.setenv("GEMINI_API_KEY", "platform-key")
    monkeypatch.setattr(
        "src.api.agent.board_kb_session", lambda _board_id: nullcontext()
    )

    client = TestClient(app)
    res = client.post(
        "/v1/agent/chat",
        headers=HEADERS,
        json={
            "question": "Summarize board",
            "board_id": str(uuid4()),
            "llm_config": {
                "provider": "anthropic",
                "model_name": "claude-3-5-sonnet",
                "api_key": SECRET_KEY,
            },
        },
    )
    assert res.status_code == 422
    assert SECRET_KEY not in res.text
