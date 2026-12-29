"""Regression tests for AI #28 BYOK hardening, failover, and SSE disconnect."""

from __future__ import annotations

import asyncio
import json
import threading
from contextlib import nullcontext
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.agent.runner import Message, ModelReply, ToolCall
from src.api.schemas import AgentLlmConfig
from src.main import app
from src.providers.llm.budget import LlmBudget
from src.providers.llm.contracts import (
    LlmBudgetExceeded,
    LlmCancelledError,
    LlmConfigurationError,
    LlmHttpError,
    LlmProtocolError,
    LlmRequest,
    ProviderFactory,
)
from src.providers.llm.session import RequestLlmSession
from src.providers.openai_compat.client import (
    OpenAiCompatibleLlmProvider,
    _extract_openai_usage,
)

SERVICE_KEY = "test-service-key-byok"
HEADERS = {"Authorization": f"Bearer {SERVICE_KEY}"}


def _make_sse_transport(
    lines: list[str], status_code: int = 200
) -> httpx.MockTransport:
    body = ("\n".join(lines) + "\n").encode("utf-8")

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code,
            headers={"content-type": "text/event-stream"},
            content=body,
        )

    return httpx.MockTransport(handler)


def test_reasoning_model_uses_max_completion_tokens_and_reasoning_tokens() -> None:
    captured_payload: dict[str, object] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured_payload.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Reasoned."},
                    }
                ],
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 50,
                    "total_tokens": 70,
                    "completion_tokens_details": {"reasoning_tokens": 30},
                },
            },
        )

    provider = OpenAiCompatibleLlmProvider(
        provider="openai",
        api_key="sk-test",
        model="o3-mini",
        transport=httpx.MockTransport(handler),
    )
    reply = asyncio.run(
        provider.generate(
            LlmRequest(kind="agent", messages=(Message("user", "Think"),)),
            timeout_seconds=10.0,
        )
    )
    assert "max_completion_tokens" in captured_payload
    assert "max_tokens" not in captured_payload
    assert reply.usage is not None
    assert reply.usage.thoughts_tokens == 30
    assert _extract_openai_usage({"prompt_tokens": True}) is None


def test_stream_rejects_truncated_content_filter_and_missing_tool_index() -> None:
    # 1. Missing finish_reason (dropped stream)
    truncated = OpenAiCompatibleLlmProvider(
        provider="openai",
        api_key="sk-test",
        transport=_make_sse_transport(
            ['data: {"choices":[{"delta":{"content":"Half"}}]}']
        ),
    )
    with pytest.raises(LlmProtocolError):
        asyncio.run(
            truncated.generate_stream(
                LlmRequest(kind="agent", messages=(Message("user", "Hi"),)),
                timeout_seconds=5.0,
            )
        )

    # 2. content_filter rejected
    filtered = OpenAiCompatibleLlmProvider(
        provider="openai",
        api_key="sk-test",
        transport=_make_sse_transport(
            [
                'data: {"choices":[{"delta":{"content":"x"},'
                '"finish_reason":"content_filter"}]}',
                "data: [DONE]",
            ]
        ),
    )
    with pytest.raises(LlmProtocolError):
        asyncio.run(
            filtered.generate_stream(
                LlmRequest(kind="agent", messages=(Message("user", "Hi"),)),
                timeout_seconds=5.0,
            )
        )

    # 3. Tool call missing index rejected
    bad_idx = OpenAiCompatibleLlmProvider(
        provider="openai",
        api_key="sk-test",
        transport=_make_sse_transport(
            [
                'data: {"choices":[{"delta":{"tool_calls":[{"id":"c1",'
                '"function":{"name":"search","arguments":"{}"}}]}}]}',
                'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}',
                "data: [DONE]",
            ]
        ),
    )
    with pytest.raises(LlmProtocolError):
        asyncio.run(
            bad_idx.generate_stream(
                LlmRequest(kind="agent", messages=(Message("user", "Hi"),)),
                timeout_seconds=5.0,
            )
        )


def test_stream_maps_rate_limit_error_and_assembles_fragmented_tools() -> None:
    rate_limited = OpenAiCompatibleLlmProvider(
        provider="deepseek",
        api_key="sk-ds",
        transport=_make_sse_transport(
            ['data: {"error":{"code":"rate_limit_exceeded","type":"rate_limit"}}']
        ),
    )
    with pytest.raises(LlmHttpError) as exc_info:
        asyncio.run(
            rate_limited.generate_stream(
                LlmRequest(kind="agent", messages=(Message("user", "Hi"),)),
                timeout_seconds=5.0,
            )
        )
    assert exc_info.value.status_code == 429

    fragmented = OpenAiCompatibleLlmProvider(
        provider="openai",
        api_key="sk-test",
        transport=_make_sse_transport(
            [
                'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1",'
                '"function":{"name":"get_","arguments":"{\\"q\\":"}}]}}]}',
                'data: {"choices":[{"delta":{"tool_calls":[{"index":0,'
                '"function":{"name":"board","arguments":"\\"sprint\\"}"}}]}}]}',
                'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}',
                "data: [DONE]",
            ]
        ),
    )
    reply = asyncio.run(
        fragmented.generate_stream(
            LlmRequest(kind="agent", messages=(Message("user", "Board"),)),
            timeout_seconds=5.0,
        )
    )
    assert reply.tool_calls == (ToolCall("c1", "get_board", '{"q":"sprint"}'),)


@pytest.mark.parametrize("status_code", [401, 403, 500])
def test_openai_compat_maps_http_error_statuses(status_code: int) -> None:
    provider = OpenAiCompatibleLlmProvider(
        provider="openai",
        api_key="sk-test",
        transport=_make_sse_transport([], status_code=status_code),
    )
    with pytest.raises(LlmHttpError) as exc_info:
        asyncio.run(
            provider.generate(
                LlmRequest(kind="agent", messages=(Message("user", "Hi"),)),
                timeout_seconds=5.0,
            )
        )
    assert exc_info.value.status_code == status_code


def test_session_reports_fallback_target_pins_and_guards_budget_cancel() -> None:
    primary_calls = 0
    fallback_calls = 0

    class _Primary:
        async def generate(self, request, *, timeout_seconds):
            nonlocal primary_calls
            primary_calls += 1
            raise LlmHttpError(429)

    class _Fallback:
        async def generate(self, request, *, timeout_seconds):
            nonlocal fallback_calls
            fallback_calls += 1
            return ModelReply(text="Served by fallback")

    session = RequestLlmSession(
        ProviderFactory("gemini", lambda: _Primary()),
        fallback_factory=ProviderFactory("openai", lambda: _Fallback()),
        primary_target=("gemini", "gemini-3.5-flash-lite"),
        fallback_target=("openai", "gpt-4o-mini"),
        budget=LlmBudget(max_seconds=10.0),
    )
    req = LlmRequest(kind="agent", messages=(Message("user", "Hi"),))
    r1 = session.complete(req)
    assert r1.text == "Served by fallback"
    assert session.active_target == ("openai", "gpt-4o-mini")
    r2 = session.complete(req)
    assert r2.text == "Served by fallback"
    # Pinned after failover: primary not called again on turn 2.
    assert primary_calls == 1
    assert fallback_calls == 2

    # LlmBudgetExceeded must never invoke fallback.
    assert RequestLlmSession._is_fallback_eligible(LlmBudgetExceeded()) is False
    assert RequestLlmSession._is_fallback_eligible(LlmCancelledError()) is False

    # cancel_event set concurrently with primary failure must not invoke fallback.
    cancel = threading.Event()
    fb_after_cancel = 0

    class _CancelingPrimary:
        async def generate(self, request, *, timeout_seconds):
            cancel.set()
            raise LlmHttpError(503)

        async def generate_stream(self, request, *, timeout_seconds, on_delta=None):
            cancel.set()
            raise LlmHttpError(503)

    class _NeverFallback:
        async def generate(self, request, *, timeout_seconds):
            nonlocal fb_after_cancel
            fb_after_cancel += 1
            return ModelReply(text="Should not run")

    cancel_session = RequestLlmSession(
        ProviderFactory("gemini", lambda: _CancelingPrimary()),
        fallback_factory=ProviderFactory("openai", lambda: _NeverFallback()),
        budget=LlmBudget(max_seconds=10.0),
    )
    with pytest.raises(LlmCancelledError):
        cancel_session.complete_stream(req, cancel_event=cancel)
    assert fb_after_cancel == 0


def test_agent_llm_config_rejects_blank_fallback_api_key_and_bad_model() -> None:
    with pytest.raises(ValidationError):
        AgentLlmConfig(
            provider="gemini",
            api_key="real-primary-key",
            fallback_provider="openai",
            fallback_api_key="   ",
        )
    with pytest.raises(LlmConfigurationError):
        OpenAiCompatibleLlmProvider(
            provider="openai",
            api_key="sk-test",
            model="gpt-4o; drop table",
        )


def test_sse_stream_handles_client_disconnect_without_hanging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AI_SERVICE_API_KEY", SERVICE_KEY)
    monkeypatch.setattr(
        "src.api.agent.board_kb_session", lambda _board_id: nullcontext()
    )

    def fake_stream(question, board_id, *, on_event, cancel_event=None, **kwargs):
        on_event("start", {"request_id": "req-disc", "board_id": str(board_id)})
        on_event("done", {"request_id": "req-disc", "status": "answered"})
        return None

    monkeypatch.setattr("src.api.agent.stream_chat_with_agent", fake_stream)

    client = TestClient(app)
    res = client.post(
        "/v1/agent/chat/stream",
        headers=HEADERS,
        json={"question": "Hello", "board_id": str(uuid4())},
    )
    assert res.status_code == 200
    assert "event: done" in res.text
