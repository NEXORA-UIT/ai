"""Contract tests for #25: streaming fallback, non-leakage, OpenAI-compat, Gemini."""

from __future__ import annotations

import asyncio
import json
import logging

import httpx
import pytest

from src.agent.runner import Message, ModelIncompleteError, ModelReply, ToolCall
from src.api.schemas import AgentLlmConfig
from src.observability.langfuse_trace import TraceRecord, emit_trace_safely
from src.providers.llm.budget import LlmBudget
from src.providers.llm.contracts import (
    LlmHttpError,
    LlmRequest,
    LlmTransportError,
    ProviderFactory,
)
from src.providers.llm.factory import LlmRuntimeConfig, create_llm_session
from src.providers.llm.session import RequestLlmSession
from src.providers.openai_compat.client import OpenAiCompatibleLlmProvider

PRIMARY_SECRET = "sk-primary-secret-key-99999"
FALLBACK_SECRET = "sk-fallback-secret-key-88888"


def _req() -> LlmRequest:
    return LlmRequest("agent", (Message("user", "Check board status"),))


class _FakeAsyncProvider:
    def __init__(self, outcome, *, stream_deltas: tuple[str, ...] = ()) -> None:
        self._outcome = outcome
        self._stream_deltas = stream_deltas
        self.calls = 0
        self.stream_calls = 0

    async def generate(self, request: LlmRequest, *, timeout_seconds: float):
        self.calls += 1
        if isinstance(self._outcome, BaseException):
            raise self._outcome
        return self._outcome

    async def generate_stream(
        self,
        request: LlmRequest,
        *,
        timeout_seconds: float,
        on_delta=None,
    ):
        self.stream_calls += 1
        for d in self._stream_deltas:
            if on_delta is not None:
                on_delta(d)
        if isinstance(self._outcome, BaseException):
            raise self._outcome
        return self._outcome


def test_failover_reuses_transport_and_closes_both_providers_on_session_exit():
    class LoopBoundProvider(_FakeAsyncProvider):
        def __init__(self, outcome):
            super().__init__(outcome)
            self.loop = None
            self.closes = 0

        async def generate(self, request, *, timeout_seconds):
            loop = asyncio.get_running_loop()
            if self.loop is not None:
                assert self.loop is loop
            self.loop = loop
            return await super().generate(request, timeout_seconds=timeout_seconds)

        async def aclose(self):
            assert asyncio.get_running_loop() is self.loop
            self.closes += 1

    primary = LoopBoundProvider(LlmHttpError(429))
    fallback = LoopBoundProvider(ModelReply(text="Fallback reply"))
    with RequestLlmSession(
        ProviderFactory("gemini", lambda: primary),
        budget=LlmBudget(30.0),
        fallback_factory=ProviderFactory("deepseek", lambda: fallback),
        fallback_target=("deepseek", "deepseek-chat"),
    ) as session:
        session.complete(_req())
        session.complete(_req())
        assert session.active_target == ("deepseek", "deepseek-chat")
        assert (primary.closes, fallback.closes) == (0, 0)
    assert (primary.calls, fallback.calls) == (1, 2)
    assert (primary.closes, fallback.closes) == (1, 1)


@pytest.mark.parametrize(
    "primary_exc",
    [
        LlmHttpError(429),
        LlmHttpError(500),
        LlmHttpError(503),
        LlmTransportError(),
        TimeoutError("upstream timeout"),
    ],
)
def test_stream_and_complete_fallback_on_retryable_errors(
    primary_exc: BaseException,
) -> None:
    expected = ModelReply(text="Fallback succeeded.")
    primary = _FakeAsyncProvider(primary_exc)
    fallback = _FakeAsyncProvider(expected, stream_deltas=("Fallback ", "succeeded."))

    session = RequestLlmSession(
        ProviderFactory("gemini", lambda: primary),
        budget=LlmBudget(30.0),
        fallback_factory=ProviderFactory("deepseek", lambda: fallback),
    )
    deltas: list[str] = []
    reply = session.complete_stream(_req(), on_delta=deltas.append)
    assert reply is expected
    assert primary.stream_calls == 1
    assert fallback.stream_calls == 1
    assert deltas == ["Fallback ", "succeeded."]

    # Non-streaming complete() also falls back
    primary2 = _FakeAsyncProvider(primary_exc)
    fallback2 = _FakeAsyncProvider(expected)
    session2 = RequestLlmSession(
        ProviderFactory("gemini", lambda: primary2),
        budget=LlmBudget(30.0),
        fallback_factory=ProviderFactory("openai", lambda: fallback2),
    )
    assert session2.complete(_req()) is expected
    assert primary2.calls == 1
    assert fallback2.calls == 1


@pytest.mark.parametrize("status_code", [400, 401, 403])
def test_stream_and_complete_never_fallback_on_client_auth_errors(
    status_code: int,
) -> None:
    primary = _FakeAsyncProvider(LlmHttpError(status_code))
    fallback = _FakeAsyncProvider(ModelReply(text="Should never run"))

    session = RequestLlmSession(
        ProviderFactory("gemini", lambda: primary),
        budget=LlmBudget(30.0),
        fallback_factory=ProviderFactory("openai", lambda: fallback),
    )
    with pytest.raises(LlmHttpError) as exc_info:
        session.complete_stream(_req(), on_delta=lambda _d: None)
    assert exc_info.value.status_code == status_code
    assert fallback.stream_calls == 0

    session2 = RequestLlmSession(
        ProviderFactory("gemini", lambda: primary),
        budget=LlmBudget(30.0),
        fallback_factory=ProviderFactory("openai", lambda: fallback),
    )
    with pytest.raises(LlmHttpError) as exc_info2:
        session2.complete(_req())
    assert exc_info2.value.status_code == status_code
    assert fallback.calls == 0


def test_stream_never_falls_back_after_partial_delta_emitted() -> None:
    primary = _FakeAsyncProvider(LlmHttpError(503), stream_deltas=("Partial...",))
    fallback = _FakeAsyncProvider(ModelReply(text="Duplicate"))

    session = RequestLlmSession(
        ProviderFactory("gemini", lambda: primary),
        budget=LlmBudget(30.0),
        fallback_factory=ProviderFactory("deepseek", lambda: fallback),
    )
    deltas: list[str] = []
    with pytest.raises(LlmHttpError):
        session.complete_stream(_req(), on_delta=deltas.append)
    assert deltas == ["Partial..."]
    assert fallback.stream_calls == 0


def test_fallback_api_key_never_leaks_in_repr_logs_or_langfuse(
    caplog: pytest.LogCaptureFixture,
) -> None:
    schema_cfg = AgentLlmConfig(
        provider="gemini",
        api_key=PRIMARY_SECRET,
        fallback_provider="deepseek",
        fallback_model_name="deepseek-chat",
        fallback_api_key=FALLBACK_SECRET,
    )
    runtime_cfg = LlmRuntimeConfig(
        provider="gemini",
        api_key=PRIMARY_SECRET,
        fallback_provider="deepseek",
        fallback_model_name="deepseek-chat",
        fallback_api_key=FALLBACK_SECRET,
    )

    for text in (
        repr(schema_cfg),
        str(schema_cfg),
        repr(runtime_cfg),
        str(runtime_cfg),
    ):
        assert PRIMARY_SECRET not in text
        assert FALLBACK_SECRET not in text

    session = create_llm_session(llm_config=runtime_cfg)
    assert session._fallback_factory is not None
    assert PRIMARY_SECRET not in repr(session._fallback_factory)
    assert FALLBACK_SECRET not in repr(session._fallback_factory)

    with caplog.at_level(logging.INFO):
        logging.getLogger("test.secret").info("cfg=%r", runtime_cfg)
    assert PRIMARY_SECRET not in caplog.text
    assert FALLBACK_SECRET not in caplog.text

    record = TraceRecord(
        request_id="req-trace",
        board_id="board-1",
        route_kind="agent_stream",
        model="gemini-3.5-flash-lite",
        thinking_level="medium",
        status="answered",
        citation_count=0,
        llm_ttft_ms=12.0,
        e2e_ms=50.0,
        question_preview="Hello",
        answer_preview="Hi",
    )
    emit_trace_safely(record)
    assert PRIMARY_SECRET not in repr(record)
    assert FALLBACK_SECRET not in repr(record)


@pytest.mark.parametrize("provider_name", ["openai", "deepseek"])
def test_openai_compat_provider_generate_stream_tools_usage_and_client_reuse(
    provider_name: str,
) -> None:
    call_count = 0

    async def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        body = json.loads(request.content)
        if body.get("stream"):
            sse = (
                'data: {"choices":[{"delta":{"content":"Hello "},'
                '"finish_reason":null}]}\n\n'
                'data: {"choices":[{"delta":{"content":"board"},'
                '"finish_reason":"stop"}],'
                '"usage":{"prompt_tokens":10,"completion_tokens":5,'
                '"total_tokens":15}}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, content=sse.encode("utf-8"))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "get_board_summary",
                                        "arguments": "{}",
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 8,
                    "total_tokens": 28,
                },
            },
        )

    async def _run() -> None:
        provider = OpenAiCompatibleLlmProvider(
            provider=provider_name,
            api_key=PRIMARY_SECRET,
            transport=httpx.MockTransport(_handler),
        )
        try:
            reply1 = await provider.generate(_req(), timeout_seconds=10.0)
            client_after_first = provider._client
            assert client_after_first is not None
            assert reply1.tool_calls == (ToolCall("call_1", "get_board_summary", "{}"),)
            assert reply1.usage is not None
            assert reply1.usage.total_tokens == 28

            deltas: list[str] = []
            reply2 = await provider.generate_stream(
                _req(), timeout_seconds=10.0, on_delta=deltas.append
            )
            # Same pooled httpx.AsyncClient instance reused across turns
            assert provider._client is client_after_first
            assert reply2.text == "Hello board"
            assert deltas == ["Hello ", "board"]
            assert reply2.usage is not None
            assert reply2.usage.total_tokens == 15
        finally:
            await provider.aclose()
        assert provider._client is None

    asyncio.run(_run())
    assert call_count == 2


def test_openai_compat_provider_error_mapping() -> None:
    async def _error_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": "rate_limit"})

    async def _length_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "length", "message": {"content": "cut"}}]
            },
        )

    async def _run() -> None:
        p429 = OpenAiCompatibleLlmProvider(
            provider="openai",
            api_key=PRIMARY_SECRET,
            transport=httpx.MockTransport(_error_handler),
        )
        try:
            with pytest.raises(LlmHttpError) as exc_info:
                await p429.generate(_req(), timeout_seconds=5.0)
            assert exc_info.value.status_code == 429
        finally:
            await p429.aclose()

        p_len = OpenAiCompatibleLlmProvider(
            provider="deepseek",
            api_key=PRIMARY_SECRET,
            transport=httpx.MockTransport(_length_handler),
        )
        try:
            with pytest.raises(ModelIncompleteError):
                await p_len.generate(_req(), timeout_seconds=5.0)
        finally:
            await p_len.aclose()

    asyncio.run(_run())
