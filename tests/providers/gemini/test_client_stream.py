"""Unit tests for Gemini streaming generation and session cancellation."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest
from google.genai import errors, types

from src.agent.runner import Message, ModelIncompleteError
from src.agent.tools import tool_schema
from src.providers.gemini.client import GeminiLlmProvider
from src.providers.llm.budget import LlmBudget
from src.providers.llm.contracts import (
    LlmCancelledError,
    LlmHttpError,
    LlmRequest,
    ProviderFactory,
)
from src.providers.llm.session import RequestLlmSession


def _chunk(parts: list[types.Part], *, finish_reason: str | None = None):
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=parts),
                finish_reason=finish_reason,
            )
        ]
    )


def _agent_request() -> LlmRequest:
    return LlmRequest(
        "agent",
        (Message("user", "Hello"),),
        tools=(tool_schema(100),),
    )


class FakeStreamClient:
    def __init__(
        self, chunks, *, error: BaseException | None = None, delay: float = 0.0
    ):
        self._chunks = chunks
        self._error = error
        self._delay = delay
        self.closed = False
        self.aio = SimpleNamespace(models=self, aclose=self._aclose)

    async def _aclose(self) -> None:
        self.closed = True

    def close(self) -> None:
        self.closed = True

    async def generate_content_stream(self, *, model, contents, config):
        async def _iter():
            for item in self._chunks:
                if self._delay:
                    await asyncio.sleep(self._delay)
                yield item
            if self._error is not None:
                raise self._error

        return _iter()


def test_generate_stream_emits_deltas_in_order_and_skips_thoughts() -> None:
    client = FakeStreamClient(
        [
            _chunk([types.Part(text="internal thinking", thought=True)]),
            _chunk([types.Part(text="Hello ")]),
            _chunk([types.Part(text="world [S1]!")], finish_reason="STOP"),
        ]
    )
    provider = GeminiLlmProvider(
        api_key="test-key", client_factory=lambda **_kw: client
    )
    deltas: list[str] = []
    reply = asyncio.run(
        provider.generate_stream(
            _agent_request(), timeout_seconds=10.0, on_delta=deltas.append
        )
    )
    assert deltas == ["Hello ", "world [S1]!"]
    assert reply.text == "Hello world [S1]!"
    assert reply.tool_calls == ()
    assert client.closed is True


def test_generate_stream_handles_function_call_chunks() -> None:
    client = FakeStreamClient(
        [
            _chunk([types.Part(text="Checking... ")]),
            _chunk(
                [
                    types.Part(
                        function_call=types.FunctionCall(
                            id="fc-1",
                            name="search_board_documents",
                            args={"query": "roadmap"},
                        )
                    )
                ],
                finish_reason="STOP",
            ),
        ]
    )
    provider = GeminiLlmProvider(
        api_key="test-key", client_factory=lambda **_kw: client
    )
    deltas: list[str] = []
    reply = asyncio.run(
        provider.generate_stream(
            _agent_request(), timeout_seconds=10.0, on_delta=deltas.append
        )
    )
    assert deltas == ["Checking... "]
    assert len(reply.tool_calls) == 1
    assert reply.tool_calls[0].name == "search_board_documents"
    assert reply.provider_items
    assert client.closed is True


def test_generate_stream_max_tokens_and_midstream_api_error() -> None:
    incomplete_client = FakeStreamClient(
        [_chunk([types.Part(text="Half")], finish_reason="MAX_TOKENS")]
    )
    provider = GeminiLlmProvider(
        api_key="test-key", client_factory=lambda **_kw: incomplete_client
    )
    with pytest.raises(ModelIncompleteError):
        asyncio.run(provider.generate_stream(_agent_request(), timeout_seconds=10.0))
    assert incomplete_client.closed is True

    error_client = FakeStreamClient(
        [_chunk([types.Part(text="Partial ")])],
        error=errors.APIError(503, {"error": {"message": "overloaded"}}),
    )
    provider_err = GeminiLlmProvider(
        api_key="test-key", client_factory=lambda **_kw: error_client
    )
    with pytest.raises(LlmHttpError) as exc_info:
        asyncio.run(
            provider_err.generate_stream(_agent_request(), timeout_seconds=10.0)
        )
    assert exc_info.value.status_code == 503
    assert error_client.closed is True


def test_session_complete_stream_cancels_when_cancel_event_is_set() -> None:
    client = FakeStreamClient(
        [
            _chunk([types.Part(text="one ")]),
            _chunk([types.Part(text="two ")]),
            _chunk([types.Part(text="three")], finish_reason="STOP"),
        ],
        delay=0.25,
    )
    provider = GeminiLlmProvider(
        api_key="test-key", client_factory=lambda **_kw: client
    )
    session = RequestLlmSession(
        ProviderFactory("gemini", lambda: provider), budget=LlmBudget(10.0)
    )
    cancel_event = threading.Event()
    deltas: list[str] = []

    def on_delta(chunk: str) -> None:
        deltas.append(chunk)
        cancel_event.set()

    with pytest.raises(LlmCancelledError):
        session.complete_stream(
            _agent_request(), on_delta=on_delta, cancel_event=cancel_event
        )
    assert deltas == ["one "]
    assert client.closed is True
