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


def test_stream_disconnect_event_driven_and_replay_backoff(
    monkeypatch: pytest.MonkeyPatch,
):
    import asyncio
    import threading
    import time

    from starlette.requests import Request

    from src.api.agent import agent_board_chat_stream
    from src.api.schemas import AgentChatRequest

    monkeypatch.setattr(
        "src.api.agent.board_kb_session", lambda _board_id: nullcontext()
    )

    def _run_case(mode: str) -> tuple[bool, int, int, bool]:
        cancel_seen = threading.Event()
        is_disconnected_calls = 0
        receive_calls = 0

        def fake_stream(question, board_id, *, on_event, cancel_event, **kwargs):
            on_event("start", {"request_id": "req-d", "board_id": str(board_id)})
            if mode == "normal":
                on_event("done", {"request_id": "req-d", "status": "answered"})
                return RunResult("req-d", "answered", "answered", "ok")
            if cancel_event.wait(timeout=2.0):
                cancel_seen.set()
            return RunResult("req-d", "cancelled", "cancelled")

        monkeypatch.setattr("src.api.agent.stream_chat_with_agent", fake_stream)

        async def _drive() -> tuple[bool, int, int, bool]:
            nonlocal is_disconnected_calls, receive_calls
            disc_event = asyncio.Event()

            async def receive():
                nonlocal receive_calls
                receive_calls += 1
                if mode == "standard":
                    if receive_calls == 1:
                        return {
                            "type": "http.request",
                            "body": b"",
                            "more_body": False,
                        }
                    await disc_event.wait()
                    return {"type": "http.disconnect"}
                if mode == "replay":
                    if receive_calls <= 3:
                        return {
                            "type": "http.request",
                            "body": b"",
                            "more_body": False,
                        }
                    return {"type": "http.disconnect"}
                # normal exit: block forever until cancelled
                await asyncio.Event().wait()
                return {"type": "http.disconnect"}

            scope = {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": "2.4"},
                "method": "POST",
                "path": "/v1/agent/chat/stream",
                "headers": [],
                "query_string": b"",
            }
            req = Request(scope, receive)
            orig_is_disconnected = req.is_disconnected

            async def spy_is_disconnected():
                nonlocal is_disconnected_calls
                is_disconnected_calls += 1
                return await orig_is_disconnected()

            req.is_disconnected = spy_is_disconnected  # type: ignore[method-assign]
            payload = AgentChatRequest(question="hi", board_id=uuid4())
            resp = await agent_board_chat_stream(payload, req)

            chunks: list[str] = []

            async def consume():
                async for chunk in resp.body_iterator:
                    chunks.append(chunk if isinstance(chunk, str) else chunk.decode())

            consumer = asyncio.create_task(consume())
            if mode == "standard":
                await asyncio.sleep(0.08)
                assert receive_calls == 2
                disc_event.set()
            elif mode == "replay":
                t0 = time.monotonic()
                await consumer
                assert time.monotonic() - t0 >= 0.09
            else:
                await consumer
            if not consumer.done():
                await asyncio.wait_for(consumer, timeout=2.0)
            return (
                cancel_seen.wait(timeout=1.0) if mode != "normal" else False,
                is_disconnected_calls,
                receive_calls,
                len(chunks) > 0,
            )

        return asyncio.run(_drive())

    cancelled, is_disc, rec_calls, got_chunks = _run_case("standard")
    assert cancelled is True
    assert is_disc == 0
    assert rec_calls == 2
    assert got_chunks is True

    cancelled_r, is_disc_r, rec_calls_r, _ = _run_case("replay")
    assert cancelled_r is True
    assert is_disc_r == 0
    assert rec_calls_r == 4

    _, is_disc_n, _, got_chunks_n = _run_case("normal")
    assert is_disc_n == 0
    assert got_chunks_n is True


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
def test_stream_asgi_response_has_single_receive_reader_and_cancels_worker(
    monkeypatch: pytest.MonkeyPatch, spec_version: str
):
    import asyncio
    import threading

    from starlette.requests import Request

    from src.api.agent import agent_board_chat_stream
    from src.api.schemas import AgentChatRequest

    monkeypatch.setattr(
        "src.api.agent.board_kb_session", lambda _board_id: nullcontext()
    )
    cancel_seen = threading.Event()

    def fake_stream(question, board_id, *, on_event, cancel_event, **kwargs):
        on_event("start", {"request_id": "req-asgi", "board_id": str(board_id)})
        if cancel_event.wait(timeout=2.0):
            cancel_seen.set()
        return RunResult("req-asgi", "cancelled", "cancelled")

    monkeypatch.setattr("src.api.agent.stream_chat_with_agent", fake_stream)

    async def _drive() -> tuple[int, bool, bool]:
        reader_tasks: set[asyncio.Task[object] | None] = set()
        disc_event = asyncio.Event()
        sent_start = False

        async def receive():
            reader_tasks.add(asyncio.current_task())
            await disc_event.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, object]) -> None:
            nonlocal sent_start
            if message.get("type") == "http.response.start":
                sent_start = True

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": spec_version},
            "method": "POST",
            "path": "/v1/agent/chat/stream",
            "headers": [],
            "query_string": b"",
        }
        req = Request(scope, receive)
        payload = AgentChatRequest(question="hi", board_id=uuid4())
        resp = await agent_board_chat_stream(payload, req)

        response_task = asyncio.create_task(resp(scope, receive, send))
        await asyncio.sleep(0.08)
        disc_event.set()
        await asyncio.wait_for(response_task, timeout=2.0)
        return (len(reader_tasks), cancel_seen.wait(timeout=1.0), sent_start)

    reader_count, cancelled, got_start = asyncio.run(_drive())
    assert reader_count == 1
    assert cancelled is True
    assert got_start is True


def test_stream_asgi_2_3_disconnect_mid_send_cancels_worker_immediately(
    monkeypatch: pytest.MonkeyPatch,
):
    import asyncio
    import threading

    from starlette.requests import Request

    from src.api.agent import agent_board_chat_stream
    from src.api.schemas import AgentChatRequest

    monkeypatch.setattr(
        "src.api.agent.board_kb_session", lambda _board_id: nullcontext()
    )
    cancel_seen = threading.Event()

    def fake_stream(question, board_id, *, on_event, cancel_event, **kwargs):
        on_event("start", {"request_id": "req-mid", "board_id": str(board_id)})
        if cancel_event.wait(timeout=2.0):
            cancel_seen.set()
        return RunResult("req-mid", "cancelled", "cancelled")

    monkeypatch.setattr("src.api.agent.stream_chat_with_agent", fake_stream)

    async def _drive() -> tuple[int, bool]:
        reader_tasks: set[asyncio.Task[object] | None] = set()
        sending_body = asyncio.Event()

        async def receive():
            reader_tasks.add(asyncio.current_task())
            await sending_body.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, object]) -> None:
            if message.get("type") == "http.response.body":
                sending_body.set()
                await asyncio.Event().wait()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "method": "POST",
            "path": "/v1/agent/chat/stream",
            "headers": [],
            "query_string": b"",
        }
        req = Request(scope, receive)
        payload = AgentChatRequest(question="hi", board_id=uuid4())
        resp = await agent_board_chat_stream(payload, req)

        # Keep resp referenced and check cancel_seen BEFORE any manual aclose().
        await asyncio.wait_for(resp(scope, receive, send), timeout=2.0)
        cancelled = await asyncio.to_thread(cancel_seen.wait, 0.2)
        assert resp is not None
        return (len(reader_tasks), cancelled)

    reader_count, cancelled = asyncio.run(_drive())
    assert reader_count == 1
    assert cancelled is True


def test_stream_asgi_2_4_send_oserror_cancels_worker(
    monkeypatch: pytest.MonkeyPatch,
):
    import asyncio
    import threading

    from starlette.requests import ClientDisconnect, Request

    from src.api.agent import agent_board_chat_stream
    from src.api.schemas import AgentChatRequest

    monkeypatch.setattr(
        "src.api.agent.board_kb_session", lambda _board_id: nullcontext()
    )
    cancel_seen = threading.Event()

    def fake_stream(question, board_id, *, on_event, cancel_event, **kwargs):
        on_event("start", {"request_id": "req-err", "board_id": str(board_id)})
        if cancel_event.wait(timeout=2.0):
            cancel_seen.set()
        return RunResult("req-err", "cancelled", "cancelled")

    monkeypatch.setattr("src.api.agent.stream_chat_with_agent", fake_stream)

    async def _drive() -> tuple[int, bool]:
        reader_tasks: set[asyncio.Task[object] | None] = set()

        async def receive():
            reader_tasks.add(asyncio.current_task())
            await asyncio.Event().wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, object]) -> None:
            if message.get("type") == "http.response.body":
                raise OSError("broken pipe")

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "method": "POST",
            "path": "/v1/agent/chat/stream",
            "headers": [],
            "query_string": b"",
        }
        req = Request(scope, receive)
        payload = AgentChatRequest(question="hi", board_id=uuid4())
        resp = await agent_board_chat_stream(payload, req)

        with pytest.raises((ClientDisconnect, OSError)):
            await asyncio.wait_for(resp(scope, receive, send), timeout=2.0)
        cancelled = await asyncio.to_thread(cancel_seen.wait, 0.2)
        return (len(reader_tasks), cancelled)

    reader_count, cancelled = asyncio.run(_drive())
    assert reader_count <= 1
    assert cancelled is True
