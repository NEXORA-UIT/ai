"""Real SDK wire contracts over fake HTTP and a local slow HTTP endpoint."""

import asyncio
import base64
import json
from time import monotonic

import httpx
import pytest
from google import genai

from src.agent.runner import Message, ModelIncompleteError, ToolCall
from src.agent.tools import TOOL_NAME, tool_schema
from src.providers.gemini.client import DEFAULT_GEMINI_CHAT_MODEL, GeminiLlmProvider
from src.providers.llm.budget import LlmBudget
from src.providers.llm.contracts import (
    LlmBudgetExceeded,
    LlmConfigurationError,
    LlmHttpError,
    LlmProtocolError,
    LlmRequest,
    LlmTransportError,
    ProviderFactory,
)
from src.providers.llm.session import RequestLlmSession

SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "cited_chunk_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["answer", "cited_chunk_ids"],
    "additionalProperties": False,
}


def response(parts=None, *, finish="STOP"):
    return {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": parts or [{"text": "**Ready** [S1]"}],
                },
                "finishReason": finish,
            }
        ]
    }


def agent(messages=None):
    return LlmRequest(
        "agent",
        messages or (Message("user", "Board progress?"),),
        tools=(tool_schema(100),),
    )


class Wire:
    def __init__(self, *outcomes, base_url=None):
        self.outcomes = list(outcomes)
        self.requests = []
        self.clients = []
        self.options = []
        self.base_url = base_url

    async def handle(self, request):
        self.requests.append(request)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        status, payload = outcome if isinstance(outcome, tuple) else (200, outcome)
        return httpx.Response(status, json=payload)

    def factory(self, **kwargs):
        self.options.append(kwargs["http_options"])
        options = kwargs["http_options"].model_copy(deep=True)
        options.client_args = {"trust_env": False}
        options.async_client_args = {"trust_env": False}
        if self.base_url:
            options.base_url = self.base_url
        else:
            options.async_client_args["transport"] = httpx.MockTransport(self.handle)
        client = genai.Client(**{**kwargs, "http_options": options})
        self.clients.append(client)
        return client

    def provider(self, model: str = DEFAULT_GEMINI_CHAT_MODEL):
        return GeminiLlmProvider(
            api_key="test-only", model=model, client_factory=self.factory
        )

    def assert_closed(self):
        for client in self.clients:
            assert client._api_client._async_httpx_client.is_closed
            assert client._api_client._httpx_client.is_closed


def complete(wire, request=None, budget=30):
    return RequestLlmSession(
        ProviderFactory("gemini", wire.provider), budget=LlmBudget(budget)
    ).complete(request or agent())


def test_constructor_is_lazy():
    def forbidden(**kwargs):
        raise AssertionError("Client created before a model attempt")

    GeminiLlmProvider(api_key="test-only", client_factory=forbidden)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"api_key": ""},
        {"api_key": "test", "model": ""},
        {"api_key": "test", "model": "other"},
        {"api_key": "test", "model": "gemini-3.8/bad"},
        {"api_key": "test", "thinking_level": "invalid"},
        {"api_key": "test", "thinking_level": "xhigh"},
    ],
)
def test_invalid_configuration_is_typed(kwargs):
    with pytest.raises(LlmConfigurationError):
        GeminiLlmProvider(**kwargs)


@pytest.mark.parametrize(
    "model", ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"]
)
def test_provider_targets_configured_gemini_model(model):
    wire = Wire(response([{"text": "**Ready** [S1]"}]))
    provider = wire.provider(model=model)
    reply = RequestLlmSession(
        ProviderFactory("gemini", lambda: provider), budget=LlmBudget(30)
    ).complete(agent())
    assert reply.text == "**Ready** [S1]"
    assert wire.requests[0].url.path.endswith(f"/models/{model}:generateContent")


def test_rag_wire_json_medium_and_single_attempt():
    wire = Wire(
        response([{"text": '{"answer":"Ready [S1]","cited_chunk_ids":["chunk-1"]}'}])
    )
    request = LlmRequest(
        "rag",
        (Message("system", "Ground answers."), Message("user", "Evidence [S1]")),
        response_schema=SCHEMA,
    )
    reply = complete(wire, request)
    assert json.loads(reply.text)["cited_chunk_ids"] == ["chunk-1"]
    sent = wire.requests[0]
    assert sent.url.path.endswith(
        f"/models/{DEFAULT_GEMINI_CHAT_MODEL}:generateContent"
    )
    body = json.loads(sent.content)
    cfg = body["generationConfig"]
    # SDK 2.34 emits these proto field names; ProtoJSON accepts snake_case too.
    assert cfg["thinkingConfig"]["thinking_level"] == "MEDIUM"
    assert "thinkingBudget" not in cfg["thinkingConfig"]
    assert cfg["maxOutputTokens"] == 2048
    assert cfg["responseMimeType"] == "application/json"
    assert cfg["responseJsonSchema"] == SCHEMA
    assert "tools" not in body
    assert body["systemInstruction"]["parts"] == [{"text": "Ground answers."}]
    assert len(wire.requests) == 1
    assert wire.options[0].retry_options.attempts == 1
    assert 0 < wire.options[0].timeout <= 30000
    wire.assert_closed()


def test_agent_only_supplied_tools_and_no_automatic_execution():
    wire = Wire(
        response(
            [
                {
                    "functionCall": {
                        "name": TOOL_NAME,
                        "args": {"query": "deadline"},
                        "id": "call-1",
                    }
                }
            ]
        )
    )
    reply = complete(wire)
    assert reply.tool_calls == (ToolCall("call-1", TOOL_NAME, '{"query":"deadline"}'),)
    body = json.loads(wire.requests[0].content)
    declarations = body["tools"][0]["functionDeclarations"]
    assert [d["name"] for d in declarations] == [TOOL_NAME]
    assert declarations[0]["parameters_json_schema"] == tool_schema(100)["parameters"]
    assert body["generationConfig"]["maxOutputTokens"] == 8192
    assert "responseMimeType" not in body["generationConfig"]
    assert (
        len(wire.requests) == 1
    )  # SDK did not execute a function or resume generation.
    wire.assert_closed()


def test_thoughts_hidden_and_native_signature_replayed_only_for_gemini():
    signature = base64.b64encode(b"\x00\xffnative-signature").decode()
    parts = [
        {"text": "private reasoning", "thought": True},
        {
            "functionCall": {
                "name": TOOL_NAME,
                "args": {"query": "deadline"},
                "id": "call-1",
            },
            "thoughtSignature": signature,
        },
    ]
    wire = Wire(response(parts), response())
    provider = wire.provider()
    session = RequestLlmSession(
        ProviderFactory("gemini", lambda: provider), budget=LlmBudget()
    )
    first = session.complete(agent())
    assert "private reasoning" not in first.text
    messages = (
        Message("user", "Board progress?"),
        Message(
            "assistant",
            first.text,
            first.tool_calls,
            provider_items=first.provider_items,
        ),
        Message("tool", "[S1] approved source", tool_call_id="call-1"),
    )
    session.complete(agent(messages))
    body = json.loads(wire.requests[1].content)
    native = body["contents"][1]["parts"]
    assert native == parts
    fr = body["contents"][2]["parts"][0]["functionResponse"]
    assert fr == {
        "id": "call-1",
        "name": TOOL_NAME,
        "response": {"result": "[S1] approved source"},
    }
    assert len(wire.clients) == 2  # Separate owned clients, same logical session.
    wire.assert_closed()


def test_other_provider_metadata_ignored_and_canonical_history_retained():
    messages = (
        Message("user", "Question"),
        Message(
            "assistant",
            tool_calls=(ToolCall("foreign-1", TOOL_NAME, '{"query":"deadline"}'),),
            provider_items=({"provider": "groq", "raw": "must-not-leak"},),
        ),
        Message("tool", '{"chunks":["[S1]"]}', tool_call_id="foreign-1"),
    )
    wire = Wire(response())
    complete(wire, agent(messages))
    body = json.loads(wire.requests[0].content)
    assert "must-not-leak" not in json.dumps(body)
    call = body["contents"][1]["parts"][0]["functionCall"]
    assert call["id"] == "foreign-1" and call["args"] == {"query": "deadline"}
    assert body["contents"][2]["parts"][0]["functionResponse"]["id"] == "foreign-1"


@pytest.mark.parametrize("status", [401, 403, 404, 500])
def test_http_status_preserved_without_sdk_retries(status):
    wire = Wire(
        (status, {"error": {"code": status, "message": "secret provider payload"}})
    )
    # Direct call observes adapter errors even when the session would exhaust fallback.
    with pytest.raises(LlmHttpError) as exc:
        asyncio.run(wire.provider().generate(agent(), timeout_seconds=3))
    assert exc.value.status_code == status
    assert "secret" not in str(exc.value)
    assert len(wire.requests) == 1
    wire.assert_closed()


@pytest.mark.parametrize("status", [429, 503])
def test_retryable_http_status_retries_up_to_two_times_and_succeeds(status):
    wire = Wire(
        (status, {"error": {"code": status, "message": "busy"}}),
        (status, {"error": {"code": status, "message": "still busy"}}),
        response([{"text": "Recovered [S1]"}]),
    )
    reply = asyncio.run(wire.provider().generate(agent(), timeout_seconds=10))
    assert reply.text == "Recovered [S1]"
    assert len(wire.requests) == 3
    wire.assert_closed()


@pytest.mark.parametrize("status", [429, 503])
def test_retryable_http_status_stops_after_two_retries(status):
    wire = Wire(
        (status, {"error": {"code": status, "message": "secret"}}),
        (status, {"error": {"code": status, "message": "secret"}}),
        (status, {"error": {"code": status, "message": "secret"}}),
    )
    with pytest.raises(LlmHttpError) as exc:
        asyncio.run(wire.provider().generate(agent(), timeout_seconds=10))
    assert exc.value.status_code == status
    assert "secret" not in str(exc.value)
    assert len(wire.requests) == 3
    wire.assert_closed()


def test_retry_skipped_when_remaining_timeout_below_threshold():
    wire = Wire((503, {"error": {"code": 503, "message": "busy"}}))
    with pytest.raises(LlmHttpError) as exc:
        asyncio.run(wire.provider().generate(agent(), timeout_seconds=1.5))
    assert exc.value.status_code == 503
    assert len(wire.requests) == 1
    wire.assert_closed()


def test_thought_signature_only_part_is_ignored():
    sig = base64.b64encode(b"sig-only").decode()
    wire = Wire(
        response([{"thoughtSignature": sig}, {"text": "Answer [S1]"}])
    )
    reply = complete(wire)
    assert reply.text == "Answer [S1]"
    wire.assert_closed()


@pytest.mark.parametrize("finish", ["MAX_TOKENS", "CONTINUATION"])
def test_incomplete_never_automatically_continues(finish):
    payload = response(finish=finish)
    payload["continuationToken"] = base64.b64encode(b"opaque").decode()
    wire = Wire(payload)
    with pytest.raises(ModelIncompleteError):
        complete(wire)
    assert len(wire.requests) == 1
    wire.assert_closed()


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"candidates": []},
        response([{"text": "reasoning only", "thought": True}]),
        response([{"functionCall": {"name": TOOL_NAME, "args": "bad"}}]),
        response([{"inlineData": {"mimeType": "text/plain", "data": "aGk="}}]),
        {"candidates": [response()["candidates"][0], response()["candidates"][0]]},
    ],
)
def test_malformed_reply_is_terminal_protocol_error(payload):
    wire = Wire(payload)
    with pytest.raises(LlmProtocolError):
        complete(wire)
    wire.assert_closed()


def test_parallel_calls_preserved_for_existing_runner_policy():
    wire = Wire(
        response(
            [
                {"functionCall": {"name": TOOL_NAME, "args": {"query": q}}}
                for q in ("one", "two")
            ]
        )
    )
    reply = complete(wire)
    assert len(reply.tool_calls) == 2
    assert reply.tool_calls[0].call_id != reply.tool_calls[1].call_id
    assert len(wire.requests) == 1


def test_invalid_rag_json_is_left_to_existing_answer_validator():
    wire = Wire(response([{"text": "not JSON"}]))
    assert (
        complete(
            wire,
            LlmRequest("rag", (Message("user", "Question"),), response_schema=SCHEMA),
        ).text
        == "not JSON"
    )


@pytest.mark.parametrize(
    "error,expected,attempts",
    [
        (httpx.ConnectError("secret"), LlmTransportError, 1),
        (httpx.ReadTimeout("secret"), TimeoutError, 3),
    ],
)
def test_transport_errors_are_safe_and_clients_closed(error, expected, attempts):
    wire = Wire(*(error for _ in range(attempts)))
    with pytest.raises(expected) as exc:
        complete(wire)
    assert "secret" not in str(exc.value)
    assert len(wire.requests) == attempts
    wire.assert_closed()


def test_local_drip_http_cancelled_by_elapsed_session_budget():
    async def exercise():
        disconnected = asyncio.Event()
        started = asyncio.Event()

        async def handler(reader, writer):
            try:
                headers = await reader.readuntil(b"\r\n\r\n")
                length = next(
                    int(line.split(b":", 1)[1])
                    for line in headers.split(b"\r\n")
                    if line.lower().startswith(b"content-length:")
                )
                await reader.readexactly(length)
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    b"Content-Length: 100000\r\n\r\n{"
                )
                await writer.drain()
                started.set()
                while True:
                    writer.write(b" ")
                    await writer.drain()
                    await asyncio.sleep(0.02)
            except (ConnectionError, asyncio.IncompleteReadError):
                pass
            finally:
                writer.close()
                try:
                    await writer.wait_closed()
                except ConnectionError:
                    pass
                disconnected.set()

        server = await asyncio.start_server(handler, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        wire = Wire(base_url=f"http://127.0.0.1:{port}")
        async with server:
            begin = monotonic()
            with pytest.raises(LlmBudgetExceeded):
                await asyncio.to_thread(complete, wire, None, 1.0)
            assert monotonic() - begin < 4
            assert started.is_set()
            wire.assert_closed()
            await asyncio.wait_for(disconnected.wait(), 3)

    asyncio.run(exercise())


def test_missing_native_call_id_does_not_modify_signed_parts():
    parts = [
        {
            "functionCall": {"name": TOOL_NAME, "args": {"query": "deadline"}},
            "thoughtSignature": "c2lnbmVk",
        }
    ]
    wire = Wire(response(parts), response())
    provider = wire.provider()
    active = RequestLlmSession(
        ProviderFactory("gemini", lambda: provider), budget=LlmBudget()
    )
    reply = active.complete(agent())
    call = reply.tool_calls[0]
    assert call.call_id  # Runner still needs an internal correlation ID.
    active.complete(
        agent(
            (
                Message("user", "Question"),
                Message(
                    "assistant",
                    tool_calls=reply.tool_calls,
                    provider_items=reply.provider_items,
                ),
                Message("tool", "[S1] source", tool_call_id=call.call_id),
            )
        )
    )
    body = json.loads(wire.requests[1].content)
    assert body["contents"][1]["parts"] == parts
    result = body["contents"][2]["parts"][0]["functionResponse"]
    assert result["name"] == TOOL_NAME
    assert "id" not in result  # Native call never supplied this optional ID.
    wire.assert_closed()


def test_reuse_client_evicts_cached_client_on_retry_and_rejects_sub_ms_timeout(
    monkeypatch,
):
    from src.providers.gemini import client as gemini_client

    monkeypatch.setattr(gemini_client, "_retry_delay_seconds", lambda _idx: 0.0)
    created = []

    class FakeAio:
        def __init__(self, idx):
            self.idx = idx
            self.closed = False
            self.models = self

        async def generate_content(self, **_kw):
            if self.idx == 0:
                raise gemini_client.errors.APIError(503, {"error": {"message": "busy"}})
            return gemini_client.types.GenerateContentResponse(
                candidates=[
                    {
                        "finish_reason": "STOP",
                        "content": {"role": "model", "parts": [{"text": "ok"}]},
                    }
                ]
            )

        async def aclose(self):
            self.closed = True

    class FakeClient:
        def __init__(self, idx):
            self.aio = FakeAio(idx)
            self.closed = False

        def close(self):
            self.closed = True

    def factory(**_kw):
        c = FakeClient(len(created))
        created.append(c)
        return c

    provider = GeminiLlmProvider(
        api_key="k",
        client_factory=factory,
        diagnostics=False,
        reuse_client=True,
    )
    reply = asyncio.run(provider.generate(agent(), timeout_seconds=10.0))
    assert reply.text == "ok"
    assert len(created) == 2
    assert created[0].aio.closed is True
    assert created[0].closed is True

    with pytest.raises(TimeoutError):
        asyncio.run(provider.generate(agent(), timeout_seconds=0.0005))
    assert len(created) == 2
    asyncio.run(provider.aclose())
