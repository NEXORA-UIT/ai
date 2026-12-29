"""Diagnostic logs must be useful, bounded and free of provider/user secrets."""

import asyncio
import json
import logging

import httpx
import pytest
from google import genai

from src.agent.runner import Message, ModelIncompleteError
from src.providers.gemini.client import GeminiLlmProvider
from src.providers.llm.budget import LlmBudget
from src.providers.llm.contracts import (
    LlmBudgetExceeded,
    LlmHttpError,
    LlmProtocolError,
    LlmRequest,
    LlmTransportError,
    ProviderFactory,
)
from src.providers.llm.session import RequestLlmSession
from tests.providers.gemini.test_client import response

LOGGER = "uvicorn.error.nexora.llm.gemini"


class DiagnosticWire:
    def __init__(self, outcome, base_url=None):
        self.outcome = outcome
        self.base_url = base_url
        self.calls = 0
        self.clients = []
        self.options = []

    def factory(self, **kwargs):
        options = kwargs["http_options"].model_copy(deep=True)
        self.options.append(options)
        args = dict(options.async_client_args or {})

        async def handle(request):
            self.calls += 1
            trace = request.extensions.get("trace")
            if trace:
                for name in (
                    "connection.connect_tcp.started",
                    "connection.connect_tcp.complete",
                    "connection.start_tls.started",
                    "connection.start_tls.complete",
                    "http11.send_request_body.started",
                    "http11.send_request_body.complete",
                    "http11.receive_response_headers.started",
                ):
                    await trace(name, {"private": "EVENT_SECRET"})
            if self.outcome == "sleep":
                await asyncio.sleep(10)
            if isinstance(self.outcome, BaseException):
                raise self.outcome
            if trace:
                await trace("http11.receive_response_headers.complete", {})
            status, payload = (
                self.outcome if isinstance(self.outcome, tuple) else (200, self.outcome)
            )
            return httpx.Response(status, json=payload)

        args.update(trust_env=False)
        if self.base_url:
            options.base_url = self.base_url
        else:
            args["transport"] = httpx.MockTransport(handle)
        options.async_client_args = args
        options.client_args = {"trust_env": False}
        client = genai.Client(**{**kwargs, "http_options": options})
        self.clients.append(client)
        return client

    def assert_closed(self):
        for client in self.clients:
            assert client._api_client._httpx_client.is_closed
            assert client._api_client._async_httpx_client.is_closed


def complete(wire, *, diagnostics=True, budget=30, model=None):
    kwargs = {
        "api_key": "APIKEY_SECRET",
        "diagnostics": diagnostics,
        "client_factory": wire.factory,
    }
    if model is not None:
        kwargs["model"] = model
    provider = GeminiLlmProvider(**kwargs)
    return RequestLlmSession(
        ProviderFactory("gemini", lambda: provider), budget=LlmBudget(budget)
    ).complete(LlmRequest("agent", (Message("user", "PROMPT_SECRET"),)))


def summaries(caplog):
    records = [r for r in caplog.records if r.name == LOGGER]
    return [
        json.loads(r.getMessage().removeprefix("Gemini diagnostic ")) for r in records
    ]


def test_success_logs_phases_but_never_content_or_secrets(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    wire = DiagnosticWire(
        response(
            [{"text": "ANSWER_SECRET"}, {"text": "THOUGHT_SECRET", "thought": True}]
        )
    )
    assert complete(wire).text == "ANSWER_SECRET"
    logs = summaries(caplog)
    assert len(logs) == 1
    log = logs[0]
    assert log["outcome"] == "success" and log["kind"] == "agent"
    assert log["http_status"] == 200
    from src.providers.gemini.client import DEFAULT_GEMINI_CHAT_MODEL

    assert log["model"] == DEFAULT_GEMINI_CHAT_MODEL and log["thinking"] == "MEDIUM"
    assert 0 < log["timeout_ms"] <= 30000
    assert set(log["phase_ms"]) >= {
        "client_setup",
        "connect",
        "tls",
        "send_body",
        "wait_headers",
        "parse",
        "cleanup",
    }
    for secret in (
        "APIKEY_SECRET",
        "PROMPT_SECRET",
        "ANSWER_SECRET",
        "THOUGHT_SECRET",
        "EVENT_SECRET",
    ):
        assert secret not in caplog.text
    assert all(r.exc_info is None for r in caplog.records if r.name == LOGGER)
    assert wire.calls == 1 and wire.options[0].retry_options.attempts == 1
    wire.assert_closed()


@pytest.mark.parametrize("status", [401, 429, 503])
def test_http_failure_logs_typed_status_once_without_retry(caplog, status):
    caplog.set_level(logging.INFO, logger=LOGGER)
    expected_attempts = 3 if status in (429, 503) else 1
    wire = DiagnosticWire(
        (status, {"error": {"code": status, "message": "SDK_SECRET"}})
    )
    with pytest.raises(LlmHttpError):
        complete(wire)
    log = summaries(caplog)[0]
    assert log["outcome"] == "http_error" and log["http_status"] == status
    assert "SDK_SECRET" not in caplog.text
    assert wire.calls == expected_attempts
    wire.assert_closed()


def test_diagnostics_logs_configured_gemini_model(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    wire = DiagnosticWire(response([{"text": "ANSWER_SECRET"}]))
    assert complete(wire, model="gemini-4-hydrogen").text == "ANSWER_SECRET"
    log = summaries(caplog)[0]
    assert log["model"] == "gemini-4-hydrogen"


def test_budget_cancellation_logs_open_wait_phase_and_cleanup(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    wire = DiagnosticWire("sleep")
    with pytest.raises(LlmBudgetExceeded):
        complete(wire, budget=0.3)
    log = summaries(caplog)[0]
    assert log["outcome"] == "cancelled"
    assert log["last_network_phase"] == "wait_headers"
    assert log["phase_ms"]["wait_headers"] > 0
    assert "cleanup" in log["phase_ms"]
    assert len(summaries(caplog)) == wire.calls == 1
    wire.assert_closed()


def test_disabled_diagnostics_adds_no_hooks_or_logs(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    wire = DiagnosticWire(response())
    complete(wire, diagnostics=False)
    assert not summaries(caplog)
    assert "event_hooks" not in (wire.options[0].async_client_args or {})


def test_logging_failure_never_changes_completion(monkeypatch):
    logger = logging.getLogger(LOGGER)

    def broken(*a, **kw):
        raise RuntimeError("logging is broken")

    monkeypatch.setattr(logger, "info", broken)
    wire = DiagnosticWire(response())
    assert complete(wire).text
    wire.assert_closed()


def test_separate_attempts_have_independent_ids(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    complete(DiagnosticWire(response()))
    complete(DiagnosticWire(response()))
    logs = summaries(caplog)
    assert len(logs) == 2 and logs[0]["attempt_id"] != logs[1]["attempt_id"]


def test_opt_in_environment_enables_diagnostics(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    monkeypatch.setenv("GEMINI_DIAGNOSTICS", "1")
    complete(DiagnosticWire(response()), diagnostics=None)
    assert len(summaries(caplog)) == 1


@pytest.mark.parametrize(
    "payload,expected,outcome",
    [
        ({}, LlmProtocolError, "protocol_error"),
        (response(finish="MAX_TOKENS"), ModelIncompleteError, "incomplete"),
        (httpx.ConnectError("TRANSPORT_SECRET"), LlmTransportError, "transport_error"),
        (httpx.ReadTimeout("TIMEOUT_SECRET"), TimeoutError, "timeout"),
    ],
)
def test_terminal_classification_never_logs_provider_exception_text(
    caplog, payload, expected, outcome
):
    caplog.set_level(logging.INFO, logger=LOGGER)
    wire = DiagnosticWire(payload)
    with pytest.raises(expected):
        complete(wire)
    assert summaries(caplog)[0]["outcome"] == outcome
    assert "TRANSPORT_SECRET" not in caplog.text and "TIMEOUT_SECRET" not in caplog.text
    assert wire.calls == (3 if expected is TimeoutError else 1)
    wire.assert_closed()


def test_logger_failure_does_not_mask_http_error(monkeypatch):
    def broken(*a, **kw):
        raise RuntimeError("bad logger")

    monkeypatch.setattr(logging.getLogger(LOGGER), "info", broken)
    with pytest.raises(LlmHttpError) as exc:
        complete(DiagnosticWire((503, {"error": {"code": 503}})))
    assert exc.value.status_code == 503


def test_default_environment_disables_logging(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    monkeypatch.delenv("GEMINI_DIAGNOSTICS", raising=False)
    complete(DiagnosticWire(response()), diagnostics=None)
    assert not summaries(caplog)


def test_real_local_drip_body_records_waiting_phase_and_closes(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)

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
        wire = DiagnosticWire(
            None, base_url=f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        )
        async with server:
            with pytest.raises(LlmBudgetExceeded):
                await asyncio.to_thread(complete, wire, budget=1.0)
            assert started.is_set()
            wire.assert_closed()
            await asyncio.wait_for(disconnected.wait(), 3)

    asyncio.run(exercise())
    log = summaries(caplog)[0]
    assert log["outcome"] == "cancelled" and log["http_status"] == 200
    assert log["last_network_phase"] == "read_body"
    assert log["phase_ms"]["read_body"] > 0
    assert {"connect", "tls"}.intersection(
        log["phase_ms"]
    )  # Plain local HTTP has no TLS.
