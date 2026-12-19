"""Bounded timing summaries: never retain requests, headers or provider text."""

import asyncio
import json
import logging
from contextlib import contextmanager
from time import monotonic
from uuid import uuid4

import httpx

from src.agent.runner import ModelIncompleteError
from src.providers.llm.contracts import (
    LlmConfigurationError,
    LlmHttpError,
    LlmProtocolError,
    LlmTransportError,
)

logger = logging.getLogger("uvicorn.error.nexora.llm.gemini")

_NETWORK_PHASES = {
    "connection.connect_tcp": "connect",
    "connection.start_tls": "tls",
    **{
        f"{protocol}.{event}": phase
        for protocol in ("http11", "http2")
        for event, phase in (
            ("send_request_headers", "send_headers"),
            ("send_request_body", "send_body"),
            ("receive_response_headers", "wait_headers"),
            ("receive_response_body", "read_body"),
        )
    },
}
_LOCAL_PHASES = {"serialize", "client_setup", "generate", "parse", "cleanup"}


class GeminiAttemptDiagnostics:
    def __init__(
        self,
        *,
        enabled,
        kind,
        thinking,
        timeout_seconds,
        model: str = "gemini-3.5-flash-lite",
    ):
        self.enabled = enabled
        self._kind = kind
        self._model = model
        self._thinking = thinking
        self._timeout_ms = int(timeout_seconds * 1000)
        self._id = uuid4().hex
        self._started = monotonic()
        self._durations: dict[str, float] = {}
        self._network_started: dict[str, float] = {}
        self._last_network = None
        self._failure_stage = None
        self._failed_at = None
        self._status = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.enabled:
            try:
                finished = monotonic()
                for phase, start in self._network_started.items():
                    self._durations[phase] = self._durations.get(phase, 0) + max(
                        0, (self._failed_at or finished) - start
                    )
                status = (
                    exc.status_code if isinstance(exc, LlmHttpError) else self._status
                )
                payload = {
                    "attempt_id": self._id,
                    "kind": self._kind,
                    "model": self._model,
                    "thinking": self._thinking,
                    "timeout_ms": self._timeout_ms,
                    "elapsed_ms": round((finished - self._started) * 1000, 3),
                    "outcome": self._outcome(exc),
                    "http_status": status,
                    "failure_stage": self._failure_stage,
                    "last_network_phase": self._last_network,
                    "phase_ms": {
                        phase: round(seconds * 1000, 3)
                        for phase, seconds in self._durations.items()
                    },
                }
                logger.info(
                    "Gemini diagnostic %s", json.dumps(payload, separators=(",", ":"))
                )
            except Exception:
                # Observability must not replace the answer or the original failure.
                pass
        return False

    @staticmethod
    def _outcome(exc):
        if exc is None:
            return "success"
        if isinstance(exc, asyncio.CancelledError):
            return "cancelled"
        if isinstance(exc, LlmHttpError):
            return "http_error"
        if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
            return "timeout"
        if isinstance(exc, LlmProtocolError):
            return "protocol_error"
        if isinstance(exc, LlmTransportError):
            return "transport_error"
        if isinstance(exc, ModelIncompleteError):
            return "incomplete"
        if isinstance(exc, LlmConfigurationError):
            return "configuration_error"
        return "unexpected_error"

    @contextmanager
    def phase(self, name):
        if not self.enabled or name not in _LOCAL_PHASES:
            yield
            return
        start = monotonic()
        try:
            yield
        except BaseException:
            if self._failure_stage is None:
                self._failure_stage = name
                self._failed_at = monotonic()
            raise
        finally:
            self._durations[name] = self._durations.get(name, 0) + monotonic() - start

    async def on_request(self, request):
        try:
            request.extensions.setdefault("trace", self.http_trace)
        except Exception:
            pass

    def http_hooks(self):
        # Functions retain their closure when custom SDK factories deepcopy
        # HttpOptions; copied bound methods would update a different collector.
        async def request_hook(request):
            await self.on_request(request)

        async def response_hook(response):
            await self.on_response(response)

        return {"request": [request_hook], "response": [response_hook]}

    async def on_response(self, response):
        status = response.status_code
        if type(status) is int and 100 <= status <= 599:
            self._status = status

    async def http_trace(self, event, info):
        # `info` can contain credentials, URLs, exceptions or transport objects.
        # Deliberately never inspect/store it, nor echo unknown event names.
        try:
            prefix, _, action = event.rpartition(".")
            phase = _NETWORK_PHASES.get(prefix)
            if phase is None:
                return
            now = monotonic()
            if action == "started":
                self._network_started[phase] = now
                self._last_network = phase
            elif action in {"complete", "failed"}:
                start = self._network_started.pop(phase, None)
                if start is not None:
                    self._durations[phase] = self._durations.get(phase, 0) + now - start
        except Exception:
            pass
