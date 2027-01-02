"""Fail-open Langfuse v4 runtime tracing over OTLP/HTTP JSON."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Literal
from uuid import uuid4

import httpx

from src.agent.github_tools import redact_secrets

_DEFAULT_BASE_URL = "https://cloud.langfuse.com"
_TRACE_PATH = "/api/public/otel/v1/traces"
_MAX_PREVIEW_CHARS = 500


def _attribute(key: str, value: str | int | float | bool) -> dict[str, object]:
    if isinstance(value, bool):
        encoded: dict[str, object] = {"boolValue": value}
    elif isinstance(value, int):
        encoded = {"intValue": str(value)}
    elif isinstance(value, float):
        encoded = {"doubleValue": value}
    else:
        encoded = {"stringValue": value}
    return {"key": key, "value": encoded}


@dataclass(frozen=True)
class TraceRecord:
    """Bounded runtime telemetry emitted for RAG and Agent executions."""

    request_id: str
    board_id: str
    route_kind: Literal["rag", "agent", "agent_stream"]
    model: str
    thinking_level: str
    status: str
    citation_count: int
    e2e_ms: float
    embedding_ms: float | None = None
    retrieval_ms: float | None = None
    llm_ttft_ms: float | None = None
    question_preview: str | None = None
    answer_preview: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    thoughts_tokens: int | None = None
    usage_is_estimated: bool | None = None


class RuntimeLangfuseTracer:
    """Best-effort Langfuse v4 OTLP trace exporter with zero sensitive defaults."""

    def __init__(
        self,
        *,
        public_key: str | None = None,
        secret_key: str | None = None,
        base_url: str | None = None,
        capture_text: bool | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout_seconds: float = 3.0,
    ) -> None:
        public = (
            public_key
            if public_key is not None
            else os.environ.get("LANGFUSE_PUBLIC_KEY")
        )
        secret = (
            secret_key
            if secret_key is not None
            else os.environ.get("LANGFUSE_SECRET_KEY")
        )
        configured = (
            isinstance(public, str)
            and bool(public.strip())
            and isinstance(secret, str)
            and bool(secret.strip())
        )
        self.enabled = configured
        self._auth = (public.strip(), secret.strip()) if configured else None
        selected_base = (
            base_url
            if base_url is not None
            else os.environ.get("LANGFUSE_BASE_URL", _DEFAULT_BASE_URL)
        )
        if not isinstance(selected_base, str) or not selected_base.strip():
            selected_base = _DEFAULT_BASE_URL
        self._base_url = selected_base.rstrip("/")
        self._capture_text = (
            os.environ.get("LANGFUSE_CAPTURE_TEXT", "0").strip() == "1"
            if capture_text is None
            else capture_text
        )
        self._client = (
            httpx.Client(
                base_url=self._base_url,
                timeout=httpx.Timeout(timeout_seconds),
                transport=transport,
                follow_redirects=False,
            )
            if configured
            else None
        )

    def record_trace(self, record: TraceRecord) -> str | None:
        if not self.enabled or self._auth is None or self._client is None:
            return None
        trace_id = uuid4().hex
        span_id = uuid4().hex[:16]
        now_ns = time.time_ns()
        duration_ns = max(0, int(record.e2e_ms * 1_000_000))
        start_ns = str(max(0, now_ns - duration_ns))
        end_ns = str(now_ns)

        attributes: list[dict[str, object]] = [
            _attribute("langfuse.observation.type", "generation"),
            _attribute("langfuse.observation.name", f"nexora-{record.route_kind}"),
            _attribute("langfuse.observation.model.name", record.model),
            _attribute("nexora.request_id", record.request_id),
            _attribute("nexora.board_id", record.board_id),
            _attribute("nexora.route_kind", record.route_kind),
            _attribute("nexora.thinking_level", record.thinking_level),
            _attribute("nexora.status", record.status),
            _attribute("nexora.citation_count", record.citation_count),
            _attribute("nexora.e2e_ms", round(record.e2e_ms, 3)),
        ]
        if record.embedding_ms is not None:
            attributes.append(
                _attribute("nexora.embedding_ms", round(record.embedding_ms, 3))
            )
        if record.retrieval_ms is not None:
            attributes.append(
                _attribute("nexora.retrieval_ms", round(record.retrieval_ms, 3))
            )
        if record.llm_ttft_ms is not None:
            attributes.append(
                _attribute("nexora.llm_ttft_ms", round(record.llm_ttft_ms, 3))
            )
        if record.prompt_tokens is not None:
            attributes.append(
                _attribute("gen_ai.usage.input_tokens", record.prompt_tokens)
            )
        if record.completion_tokens is not None:
            attributes.append(
                _attribute("gen_ai.usage.output_tokens", record.completion_tokens)
            )
        if record.total_tokens is not None:
            attributes.append(
                _attribute("nexora.usage.total_tokens", record.total_tokens)
            )
        if record.thoughts_tokens is not None:
            attributes.append(
                _attribute("nexora.usage.thoughts_tokens", record.thoughts_tokens)
            )
        if record.usage_is_estimated is not None:
            attributes.append(
                _attribute("nexora.usage.is_estimated", record.usage_is_estimated)
            )
        if self._capture_text:
            if record.question_preview:
                attributes.append(
                    _attribute(
                        "langfuse.observation.input",
                        redact_secrets(record.question_preview)[:_MAX_PREVIEW_CHARS],
                    )
                )
            if record.answer_preview:
                attributes.append(
                    _attribute(
                        "langfuse.observation.output",
                        redact_secrets(record.answer_preview)[:_MAX_PREVIEW_CHARS],
                    )
                )

        payload = {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [_attribute("service.name", "nexora-ai-runtime")]
                    },
                    "scopeSpans": [
                        {
                            "scope": {"name": "nexora-ai-runtime"},
                            "spans": [
                                {
                                    "traceId": trace_id,
                                    "spanId": span_id,
                                    "name": f"nexora-{record.route_kind}",
                                    "kind": 1,
                                    "startTimeUnixNano": start_ns,
                                    "endTimeUnixNano": end_ns,
                                    "attributes": attributes,
                                }
                            ],
                        }
                    ],
                }
            ]
        }
        try:
            response = self._client.post(
                _TRACE_PATH,
                auth=self._auth,
                headers={"x-langfuse-ingestion-version": "4"},
                json=payload,
            )
            response.raise_for_status()
        except Exception:
            # Observability must never interrupt user requests or leak secrets.
            return None
        return trace_id

    def close(self) -> None:
        if self._client is not None:
            self._client.close()

    def __enter__(self) -> RuntimeLangfuseTracer:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()


def get_runtime_tracer() -> RuntimeLangfuseTracer:
    """Construct a runtime tracer from environment variables."""
    return RuntimeLangfuseTracer()


def emit_trace_safely(record: TraceRecord) -> None:
    """Export one trace record without ever raising into the caller."""
    try:
        tracer = get_runtime_tracer()
        try:
            tracer.record_trace(record)
        finally:
            close_fn = getattr(tracer, "close", None)
            if callable(close_fn):
                close_fn()
    except Exception:
        pass
