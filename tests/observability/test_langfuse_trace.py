"""Unit and runtime wiring tests for fail-open Langfuse OTLP tracing."""

from __future__ import annotations

import json
from uuid import UUID, uuid4

import httpx

from src.agent.runner import ModelReply
from src.agent.service import stream_chat_with_agent
from src.answering import service as answer_service
from src.observability import langfuse_trace
from src.observability.langfuse_trace import RuntimeLangfuseTracer, TraceRecord
from src.retrieval.schemas import RerankedChunk, SourceChunk

BOARD_ID = str(uuid4())


def _sample_record(
    *, question: str | None = None, answer: str | None = None
) -> TraceRecord:
    return TraceRecord(
        request_id="req-trace-1",
        board_id=BOARD_ID,
        route_kind="agent_stream",
        model="gemini-3.5-flash-lite",
        thinking_level="low",
        status="answered",
        citation_count=2,
        embedding_ms=42.5,
        retrieval_ms=118.2,
        llm_ttft_ms=610.0,
        e2e_ms=1250.4,
        question_preview=question,
        answer_preview=answer,
    )


def test_disabled_without_keys_makes_no_network_calls() -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200)

    with RuntimeLangfuseTracer(
        public_key="",
        secret_key="",
        transport=httpx.MockTransport(handler),
    ) as tracer:
        assert tracer.enabled is False
        assert tracer.record_trace(_sample_record()) is None
    assert calls == []


def test_exports_otlp_timing_attributes_and_respects_capture_text() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"ok": True})

    fake_secret = "ghp_1234567890abcdefghijklmnopqrstuvwx"

    # Default capture_text=False never emits question/answer text.
    with RuntimeLangfuseTracer(
        public_key="pk-test",
        secret_key="sk-test",
        base_url="https://langfuse.example",
        capture_text=False,
        transport=httpx.MockTransport(handler),
    ) as tracer:
        trace_id = tracer.record_trace(
            _sample_record(question="Secret question", answer=f"Leak {fake_secret}")
        )
    assert trace_id is not None
    req = captured[0]
    assert req.url.path == "/api/public/otel/v1/traces"
    assert req.headers["x-langfuse-ingestion-version"] == "4"
    assert req.headers["authorization"].startswith("Basic ")
    body_text = req.content.decode("utf-8")
    assert "Secret question" not in body_text
    assert fake_secret not in body_text
    payload = json.loads(body_text)
    attrs = {
        a["key"]: a["value"]
        for a in payload["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["attributes"]
    }
    assert attrs["nexora.board_id"]["stringValue"] == BOARD_ID
    assert attrs["nexora.embedding_ms"]["doubleValue"] == 42.5
    assert attrs["nexora.retrieval_ms"]["doubleValue"] == 118.2
    assert attrs["nexora.llm_ttft_ms"]["doubleValue"] == 610.0
    assert attrs["nexora.e2e_ms"]["doubleValue"] == 1250.4
    assert attrs["nexora.citation_count"]["intValue"] == "2"

    # When capture_text=True, secrets are redacted before sending.
    with RuntimeLangfuseTracer(
        public_key="pk-test",
        secret_key="sk-test",
        base_url="https://langfuse.example",
        capture_text=True,
        transport=httpx.MockTransport(handler),
    ) as tracer_text:
        tracer_text.record_trace(
            _sample_record(question="How?", answer=f"Token is {fake_secret}")
        )
    body_with_text = captured[1].content.decode("utf-8")
    assert fake_secret not in body_with_text
    assert "[REDACTED_SECRET]" in body_with_text


def test_fail_open_on_http_error_and_timeout() -> None:
    def boom(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    with RuntimeLangfuseTracer(
        public_key="pk-test",
        secret_key="sk-test",
        transport=httpx.MockTransport(boom),
    ) as tracer:
        assert tracer.record_trace(_sample_record()) is None


def test_runtime_wiring_in_answer_and_agent_is_fail_open(monkeypatch) -> None:
    records: list[TraceRecord] = []

    class RecordingTracer:
        def record_trace(self, record: TraceRecord):
            records.append(record)
            raise RuntimeError("tracer exploded")

    from src.persistence import board_index
    from tests.persistence.test_board_index import Connection

    monkeypatch.setattr(board_index, "_connect_index", lambda _storage: Connection())
    monkeypatch.setattr(langfuse_trace, "get_runtime_tracer", lambda: RecordingTracer())
    monkeypatch.setattr(answer_service, "get_runtime_tracer", lambda: RecordingTracer())

    chunk = RerankedChunk(
        source=SourceChunk(
            board_id=BOARD_ID,
            chunk_id=str(uuid4()),
            document_id=str(uuid4()),
            chunk_index=0,
            file_name="srs.md",
            storage_key="fixture://srs",
            content="Nexora supports multi-domain Boards.",
            page_number=1,
            start_offset=0,
            end_offset=36,
        ),
        rerank_score=1.0,
        rrf_score=1.0,
    )
    monkeypatch.setattr(answer_service, "_retrieve_evidence", lambda *a, **kw: [chunk])

    class FakeAnswerClient:
        def complete(self, prompt):
            return {
                "answer": "Nexora supports multi-domain Boards [S1].",
                "cited_chunk_ids": [chunk.source.chunk_id],
            }

    monkeypatch.setattr(answer_service, "_LazyGeminiClient", FakeAnswerClient)
    ans = answer_service.answer_question(
        "What does Nexora support?", UUID(BOARD_ID), top_k=1, candidate_k=1
    )
    assert ans.refused is False
    assert records[-1].route_kind == "rag"
    assert records[-1].retrieval_ms is not None
    assert records[-1].e2e_ms >= 0

    class FakeAgentRetriever:
        def search(self, query, *, board_id, top_k):
            return ()

    class FakeStreamModel:
        def complete(self, messages, *, tools=None, tool=None):
            return ModelReply("done")

        def complete_stream(
            self, messages, *, tools=None, tool=None, on_delta=None, cancel_event=None
        ):
            if on_delta is not None:
                on_delta("Hi")
            return ModelReply("Hi")

    stream_chat_with_agent(
        "Hello",
        BOARD_ID,
        model=FakeStreamModel(),
        retriever=FakeAgentRetriever(),
        on_event=lambda _name, _payload: None,
    )
    assert records[-1].route_kind == "agent_stream"
    assert records[-1].llm_ttft_ms is not None
    assert records[-1].e2e_ms >= 0


def test_redacts_secret_crossing_preview_truncation_boundary() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"ok": True})

    prefix = "ghp_1234567890"
    fake_secret = prefix + "abcdefghijklmnopqrstuvwxyz"
    crossing_text = ("a" * 490) + fake_secret + " trailing"

    with RuntimeLangfuseTracer(
        public_key="pk-test",
        secret_key="sk-test",
        base_url="https://langfuse.example",
        capture_text=True,
        transport=httpx.MockTransport(handler),
    ) as tracer:
        tracer.record_trace(
            _sample_record(question=crossing_text, answer=crossing_text)
        )

    payload = json.loads(captured[0].content.decode("utf-8"))
    attrs = {
        a["key"]: a["value"]["stringValue"]
        for a in payload["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["attributes"]
        if "stringValue" in a["value"]
    }
    assert prefix not in attrs["langfuse.observation.input"]
    assert prefix not in attrs["langfuse.observation.output"]
    assert len(attrs["langfuse.observation.input"]) <= 500
    assert len(attrs["langfuse.observation.output"]) <= 500


def test_stream_emits_done_before_langfuse_trace_export(monkeypatch) -> None:
    timeline: list[str] = []
    recorded: list[TraceRecord] = []

    class OrderingTracer:
        def record_trace(self, record: TraceRecord) -> None:
            recorded.append(record)
            timeline.append("trace")

    from src.agent.runner import ToolCall
    from src.persistence import board_index
    from tests.agent.test_multi_turn_stream import FakeBoardContext, FakeRetriever
    from tests.persistence.test_board_index import Connection

    monkeypatch.setattr(board_index, "_connect_index", lambda _storage: Connection())
    monkeypatch.setattr(langfuse_trace, "get_runtime_tracer", lambda: OrderingTracer())

    class FakeStreamModel:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, messages, *, tools=None, tool=None):
            return ModelReply("done")

        def complete_stream(
            self, messages, *, tools=None, tool=None, on_delta=None, cancel_event=None
        ):
            self.calls += 1
            if self.calls == 1:
                return ModelReply(
                    tool_calls=(
                        ToolCall(
                            "c1",
                            "search_board_documents",
                            json.dumps({"query": "launch"}),
                        ),
                    )
                )
            if on_delta is not None:
                on_delta("")
                on_delta("Launch is 2026-12-30 [S1].")
            return ModelReply("Launch is 2026-12-30 [S1].")

    result = stream_chat_with_agent(
        "When is launch?",
        BOARD_ID,
        model=FakeStreamModel(),
        retriever=FakeRetriever(BOARD_ID),
        board_context_provider=FakeBoardContext(BOARD_ID),
        on_event=lambda name, _payload: timeline.append(name),
    )
    assert result.status == "answered"
    assert timeline[-2:] == ["done", "trace"]
    assert recorded[-1].llm_ttft_ms is not None


def test_exports_real_token_usage_attributes_when_present() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"ok": True})

    with RuntimeLangfuseTracer(
        public_key="pk-test",
        secret_key="sk-test",
        base_url="https://langfuse.example",
        transport=httpx.MockTransport(handler),
    ) as tracer:
        tracer.record_trace(
            TraceRecord(
                request_id="req-tok-1",
                board_id=BOARD_ID,
                route_kind="agent",
                model="gpt-5-mini",
                thinking_level="medium",
                status="answered",
                citation_count=1,
                e2e_ms=100.0,
                prompt_tokens=120,
                completion_tokens=45,
                total_tokens=180,
                thoughts_tokens=15,
                usage_is_estimated=False,
            )
        )
        tracer.record_trace(_sample_record())

    attrs_with = {
        a["key"]: a["value"]
        for a in json.loads(captured[0].content)["resourceSpans"][0]["scopeSpans"][0][
            "spans"
        ][0]["attributes"]
    }
    assert attrs_with["gen_ai.usage.input_tokens"]["intValue"] == "120"
    assert attrs_with["gen_ai.usage.output_tokens"]["intValue"] == "45"
    assert attrs_with["nexora.usage.total_tokens"]["intValue"] == "180"
    assert attrs_with["nexora.usage.thoughts_tokens"]["intValue"] == "15"
    assert attrs_with["nexora.usage.is_estimated"]["boolValue"] is False

    attrs_without = {
        a["key"]: a["value"]
        for a in json.loads(captured[1].content)["resourceSpans"][0]["scopeSpans"][0][
            "spans"
        ][0]["attributes"]
    }
    assert "gen_ai.usage.input_tokens" not in attrs_without
    assert "gen_ai.usage.output_tokens" not in attrs_without
