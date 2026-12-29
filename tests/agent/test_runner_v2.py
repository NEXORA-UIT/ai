"""Unit tests for #23 (VI/EN keywords, citation regex, usage) & #24 (parallel tools)."""

from __future__ import annotations

import json
import threading
from contextlib import nullcontext
from dataclasses import replace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from src.agent.runner import (
    Limits,
    ModelReply,
    RequestContext,
    RunResult,
    ToolCall,
    UsageMetrics,
    _extract_citation_labels,
    _is_casual_greeting,
    _strip_citation_labels,
    run,
)
from src.agent.service import serialize_run_result_payload
from src.agent.tool_registry import ToolExecutionResult, ToolRegistry
from src.agent.tools import TOOL_NAME, EvidenceChunk
from src.main import app

BOARD_ID = "11111111-1111-1111-1111-111111111111"
SERVICE_KEY = "test-service-key-usage"
HEADERS = {"Authorization": f"Bearer {SERVICE_KEY}"}
CHUNK = EvidenceChunk(
    document_id="doc-1",
    chunk_id="chunk-1",
    board_id=BOARD_ID,
    content="Release deadline is December 1.",
    page_number=2,
    file_name="plan.pdf",
)


class _ScriptedModel:
    def __init__(self, *replies: ModelReply) -> None:
        self._replies = list(replies)
        self.calls = 0

    def complete(self, messages, *, tools=None, tool=None) -> ModelReply:
        self.calls += 1
        return self._replies.pop(0)


class _FakeRetriever:
    def __init__(self, *results: tuple[EvidenceChunk, ...]) -> None:
        self._results = list(results)
        self.calls: list[str] = []

    def search(self, query: str, *, board_id: str, top_k: int):
        self.calls.append(query)
        return self._results.pop(0)


@pytest.mark.parametrize(
    "question",
    [
        "Xin chào",
        "Chào bạn!",
        "Hello there",
        "Cảm ơn nhiều nhé",
        "Thanks!",
        "Tạm biệt",
    ],
)
def test_casual_greeting_detected_without_board_keywords(question: str) -> None:
    assert _is_casual_greeting(question) is True


@pytest.mark.parametrize(
    "question",
    [
        "Chào bạn, có task nào bị trễ không?",
        "Xin chào, kiểm tra deadline tuần này giúp mình",
        "Chào, hạn chót của sprint này là khi nào?",
        "Hello, hôm nay có việc gì cần làm?",
        "Chào, công việc của team đang thế nào?",
        "Xin chào, cho mình xem tình hình dự án",
        "Chào, tạo báo cáo tiến độ giúp mình",
        "Hi, lập kế hoạch sprint tiếp theo nhé",
        "Chào bạn, hôm nay mình nên làm gì?",
        "Hello, what is the project status report?",
        "Hi, check overdue cards and backlog blockers",
        "Hey, what is the milestone plan?",
    ],
)
def test_board_keywords_override_casual_greeting_vi_and_en(question: str) -> None:
    assert _is_casual_greeting(question) is False


@pytest.mark.parametrize(
    "text",
    [
        "Done [x] and pending [ ] items.",
        "Index access arr[0] and items[1] in code.",
        "Priority [HIGH] and [high] and [LOW].",
        "Markers [todo], [TODO], [NOTE], [note], [WIP], [INFO].",
        "Code literal slices [0, 1], [1, 2, 3], [0:5], ['a', 'b'].",
        "Markdown link [view docs](https://example.com/docs).",
    ],
)
def test_non_citation_brackets_ignored_case_insensitively(text: str) -> None:
    assert _extract_citation_labels(text) == []
    assert _strip_citation_labels(text) == text


def test_real_citation_labels_extracted_alongside_non_citations() -> None:
    text = "- [x] Priority [high] [NOTE] arr[0] [0, 1] per [S1] and [C2] [link](https://x)."
    assert _extract_citation_labels(text) == ["S1", "C2"]
    stripped = _strip_citation_labels(text)
    assert "[S1]" not in stripped
    assert "[C2]" not in stripped
    assert "[x]" in stripped
    assert "[high]" in stripped
    assert "[NOTE]" in stripped
    assert "[0, 1]" in stripped


def test_usage_accumulated_on_casual_rag_and_multi_tool_turns() -> None:
    ctx = RequestContext("req-u1", BOARD_ID)

    # 1. Casual greeting turn
    casual_model = _ScriptedModel(
        ModelReply(
            text="Xin chào! Mình có thể giúp gì cho bạn?",
            usage=UsageMetrics(
                prompt_tokens=15,
                completion_tokens=12,
                total_tokens=27,
                thoughts_tokens=0,
            ),
        )
    )
    casual_registry = ToolRegistry()
    casual_registry.register(
        "dummy_tool",
        lambda _lim: {"name": "dummy_tool", "parameters": {"type": "object"}},
        lambda _ctx, _args, _lim: ToolExecutionResult(content=""),
    )
    casual_res = run(
        "Xin chào",
        context=ctx,
        model=casual_model,
        tool_registry=casual_registry,
    )
    assert casual_res.status == "answered"
    assert casual_res.usage == UsageMetrics(15, 12, 27, 0, False)

    # 2. RAG document search turn (2 model calls summed)
    rag_model = _ScriptedModel(
        ModelReply(
            tool_calls=(
                ToolCall("call-1", TOOL_NAME, json.dumps({"query": "deadline"})),
            ),
            usage=UsageMetrics(100, 20, 120, 5),
        ),
        ModelReply(
            text="Deadline is December 1 [S1].",
            usage=UsageMetrics(250, 30, 280, 10),
        ),
    )
    rag_res = run(
        "What is the release deadline?",
        context=ctx,
        model=rag_model,
        retriever=_FakeRetriever((CHUNK,)),
    )
    assert rag_res.status == "answered"
    assert rag_res.usage == UsageMetrics(350, 50, 400, 15, False)

    # 3. Multi-tool turn (parallel calls + final answer)
    registry = ToolRegistry()
    registry.register(
        "tool_a",
        lambda _lim: {"name": "tool_a", "parameters": {"type": "object"}},
        lambda _ctx, _args, _lim: ToolExecutionResult(content="Result A"),
    )
    registry.register(
        "tool_b",
        lambda _lim: {"name": "tool_b", "parameters": {"type": "object"}},
        lambda _ctx, _args, _lim: ToolExecutionResult(content="Result B"),
    )
    multi_model = _ScriptedModel(
        ModelReply(
            tool_calls=(
                ToolCall("c1", "tool_a", "{}"),
                ToolCall("c2", "tool_b", "{}"),
            ),
            usage=UsageMetrics(80, 15, 95, 0),
        ),
        ModelReply(
            text="Combined A and B.",
            usage=UsageMetrics(140, 25, 165, 4),
        ),
    )
    multi_res = run(
        "Compare A and B on board",
        context=ctx,
        model=multi_model,
        tool_registry=registry,
    )
    assert multi_res.status == "answered"
    assert multi_res.usage == UsageMetrics(220, 40, 260, 4, False)


def test_usage_exposed_in_sse_done_and_rest_agent_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    usage = UsageMetrics(
        prompt_tokens=120,
        completion_tokens=45,
        total_tokens=165,
        thoughts_tokens=10,
        is_estimated=False,
    )
    run_res = RunResult(
        request_id="req-usage",
        status="answered",
        reason_code="answered",
        answer="All good.",
        usage=usage,
    )
    done_payload = serialize_run_result_payload(
        run_res,
        board_id=BOARD_ID,
        question="Status?",
        is_persisted=False,
    )
    assert done_payload["usage"] == {
        "prompt_tokens": 120,
        "completion_tokens": 45,
        "total_tokens": 165,
        "thoughts_tokens": 10,
        "is_estimated": False,
    }

    monkeypatch.setenv("AI_SERVICE_API_KEY", SERVICE_KEY)
    monkeypatch.setattr(
        "src.api.agent.board_kb_session", lambda _board_id: nullcontext()
    )
    monkeypatch.setattr("src.api.agent.chat_with_agent", lambda **kwargs: run_res)

    client = TestClient(app)
    res = client.post(
        "/v1/agent/chat",
        headers=HEADERS,
        json={"question": "Status?", "board_id": str(uuid4())},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["usage"] == {
        "prompt_tokens": 120,
        "completion_tokens": 45,
        "total_tokens": 165,
        "thoughts_tokens": 10,
        "is_estimated": False,
    }


def test_parallel_tool_calls_run_concurrently_and_enforce_per_turn_cap() -> None:
    barrier = threading.Barrier(2, timeout=3.0)
    registry = ToolRegistry()

    def _blocking_tool(_ctx, _args, _lim) -> ToolExecutionResult:
        # Both tool calls MUST arrive simultaneously; sequential execution deadlocks.
        barrier.wait()
        return ToolExecutionResult(content="ok")

    registry.register(
        "alpha",
        lambda _lim: {"name": "alpha", "parameters": {"type": "object"}},
        _blocking_tool,
    )
    registry.register(
        "beta",
        lambda _lim: {"name": "beta", "parameters": {"type": "object"}},
        _blocking_tool,
    )

    model = _ScriptedModel(
        ModelReply(
            tool_calls=(
                ToolCall("c1", "alpha", "{}"),
                ToolCall("c2", "beta", "{}"),
            )
        ),
        ModelReply(text="Both finished concurrently."),
    )
    res = run(
        "Check alpha and beta on board",
        context=RequestContext("req-par", BOARD_ID),
        model=model,
        tool_registry=registry,
        limits=Limits(max_tool_calls=4, max_parallel_tool_calls=3),
    )
    assert res.status == "answered"
    assert res.answer == "Both finished concurrently."

    # Exceeding max_parallel_tool_calls stops with budget_exhausted / tool_call_limit
    too_many = _ScriptedModel(
        ModelReply(
            tool_calls=(
                ToolCall("c1", "alpha", '{"i":1}'),
                ToolCall("c2", "beta", '{"i":2}'),
                ToolCall("c3", "alpha", '{"i":3}'),
            )
        )
    )
    capped = run(
        "Run 3 tools on board",
        context=RequestContext("req-cap", BOARD_ID),
        model=too_many,
        tool_registry=registry,
        limits=Limits(max_tool_calls=5, max_parallel_tool_calls=2),
    )
    assert capped.status == "budget_exhausted"
    assert capped.reason_code == "tool_call_limit"


def test_parallel_retriever_calls_preserve_deterministic_order() -> None:
    barrier = threading.Barrier(2, timeout=3.0)
    c1 = CHUNK
    c2 = replace(CHUNK, chunk_id="chunk-2", content="Second doc content.")

    class _ConcurrentRetriever:
        def search(self, query: str, *, board_id: str, top_k: int):
            barrier.wait()
            return (c1,) if "first" in query else (c2,)

    model = _ScriptedModel(
        ModelReply(
            tool_calls=(
                ToolCall("c1", TOOL_NAME, json.dumps({"query": "first query"})),
                ToolCall("c2", TOOL_NAME, json.dumps({"query": "second query"})),
            )
        ),
        ModelReply(text="Facts from [S1] and [S2]."),
    )
    res = run(
        "Check both documents on board",
        context=RequestContext("req-par-ret", BOARD_ID),
        model=model,
        retriever=_ConcurrentRetriever(),
    )
    assert res.status == "answered"
    assert [c.chunk_id for c in res.citations] == ["chunk-1", "chunk-2"]


def test_usage_completeness_marks_partial_or_estimated_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = RequestContext("req-usage-partial", BOARD_ID)
    tool_call = ModelReply(
        tool_calls=(ToolCall("call-1", TOOL_NAME, json.dumps({"query": "deadline"})),),
        usage=UsageMetrics(100, 20, 120, 5, is_estimated=False),
    )
    tool_call_missing = ModelReply(
        tool_calls=(ToolCall("call-1", TOOL_NAME, json.dumps({"query": "deadline"})),),
        usage=None,
    )
    tool_call_estimated = ModelReply(
        tool_calls=(ToolCall("call-1", TOOL_NAME, json.dumps({"query": "deadline"})),),
        usage=UsageMetrics(100, 20, 120, 5, is_estimated=True),
    )
    final_ok = ModelReply(
        text="Deadline is December 1 [S1].",
        usage=UsageMetrics(250, 30, 280, 10, is_estimated=False),
    )
    final_missing = ModelReply(
        text="Deadline is December 1 [S1].",
        usage=None,
    )

    # 1. Present -> missing
    res_present_missing = run(
        "What is the release deadline?",
        context=ctx,
        model=_ScriptedModel(tool_call, final_missing),
        retriever=_FakeRetriever((CHUNK,)),
    )
    assert res_present_missing.status == "answered"
    assert res_present_missing.usage == UsageMetrics(100, 20, 120, 5, is_estimated=True)

    # 2. Missing -> present
    res_missing_present = run(
        "What is the release deadline?",
        context=ctx,
        model=_ScriptedModel(tool_call_missing, final_ok),
        retriever=_FakeRetriever((CHUNK,)),
    )
    assert res_missing_present.status == "answered"
    assert res_missing_present.usage == UsageMetrics(
        250, 30, 280, 10, is_estimated=True
    )

    # 3. One estimated turn + one exact turn
    res_one_estimated = run(
        "What is the release deadline?",
        context=ctx,
        model=_ScriptedModel(tool_call_estimated, final_ok),
        retriever=_FakeRetriever((CHUNK,)),
    )
    assert res_one_estimated.status == "answered"
    assert res_one_estimated.usage == UsageMetrics(350, 50, 400, 15, is_estimated=True)

    # 4. All turns exact -> is_estimated=False
    res_all_exact = run(
        "What is the release deadline?",
        context=ctx,
        model=_ScriptedModel(tool_call, final_ok),
        retriever=_FakeRetriever((CHUNK,)),
    )
    assert res_all_exact.status == "answered"
    assert res_all_exact.usage == UsageMetrics(350, 50, 400, 15, is_estimated=False)

    # 5. All turns missing -> usage=None
    res_all_missing = run(
        "What is the release deadline?",
        context=ctx,
        model=_ScriptedModel(tool_call_missing, final_missing),
        retriever=_FakeRetriever((CHUNK,)),
    )
    assert res_all_missing.status == "answered"
    assert res_all_missing.usage is None

    # 6. Verify SSE done payload and REST /v1/agent/chat propagate partial/None usage
    done_partial = serialize_run_result_payload(
        res_present_missing,
        board_id=BOARD_ID,
        question="Deadline?",
        is_persisted=False,
    )
    assert done_partial["usage"] == {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
        "thoughts_tokens": 5,
        "is_estimated": True,
    }
    done_none = serialize_run_result_payload(
        res_all_missing,
        board_id=BOARD_ID,
        question="Deadline?",
        is_persisted=False,
    )
    assert "usage" not in done_none or done_none["usage"] is None

    monkeypatch.setenv("AI_SERVICE_API_KEY", SERVICE_KEY)
    monkeypatch.setattr(
        "src.api.agent.board_kb_session", lambda _board_id: nullcontext()
    )
    client = TestClient(app)

    monkeypatch.setattr(
        "src.api.agent.chat_with_agent", lambda **kwargs: res_present_missing
    )
    rest_partial = client.post(
        "/v1/agent/chat",
        headers=HEADERS,
        json={"question": "Deadline?", "board_id": str(uuid4())},
    )
    assert rest_partial.status_code == 200
    assert rest_partial.json()["usage"]["is_estimated"] is True

    monkeypatch.setattr(
        "src.api.agent.chat_with_agent", lambda **kwargs: res_all_missing
    )
    rest_none = client.post(
        "/v1/agent/chat",
        headers=HEADERS,
        json={"question": "Deadline?", "board_id": str(uuid4())},
    )
    assert rest_none.status_code == 200
    assert rest_none.json()["usage"] is None


def test_usage_recorded_before_post_call_deadline_cancel_and_malformed_exits() -> None:
    import threading

    ctx = RequestContext("req-usage-post-call", BOARD_ID)
    tool_call = ModelReply(
        tool_calls=(ToolCall("c1", TOOL_NAME, json.dumps({"query": "deadline"})),),
        usage=UsageMetrics(100, 20, 120, 0),
    )
    final_ok = ModelReply(
        text="Release is Dec 1 [S1].",
        usage=UsageMetrics(250, 30, 280, 0),
    )
    final_missing = ModelReply(
        text="Release is Dec 1 [S1].",
        usage=None,
    )

    class _TripAfterSecondModel:
        def __init__(self, replies: list[ModelReply], flag: dict[str, bool]) -> None:
            self._replies = iter(replies)
            self._count = 0
            self._flag = flag

        def complete(self, messages, *, tools=None, tool=None):
            self._count += 1
            reply = next(self._replies)
            if self._count == 2:
                self._flag["expired"] = True
            return reply

    # 1. Deadline exceeded right as turn 2 returns with valid usage -> 400 exact
    exact_expired = {"expired": False}
    res_deadline_exact = run(
        "What is the release deadline?",
        context=ctx,
        model=_TripAfterSecondModel([tool_call, final_ok], exact_expired),
        retriever=_FakeRetriever((CHUNK,)),
        clock=lambda: 999.0 if exact_expired["expired"] else 0.0,
    )
    assert res_deadline_exact.status == "budget_exhausted"
    assert res_deadline_exact.reason_code == "deadline_exceeded"
    assert res_deadline_exact.answer is None
    assert res_deadline_exact.usage == UsageMetrics(350, 50, 400, 0, is_estimated=False)

    # 2. Deadline exceeded right as turn 2 returns with missing usage -> 120 estimated
    expired_flag = {"expired": False}
    res_deadline_missing = run(
        "What is the release deadline?",
        context=ctx,
        model=_TripAfterSecondModel([tool_call, final_missing], expired_flag),
        retriever=_FakeRetriever((CHUNK,)),
        clock=lambda: 999.0 if expired_flag["expired"] else 0.0,
    )
    assert res_deadline_missing.status == "budget_exhausted"
    assert res_deadline_missing.reason_code == "deadline_exceeded"
    assert res_deadline_missing.usage == UsageMetrics(
        100, 20, 120, 0, is_estimated=True
    )

    # 3. Cancelled right as turn 2 returns with valid usage -> 400 exact, no answer
    cancel_event = threading.Event()

    class _CancelAfterSecondModel:
        def __init__(self, replies: list[ModelReply]) -> None:
            self._replies = iter(replies)
            self._count = 0

        def complete(self, messages, *, tools=None, tool=None):
            self._count += 1
            reply = next(self._replies)
            if self._count == 2:
                cancel_event.set()
            return reply

    res_cancelled = run(
        "What is the release deadline?",
        context=ctx,
        model=_CancelAfterSecondModel([tool_call, final_ok]),
        retriever=_FakeRetriever((CHUNK,)),
        cancel_event=cancel_event,
    )
    assert res_cancelled.status == "cancelled"
    assert res_cancelled.answer is None
    assert res_cancelled.usage == UsageMetrics(350, 50, 400, 0, is_estimated=False)

    # 4. Malformed (non-ModelReply) turn 2 -> marks missing usage -> 120 estimated
    res_malformed = run(
        "What is the release deadline?",
        context=ctx,
        model=_ScriptedModel(tool_call, {"bad": "reply"}),  # type: ignore[arg-type]
        retriever=_FakeRetriever((CHUNK,)),
    )
    assert res_malformed.status == "protocol_error"
    assert res_malformed.reason_code == "invalid_model_reply"
    assert res_malformed.usage == UsageMetrics(100, 20, 120, 0, is_estimated=True)

    # 5. ModelReply with malformed field (text=123) but valid UsageMetrics -> 400 exact
    malformed_reply = ModelReply(
        text=123,  # type: ignore[arg-type]
        usage=UsageMetrics(250, 30, 280, 0),
    )
    res_malformed_with_usage = run(
        "What is the release deadline?",
        context=ctx,
        model=_ScriptedModel(tool_call, malformed_reply),
        retriever=_FakeRetriever((CHUNK,)),
    )
    assert res_malformed_with_usage.status == "protocol_error"
    assert res_malformed_with_usage.reason_code == "invalid_model_reply"
    assert res_malformed_with_usage.usage == UsageMetrics(
        350, 50, 400, 0, is_estimated=False
    )


def test_casual_greeting_avoids_english_false_positives_and_normalizes_nfd() -> None:
    import unicodedata

    assert _is_casual_greeting("Hello, thanks for the help!") is True
    assert _is_casual_greeting("Hi, sorry I am late!") is True
    nfd_board = unicodedata.normalize("NFD", "Chào, kiểm tra quá hạn giúp mình")
    nfd_casual = unicodedata.normalize("NFD", "Chào bạn, cảm ơn nhé!")
    assert _is_casual_greeting(nfd_board) is False
    assert _is_casual_greeting(nfd_casual) is True


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Release is Dec 1[S99].", ["S99"]),
        ("According to doc[S99], ok.", ["S99"]),
        ("Budget 1M [S1] and [S99](https://evil.example).", ["S1", "S99"]),
        ("Deadline là ngày 12[S1].", ["S1"]),
        ("Both [S1, S2] combined.", ["S1, S2"]),
        ("Nested [[S99]] label.", ["[S99"]),
        ("Valid [G3] and arr[0] and [view](https://example.com).", ["G3"]),
    ],
)
def test_citation_extraction_catches_spoofed_and_adjacent_labels(
    text: str, expected: list[str]
) -> None:
    assert _extract_citation_labels(text) == expected


def test_extract_usage_metadata_handles_edge_cases() -> None:
    from types import SimpleNamespace

    from src.providers.gemini.client import _extract_usage_metadata

    assert _extract_usage_metadata(SimpleNamespace(usage_metadata=None)) is None
    assert (
        _extract_usage_metadata(
            SimpleNamespace(
                usage_metadata=SimpleNamespace(
                    prompt_token_count=True,
                    candidates_token_count=False,
                    total_token_count=None,
                    thoughts_token_count=None,
                )
            )
        )
        is None
    )
    extracted = _extract_usage_metadata(
        SimpleNamespace(
            usage_metadata=SimpleNamespace(
                prompt_token_count=100,
                candidates_token_count=25,
                total_token_count=None,
                thoughts_token_count=15,
            )
        )
    )
    assert extracted == UsageMetrics(
        prompt_tokens=100,
        completion_tokens=25,
        total_tokens=140,
        thoughts_tokens=15,
        is_estimated=False,
    )


def test_gemini_stream_keeps_last_non_null_usage_metadata() -> None:
    import asyncio
    from types import SimpleNamespace

    from google.genai import types

    from src.agent.runner import Message
    from src.providers.gemini.client import GeminiLlmProvider
    from src.providers.llm.contracts import LlmRequest

    chunks = [
        SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=types.Content(role="model", parts=[types.Part(text="Hi ")]),
                    finish_reason=None,
                )
            ],
            usage_metadata=SimpleNamespace(
                prompt_token_count=50,
                candidates_token_count=2,
                total_token_count=52,
                thoughts_token_count=0,
            ),
        ),
        SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=types.Content(
                        role="model", parts=[types.Part(text="there")]
                    ),
                    finish_reason="STOP",
                )
            ],
            usage_metadata=SimpleNamespace(
                prompt_token_count=50,
                candidates_token_count=10,
                total_token_count=68,
                thoughts_token_count=8,
            ),
        ),
        SimpleNamespace(candidates=[], usage_metadata=None),
    ]

    class _FakeAsyncModels:
        async def generate_content_stream(self, **_kwargs):
            async def _gen():
                for c in chunks:
                    yield c

            return _gen()

    class _FakeAio:
        models = _FakeAsyncModels()

        async def aclose(self) -> None:
            return None

    class _FakeClient:
        def __init__(self, **_kwargs) -> None:
            self.aio = _FakeAio()

        def close(self) -> None:
            return None

    provider = GeminiLlmProvider(api_key="test-key", client_factory=_FakeClient)
    reply = asyncio.run(
        provider.generate_stream(
            LlmRequest(kind="agent", messages=(Message("user", "Hello"),)),
            timeout_seconds=10.0,
        )
    )
    assert reply.text == "Hi there"
    assert reply.usage == UsageMetrics(50, 10, 68, 8, False)


def test_usage_none_omitted_in_sse_done_and_null_in_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_res = RunResult(
        request_id="req-no-usage",
        status="answered",
        reason_code="answered",
        answer="No telemetry.",
        usage=None,
    )
    done_payload = serialize_run_result_payload(
        run_res,
        board_id=BOARD_ID,
        question="Hi",
        is_persisted=False,
    )
    assert "usage" not in done_payload

    monkeypatch.setenv("AI_SERVICE_API_KEY", SERVICE_KEY)
    monkeypatch.setattr(
        "src.api.agent.board_kb_session", lambda _board_id: nullcontext()
    )
    monkeypatch.setattr("src.api.agent.chat_with_agent", lambda **kwargs: run_res)

    client = TestClient(app)
    res = client.post(
        "/v1/agent/chat",
        headers=HEADERS,
        json={"question": "Hi", "board_id": str(uuid4())},
    )
    assert res.status_code == 200
    assert res.json()["usage"] is None


def test_agent_usage_metrics_rejects_negative_values() -> None:
    from pydantic import ValidationError

    from src.api.schemas import AgentUsageMetrics

    with pytest.raises(ValidationError):
        AgentUsageMetrics(prompt_tokens=-1)
