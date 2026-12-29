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
