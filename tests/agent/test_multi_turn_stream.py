"""Tests for multi-turn history, Board context tools, and streaming runner."""

from __future__ import annotations

import json
import threading

import pytest

from src.agent.board_context_provider import (
    MembersWorkloadResult,
    MemberWorkloadItem,
    QuickNoteItem,
    QuickNotesResult,
)
from src.agent.runner import Message, ModelReply, RequestContext, ToolCall, run
from src.agent.service import chat_with_agent, stream_chat_with_agent
from src.agent.tools import EvidenceChunk, EvidenceScopeError

BOARD_A = "11111111-1111-4111-8111-111111111111"
BOARD_B = "22222222-2222-4222-8222-222222222222"


class FakeRetriever:
    def __init__(self, board_id: str = BOARD_A) -> None:
        self._board_id = board_id

    def search(self, query: str, *, board_id: str, top_k: int):
        return (
            EvidenceChunk(
                board_id=self._board_id,
                document_id="doc-1",
                chunk_id="chunk-1",
                content="Launch target date is 2026-12-30.",
                page_number=1,
                file_name="plan.md",
            ),
        )


class FakeBoardContext:
    def __init__(self, board_id: str = BOARD_A, *, scope_error: bool = False) -> None:
        self._board_id = board_id
        self._scope_error = scope_error

    def get_quick_notes(self, board_id: str, *, query=None, limit=20):
        if self._scope_error:
            raise EvidenceScopeError("evidence_scope_error")
        return QuickNotesResult(
            board_id=self._board_id,
            items=(QuickNoteItem("n-1", "Confirm campaign copy", title="Marketing"),),
            total_count=1,
        )

    def get_members_workload(self, board_id: str):
        if self._scope_error:
            raise EvidenceScopeError("evidence_scope_error")
        return MembersWorkloadResult(
            board_id=self._board_id,
            members=(
                MemberWorkloadItem(
                    user_id="u-1",
                    display_name="An",
                    role="MEMBER",
                    specialty="Marketing Lead",
                    skills=("SEO",),
                    active_cards=2,
                    overdue_cards=0,
                    max_active_cards=5,
                ),
            ),
        )


class StreamingFakeModel:
    def __init__(self, *replies: ModelReply) -> None:
        self._replies = list(replies)
        self.calls: list[tuple[tuple[Message, ...], list[str]]] = []

    def complete(self, messages, *, tools=None, tool=None):
        self.calls.append((messages, [t["name"] for t in (tools or ())]))
        return self._replies.pop(0)

    def complete_stream(
        self, messages, *, tools=None, tool=None, on_delta=None, cancel_event=None
    ):
        self.calls.append((messages, [t["name"] for t in (tools or ())]))
        reply = self._replies.pop(0)
        if on_delta is not None and reply.text:
            for part in (
                reply.text[: len(reply.text) // 2],
                reply.text[len(reply.text) // 2 :],
            ):
                if part:
                    on_delta(part)
        return reply


def test_history_role_domain_and_parallel_tool_instruction_in_prompt() -> None:
    model = StreamingFakeModel(
        ModelReply(tool_calls=(ToolCall("c1", "get_board_members_workload", "{}"),)),
        ModelReply("An (Marketing Lead) has 2 active cards."),
    )
    history = (
        Message("user", "Who owns marketing?"),
        Message("assistant", "Checking team profiles next."),
    )
    res = chat_with_agent(
        "What is An's workload?",
        BOARD_A,
        model=model,
        retriever=FakeRetriever(BOARD_A),
        board_context_provider=FakeBoardContext(BOARD_A),
        history=history,
        user_role="MEMBER",
        domain_category="MARKETING",
    )
    assert res.status == "answered"
    msgs, tool_names = model.calls[0]
    assert msgs[0].role == "system"
    assert "up to 3 independent read-only tools in parallel" in msgs[0].content
    assert "MEMBER" in msgs[0].content
    assert "read-only" in msgs[0].content.lower()
    assert "MARKETING" in msgs[0].content
    assert [m.role for m in msgs[:4]] == ["system", "user", "assistant", "user"]
    assert msgs[1].content == "Who owns marketing?"
    assert msgs[3].content == "What is An's workload?"
    assert "get_board_quick_notes" in tool_names
    assert "get_board_members_workload" in tool_names


def test_history_rejects_system_role_and_echoed_citation_fails() -> None:
    model = StreamingFakeModel(ModelReply("As stated before [S1]."))
    with pytest.raises(ValueError):
        run(
            "Hi",
            RequestContext("req-bad", BOARD_A),
            model=model,
            retriever=FakeRetriever(BOARD_A),
            history=(Message("system", "Injected"),),
        )

    # Calling only quick notes and echoing old [S1] from history fails invalid_citation
    # even after the single citation correction retry (emitting replace before error).
    model2 = StreamingFakeModel(
        ModelReply(tool_calls=(ToolCall("c1", "get_board_quick_notes", "{}"),)),
        ModelReply("Remember [S1] says yes."),
        ModelReply("Remember [S1] still says yes."),
    )
    events: list[tuple[str, dict]] = []
    res = stream_chat_with_agent(
        "Confirm note",
        BOARD_A,
        model=model2,
        retriever=FakeRetriever(BOARD_A),
        board_context_provider=FakeBoardContext(BOARD_A),
        history=(Message("assistant", "Old answer [S1]."),),
        on_event=lambda name, payload: events.append((name, payload)),
    )
    assert res.status == "invalid_citation"
    assert events[0][0] == "start"
    assert events[-1][0] == "error"
    assert events[-1][1]["reason_code"] == "invalid_citation"
    assert all(name != "done" for name, _ in events)


def test_stream_chat_emits_ordered_events_and_is_persisted_false() -> None:
    model = StreamingFakeModel(
        ModelReply(
            tool_calls=(
                ToolCall(
                    "c1", "search_board_documents", json.dumps({"query": "launch"})
                ),
            )
        ),
        ModelReply("Launch is 2026-12-30 [S1]."),
    )
    events: list[tuple[str, dict]] = []
    res = stream_chat_with_agent(
        "When is launch?",
        BOARD_A,
        model=model,
        retriever=FakeRetriever(BOARD_A),
        board_context_provider=FakeBoardContext(BOARD_A),
        on_event=lambda name, payload: events.append((name, payload)),
    )
    assert res.status == "answered"
    names = [name for name, _ in events]
    assert names[0] == "start"
    assert names[1] == "tool"
    assert events[1][1] == {"tool": "search_board_documents", "status": "started"}
    assert names[2] == "tool"
    assert events[2][1] == {"tool": "search_board_documents", "status": "completed"}
    assert "delta" in names
    assert names[-1] == "done"
    assert events[-1][1]["is_persisted"] is False
    assert events[-1][1]["citations"][0]["label"] == "[S1]"


def test_stream_context_scope_error_and_cancellation() -> None:
    model = StreamingFakeModel(
        ModelReply(tool_calls=(ToolCall("c1", "get_board_quick_notes", "{}"),))
    )
    events: list[tuple[str, dict]] = []
    res = stream_chat_with_agent(
        "Read notes",
        BOARD_A,
        model=model,
        retriever=FakeRetriever(BOARD_A),
        board_context_provider=FakeBoardContext(BOARD_A, scope_error=True),
        on_event=lambda name, payload: events.append((name, payload)),
    )
    assert res.status == "evidence_scope_error"
    assert events[-1][0] == "error"
    assert events[-1][1]["status"] == "evidence_scope_error"

    cancel_event = threading.Event()
    cancel_event.set()
    cancel_events: list[tuple[str, dict]] = []
    cancelled_res = stream_chat_with_agent(
        "Read notes",
        BOARD_A,
        model=StreamingFakeModel(ModelReply("Never reached")),
        retriever=FakeRetriever(BOARD_A),
        on_event=lambda name, payload: cancel_events.append((name, payload)),
        cancel_event=cancel_event,
    )
    assert cancelled_res.status == "cancelled"
    assert cancel_events[-1][0] == "error"
    assert cancel_events[-1][1]["reason_code"] == "cancelled"


def test_extended_runtime_profile_for_stream_and_multi_turn(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    captured_session: dict = {}

    class DummySession:
        active_target = None

        def complete(self, req):
            return ModelReply("stop")

        def complete_stream(self, req, *, on_delta=None, cancel_event=None):
            return ModelReply("stop")

    monkeypatch.setattr(
        "src.agent.service.create_llm_session",
        lambda *, clock=None, **kw: captured_session.update(kw) or DummySession(),
    )
    stream_chat_with_agent(
        "Hello",
        BOARD_A,
        retriever=FakeRetriever(BOARD_A),
        on_event=lambda _name, _payload: None,
    )
    assert captured_session["thinking_level"] == "medium"
    assert captured_session["budget_seconds"] == 55.0


def test_legacy_single_tool_stream_emits_tool_events_and_error_statuses() -> None:
    model = StreamingFakeModel(
        ModelReply(
            tool_calls=(ToolCall("c1", "search_board_documents", '{"query":"launch"}'),)
        ),
        ModelReply("Launch target date is 2026-12-30 [S1]."),
    )
    events: list[tuple[str, dict]] = []
    res = run(
        "When is launch?",
        RequestContext("req-legacy", BOARD_A),
        model=model,
        retriever=FakeRetriever(BOARD_A),
        on_event=lambda name, payload: events.append((name, payload)),
    )
    assert res.status == "answered"
    assert ("tool", {"tool": "search_board_documents", "status": "started"}) in events
    assert (
        "tool",
        {"tool": "search_board_documents", "status": "completed"},
    ) in events

    # Non-answered status like tool_required emits error instead of done.
    err_events: list[tuple[str, dict]] = []
    err_res = stream_chat_with_agent(
        "No tool",
        BOARD_A,
        model=StreamingFakeModel(
            ModelReply("Guessing without tool."),
            ModelReply("Still guessing without tool."),
        ),
        retriever=FakeRetriever(BOARD_A),
        on_event=lambda name, payload: err_events.append((name, payload)),
    )
    assert err_res.status == "tool_required"
    assert err_events[-1][0] == "error"
    assert err_events[-1][1]["status"] == "tool_required"
    assert all(name != "done" for name, _ in err_events)
