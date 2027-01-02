"""Integration tests for role gating, lazy cache, fail-closed, and runner wiring."""

from __future__ import annotations

import json

import pytest

from src.agent.board_context_provider import (
    BoardContextToolError,
    MembersWorkloadResult,
    MemberWorkloadItem,
    QuickNotesResult,
)
from src.agent.models import (
    BoardListSummary,
    BoardSummary,
    CardSearchResult,
    CardSummary,
)
from src.agent.proposal_tools import MAX_PROPOSALS_PER_TURN, PROPOSAL_TOOL_NAME
from src.agent.runner import Limits, ModelReply, ToolCall
from src.agent.service import chat_with_agent, serialize_run_result_payload
from src.agent.tools import EvidenceScopeError

BOARD_ID = "11111111-1111-4111-8111-111111111111"


class EmptyRetriever:
    def search(self, query: str, *, board_id: str, top_k: int):
        return ()


class FakeBoardProvider:
    def __init__(
        self,
        *,
        summary_error: Exception | None = None,
        cards_error: Exception | None = None,
        cards: tuple[CardSummary, ...] = (),
    ) -> None:
        self.summary_calls = 0
        self.card_calls = 0
        self._summary_error = summary_error
        self._cards_error = cards_error
        self._cards = cards

    def get_board_summary(self, board_id: str) -> BoardSummary:
        self.summary_calls += 1
        if self._summary_error is not None:
            raise self._summary_error
        return BoardSummary(
            board_id=board_id,
            title="Launch Board",
            total_cards=len(self._cards),
            overdue_cards=0,
            status_counts={"TODO": len(self._cards)},
            lists=(BoardListSummary("list-todo", "To Do", "TODO", len(self._cards)),),
        )

    def search_board_cards(self, board_id: str, **kwargs) -> CardSearchResult:
        self.card_calls += 1
        if self._cards_error is not None:
            raise self._cards_error
        return CardSearchResult(self._cards, len(self._cards), False)


class FakeContextProvider:
    def __init__(self, *, workload_error: Exception | None = None) -> None:
        self.workload_calls = 0
        self._workload_error = workload_error

    def get_quick_notes(self, board_id: str, *, query=None, limit=20):
        return QuickNotesResult(board_id=board_id, items=(), total_count=0)

    def get_members_workload(self, board_id: str) -> MembersWorkloadResult:
        self.workload_calls += 1
        if self._workload_error is not None:
            raise self._workload_error
        return MembersWorkloadResult(
            board_id=board_id,
            members=(
                MemberWorkloadItem(
                    user_id="u-mkt",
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


class ScriptedModel:
    def __init__(self, *replies: ModelReply) -> None:
        self._replies = list(replies)
        self.tool_names: list[list[str]] = []
        self.tool_outputs: list[str] = []

    def complete(self, messages, *, tools=None, tool=None):
        self.tool_names.append([str(t["name"]) for t in (tools or ())])
        if messages and messages[-1].role == "tool":
            self.tool_outputs.append(messages[-1].content)
        return self._replies.pop(0)


@pytest.mark.parametrize("role", [None, "MEMBER"])
def test_member_and_none_cannot_see_or_call_proposal_tool(role) -> None:
    model = ScriptedModel(
        ModelReply(
            tool_calls=(
                ToolCall(
                    "c1",
                    PROPOSAL_TOOL_NAME,
                    json.dumps(
                        {
                            "actionType": "CREATE_CARD",
                            "summary": "Unauthorized",
                            "payload": {"title": "Injected card"},
                        }
                    ),
                ),
            )
        ),
        ModelReply(
            tool_calls=(
                ToolCall(
                    "c2",
                    PROPOSAL_TOOL_NAME,
                    json.dumps(
                        {
                            "actionType": "CREATE_CARD",
                            "summary": "Unauthorized retry",
                            "payload": {"title": "Injected card"},
                        }
                    ),
                ),
            )
        ),
    )
    res = chat_with_agent(
        "Create a card",
        BOARD_ID,
        model=model,
        retriever=EmptyRetriever(),
        board_provider=FakeBoardProvider(),
        board_context_provider=FakeContextProvider(),
        user_role=role,
    )
    assert PROPOSAL_TOOL_NAME not in model.tool_names[0]
    assert res.status == "invalid_tool"
    assert res.proposed_actions == ()


def test_pm_lazy_fetches_context_and_prevents_duplicate_in_same_turn() -> None:
    existing = (
        CardSummary(
            id="card-existing",
            title="Existing task",
            priority="MEDIUM",
            status_group="TODO",
            list_name="To Do",
            card_key="NX-1",
            list_id="list-todo",
            updated_at="2026-12-19T04:00:00Z",
        ),
    )
    board = FakeBoardProvider(cards=existing)
    ctx = FakeContextProvider()
    model = ScriptedModel(
        ModelReply(
            tool_calls=(
                ToolCall(
                    "c1",
                    PROPOSAL_TOOL_NAME,
                    json.dumps(
                        {
                            "actionType": "CREATE_CARD",
                            "summary": "Create launch card",
                            "payload": {
                                "title": "Draft launch announcement",
                                "listId": "list-todo",
                                "suggestedAssigneeIds": ["u-mkt"],
                                "requiredSpecialty": "Marketing",
                            },
                        }
                    ),
                ),
            )
        ),
        ModelReply(
            tool_calls=(
                ToolCall(
                    "c2",
                    PROPOSAL_TOOL_NAME,
                    json.dumps(
                        {
                            "actionType": "CREATE_CARD",
                            "summary": "Repeat same card",
                            "payload": {"title": "draft launch announcement!"},
                        }
                    ),
                ),
            )
        ),
        ModelReply("I proposed creating Draft launch announcement for An."),
    )

    res = chat_with_agent(
        "Create launch announcement card for An",
        BOARD_ID,
        model=model,
        retriever=EmptyRetriever(),
        board_provider=board,
        board_context_provider=ctx,
        user_role="PM",
    )
    assert res.status == "answered"
    assert PROPOSAL_TOOL_NAME in model.tool_names[0]
    assert board.summary_calls == 1
    assert board.card_calls == 1
    assert ctx.workload_calls == 1
    assert len(res.proposed_actions) == 1
    assert res.proposed_actions[0].client_proposal_id == "prop-1"
    assert '"error": "duplicate_card"' in model.tool_outputs[-1]

    serialized = serialize_run_result_payload(
        res, board_id=BOARD_ID, question="q", is_persisted=False
    )
    assert serialized["is_persisted"] is False
    assert serialized["proposed_actions"][0]["actionType"] == "CREATE_CARD"


def test_fail_closed_lazy_fetch_and_unassigned_allowed_without_members() -> None:
    # Unassigned proposal succeeds even when members-workload endpoint is down.
    board = FakeBoardProvider()
    ctx_down = FakeContextProvider(
        workload_error=BoardContextToolError("timeout", "timed out")
    )
    model_unassigned = ScriptedModel(
        ModelReply(
            tool_calls=(
                ToolCall(
                    "c1",
                    PROPOSAL_TOOL_NAME,
                    json.dumps(
                        {
                            "actionType": "CREATE_CARD",
                            "summary": "Unassigned card",
                            "payload": {"title": "Unassigned marketing task"},
                        }
                    ),
                ),
            )
        ),
        ModelReply("Proposed unassigned task."),
    )
    res_ok = chat_with_agent(
        "Create unassigned task",
        BOARD_ID,
        model=model_unassigned,
        retriever=EmptyRetriever(),
        board_provider=board,
        board_context_provider=ctx_down,
        user_role="OWNER",
    )
    assert res_ok.status == "answered"
    assert len(res_ok.proposed_actions) == 1
    assert ctx_down.workload_calls == 0

    # Assigned proposal fails closed when members endpoint is down.
    model_assigned = ScriptedModel(
        ModelReply(
            tool_calls=(
                ToolCall(
                    "c1",
                    PROPOSAL_TOOL_NAME,
                    json.dumps(
                        {
                            "actionType": "CREATE_CARD",
                            "summary": "Assigned card",
                            "payload": {
                                "title": "Assigned task",
                                "suggestedAssigneeIds": ["u-mkt"],
                            },
                        }
                    ),
                ),
            )
        ),
        ModelReply("Could not verify workload."),
    )
    res_fail = chat_with_agent(
        "Create assigned task",
        BOARD_ID,
        model=model_assigned,
        retriever=EmptyRetriever(),
        board_provider=board,
        board_context_provider=ctx_down,
        user_role="OWNER",
    )
    assert res_fail.proposed_actions == ()
    assert '"error": "context_unavailable"' in model_assigned.tool_outputs[0]

    # Wrong board scope during lazy fetch aborts turn with evidence_scope_error.
    board_scope = FakeBoardProvider(cards_error=EvidenceScopeError("mismatch"))
    model_scope = ScriptedModel(
        ModelReply(
            tool_calls=(
                ToolCall(
                    "c1",
                    PROPOSAL_TOOL_NAME,
                    json.dumps(
                        {
                            "actionType": "CREATE_CARD",
                            "summary": "Card",
                            "payload": {"title": "Scope test"},
                        }
                    ),
                ),
            )
        )
    )
    res_scope = chat_with_agent(
        "Create card",
        BOARD_ID,
        model=model_scope,
        retriever=EmptyRetriever(),
        board_provider=board_scope,
        board_context_provider=FakeContextProvider(),
        user_role="PM",
    )
    assert res_scope.status == "evidence_scope_error"


def test_proposal_limit_and_extended_runtime_profile(monkeypatch) -> None:
    replies = [
        ModelReply(
            tool_calls=(
                ToolCall(
                    f"c{i}",
                    PROPOSAL_TOOL_NAME,
                    json.dumps(
                        {
                            "actionType": "CREATE_CARD",
                            "summary": f"Card {i}",
                            "payload": {"title": f"Unique card alpha {i}"},
                        }
                    ),
                ),
            )
        )
        for i in range(1, MAX_PROPOSALS_PER_TURN + 2)
    ]
    replies.append(ModelReply("Done proposing."))
    model = ScriptedModel(*replies)
    captured_limits: list[Limits] = []
    from src.agent import service as agent_service

    orig_run = agent_service.run

    def spy_run(*args, **kwargs):
        captured_limits.append(kwargs["limits"])
        return orig_run(*args, **kwargs)

    monkeypatch.setattr("src.agent.service.run", spy_run)
    res = chat_with_agent(
        "Create many cards",
        BOARD_ID,
        model=model,
        retriever=EmptyRetriever(),
        board_provider=FakeBoardProvider(),
        board_context_provider=FakeContextProvider(),
        user_role="OWNER",
    )
    assert res.status == "answered"
    assert len(res.proposed_actions) == MAX_PROPOSALS_PER_TURN
    assert '"error": "proposal_limit_reached"' in model.tool_outputs[-1]
    lim = captured_limits[0]
    assert (lim.max_model_calls, lim.max_tool_calls, lim.max_seconds) == (12, 10, 60.0)
    assert lim.max_context_chars == 24_000

    captured_session: dict = {}

    class DummySession:
        active_target = None

        def complete(self, req):
            return ModelReply("stop")

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(
        "src.agent.service.create_llm_session",
        lambda *, clock=None, **kw: captured_session.update(kw) or DummySession(),
    )
    chat_with_agent(
        "Plan tasks",
        BOARD_ID,
        retriever=EmptyRetriever(),
        board_provider=FakeBoardProvider(),
        board_context_provider=FakeContextProvider(),
        user_role="PM",
    )
    assert captured_session["thinking_level"] == "medium"
    assert captured_session["budget_seconds"] == 55.0


def test_draft_proposal_id_cannot_be_targeted_by_move_card_in_same_turn() -> None:
    model = ScriptedModel(
        ModelReply(
            tool_calls=(
                ToolCall(
                    "c1",
                    PROPOSAL_TOOL_NAME,
                    json.dumps(
                        {
                            "actionType": "CREATE_CARD",
                            "summary": "Create draft",
                            "payload": {"title": "Unpersisted draft card"},
                        }
                    ),
                ),
            )
        ),
        ModelReply(
            tool_calls=(
                ToolCall(
                    "c2",
                    PROPOSAL_TOOL_NAME,
                    json.dumps(
                        {
                            "actionType": "MOVE_CARD",
                            "summary": "Illegal move on draft",
                            "payload": {
                                "cardId": "prop-1",
                                "targetListId": "list-todo",
                            },
                        }
                    ),
                ),
            )
        ),
        ModelReply("Only the creation proposal succeeded."),
    )
    res = chat_with_agent(
        "Create then move draft",
        BOARD_ID,
        model=model,
        retriever=EmptyRetriever(),
        board_provider=FakeBoardProvider(),
        board_context_provider=FakeContextProvider(),
        user_role="PM",
    )
    assert res.status == "answered"
    assert len(res.proposed_actions) == 1
    assert res.proposed_actions[0].action_type == "CREATE_CARD"
    assert '"error": "card_not_in_board"' in model.tool_outputs[-1]
