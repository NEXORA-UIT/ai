"""Tests for Task 6: tool wiring, embedder Condition, BYOK fallback, meta."""

from __future__ import annotations

import json
import threading
import time
from unittest.mock import MagicMock

from src.agent.github_provider import GitHubPullDiff, GitHubRepoSummary
from src.agent.models import (
    BoardListSummary,
    BoardPlaybook,
    BoardSummary,
    CardActivityResult,
    CardAttachmentContent,
    CardCommentsResult,
    CardDetail,
    CardGitActivityBrief,
    CardLabelItem,
    CardSearchResult,
    CardSummary,
)
from src.agent.runner import (
    Limits,
    ModelReply,
    RequestContext,
    _is_casual_greeting,
)
from src.agent.service import build_default_tool_registry, chat_with_agent

BOARD_ID = "11111111-1111-4111-8111-111111111111"
CARD_ID = "22222222-2222-4222-8222-222222222222"
ATTACH_ID = "33333333-3333-4333-8333-333333333333"
LABEL_ID = "44444444-4444-4444-8444-444444444444"


class _RichBoardProvider:
    def __init__(self) -> None:
        self.search_calls = 0

    def get_board_summary(self, board_id: str) -> BoardSummary:
        return BoardSummary(
            board_id=board_id,
            title="Sprint 1",
            total_cards=1,
            overdue_cards=0,
            status_counts={"TODO": 1},
            lists=(BoardListSummary("list-1", "Todo", "TODO", 1),),
        )

    def search_board_cards(
        self,
        board_id: str,
        *,
        query=None,
        status_group=None,
        priority=None,
        is_overdue=None,
        due_from=None,
        due_to=None,
        limit=20,
        offset=0,
    ) -> CardSearchResult:
        self.search_calls += 1
        return CardSearchResult(
            cards=(
                CardSummary(
                    CARD_ID,
                    "Existing card alpha",
                    "MEDIUM",
                    "TODO",
                    "Todo",
                    updated_at="2026-12-30T10:00:00.000Z",
                ),
            ),
            total_count=1,
            has_more=False,
        )

    def get_board_labels(self, board_id: str):
        return (CardLabelItem(LABEL_ID, "Bug", "#f00"),)

    def get_card_details(self, board_id: str, card_id: str) -> CardDetail:
        return CardDetail(
            board_id=board_id,
            id=card_id,
            card_key="CARD-001",
            title="Existing card alpha",
            description="Details",
            priority="MEDIUM",
            status_group="TODO",
            list_id="list-1",
            list_name="Todo",
            start_date=None,
            due_date=None,
            archived_at=None,
            updated_at="2026-12-30T10:00:00.000Z",
            is_overdue=False,
            git_activities=(
                CardGitActivityBrief(
                    "g-1",
                    "NEXORA-UIT/be",
                    "pull_request",
                    "5",
                    "Fix login",
                    "alice",
                    "main",
                    "open",
                    "https://github.com/NEXORA-UIT/be/pull/5",
                    "2026-12-01",
                ),
            ),
        )

    def get_card_comments(self, board_id: str, card_id: str, *, limit=30, offset=0):
        return CardCommentsResult(board_id, card_id, (), 0, False)

    def get_card_activity(self, board_id: str, card_id: str, *, limit=30, offset=0):
        return CardActivityResult(board_id, card_id, (), 0, False)

    def get_board_playbook(self, board_id: str):
        return BoardPlaybook(board_id, "KANBAN", "# Playbook")

    def read_card_attachment_bytes(
        self,
        board_id: str,
        card_id: str,
        attachment_id: str,
        *,
        max_bytes=5 * 1024 * 1024,
    ):
        return CardAttachmentContent("photo.png", "image/png", b"\x89PNG")


class _DiffGitHubProvider:
    def list_active_repos(self, board_id: str):
        return (GitHubRepoSummary("NEXORA-UIT/be", "main", "ACTIVE", True),)

    def get_repo_tree(self, board_id: str, repo: str, *, path: str = ""):
        raise NotImplementedError

    def read_repo_file(
        self, board_id: str, repo: str, path: str, *, start_line=None, end_line=None
    ):
        raise NotImplementedError

    def get_recent_activity(self, board_id: str, *, repo=None, limit=20):
        raise NotImplementedError

    def get_pull_diff(self, board_id: str, pull_number: int, *, repo=None):
        return GitHubPullDiff(
            board_id=board_id,
            repo=repo or "NEXORA-UIT/be",
            pull_number=pull_number,
            title="PR diff test",
            state="open",
            url=f"https://github.com/NEXORA-UIT/be/pull/{pull_number}",
            diff_text="@@ -1 +1 @@\n-old\n+new",
            truncated=False,
        )


def test_concurrent_propose_calls_wait_on_condition_and_reuse_vectors() -> None:
    started_first = threading.Event()
    release_first = threading.Event()
    embed_calls = 0
    embed_lock = threading.Lock()

    class _CoordinatingEmbedder:
        def embed_texts(self, texts):
            nonlocal embed_calls
            with embed_lock:
                embed_calls += 1
                call_num = embed_calls
            if call_num == 1:
                started_first.set()
                release_first.wait(timeout=3.0)
            return [
                [1.0, 0.0]
                if "alpha" in t.lower() or "clone" in t.lower()
                else [0.0, 1.0]
                for t in texts
            ]

    provider = _RichBoardProvider()
    registry = build_default_tool_registry(
        retriever=MagicMock(),
        board_provider=provider,
        user_role="PM",
        proposal_embedder=_CoordinatingEmbedder(),
    )
    ctx = RequestContext(request_id="req-1", board_id=BOARD_ID)
    lim = Limits(max_model_calls=12, max_tool_calls=10)

    results = []

    def run_proposal(title: str) -> None:
        args = json.dumps(
            {
                "actionType": "CREATE_CARD",
                "summary": f"Create {title}",
                "payload": {"title": title},
            }
        )
        results.append(registry.execute("propose_board_action", args, ctx, lim))

    t1 = threading.Thread(target=run_proposal, args=("Clone feature one",))
    t2 = threading.Thread(target=run_proposal, args=("Clone feature two",))
    t1.start()
    assert started_first.wait(timeout=2.0)
    t2.start()
    time.sleep(0.15)
    release_first.set()
    t1.join(timeout=3.0)
    t2.join(timeout=3.0)

    assert len(results) == 2
    assert all(res.proposed_actions for res in results)
    # Both proposals received duplicateWarning from semantic vectors (no dropped dedup).
    warnings = [
        res.proposed_actions[0].payload_json.get("duplicateWarning") for res in results
    ]
    assert all(isinstance(w, str) and "Possible duplicate" in w for w in warnings)


def test_byok_skips_lazy_embedder_when_gemini_key_unset(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(
        "src.agent.service._LazyProposalEmbedder.embed_texts",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError(
                "_LazyProposalEmbedder should not run without GEMINI_API_KEY"
            )
        ),
    )

    class _SimpleModel:
        def __init__(self) -> None:
            self.turn = 0

        def complete(self, messages, *, tools=None, tool=None, timeout_seconds=30.0):
            self.turn += 1
            if self.turn == 1:
                from src.agent.runner import ToolCall

                return ModelReply(
                    tool_calls=(
                        ToolCall(
                            "tc-1",
                            "propose_board_action",
                            json.dumps(
                                {
                                    "actionType": "CREATE_QUICK_NOTE",
                                    "summary": "Add note",
                                    "payload": {"content": "BYOK note works"},
                                }
                            ),
                        ),
                    )
                )
            return ModelReply(text="Proposed quick note.")

    provider = _RichBoardProvider()
    res = chat_with_agent(
        "Save a quick note: BYOK note works",
        BOARD_ID,
        model=_SimpleModel(),
        retriever=MagicMock(),
        board_provider=provider,
        user_role="PM",
    )
    assert res.status == "answered"
    assert len(res.proposed_actions) == 1
    assert res.proposed_actions[0].action_type == "CREATE_QUICK_NOTE"
    assert provider.search_calls == 0


def test_new_read_tools_wired_with_labels_attachment_guard_and_pr_diff() -> None:
    provider = _RichBoardProvider()
    gh = _DiffGitHubProvider()
    ctx = RequestContext(request_id="req-2", board_id=BOARD_ID)
    lim = Limits(max_model_calls=12, max_tool_calls=10)

    pm_reg = build_default_tool_registry(
        retriever=MagicMock(),
        board_provider=provider,
        github_provider=gh,
        github_repos=gh.list_active_repos(BOARD_ID),
        user_role="PM",
    )
    pm_summary = pm_reg.execute("get_board_summary", "{}", ctx, lim)
    assert LABEL_ID in pm_summary.content

    pm_detail = pm_reg.execute(
        "get_card_details", json.dumps({"card_id": CARD_ID}), ctx, lim
    )
    assert pm_detail.card_formatter is not None
    assert LABEL_ID in pm_detail.card_formatter(["[C1]"])
    assert pm_detail.evidence_cards[0].id == CARD_ID

    att_rejected = pm_reg.execute(
        "read_card_attachment",
        json.dumps({"card_id": CARD_ID, "attachment_id": ATTACH_ID}),
        ctx,
        lim,
    )
    assert "Unsupported attachment type" in att_rejected.content

    diff_res = pm_reg.execute(
        "github_get_pr_diff",
        json.dumps({"pull_number": 5}),
        ctx,
        lim,
    )
    assert diff_res.evidence_github[0].url == "https://github.com/NEXORA-UIT/be/pull/5"

    mem_reg = build_default_tool_registry(
        retriever=MagicMock(),
        board_provider=provider,
        user_role="MEMBER",
    )
    assert LABEL_ID not in mem_reg.execute("get_board_summary", "{}", ctx, lim).content


def test_meta_questions_are_not_short_circuited_as_casual_greetings() -> None:
    assert _is_casual_greeting("xin chào") is True
    assert _is_casual_greeting("hello!") is True
    assert _is_casual_greeting("hi, bạn vừa đề xuất gì?") is False
    assert (
        _is_casual_greeting("chào bạn, tóm tắt lại cuộc trò chuyện trước đó") is False
    )
    assert _is_casual_greeting("hello, what were my previous questions?") is False
    assert _is_casual_greeting("chào, câu hỏi trước của tôi là gì?") is False


def test_update_card_preserves_get_card_details_occ_version() -> None:
    from dataclasses import replace

    class _RaceBoardProvider(_RichBoardProvider):
        def __init__(self, search_updated_at: str | None) -> None:
            super().__init__()
            self._search_updated_at = search_updated_at

        def get_card_details(self, board_id: str, card_id: str) -> CardDetail:
            return replace(
                super().get_card_details(board_id, card_id),
                updated_at="2026-12-30T09:00:00.000Z",
            )

        def search_board_cards(self, board_id: str, **kwargs) -> CardSearchResult:
            self.search_calls += 1
            return CardSearchResult(
                cards=(
                    CardSummary(
                        CARD_ID,
                        "Existing card alpha",
                        "MEDIUM",
                        "TODO",
                        "Todo",
                        updated_at=self._search_updated_at,
                    ),
                ),
                total_count=1,
                has_more=False,
            )

    ctx = RequestContext(request_id="req-occ", board_id=BOARD_ID)
    lim = Limits(max_model_calls=12, max_tool_calls=10)
    for newer_or_none in ("2026-12-30T11:00:00.000Z", None):
        provider = _RaceBoardProvider(newer_or_none)
        reg = build_default_tool_registry(
            retriever=MagicMock(), board_provider=provider, user_role="PM"
        )
        detail_res = reg.execute(
            "get_card_details", json.dumps({"card_id": CARD_ID}), ctx, lim
        )
        assert detail_res.evidence_cards
        res = reg.execute(
            "propose_board_action",
            json.dumps(
                {
                    "actionType": "UPDATE_CARD",
                    "summary": "Replace labels",
                    "payload": {"cardId": CARD_ID, "labelIds": [LABEL_ID]},
                }
            ),
            ctx,
            lim,
        )
        assert res.proposed_actions
        assert res.proposed_actions[0].payload_json["expectedUpdatedAt"] == (
            "2026-12-30T09:00:00.000Z"
        )
        assert provider.search_calls == 0


def test_read_card_attachment_propagates_evidence_scope_error() -> None:
    import pytest

    from src.agent.tools import EvidenceScopeError

    class _ForeignAttachmentProvider(_RichBoardProvider):
        def read_card_attachment_bytes(self, *args, **kwargs):
            raise EvidenceScopeError("evidence_scope_error")

    reg = build_default_tool_registry(
        retriever=MagicMock(),
        board_provider=_ForeignAttachmentProvider(),
        user_role="PM",
    )
    ctx = RequestContext(request_id="req-scope", board_id=BOARD_ID)
    lim = Limits(max_model_calls=12, max_tool_calls=10)
    with pytest.raises(EvidenceScopeError):
        reg.execute(
            "read_card_attachment",
            json.dumps({"card_id": CARD_ID, "attachment_id": ATTACH_ID}),
            ctx,
            lim,
        )


def test_meta_question_with_history_answers_without_tool_required() -> None:
    from src.agent.runner import Message, _is_conversation_meta_question

    # Positive VN & EN meta-questions (including live Prompt 3 phrasing).
    for q in (
        "Tóm tắt lại 2 câu trả lời trước của bạn.",
        "Nhắc lại phản hồi vừa rồi giúp tôi",
        "Bạn vừa trả lời gì vậy?",
        "Tóm tắt lại những gì ở trên",
        "hello, what were my previous questions?",
        "Summarize your previous 2 answers",
        "Recap the last reply",
    ):
        assert _is_conversation_meta_question(q) is True, f"Expected meta: {q}"

    # Negative guards: board/card queries must NOT bypass tool_required.
    for q in (
        "Tóm tắt tiến độ Sprint 1",
        "Tóm tắt các card đang có",
        "Kiểm tra bug của lượt trước khi deploy",
        "Xem chi tiết card và câu trả lời trước khi đóng",
    ):
        assert _is_conversation_meta_question(q) is False, f"Expected non-meta: {q}"

    class _HistoryOnlyModel:
        def complete(self, messages, *, tools=None, tool=None, timeout_seconds=30.0):
            return ModelReply(text="You asked about Sprint 1 progress earlier.")

    reg = build_default_tool_registry(
        retriever=MagicMock(),
        board_provider=_RichBoardProvider(),
        user_role="PM",
    )
    for prompt in (
        "hello, what were my previous questions?",
        "Tóm tắt lại 2 câu trả lời trước của bạn.",
    ):
        res = chat_with_agent(
            prompt,
            BOARD_ID,
            model=_HistoryOnlyModel(),
            retriever=MagicMock(),
            tool_registry=reg,
            history=(Message("user", "What is Sprint 1 progress?"),),
            user_role="PM",
        )
        assert res.status == "answered"
        assert "Sprint 1" in (res.answer or "")


def test_standalone_comments_playbook_and_attachment_register_board_evidence() -> None:
    from src.agent.runner import ToolCall

    class _TextAttachmentProvider(_RichBoardProvider):
        def read_card_attachment_bytes(
            self,
            board_id: str,
            card_id: str,
            attachment_id: str,
            *,
            max_bytes=5 * 1024 * 1024,
            allowed_extensions=None,
        ):
            return CardAttachmentContent("notes.txt", "text/plain", b"Spec notes body")

    class _OneShotToolModel:
        def __init__(self, tool_name: str, tool_args: dict, final_text: str) -> None:
            self.tool_name = tool_name
            self.tool_args = tool_args
            self.final_text = final_text
            self.turn = 0

        def complete(self, messages, *, tools=None, tool=None, timeout_seconds=30.0):
            self.turn += 1
            if self.turn == 1:
                return ModelReply(
                    tool_calls=(
                        ToolCall("tc-1", self.tool_name, json.dumps(self.tool_args)),
                    )
                )
            return ModelReply(text=self.final_text)

    provider = _TextAttachmentProvider()
    reg = build_default_tool_registry(
        retriever=MagicMock(), board_provider=provider, user_role="PM"
    )

    # 1. Standalone get_card_comments_and_activity registers [C1].
    res_comments = chat_with_agent(
        f"Read comments on {CARD_ID}",
        BOARD_ID,
        model=_OneShotToolModel(
            "get_card_comments_and_activity",
            {"card_id": CARD_ID},
            "Checked card discussion [C1].",
        ),
        retriever=MagicMock(),
        tool_registry=reg,
        user_role="PM",
    )
    assert res_comments.status == "answered"
    assert [r.label for r in res_comments.referenced_cards] == ["[C1]"]
    assert res_comments.referenced_cards[0].card_id == CARD_ID

    # Fabricated [C2] after standalone comments tool must be rejected.
    res_bad_card = chat_with_agent(
        f"Read comments on {CARD_ID}",
        BOARD_ID,
        model=_OneShotToolModel(
            "get_card_comments_and_activity",
            {"card_id": CARD_ID},
            "Wrong label [C2].",
        ),
        retriever=MagicMock(),
        tool_registry=reg,
        user_role="PM",
    )
    assert res_bad_card.status == "invalid_citation"

    # 2. Standalone read_card_attachment registers [C1].
    res_att = chat_with_agent(
        f"Read attachment {ATTACH_ID} on {CARD_ID}",
        BOARD_ID,
        model=_OneShotToolModel(
            "read_card_attachment",
            {"card_id": CARD_ID, "attachment_id": ATTACH_ID},
            "Summary from attachment [C1].",
        ),
        retriever=MagicMock(),
        tool_registry=reg,
        user_role="PM",
    )
    assert res_att.status == "answered"
    assert [r.label for r in res_att.referenced_cards] == ["[C1]"]
    assert res_att.referenced_cards[0].card_id == CARD_ID

    # 3. Standalone get_board_playbook registers [B1] without fake doc citations.
    res_pb = chat_with_agent(
        "Read the board playbook",
        BOARD_ID,
        model=_OneShotToolModel(
            "get_board_playbook",
            {},
            "Follow Scrum guidelines [B1].",
        ),
        retriever=MagicMock(),
        tool_registry=reg,
        user_role="PM",
    )
    assert res_pb.status == "answered"
    assert res_pb.citations == ()
    assert [r.label for r in res_pb.board_references] == ["[B1]"]
    assert res_pb.board_references[0].board_id == BOARD_ID
    assert res_pb.board_references[0].key == "playbook"

    res_bad_pb = chat_with_agent(
        "Read the board playbook",
        BOARD_ID,
        model=_OneShotToolModel(
            "get_board_playbook",
            {},
            "Fabricated playbook label [B2].",
        ),
        retriever=MagicMock(),
        tool_registry=reg,
        user_role="PM",
    )
    assert res_bad_pb.status == "invalid_citation"


def test_comments_activity_does_not_register_evidence_when_both_calls_fail() -> None:
    class _FailingCommentsActivity(_RichBoardProvider):
        def get_card_comments(self, board_id, card_id, *, limit=30, offset=0):
            raise RuntimeError("boom")

        def get_card_activity(self, board_id, card_id, *, limit=30, offset=0):
            raise RuntimeError("boom")

    reg = build_default_tool_registry(
        retriever=MagicMock(),
        board_provider=_FailingCommentsActivity(),
        user_role="PM",
    )
    ctx = RequestContext(request_id="req-fail", board_id=BOARD_ID)
    lim = Limits(max_model_calls=12, max_tool_calls=10)
    out = reg.execute(
        "get_card_comments_and_activity", json.dumps({"card_id": CARD_ID}), ctx, lim
    )
    assert out.evidence_cards == ()


def test_attachment_placeholder_title_upgrades_when_real_card_arrives() -> None:
    from src.agent.runner import ToolCall

    class _FlakyDetailsProvider(_RichBoardProvider):
        def __init__(self) -> None:
            super().__init__()
            self.fail_details = True

        def get_card_details(self, board_id: str, card_id: str) -> CardDetail:
            if self.fail_details:
                self.fail_details = False
                raise RuntimeError("transient timeout")
            return super().get_card_details(board_id, card_id)

        def read_card_attachment_bytes(
            self,
            board_id: str,
            card_id: str,
            attachment_id: str,
            *,
            max_bytes=5 * 1024 * 1024,
            allowed_extensions=None,
        ):
            return CardAttachmentContent("notes.txt", "text/plain", b"Spec notes body")

    class _SequentialToolModel:
        def __init__(self, followup_tool: str, followup_args: dict) -> None:
            self.followup_tool = followup_tool
            self.followup_args = followup_args
            self.turn = 0

        def complete(self, messages, *, tools=None, tool=None, timeout_seconds=30.0):
            self.turn += 1
            if self.turn == 1:
                return ModelReply(
                    tool_calls=(
                        ToolCall(
                            "tc-att",
                            "read_card_attachment",
                            json.dumps(
                                {"card_id": CARD_ID, "attachment_id": ATTACH_ID}
                            ),
                        ),
                    )
                )
            if self.turn == 2:
                return ModelReply(
                    tool_calls=(
                        ToolCall(
                            "tc-real",
                            self.followup_tool,
                            json.dumps(self.followup_args),
                        ),
                    )
                )
            return ModelReply(text="Reviewed attachment and card [C1].")

    for followup_tool, followup_args in (
        ("get_card_details", {"card_id": CARD_ID}),
        ("search_board_cards", {"query": "alpha"}),
    ):
        reg = build_default_tool_registry(
            retriever=MagicMock(),
            board_provider=_FlakyDetailsProvider(),
            user_role="PM",
        )
        res = chat_with_agent(
            f"Read attachment {ATTACH_ID} and verify card {CARD_ID}",
            BOARD_ID,
            model=_SequentialToolModel(followup_tool, followup_args),
            retriever=MagicMock(),
            tool_registry=reg,
            user_role="PM",
        )
        assert res.status == "answered"
        assert len(res.referenced_cards) == 1
        assert res.referenced_cards[0].label == "[C1]"
        assert res.referenced_cards[0].card_id == CARD_ID
        assert res.referenced_cards[0].title == "Existing card alpha"
