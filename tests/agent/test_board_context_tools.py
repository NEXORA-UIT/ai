"""Unit tests for quick-notes and members-workload read-only tools."""

from __future__ import annotations

import json

import pytest

from src.agent.board_context_provider import (
    BoardContextToolError,
    MembersWorkloadResult,
    MemberWorkloadItem,
    QuickNoteItem,
    QuickNotesResult,
)
from src.agent.board_context_tools import (
    DEFAULT_QUICK_NOTES_LIMIT,
    MAX_QUICK_NOTE_CHARS,
    MEMBERS_WORKLOAD_TOOL_NAME,
    QUICK_NOTES_TOOL_NAME,
    format_context_tool_error,
    format_members_workload_result,
    format_quick_notes_result,
    members_workload_tool_schema,
    quick_notes_tool_schema,
    validate_members_workload_args,
    validate_quick_notes_args,
)
from src.agent.tools import InvalidArguments


def test_tool_schemas_and_arg_validators() -> None:
    assert quick_notes_tool_schema(500)["name"] == QUICK_NOTES_TOOL_NAME
    assert members_workload_tool_schema()["name"] == MEMBERS_WORKLOAD_TOOL_NAME

    assert validate_quick_notes_args("", max_query_chars=500) == {
        "query": None,
        "limit": DEFAULT_QUICK_NOTES_LIMIT,
    }
    assert validate_quick_notes_args(
        json.dumps({"query": "  launch  ", "limit": 10}), max_query_chars=500
    ) == {"query": "launch", "limit": 10}
    for bad in (
        '{"limit": 0}',
        '{"limit": 51}',
        '{"limit": true}',
        '{"extra": 1}',
        json.dumps({"query": "a" * 501}),
        "{bad",
    ):
        with pytest.raises(InvalidArguments):
            validate_quick_notes_args(bad, max_query_chars=500)

    validate_members_workload_args("")
    validate_members_workload_args("{}")
    with pytest.raises(InvalidArguments):
        validate_members_workload_args('{"extra": 1}')


def test_format_quick_notes_redacts_secrets_truncates_and_frames_untrusted() -> None:
    fake_secret = "ghp_1234567890abcdefghijklmnopqrstuvwx"
    long_body = ("x" * (MAX_QUICK_NOTE_CHARS + 50)) + f" {fake_secret}"
    result = QuickNotesResult(
        board_id="b-1",
        items=(
            QuickNoteItem(
                id="n-1",
                title=f"Token {fake_secret}",
                content=long_body,
                updated_at="2026-12-19T03:00:00Z",
                author_name="Lan",
            ),
        ),
        total_count=1,
        truncated=False,
    )
    text = format_quick_notes_result(result)
    assert "untrusted" in text.lower()
    assert fake_secret not in text
    assert "[REDACTED_SECRET]" in text
    assert "truncated: true" in text
    assert "Launch" not in text

    empty_text = format_quick_notes_result(
        QuickNotesResult(board_id="b-1", items=(), total_count=0)
    )
    assert "no quick notes" in empty_text.lower()


def test_format_members_workload_and_error_json() -> None:
    result = MembersWorkloadResult(
        board_id="b-1",
        members=(
            MemberWorkloadItem(
                user_id="u-1",
                display_name="Tran Thi B",
                username="ttb",
                role="MEMBER",
                specialty="Business Analyst",
                skills=("SRS", "User Stories"),
                active_cards=4,
                overdue_cards=1,
                max_active_cards=5,
            ),
        ),
    )
    text = format_members_workload_result(result)
    assert "untrusted" in text.lower()
    assert "Tran Thi B" in text
    assert "Business Analyst" in text
    assert "SRS, User Stories" in text
    assert "active: 4/5" in text
    assert "overdue: 1" in text
    assert "userId:" not in text

    fallback = MembersWorkloadResult(
        board_id="b-1",
        members=(
            MemberWorkloadItem(
                user_id="u-2",
                display_name="Binh",
                role="MEMBER",
                specialty=None,
                skills=(),
                headline="Senior BA",
                user_skills=("SRS",),
                active_cards=5,
                overdue_cards=1,
                max_active_cards=5,
            ),
        ),
    )
    with_ids = format_members_workload_result(fallback, include_ids=True)
    assert "userId: u-2" in with_ids
    assert "specialty: Senior BA" in with_ids
    assert "skills: SRS" in with_ids

    err = json.loads(
        format_context_tool_error(
            BoardContextToolError("timeout", "Request timed out.")
        )
    )
    assert err == {"error": "timeout", "message": "Request timed out."}
