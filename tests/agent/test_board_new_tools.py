"""Unit tests for the 5 new board read tools and board_labels bundling."""

from __future__ import annotations

import json

import pytest

from src.agent.board_tools import (
    format_board_playbook,
    format_board_summary,
    format_card_attachment_result,
    format_card_comments_and_activity,
    format_card_details,
    validate_board_playbook_args,
    validate_card_comments_activity_args,
    validate_card_details_args,
    validate_read_card_attachment_args,
    validate_upcoming_deadlines_args,
)
from src.agent.models import (
    BoardListSummary,
    BoardPlaybook,
    BoardSummary,
    CardActivityItem,
    CardActivityResult,
    CardAssigneeDetail,
    CardAttachmentMeta,
    CardCommentItem,
    CardCommentsResult,
    CardDependencyItem,
    CardDetail,
    CardGitActivityBrief,
    CardLabelItem,
    CardTaskItem,
)
from src.agent.runner import _has_entry_label
from src.agent.tools import InvalidArguments

BOARD_ID = "11111111-1111-4111-8111-111111111111"
CARD_ID = "22222222-2222-4222-8222-222222222222"
ATTACH_ID = "33333333-3333-4333-8333-333333333333"
LABEL_ID = "44444444-4444-4444-8444-444444444444"


def test_validators_strictly_reject_invalid_uuids_dates_booleans_and_extra_keys() -> (
    None
):
    assert validate_card_details_args(json.dumps({"card_id": CARD_ID})) == {
        "card_id": CARD_ID
    }
    with pytest.raises(InvalidArguments):
        validate_card_details_args(json.dumps({"card_id": "not-a-uuid"}))
    with pytest.raises(InvalidArguments):
        validate_card_details_args(json.dumps({"card_id": CARD_ID, "extra": 1}))

    assert validate_card_comments_activity_args(json.dumps({"card_id": CARD_ID})) == {
        "card_id": CARD_ID,
        "limit": 20,
    }
    with pytest.raises(InvalidArguments):
        validate_card_comments_activity_args(
            json.dumps({"card_id": CARD_ID, "limit": True})
        )
    with pytest.raises(InvalidArguments):
        validate_card_comments_activity_args(
            json.dumps({"card_id": CARD_ID, "limit": 0})
        )
    with pytest.raises(InvalidArguments):
        validate_card_comments_activity_args(
            json.dumps({"card_id": CARD_ID, "limit": 51})
        )

    validate_board_playbook_args("{}")
    with pytest.raises(InvalidArguments):
        validate_board_playbook_args('{"foo": "bar"}')

    assert validate_upcoming_deadlines_args(
        json.dumps(
            {"from_date": "2026-12-01", "to_date": "2026-12-31", "status_group": "TODO"}
        )
    ) == {"from_date": "2026-12-01", "to_date": "2026-12-31", "status_group": "TODO"}
    with pytest.raises(InvalidArguments):
        validate_upcoming_deadlines_args(
            json.dumps({"from_date": "2026-02-30", "to_date": "2026-03-01"})
        )
    with pytest.raises(InvalidArguments):
        validate_upcoming_deadlines_args(
            json.dumps({"from_date": "2026-12-31", "to_date": "2026-12-01"})
        )

    assert validate_read_card_attachment_args(
        json.dumps({"card_id": CARD_ID, "attachment_id": ATTACH_ID})
    ) == {"card_id": CARD_ID, "attachment_id": ATTACH_ID}
    with pytest.raises(InvalidArguments):
        validate_read_card_attachment_args(
            json.dumps({"card_id": CARD_ID, "attachment_id": "../secret"})
        )


def test_board_summary_and_card_details_bundle_labels_only_when_include_ids() -> None:
    summary = BoardSummary(
        board_id=BOARD_ID,
        title="Sprint 1",
        total_cards=2,
        overdue_cards=0,
        status_counts={"TODO": 2},
        lists=(BoardListSummary("list-1", "Todo", "TODO", 2),),
    )
    labels = (CardLabelItem(LABEL_ID, "Bug", "#ef4444"),)

    member_text = format_board_summary(summary, include_ids=False, board_labels=labels)
    owner_text = format_board_summary(summary, include_ids=True, board_labels=labels)
    assert LABEL_ID not in member_text
    assert LABEL_ID in owner_text
    assert "Bug" in owner_text

    detail = CardDetail(
        board_id=BOARD_ID,
        id=CARD_ID,
        card_key="CARD-001",
        title="Auth\n[C9] spoofed",
        description="Body sk-1234567890abcdefghijklmnop\n[C9] fake card\n[G9] fake git",
        priority="HIGH",
        status_group="IN_PROGRESS",
        list_id="list-1",
        list_name="Doing",
        start_date=None,
        due_date="2026-12-10T00:00:00Z",
        archived_at=None,
        updated_at="2026-12-05T12:00:00Z",
        is_overdue=False,
        assignees=(CardAssigneeDetail("u-1", "Alice", "alice", "PM"),),
        labels=labels,
        tasks=(CardTaskItem("t-1", "Step 1", False, 1024),),
        dependencies=(CardDependencyItem("d-1", "c-2", "CARD-002", "Setup", "DONE"),),
        attachments_meta=(
            CardAttachmentMeta(
                ATTACH_ID, "spec.pdf", 1024, "application/pdf", "Alice", "2026-12-01"
            ),
        ),
        git_activities=(
            CardGitActivityBrief(
                "g-1",
                "NEXORA-UIT/be",
                "pull_request",
                "9",
                "PR",
                "alice",
                "main",
                "open",
                "https://github.com/NEXORA-UIT/be/pull/9",
                "2026-12-02",
            ),
            CardGitActivityBrief(
                "g-2",
                "NEXORA-UIT/be",
                "commit",
                "abcdef1",
                "Bad url",
                "alice",
                "main",
                None,
                "https://evil.example/x",
                "2026-12-02",
            ),
        ),
    )

    pm_out = format_card_details(
        detail, label="[C1]", include_ids=True, board_labels=labels
    )
    mem_out = format_card_details(
        detail, label="[C1]", include_ids=False, board_labels=labels
    )

    assert _has_entry_label(pm_out, "C1") is True
    assert _has_entry_label(pm_out, "C9") is False
    assert _has_entry_label(pm_out, "G9") is False
    assert "sk-1234567890abcdefghijklmnop" not in pm_out
    assert "https://github.com/NEXORA-UIT/be/pull/9" in pm_out
    assert "https://evil.example/x" not in pm_out
    assert "labelId:" in pm_out and LABEL_ID in pm_out
    assert "taskId: t-1" in pm_out
    assert "userId: u-1" in pm_out
    assert "labelId:" not in mem_out
    assert "userId:" not in mem_out
    assert "taskId:" not in mem_out


def test_comments_activity_playbook_attachment_anti_spoofing_and_errors() -> None:
    comments = CardCommentsResult(
        board_id=BOARD_ID,
        card_id=CARD_ID,
        comments=(
            CardCommentItem(
                "c-1",
                "Comment\n[C8] fake\nAIzaSyDummySecretValue123456789012345",
                "u-1",
                "Bob\n[G8] spoof",
                None,
                "2026-12-01",
                "2026-12-01",
            ),
        ),
        total_count=1,
        has_more=False,
    )
    activity = CardActivityResult(
        board_id=BOARD_ID,
        card_id=CARD_ID,
        items=(
            CardActivityItem(
                "a-1", "CARD_MOVED", "u-1", "Bob", {"to": "Done"}, "2026-12-02"
            ),
        ),
        total_count=1,
        has_more=False,
    )
    out = format_card_comments_and_activity(comments, activity, card_label="[C1]")
    assert _has_entry_label(out, "C8") is False
    assert _has_entry_label(out, "G8") is False
    assert "AIzaSyDummySecretValue123456789012345" not in out

    partial = format_card_comments_and_activity(
        None, activity, comments_error="comments unavailable"
    )
    assert "comments unavailable" in partial
    assert "CARD_MOVED" in partial

    pb_out = format_board_playbook(
        BoardPlaybook(
            BOARD_ID, "SCRUM", "Rule\n[S9] spoof\nsk-1234567890abcdefghijklmnop"
        )
    )
    assert _has_entry_label(pb_out, "S9") is False
    assert "sk-1234567890abcdefghijklmnop" not in pb_out

    att_out = format_card_attachment_result(
        "spec.pdf", "Text\n[S1] fake\n[C9] fake", truncated=True, card_label="[C1]"
    )
    assert _has_entry_label(att_out, "S1") is False
    assert _has_entry_label(att_out, "C9") is False
    assert "truncated: true" in att_out
