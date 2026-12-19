"""Unit tests for 7-action HITL proposal schemas, specialty, and duplicate checks."""

from __future__ import annotations

import json

import pytest

from src.agent.board_context_provider import MemberWorkloadItem
from src.agent.models import BoardListSummary, CardSummary
from src.agent.proposal_tools import (
    DEFAULT_MAX_ACTIVE_CARDS,
    MAX_BATCH_ITEMS,
    PROPOSAL_TOOL_NAME,
    ProposalValidationError,
    build_proposed_action,
    build_target_snapshot,
    find_duplicate_card,
    format_proposal_error,
    format_proposed_action_ack,
    normalize_title_tokens,
    proposal_tool_schema,
    validate_and_enrich_assignees,
)

LIST_TODO = BoardListSummary("list-todo", "To Do", "TODO", 2)
LIST_DONE = BoardListSummary("list-done", "Done", "DONE", 1)
BOARD_LISTS = (LIST_TODO, LIST_DONE)

CARD_1 = CardSummary(
    id="card-1",
    title="Finalize Q4 landing page copy",
    priority="HIGH",
    status_group="TODO",
    list_name="To Do",
    due_date="2026-12-28T00:00:00Z",
    card_key="NX-1",
    list_id="list-todo",
    updated_at="2026-12-19T04:00:00Z",
)
CARD_2 = CardSummary(
    id="card-2",
    title="Prepare SRS stakeholder review",
    priority="MEDIUM",
    status_group="IN_PROGRESS",
    list_name="In Progress",
    card_key="NX-2",
    list_id="list-todo",
    updated_at="2026-12-19T05:00:00Z",
)
EXISTING_CARDS = (CARD_1, CARD_2)

MEMBER_MKT_OK = MemberWorkloadItem(
    user_id="u-mkt",
    display_name="An",
    role="MEMBER",
    specialty="Marketing Lead",
    skills=("SEO", "Content Strategy"),
    active_cards=2,
    overdue_cards=0,
    max_active_cards=5,
)
MEMBER_BA_FALLBACK = MemberWorkloadItem(
    user_id="u-ba",
    display_name="Binh",
    role="MEMBER",
    specialty=None,
    skills=(),
    headline="Senior Business Analyst",
    user_skills=("SRS", "Requirements"),
    active_cards=1,
    overdue_cards=0,
    max_active_cards=None,
)
MEMBER_FULL = MemberWorkloadItem(
    user_id="u-full",
    display_name="Chi",
    role="MEMBER",
    specialty="Backend Engineer",
    skills=("Python", "FastAPI"),
    active_cards=5,
    overdue_cards=1,
    max_active_cards=5,
)
MEMBERS = (MEMBER_MKT_OK, MEMBER_BA_FALLBACK, MEMBER_FULL)


def test_schema_and_duplicate_normalization() -> None:
    schema = proposal_tool_schema()
    assert schema["name"] == PROPOSAL_TOOL_NAME
    text, tokens = normalize_title_tokens("  Finalize, Q4 landing-page copy! ")
    assert text == "finalize q4 landing page copy"
    assert "landing" in tokens

    assert (
        find_duplicate_card("finalize q4 landing page copy!!!", EXISTING_CARDS)
        == CARD_1
    )
    assert (
        find_duplicate_card("Write email newsletter sequence", EXISTING_CARDS) is None
    )


def test_assignee_validation_handles_fallback_mismatch_overload_and_foreign() -> None:
    # Fallback to User headline/user_skills when BoardMembership fields are empty.
    ids, warning = validate_and_enrich_assignees(
        ["u-ba"],
        MEMBERS,
        required_specialty="Business Analyst",
        required_skills=("SRS",),
    )
    assert ids == ["u-ba"]
    assert warning is None

    # Mismatched specialty (BA assigned to Backend task) forced unassigned.
    ids, warning = validate_and_enrich_assignees(
        ["u-ba"],
        MEMBERS,
        required_specialty="Backend",
        required_skills=("FastAPI",),
    )
    assert ids == []
    assert warning is not None and "match" in warning.lower()

    # Overloaded member forced unassigned with clear capacity warning.
    ids, warning = validate_and_enrich_assignees(["u-full"], MEMBERS)
    assert ids == []
    assert warning is not None and f"5/{DEFAULT_MAX_ACTIVE_CARDS}" in warning

    # Foreign user ID dropped.
    ids, warning = validate_and_enrich_assignees(["u-foreign"], MEMBERS)
    assert ids == []
    assert warning is not None and "member" in warning.lower()


def test_create_card_valid_duplicate_foreign_list_and_secret_redaction() -> None:
    fake_secret = "ghp_1234567890abcdefghijklmnopqrstuvwx"
    action = build_proposed_action(
        json.dumps(
            {
                "actionType": "CREATE_CARD",
                "summary": "Create social media launch checklist",
                "payload": {
                    "title": "Social media launch checklist",
                    "description": f"Include token {fake_secret}",
                    "listId": "list-todo",
                    "priority": "HIGH",
                    "startDate": "2026-12-20",
                    "dueDate": "2026-12-29",
                    "requiredSpecialty": "Marketing",
                    "suggestedAssigneeIds": ["u-mkt"],
                },
            }
        ),
        proposal_index=1,
        board_lists=BOARD_LISTS,
        existing_cards=EXISTING_CARDS,
        members=MEMBERS,
    )
    assert action.client_proposal_id == "prop-1"
    assert action.action_type == "CREATE_CARD"
    assert action.payload_json["suggestedAssigneeIds"] == ["u-mkt"]
    assert action.payload_json["assignmentWarning"] is None
    assert fake_secret not in action.payload_json["description"]
    assert "[REDACTED_SECRET]" in action.payload_json["description"]
    assert action.target_snapshots_json == ()
    ack = json.loads(format_proposed_action_ack(action))
    assert ack["clientProposalId"] == "prop-1"

    # Duplicate CREATE_CARD is rejected.
    with pytest.raises(ProposalValidationError) as exc_dup:
        build_proposed_action(
            json.dumps(
                {
                    "actionType": "CREATE_CARD",
                    "summary": "Duplicate card",
                    "payload": {"title": "FINALIZE Q4 landing page copy!"},
                }
            ),
            proposal_index=2,
            board_lists=BOARD_LISTS,
            existing_cards=EXISTING_CARDS,
            members=MEMBERS,
        )
    assert exc_dup.value.code == "duplicate_card"
    err_json = json.loads(format_proposal_error(exc_dup.value))
    assert err_json["error"] == "duplicate_card"

    # Foreign listId rejected.
    with pytest.raises(ProposalValidationError) as exc_list:
        build_proposed_action(
            json.dumps(
                {
                    "actionType": "CREATE_CARD",
                    "summary": "Bad list",
                    "payload": {"title": "New card", "listId": "foreign-list"},
                }
            ),
            proposal_index=2,
            board_lists=BOARD_LISTS,
            existing_cards=EXISTING_CARDS,
            members=MEMBERS,
        )
    assert exc_list.value.code == "list_not_in_board"

    # Inverted date range rejected.
    with pytest.raises(ProposalValidationError) as exc_date:
        build_proposed_action(
            json.dumps(
                {
                    "actionType": "CREATE_CARD",
                    "summary": "Bad dates",
                    "payload": {
                        "title": "New card",
                        "startDate": "2026-12-30",
                        "dueDate": "2026-12-20",
                    },
                }
            ),
            proposal_index=2,
            board_lists=BOARD_LISTS,
            existing_cards=EXISTING_CARDS,
            members=MEMBERS,
        )
    assert exc_date.value.code == "invalid_proposal"


def test_create_cards_batch_filters_duplicates_and_assigns_client_keys() -> None:
    action = build_proposed_action(
        json.dumps(
            {
                "actionType": "CREATE_CARDS_BATCH",
                "summary": "Create Q4 campaign batch",
                "payload": {
                    "items": [
                        {"title": "Finalize Q4 landing page copy"},
                        {
                            "title": "Write blog launch post",
                            "suggestedAssigneeIds": ["u-mkt"],
                            "requiredSkills": ["SEO"],
                        },
                        {"title": "Write blog launch post!"},
                        {
                            "title": "Build analytics webhook",
                            "suggestedAssigneeIds": ["u-full"],
                        },
                    ]
                },
            }
        ),
        proposal_index=1,
        board_lists=BOARD_LISTS,
        existing_cards=EXISTING_CARDS,
        members=MEMBERS,
    )
    items = action.payload_json["items"]
    assert len(items) == 2
    assert items[0]["clientKey"] == "item-1"
    assert items[0]["suggestedAssigneeIds"] == ["u-mkt"]
    assert items[1]["clientKey"] == "item-2"
    assert items[1]["suggestedAssigneeIds"] == []
    assert items[1]["assignmentWarning"] is not None
    skipped = action.payload_json["skippedDuplicates"]
    assert len(skipped) == 2
    assert skipped[0]["matchedCardId"] == "card-1"

    # All duplicates rejected cleanly.
    with pytest.raises(ProposalValidationError) as exc_all:
        build_proposed_action(
            json.dumps(
                {
                    "actionType": "CREATE_CARDS_BATCH",
                    "summary": "All dup",
                    "payload": {"items": [{"title": "Finalize Q4 landing page copy"}]},
                }
            ),
            proposal_index=2,
            board_lists=BOARD_LISTS,
            existing_cards=EXISTING_CARDS,
            members=MEMBERS,
        )
    assert exc_all.value.code == "all_duplicates"

    # Oversized batch rejected.
    with pytest.raises(ProposalValidationError):
        build_proposed_action(
            json.dumps(
                {
                    "actionType": "CREATE_CARDS_BATCH",
                    "summary": "Too big",
                    "payload": {
                        "items": [
                            {"title": f"Task {i}"} for i in range(MAX_BATCH_ITEMS + 1)
                        ]
                    },
                }
            ),
            proposal_index=2,
            board_lists=BOARD_LISTS,
            existing_cards=EXISTING_CARDS,
            members=MEMBERS,
        )


def test_remaining_five_action_types_and_occ_snapshots() -> None:
    snap = build_target_snapshot(CARD_1)
    assert snap == {
        "cardId": "card-1",
        "cardKey": "NX-1",
        "listId": "list-todo",
        "title": "Finalize Q4 landing page copy",
        "priority": "HIGH",
        "dueDate": "2026-12-28T00:00:00Z",
        "updatedAt": "2026-12-19T04:00:00Z",
    }

    breakdown = build_proposed_action(
        json.dumps(
            {
                "actionType": "BREAKDOWN_CARD_TASKS",
                "summary": "Break down landing page card",
                "payload": {
                    "cardId": "card-1",
                    "items": [{"title": "Draft hero copy"}, {"title": "Proofread CTA"}],
                },
            }
        ),
        proposal_index=1,
        board_lists=BOARD_LISTS,
        existing_cards=EXISTING_CARDS,
        members=MEMBERS,
    )
    assert [t["clientKey"] for t in breakdown.payload_json["items"]] == [
        "task-1",
        "task-2",
    ]
    assert breakdown.target_snapshots_json[0]["cardId"] == "card-1"

    reschedule = build_proposed_action(
        json.dumps(
            {
                "actionType": "RESCHEDULE_CARD",
                "summary": "Move deadline forward",
                "payload": {"cardId": "card-1", "dueDate": "2026-12-30T00:00:00Z"},
            }
        ),
        proposal_index=2,
        board_lists=BOARD_LISTS,
        existing_cards=EXISTING_CARDS,
        members=MEMBERS,
    )
    assert reschedule.action_type == "RESCHEDULE_CARD"
    assert reschedule.target_snapshots_json[0]["cardId"] == "card-1"

    reassign = build_proposed_action(
        json.dumps(
            {
                "actionType": "REASSIGN_CARD",
                "summary": "Reassign to BA",
                "payload": {
                    "cardId": "card-2",
                    "suggestedAssigneeIds": ["u-ba"],
                    "requiredSpecialty": "BA",
                },
            }
        ),
        proposal_index=3,
        board_lists=BOARD_LISTS,
        existing_cards=EXISTING_CARDS,
        members=MEMBERS,
    )
    assert reassign.payload_json["suggestedAssigneeIds"] == ["u-ba"]
    assert reassign.target_snapshots_json[0]["cardId"] == "card-2"

    move = build_proposed_action(
        json.dumps(
            {
                "actionType": "MOVE_CARD",
                "summary": "Move card to Done",
                "payload": {"cardId": "card-1", "targetListId": "list-done"},
            }
        ),
        proposal_index=4,
        board_lists=BOARD_LISTS,
        existing_cards=EXISTING_CARDS,
        members=MEMBERS,
    )
    assert move.payload_json["targetListId"] == "list-done"
    assert move.target_snapshots_json[0]["cardId"] == "card-1"

    link = build_proposed_action(
        json.dumps(
            {
                "actionType": "LINK_DEPENDENCIES",
                "summary": "Link review prerequisite",
                "payload": {
                    "cardId": "card-1",
                    "dependsOnCardIds": ["card-2", "card-2"],
                },
            }
        ),
        proposal_index=5,
        board_lists=BOARD_LISTS,
        existing_cards=EXISTING_CARDS,
        members=MEMBERS,
    )
    assert link.payload_json["dependsOnCardIds"] == ["card-2"]
    assert [s["cardId"] for s in link.target_snapshots_json] == ["card-1", "card-2"]

    # Self-loop dependency rejected.
    with pytest.raises(ProposalValidationError) as exc_loop:
        build_proposed_action(
            json.dumps(
                {
                    "actionType": "LINK_DEPENDENCIES",
                    "summary": "Self loop",
                    "payload": {"cardId": "card-1", "dependsOnCardIds": ["card-1"]},
                }
            ),
            proposal_index=6,
            board_lists=BOARD_LISTS,
            existing_cards=EXISTING_CARDS,
            members=MEMBERS,
        )
    assert exc_loop.value.code == "invalid_proposal"

    # Missing cardId rejected.
    with pytest.raises(ProposalValidationError) as exc_card:
        build_proposed_action(
            json.dumps(
                {
                    "actionType": "MOVE_CARD",
                    "summary": "Missing card",
                    "payload": {"cardId": "foreign-card", "targetListId": "list-done"},
                }
            ),
            proposal_index=6,
            board_lists=BOARD_LISTS,
            existing_cards=EXISTING_CARDS,
            members=MEMBERS,
        )
    assert exc_card.value.code == "card_not_in_board"


def test_review_regressions_position_timestamp_word_boundary_and_batch_capacity() -> (
    None
):
    # 1) Whole-word specialty matching: "ba" must NOT match "Backend Engineer".
    ids, warning = validate_and_enrich_assignees(
        ["u-full"],
        (
            MemberWorkloadItem(
                user_id="u-full",
                display_name="Chi",
                role="MEMBER",
                specialty="Backend Engineer",
                skills=("Python",),
                active_cards=1,
                overdue_cards=0,
                max_active_cards=5,
            ),
        ),
        required_specialty="BA",
    )
    assert ids == []
    assert warning is not None and "match" in warning.lower()

    # 2) Same-day inverted timestamps rejected.
    with pytest.raises(ProposalValidationError) as exc_ts:
        build_proposed_action(
            json.dumps(
                {
                    "actionType": "RESCHEDULE_CARD",
                    "summary": "Inverted same-day timestamp",
                    "payload": {
                        "cardId": "card-1",
                        "startDate": "2026-12-20T18:00:00Z",
                        "dueDate": "2026-12-20T09:00:00Z",
                    },
                }
            ),
            proposal_index=1,
            board_lists=BOARD_LISTS,
            existing_cards=EXISTING_CARDS,
            members=MEMBERS,
        )
    assert exc_ts.value.code == "invalid_proposal"

    # 3) Non-finite position rejected in MOVE_CARD and BREAKDOWN_CARD_TASKS.
    for bad_pos in (float("nan"), float("inf")):
        with pytest.raises(ProposalValidationError) as exc_pos:
            build_proposed_action(
                json.dumps(
                    {
                        "actionType": "MOVE_CARD",
                        "summary": "Bad position",
                        "payload": {
                            "cardId": "card-1",
                            "targetListId": "list-done",
                            "position": bad_pos,
                        },
                    }
                ),
                proposal_index=1,
                board_lists=BOARD_LISTS,
                existing_cards=EXISTING_CARDS,
                members=MEMBERS,
            )
        assert exc_pos.value.code == "invalid_proposal"

    # 4) Batch capacity drift: member at 4/5 gets 1st card, 2nd forced unassigned.
    near_full = (
        MemberWorkloadItem(
            user_id="u-an",
            display_name="An",
            role="MEMBER",
            specialty="Marketing",
            skills=("SEO",),
            active_cards=4,
            overdue_cards=0,
            max_active_cards=5,
        ),
    )
    batch = build_proposed_action(
        json.dumps(
            {
                "actionType": "CREATE_CARDS_BATCH",
                "summary": "Two marketing tasks",
                "payload": {
                    "items": [
                        {
                            "title": "Marketing task alpha",
                            "suggestedAssigneeIds": ["u-an"],
                            "requiredSpecialty": "Marketing",
                        },
                        {
                            "title": "Marketing task beta",
                            "suggestedAssigneeIds": ["u-an"],
                            "requiredSpecialty": "Marketing",
                        },
                    ]
                },
            }
        ),
        proposal_index=1,
        board_lists=BOARD_LISTS,
        existing_cards=EXISTING_CARDS,
        members=near_full,
    )
    assert batch.payload_json["items"][0]["suggestedAssigneeIds"] == ["u-an"]
    assert batch.payload_json["items"][1]["suggestedAssigneeIds"] == []
    assert "5/5" in (batch.payload_json["items"][1]["assignmentWarning"] or "")
