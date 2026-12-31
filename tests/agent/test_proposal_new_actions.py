"""Unit tests for UPDATE_CARD, ADD_CARD_COMMENT, CREATE_QUICK_NOTE, ARCHIVE_CARD."""

from __future__ import annotations

import json

import pytest

from src.agent.models import CardSummary
from src.agent.proposal_tools import (
    VALID_ACTION_TYPES,
    ProposalValidationError,
    build_proposed_action,
    proposal_tool_schema,
)

CARD_ID = "22222222-2222-4222-8222-222222222222"
LABEL_A = "33333333-3333-4333-8333-333333333333"
TASK_A = "44444444-4444-4444-8444-444444444444"
UPDATED_AT = "2026-12-30T10:00:00.000Z"


def _card(updated_at: str | None = UPDATED_AT) -> CardSummary:
    return CardSummary(
        id=CARD_ID,
        title="Auth card",
        priority="MEDIUM",
        status_group="IN_PROGRESS",
        list_name="Doing",
        card_key="CARD-001",
        list_id="11111111-1111-4111-8111-111111111111",
        updated_at=updated_at,
    )


def test_schema_lists_all_11_actions_and_warns_label_ids_replace_all() -> None:
    schema = proposal_tool_schema()
    enum_vals = schema["parameters"]["properties"]["actionType"]["enum"]
    assert len(VALID_ACTION_TYPES) == 11
    assert set(enum_vals) == set(VALID_ACTION_TYPES)
    for name in (
        "UPDATE_CARD",
        "ADD_CARD_COMMENT",
        "CREATE_QUICK_NOTE",
        "ARCHIVE_CARD",
    ):
        assert name in enum_vals
    desc = schema["parameters"]["properties"]["payload"]["description"]
    assert "replaces ALL" in desc or "replace ALL" in desc


def test_update_card_emits_occ_version_and_validates_fields() -> None:
    action = build_proposed_action(
        json.dumps(
            {
                "actionType": "UPDATE_CARD",
                "summary": "Raise priority and add Bug label",
                "payload": {
                    "cardId": CARD_ID,
                    "title": "Auth card v2",
                    "description": "Updated body",
                    "priority": "HIGH",
                    "labelIds": [LABEL_A, LABEL_A],
                    "toggleTaskIds": [TASK_A],
                    "rationale": "Blocker",
                },
            }
        ),
        proposal_index=1,
        board_lists=(),
        existing_cards=(_card(),),
        members=(),
    )
    assert action.action_type == "UPDATE_CARD"
    assert action.payload_json["expectedUpdatedAt"] == UPDATED_AT
    assert action.payload_json["labelIds"] == [LABEL_A]
    assert action.payload_json["toggleTaskIds"] == [TASK_A]
    assert action.payload_json["priority"] == "HIGH"
    assert len(action.target_snapshots_json) == 1
    assert action.target_snapshots_json[0]["cardId"] == CARD_ID
    assert action.target_snapshots_json[0]["updatedAt"] == UPDATED_AT
    assert action.target_snapshots_json[0]["cardKey"] == "CARD-001"

    # No change fields
    with pytest.raises(ProposalValidationError):
        build_proposed_action(
            json.dumps(
                {
                    "actionType": "UPDATE_CARD",
                    "summary": "noop",
                    "payload": {"cardId": CARD_ID},
                }
            ),
            proposal_index=1,
            board_lists=(),
            existing_cards=(_card(),),
            members=(),
        )

    # Missing card version (updated_at is None)
    with pytest.raises(ProposalValidationError) as exc_info:
        build_proposed_action(
            json.dumps(
                {
                    "actionType": "UPDATE_CARD",
                    "summary": "bump",
                    "payload": {"cardId": CARD_ID, "priority": "URGENT"},
                }
            ),
            proposal_index=1,
            board_lists=(),
            existing_cards=(_card(updated_at=None),),
            members=(),
        )
    assert exc_info.value.code == "missing_card_version"

    # Empty toggleTaskIds or invalid UUID
    for bad_payload in (
        {"cardId": CARD_ID, "toggleTaskIds": []},
        {"cardId": CARD_ID, "labelIds": ["not-uuid"]},
        {"cardId": CARD_ID, "priority": "CRITICAL"},
    ):
        with pytest.raises(ProposalValidationError):
            build_proposed_action(
                json.dumps(
                    {
                        "actionType": "UPDATE_CARD",
                        "summary": "bad",
                        "payload": bad_payload,
                    }
                ),
                proposal_index=1,
                board_lists=(),
                existing_cards=(_card(),),
                members=(),
            )


def test_add_card_comment_and_create_quick_note_and_archive_card() -> None:
    comment = build_proposed_action(
        json.dumps(
            {
                "actionType": "ADD_CARD_COMMENT",
                "summary": "Post status note",
                "payload": {
                    "cardId": CARD_ID,
                    "content": "Done sk-1234567890abcdefghijklmnop",
                },
            }
        ),
        proposal_index=2,
        board_lists=(),
        existing_cards=(_card(),),
        members=(),
    )
    assert comment.action_type == "ADD_CARD_COMMENT"
    assert "sk-1234567890abcdefghijklmnop" not in str(comment.payload_json["content"])
    assert len(comment.target_snapshots_json) == 1
    assert comment.target_snapshots_json[0]["cardId"] == CARD_ID
    assert comment.target_snapshots_json[0]["updatedAt"] == UPDATED_AT

    note = build_proposed_action(
        json.dumps(
            {
                "actionType": "CREATE_QUICK_NOTE",
                "summary": "Save retro note",
                "payload": {"content": "Retro AIzaSyDummySecretValue123456789012345"},
            }
        ),
        proposal_index=3,
        board_lists=(),
        existing_cards=(),
        members=(),
    )
    assert note.action_type == "CREATE_QUICK_NOTE"
    assert "AIzaSyDummySecretValue123456789012345" not in str(
        note.payload_json["content"]
    )
    assert note.target_snapshots_json == ()

    with pytest.raises(ProposalValidationError):
        build_proposed_action(
            json.dumps(
                {
                    "actionType": "CREATE_QUICK_NOTE",
                    "summary": "empty",
                    "payload": {"content": "   "},
                }
            ),
            proposal_index=3,
            board_lists=(),
            existing_cards=(),
            members=(),
        )

    with pytest.raises(ProposalValidationError):
        build_proposed_action(
            json.dumps(
                {
                    "actionType": "ADD_CARD_COMMENT",
                    "summary": "big",
                    "payload": {"cardId": CARD_ID, "content": "a" * 10_001},
                }
            ),
            proposal_index=3,
            board_lists=(),
            existing_cards=(_card(),),
            members=(),
        )

    with pytest.raises(ProposalValidationError):
        build_proposed_action(
            json.dumps(
                {
                    "actionType": "CREATE_QUICK_NOTE",
                    "summary": "big",
                    "payload": {"content": "a" * 20_001},
                }
            ),
            proposal_index=3,
            board_lists=(),
            existing_cards=(),
            members=(),
        )

    archived = build_proposed_action(
        json.dumps(
            {
                "actionType": "ARCHIVE_CARD",
                "summary": "Archive duplicate card",
                "payload": {"cardId": CARD_ID, "rationale": "Superseded"},
            }
        ),
        proposal_index=4,
        board_lists=(),
        existing_cards=(_card(),),
        members=(),
    )
    assert archived.action_type == "ARCHIVE_CARD"
    assert archived.payload_json["expectedUpdatedAt"] == UPDATED_AT
    assert len(archived.target_snapshots_json) == 1
    assert archived.target_snapshots_json[0]["cardId"] == CARD_ID
    assert archived.target_snapshots_json[0]["updatedAt"] == UPDATED_AT

    with pytest.raises(ProposalValidationError) as exc_info:
        build_proposed_action(
            json.dumps(
                {
                    "actionType": "ARCHIVE_CARD",
                    "summary": "archive",
                    "payload": {"cardId": CARD_ID},
                }
            ),
            proposal_index=4,
            board_lists=(),
            existing_cards=(_card(updated_at=None),),
            members=(),
        )
    assert exc_info.value.code == "missing_card_version"
