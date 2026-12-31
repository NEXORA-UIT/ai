from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from src.agent.models import BoardSummary, CardSearchResult, CardSummary
from src.agent.tools import InvalidArguments

SUMMARY_TOOL_NAME = "get_board_summary"
SEARCH_CARDS_TOOL_NAME = "search_board_cards"

ALLOWED_STATUS_GROUPS = ("TODO", "IN_PROGRESS", "DONE")
ALLOWED_PRIORITIES = ("LOW", "MEDIUM", "HIGH", "URGENT")


def summary_tool_schema() -> dict[str, object]:
    return {
        "name": SUMMARY_TOOL_NAME,
        "description": (
            "Get high-level summary metrics of the current authorized Board, "
            "including total cards, overdue count, status counts "
            "(TODO, IN_PROGRESS, DONE), and list breakdowns."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    }


def search_cards_tool_schema(max_query_chars: int = 500) -> dict[str, object]:
    return {
        "name": SEARCH_CARDS_TOOL_NAME,
        "description": (
            "Search and filter cards in the current authorized Board by keyword, "
            "status group, priority, or overdue status."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search term matching title or description.",
                    "maxLength": max_query_chars,
                },
                "status_group": {
                    "type": "string",
                    "enum": list(ALLOWED_STATUS_GROUPS),
                    "description": "Filter by status group.",
                },
                "priority": {
                    "type": "string",
                    "enum": list(ALLOWED_PRIORITIES),
                    "description": "Filter by priority level.",
                },
                "is_overdue": {
                    "type": "boolean",
                    "description": (
                        "Filter cards that are past due date and not completed."
                    ),
                },
                "limit": {
                    "type": "integer",
                    "description": (
                        "Maximum number of cards to return (default 20, max 50)."
                    ),
                    "minimum": 1,
                    "maximum": 50,
                },
            },
            "additionalProperties": False,
        },
    }


def validate_summary_args(arguments: str) -> None:
    if not isinstance(arguments, str):
        raise InvalidArguments("invalid_arguments")
    trimmed = arguments.strip()
    if not trimmed:
        return
    try:
        data = json.loads(trimmed)
    except (ValueError, RecursionError) as exc:
        raise InvalidArguments("invalid_arguments") from exc
    if not isinstance(data, dict) or data:
        raise InvalidArguments("invalid_arguments")


def validate_search_cards_args(
    arguments: str, *, max_query_chars: int = 500
) -> dict[str, Any]:
    if not isinstance(arguments, str):
        raise InvalidArguments("invalid_arguments")
    trimmed = arguments.strip()
    if not trimmed:
        return {"limit": 20}
    try:
        data = json.loads(trimmed)
    except (ValueError, RecursionError) as exc:
        raise InvalidArguments("invalid_arguments") from exc
    if not isinstance(data, dict):
        raise InvalidArguments("invalid_arguments")

    allowed_keys = {"query", "status_group", "priority", "is_overdue", "limit"}
    if not set(data.keys()).issubset(allowed_keys):
        raise InvalidArguments("invalid_arguments")

    result: dict[str, Any] = {}

    if "query" in data:
        q = data["query"]
        if not isinstance(q, str) or len(q) > max_query_chars:
            raise InvalidArguments("invalid_arguments")
        result["query"] = q.strip() if q.strip() else None

    if "status_group" in data:
        sg = data["status_group"]
        if sg not in ALLOWED_STATUS_GROUPS:
            raise InvalidArguments("invalid_arguments")
        result["status_group"] = sg

    if "priority" in data:
        p = data["priority"]
        if p not in ALLOWED_PRIORITIES:
            raise InvalidArguments("invalid_arguments")
        result["priority"] = p

    if "is_overdue" in data:
        ov = data["is_overdue"]
        if not isinstance(ov, bool):
            raise InvalidArguments("invalid_arguments")
        result["is_overdue"] = ov

    limit = data.get("limit", 20)
    if not isinstance(limit, int) or limit < 1 or limit > 50:
        raise InvalidArguments("invalid_arguments")
    result["limit"] = limit

    return result


def format_board_summary(summary: BoardSummary, *, include_ids: bool = False) -> str:
    lines = [
        f"Board Summary for '{summary.title}':",
        f"- Board ID: {summary.board_id}",
        f"- Total Active Cards: {summary.total_cards}",
        f"- Overdue Cards: {summary.overdue_cards}",
        "- Status Breakdown:",
        f"  * TODO: {summary.status_counts.get('TODO', 0)}",
        f"  * IN_PROGRESS: {summary.status_counts.get('IN_PROGRESS', 0)}",
        f"  * DONE: {summary.status_counts.get('DONE', 0)}",
        "- Lists Breakdown:",
    ]
    for lst in summary.lists:
        id_suffix = f" (listId: {lst.id})" if include_ids else ""
        lines.append(
            f"  * {lst.name} ({lst.status_group}){id_suffix}: {lst.card_count} card(s)"
        )
    return "\n".join(lines)


def format_card_search_result(
    result: CardSearchResult,
    *,
    labels: Sequence[str] | None = None,
    include_ids: bool = False,
) -> tuple[str, tuple[CardSummary, ...]]:
    if not result.cards:
        return "No cards found matching the search criteria.", ()

    lines = [
        f"Found {len(result.cards)} cards "
        f"(total matched: {result.total_count}, has_more: {result.has_more}):"
    ]
    if labels is None:
        labels = tuple(f"[C{idx}]" for idx in range(1, len(result.cards) + 1))
    for label, card in zip(labels, result.cards, strict=True):
        status_note = "OVERDUE" if card.is_overdue else "On Track"
        due_str = card.due_date if card.due_date else "None"
        id_line = ""
        if include_ids:
            key_part = f", cardKey: {card.card_key}" if card.card_key else ""
            id_line = f"  - cardId: {card.id}{key_part}\n"
        safe_title = " ".join(card.title.splitlines()).strip()
        safe_list_name = " ".join(card.list_name.splitlines()).strip()
        lines.append(
            f"{label} {safe_title}\n"
            f"{id_line}"
            f"  - List: {safe_list_name} ({card.status_group})\n"
            f"  - Priority: {card.priority}\n"
            f"  - Due Date: {due_str}\n"
            f"  - Status: {status_note}"
        )
    return "\n\n".join(lines), result.cards
