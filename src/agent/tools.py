"""The only v1 tool contract; Board scope is supplied by Python, never the model."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

TOOL_NAME = "search_board_documents"


@dataclass(frozen=True)
class EvidenceChunk:
    board_id: str
    document_id: str
    chunk_id: str
    content: str
    page_number: int | None = None
    file_name: str | None = None


class Retriever(Protocol):
    def search(
        self, query: str, *, board_id: str, top_k: int
    ) -> Sequence[EvidenceChunk]: ...


class InvalidArguments(ValueError):
    """Arguments are not the exact query-only contract."""


class EvidenceScopeError(ValueError):
    """A provider returned evidence outside the authorized Board."""


def check_board_scope(returned_board: object, requested_board: str) -> str:
    """Normalize Board UUIDs and reject missing, malformed or foreign scope."""
    try:
        returned = str(UUID(str(returned_board)))
        requested = str(UUID(str(requested_board)))
    except (ValueError, TypeError, AttributeError):
        raise EvidenceScopeError("evidence_scope_error") from None
    if returned != requested:
        raise EvidenceScopeError("evidence_scope_error")
    return returned


def tool_schema(max_query_chars: int) -> dict[str, object]:
    return {
        "name": TOOL_NAME,
        "description": "Read documents in the current authorized Board.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": max_query_chars,
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    }


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise InvalidArguments("duplicate_argument")
        result[key] = value
    return result


def validate_query(arguments: str, *, max_query_chars: int) -> str:
    # Bound the raw JSON as well as the decoded query, including escaped Unicode.
    if not isinstance(arguments, str) or len(arguments) > 12 * max_query_chars + 100:
        raise InvalidArguments("invalid_arguments")
    try:
        payload = json.loads(arguments, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError) as exc:
        raise InvalidArguments("invalid_arguments") from exc
    if not isinstance(payload, dict) or set(payload) != {"query"}:
        raise InvalidArguments("invalid_arguments")
    query = payload["query"]
    if not isinstance(query, str) or not query.strip() or len(query) > max_query_chars:
        raise InvalidArguments("invalid_arguments")
    return query.strip()
