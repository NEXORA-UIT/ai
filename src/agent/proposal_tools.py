"""HITL 7-action proposal schemas, specialty/capacity, and duplicate checks."""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, Literal
from uuid import UUID

from src.agent.board_context_provider import MemberWorkloadItem
from src.agent.github_tools import redact_secrets
from src.agent.models import BoardListSummary, CardSummary

logger = logging.getLogger(__name__)

PROPOSAL_TOOL_NAME = "propose_board_action"
MAX_PROPOSALS_PER_TURN = 5
MAX_BATCH_ITEMS = 20
DEFAULT_MAX_ACTIVE_CARDS = 5
MAX_SUMMARY_CHARS = 240
MAX_TITLE_CHARS = 200
MAX_DESCRIPTION_CHARS = 4_000
MAX_UPDATE_DESCRIPTION_CHARS = 20_000
MAX_COMMENT_CHARS = 10_000
MAX_QUICK_NOTE_CHARS = 20_000
MAX_RATIONALE_CHARS = 1_000
DUPLICATE_JACCARD_THRESHOLD = 0.75
DUPLICATE_CONTAINMENT_THRESHOLD = 0.85
DUPLICATE_SEMANTIC_THRESHOLD = 0.82
MAX_SEMANTIC_DEDUP_CANDIDATES = 100

VALID_ACTION_TYPES: tuple[str, ...] = (
    "CREATE_CARD",
    "CREATE_CARDS_BATCH",
    "BREAKDOWN_CARD_TASKS",
    "RESCHEDULE_CARD",
    "REASSIGN_CARD",
    "MOVE_CARD",
    "LINK_DEPENDENCIES",
    "UPDATE_CARD",
    "ADD_CARD_COMMENT",
    "CREATE_QUICK_NOTE",
    "ARCHIVE_CARD",
)
VALID_PRIORITIES = frozenset({"LOW", "MEDIUM", "HIGH", "URGENT"})
_NON_WORD_RE = re.compile(r"[^\w]+", re.UNICODE)
_DOMAIN_ALIASES: dict[str, tuple[str, ...]] = {
    "ba": ("ba", "business analyst"),
    "pm": ("pm", "project manager"),
    "qa": ("qa", "quality assurance", "tester"),
    "fe": ("fe", "frontend", "front end"),
    "be": ("be", "backend", "back end"),
    "mkt": ("mkt", "marketing"),
    "ui": ("ui", "ux", "designer", "design"),
}


class ProposalValidationError(ValueError):
    """Typed safe failure emitted when a proposal violates contract or policy."""

    def __init__(self, code: str, safe_message: str, **details: object) -> None:
        self.code = code
        self.safe_message = safe_message
        self.details = details
        super().__init__(safe_message)


@dataclass(frozen=True)
class ProposedAction:
    """Validated non-persisted HITL action proposal returned to Backend."""

    client_proposal_id: str
    action_type: str
    summary: str
    payload_json: dict[str, object]
    target_snapshots_json: tuple[dict[str, object], ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "clientProposalId": self.client_proposal_id,
            "actionType": self.action_type,
            "summary": self.summary,
            "payloadJson": self.payload_json,
            "targetSnapshotsJson": list(self.target_snapshots_json),
        }


def proposal_tool_schema() -> dict[str, object]:
    return {
        "name": PROPOSAL_TOOL_NAME,
        "description": (
            "Propose one of the 11 HITL Board actions for OWNER/PM review "
            "(never writes to DB directly). Always inspect existing cards, "
            "Board lists, and member workloads before calling. Call "
            "get_card_details before UPDATE_CARD or ARCHIVE_CARD."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "actionType": {
                    "type": "string",
                    "enum": list(VALID_ACTION_TYPES),
                },
                "summary": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_SUMMARY_CHARS,
                    "description": "Concise human-readable reason for the proposal.",
                },
                "payload": {
                    "type": "object",
                    "description": (
                        "Action-specific camelCase payload: "
                        "CREATE_CARD {title, description?, listId?, priority?, "
                        "startDate?, dueDate?, requiredSpecialty?, requiredSkills?, "
                        "suggestedAssigneeIds?, rationale?}; "
                        "CREATE_CARDS_BATCH {items: [{clientKey?, ...CREATE_CARD}]}; "
                        "BREAKDOWN_CARD_TASKS {cardId, items: [{clientKey?, title, "
                        "position?}], rationale?}; "
                        "RESCHEDULE_CARD {cardId, startDate?, dueDate?, rationale?}; "
                        "REASSIGN_CARD {cardId, suggestedAssigneeIds, "
                        "requiredSpecialty?, requiredSkills?, rationale?}; "
                        "MOVE_CARD {cardId, targetListId, position?, rationale?}; "
                        "LINK_DEPENDENCIES {cardId, dependsOnCardIds, rationale?}; "
                        "UPDATE_CARD {cardId, title?, description?, priority?, "
                        "labelIds? (NOTE: labelIds replaces ALL labels on the card — "
                        "fetch get_card_details first and include all kept + added "
                        "IDs; [] clears all labels), toggleTaskIds?, rationale?}; "
                        "ADD_CARD_COMMENT {cardId, content, rationale?}; "
                        "CREATE_QUICK_NOTE {content, rationale?}; "
                        "ARCHIVE_CARD {cardId, rationale?}."
                    ),
                },
            },
            "required": ["actionType", "summary", "payload"],
            "additionalProperties": False,
        },
    }


_PHRASE_SYNONYMS: tuple[tuple[str, str], ...] = (
    ("sua loi", "fix bug"),
    ("khac phuc", "fix"),
    ("dang nhap", "login"),
    ("xac thuc", "authentication"),
    ("cap nhat", "update"),
    ("kiem thu", "test"),
    ("trien khai", "implement"),
    ("them moi", "add"),
    ("tao moi", "create"),
    ("xoa bo", "delete"),
)

_CANONICAL_SYNONYMS: dict[str, str] = {
    "sua": "fix",
    "loi": "bug",
    "error": "bug",
    "issue": "bug",
    "signin": "login",
    "auth": "authentication",
    "them": "add",
    "tao": "create",
    "build": "create",
    "xoa": "delete",
    "remove": "delete",
}


def _strip_diacritics(text: str) -> str:
    import unicodedata

    normalized = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def normalize_title_tokens(title: str) -> tuple[str, frozenset[str]]:
    folded = _strip_diacritics(title).casefold()
    cleaned = _NON_WORD_RE.sub(" ", folded).strip()
    rewritten = f" {cleaned} "
    for phrase, canonical_phrase in _PHRASE_SYNONYMS:
        rewritten = rewritten.replace(f" {phrase} ", f" {canonical_phrase} ")
    raw_tokens = [part for part in rewritten.split() if part]
    canonical = frozenset(_CANONICAL_SYNONYMS.get(tok, tok) for tok in raw_tokens)
    return cleaned, canonical


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def check_duplicate_card(
    title: str,
    existing_cards: Sequence[CardSummary],
    *,
    embedder: Any | None = None,
    semantic_threshold: float = DUPLICATE_SEMANTIC_THRESHOLD,
    embedding_cache: dict[str, Sequence[float]] | None = None,
) -> tuple[CardSummary | None, Literal["hard", "soft"] | None]:
    """Return (matched_card, severity) where exact/high-Jaccard is 'hard' and
    subset-containment or semantic-only match is 'soft' (advisory warning)."""
    norm_title, tokens = normalize_title_tokens(title)
    if not norm_title:
        return None, None
    non_empty_cards: list[CardSummary] = []
    soft_match: CardSummary | None = None
    for card in existing_cards:
        other_norm, other_tokens = normalize_title_tokens(card.title)
        if not other_norm:
            continue
        non_empty_cards.append(card)
        if norm_title == other_norm:
            return card, "hard"
        if tokens and other_tokens:
            intersection = len(tokens & other_tokens)
            union = len(tokens | other_tokens)
            jaccard = intersection / union if union else 0.0
            if jaccard >= DUPLICATE_JACCARD_THRESHOLD:
                return card, "hard"
            containment = intersection / min(len(tokens), len(other_tokens))
            if (
                soft_match is None
                and intersection >= 2
                and containment >= DUPLICATE_CONTAINMENT_THRESHOLD
            ):
                soft_match = card

    if embedder is not None and non_empty_cards:
        embed_fn = getattr(embedder, "embed_texts", None)
        if callable(embed_fn):
            candidates = non_empty_cards[-MAX_SEMANTIC_DEDUP_CANDIDATES:]
            cache = embedding_cache if embedding_cache is not None else {}
            texts_to_embed: list[str] = []
            keys_to_embed: list[str] = []
            if norm_title not in cache:
                texts_to_embed.append(title)
                keys_to_embed.append(norm_title)
            for c in candidates:
                c_key = normalize_title_tokens(c.title)[0]
                if c_key not in cache and c_key not in keys_to_embed:
                    texts_to_embed.append(c.title)
                    keys_to_embed.append(c_key)
            try:
                if texts_to_embed:
                    vectors = embed_fn(texts_to_embed)
                    if len(vectors) == len(texts_to_embed):
                        for key, vec in zip(keys_to_embed, vectors, strict=True):
                            cache[key] = vec
                query_vec = cache.get(norm_title)
                if query_vec is not None:
                    best_card: CardSummary | None = None
                    best_sim = -1.0
                    for card in candidates:
                        c_key = normalize_title_tokens(card.title)[0]
                        card_vec = cache.get(c_key)
                        if card_vec is None:
                            continue
                        sim = _cosine_similarity(query_vec, card_vec)
                        if sim > best_sim:
                            best_sim = sim
                            best_card = card
                    if best_card is not None and best_sim >= semantic_threshold:
                        return best_card, "soft"
            except Exception:
                logger.warning(
                    "Semantic duplicate check embedder failed; falling back to "
                    "lexical duplicate check.",
                    exc_info=True,
                )

    if soft_match is not None:
        return soft_match, "soft"
    return None, None


def find_duplicate_card(
    title: str,
    existing_cards: Sequence[CardSummary],
    *,
    embedder: Any | None = None,
    semantic_threshold: float = DUPLICATE_SEMANTIC_THRESHOLD,
    embedding_cache: dict[str, Sequence[float]] | None = None,
) -> CardSummary | None:
    matched, _severity = check_duplicate_card(
        title,
        existing_cards,
        embedder=embedder,
        semantic_threshold=semantic_threshold,
        embedding_cache=embedding_cache,
    )
    return matched


def _effective_member_profile(
    member: MemberWorkloadItem,
) -> tuple[str | None, tuple[str, ...]]:
    has_board_profile = bool(
        (member.specialty and member.specialty.strip()) or member.skills
    )
    if has_board_profile:
        return member.specialty, member.skills
    return member.headline, member.user_skills


def _term_matches_profile(
    term: str, specialty: str | None, skills: tuple[str, ...]
) -> bool:
    norm_term, _ = normalize_title_tokens(term)
    if not norm_term:
        return True
    haystack_parts = [specialty or "", *skills]
    haystack, _ = normalize_title_tokens(" ".join(haystack_parts))
    if not haystack:
        return False
    candidates = _DOMAIN_ALIASES.get(norm_term, (norm_term,))
    for candidate in candidates:
        if re.search(rf"\b{re.escape(candidate)}\b", haystack):
            return True
    return False


def validate_and_enrich_assignees(
    requested_ids: Sequence[str],
    members: Sequence[MemberWorkloadItem],
    *,
    required_specialty: str | None = None,
    required_skills: Sequence[str] = (),
    assigned_deltas: dict[str, int] | None = None,
) -> tuple[list[str], str | None]:
    if not requested_ids:
        return [], None

    members_by_id = {member.user_id: member for member in members}
    approved: list[str] = []
    warnings: list[str] = []
    seen: set[str] = set()
    req_terms = [
        t.strip() for t in (required_specialty, *required_skills) if t and t.strip()
    ]

    for raw_id in requested_ids:
        user_id = raw_id.strip()
        if not user_id or user_id in seen:
            continue
        seen.add(user_id)
        member = members_by_id.get(user_id)
        if member is None:
            warnings.append(
                f"Requested assignee '{user_id}' is not a member of this Board; "
                "left unassigned."
            )
            continue

        cap = (
            member.max_active_cards
            if member.max_active_cards is not None and member.max_active_cards > 0
            else DEFAULT_MAX_ACTIVE_CARDS
        )
        projected = member.active_cards + (
            assigned_deltas.get(user_id, 0) if assigned_deltas is not None else 0
        )
        if projected >= cap:
            warnings.append(
                f"{member.display_name} is at max active card capacity "
                f"({projected}/{cap}); left unassigned."
            )
            continue

        if req_terms:
            specialty, skills = _effective_member_profile(member)
            if not any(
                _term_matches_profile(term, specialty, skills) for term in req_terms
            ):
                warnings.append(
                    f"{member.display_name} does not match required "
                    f"specialty/skills ({', '.join(req_terms)}); left unassigned."
                )
                continue

        approved.append(user_id)
        if assigned_deltas is not None:
            assigned_deltas[user_id] = assigned_deltas.get(user_id, 0) + 1

    return approved, (" ".join(warnings) if warnings else None)


def build_target_snapshot(card: CardSummary) -> dict[str, object]:
    snapshot: dict[str, object] = {"cardId": card.id}
    if card.card_key is not None:
        snapshot["cardKey"] = card.card_key
    if card.list_id is not None:
        snapshot["listId"] = card.list_id
    snapshot["title"] = card.title
    snapshot["priority"] = card.priority
    if card.due_date is not None:
        snapshot["dueDate"] = card.due_date
    if card.updated_at is not None:
        snapshot["updatedAt"] = card.updated_at
    return snapshot


def _clean_text(
    value: object, *, field_name: str, max_len: int, required: bool = False
) -> str | None:
    if value is None:
        if required:
            raise ProposalValidationError(
                "invalid_proposal", f"{field_name} is required."
            )
        return None
    if not isinstance(value, str):
        raise ProposalValidationError(
            "invalid_proposal", f"{field_name} must be a string."
        )
    cleaned = redact_secrets(value.strip())
    if required and not cleaned:
        raise ProposalValidationError(
            "invalid_proposal", f"{field_name} must not be empty."
        )
    if len(cleaned) > max_len:
        raise ProposalValidationError(
            "invalid_proposal", f"{field_name} exceeds {max_len} characters."
        )
    return cleaned if cleaned else None


def _clean_str_list(
    value: object, *, field_name: str, max_items: int = 20
) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > max_items:
        raise ProposalValidationError(
            "invalid_proposal",
            f"{field_name} must be a list of up to {max_items} strings.",
        )
    result: list[str] = []
    for entry in value:
        if not isinstance(entry, str) or not entry.strip():
            raise ProposalValidationError(
                "invalid_proposal", f"{field_name} entries must be non-empty strings."
            )
        result.append(redact_secrets(entry.strip()))
    return result


def _parse_iso_dt(
    value: object, *, field_name: str
) -> tuple[str | None, date | datetime | None]:
    if value is None:
        return None, None
    if not isinstance(value, str) or not value.strip():
        raise ProposalValidationError(
            "invalid_proposal", f"{field_name} must be an ISO-8601 date string."
        )
    raw = value.strip()
    try:
        parsed_dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return raw, parsed_dt
    except ValueError:
        try:
            parsed_d = date.fromisoformat(raw)
            return raw, parsed_d
        except ValueError as exc:
            raise ProposalValidationError(
                "invalid_proposal", f"{field_name} must be a valid ISO-8601 date."
            ) from exc


def _validate_date_order(
    start_val: date | datetime | None, due_val: date | datetime | None
) -> None:
    if start_val is None or due_val is None:
        return
    if isinstance(start_val, datetime) and isinstance(due_val, datetime):
        s = (
            start_val.astimezone(UTC)
            if start_val.tzinfo is not None
            else start_val.replace(tzinfo=UTC)
        )
        d = (
            due_val.astimezone(UTC)
            if due_val.tzinfo is not None
            else due_val.replace(tzinfo=UTC)
        )
        if d < s:
            raise ProposalValidationError(
                "invalid_proposal", "dueDate must not be earlier than startDate."
            )
        return
    s_date = start_val.date() if isinstance(start_val, datetime) else start_val
    d_date = due_val.date() if isinstance(due_val, datetime) else due_val
    if d_date < s_date:
        raise ProposalValidationError(
            "invalid_proposal", "dueDate must not be earlier than startDate."
        )


def _validate_position(value: object, *, field_name: str = "position") -> int | float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ProposalValidationError(
            "invalid_proposal", f"{field_name} must be a finite number."
        )
    return value


def _require_list_in_board(
    list_id: str, board_lists: Sequence[BoardListSummary]
) -> str:
    valid_ids = {lst.id for lst in board_lists}
    if list_id not in valid_ids:
        raise ProposalValidationError(
            "list_not_in_board",
            "Target list does not belong to the current Board.",
        )
    return list_id


def _require_card_in_board(
    card_id: str, existing_cards: Sequence[CardSummary]
) -> CardSummary:
    for card in existing_cards:
        if card.id == card_id:
            return card
    raise ProposalValidationError(
        "card_not_in_board",
        "Target card does not belong to the current Board.",
    )


def _normalize_card_draft(
    raw: dict[str, Any],
    *,
    board_lists: Sequence[BoardListSummary],
    members: Sequence[MemberWorkloadItem],
    assigned_deltas: dict[str, int] | None = None,
) -> dict[str, object]:
    title = _clean_text(
        raw.get("title"), field_name="title", max_len=MAX_TITLE_CHARS, required=True
    )
    assert title is not None
    description = _clean_text(
        raw.get("description"), field_name="description", max_len=MAX_DESCRIPTION_CHARS
    )
    list_id_raw = _clean_text(raw.get("listId"), field_name="listId", max_len=128)
    list_id = (
        _require_list_in_board(list_id_raw, board_lists)
        if list_id_raw is not None
        else None
    )
    priority_raw = raw.get("priority")
    priority: str | None = None
    if priority_raw is not None:
        if (
            not isinstance(priority_raw, str)
            or priority_raw.upper() not in VALID_PRIORITIES
        ):
            raise ProposalValidationError(
                "invalid_proposal",
                "priority must be one of LOW, MEDIUM, HIGH, URGENT.",
            )
        priority = priority_raw.upper()

    start_str, start_d = _parse_iso_dt(raw.get("startDate"), field_name="startDate")
    due_str, due_d = _parse_iso_dt(raw.get("dueDate"), field_name="dueDate")
    _validate_date_order(start_d, due_d)

    required_specialty = _clean_text(
        raw.get("requiredSpecialty"), field_name="requiredSpecialty", max_len=120
    )
    required_skills = _clean_str_list(
        raw.get("requiredSkills"), field_name="requiredSkills", max_items=15
    )
    requested_assignees = _clean_str_list(
        raw.get("suggestedAssigneeIds"),
        field_name="suggestedAssigneeIds",
        max_items=10,
    )
    approved_assignees, warning = validate_and_enrich_assignees(
        requested_assignees,
        members,
        required_specialty=required_specialty,
        required_skills=required_skills,
        assigned_deltas=assigned_deltas,
    )
    rationale = _clean_text(
        raw.get("rationale"), field_name="rationale", max_len=MAX_RATIONALE_CHARS
    )

    result: dict[str, object] = {
        "title": title,
        "suggestedAssigneeIds": approved_assignees,
        "assignmentWarning": warning,
    }
    if description is not None:
        result["description"] = description
    if list_id is not None:
        result["listId"] = list_id
    if priority is not None:
        result["priority"] = priority
    if start_str is not None:
        result["startDate"] = start_str
    if due_str is not None:
        result["dueDate"] = due_str
    if required_specialty is not None:
        result["requiredSpecialty"] = required_specialty
    if required_skills:
        result["requiredSkills"] = required_skills
    if rationale is not None:
        result["rationale"] = rationale
    return result


def parse_proposal_envelope(arguments: str) -> tuple[str, str, dict[str, Any]]:
    """Parse and validate outer propose_board_action arguments."""
    if not isinstance(arguments, str) or not arguments.strip():
        raise ProposalValidationError(
            "invalid_proposal", "Proposal arguments must be valid JSON."
        )
    try:
        data = json.loads(arguments)
    except (ValueError, RecursionError) as exc:
        raise ProposalValidationError(
            "invalid_proposal", "Proposal arguments must be valid JSON."
        ) from exc
    if not isinstance(data, dict) or set(data.keys()) != {
        "actionType",
        "summary",
        "payload",
    }:
        raise ProposalValidationError(
            "invalid_proposal",
            "Proposal requires exactly actionType, summary, and payload.",
        )
    action_type = data["actionType"]
    if action_type not in VALID_ACTION_TYPES:
        raise ProposalValidationError(
            "invalid_proposal", "Unsupported proposal actionType."
        )
    summary = _clean_text(
        data["summary"],
        field_name="summary",
        max_len=MAX_SUMMARY_CHARS,
        required=True,
    )
    assert summary is not None
    payload = data["payload"]
    if not isinstance(payload, dict):
        raise ProposalValidationError("invalid_proposal", "payload must be an object.")
    return action_type, summary, payload


def build_proposed_action(
    arguments: str,
    *,
    proposal_index: int,
    board_lists: Sequence[BoardListSummary],
    existing_cards: Sequence[CardSummary],
    members: Sequence[MemberWorkloadItem],
    duplicate_check_cards: Sequence[CardSummary] | None = None,
    embedder: Any | None = None,
    embedding_cache: dict[str, Sequence[float]] | None = None,
) -> ProposedAction:
    action_type, summary, payload = parse_proposal_envelope(arguments)
    client_proposal_id = f"prop-{proposal_index}"
    dup_pool = (
        duplicate_check_cards if duplicate_check_cards is not None else existing_cards
    )
    cache = embedding_cache if embedding_cache is not None else {}

    if action_type == "CREATE_CARD":
        draft = _normalize_card_draft(payload, board_lists=board_lists, members=members)
        dup, severity = check_duplicate_card(
            str(draft["title"]),
            dup_pool,
            embedder=embedder,
            embedding_cache=cache,
        )
        if dup is not None and severity == "hard":
            raise ProposalValidationError(
                "duplicate_card",
                f"Similar card already exists on this Board: '{dup.title}'.",
                matchedCardId=dup.id,
                matchedCardTitle=dup.title,
            )
        if dup is not None and severity == "soft":
            draft["duplicateWarning"] = (
                f"Possible duplicate of existing card '{dup.title}' ({dup.id})."
            )
        return ProposedAction(client_proposal_id, action_type, summary, draft, ())

    if action_type == "CREATE_CARDS_BATCH":
        raw_items = payload.get("items")
        if (
            not isinstance(raw_items, list)
            or not 1 <= len(raw_items) <= MAX_BATCH_ITEMS
        ):
            raise ProposalValidationError(
                "invalid_proposal",
                f"items must contain between 1 and {MAX_BATCH_ITEMS} entries.",
            )
        items: list[dict[str, object]] = []
        skipped: list[dict[str, object]] = []
        seen_batch_cards: list[CardSummary] = list(dup_pool)
        used_keys: set[str] = set()
        assigned_deltas: dict[str, int] = {}
        for raw_item in raw_items:
            if not isinstance(raw_item, dict):
                raise ProposalValidationError(
                    "invalid_proposal", "Each batch item must be an object."
                )
            deltas_snapshot = dict(assigned_deltas)
            draft = _normalize_card_draft(
                raw_item,
                board_lists=board_lists,
                members=members,
                assigned_deltas=assigned_deltas,
            )
            title = str(draft["title"])
            dup, severity = check_duplicate_card(
                title,
                seen_batch_cards,
                embedder=embedder,
                embedding_cache=cache,
            )
            if dup is not None and severity == "hard":
                assigned_deltas.clear()
                assigned_deltas.update(deltas_snapshot)
                skipped.append(
                    {
                        "title": title,
                        "matchedCardId": dup.id,
                        "matchedCardTitle": dup.title,
                    }
                )
                continue
            if dup is not None and severity == "soft":
                draft["duplicateWarning"] = (
                    f"Possible duplicate of existing card '{dup.title}' ({dup.id})."
                )
            raw_key = _clean_text(
                raw_item.get("clientKey"), field_name="clientKey", max_len=64
            )
            key = (
                raw_key
                if raw_key and raw_key not in used_keys
                else f"item-{len(items) + 1}"
            )
            used_keys.add(key)
            draft["clientKey"] = key
            items.append(draft)
            seen_batch_cards.append(CardSummary(key, title, "MEDIUM", "TODO", ""))
        if not items:
            raise ProposalValidationError(
                "all_duplicates",
                "All proposed cards already exist on this Board or duplicate "
                "each other.",
                skippedDuplicates=skipped,
            )
        batch_payload: dict[str, object] = {"items": items}
        if skipped:
            batch_payload["skippedDuplicates"] = skipped
        return ProposedAction(
            client_proposal_id, action_type, summary, batch_payload, ()
        )

    if action_type == "CREATE_QUICK_NOTE":
        content = _clean_text(
            payload.get("content"),
            field_name="content",
            max_len=MAX_QUICK_NOTE_CHARS,
            required=True,
        )
        assert content is not None
        rationale = _clean_text(
            payload.get("rationale"),
            field_name="rationale",
            max_len=MAX_RATIONALE_CHARS,
        )
        note_payload: dict[str, object] = {"content": content}
        if rationale is not None:
            note_payload["rationale"] = rationale
        return ProposedAction(
            client_proposal_id, action_type, summary, note_payload, ()
        )

    card_id = _clean_text(
        payload.get("cardId"), field_name="cardId", max_len=128, required=True
    )
    assert card_id is not None
    card = _require_card_in_board(card_id, existing_cards)
    rationale = _clean_text(
        payload.get("rationale"), field_name="rationale", max_len=MAX_RATIONALE_CHARS
    )

    if action_type == "UPDATE_CARD":
        res_payload: dict[str, object] = {"cardId": card.id}
        has_change = False
        if "title" in payload and payload["title"] is not None:
            title_val = _clean_text(
                payload["title"],
                field_name="title",
                max_len=MAX_TITLE_CHARS,
                required=True,
            )
            res_payload["title"] = title_val
            has_change = True
        if "description" in payload:
            raw_desc = payload["description"]
            if raw_desc is None:
                res_payload["description"] = None
                has_change = True
            else:
                if (
                    not isinstance(raw_desc, str)
                    or len(raw_desc) > MAX_UPDATE_DESCRIPTION_CHARS
                ):
                    raise ProposalValidationError(
                        "invalid_proposal",
                        "description must be a string up to "
                        f"{MAX_UPDATE_DESCRIPTION_CHARS} characters or null.",
                    )
                res_payload["description"] = redact_secrets(raw_desc)
                has_change = True
        if "priority" in payload and payload["priority"] is not None:
            prio = payload["priority"]
            if not isinstance(prio, str) or prio.upper() not in VALID_PRIORITIES:
                raise ProposalValidationError(
                    "invalid_proposal",
                    "priority must be one of LOW, MEDIUM, HIGH, URGENT.",
                )
            res_payload["priority"] = prio.upper()
            has_change = True
        if "labelIds" in payload and payload["labelIds"] is not None:
            res_payload["labelIds"] = _clean_uuid_list(
                payload["labelIds"],
                field_name="labelIds",
                max_items=50,
                allow_empty=True,
            )
            has_change = True
        if "toggleTaskIds" in payload and payload["toggleTaskIds"] is not None:
            res_payload["toggleTaskIds"] = _clean_uuid_list(
                payload["toggleTaskIds"],
                field_name="toggleTaskIds",
                max_items=50,
                allow_empty=False,
            )
            has_change = True
        if not has_change:
            raise ProposalValidationError(
                "invalid_proposal",
                "UPDATE_CARD requires at least one change field.",
            )
        if not card.updated_at:
            raise ProposalValidationError(
                "missing_card_version",
                "A fresh card updatedAt version is required for UPDATE_CARD; "
                "call get_card_details first.",
            )
        res_payload["expectedUpdatedAt"] = card.updated_at
        if rationale is not None:
            res_payload["rationale"] = rationale
        return ProposedAction(
            client_proposal_id,
            action_type,
            summary,
            res_payload,
            (build_target_snapshot(card),),
        )

    if action_type == "ADD_CARD_COMMENT":
        content = _clean_text(
            payload.get("content"),
            field_name="content",
            max_len=MAX_COMMENT_CHARS,
            required=True,
        )
        assert content is not None
        res_payload = {"cardId": card.id, "content": content}
        if rationale is not None:
            res_payload["rationale"] = rationale
        snapshots = (build_target_snapshot(card),) if card.updated_at else ()
        return ProposedAction(
            client_proposal_id, action_type, summary, res_payload, snapshots
        )

    if action_type == "ARCHIVE_CARD":
        if not card.updated_at:
            raise ProposalValidationError(
                "missing_card_version",
                "A fresh card updatedAt version is required for ARCHIVE_CARD; "
                "call get_card_details first.",
            )
        res_payload = {
            "cardId": card.id,
            "expectedUpdatedAt": card.updated_at,
        }
        if rationale is not None:
            res_payload["rationale"] = rationale
        return ProposedAction(
            client_proposal_id,
            action_type,
            summary,
            res_payload,
            (build_target_snapshot(card),),
        )

    if action_type == "BREAKDOWN_CARD_TASKS":
        raw_tasks = payload.get("items")
        if (
            not isinstance(raw_tasks, list)
            or not 1 <= len(raw_tasks) <= MAX_BATCH_ITEMS
        ):
            raise ProposalValidationError(
                "invalid_proposal",
                f"items must contain between 1 and {MAX_BATCH_ITEMS} tasks.",
            )
        tasks: list[dict[str, object]] = []
        used_keys: set[str] = set()
        for idx, raw_task in enumerate(raw_tasks, start=1):
            if not isinstance(raw_task, dict):
                raise ProposalValidationError(
                    "invalid_proposal", "Each task item must be an object."
                )
            task_title = _clean_text(
                raw_task.get("title"),
                field_name="title",
                max_len=MAX_TITLE_CHARS,
                required=True,
            )
            raw_key = _clean_text(
                raw_task.get("clientKey"), field_name="clientKey", max_len=64
            )
            key = raw_key if raw_key and raw_key not in used_keys else f"task-{idx}"
            used_keys.add(key)
            entry: dict[str, object] = {"clientKey": key, "title": task_title}
            pos = raw_task.get("position")
            if pos is not None:
                entry["position"] = _validate_position(pos, field_name="task position")
            tasks.append(entry)
        res_payload: dict[str, object] = {"cardId": card.id, "items": tasks}
        if rationale is not None:
            res_payload["rationale"] = rationale
        return ProposedAction(
            client_proposal_id,
            action_type,
            summary,
            res_payload,
            (build_target_snapshot(card),),
        )

    if action_type == "RESCHEDULE_CARD":
        start_str, start_d = _parse_iso_dt(
            payload.get("startDate"), field_name="startDate"
        )
        due_str, due_d = _parse_iso_dt(payload.get("dueDate"), field_name="dueDate")
        if start_str is None and due_str is None:
            raise ProposalValidationError(
                "invalid_proposal", "RESCHEDULE_CARD requires startDate or dueDate."
            )
        _validate_date_order(start_d, due_d)
        res_payload = {"cardId": card.id}
        if start_str is not None:
            res_payload["startDate"] = start_str
        if due_str is not None:
            res_payload["dueDate"] = due_str
        if rationale is not None:
            res_payload["rationale"] = rationale
        return ProposedAction(
            client_proposal_id,
            action_type,
            summary,
            res_payload,
            (build_target_snapshot(card),),
        )

    if action_type == "REASSIGN_CARD":
        required_specialty = _clean_text(
            payload.get("requiredSpecialty"),
            field_name="requiredSpecialty",
            max_len=120,
        )
        required_skills = _clean_str_list(
            payload.get("requiredSkills"), field_name="requiredSkills", max_items=15
        )
        requested_ids = _clean_str_list(
            payload.get("suggestedAssigneeIds"),
            field_name="suggestedAssigneeIds",
            max_items=10,
        )
        approved, warning = validate_and_enrich_assignees(
            requested_ids,
            members,
            required_specialty=required_specialty,
            required_skills=required_skills,
        )
        res_payload = {
            "cardId": card.id,
            "suggestedAssigneeIds": approved,
            "assignmentWarning": warning,
        }
        if required_specialty is not None:
            res_payload["requiredSpecialty"] = required_specialty
        if required_skills:
            res_payload["requiredSkills"] = required_skills
        if rationale is not None:
            res_payload["rationale"] = rationale
        return ProposedAction(
            client_proposal_id,
            action_type,
            summary,
            res_payload,
            (build_target_snapshot(card),),
        )

    if action_type == "MOVE_CARD":
        target_list_id = _clean_text(
            payload.get("targetListId"),
            field_name="targetListId",
            max_len=128,
            required=True,
        )
        assert target_list_id is not None
        _require_list_in_board(target_list_id, board_lists)
        res_payload = {"cardId": card.id, "targetListId": target_list_id}
        pos = payload.get("position")
        if pos is not None:
            res_payload["position"] = _validate_position(pos, field_name="position")
        if rationale is not None:
            res_payload["rationale"] = rationale
        return ProposedAction(
            client_proposal_id,
            action_type,
            summary,
            res_payload,
            (build_target_snapshot(card),),
        )

    # LINK_DEPENDENCIES
    raw_deps = _clean_str_list(
        payload.get("dependsOnCardIds"),
        field_name="dependsOnCardIds",
        max_items=MAX_BATCH_ITEMS,
    )
    if not raw_deps:
        raise ProposalValidationError(
            "invalid_proposal", "dependsOnCardIds must contain at least one card ID."
        )
    dep_ids: list[str] = []
    dep_cards: list[CardSummary] = []
    for dep_id in raw_deps:
        if dep_id == card.id:
            raise ProposalValidationError(
                "invalid_proposal", "A card cannot depend on itself."
            )
        if dep_id in dep_ids:
            continue
        dep_cards.append(_require_card_in_board(dep_id, existing_cards))
        dep_ids.append(dep_id)
    res_payload = {"cardId": card.id, "dependsOnCardIds": dep_ids}
    if rationale is not None:
        res_payload["rationale"] = rationale
    snapshots = (
        build_target_snapshot(card),
        *(build_target_snapshot(dep) for dep in dep_cards),
    )
    return ProposedAction(
        client_proposal_id, action_type, summary, res_payload, snapshots
    )


def _clean_uuid_list(
    value: object,
    *,
    field_name: str,
    max_items: int,
    allow_empty: bool,
) -> list[str]:
    if not isinstance(value, list) or len(value) > max_items:
        raise ProposalValidationError(
            "invalid_proposal",
            f"{field_name} must be a list of up to {max_items} UUIDs.",
        )
    if not allow_empty and not value:
        raise ProposalValidationError(
            "invalid_proposal",
            f"{field_name} must contain at least one UUID.",
        )
    result: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ProposalValidationError(
                "invalid_proposal",
                f"Each entry in {field_name} must be a valid UUID.",
            )
        try:
            normalized = str(UUID(item.strip()))
        except (ValueError, AttributeError) as exc:
            raise ProposalValidationError(
                "invalid_proposal",
                f"Each entry in {field_name} must be a valid UUID.",
            ) from exc
        if normalized not in result:
            result.append(normalized)
    return result


def format_proposed_action_ack(action: ProposedAction) -> str:
    return json.dumps(
        {
            "status": "proposed",
            "clientProposalId": action.client_proposal_id,
            "actionType": action.action_type,
            "summary": action.summary,
            "payloadJson": action.payload_json,
        },
        ensure_ascii=False,
    )


def format_proposal_error(error: ProposalValidationError) -> str:
    body: dict[str, object] = {"error": error.code, "message": error.safe_message}
    body.update(error.details)
    return json.dumps(body, ensure_ascii=False)
