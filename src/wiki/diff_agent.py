"""AI Auto-Wiki Diff Generator & Stale Doc Review Agent."""

from __future__ import annotations

import difflib
import json
import os
import re
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, Field

from src.wiki.chunker import chunk_wiki_markdown, slugify_heading_anchor

_MAX_PROMPT_MARKDOWN_CHARS = 24_000
_MAX_PROMPT_ITEM_CHARS = 600
_STOP_WORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "into",
        "over",
        "under",
        "about",
        "your",
        "our",
        "are",
        "was",
        "were",
        "has",
        "have",
        "had",
        "add",
        "fix",
        "update",
        "docs",
        "doc",
        "page",
        "wiki",
        "pr",
        "card",
        "feat",
        "chore",
        "refactor",
        "test",
    }
)
_TOKEN_RE = re.compile(r"[a-z0-9]{3,}")

LlmJsonFn = Callable[[str, str], str]


class CompletedCardInput(BaseModel):
    key: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=300)
    description: str | None = Field(default=None, max_length=4000)
    completed_at: str | None = None


class MergedPrInput(BaseModel):
    number: int | None = None
    title: str = Field(min_length=1, max_length=300)
    url: str = Field(min_length=1, max_length=2048)
    summary: str | None = Field(default=None, max_length=4000)


class ProposeWikiUpdateRequest(BaseModel):
    page_title: str = Field(min_length=1, max_length=300)
    current_markdown: str = Field(default="", max_length=200_000)
    completed_cards: list[CompletedCardInput] = Field(
        default_factory=list, max_length=50
    )
    merged_prs: list[MergedPrInput] = Field(default_factory=list, max_length=50)
    instruction: str | None = Field(default=None, max_length=2000)
    api_key: str | None = Field(default=None, max_length=512)


class ProposeWikiUpdateResponse(BaseModel):
    summary: str
    proposed_markdown: str
    unified_diff: str
    changed_sections: list[str]
    source_refs: list[str]
    used_llm: bool


class RecentChangeInput(BaseModel):
    kind: Literal["card", "pr"]
    ref: str = Field(min_length=1, max_length=256)
    title: str = Field(min_length=1, max_length=300)
    summary: str | None = Field(default=None, max_length=2000)
    occurred_at: str | None = None


class CheckStalenessRequest(BaseModel):
    page_title: str = Field(min_length=1, max_length=300)
    page_headings: list[str] = Field(default_factory=list, max_length=100)
    page_updated_at: str | None = None
    recent_changes: list[RecentChangeInput] = Field(default_factory=list, max_length=50)
    api_key: str | None = Field(default=None, max_length=512)


class CheckStalenessResponse(BaseModel):
    is_stale: bool
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str
    suggested_sections: list[str]
    used_llm: bool


class _LlmUpdatePayload(BaseModel):
    summary: str = Field(min_length=1)
    proposed_markdown: str = Field(min_length=1)


class _LlmStalenessPayload(BaseModel):
    is_stale: bool
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(min_length=1)
    suggested_sections: list[str] = Field(default_factory=list)


def _extract_source_refs(
    cards: list[CompletedCardInput],
    prs: list[MergedPrInput],
) -> list[str]:
    refs: list[str] = []
    seen: set[str] = set()

    for card in cards:
        raw = card.key.strip().upper()
        normalized = raw if raw.startswith("#") else f"#{raw}"
        if normalized not in seen:
            seen.add(normalized)
            refs.append(normalized)

    for pr in prs:
        ref = f"PR #{pr.number}" if pr.number is not None else pr.url.strip()
        if ref and ref not in seen:
            seen.add(ref)
            refs.append(ref)

    return refs


def _build_unified_diff(
    page_title: str,
    current_markdown: str,
    proposed_markdown: str,
) -> str:
    slug = slugify_heading_anchor(page_title)
    diff_lines = difflib.unified_diff(
        current_markdown.splitlines(keepends=True),
        proposed_markdown.splitlines(keepends=True),
        fromfile=f"a/{slug}.md",
        tofile=f"b/{slug}.md",
    )
    return "".join(diff_lines)


def detect_changed_sections(
    current_markdown: str,
    proposed_markdown: str,
) -> list[str]:
    """Return heading paths/anchors whose chunk content changed."""

    def _map_sections(md: str) -> dict[str, str]:
        mapping: dict[str, str] = {}
        for chunk in chunk_wiki_markdown(md):
            key = chunk.heading_path or chunk.heading_anchor or "Document"
            prev = mapping.get(key, "")
            mapping[key] = f"{prev}\n{chunk.content}".strip() if prev else chunk.content
        return mapping

    before = _map_sections(current_markdown)
    after = _map_sections(proposed_markdown)

    changed: list[str] = []
    for key in dict.fromkeys([*before.keys(), *after.keys()]):
        if before.get(key, "") != after.get(key, ""):
            changed.append(key)
    return changed


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _resolve_llm_key(request_api_key: str | None) -> str | None:
    candidate = (request_api_key or "").strip()
    if candidate:
        return candidate
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        val = (os.environ.get(env_name) or "").strip()
        if val:
            return val
    return None


def _build_update_prompt(request: ProposeWikiUpdateRequest) -> str:
    truncated_md = request.current_markdown[:_MAX_PROMPT_MARKDOWN_CHARS]
    cards_block = [
        f"- {c.key}: {c.title}"
        + (
            f" — {(c.description or '')[:_MAX_PROMPT_ITEM_CHARS]}"
            if c.description
            else ""
        )
        for c in request.completed_cards
    ]
    prs_block = [
        f"- PR #{p.number}: {p.title} ({p.url})"
        if p.number is not None
        else f"- {p.title} ({p.url})"
        for p in request.merged_prs
    ]
    parts = [
        "You are updating a technical wiki page strictly from provided sources.",
        "Never invent features not supported by the completed cards or merged PRs.",
        'Return ONLY valid JSON: {"summary": "...", "proposed_markdown": "..."}.',
        f"Page title: {request.page_title}",
    ]
    if request.instruction:
        parts.append(f"Instruction: {request.instruction}")
    parts.append(f"Current markdown:\n{truncated_md}")
    if cards_block:
        parts.append("Completed cards:\n" + "\n".join(cards_block))
    if prs_block:
        parts.append("Merged PRs:\n" + "\n".join(prs_block))
    return "\n\n".join(parts)


def _deterministic_proposed_markdown(request: ProposeWikiUpdateRequest) -> str:
    base = request.current_markdown.rstrip()
    if not base:
        base = f"# {request.page_title}"

    update_lines: list[str] = []
    for card in request.completed_cards:
        key = card.key.strip().upper()
        ref = key if key.startswith("#") else f"#{key}"
        line = f"- {ref}: {card.title}"
        if card.description:
            desc = " ".join(card.description.split())[:220]
            line = f"{line} — {desc}"
        update_lines.append(line)

    for pr in request.merged_prs:
        label = f"PR #{pr.number}: {pr.title}" if pr.number is not None else pr.title
        line = f"- [{label}]({pr.url})"
        if pr.summary:
            summary = " ".join(pr.summary.split())[:220]
            line = f"{line} — {summary}"
        update_lines.append(line)

    if not update_lines:
        return base

    section = "## Recent Updates\n\n" + "\n".join(update_lines)
    if "## Recent Updates" in base:
        head, _sep, _tail = base.partition("## Recent Updates")
        return f"{head.rstrip()}\n\n{section}"
    return f"{base}\n\n{section}"


def propose_wiki_update(
    request: ProposeWikiUpdateRequest,
    *,
    llm_fn: LlmJsonFn | None = None,
) -> ProposeWikiUpdateResponse:
    """Generate a grounded WikiPage update proposal with guaranteed unified diff."""
    source_refs = _extract_source_refs(request.completed_cards, request.merged_prs)
    api_key = _resolve_llm_key(request.api_key)

    proposed_markdown: str | None = None
    summary: str | None = None
    used_llm = False

    if llm_fn is not None and (api_key or True):
        try:
            prompt = _build_update_prompt(request)
            raw = llm_fn(prompt, api_key or "")
            parsed = _LlmUpdatePayload.model_validate(
                json.loads(_strip_json_fences(raw))
            )
            proposed_markdown = parsed.proposed_markdown
            summary = parsed.summary
            used_llm = True
        except Exception:
            proposed_markdown = None
            summary = None
            used_llm = False

    if proposed_markdown is None or summary is None:
        proposed_markdown = _deterministic_proposed_markdown(request)
        if source_refs:
            summary = (
                f"Updated '{request.page_title}' with "
                f"{len(request.completed_cards)} completed card(s) and "
                f"{len(request.merged_prs)} merged PR(s)."
            )
        else:
            summary = (
                "No completed cards or merged PRs supplied "
                f"for '{request.page_title}'."
            )

    unified_diff = _build_unified_diff(
        request.page_title,
        request.current_markdown,
        proposed_markdown,
    )
    changed_sections = detect_changed_sections(
        request.current_markdown,
        proposed_markdown,
    )

    return ProposeWikiUpdateResponse(
        summary=summary,
        proposed_markdown=proposed_markdown,
        unified_diff=unified_diff,
        changed_sections=changed_sections,
        source_refs=source_refs,
        used_llm=used_llm,
    )


def _tokenize(text: str) -> set[str]:
    return {
        tok
        for tok in _TOKEN_RE.findall(text.lower())
        if tok not in _STOP_WORDS
    }


def check_wiki_staleness(
    request: CheckStalenessRequest,
    *,
    llm_fn: LlmJsonFn | None = None,
) -> CheckStalenessResponse:
    """Evaluate whether recent card/PR changes make a WikiPage potentially stale."""
    if not request.recent_changes:
        return CheckStalenessResponse(
            is_stale=False,
            confidence=1.0,
            reason="No newer linked changes found.",
            suggested_sections=[],
            used_llm=False,
        )

    api_key = _resolve_llm_key(request.api_key)
    if llm_fn is not None and (api_key or True):
        try:
            changes_lines = [
                f"- [{c.kind.upper()}] {c.ref}: {c.title}"
                + (f" — {(c.summary or '')[:300]}" if c.summary else "")
                for c in request.recent_changes
            ]
            prompt = (
                "Decide if this wiki page is stale given recent changes. "
                "Return ONLY JSON: "
                '{"is_stale": bool, "confidence": 0.0-1.0, '
                '"reason": "...", "suggested_sections": ["..."]}.\n\n'
                f"Page title: {request.page_title}\n"
                f"Headings: {', '.join(request.page_headings)}\n"
                "Recent changes:\n" + "\n".join(changes_lines)
            )
            raw = llm_fn(prompt, api_key or "")
            parsed = _LlmStalenessPayload.model_validate(
                json.loads(_strip_json_fences(raw))
            )
            return CheckStalenessResponse(
                is_stale=parsed.is_stale,
                confidence=round(parsed.confidence, 2),
                reason=parsed.reason,
                suggested_sections=parsed.suggested_sections,
                used_llm=True,
            )
        except Exception:
            pass

    title_tokens = _tokenize(request.page_title)
    heading_tokens = {
        heading: _tokenize(heading)
        for heading in request.page_headings
        if heading.strip()
    }
    all_page_tokens = set(title_tokens)
    for toks in heading_tokens.values():
        all_page_tokens |= toks

    matching_refs: list[str] = []
    suggested_sections: list[str] = []
    max_overlap = 0

    for change in request.recent_changes:
        change_tokens = _tokenize(f"{change.title} {change.summary or ''}")
        overlap = change_tokens & all_page_tokens
        if not overlap:
            continue
        matching_refs.append(change.ref)
        max_overlap = max(max_overlap, len(overlap))
        for heading, h_tokens in heading_tokens.items():
            if change_tokens & h_tokens and heading not in suggested_sections:
                suggested_sections.append(heading)

    if not matching_refs:
        return CheckStalenessResponse(
            is_stale=False,
            confidence=0.85,
            reason="Recent changes do not overlap with this page's title or sections.",
            suggested_sections=[],
            used_llm=False,
        )

    confidence = min(0.95, round(0.6 + 0.1 * max_overlap, 2))
    refs_label = ", ".join(dict.fromkeys(matching_refs))
    return CheckStalenessResponse(
        is_stale=True,
        confidence=confidence,
        reason=f"Recent change(s) overlap with page content: {refs_label}.",
        suggested_sections=suggested_sections,
        used_llm=False,
    )
