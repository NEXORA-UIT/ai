"""Heading-aware Markdown chunker for Living Wiki pages."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

DEFAULT_MAX_CHUNK_CHARS = 1800
_HEADING_RE = re.compile(r"^(#{1,3})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_FENCE_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})[ \t]*[^\r\n]*$")


@dataclass(frozen=True)
class WikiHeadingChunk:
    """Single Markdown section chunk with exact character offsets in source text."""

    chunk_index: int
    heading_anchor: str | None
    heading_path: str | None
    char_start: int
    char_end: int
    content: str


def slugify_heading_anchor(heading_text: str) -> str:
    """Convert heading text into a lowercase URL-safe kebab anchor."""
    cleaned = heading_text.strip()
    normalized = unicodedata.normalize("NFKD", cleaned)
    stripped = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    stripped = stripped.replace("đ", "d").replace("Đ", "d").lower()
    slug = re.sub(r"[^a-z0-9]+", "-", stripped).strip("-")
    return slug or "section"


def _split_long_range(
    source: str,
    start: int,
    end: int,
    max_chars: int,
) -> list[tuple[int, int]]:
    """Split a span into sub-spans <= max_chars preferring newline breaks."""
    spans: list[tuple[int, int]] = []
    cursor = start

    while cursor < end:
        while cursor < end and source[cursor].isspace():
            cursor += 1
        if cursor >= end:
            break

        raw_end = min(end, cursor + max_chars)
        if raw_end < end:
            split_at = source.rfind("\n\n", cursor, raw_end)
            if split_at <= cursor + max_chars // 3:
                split_at = source.rfind("\n", cursor, raw_end)
            if split_at <= cursor + max_chars // 3:
                split_at = source.rfind(" ", cursor, raw_end)
            if split_at > cursor:
                raw_end = split_at

        trimmed_end = raw_end
        while trimmed_end > cursor and source[trimmed_end - 1].isspace():
            trimmed_end -= 1

        if trimmed_end > cursor:
            spans.append((cursor, trimmed_end))
        cursor = raw_end

    return spans


def chunk_wiki_markdown(
    content_markdown: str,
    *,
    max_chars: int = DEFAULT_MAX_CHUNK_CHARS,
) -> list[WikiHeadingChunk]:
    """Chunk Markdown by H1/H2/H3 headings while ignoring fenced code blocks."""
    if max_chars < 1:
        raise ValueError("max_chars must be at least 1")
    if not content_markdown or not content_markdown.strip():
        return []

    lines = content_markdown.splitlines(keepends=True)
    sections: list[tuple[str | None, str | None, int, int]] = []
    heading_stack: list[tuple[int, str]] = []

    current_anchor: str | None = None
    current_path: str | None = None
    current_start = 0
    offset = 0
    in_fence = False
    fence_char = ""
    fence_len = 0
    anchor_counts: dict[str, int] = {}

    for line in lines:
        line_start = offset
        offset += len(line)
        line_stripped = line.rstrip("\r\n")

        fence_match = _FENCE_RE.match(line_stripped)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif (
                marker[0] == fence_char
                and len(marker) >= fence_len
                and not line_stripped[len(marker) :].strip()
            ):
                in_fence = False
                fence_char = ""
                fence_len = 0
            continue

        if in_fence:
            continue

        heading_match = _HEADING_RE.match(line_stripped)
        if not heading_match:
            continue

        if content_markdown[current_start:line_start].strip():
            sections.append((current_anchor, current_path, current_start, line_start))

        level = len(heading_match.group(1))
        title = heading_match.group(2).strip()
        while heading_stack and heading_stack[-1][0] >= level:
            heading_stack.pop()
        heading_stack.append((level, title))

        base_anchor = slugify_heading_anchor(title)
        anchor_counts[base_anchor] = anchor_counts.get(base_anchor, 0) + 1
        current_anchor = (
            base_anchor
            if anchor_counts[base_anchor] == 1
            else f"{base_anchor}-{anchor_counts[base_anchor]}"
        )
        current_path = " > ".join(item[1] for item in heading_stack)
        current_start = line_start

    if content_markdown[current_start:].strip():
        sections.append(
            (current_anchor, current_path, current_start, len(content_markdown))
        )

    chunks: list[WikiHeadingChunk] = []
    for anchor, path, sec_start, sec_end in sections:
        for span_start, span_end in _split_long_range(
            content_markdown, sec_start, sec_end, max_chars
        ):
            chunks.append(
                WikiHeadingChunk(
                    chunk_index=len(chunks),
                    heading_anchor=anchor,
                    heading_path=path,
                    char_start=span_start,
                    char_end=span_end,
                    content=content_markdown[span_start:span_end],
                )
            )

    return chunks
