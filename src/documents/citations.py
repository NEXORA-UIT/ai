"""Shared citation formatting helpers for Q&A and Agent responses."""

from __future__ import annotations

DEFAULT_SNIPPET_MAX_CHARS = 280


def build_citation_snippet(
    content: str, *, max_chars: int = DEFAULT_SNIPPET_MAX_CHARS
) -> str:
    """Normalize whitespace and trim chunk content into a compact preview."""
    if max_chars <= 0:
        return ""
    normalized = " ".join(content.split())
    if len(normalized) <= max_chars:
        return normalized
    if max_chars <= 3:
        return normalized[:max_chars]

    cutoff = max_chars - 3
    prefix = normalized[: cutoff + 1]
    space_index = prefix.rfind(" ")
    if space_index >= cutoff // 2:
        trimmed = prefix[:space_index].rstrip()
    else:
        trimmed = normalized[:cutoff].rstrip()
    return f"{trimmed}..."
