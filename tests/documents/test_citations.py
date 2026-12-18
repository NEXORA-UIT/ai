"""Tests for citation snippet formatting."""

from __future__ import annotations

from src.documents.citations import DEFAULT_SNIPPET_MAX_CHARS, build_citation_snippet


def test_build_citation_snippet_collapses_whitespace_and_preserves_unicode() -> None:
    raw = "  Tài liệu\t\ndự   án\r\nNexora   v2.0 \n "
    assert build_citation_snippet(raw) == "Tài liệu dự án Nexora v2.0"


def test_build_citation_snippet_returns_empty_for_blank_input() -> None:
    assert build_citation_snippet(" \n\t ") == ""
    assert build_citation_snippet("") == ""


def test_build_citation_snippet_truncates_within_default_limit() -> None:
    long_text = " ".join(["nexora"] * 80)
    snippet = build_citation_snippet(long_text)
    assert len(snippet) <= DEFAULT_SNIPPET_MAX_CHARS
    assert snippet.endswith("...")
    assert not snippet.removesuffix("...").endswith(" ")


def test_build_citation_snippet_handles_single_long_token() -> None:
    token = "á" * 350
    snippet = build_citation_snippet(token, max_chars=280)
    assert len(snippet) == 280
    assert snippet == ("á" * 277) + "..."
