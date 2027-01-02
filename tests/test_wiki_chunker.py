"""Unit tests for heading-aware Markdown wiki chunker."""

from __future__ import annotations

from src.wiki.chunker import chunk_wiki_markdown, slugify_heading_anchor


def test_empty_and_whitespace_markdown_return_no_chunks() -> None:
    assert chunk_wiki_markdown("") == []
    assert chunk_wiki_markdown("   \n\t\n  ") == []


def test_no_heading_markdown_produces_single_chunk_with_exact_offsets() -> None:
    source = "Intro paragraph without any headings.\nSecond line."
    chunks = chunk_wiki_markdown(source)
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.chunk_index == 0
    assert chunk.heading_anchor is None
    assert source[chunk.char_start : chunk.char_end] == chunk.content
    assert chunk.content == source


def test_splits_by_h1_h2_h3_and_ignores_fenced_code_headings() -> None:
    source = (
        "# System Overview\n"
        "High level intro.\n\n"
        "## Architecture & API\n"
        "```bash\n"
        "# This is a shell comment, not a heading\n"
        "echo hello\n"
        "```\n"
        "Service notes.\n\n"
        "### Authentication Flow\n"
        "Bearer tokens only.\n"
    )
    chunks = chunk_wiki_markdown(source)
    assert [c.heading_anchor for c in chunks] == [
        "system-overview",
        "architecture-api",
        "authentication-flow",
    ]
    assert chunks[1].heading_path == "System Overview > Architecture & API"
    assert (
        chunks[2].heading_path
        == "System Overview > Architecture & API > Authentication Flow"
    )
    assert "# This is a shell comment" in chunks[1].content
    for chunk in chunks:
        assert source[chunk.char_start : chunk.char_end] == chunk.content


def test_splits_long_section_while_preserving_anchor_and_offsets() -> None:
    body = "\n\n".join(f"Paragraph {i} " + ("detail " * 25) for i in range(6))
    source = f"## Long Section\n{body}"
    chunks = chunk_wiki_markdown(source, max_chars=250)
    assert len(chunks) > 1
    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == idx
        assert chunk.heading_anchor == "long-section"
        assert source[chunk.char_start : chunk.char_end] == chunk.content


def test_slugify_heading_anchor_handles_unicode_and_punctuation() -> None:
    assert slugify_heading_anchor("Architecture & API") == "architecture-api"
    assert slugify_heading_anchor("Hướng dẫn Triển khai") == "huong-dan-trien-khai"
    assert slugify_heading_anchor("!!!") == "section"
