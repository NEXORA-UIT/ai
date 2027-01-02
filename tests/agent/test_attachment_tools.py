"""Unit tests for bounded attachment extraction (text + Tika/Python fallback)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.agent.attachment_tools import (
    MAX_ATTACHMENT_BYTES,
    MAX_ATTACHMENT_TEXT_CHARS,
    extract_attachment_text,
    validate_attachment_extension,
)
from src.documents.models import ExtractionResult
from src.ingestion.exceptions import TikaConnectionError, TikaExtractionError


@pytest.mark.parametrize(
    "name,expected",
    [
        ("spec.PDF", ".pdf"),
        ("plan.docx", ".docx"),
        ("notes.txt", ".txt"),
        ("README.md", ".md"),
        ("metrics.csv", ".csv"),
        ("config.json", ".json"),
    ],
)
def test_validate_attachment_extension_allows_safe_text_types(
    name: str, expected: str
) -> None:
    assert validate_attachment_extension(name) == expected


@pytest.mark.parametrize(
    "name", ["photo.png", "icon.svg", "archive.zip", "page.html", "run.exe", "noext"]
)
def test_validate_attachment_extension_rejects_disallowed_types(name: str) -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        validate_attachment_extension(name)


def test_extract_attachment_text_enforces_size_limit() -> None:
    with pytest.raises(ValueError, match="5 MB"):
        extract_attachment_text(b"x" * (MAX_ATTACHMENT_BYTES + 1), "notes.txt")


def test_extract_plain_text_strips_nul_redacts_secrets_and_truncates() -> None:
    raw = (
        "Hello\x00world key=sk-1234567890abcdefghijklmnop "
        + ("a" * (MAX_ATTACHMENT_TEXT_CHARS + 500))
    ).encode("utf-8")
    text, truncated = extract_attachment_text(raw, "notes.md", "text/markdown")

    assert "\x00" not in text
    assert "sk-1234567890abcdefghijklmnop" not in text
    assert "[REDACTED]" in text or "***" in text or "REDACTED" in text.upper()
    assert len(text) == MAX_ATTACHMENT_TEXT_CHARS
    assert truncated is True


def test_extract_pdf_uses_tika_and_cleans_up_temp_file() -> None:
    seen_paths: list[Path] = []

    class FakeTika:
        def extract_validated_file(self, validated):
            seen_paths.append(validated.path)
            assert validated.path.exists()
            return ExtractionResult(
                raw_text="PDF body with AIzaSyDummySecretValue123456789012345",
                file_name="spec.pdf",
                mime_type="application/pdf",
                metadata={},
                page_count=1,
            )

    text, truncated = extract_attachment_text(
        b"%PDF-1.4 dummy", "spec.pdf", "application/pdf", tika_client=FakeTika()
    )
    assert "PDF body" in text
    assert "AIzaSyDummySecretValue123456789012345" not in text
    assert truncated is False
    assert seen_paths and not seen_paths[0].exists()


@pytest.mark.parametrize(
    "err", [TikaConnectionError("down"), TikaExtractionError("bad")]
)
def test_extract_docx_falls_back_to_python_when_tika_fails(monkeypatch, err) -> None:
    class FailingTika:
        def extract_validated_file(self, validated):
            raise err

    called = {}

    def fake_fallback(content: bytes, file_name: str, mime_type: str, max_pages=None):
        called["args"] = (content, file_name, mime_type)
        return ExtractionResult(
            raw_text="Fallback DOCX content",
            file_name=file_name,
            mime_type=mime_type,
            metadata={},
            page_count=1,
        )

    monkeypatch.setattr(
        "src.agent.attachment_tools.extract_with_python_fallback",
        fake_fallback,
    )

    text, truncated = extract_attachment_text(
        b"PK\x03\x04fake",
        "brief.docx",
        "application/octet-stream",
        tika_client=FailingTika(),
    )
    assert text == "Fallback DOCX content"
    assert truncated is False
    assert called["args"][1] == "brief.docx"
    assert called["args"][2] == (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )


def test_redact_secrets_is_linear_time_on_unmatched_private_key_markers() -> None:
    import time

    from src.agent.github_tools import redact_secrets

    crafted = "-----BEGIN RSA PRIVATE KEY-----\n" * 2000
    started = time.perf_counter()
    redacted = redact_secrets(crafted)
    elapsed = time.perf_counter() - started
    assert elapsed < 0.2, f"redact_secrets took {elapsed:.3f}s (possible ReDoS)"
    assert "BEGIN RSA PRIVATE KEY" not in redacted
    assert "[REDACTED_SECRET]" in redacted

    closed = (
        "prefix -----BEGIN PRIVATE KEY-----\nSECRET\n-----END PRIVATE KEY----- suffix"
    )
    assert redact_secrets(closed) == "prefix [REDACTED_SECRET] suffix"


@pytest.mark.parametrize(
    "file_name,mime_type,content",
    [
        ("notes.txt", "image/png", b"plain text"),
        ("spec.pdf", "text/plain", b"%PDF-1.4 fake"),
        ("brief.docx", "image/jpeg", b"PK\x03\x04fake"),
        ("README.md", "application/pdf", b"# title"),
    ],
)
def test_extract_attachment_text_rejects_mismatched_explicit_mime(
    file_name: str, mime_type: str, content: bytes
) -> None:
    with pytest.raises(ValueError, match="does not match extension"):
        extract_attachment_text(content, file_name, mime_type)


@pytest.mark.parametrize(
    "file_name,mime_type",
    [
        ("notes.txt", None),
        ("notes.txt", ""),
        ("notes.txt", "application/octet-stream"),
        ("notes.txt", "text/plain; charset=utf-8"),
        ("README.md", "text/markdown"),
    ],
)
def test_extract_attachment_text_allows_compatible_or_fallback_mime(
    file_name: str, mime_type: str | None
) -> None:
    text, truncated = extract_attachment_text(b"hello", file_name, mime_type)
    assert text == "hello"
    assert truncated is False
