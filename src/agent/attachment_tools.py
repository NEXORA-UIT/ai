"""Bounded, safe card attachment text extraction (UTF-8 + Tika/Python fallback)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from src.agent.github_tools import redact_secrets
from src.ingestion.exceptions import (
    TikaConnectionError,
    TikaExtractionError,
    TikaTimeoutError,
)
from src.ingestion.extraction.file_validator import ValidatedFile
from src.ingestion.extraction.python_fallback import (
    DOCX_MIME_TYPE,
    extract_with_python_fallback,
)
from src.ingestion.extraction.tika_client import TikaClient

MAX_ATTACHMENT_BYTES = 5 * 1024 * 1024
MAX_ATTACHMENT_TEXT_CHARS = 20_000
_PLAIN_TEXT_EXTENSIONS = frozenset({".txt", ".md", ".csv", ".json"})
_BINARY_DOC_EXTENSIONS = frozenset({".pdf", ".docx"})
ALLOWED_ATTACHMENT_EXTENSIONS = _PLAIN_TEXT_EXTENSIONS | _BINARY_DOC_EXTENSIONS

_CANONICAL_MIME_BY_EXT: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": DOCX_MIME_TYPE,
}
_ALLOWED_MIMES_BY_EXT: dict[str, frozenset[str]] = {
    ".pdf": frozenset({"application/pdf"}),
    ".docx": frozenset({DOCX_MIME_TYPE}),
    ".txt": frozenset({"text/plain"}),
    ".md": frozenset({"text/markdown", "text/x-markdown", "text/plain"}),
    ".csv": frozenset({"text/csv", "application/csv", "text/plain"}),
    ".json": frozenset({"application/json", "text/json", "text/plain"}),
}


def validate_attachment_extension(file_name: str) -> str:
    """Return normalized lowercase extension if allowed; otherwise raise ValueError."""
    if not isinstance(file_name, str) or not file_name.strip():
        raise ValueError("Attachment filename is missing.")
    ext = Path(file_name.strip()).suffix.lower()
    if ext not in ALLOWED_ATTACHMENT_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_ATTACHMENT_EXTENSIONS))
        raise ValueError(
            f"Unsupported attachment type '{ext or 'unknown'}'. "
            f"Allowed types: {allowed}."
        )
    return ext


def validate_attachment_mime(ext: str, mime_type: str | None) -> str | None:
    """Reject explicit MIME types incompatible with ext; allow missing/octet-stream."""
    if not mime_type:
        return None
    cleaned = mime_type.split(";", 1)[0].strip().lower()
    if cleaned in ("", "application/octet-stream"):
        return None
    allowed = _ALLOWED_MIMES_BY_EXT.get(ext)
    if allowed is not None and cleaned not in allowed:
        raise ValueError(
            f"Attachment MIME type '{cleaned}' does not match extension '{ext}'."
        )
    return cleaned


def _resolve_doc_mime(ext: str, mime_type: str | None) -> str:
    canonical = _CANONICAL_MIME_BY_EXT[ext]
    cleaned = validate_attachment_mime(ext, mime_type)
    return cleaned or canonical


def extract_attachment_text(
    content: bytes,
    file_name: str,
    mime_type: str | None = None,
    *,
    tika_client: TikaClient | None = None,
) -> tuple[str, bool]:
    """Extract redacted bounded plain text from card attachment bytes."""
    ext = validate_attachment_extension(file_name)
    if not isinstance(content, (bytes, bytearray)):
        raise ValueError("Attachment content must be bytes.")
    raw_bytes = bytes(content)
    if len(raw_bytes) > MAX_ATTACHMENT_BYTES:
        raise ValueError(
            f"Attachment exceeds the 5 MB ({MAX_ATTACHMENT_BYTES} bytes) read limit."
        )

    if ext in _PLAIN_TEXT_EXTENSIONS:
        validate_attachment_mime(ext, mime_type)
        raw_text = raw_bytes.decode("utf-8", errors="replace").replace("\x00", "")
    else:
        resolved_mime = _resolve_doc_mime(ext, mime_type)
        raw_text = _extract_document_bytes(
            raw_bytes,
            file_name=file_name,
            ext=ext,
            mime_type=resolved_mime,
            tika_client=tika_client,
        )

    sanitized = redact_secrets(raw_text).replace("\x00", "")
    if len(sanitized) > MAX_ATTACHMENT_TEXT_CHARS:
        return sanitized[:MAX_ATTACHMENT_TEXT_CHARS], True
    return sanitized, False


def _extract_document_bytes(
    content: bytes,
    *,
    file_name: str,
    ext: str,
    mime_type: str,
    tika_client: TikaClient | None,
) -> str:
    client = tika_client
    should_create = client is None and bool(
        os.environ.get("TIKA_SERVER_ENDPOINT", "").strip()
    )
    if should_create:
        client = TikaClient(timeout=10.0, max_file_size_bytes=MAX_ATTACHMENT_BYTES)

    if client is not None:
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                tmp.write(content)
                tmp_path = Path(tmp.name)
            result = client.extract_validated_file(
                ValidatedFile(tmp_path, mime_type, len(content))
            )
            return result.raw_text
        except (TikaConnectionError, TikaTimeoutError, TikaExtractionError):
            pass
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    fallback = extract_with_python_fallback(content, file_name, mime_type)
    return fallback.raw_text
