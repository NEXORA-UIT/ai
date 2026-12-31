"""Pure-Python extraction fallback for PDF and DOCX when Tika is unreachable."""

from __future__ import annotations

import io
import zipfile
import zlib

import docx
from docx.opc.exceptions import OpcError
from lxml import etree
from pypdf import PdfReader
from pypdf.errors import DependencyError, PyPdfError

from src.documents.models import ExtractionResult
from src.ingestion.exceptions import FileValidationError, PageLimitExceededError

DOCX_MIME_TYPE = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)
MAX_DOCX_UNCOMPRESSED_BYTES = 50 * 1024 * 1024
MAX_DOCX_ZIP_ENTRIES = 500
_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_W_P = f"{_W_NS}p"
_W_TR = f"{_W_NS}tr"
_W_TC = f"{_W_NS}tc"
_W_T = f"{_W_NS}t"
_W_BR = f"{_W_NS}br"
_W_CR = f"{_W_NS}cr"
_W_TAB = f"{_W_NS}tab"


def _element_text(element) -> str:
    """Read <w:t> nodes once while preserving breaks, tabs, and paragraph spaces."""
    parts: list[str] = []
    seen_paragraph = False
    for node in element.iter():
        tag = node.tag
        if tag == _W_P:
            if seen_paragraph and parts and not parts[-1].endswith((" ", "\n", "\t")):
                parts.append(" ")
            seen_paragraph = True
        elif tag == _W_T:
            if node.text:
                parts.append(node.text)
        elif tag in (_W_BR, _W_CR):
            parts.append("\n")
        elif tag == _W_TAB:
            parts.append("\t")
    return "".join(parts)


def extract_with_python_fallback(
    content: bytes,
    file_name: str,
    mime_type: str,
    max_pages: int | None = None,
) -> ExtractionResult:
    """Extract plain text from PDF (pypdf) or DOCX (python-docx) in memory."""
    if mime_type == "application/pdf":
        return _extract_pdf(content, file_name, mime_type, max_pages=max_pages)
    if mime_type == DOCX_MIME_TYPE:
        return _extract_docx(content, file_name, mime_type)
    raise FileValidationError(f"No Python fallback extractor for '{mime_type}'.")


def _extract_pdf(
    content: bytes,
    file_name: str,
    mime_type: str,
    *,
    max_pages: int | None = None,
) -> ExtractionResult:
    try:
        reader = PdfReader(io.BytesIO(content))
        if reader.is_encrypted:
            raise FileValidationError(
                f"PDF '{file_name}' is encrypted and cannot be extracted."
            )
        if max_pages is not None and len(reader.pages) > max_pages:
            raise PageLimitExceededError(
                f"Document '{file_name}' has {len(reader.pages)} pages, "
                f"exceeding the {max_pages}-page limit"
            )
        pages = [(page.extract_text() or "") for page in reader.pages]
    except (FileValidationError, PageLimitExceededError):
        raise
    except (
        PyPdfError,
        DependencyError,
        ValueError,
        KeyError,
        OSError,
        zlib.error,
    ) as exc:
        raise FileValidationError(
            f"Could not read PDF '{file_name}': {type(exc).__name__}"
        ) from exc

    raw_text = "\x0c".join(pages)
    return ExtractionResult(
        raw_text=raw_text,
        file_name=file_name,
        mime_type=mime_type,
        metadata={
            "Content-Type": mime_type,
            "extraction_method": "pypdf_fallback",
            "xmpTPg:NPages": len(pages),
        },
        page_count=len(pages),
        has_form_feeds=True,
    )


def _extract_docx(
    content: bytes, file_name: str, mime_type: str
) -> ExtractionResult:
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            infos = archive.infolist()
            if len(infos) > MAX_DOCX_ZIP_ENTRIES:
                raise FileValidationError(
                    f"DOCX '{file_name}' contains too many archive entries."
                )
            if sum(info.file_size for info in infos) > MAX_DOCX_UNCOMPRESSED_BYTES:
                raise FileValidationError(
                    f"DOCX '{file_name}' uncompressed size exceeds limit."
                )
            # Enforce actual decompressed byte limit (do not trust ZIP headers alone).
            total_actual_bytes = 0
            for info in infos:
                with archive.open(info, "r") as entry:
                    while chunk := entry.read(65536):
                        total_actual_bytes += len(chunk)
                        if total_actual_bytes > MAX_DOCX_UNCOMPRESSED_BYTES:
                            raise FileValidationError(
                                f"DOCX '{file_name}' uncompressed size exceeds limit."
                            )
        document = docx.Document(io.BytesIO(content))
        lines: list[str] = []
        # Walk document body blocks in order so paragraphs and tables stay readable.
        for block in document.element.body.iterchildren():
            tag = block.tag.rsplit("}", 1)[-1]
            if tag == "p":
                text = _element_text(block).strip()
                if text:
                    lines.append(text)
            elif tag == "tbl":
                # Only iterate direct rows so nested tables are not duplicated.
                for row in block.findall(f"./{_W_TR}"):
                    cells = []
                    for cell in row.findall(f"./{_W_TC}"):
                        cell_text = " ".join(_element_text(cell).split())
                        if cell_text:
                            cells.append(cell_text)
                    if cells:
                        lines.append(" | ".join(cells))
    except FileValidationError:
        raise
    except (
        zipfile.BadZipFile,
        etree.XMLSyntaxError,
        OpcError,
        KeyError,
        ValueError,
        OSError,
        RuntimeError,
        NotImplementedError,
        zlib.error,
    ) as exc:
        raise FileValidationError(
            f"Could not read DOCX '{file_name}': {type(exc).__name__}"
        ) from exc

    return ExtractionResult(
        raw_text="\n".join(lines),
        file_name=file_name,
        mime_type=mime_type,
        metadata={
            "Content-Type": mime_type,
            "extraction_method": "python_docx_fallback",
        },
        page_count=None,
        has_form_feeds=False,
    )
