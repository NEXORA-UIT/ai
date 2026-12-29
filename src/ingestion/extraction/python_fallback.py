"""Pure-Python extraction fallback for PDF and DOCX when Tika is unreachable."""

from __future__ import annotations

import io
import zipfile

import docx
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from src.documents.models import ExtractionResult
from src.ingestion.exceptions import FileValidationError

DOCX_MIME_TYPE = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)


def extract_with_python_fallback(
    content: bytes,
    file_name: str,
    mime_type: str,
) -> ExtractionResult:
    """Extract plain text from PDF (pypdf) or DOCX (python-docx) in memory."""
    if mime_type == "application/pdf":
        return _extract_pdf(content, file_name, mime_type)
    if mime_type == DOCX_MIME_TYPE:
        return _extract_docx(content, file_name, mime_type)
    raise FileValidationError(f"No Python fallback extractor for '{mime_type}'.")


def _extract_pdf(
    content: bytes, file_name: str, mime_type: str
) -> ExtractionResult:
    try:
        reader = PdfReader(io.BytesIO(content))
        if reader.is_encrypted:
            raise FileValidationError(
                f"PDF '{file_name}' is encrypted and cannot be extracted."
            )
        pages = [(page.extract_text() or "") for page in reader.pages]
    except FileValidationError:
        raise
    except (PdfReadError, ValueError, KeyError, OSError) as exc:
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
        document = docx.Document(io.BytesIO(content))
        lines: list[str] = []
        # Walk document body blocks in order so paragraphs and tables stay readable.
        for block in document.element.body.iterchildren():
            tag = block.tag.rsplit("}", 1)[-1]
            if tag == "p":
                text = "".join(block.itertext()).strip()
                if text:
                    lines.append(text)
            elif tag == "tbl":
                for row in block.findall(
                    ".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tr"
                ):
                    cells = []
                    for cell in row.findall(
                        "./{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tc"
                    ):
                        cell_text = " ".join("".join(cell.itertext()).split())
                        if cell_text:
                            cells.append(cell_text)
                    if cells:
                        lines.append(" | ".join(cells))
    except (zipfile.BadZipFile, KeyError, ValueError, OSError) as exc:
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
