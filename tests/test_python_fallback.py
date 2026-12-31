"""Tests for pure-Python PDF/DOCX extraction fallback and SCANNED_PDF_NO_TEXT."""

from __future__ import annotations

import io
from unittest.mock import patch

import docx
import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter

import src.api.documents as documents_api
from src.ingestion.exceptions import (
    FileValidationError,
    TikaConnectionError,
    TikaExtractionError,
)
from src.ingestion.extraction.file_validator import ValidatedFile
from src.ingestion.pipeline import extract_and_clean
from src.main import create_app


def _make_blank_pdf_bytes() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _make_text_pdf_bytes(text: str) -> bytes:
    # Minimal single-page PDF with real text stream extractable by pypdf.
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 50 150 Td ({escaped}) Tj ET".encode("latin-1")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n",
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        f"5 0 obj << /Length {len(stream)} >> stream\n".encode("ascii")
        + stream
        + b"\nendstream endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


def _make_docx_bytes(paragraph_text: str, table_cell_text: str) -> bytes:
    document = docx.Document()
    document.add_paragraph(paragraph_text)
    table = document.add_table(rows=1, cols=1)
    table.cell(0, 0).text = table_cell_text
    buf = io.BytesIO()
    document.save(buf)
    return buf.getvalue()


def test_pdf_falls_back_to_pypdf_on_tika_connection_error(tmp_path) -> None:
    pdf_path = tmp_path / "spec.pdf"
    pdf_bytes = _make_text_pdf_bytes("Nexora Sprint Goal")
    pdf_path.write_bytes(pdf_bytes)
    vf = ValidatedFile(pdf_path, "application/pdf", len(pdf_bytes))

    with patch(
        "src.ingestion.extraction.tika_client.TikaClient.extract_validated_file",
        side_effect=TikaConnectionError("offline"),
    ):
        extraction, cleaned = extract_and_clean(vf)

    assert extraction.metadata["extraction_method"] == "pypdf_fallback"
    assert extraction.page_count == 1
    assert extraction.has_form_feeds is True
    assert "Nexora Sprint Goal" in cleaned.cleaned_text


def test_docx_falls_back_to_python_docx_reading_paragraphs_and_tables(tmp_path) -> None:
    docx_path = tmp_path / "plan.docx"
    docx_bytes = _make_docx_bytes("Paragraph Heading VN", "Table Cell Spec")
    docx_path.write_bytes(docx_bytes)
    mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    vf = ValidatedFile(docx_path, mime, len(docx_bytes))

    with patch(
        "src.ingestion.extraction.tika_client.TikaClient.extract_validated_file",
        side_effect=TikaConnectionError("offline"),
    ):
        extraction, cleaned = extract_and_clean(vf)

    assert extraction.metadata["extraction_method"] == "python_docx_fallback"
    assert "Paragraph Heading VN" in cleaned.cleaned_text
    assert "Table Cell Spec" in cleaned.cleaned_text


def test_tika_extraction_error_does_not_fall_back(tmp_path) -> None:
    pdf_path = tmp_path / "corrupt.pdf"
    pdf_bytes = _make_text_pdf_bytes("Hello")
    pdf_path.write_bytes(pdf_bytes)
    vf = ValidatedFile(pdf_path, "application/pdf", len(pdf_bytes))

    with patch(
        "src.ingestion.extraction.tika_client.TikaClient.extract_validated_file",
        side_effect=TikaExtractionError("422 bad file"),
    ):
        with pytest.raises(TikaExtractionError):
            extract_and_clean(vf)


def test_corrupt_binary_bytes_in_fallback_raise_file_validation_error() -> None:
    from src.ingestion.extraction.python_fallback import extract_with_python_fallback

    mime_docx = (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )
    with pytest.raises(FileValidationError):
        extract_with_python_fallback(b"not a zip", "bad.docx", mime_docx)
    with pytest.raises(FileValidationError):
        extract_with_python_fallback(b"%PDF-corrupt", "bad.pdf", "application/pdf")


def test_scanned_blank_pdf_raises_scanned_pdf_no_text_and_returns_422(
    monkeypatch, tmp_path
) -> None:
    from src.ingestion.exceptions import ScannedPdfNoTextError

    pdf_path = tmp_path / "scan.pdf"
    pdf_bytes = _make_blank_pdf_bytes()
    pdf_path.write_bytes(pdf_bytes)
    vf = ValidatedFile(pdf_path, "application/pdf", len(pdf_bytes))

    with patch(
        "src.ingestion.extraction.tika_client.TikaClient.extract_validated_file",
        side_effect=TikaConnectionError("offline"),
    ):
        with pytest.raises(ScannedPdfNoTextError):
            extract_and_clean(vf)

    from contextlib import nullcontext

    monkeypatch.setenv("AI_SERVICE_API_KEY", "k")
    monkeypatch.setenv("AI_UPLOAD_DIRECTORY", str(tmp_path / "uploads"))
    monkeypatch.setattr(
        documents_api, "board_kb_session", lambda *_a, **_kw: nullcontext()
    )
    monkeypatch.setattr(
        documents_api,
        "ingest_file_to_storage",
        lambda **_kw: (_ for _ in ()).throw(ScannedPdfNoTextError("no text")),
    )
    with TestClient(create_app()) as client:
        res = client.post(
            "/v1/documents",
            headers={"Authorization": "Bearer k"},
            data={
                "board_id": "11111111-1111-4111-8111-111111111111",
                "uploaded_by": "22222222-2222-4222-8222-222222222222",
            },
            files={"file": ("scan.pdf", pdf_bytes, "application/pdf")},
        )
    assert res.status_code == 422
    assert "SCANNED_PDF_NO_TEXT" in res.json()["detail"]


def test_malformed_docx_xml_and_caps_raise_clean_validation_errors() -> None:
    import zipfile

    from src.ingestion.exceptions import PageLimitExceededError
    from src.ingestion.extraction.python_fallback import (
        MAX_DOCX_UNCOMPRESSED_BYTES,
        extract_with_python_fallback,
    )

    mime_docx = (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )
    bad_xml_buf = io.BytesIO()
    with zipfile.ZipFile(bad_xml_buf, "w") as zf:
        zf.writestr("[Content_Types].xml", "<Types>")
        zf.writestr("_rels/.rels", "<Relationships/>")
        zf.writestr("word/document.xml", "<w:document><unclosed>")
    with pytest.raises(FileValidationError):
        extract_with_python_fallback(bad_xml_buf.getvalue(), "bad.docx", mime_docx)

    # Zip-bomb guard: crafted repetitive XML expanding beyond cap is rejected.
    bomb_buf = io.BytesIO()
    with zipfile.ZipFile(bomb_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", b"A" * (MAX_DOCX_UNCOMPRESSED_BYTES + 1024))
    with pytest.raises(FileValidationError):
        extract_with_python_fallback(bomb_buf.getvalue(), "bomb.docx", mime_docx)

    # max_pages pre-check rejects before extracting text.
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.add_blank_page(width=100, height=100)
    pdf_buf = io.BytesIO()
    writer.write(pdf_buf)
    with pytest.raises(PageLimitExceededError):
        extract_with_python_fallback(
            pdf_buf.getvalue(), "many.pdf", "application/pdf", max_pages=1
        )


def test_tika_connect_timeout_raises_connection_error() -> None:
    import httpx

    from src.ingestion.extraction.tika_client import TikaClient

    client = TikaClient(endpoint="http://127.0.0.1:9998", timeout=5.0)
    with patch.object(
        httpx.Client, "put", side_effect=httpx.ConnectTimeout("connect timed out")
    ):
        with pytest.raises(TikaConnectionError):
            client.extract_bytes(b"%PDF-1.4", "a.pdf", "application/pdf")


def test_fallback_read_enforces_max_file_size_bytes(tmp_path) -> None:
    from src.ingestion.exceptions import FileTooLargeError

    oversized_pdf = tmp_path / "big.pdf"
    oversized_pdf.write_bytes(b"%PDF-1.4" + b"x" * 100)
    vf = ValidatedFile(oversized_pdf, "application/pdf", 10)
    with patch(
        "src.ingestion.extraction.tika_client.TikaClient.extract_validated_file",
        side_effect=TikaConnectionError("offline"),
    ):
        with pytest.raises(FileTooLargeError):
            extract_and_clean(vf, max_file_size_bytes=16)


def test_nested_docx_table_does_not_duplicate_text() -> None:
    from src.ingestion.extraction.python_fallback import extract_with_python_fallback

    mime_docx = (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )
    document = docx.Document()
    outer = document.add_table(rows=1, cols=1)
    outer_cell = outer.cell(0, 0)
    outer_cell.text = "OUTER_MARKER"
    inner = outer_cell.add_table(rows=1, cols=1)
    inner.cell(0, 0).text = "INNER_UNIQUE_CELL"
    para = document.add_paragraph()
    run = para.add_run("Alpha")
    run.add_break()
    run.add_text("Beta")
    run.add_tab()
    run.add_text("Gamma")
    buf = io.BytesIO()
    document.save(buf)

    result = extract_with_python_fallback(buf.getvalue(), "nested.docx", mime_docx)
    assert result.raw_text.count("INNER_UNIQUE_CELL") == 1
    assert result.raw_text.count("OUTER_MARKER") == 1
    assert "OUTER_MARKER INNER_UNIQUE_CELL" in result.raw_text
    assert "Alpha\nBeta\tGamma" in result.raw_text


def test_docx_actual_uncompressed_bytes_and_entry_count_and_encrypted_pdf(
    monkeypatch,
) -> None:
    import zipfile

    import src.ingestion.extraction.python_fallback as pf

    mime_docx = (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )

    # Actual decompressed byte limit rejects even when header sum reports 0 bytes.
    normal_docx = _make_docx_bytes("Hello " * 200, "Cell")
    orig_infolist = zipfile.ZipFile.infolist
    orig_open = zipfile.ZipFile.open
    real_sizes: dict[str, int] = {}

    def _zeroed_infolist(self):
        infos = orig_infolist(self)
        for info in infos:
            real_sizes[info.filename] = info.file_size
            info.file_size = 0
        return infos

    def _real_open(self, name, mode="r", pwd=None, *, force_zip64=False):
        if isinstance(name, zipfile.ZipInfo) and name.filename in real_sizes:
            name.file_size = real_sizes[name.filename]
        return orig_open(self, name, mode=mode, pwd=pwd, force_zip64=force_zip64)

    with monkeypatch.context() as mp:
        mp.setattr(pf, "MAX_DOCX_UNCOMPRESSED_BYTES", 512)
        mp.setattr(zipfile.ZipFile, "infolist", _zeroed_infolist)
        mp.setattr(zipfile.ZipFile, "open", _real_open)
        with pytest.raises(FileValidationError, match="uncompressed size"):
            pf.extract_with_python_fallback(normal_docx, "tampered.docx", mime_docx)

    # Too many ZIP entries rejected cleanly.
    with monkeypatch.context() as mp:
        mp.setattr(pf, "MAX_DOCX_ZIP_ENTRIES", 3)
        many_entries = io.BytesIO()
        with zipfile.ZipFile(many_entries, "w") as zf:
            for i in range(5):
                zf.writestr(f"part{i}.xml", "<x/>")
        with pytest.raises(FileValidationError, match="too many archive entries"):
            pf.extract_with_python_fallback(
                many_entries.getvalue(), "many.docx", mime_docx
            )

    # Encrypted DOCX entry raising RuntimeError is mapped to FileValidationError.
    with monkeypatch.context() as mp:
        mp.setattr(
            zipfile.ZipFile,
            "open",
            lambda *_a, **_kw: (_ for _ in ()).throw(
                RuntimeError("File is encrypted, password required")
            ),
        )
        with pytest.raises(FileValidationError, match="RuntimeError"):
            pf.extract_with_python_fallback(normal_docx, "enc.docx", mime_docx)

    # Encrypted PDF raises FileValidationError.
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.encrypt("secret")
    enc_buf = io.BytesIO()
    writer.write(enc_buf)
    with pytest.raises(FileValidationError, match="encrypted"):
        pf.extract_with_python_fallback(
            enc_buf.getvalue(), "secret.pdf", "application/pdf"
        )
