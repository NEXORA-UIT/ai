"""Tests for reclaim + processing_generation TTL, staged cleanup & Windows names."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

import src.api.documents as documents_api
from src.documents.status import DocumentStatus
from src.ingestion.upload import _safe_filename, stage_upload
from src.main import create_app
from src.persistence.document_storage import DocumentStorage
from src.persistence.errors import (
    DocumentProcessingConflictError,
    ProcessingOwnershipLostError,
)


class _FakeCursor:
    def __init__(self, select_row):
        self._select_row = select_row
        self._last_fetchone = None
        self.executed: list[tuple[str, dict | None]] = []

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def execute(self, sql, params=None):
        self.executed.append((sql, params))
        if "INSERT INTO documents" in sql:
            self._last_fetchone = None  # Simulate existing row conflict.
        elif "SELECT id, board_id" in sql:
            self._last_fetchone = self._select_row
        else:
            self._last_fetchone = None

    def fetchone(self):
        return self._last_fetchone


class _FakeConn:
    def __init__(self, select_row):
        self.cursor_obj = _FakeCursor(select_row)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def cursor(self):
        return self.cursor_obj

    def close(self):
        pass


def _make_storage_with_row(
    *,
    board_id: UUID,
    existing_status: str,
    existing_gen: str | None,
    updated_at: datetime,
    is_stale_processing: bool,
) -> tuple[DocumentStorage, _FakeConn]:
    row = (
        str(uuid4()),
        str(board_id),
        str(uuid4()),
        existing_status,
        str(uuid4()),
        existing_gen,
        None,
        updated_at,
        is_stale_processing,
    )
    conn = _FakeConn(row)
    return (
        DocumentStorage(
            database_url="postgresql://fake/test",
            connection_factory=lambda: conn,
        ),
        conn,
    )


def test_reclaim_generation_rules_with_10m_ttl() -> None:
    from src.persistence.document_storage import STALE_PROCESSING_TTL_MINUTES

    board_id = uuid4()
    gen_a = uuid4()
    gen_b = uuid4()
    doc_id = uuid4()

    fresh_storage, fresh_conn = _make_storage_with_row(
        board_id=board_id,
        existing_status=DocumentStatus.PROCESSING.value,
        existing_gen=str(gen_a),
        updated_at=datetime.now(UTC) - timedelta(minutes=9, seconds=59),
        is_stale_processing=False,
    )
    # Matching generation with reclaim=True succeeds immediately.
    persisted_id, _ = fresh_storage.claim_or_create_document(
        board_id=board_id,
        uploaded_by=uuid4(),
        file_name="a.pdf",
        storage_key="key/a",
        mime_type="application/pdf",
        file_size=10,
        checksum="abc",
        document_id=doc_id,
        processing_generation=gen_a,
        reclaim=True,
    )
    assert persisted_id
    select_sql, select_params = next(
        (sql, params)
        for sql, params in fresh_conn.cursor_obj.executed
        if "SELECT id, board_id" in sql
    )
    assert "CURRENT_TIMESTAMP" in select_sql
    assert select_params == {
        "id": str(doc_id),
        "stale_minutes": STALE_PROCESSING_TTL_MINUTES,
    }
    assert STALE_PROCESSING_TTL_MINUTES == 10

    # Mismatched generation on a fresh (9m59s < 10m) PROCESSING row raises 409.
    with pytest.raises(ProcessingOwnershipLostError):
        fresh_storage.claim_or_create_document(
            board_id=board_id,
            uploaded_by=uuid4(),
            file_name="a.pdf",
            storage_key="key/a",
            mime_type="application/pdf",
            file_size=10,
            checksum="abc",
            document_id=doc_id,
            processing_generation=gen_b,
            reclaim=True,
        )

    # Mismatched generation with reclaim=False stays blocked even when stale.
    stale_storage, _ = _make_storage_with_row(
        board_id=board_id,
        existing_status=DocumentStatus.PROCESSING.value,
        existing_gen=str(gen_a),
        updated_at=datetime.now(UTC) - timedelta(minutes=10),
        is_stale_processing=True,
    )
    with pytest.raises(ProcessingOwnershipLostError):
        stale_storage.claim_or_create_document(
            board_id=board_id,
            uploaded_by=uuid4(),
            file_name="a.pdf",
            storage_key="key/a",
            mime_type="application/pdf",
            file_size=10,
            checksum="abc",
            document_id=doc_id,
            processing_generation=gen_b,
            reclaim=False,
        )

    # Mismatched generation on a stale (>= 10m) PROCESSING row with reclaim=True wins.
    stale_id, _ = stale_storage.claim_or_create_document(
        board_id=board_id,
        uploaded_by=uuid4(),
        file_name="a.pdf",
        storage_key="key/a",
        mime_type="application/pdf",
        file_size=10,
        checksum="abc",
        document_id=doc_id,
        processing_generation=gen_b,
        reclaim=True,
    )
    assert stale_id

    # Matching generation with reclaim=False on PROCESSING raises conflict.
    with pytest.raises(DocumentProcessingConflictError):
        fresh_storage.claim_or_create_document(
            board_id=board_id,
            uploaded_by=uuid4(),
            file_name="a.pdf",
            storage_key="key/a",
            mime_type="application/pdf",
            file_size=10,
            checksum="abc",
            document_id=doc_id,
            processing_generation=gen_a,
            reclaim=False,
        )


def test_upload_cleans_staged_dir_even_without_storage_key(
    monkeypatch, tmp_path
) -> None:
    upload_dir = tmp_path / "uploads"
    monkeypatch.setenv("AI_SERVICE_API_KEY", "k")
    monkeypatch.setenv("AI_UPLOAD_DIRECTORY", str(upload_dir))
    seen_paths = []

    def fake_ingest(**kwargs):
        seen_paths.append(kwargs["file_path"].path)
        assert kwargs["file_path"].path.exists()
        return str(kwargs["document_id"]), SimpleNamespace(
            total_chunks=1, total_tokens=10
        )

    from contextlib import nullcontext

    monkeypatch.setattr(
        documents_api, "board_kb_session", lambda *_a, **_kw: nullcontext()
    )
    monkeypatch.setattr(documents_api, "ingest_file_to_storage", fake_ingest)
    with TestClient(create_app()) as client:
        res = client.post(
            "/v1/documents",
            headers={"Authorization": "Bearer k"},
            data={
                "board_id": "11111111-1111-4111-8111-111111111111",
                "uploaded_by": "22222222-2222-4222-8222-222222222222",
            },
            files={"file": ("note.txt", b"hello", "text/plain")},
        )
    assert res.status_code == 201
    assert seen_paths
    assert not seen_paths[0].exists()
    assert not seen_paths[0].parent.exists()


def test_safe_filename_sanitizes_windows_names_and_max_path(tmp_path) -> None:
    assert _safe_filename("CON.pdf") == "_CON.pdf"
    assert _safe_filename("CON.a.pdf") == "_CON.a.pdf"
    assert _safe_filename("COM0.pdf") == "_COM0.pdf"
    assert _safe_filename("LPT0.pdf") == "_LPT0.pdf"
    assert _safe_filename("prn.tar.gz") == "_prn.tar.gz"
    assert _safe_filename("nul.txt") == "_nul.txt"
    long_ext = _safe_filename("file." + ("e" * 30), max_length=12)
    assert len(long_ext) <= 12
    assert long_ext.startswith("f.")
    assert _safe_filename("file.abcdef", max_length=2) == "f"
    assert _safe_filename("file.abcdef", max_length=1) == "f"
    cleaned = _safe_filename('a<b>c:d"e|f?g*.pdf')
    assert all(ch not in cleaned for ch in '<>:"/\\|?*')
    assert cleaned.endswith(".pdf")

    import io

    long_root = tmp_path / ("dir_" * 25)
    staged = stage_upload(
        io.BytesIO(b"hello"),
        ("x" * 180) + ".txt",
        root=long_root,
        document_id=uuid4(),
        max_size_bytes=1024,
    )
    assert len(str(staged.path)) < 240
    assert staged.path.suffix == ".txt"
