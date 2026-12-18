"""Preflight and CLI contracts; no provider or application database required."""

import hashlib
import json
from contextlib import nullcontext
from dataclasses import replace
from uuid import uuid4

import pytest

from src.ingestion import reindex
from src.persistence.reindex_storage import OriginalDocument


@pytest.fixture
def setup_run(tmp_path, monkeypatch):
    board = uuid4()
    path = tmp_path / "original.txt"
    path.write_text("Preserve this original source.", encoding="utf-8")
    document = OriginalDocument(
        str(uuid4()),
        str(board),
        str(uuid4()),
        path.name,
        "attachment://original",
        "text/plain",
        path.stat().st_size,
        hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"documents": [{"document_id": document.id, "path": str(path)}]}),
        encoding="utf-8",
    )
    documents = [document]
    events = []

    class Repository:
        def __init__(self, storage):
            pass

        def documents(self, board_id):
            return documents

        def mark_pending(self, *args):
            events.append("pending")

        def mark_complete(self, *args):
            events.append("complete")

    monkeypatch.setattr(reindex, "ReindexStorage", Repository)
    monkeypatch.setattr(reindex, "board_kb_session", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(
        reindex, "get_default_embedder", lambda: pytest.fail("No cloud")
    )
    return board, manifest, path, document, documents, events


def test_check_does_not_write_or_call_cloud(setup_run):
    board, manifest, _, _, _, events = setup_run
    result = reindex.reindex_board(board, manifest, check_only=True, storage=object())
    assert result.document_count == 1
    assert result.succeeded == 0
    assert result.failed_document_id is None
    assert events == []


@pytest.mark.parametrize(
    "problem", ["missing", "extra", "duplicate", "checksum", "name", "size"]
)
def test_preflight_rejects_invalid_manifest_before_writes(setup_run, problem):
    board, manifest, _, document, documents, events = setup_run
    payload = json.loads(manifest.read_text())
    if problem == "missing":
        payload["documents"] = []
    elif problem in {"extra", "duplicate"}:
        payload["documents"].append(dict(payload["documents"][0]))
        if problem == "extra":
            payload["documents"][-1]["document_id"] = str(uuid4())
    else:
        documents[0] = replace(
            document,
            **{
                "checksum": {"checksum": "0" * 64},
                "name": {"file_name": "wrong.txt"},
                "size": {"file_size": 12345},
            }[problem],
        )
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(reindex.ReindexPreflightError):
        reindex.reindex_board(board, manifest, storage=object())
    assert events == []


def test_empty_board_is_noop_without_cloud(setup_run):
    board, manifest, _, _, documents, events = setup_run
    documents.clear()
    manifest.write_text('{"documents": []}', encoding="utf-8")
    result = reindex.reindex_board(board, manifest, storage=object())
    assert result.document_count == result.succeeded == 0
    assert events == []


def test_smoke_failure_does_not_mark_or_claim(setup_run):
    board, manifest, _, _, _, events = setup_run

    class BrokenGemini:
        model_name = "gemini-embedding-001"
        revision = "gemini-embedding-001:retrieval-v1"
        dimension = 1024

        def embed_texts(self, texts):
            raise RuntimeError("Provider unavailable")

    with pytest.raises(RuntimeError):
        reindex.reindex_board(
            board, manifest, storage=object(), embedder=BrokenGemini()
        )
    assert events == []


def test_cli_does_not_expose_provider_errors(monkeypatch, capsys, tmp_path):
    from scripts.db import reindex_board as cli

    def fail(*args, **kwargs):
        raise RuntimeError("api_key=secret source content database password")

    monkeypatch.setattr(cli, "reindex_board", fail)
    assert (
        cli.main(["--board-id", str(uuid4()), "--sources", str(tmp_path / "m.json")])
        == 1
    )
    output = capsys.readouterr()
    assert "secret" not in output.out + output.err
    assert "failed" in (output.out + output.err).lower()


def test_reindex_storage_reads_and_forwards_processing_generation(
    setup_run, monkeypatch
):
    from unittest.mock import MagicMock

    from src.persistence.reindex_storage import ReindexStorage

    board, manifest, _, document, documents, events = setup_run
    gen_id = str(uuid4())
    documents[0] = replace(document, processing_generation=gen_id)

    mock_conn = MagicMock()
    mock_cur = MagicMock()
    mock_conn.__enter__.return_value = mock_conn
    mock_conn.cursor.return_value.__enter__.return_value = mock_cur
    mock_cur.fetchone.side_effect = [(1,), ("vector(1024)",)]
    mock_cur.fetchall.return_value = [
        (
            document.id,
            document.board_id,
            document.uploaded_by,
            document.file_name,
            document.storage_key,
            document.mime_type,
            document.file_size,
            document.checksum,
            gen_id,
        )
    ]
    mock_storage = MagicMock()
    mock_storage.get_connection.return_value = mock_conn
    loaded = ReindexStorage(mock_storage).documents(board)
    assert loaded[0].processing_generation == gen_id

    observed = {}

    def fake_ingest(*args, **kwargs):
        observed.update(kwargs)
        return document.id, object()

    class GoodGemini:
        model_name = "gemini-embedding-001"
        revision = "gemini-embedding-001:retrieval-v1"
        dimension = 1024

        def embed_texts(self, texts):
            return [[1.0] + [0.0] * 1023 for _ in texts]

    monkeypatch.setattr(reindex, "ingest_file_to_storage", fake_ingest)
    summary = reindex.reindex_board(
        board, manifest, storage=object(), embedder=GoodGemini()
    )
    assert summary.succeeded == 1
    assert observed["processing_generation"] == gen_id
    assert events == ["pending", "complete"]
