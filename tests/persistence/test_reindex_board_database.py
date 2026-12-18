"""Maintenance acceptance using actual Backend Prisma schema and fake cloud vectors."""

import hashlib
import json
import os
import subprocess
import sys
from contextvars import Context
from pathlib import Path
from uuid import uuid4

import pytest

from src.documents.models import EmbeddedChunk
from src.ingestion.reindex import reindex_board
from src.persistence.board_index import BoardIndexBusyError, board_kb_session
from src.persistence.errors import StorageValidationError
from src.persistence.reindex_storage import ReindexStorage
from src.retrieval.metadata import DEFAULT_EMBEDDING_FINGERPRINT
from tests.persistence.test_board_index_prisma import (
    prisma_index_database as prisma_index_database,
)

pytestmark = pytest.mark.database


class FakeGemini:
    model_name = "gemini-embedding-001"
    revision = "gemini-embedding-001:retrieval-v1"
    dimension = 1024

    def __init__(self, hook=lambda: None):
        self.hook = hook
        self.calls = 0
        self.fail_at = None

    def embed_texts(self, texts, batch_size=None):
        return [[1.0] + [0.0] * 1023 for _ in texts]

    def embed_chunks(self, chunks, batch_size=None):
        self.calls += 1
        self.hook()
        if self.calls == self.fail_at:
            raise RuntimeError("simulated provider failure")
        return [
            EmbeddedChunk(chunk=c, dense_embedding=[1.0] + [0.0] * 1023) for c in chunks
        ]


def fetch(storage, board):
    with storage.get_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT id::text,uploaded_by::text,file_name,storage_key,file_size,checksum,
                   status::text,metadata,chunk_count,
                   (SELECT count(*) FROM document_chunks c WHERE c.document_id=d.id)
            FROM documents d WHERE board_id=%s ORDER BY id
        """,
            (board,),
        )
        return cursor.fetchall()


def sources(tmp_path, storage, board, seed):
    entries = []
    for index in range(2):
        doc_id, _ = seed(metadata={"model_id": "BAAI/bge-m3", "source_note": "keep"})
        path = tmp_path / f"source-{index}.txt"
        path.write_text(f"Board original number {index}. " * 70, encoding="utf-8")
        with storage.get_connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                """
                UPDATE documents SET file_name=%s,storage_key=%s,
                    file_size=%s,checksum=%s,processing_generation=%s
                WHERE id=%s
            """,
                (
                    path.name,
                    f"attachment://{doc_id}",
                    path.stat().st_size,
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                    str(uuid4()) if index == 0 else None,
                    doc_id,
                ),
            )
        entries.append({"document_id": doc_id, "path": str(path)})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"documents": entries}), encoding="utf-8")
    return manifest, entries


def test_reindex_preserves_sources_locks_only_target_and_reruns_without_duplicates(
    prisma_index_database,
    tmp_path,
):
    storage, board, other, _, seed = prisma_index_database
    manifest, entries = sources(tmp_path, storage, board, seed)
    seed(target_board=other)
    before, other_before = fetch(storage, board), fetch(storage, other)

    def read(target):
        with board_kb_session(target, storage=storage):
            return True

    def during():
        with pytest.raises(BoardIndexBusyError):
            Context().run(read, board)
        assert Context().run(read, other)

    checked = reindex_board(board, manifest, check_only=True, storage=storage)
    assert checked.document_count == 2
    assert fetch(storage, board) == before
    for _ in range(2):
        result = reindex_board(
            board, manifest, storage=storage, embedder=FakeGemini(during)
        )
        assert result.succeeded == 2 and result.failed_document_id is None
        after = fetch(storage, board)
        assert [row[:6] for row in after] == [row[:6] for row in before]
        for row in after:
            assert row[6] == "READY"
            assert row[7]["index_migration"]["state"] == "complete"
            assert row[7]["source_note"] == "keep"
            assert all(
                row[7][k] == v
                for k, v in DEFAULT_EMBEDDING_FINGERPRINT.as_metadata().items()
            )
            assert row[8] == row[9] > 0
            with storage.get_connection() as connection, connection.cursor() as cursor:
                cursor.execute(
                    "SELECT chunk_index,content FROM document_chunks "
                    "WHERE document_id=%s ORDER BY chunk_index",
                    (row[0],),
                )
                chunks = cursor.fetchall()
            assert [chunk[0] for chunk in chunks] == list(range(len(chunks)))
            assert all("Board original number" in chunk[1] for chunk in chunks)
            assert all("Gemini retrieval source" not in chunk[1] for chunk in chunks)
        assert read(board)
    assert fetch(storage, other) == other_before
    for entry in entries:
        assert Path(entry["path"]).is_file()
        original = next(row for row in before if row[0] == entry["document_id"])
        assert (
            hashlib.sha256(Path(entry["path"]).read_bytes()).hexdigest() == original[5]
        )


def test_second_document_failure_keeps_board_pending_until_full_rerun(
    prisma_index_database,
    tmp_path,
):
    storage, board, _, _, seed = prisma_index_database
    manifest, _ = sources(tmp_path, storage, board, seed)
    before = fetch(storage, board)
    embedder = FakeGemini()
    embedder.fail_at = 2
    result = reindex_board(board, manifest, storage=storage, embedder=embedder)
    assert result.succeeded == 1 and result.failed_document_id is not None
    assert all(
        row[7]["index_migration"]["state"] == "pending" for row in fetch(storage, board)
    )
    with pytest.raises(BoardIndexBusyError):
        with board_kb_session(board, storage=storage):
            pytest.fail("Must stay closed after maintenance connection releases")
    result = reindex_board(board, manifest, storage=storage, embedder=FakeGemini())
    assert result.succeeded == 2 and result.failed_document_id is None
    assert [row[:6] for row in fetch(storage, board)] == [row[:6] for row in before]
    with board_kb_session(board, storage=storage):
        pass


def test_cli_check_is_read_only_without_gemini_key(prisma_index_database, tmp_path):
    storage, board, _, _, seed = prisma_index_database
    manifest, _ = sources(tmp_path, storage, board, seed)
    before = fetch(storage, board)
    env = dict(os.environ)
    env["DATABASE_URL"] = env["PRISMA_TEST_DATABASE_URL"]
    env["GEMINI_API_KEY"] = ""
    env["GOOGLE_API_KEY"] = ""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.db.reindex_board",
            "--board-id",
            str(board),
            "--sources",
            str(manifest),
            "--check",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, "CLI check failed (private output suppressed)"
    assert "Check passed" in result.stdout
    assert fetch(storage, board) == before


def test_manifest_from_other_board_is_rejected_without_writes(
    prisma_index_database, tmp_path
):
    storage, board, other, _, seed = prisma_index_database
    manifest, _ = sources(tmp_path, storage, board, seed)
    from src.ingestion.reindex import ReindexPreflightError

    before = fetch(storage, board)
    with pytest.raises(ReindexPreflightError):
        reindex_board(other, manifest, storage=storage)
    assert fetch(storage, board) == before
    assert fetch(storage, other) == []


def test_completion_verification_rolls_back_all_markers(
    prisma_index_database, tmp_path
):
    storage, board, _, _, seed = prisma_index_database
    manifest, _ = sources(tmp_path, storage, board, seed)
    assert (
        reindex_board(board, manifest, storage=storage, embedder=FakeGemini()).succeeded
        == 2
    )
    repository = ReindexStorage(storage)
    with board_kb_session(board, mode="reindex", storage=storage):
        documents = repository.documents(board)
        run_id = str(uuid4())
        repository.mark_pending(board, documents, run_id)
        # Simulate a corrupt count on only one document: neither marker may complete.
        with storage.get_connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                "UPDATE documents SET chunk_count=0 WHERE id=%s", (documents[1].id,)
            )
        with pytest.raises(StorageValidationError):
            repository.mark_complete(board, documents, run_id)
    assert all(
        row[7]["index_migration"]["state"] == "pending" for row in fetch(storage, board)
    )
