"""Opt-in real PostgreSQL tests against a disposable Prisma-migrated database.

Set PRISMA_TEST_DATABASE_URL only after applying Backend migrations. These tests
never bootstrap substitute tables and never use the application's DATABASE_URL.
"""

import hashlib
import json
import os
from contextvars import Context
from dataclasses import replace
from uuid import uuid4

import pytest
from pgvector import Vector

from src.documents.models import (
    Chunk,
    EmbeddedChunk,
    EmbeddedDocument,
    FileValidationResult,
)
from src.persistence.board_index import (
    BoardIndexBusyError,
    BoardIndexRebuildRequiredError,
    board_kb_session,
)
from src.persistence.chunk_reader import read_corpus_chunks, read_dense_chunks
from src.persistence.document_storage import DocumentStorage
from src.retrieval.metadata import DEFAULT_EMBEDDING_FINGERPRINT

pytestmark = pytest.mark.database


@pytest.fixture
def prisma_index_database():
    url = os.environ.get("PRISMA_TEST_DATABASE_URL")
    if not url:
        pytest.skip("PRISMA_TEST_DATABASE_URL with Backend migrations is required")
    storage = DocumentStorage(database_url=url)
    user, workspace, board, other = (uuid4() for _ in range(4))
    connection = storage.get_connection()
    try:
        with connection, connection.cursor() as cursor:
            cursor.execute("""
                SELECT udt_name FROM information_schema.columns
                WHERE table_schema='public' AND table_name='documents'
                  AND column_name='status'
            """)
            assert cursor.fetchone() == ("DocumentStatus",), (
                "Apply actual Prisma migrations first"
            )
            cursor.execute(
                'INSERT INTO "User" (id,email,"fullName","updatedAt") '
                "VALUES (%s,%s,%s,now())",
                (user, f"{user}@prisma-test.invalid", "Index test"),
            )
            cursor.execute(
                'INSERT INTO "Workspace" (id,name,"updatedAt") VALUES (%s,%s,now())',
                (workspace, "Disposable index tests"),
            )
            for board_id in (board, other):
                cursor.execute(
                    'INSERT INTO "Board" (id,"workspaceId",name,"updatedAt") '
                    "VALUES (%s,%s,%s,now())",
                    (board_id, workspace, "Index test"),
                )
    finally:
        connection.close()

    def seed(*, metadata=None, deleted=False, target_board=None, status="READY"):
        document_id, chunk_id = uuid4(), uuid4()
        content = "Gemini retrieval source"
        metadata = (
            DEFAULT_EMBEDDING_FINGERPRINT.as_metadata()
            if metadata is None
            else metadata
        )
        connection = storage.get_connection()
        try:
            with connection, connection.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO documents (
                        id,board_id,uploaded_by,file_name,storage_key,mime_type,
                        file_size,checksum,status,metadata,deleted_at
                    ) VALUES (%s,%s,%s,'demo.txt','original://demo','text/plain',%s,%s,
                        %s::"DocumentStatus",%s::jsonb,
                        CASE WHEN %s THEN now() ELSE NULL END)
                """,
                    (
                        document_id,
                        target_board or board,
                        user,
                        len(content),
                        hashlib.sha256(content.encode()).hexdigest(),
                        status,
                        json.dumps(metadata),
                        deleted,
                    ),
                )
                cursor.execute(
                    """
                    INSERT INTO document_chunks (
                        id,document_id,chunk_index,content,start_offset,end_offset,embedding
                    ) VALUES (%s,%s,0,%s,0,%s,%s)
                """,
                    (
                        chunk_id,
                        document_id,
                        content,
                        len(content),
                        Vector([1.0] + [0.0] * 1023),
                    ),
                )
        finally:
            connection.close()
        return str(document_id), str(chunk_id)

    try:
        yield storage, board, other, user, seed
    finally:
        connection = storage.get_connection()
        try:
            with connection, connection.cursor() as cursor:
                cursor.execute('DELETE FROM "Workspace" WHERE id=%s', (workspace,))
                cursor.execute('DELETE FROM "User" WHERE id=%s', (user,))
        finally:
            connection.close()


def test_real_connections_enforce_same_board_locks_and_allow_other_board(
    prisma_index_database,
):
    storage, board, other, _, _ = prisma_index_database

    def independent_scope(target, mode):
        with board_kb_session(target, mode=mode, storage=storage):
            return True

    with board_kb_session(board, mode="reindex", storage=storage):
        with pytest.raises(BoardIndexBusyError):
            Context().run(independent_scope, board, "read")
        assert Context().run(independent_scope, other, "read")
    with board_kb_session(board, storage=storage):
        with pytest.raises(BoardIndexBusyError):
            Context().run(independent_scope, board, "reindex")
    assert Context().run(independent_scope, board, "reindex")


def test_real_pending_marker_survives_connection_release(prisma_index_database):
    storage, board, _, _, seed = prisma_index_database
    metadata = DEFAULT_EMBEDDING_FINGERPRINT.as_metadata()
    metadata["index_migration"] = {"run_id": str(uuid4()), "state": "pending"}
    seed(metadata=metadata)
    with pytest.raises(BoardIndexBusyError):
        with board_kb_session(board, storage=storage):
            pytest.fail("Persistent pending marker must block")


def test_real_legacy_ready_index_requires_rebuild(prisma_index_database):
    storage, board, _, _, seed = prisma_index_database
    seed(metadata={"model_id": "BAAI/bge-m3", "dimension": 1024, "normalized": True})
    with pytest.raises(BoardIndexRebuildRequiredError):
        with board_kb_session(board, storage=storage):
            pytest.fail("Old index must not silently look empty")


def test_real_dense_and_corpus_exclude_old_deleted_wrong_board_and_wrong_tokenizer(
    prisma_index_database,
):
    storage, board, other, _, seed = prisma_index_database
    _, compatible = seed()
    seed(metadata={"model_id": "BAAI/bge-m3", "dimension": 1024, "normalized": True})
    seed(deleted=True)
    seed(target_board=other)
    seed(status="FAILED")
    seed(
        metadata=replace(
            DEFAULT_EMBEDDING_FINGERPRINT, tokenizer_revision="old"
        ).as_metadata()
    )
    dense = read_dense_chunks(
        board,
        DEFAULT_EMBEDDING_FINGERPRINT,
        [1.0] + [0.0] * 1023,
        top_k=20,
        storage=storage,
    )
    corpus = read_corpus_chunks(
        board, DEFAULT_EMBEDDING_FINGERPRINT, limit=20, storage=storage
    )
    assert [hit.chunk_id for hit in dense] == [compatible]
    assert [hit.chunk_id for hit in corpus] == [compatible]


def test_real_document_writer_uses_prisma_enum_and_complete_fingerprint(
    prisma_index_database,
):
    storage, board, _, user, _ = prisma_index_database
    doc_id, token = storage.claim_or_create_document(
        board_id=board,
        uploaded_by=user,
        file_name="new.txt",
        storage_key="original://new",
        mime_type="text/plain",
        file_size=5,
        checksum=hashlib.sha256(b"hello").hexdigest(),
    )
    chunk = Chunk(0, "hello", 1, 0, 5)
    embedded = EmbeddedDocument(
        "new.txt",
        1,
        1,
        [EmbeddedChunk(chunk, [1.0] + [0.0] * 1023)],
        "gemini-embedding-001",
        "gemini-embedding-001:retrieval-v1",
    )
    storage.save_embedded_document(
        document_id=doc_id,
        processing_token=token,
        embedded_doc=embedded,
        file_validation=FileValidationResult(
            "new.txt", 5, hashlib.sha256(b"hello").hexdigest(), "text/plain"
        ),
        storage_key="original://new",
    )
    with board_kb_session(board, storage=storage):
        assert (
            len(
                read_corpus_chunks(
                    board, DEFAULT_EMBEDDING_FINGERPRINT, limit=20, storage=storage
                )
            )
            == 1
        )
