"""Opt-in real PostgreSQL lifecycle tests against a Prisma-migrated database.

Set PRISMA_TEST_DATABASE_URL only after applying Backend migrations. These tests
never bootstrap substitute tables and never use the application's DATABASE_URL.
"""

from __future__ import annotations

import hashlib
import os
from uuid import uuid4

import pytest

from src.documents.models import (
    Chunk,
    EmbeddedChunk,
    EmbeddedDocument,
    FileValidationResult,
)
from src.documents.status import DocumentStatus
from src.persistence.document_storage import DocumentStorage
from src.persistence.errors import (
    DocumentDeletedError,
    DocumentProcessingConflictError,
    ProcessingOwnershipLostError,
    StorageValidationError,
)
from src.retrieval.metadata import DEFAULT_EMBEDDING_FINGERPRINT

pytestmark = pytest.mark.database


@pytest.fixture
def prisma_lifecycle_database():
    url = os.environ.get("PRISMA_TEST_DATABASE_URL")
    if not url:
        pytest.skip("PRISMA_TEST_DATABASE_URL with Backend migrations is required")
    storage = DocumentStorage(database_url=url)
    user, workspace, board, other_board = (uuid4() for _ in range(4))
    connection = storage.get_connection()
    try:
        with connection, connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT udt_name FROM information_schema.columns
                WHERE table_schema='public' AND table_name='documents'
                  AND column_name='status'
            """
            )
            assert cursor.fetchone() == ("DocumentStatus",), (
                "Apply actual Prisma migrations first"
            )
            cursor.execute(
                'INSERT INTO "User" (id,email,"fullName","updatedAt") '
                "VALUES (%s,%s,%s,now())",
                (user, f"{user}@prisma-lifecycle.invalid", "Lifecycle test"),
            )
            cursor.execute(
                'INSERT INTO "Workspace" (id,name,"updatedAt") VALUES (%s,%s,now())',
                (workspace, "Disposable lifecycle tests"),
            )
            for b_id in (board, other_board):
                cursor.execute(
                    'INSERT INTO "Board" (id,"workspaceId",name,"updatedAt") '
                    "VALUES (%s,%s,%s,now())",
                    (b_id, workspace, "Lifecycle board"),
                )
    finally:
        connection.close()

    try:
        yield storage, board, other_board, user
    finally:
        connection = storage.get_connection()
        try:
            with connection, connection.cursor() as cursor:
                cursor.execute('DELETE FROM "Workspace" WHERE id=%s', (workspace,))
                cursor.execute('DELETE FROM "User" WHERE id=%s', (user,))
        finally:
            connection.close()


def _validation(
    *, content: bytes = b"Nexora KB lifecycle test content"
) -> FileValidationResult:
    return FileValidationResult(
        file_name="lifecycle.txt",
        file_size_bytes=len(content),
        sha256=hashlib.sha256(content).hexdigest(),
        mime_type="text/plain",
    )


def _embedded(*, text: str = "Chunk body") -> EmbeddedDocument:
    chunk = Chunk(
        chunk_index=0,
        content=text,
        token_count=len(text.split()),
        start_offset=0,
        end_offset=len(text),
        page_number=1,
    )
    embedded_chunk = EmbeddedChunk(
        chunk=chunk,
        dense_embedding=[1.0] + [0.0] * 1023,
    )
    return EmbeddedDocument(
        document_name="lifecycle.txt",
        total_chunks=1,
        total_tokens=chunk.token_count,
        chunks=[embedded_chunk],
        model_name=DEFAULT_EMBEDDING_FINGERPRINT.model_id,
        model_revision=DEFAULT_EMBEDDING_FINGERPRINT.model_revision,
    )


def test_real_lifecycle_generation_g2_first_rejects_late_g1_and_soft_deletes(
    prisma_lifecycle_database,
) -> None:
    storage, board, other_board, user = prisma_lifecycle_database
    doc_id = uuid4()
    gen_1 = uuid4()
    gen_2 = uuid4()
    validation = _validation()

    # Simulate Backend setting current generation G2 on the KnowledgeDocument row
    # before sending requests (so a delayed G1 arrives after G2 is recorded).
    conn = storage.get_connection()
    try:
        with conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO documents (
                    id, board_id, uploaded_by, file_name, storage_key,
                    mime_type, file_size, checksum, status,
                    processing_generation, metadata
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s,
                    'PENDING'::"DocumentStatus", %s, '{}'::jsonb
                )
                """,
                (
                    doc_id,
                    board,
                    user,
                    validation.file_name,
                    "staged://lifecycle-2",
                    validation.mime_type,
                    validation.file_size_bytes,
                    validation.sha256,
                    gen_2,
                ),
            )
    finally:
        conn.close()

    # Late request carrying G1 must be rejected and must NOT overwrite G2.
    with pytest.raises(ProcessingOwnershipLostError):
        storage.claim_or_create_document(
            board_id=board,
            uploaded_by=user,
            file_name=validation.file_name,
            storage_key="staged://lifecycle-1",
            mime_type=validation.mime_type,
            file_size=validation.file_size_bytes,
            checksum=validation.sha256,
            document_id=doc_id,
            processing_generation=gen_1,
            reclaim=True,
        )

    # Request carrying current G2 succeeds.
    claimed_id_2, token_2 = storage.claim_or_create_document(
        board_id=board,
        uploaded_by=user,
        file_name=validation.file_name,
        storage_key="staged://lifecycle-2",
        mime_type=validation.mime_type,
        file_size=validation.file_size_bytes,
        checksum=validation.sha256,
        document_id=doc_id,
        processing_generation=gen_2,
    )
    assert claimed_id_2 == str(doc_id)

    # Concurrent duplicate request for same G2 without reclaim returns conflict.
    with pytest.raises(DocumentProcessingConflictError):
        storage.claim_or_create_document(
            board_id=board,
            uploaded_by=user,
            file_name=validation.file_name,
            storage_key="staged://lifecycle-2",
            mime_type=validation.mime_type,
            file_size=validation.file_size_bytes,
            checksum=validation.sha256,
            document_id=doc_id,
            processing_generation=gen_2,
        )

    # Reclaiming active G2 mints a new token and invalidates token_2.
    _, token_3 = storage.claim_or_create_document(
        board_id=board,
        uploaded_by=user,
        file_name=validation.file_name,
        storage_key="staged://lifecycle-2",
        mime_type=validation.mime_type,
        file_size=validation.file_size_bytes,
        checksum=validation.sha256,
        document_id=doc_id,
        processing_generation=gen_2,
        reclaim=True,
    )

    embedded = _embedded()
    with pytest.raises(ProcessingOwnershipLostError):
        storage.save_embedded_document(
            doc_id,
            token_2,
            embedded,
            validation,
            storage_key="staged://lifecycle-2",
            extra_metadata=DEFAULT_EMBEDDING_FINGERPRINT.as_metadata(),
            expected_generation=gen_2,
        )

    storage.save_embedded_document(
        doc_id,
        token_3,
        embedded,
        validation,
        storage_key="staged://lifecycle-2",
        extra_metadata=DEFAULT_EMBEDDING_FINGERPRINT.as_metadata(),
        expected_generation=gen_2,
    )

    # Delayed G1 or missing generation arriving after G2 completed (READY) is rejected.
    for candidate_gen in (gen_1, None):
        with pytest.raises(ProcessingOwnershipLostError):
            storage.claim_or_create_document(
                board_id=board,
                uploaded_by=user,
                file_name=validation.file_name,
                storage_key="staged://lifecycle-1",
                mime_type=validation.mime_type,
                file_size=validation.file_size_bytes,
                checksum=validation.sha256,
                document_id=doc_id,
                processing_generation=candidate_gen,
                reclaim=True,
            )

    listed = storage.list_documents_by_board(board)
    assert [row.id for row in listed] == [str(doc_id)]
    assert listed[0].status == DocumentStatus.READY.value
    assert listed[0].chunk_count == 1
    assert listed[0].processing_generation == str(gen_2)
    assert storage.list_documents_by_board(other_board) == []

    chunk_preview = storage.list_document_chunks(doc_id, board, limit=10, offset=0)
    assert chunk_preview is not None
    record, total, chunks = chunk_preview
    assert record.id == str(doc_id)
    assert total == 1
    assert len(chunks) == 1
    assert chunks[0].content == "Chunk body"

    deleted_chunks = storage.soft_delete_document(doc_id, board)
    assert deleted_chunks == 1
    assert storage.soft_delete_document(doc_id, board) is None
    assert storage.list_documents_by_board(board) == []
    assert storage.list_document_chunks(doc_id, board) is None

    with pytest.raises(DocumentDeletedError):
        storage.claim_or_create_document(
            board_id=board,
            uploaded_by=user,
            file_name=validation.file_name,
            storage_key="staged://lifecycle-after-delete",
            mime_type=validation.mime_type,
            file_size=validation.file_size_bytes,
            checksum=validation.sha256,
            document_id=doc_id,
            processing_generation=gen_2,
        )


def test_real_missing_board_foreign_key_raises_storage_validation_error(
    prisma_lifecycle_database,
) -> None:
    storage, _board, _other_board, user = prisma_lifecycle_database
    validation = _validation()
    with pytest.raises(StorageValidationError):
        storage.claim_or_create_document(
            board_id=uuid4(),
            uploaded_by=user,
            file_name=validation.file_name,
            storage_key="staged://missing-board",
            mime_type=validation.mime_type,
            file_size=validation.file_size_bytes,
            checksum=validation.sha256,
            document_id=uuid4(),
        )
