"""Short transactions for board maintenance; no source bytes or cloud calls."""

import json
from dataclasses import dataclass
from uuid import UUID

import psycopg

from src.persistence.document_storage import DocumentStorage
from src.persistence.errors import DatabaseConnectionError, StorageValidationError
from src.retrieval.metadata import DEFAULT_EMBEDDING_FINGERPRINT


@dataclass(frozen=True)
class OriginalDocument:
    id: str
    board_id: str
    uploaded_by: str
    file_name: str
    storage_key: str
    mime_type: str
    file_size: int
    checksum: str
    processing_generation: str | None = None


class ReindexStorage:
    def __init__(self, storage: DocumentStorage):
        self.storage = storage

    def documents(self, board_id: UUID) -> list[OriginalDocument]:
        try:
            with (
                self.storage.get_connection() as connection,
                connection.cursor() as cursor,
            ):
                cursor.execute('SELECT 1 FROM "Board" WHERE id=%s', (board_id,))
                if cursor.fetchone() is None:
                    raise StorageValidationError("Board does not exist")
                cursor.execute("""
                    SELECT format_type(a.atttypid,a.atttypmod)
                    FROM pg_attribute a WHERE a.attrelid='document_chunks'::regclass
                    AND a.attname='embedding' AND NOT a.attisdropped
                """)
                if cursor.fetchone() != ("vector(1024)",):
                    raise StorageValidationError("Expected vector(1024) Prisma schema")
                # Parse the writer's required types/columns even on an empty board.
                cursor.execute(
                    """
                    SELECT status='READY'::"DocumentStatus", metadata @> '{}'::jsonb,
                           chunk_count, processing_generation
                    FROM documents WHERE board_id=%s LIMIT 1
                    """,
                    (board_id,),
                )
                cursor.execute(
                    """
                    SELECT id::text,board_id::text,uploaded_by::text,file_name,
                           storage_key,mime_type,file_size,checksum,
                           processing_generation::text
                    FROM documents WHERE board_id=%s AND deleted_at IS NULL
                    ORDER BY file_name,id
                """,
                    (board_id,),
                )
                return [OriginalDocument(*row) for row in cursor.fetchall()]
        except psycopg.Error as exc:
            raise DatabaseConnectionError(
                "Cannot inspect maintenance source records"
            ) from exc

    def _mark(
        self,
        board_id: UUID,
        documents: list[OriginalDocument],
        run_id: str,
        *,
        complete: bool,
    ):
        ids = [UUID(document.id) for document in documents]
        fingerprint = json.dumps(DEFAULT_EMBEDDING_FINGERPRINT.as_metadata())
        marker = json.dumps(
            {
                "run_id": run_id,
                "state": "complete" if complete else "pending",
                "target_fingerprint": DEFAULT_EMBEDDING_FINGERPRINT.as_metadata(),
            }
        )
        try:
            with (
                self.storage.get_connection() as connection,
                connection.cursor() as cursor,
            ):
                # Check the entire target set inside the same transaction as the marker.
                cursor.execute(
                    """
                    SELECT id FROM documents WHERE board_id=%s AND deleted_at IS NULL
                    FOR UPDATE
                """,
                    (board_id,),
                )
                if {row[0] for row in cursor.fetchall()} != set(ids):
                    raise StorageValidationError("Maintenance document set changed")
                condition = ""
                params = {"board": board_id, "ids": ids, "marker": marker}
                if complete:
                    condition = """
                        AND status='READY'::"DocumentStatus"
                        AND metadata @> %(fingerprint)s::jsonb
                        AND metadata->'index_migration'->>'run_id'=%(run_id)s
                        AND metadata->'index_migration'->>'state'='pending'
                        AND chunk_count > 0
                        AND chunk_count=(SELECT count(*) FROM document_chunks c
                                         WHERE c.document_id=documents.id)
                    """
                    params.update(fingerprint=fingerprint, run_id=run_id)
                cursor.execute(
                    """
                    UPDATE documents SET metadata=jsonb_set(
                        COALESCE(metadata,'{}'::jsonb),'{index_migration}',%(marker)s::jsonb),
                        updated_at=now()
                    WHERE board_id=%(board)s AND id=ANY(%(ids)s) AND deleted_at IS NULL
                """
                    + condition,
                    params,
                )
                if cursor.rowcount != len(ids):
                    raise StorageValidationError(
                        "Maintenance verification failed; board remains paused"
                    )
        except psycopg.Error as exc:
            raise DatabaseConnectionError(
                "Cannot update board maintenance state"
            ) from exc

    def mark_pending(self, board_id, documents, run_id):
        self._mark(board_id, documents, run_id, complete=False)

    def mark_complete(self, board_id, documents, run_id):
        self._mark(board_id, documents, run_id, complete=True)
