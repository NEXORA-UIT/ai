"""PostgreSQL and pgvector storage implementation for document ingestion.

Manages the persistence of Document and DocumentChunk records with
strict transaction boundaries and processing token ownership for safe
concurrency and idempotent re-processing.
"""

from __future__ import annotations

import json
import math
import re
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import psycopg

from src.documents.status import DocumentStatus
from src.embedding.config import DEFAULT_DENSE_DIMENSION, L2_NORM_TOLERANCE
from src.persistence.errors import (
    BoardMismatchError,
    DatabaseConnectionError,
    DocumentDeletedError,
    DocumentProcessingConflictError,
    ProcessingOwnershipLostError,
    StorageError,
    StorageValidationError,
)
from src.persistence.postgres import connect_pgvector, connection_context
from src.retrieval.metadata import DEFAULT_EMBEDDING_FINGERPRINT

if TYPE_CHECKING:
    from src.documents.models import (
        EmbeddedDocument,
        FileValidationResult,
    )

_URL_PASSWORD_RE = re.compile(
    r"(?P<prefix>(?:postgres(?:ql)?|https?|ftp)://[^:]+:)(?P<pass>[^@]+)(?P<suffix>@)"
)
# Matches Backend retry safety window: retryKnowledgeDocument mints a fresh
# processingGeneration with reclaim=True, so same-generation retries reclaim
# immediately while mismatched-generation retries wait until DB-clock TTL expires.
STALE_PROCESSING_TTL_MINUTES = 10
_DATABASE_URL_RE = re.compile(r"(?:postgres(?:ql)?|postgresql\+psycopg)://[^\s'\"]+")
_SQL_STATEMENT_RE = re.compile(
    r"(?i)\b(SELECT|INSERT INTO|UPDATE|DELETE FROM|"
    r"CREATE TABLE|ALTER TABLE|DROP TABLE)\b[^;]*"
)
_SENSITIVE_PARAM_RE = re.compile(
    r"(?i)(password|secret|token|api_key|credential)\s*[:=]\s*['\"]?[^\s'\"]+['\"]?"
)
DEFAULT_SANITIZED_ERROR_MESSAGE_MAX_CHARS = 250


def sanitize_error_message(
    message: str | Exception,
    max_length: int = DEFAULT_SANITIZED_ERROR_MESSAGE_MAX_CHARS,
) -> str:
    """Sanitize error messages to prevent leaking secrets or raw SQL."""
    if isinstance(message, Exception):
        msg = str(message) or type(message).__name__
    else:
        msg = str(message)

    # 1. Redact credentials in connection URLs
    msg = _URL_PASSWORD_RE.sub(r"\g<prefix>***\g<suffix>", msg)
    msg = _DATABASE_URL_RE.sub("[REDACTED_DATABASE_URL]", msg)

    # 2. Redact sensitive key=value pairs
    msg = _SENSITIVE_PARAM_RE.sub(r"\1=[REDACTED]", msg)

    # 3. Redact embedded raw SQL statements
    msg = _SQL_STATEMENT_RE.sub("[REDACTED_SQL]", msg)

    # 4. Collapse whitespace
    msg = " ".join(msg.split())

    # 5. Enforce bounded length
    if len(msg) > max_length:
        msg = msg[: max_length - 3] + "..."

    return msg


def _to_float_list(val: Any) -> list[float]:
    """Convert pgvector Vector, numpy ndarray, or iterable to list of floats."""
    if hasattr(val, "to_list"):
        return [float(x) for x in val.to_list()]
    if hasattr(val, "tolist"):
        return [float(x) for x in val.tolist()]
    return [float(x) for x in val]


@dataclass(frozen=True)
class DocumentRecord:
    """Represents a row from the documents table."""

    id: str
    board_id: str
    uploaded_by: str
    file_name: str
    storage_key: str
    mime_type: str
    file_size: int
    checksum: str
    status: str
    processing_token: str | None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime | None = None
    updated_at: datetime | None = None
    processing_generation: str | None = None
    chunk_count: int = 0
    deleted_at: datetime | None = None


@dataclass(frozen=True)
class ChunkPreviewRecord:
    """Lightweight stored chunk slice without vector weights."""

    id: str
    chunk_index: int
    content: str
    page_number: int | None
    start_offset: int | None
    end_offset: int | None


@dataclass(frozen=True)
class StoredChunk:
    """Represents a row from the document_chunks table."""

    id: str
    document_id: str
    chunk_index: int
    content: str
    page_number: int | None
    start_offset: int | None
    end_offset: int | None
    embedding: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime | None = None


@dataclass(frozen=True)
class StoredDocument:
    """Complete document record paired with all its stored chunks."""

    document: DocumentRecord
    chunks: list[StoredChunk]


class DocumentStorage:
    """Handles PostgreSQL/pgvector persistence for documents and chunks.

    Separates database storage from CPU/network heavy tasks (Tika, BGE-M3).
    """

    def __init__(
        self,
        connection_factory: Callable[[], psycopg.Connection] | None = None,
        database_url: str | None = None,
    ) -> None:
        self._connection_factory = connection_factory
        self._database_url = database_url

    def get_connection(self) -> psycopg.Connection:
        """Create and return a new psycopg connection with pgvector registered."""
        return connect_pgvector(
            database_url=self._database_url, connection_factory=self._connection_factory
        )

    @contextmanager
    def connection(self) -> Iterator[psycopg.Connection]:
        """Borrow a pooled psycopg connection when no custom factory is supplied."""
        with connection_context(
            database_url=self._database_url,
            connection_factory=self._connection_factory,
        ) as conn:
            yield conn

    def claim_or_create_document(
        self,
        board_id: str | uuid.UUID,
        uploaded_by: str | uuid.UUID,
        file_name: str,
        storage_key: str,
        mime_type: str,
        file_size: int,
        checksum: str,
        document_id: str | uuid.UUID | None = None,
        reclaim: bool = False,
        processing_generation: str | uuid.UUID | None = None,
    ) -> tuple[str, uuid.UUID]:
        """Claim a new or existing document and transition it to PROCESSING.

        Uses a short transaction with row-level locking or conflict-safe insert.

        Args:
            board_id: UUID of the owning Board.
            uploaded_by: UUID of the uploading User.
            file_name: Base name of the file.
            storage_key: Storage key (e.g. local://... or R2 object key).
            mime_type: MIME type of the file.
            file_size: Size in bytes (>= 0).
            checksum: SHA-256 hex digest.
            document_id: Optional existing/target document UUID.
            reclaim: Reclaim ownership from an interrupted PROCESSING run.
            processing_generation: Optional generation UUID supplied by Backend.

        Returns:
            tuple[str, uuid.UUID]: (document_id, new_processing_token)

        Raises:
            BoardMismatchError: If document exists on a different board.
            DocumentDeletedError: If document was already soft-deleted.
            DocumentProcessingConflictError: If already PROCESSING and not reclaimable.
            StorageError: On database or validation errors.
        """
        board_str = str(uuid.UUID(str(board_id)))
        uploader_str = str(uuid.UUID(str(uploaded_by)))
        target_id_str = str(
            uuid.UUID(str(document_id)) if document_id else uuid.uuid4()
        )
        generation_str = (
            str(uuid.UUID(str(processing_generation)))
            if processing_generation is not None
            else None
        )
        new_token = uuid.uuid4()

        if file_size < 0:
            raise StorageValidationError("file_size must be non-negative.")

        with self.connection() as conn:
            try:
                with conn:
                    with conn.cursor() as cur:
                        # Attempt conflict-safe insert for non-existent document
                        cur.execute(
                            """
                            INSERT INTO documents (
                                id, board_id, uploaded_by, file_name, storage_key,
                                mime_type, file_size, checksum, status,
                                processing_token, processing_generation, metadata
                            ) VALUES (
                                %(id)s, %(board_id)s, %(uploaded_by)s, %(file_name)s,
                                %(storage_key)s, %(mime_type)s, %(file_size)s,
                                %(checksum)s, %(status)s::"DocumentStatus",
                                %(token)s, %(generation)s, '{}'::jsonb
                            )
                            ON CONFLICT (id) DO NOTHING
                            RETURNING id;
                            """,
                            {
                                "id": target_id_str,
                                "board_id": board_str,
                                "uploaded_by": uploader_str,
                                "file_name": file_name,
                                "storage_key": storage_key,
                                "mime_type": mime_type,
                                "file_size": file_size,
                                "checksum": checksum,
                                "status": DocumentStatus.PROCESSING.value,
                                "token": new_token,
                                "generation": generation_str,
                            },
                        )
                        inserted = cur.fetchone()
                        if inserted is not None:
                            return target_id_str, new_token

                        # Document already exists, lock and inspect row using DB clock
                        # to avoid host-vs-database clock skew on stale TTL checks.
                        cur.execute(
                            """
                            SELECT id, board_id, uploaded_by, status, processing_token,
                                   processing_generation, deleted_at, updated_at,
                                   (
                                       updated_at <= CURRENT_TIMESTAMP
                                       - (%(stale_minutes)s * INTERVAL '1 minute')
                                   ) AS is_stale_processing
                            FROM documents
                            WHERE id = %(id)s
                            FOR UPDATE;
                            """,
                            {
                                "id": target_id_str,
                                "stale_minutes": STALE_PROCESSING_TTL_MINUTES,
                            },
                        )
                        row = cur.fetchone()
                        if row is None:
                            raise StorageError(
                                f"Document {target_id_str} was concurrently deleted."
                            )

                        existing_board = str(row[1])
                        existing_status = str(row[3])
                        existing_generation = (
                            str(row[5]) if len(row) > 5 and row[5] else None
                        )
                        deleted_at = row[6] if len(row) > 6 else None
                        is_stale_processing = (
                            bool(row[8])
                            if len(row) > 8 and row[8] is not None
                            else False
                        )

                        if deleted_at is not None:
                            raise DocumentDeletedError(
                                f"Document {target_id_str} has been deleted."
                            )

                        if existing_board != board_str:
                            raise BoardMismatchError(
                                f"Document {target_id_str} belongs to board "
                                f"{existing_board}, cannot claim for board {board_str}."
                            )

                        gen_mismatch = (
                            existing_generation is not None
                            and generation_str != existing_generation
                        )
                        if gen_mismatch:
                            allow_stale_reclaim = (
                                reclaim
                                and existing_status == DocumentStatus.PROCESSING
                                and is_stale_processing
                            )
                            if not allow_stale_reclaim:
                                raise ProcessingOwnershipLostError(
                                    f"Processing generation mismatch for document "
                                    f"{target_id_str}."
                                )

                        if existing_status == DocumentStatus.PROCESSING and not reclaim:
                            raise DocumentProcessingConflictError(
                                f"Document {target_id_str} is currently in "
                                f"{DocumentStatus.PROCESSING} status. "
                                "Pass reclaim=True to take ownership."
                            )

                        effective_generation = (
                            generation_str
                            if generation_str is not None
                            else existing_generation
                        )
                        # Update status to PROCESSING (preserves initial uploaded_by)
                        cur.execute(
                            """
                            UPDATE documents
                            SET status = %(status)s::"DocumentStatus",
                                processing_token = %(token)s,
                                processing_generation = %(generation)s,
                                file_name = %(file_name)s,
                                storage_key = %(storage_key)s,
                                mime_type = %(mime_type)s,
                                file_size = %(file_size)s,
                                checksum = %(checksum)s,
                                updated_at = CURRENT_TIMESTAMP
                            WHERE id = %(id)s;
                            """,
                            {
                                "id": target_id_str,
                                "status": DocumentStatus.PROCESSING.value,
                                "token": new_token,
                                "generation": effective_generation,
                                "file_name": file_name,
                                "storage_key": storage_key,
                                "mime_type": mime_type,
                                "file_size": file_size,
                                "checksum": checksum,
                            },
                        )
                        return target_id_str, new_token
            except psycopg.errors.ForeignKeyViolation as exc:
                raise StorageValidationError(
                    "Referenced board or user does not exist."
                ) from exc
            except psycopg.Error as exc:
                raise DatabaseConnectionError(
                    f"Database error during document claim: {exc}"
                ) from exc

    def validate_pre_save(self, embedded_doc: EmbeddedDocument) -> None:
        """Validate chunks, vectors, and metadata before initiating save."""
        if not embedded_doc.chunks:
            raise StorageValidationError("Embedded document contains 0 chunks.")

        if embedded_doc.total_chunks != len(embedded_doc.chunks):
            raise StorageValidationError(
                f"Chunk count mismatch: total_chunks={embedded_doc.total_chunks} "
                f"but len(chunks)={len(embedded_doc.chunks)}."
            )

        indices = [c.chunk.chunk_index for c in embedded_doc.chunks]
        if indices != list(range(len(embedded_doc.chunks))):
            raise StorageValidationError(
                f"Chunk indices must be continuous from 0 to N-1, got: {indices}"
            )

        for ec in embedded_doc.chunks:
            if not ec.chunk.content or not ec.chunk.content.strip():
                raise StorageValidationError(
                    f"Chunk at index {ec.chunk.chunk_index} has empty content."
                )

            vec_len = len(ec.dense_embedding)
            if vec_len != DEFAULT_DENSE_DIMENSION:
                raise StorageValidationError(
                    f"Chunk {ec.chunk.chunk_index} dimension {vec_len} "
                    f"!= expected {DEFAULT_DENSE_DIMENSION}."
                )

            if not all(math.isfinite(x) for x in ec.dense_embedding):
                raise StorageValidationError(
                    f"Chunk {ec.chunk.chunk_index} contains NaN or Inf in vector."
                )

            if all(x == 0.0 for x in ec.dense_embedding):
                raise StorageValidationError(
                    f"Chunk {ec.chunk.chunk_index} contains all-zero vector."
                )

            norm = math.sqrt(sum(x * x for x in ec.dense_embedding))
            if abs(norm - 1.0) > L2_NORM_TOLERANCE:
                raise StorageValidationError(
                    f"Chunk {ec.chunk.chunk_index} vector L2 norm {norm:.6f} "
                    f"deviates from 1.0 (tol: {L2_NORM_TOLERANCE})."
                )

            start = ec.chunk.start_offset
            end = ec.chunk.end_offset
            valid_offsets = (start is None and end is None) or (
                start is not None and end is not None and start >= 0 and end > start
            )
            if not valid_offsets:
                raise StorageValidationError(
                    f"Chunk {ec.chunk.chunk_index} offsets invalid: [{start}, {end})."
                )

            page = ec.chunk.page_number
            if page is not None and page <= 0:
                raise StorageValidationError(
                    f"Chunk {ec.chunk.chunk_index} page_number must be > 0, got {page}."
                )

    def save_embedded_document(
        self,
        document_id: str | uuid.UUID,
        processing_token: uuid.UUID,
        embedded_doc: EmbeddedDocument,
        file_validation: FileValidationResult,
        storage_key: str,
        extra_metadata: dict[str, Any] | None = None,
        expected_generation: str | uuid.UUID | None = None,
    ) -> None:
        """Atomically persist chunks, clear old chunks, update metadata, mark READY.

        Guaranteed by processing_token & generation ownership under row lock.
        """
        self.validate_pre_save(embedded_doc)

        doc_id_str = str(uuid.UUID(str(document_id)))
        token_str = str(uuid.UUID(str(processing_token)))
        gen_str = (
            str(uuid.UUID(str(expected_generation)))
            if expected_generation is not None
            else None
        )

        with self.connection() as conn:
            try:
                with conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            SELECT id, status, processing_token, metadata,
                                   processing_generation, deleted_at
                            FROM documents
                            WHERE id = %(id)s
                            FOR UPDATE;
                            """,
                            {"id": doc_id_str},
                        )
                        row = cur.fetchone()
                        if row is None:
                            raise ProcessingOwnershipLostError(
                                f"Document {doc_id_str} was deleted before persist."
                            )

                        current_status = str(row[1])
                        current_token = str(row[2]) if row[2] else None
                        current_generation = (
                            str(row[4]) if len(row) > 4 and row[4] else None
                        )
                        deleted_at = row[5] if len(row) > 5 else None

                        if deleted_at is not None:
                            raise ProcessingOwnershipLostError(
                                f"Document {doc_id_str} was deleted before persist."
                            )

                        if current_status != DocumentStatus.PROCESSING:
                            raise ProcessingOwnershipLostError(
                                f"Document {doc_id_str} status is {current_status}, "
                                f"expected {DocumentStatus.PROCESSING}."
                            )

                        if current_token != token_str:
                            raise ProcessingOwnershipLostError(
                                f"Processing token mismatch for document {doc_id_str}. "
                                f"Ownership was lost or reclaimed by another process."
                            )

                        if gen_str is not None and current_generation != gen_str:
                            raise ProcessingOwnershipLostError(
                                "Processing generation mismatch for document "
                                f"{doc_id_str}."
                            )

                        # Prepare merged metadata, clearing previous error information
                        existing_meta = dict(row[3] or {})
                        err_keys = (
                            "error_stage",
                            "error_type",
                            "error_message",
                            "failed_at",
                        )
                        for err_k in err_keys:
                            existing_meta.pop(err_k, None)

                        merged_metadata = {
                            **existing_meta,
                            **DEFAULT_EMBEDDING_FINGERPRINT.as_metadata(),
                            "model_id": embedded_doc.model_name,
                            "model_revision": embedded_doc.model_revision,
                            "dimension": embedded_doc.dimension,
                            "normalized": embedded_doc.normalized,
                            "cleaning_version": embedded_doc.cleaning_version,
                            "chunking_version": embedded_doc.chunking_version,
                            "total_tokens": embedded_doc.total_tokens,
                            "total_chunks": embedded_doc.total_chunks,
                            **{
                                key: embedded_doc.chunking_config[key]
                                for key in (
                                    "tokenizer_name",
                                    "tokenizer_revision",
                                    "chunk_size",
                                    "chunk_overlap",
                                )
                                if key in embedded_doc.chunking_config
                            },
                            **(extra_metadata or {}),
                        }

                        # Atomic replacement: Delete old chunks first
                        cur.execute(
                            "DELETE FROM document_chunks WHERE document_id = %(id)s;",
                            {"id": doc_id_str},
                        )

                        # Batch insert all new chunks
                        chunk_records = [
                            (
                                str(uuid.uuid4()),
                                doc_id_str,
                                ec.chunk.chunk_index,
                                ec.chunk.content,
                                ec.chunk.page_number,
                                ec.chunk.start_offset,
                                ec.chunk.end_offset,
                                ec.dense_embedding,
                                json.dumps(
                                    {
                                        "token_count": ec.chunk.token_count,
                                        **(ec.chunk.metadata or {}),
                                    }
                                ),
                            )
                            for ec in embedded_doc.chunks
                        ]

                        cur.executemany(
                            """
                            INSERT INTO document_chunks (
                                id, document_id, chunk_index, content, page_number,
                                start_offset, end_offset, embedding, metadata
                            ) VALUES (
                                %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb
                            );
                            """,
                            chunk_records,
                        )

                        # Finalize status to READY and clear processing_token
                        cur.execute(
                            """
                            UPDATE documents
                            SET status = %(status)s::"DocumentStatus",
                                processing_token = NULL,
                                file_name = %(file_name)s,
                                storage_key = %(storage_key)s,
                                mime_type = %(mime_type)s,
                                file_size = %(file_size)s,
                                checksum = %(checksum)s,
                                metadata = %(metadata)s::jsonb,
                                chunk_count = %(chunk_count)s,
                                updated_at = CURRENT_TIMESTAMP
                            WHERE id = %(id)s;
                            """,
                            {
                                "id": doc_id_str,
                                "status": DocumentStatus.READY.value,
                                "file_name": file_validation.file_name,
                                "storage_key": storage_key,
                                "mime_type": file_validation.mime_type,
                                "file_size": file_validation.file_size_bytes,
                                "checksum": file_validation.sha256,
                                "metadata": json.dumps(merged_metadata),
                                "chunk_count": embedded_doc.total_chunks,
                            },
                        )
            except psycopg.Error as exc:
                raise DatabaseConnectionError(
                    f"Failed to persist document and chunks: {exc}"
                ) from exc

    def mark_document_failed(
        self,
        document_id: str | uuid.UUID,
        processing_token: uuid.UUID,
        error_stage: str,
        error_type: str,
        error_message: str,
        expected_generation: str | uuid.UUID | None = None,
    ) -> bool:
        """Mark document as FAILED and record safe error details.

        Returns:
            bool: True if status updated to FAILED, False if ownership lost.
        """
        doc_id_str = str(uuid.UUID(str(document_id)))
        token_str = str(uuid.UUID(str(processing_token)))
        gen_str = (
            str(uuid.UUID(str(expected_generation)))
            if expected_generation is not None
            else None
        )

        with self.connection() as conn:
            try:
                with conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            SELECT id, status, processing_token, metadata,
                                   processing_generation, deleted_at
                            FROM documents
                            WHERE id = %(id)s
                            FOR UPDATE;
                            """,
                            {"id": doc_id_str},
                        )
                        row = cur.fetchone()
                        if row is None:
                            return False

                        current_status = str(row[1])
                        current_token = str(row[2]) if row[2] else None
                        current_generation = (
                            str(row[4]) if len(row) > 4 and row[4] else None
                        )
                        deleted_at = row[5] if len(row) > 5 else None

                        if (
                            deleted_at is not None
                            or current_status != DocumentStatus.PROCESSING
                            or current_token != token_str
                            or (gen_str is not None and current_generation != gen_str)
                        ):
                            return False

                        existing_meta = dict(row[3] or {})
                        existing_meta["error_stage"] = error_stage
                        existing_meta["error_type"] = error_type
                        existing_meta["error_message"] = sanitize_error_message(
                            error_message
                        )
                        existing_meta["failed_at"] = datetime.now(UTC).isoformat()

                        cur.execute(
                            """
                            UPDATE documents
                            SET status = %(status)s::"DocumentStatus",
                                processing_token = NULL,
                                metadata = %(metadata)s::jsonb,
                                updated_at = CURRENT_TIMESTAMP
                            WHERE id = %(id)s;
                            """,
                            {
                                "id": doc_id_str,
                                "status": DocumentStatus.FAILED.value,
                                "metadata": json.dumps(existing_meta),
                            },
                        )
                        return True
            except psycopg.Error as exc:
                raise DatabaseConnectionError(
                    f"Failed to update document failure status: {exc}"
                ) from exc

    def get_document_with_chunks(
        self, document_id: str | uuid.UUID
    ) -> StoredDocument | None:
        """Retrieve stored document and all its chunks in index order."""
        doc_id_str = str(uuid.UUID(str(document_id)))
        with self.connection() as conn:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT id, board_id, uploaded_by, file_name, storage_key,
                               mime_type, file_size, checksum, status,
                               processing_token, metadata, created_at, updated_at
                        FROM documents
                        WHERE id = %(id)s;
                        """,
                        {"id": doc_id_str},
                    )
                    doc_row = cur.fetchone()
                    if doc_row is None:
                        return None

                    doc_record = DocumentRecord(
                        id=str(doc_row[0]),
                        board_id=str(doc_row[1]),
                        uploaded_by=str(doc_row[2]),
                        file_name=doc_row[3],
                        storage_key=doc_row[4],
                        mime_type=doc_row[5],
                        file_size=doc_row[6],
                        checksum=doc_row[7],
                        status=doc_row[8],
                        processing_token=str(doc_row[9]) if doc_row[9] else None,
                        metadata=doc_row[10] or {},
                        created_at=doc_row[11],
                        updated_at=doc_row[12],
                    )

                    cur.execute(
                        """
                        SELECT id, document_id, chunk_index, content, page_number,
                               start_offset, end_offset, embedding, metadata,
                               created_at
                        FROM document_chunks
                        WHERE document_id = %(id)s
                        ORDER BY chunk_index ASC;
                        """,
                        {"id": doc_id_str},
                    )
                    chunk_rows = cur.fetchall()
                    stored_chunks = [
                        StoredChunk(
                            id=str(r[0]),
                            document_id=str(r[1]),
                            chunk_index=r[2],
                            content=r[3],
                            page_number=r[4],
                            start_offset=r[5],
                            end_offset=r[6],
                            embedding=_to_float_list(r[7]),
                            metadata=r[8] or {},
                            created_at=r[9],
                        )
                        for r in chunk_rows
                    ]

                    return StoredDocument(document=doc_record, chunks=stored_chunks)

    def list_documents_by_board(
        self,
        board_id: str | uuid.UUID,
        *,
        status: DocumentStatus | str | None = None,
    ) -> list[DocumentRecord]:
        """List non-deleted documents belonging to one Board ordered newest first."""
        board_str = str(uuid.UUID(str(board_id)))
        status_val = DocumentStatus(status).value if status is not None else None
        with self.connection() as conn:
            try:
                with conn, conn.cursor() as cur:
                    query = """
                        SELECT id, board_id, uploaded_by, file_name, storage_key,
                               mime_type, file_size, checksum, status,
                               processing_token, processing_generation, chunk_count,
                               metadata, deleted_at, created_at, updated_at
                        FROM documents
                        WHERE board_id = %(board_id)s
                          AND deleted_at IS NULL
                    """
                    params: dict[str, Any] = {"board_id": board_str}
                    if status_val is not None:
                        query += ' AND status = %(status)s::"DocumentStatus"'
                        params["status"] = status_val
                    query += " ORDER BY created_at DESC, id ASC;"
                    cur.execute(query, params)
                    return [
                        DocumentRecord(
                            id=str(r[0]),
                            board_id=str(r[1]),
                            uploaded_by=str(r[2]),
                            file_name=r[3],
                            storage_key=r[4],
                            mime_type=r[5],
                            file_size=int(r[6]),
                            checksum=r[7],
                            status=str(r[8]),
                            processing_token=str(r[9]) if r[9] else None,
                            processing_generation=str(r[10]) if r[10] else None,
                            chunk_count=int(r[11] or 0),
                            metadata=r[12] or {},
                            deleted_at=r[13],
                            created_at=r[14],
                            updated_at=r[15],
                        )
                        for r in cur.fetchall()
                    ]
            except psycopg.Error as exc:
                raise DatabaseConnectionError(
                    f"Failed to list board documents: {exc}"
                ) from exc

    def list_document_chunks(
        self,
        document_id: str | uuid.UUID,
        board_id: str | uuid.UUID,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[DocumentRecord, int, list[ChunkPreviewRecord]] | None:
        """List paginated chunk previews for an active Board-scoped document."""
        doc_str = str(uuid.UUID(str(document_id)))
        board_str = str(uuid.UUID(str(board_id)))
        with self.connection() as conn:
            try:
                with conn, conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT id, board_id, uploaded_by, file_name, storage_key,
                               mime_type, file_size, checksum, status,
                               processing_token, processing_generation, chunk_count,
                               metadata, deleted_at, created_at, updated_at
                        FROM documents
                        WHERE id = %(id)s
                          AND board_id = %(board_id)s
                          AND deleted_at IS NULL;
                        """,
                        {"id": doc_str, "board_id": board_str},
                    )
                    doc_row = cur.fetchone()
                    if doc_row is None:
                        return None

                    record = DocumentRecord(
                        id=str(doc_row[0]),
                        board_id=str(doc_row[1]),
                        uploaded_by=str(doc_row[2]),
                        file_name=doc_row[3],
                        storage_key=doc_row[4],
                        mime_type=doc_row[5],
                        file_size=int(doc_row[6]),
                        checksum=doc_row[7],
                        status=str(doc_row[8]),
                        processing_token=str(doc_row[9]) if doc_row[9] else None,
                        processing_generation=str(doc_row[10]) if doc_row[10] else None,
                        chunk_count=int(doc_row[11] or 0),
                        metadata=doc_row[12] or {},
                        deleted_at=doc_row[13],
                        created_at=doc_row[14],
                        updated_at=doc_row[15],
                    )
                    cur.execute(
                        "SELECT COUNT(*) FROM document_chunks "
                        "WHERE document_id = %(id)s;",
                        {"id": doc_str},
                    )
                    count_row = cur.fetchone()
                    total_chunks = int(count_row[0]) if count_row else 0

                    cur.execute(
                        """
                        SELECT id, chunk_index, content, page_number,
                               start_offset, end_offset
                        FROM document_chunks
                        WHERE document_id = %(id)s
                        ORDER BY chunk_index ASC
                        LIMIT %(limit)s OFFSET %(offset)s;
                        """,
                        {"id": doc_str, "limit": limit, "offset": offset},
                    )
                    chunks = [
                        ChunkPreviewRecord(
                            id=str(r[0]),
                            chunk_index=int(r[1]),
                            content=r[2],
                            page_number=r[3],
                            start_offset=r[4],
                            end_offset=r[5],
                        )
                        for r in cur.fetchall()
                    ]
                    return record, total_chunks, chunks
            except psycopg.Error as exc:
                raise DatabaseConnectionError(
                    f"Failed to list document chunks: {exc}"
                ) from exc

    def soft_delete_document(
        self,
        document_id: str | uuid.UUID,
        board_id: str | uuid.UUID,
    ) -> int | None:
        """Hard-delete chunks and soft-delete the owning Board-scoped document."""
        doc_str = str(uuid.UUID(str(document_id)))
        board_str = str(uuid.UUID(str(board_id)))
        with self.connection() as conn:
            try:
                with conn, conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT id, board_id, deleted_at
                        FROM documents
                        WHERE id = %(id)s
                        FOR UPDATE;
                        """,
                        {"id": doc_str},
                    )
                    row = cur.fetchone()
                    if row is None or str(row[1]) != board_str or row[2] is not None:
                        return None

                    cur.execute(
                        "DELETE FROM document_chunks WHERE document_id = %(id)s;",
                        {"id": doc_str},
                    )
                    deleted_chunks = max(0, int(cur.rowcount or 0))
                    cur.execute(
                        """
                        UPDATE documents
                        SET deleted_at = CURRENT_TIMESTAMP,
                            processing_token = NULL,
                            chunk_count = 0,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE id = %(id)s;
                        """,
                        {"id": doc_str},
                    )
                    return deleted_chunks
            except psycopg.Error as exc:
                raise DatabaseConnectionError(
                    f"Failed to delete document: {exc}"
                ) from exc
