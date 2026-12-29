"""Swagger multipart endpoint for synchronous document ingestion."""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Annotated, NoReturn

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)

from src.api.config import (
    API_V1_PREFIX,
    DATABASE_UNAVAILABLE_DETAIL,
    DEFAULT_UPLOAD_DIRECTORY,
    DOCUMENTS_ROUTE_PATH,
    UPLOAD_DIRECTORY_ENV,
    UPLOAD_FILE_TOO_LARGE_DETAIL,
)
from src.api.maintenance import raise_index_http_error
from src.api.schemas import (
    DocumentChunkPreviewResponse,
    DocumentChunksResponse,
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentSummaryResponse,
    DocumentUploadResponse,
)
from src.api.security import require_service_key
from src.documents.status import DocumentStatus
from src.ingestion.exceptions import (
    FileEmptyError,
    FileTooLargeError,
    FileValidationError,
    IngestionError,
    PageLimitExceededError,
    ScannedPdfNoTextError,
    TextLimitExceededError,
    TikaError,
    UnsupportedFileFormatError,
)
from src.ingestion.extraction.file_validator import (
    DEFAULT_MAX_FILE_SIZE_BYTES,
)
from src.ingestion.pipeline import ingest_file_to_storage
from src.ingestion.upload import stage_upload
from src.persistence.board_index import BoardIndexError, board_kb_session
from src.persistence.document_storage import DocumentStorage
from src.persistence.errors import (
    BoardMismatchError,
    DatabaseConnectionError,
    DocumentDeletedError,
    DocumentProcessingConflictError,
    ProcessingOwnershipLostError,
    StorageError,
)

router = APIRouter(prefix=API_V1_PREFIX, tags=["Documents"])

MAX_UPLOAD_SIZE_BYTES = DEFAULT_MAX_FILE_SIZE_BYTES
_UPLOAD_FILE_FIELD = File(..., description="PDF, DOCX, TXT, or MD file")
_BOARD_ID_FIELD = Form(..., description="UUID of the caller-authorized Board")
_UPLOADED_BY_FIELD = Form(..., description="UUID of the uploading user")
_DOCUMENT_ID_FIELD = Form(
    default=None, description="Optional document UUID created by Backend"
)
_GENERATION_FIELD = Form(
    default=None, description="Optional processing generation UUID for retry safety"
)
_STORAGE_KEY_FIELD = Form(
    default=None, max_length=512, description="Canonical R2/FS object key from Backend"
)
_RECLAIM_FIELD = Form(
    default=False, description="Allow reclaiming an interrupted PROCESSING run"
)


def _upload_directory() -> Path:
    configured = os.environ.get(UPLOAD_DIRECTORY_ENV)
    directory = Path(configured) if configured else DEFAULT_UPLOAD_DIRECTORY
    return directory if directory.is_absolute() else Path.cwd() / directory


def _raise_ingestion_http_error(exc: Exception) -> NoReturn:
    if isinstance(exc, FileTooLargeError):
        code, detail = (
            status.HTTP_413_CONTENT_TOO_LARGE,
            UPLOAD_FILE_TOO_LARGE_DETAIL,
        )
    elif isinstance(exc, FileEmptyError):
        code, detail = (
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "Uploaded file is empty",
        )
    elif isinstance(exc, UnsupportedFileFormatError):
        code, detail = (
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            "Uploaded file format is not supported",
        )
    elif isinstance(exc, PageLimitExceededError):
        code, detail = (
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "Uploaded document exceeds the maximum page limit",
        )
    elif isinstance(exc, TextLimitExceededError):
        code, detail = (
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "Uploaded document exceeds the maximum extracted text length",
        )
    elif isinstance(exc, ScannedPdfNoTextError):
        code, detail = (
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "SCANNED_PDF_NO_TEXT: PDF contains no extractable text layer "
            "(scanned PDFs are not supported without OCR)",
        )
    elif isinstance(exc, FileValidationError):
        code, detail = (
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "Uploaded file failed validation",
        )
    elif isinstance(exc, (DocumentDeletedError, BoardMismatchError)):
        code, detail = (
            status.HTTP_404_NOT_FOUND,
            "Document not found",
        )
    elif isinstance(
        exc, (DocumentProcessingConflictError, ProcessingOwnershipLostError)
    ):
        code, detail = (
            status.HTTP_409_CONFLICT,
            "Document is already being processed or superseded by a newer retry",
        )
    elif isinstance(exc, DatabaseConnectionError):
        code, detail = (
            status.HTTP_503_SERVICE_UNAVAILABLE,
            DATABASE_UNAVAILABLE_DETAIL,
        )
    elif isinstance(exc, TikaError):
        code, detail = (status.HTTP_502_BAD_GATEWAY, "Document extraction failed")
    elif isinstance(exc, (IngestionError, StorageError)):
        code, detail = (
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "Document could not be processed",
        )
    else:
        code, detail = (
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "Document ingestion failed",
        )
    raise HTTPException(status_code=code, detail=detail) from exc


@router.post(
    DOCUMENTS_ROUTE_PATH,
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and ingest a document",
    description=(
        "Upload a PDF, DOCX, or UTF-8 text file and wait for synchronous ingestion. "
        "The caller must already be authorized for the supplied Board."
    ),
    responses={
        status.HTTP_401_UNAUTHORIZED: {"description": "Missing or invalid service key"},
        status.HTTP_409_CONFLICT: {
            "description": "Document is already being processed"
        },
        status.HTTP_413_CONTENT_TOO_LARGE: {
            "description": "Uploaded file exceeds the configured limit"
        },
        status.HTTP_415_UNSUPPORTED_MEDIA_TYPE: {
            "description": "Unsupported or invalid file format"
        },
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": "Invalid form fields or unreadable document"
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {"description": "Ingestion failed"},
        status.HTTP_502_BAD_GATEWAY: {
            "description": "Document extraction service failed"
        },
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "description": "Service API key or database is unavailable"
        },
    },
    dependencies=[Depends(require_service_key)],
)
def upload_document(
    file: UploadFile = _UPLOAD_FILE_FIELD,
    board_id: uuid.UUID = _BOARD_ID_FIELD,
    uploaded_by: uuid.UUID = _UPLOADED_BY_FIELD,
    document_id: uuid.UUID | None = _DOCUMENT_ID_FIELD,
    processing_generation: uuid.UUID | None = _GENERATION_FIELD,
    storage_key: str | None = _STORAGE_KEY_FIELD,
    reclaim: bool = _RECLAIM_FIELD,
) -> DocumentUploadResponse:
    try:
        with board_kb_session(board_id, mode="lifecycle"):
            return _upload_document(
                file,
                board_id,
                uploaded_by,
                document_id=document_id,
                processing_generation=processing_generation,
                storage_key=storage_key,
                reclaim=reclaim,
            )
    except BoardIndexError as exc:
        raise_index_http_error(exc)
    except DatabaseConnectionError as exc:
        _raise_ingestion_http_error(exc)


def _cleanup_staged_dir(path: Path, upload_root: Path) -> None:
    path.unlink(missing_ok=True)
    resolved_root = upload_root.resolve()
    parent = path.parent
    while parent != parent.parent:
        try:
            if parent.resolve() == resolved_root:
                break
            parent.rmdir()
        except OSError:
            break
        parent = parent.parent


def _upload_document(
    file,
    board_id,
    uploaded_by,
    *,
    document_id: uuid.UUID | None = None,
    processing_generation: uuid.UUID | None = None,
    storage_key: str | None = None,
    reclaim: bool = False,
) -> DocumentUploadResponse:
    """Persist the upload and run the synchronous ingestion pipeline."""
    target_doc_id = document_id or uuid.uuid4()
    normalized_storage_key = (
        storage_key.strip() if storage_key and storage_key.strip() else None
    )
    attempt_id = (
        uuid.uuid4()
        if (document_id is not None or normalized_storage_key is not None)
        else None
    )
    upload_root = _upload_directory()
    try:
        staged = stage_upload(
            file.file,
            file.filename,
            root=upload_root,
            document_id=target_doc_id,
            max_size_bytes=MAX_UPLOAD_SIZE_BYTES,
            attempt_id=attempt_id,
        )
    except FileValidationError as exc:
        _raise_ingestion_http_error(exc)
    except OSError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not store uploaded file",
        ) from exc

    try:
        ingest_kwargs: dict[str, object] = {
            "file_path": staged,
            "board_id": board_id,
            "uploaded_by": uploaded_by,
            "document_id": target_doc_id,
        }
        if reclaim:
            ingest_kwargs["reclaim"] = True
        if processing_generation is not None:
            ingest_kwargs["processing_generation"] = processing_generation
        if normalized_storage_key is not None:
            ingest_kwargs["storage_key"] = normalized_storage_key

        persisted_id, embedded_document = ingest_file_to_storage(**ingest_kwargs)
        persisted_uuid = uuid.UUID(str(persisted_id))
        if persisted_uuid != target_doc_id:
            raise RuntimeError("Ingestion returned a different document identifier")
    except Exception as exc:
        _raise_ingestion_http_error(exc)
    finally:
        _cleanup_staged_dir(staged.path, upload_root)

    return DocumentUploadResponse(
        document_id=target_doc_id,
        status=DocumentStatus.READY,
        chunk_count=embedded_document.total_chunks,
        total_tokens=embedded_document.total_tokens,
        processing_generation=processing_generation,
    )


@router.get(
    DOCUMENTS_ROUTE_PATH,
    response_model=DocumentListResponse,
    summary="List active Knowledge Base documents in a Board",
    responses={
        status.HTTP_401_UNAUTHORIZED: {"description": "Missing or invalid service key"},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"description": "AI database unavailable"},
    },
    dependencies=[Depends(require_service_key)],
)
def list_documents(
    board_id: Annotated[uuid.UUID, Query(description="Board UUID to filter documents")],
    doc_status: Annotated[
        DocumentStatus | None,
        Query(alias="status", description="Optional status filter"),
    ] = None,
) -> DocumentListResponse:
    try:
        rows = DocumentStorage().list_documents_by_board(board_id, status=doc_status)
    except DatabaseConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=DATABASE_UNAVAILABLE_DETAIL,
        ) from exc

    return DocumentListResponse(
        board_id=board_id,
        documents=[
            DocumentSummaryResponse(
                document_id=uuid.UUID(r.id),
                board_id=uuid.UUID(r.board_id),
                uploaded_by=uuid.UUID(r.uploaded_by),
                file_name=r.file_name,
                mime_type=r.mime_type,
                file_size=r.file_size,
                status=DocumentStatus(r.status),
                processing_generation=(
                    uuid.UUID(r.processing_generation)
                    if r.processing_generation
                    else None
                ),
                chunk_count=r.chunk_count,
                error_message=(
                    str(r.metadata["error_message"])
                    if isinstance(r.metadata, dict) and r.metadata.get("error_message")
                    else None
                ),
                created_at=r.created_at,
                updated_at=r.updated_at,
            )
            for r in rows
        ],
    )


@router.get(
    f"{DOCUMENTS_ROUTE_PATH}/{{document_id}}/chunks",
    response_model=DocumentChunksResponse,
    summary="Preview extracted chunks for a Knowledge Base document",
    responses={
        status.HTTP_401_UNAUTHORIZED: {"description": "Missing or invalid service key"},
        status.HTTP_404_NOT_FOUND: {"description": "Document not found"},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"description": "AI database unavailable"},
    },
    dependencies=[Depends(require_service_key)],
)
def get_document_chunks(
    document_id: uuid.UUID,
    board_id: Annotated[uuid.UUID, Query(description="Authorized Board UUID")],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentChunksResponse:
    try:
        result = DocumentStorage().list_document_chunks(
            document_id, board_id, limit=limit, offset=offset
        )
    except DatabaseConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=DATABASE_UNAVAILABLE_DETAIL,
        ) from exc

    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )

    record, total_chunks, chunks = result
    return DocumentChunksResponse(
        document_id=uuid.UUID(record.id),
        board_id=uuid.UUID(record.board_id),
        file_name=record.file_name,
        status=DocumentStatus(record.status),
        total_chunks=total_chunks,
        limit=limit,
        offset=offset,
        chunks=[
            DocumentChunkPreviewResponse(
                chunk_id=c.id,
                chunk_index=c.chunk_index,
                content=c.content,
                page_number=c.page_number,
                start_offset=c.start_offset,
                end_offset=c.end_offset,
            )
            for c in chunks
        ],
    )


@router.delete(
    f"{DOCUMENTS_ROUTE_PATH}/{{document_id}}",
    response_model=DocumentDeleteResponse,
    summary="Soft-delete a document and purge its indexed vector chunks",
    responses={
        status.HTTP_401_UNAUTHORIZED: {"description": "Missing or invalid service key"},
        status.HTTP_404_NOT_FOUND: {"description": "Document not found"},
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "description": "AI database unavailable or board reindex in progress"
        },
    },
    dependencies=[Depends(require_service_key)],
)
def delete_document(
    document_id: uuid.UUID,
    board_id: Annotated[uuid.UUID, Query(description="Authorized Board UUID")],
) -> DocumentDeleteResponse:
    try:
        with board_kb_session(board_id, mode="lifecycle"):
            deleted_chunks = DocumentStorage().soft_delete_document(
                document_id, board_id
            )
    except BoardIndexError as exc:
        raise_index_http_error(exc)
    except DatabaseConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=DATABASE_UNAVAILABLE_DETAIL,
        ) from exc

    if deleted_chunks is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )

    return DocumentDeleteResponse(
        document_id=document_id,
        deleted=True,
        chunks_deleted=deleted_chunks,
    )
