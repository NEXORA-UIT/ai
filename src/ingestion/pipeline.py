"""High-level Python callable interface for document extraction and cleaning."""

from __future__ import annotations

import hashlib
import logging
import uuid
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from src.documents.models import (
    ChunkedDocument,
    CleanedDocument,
    EmbeddedDocument,
    ExtractionResult,
    FileValidationResult,
)
from src.embedding.runtime import get_default_embedder
from src.ingestion.chunking.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from src.ingestion.cleaning.cleaner import clean_document
from src.ingestion.config import (
    DEFAULT_INGESTION_BATCH_SIZE,
    DEFAULT_MAX_DOCUMENT_PAGES,
    DEFAULT_MAX_EXTRACTED_CHARS,
)
from src.ingestion.exceptions import (
    EmptyDocumentError,
    FileTooLargeError,
    PageLimitExceededError,
    ScannedPdfNoTextError,
    TextLimitExceededError,
    TikaConnectionError,
)
from src.ingestion.extraction.file_validator import ValidatedFile, validate_file
from src.ingestion.extraction.python_fallback import (
    DOCX_MIME_TYPE,
    extract_with_python_fallback,
)
from src.ingestion.extraction.tika_client import (
    DEFAULT_MAX_FILE_SIZE_BYTES,
    DEFAULT_TIMEOUT_SECONDS,
    TikaClient,
)
from src.persistence.board_index import board_kb_operation
from src.persistence.document_storage import DocumentStorage, sanitize_error_message
from src.persistence.errors import StorageValidationError

if TYPE_CHECKING:
    from src.embedding.embedder import Embedder
    from src.ingestion.chunking.tokenizer import TokenCounter
    from src.persistence.reindex_storage import OriginalDocument

logger = logging.getLogger(__name__)


def _record_ingestion_failure(
    storage: DocumentStorage,
    document_id: str,
    token: uuid.UUID,
    *,
    stage: str,
    error: Exception,
    expected_generation: str | uuid.UUID | None = None,
) -> None:
    try:
        kwargs: dict[str, object] = {
            "document_id": document_id,
            "processing_token": token,
            "error_stage": stage,
            "error_type": type(error).__name__,
            "error_message": sanitize_error_message(error),
        }
        if expected_generation is not None:
            kwargs["expected_generation"] = expected_generation
        storage.mark_document_failed(**kwargs)
    except Exception as exc:
        logger.warning(
            "Could not record ingestion failure for document %s at %s (%s)",
            document_id,
            stage,
            type(exc).__name__,
        )


def extract_and_clean(
    file_path: Path | str | ValidatedFile,
    tika_endpoint: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    *,
    max_pages: int | None = DEFAULT_MAX_DOCUMENT_PAGES,
    max_extracted_chars: int | None = DEFAULT_MAX_EXTRACTED_CHARS,
) -> tuple[ExtractionResult, CleanedDocument]:
    """Execute complete extraction and text cleaning on a local file.

    Args:
        file_path: Path to target file (.txt, .pdf, .docx, .md).
        tika_endpoint: Optional override for Apache Tika endpoint.
        timeout: HTTP timeout in seconds.
        max_file_size_bytes: Maximum allowed file size limit.
        max_pages: Optional page count cap (None disables limit).
        max_extracted_chars: Optional cleaned text character cap (None disables limit).

    Returns:
        tuple[ExtractionResult, CleanedDocument]:
            - ExtractionResult: Raw extracted text and metadata directly from Tika.
            - CleanedDocument: Cleaned, normalized text with verified page spans.

    Raises:
        FileValidationError: If file fails validation or exceeds page/char caps.
        TikaError: If extraction fails.
        EmptyDocumentError: If document contains no readable text after cleaning.
    """
    client = TikaClient(
        endpoint=tika_endpoint,
        timeout=timeout,
        max_file_size_bytes=max_file_size_bytes,
    )
    try:
        extraction = (
            client.extract_validated_file(file_path)
            if isinstance(file_path, ValidatedFile)
            else client.extract_file(file_path)
        )
    except TikaConnectionError:
        if isinstance(file_path, ValidatedFile):
            resolved_path, mime_type = file_path.path, file_path.mime_type
        else:
            resolved_path, mime_type, _ = validate_file(
                file_path, max_size_bytes=max_file_size_bytes
            )
        if mime_type not in {"application/pdf", DOCX_MIME_TYPE}:
            raise
        logger.warning(
            "tika_unreachable_using_python_fallback mime_type=%s", mime_type
        )
        with resolved_path.open("rb") as source:
            content = source.read(max_file_size_bytes + 1)
        if len(content) > max_file_size_bytes:
            raise FileTooLargeError(
                f"File '{resolved_path.name}' exceeds the "
                f"{max_file_size_bytes}-byte limit"
            ) from None
        extraction = extract_with_python_fallback(
            content, resolved_path.name, mime_type, max_pages=max_pages
        )
    if (
        max_pages is not None
        and extraction.page_count is not None
        and extraction.page_count > max_pages
    ):
        raise PageLimitExceededError(
            f"Document '{extraction.file_name}' has {extraction.page_count} pages, "
            f"exceeding the {max_pages}-page limit"
        )
    try:
        cleaned = clean_document(extraction)
    except EmptyDocumentError as exc:
        if (
            extraction.mime_type == "application/pdf"
            and (extraction.page_count or 0) > 0
        ):
            raise ScannedPdfNoTextError(
                "PDF appears to be scanned or contains no extractable text layer"
            ) from exc
        raise
    if (
        extraction.mime_type == "application/pdf"
        and (extraction.page_count or 0) > 0
        and not cleaned.cleaned_text.strip()
    ):
        raise ScannedPdfNoTextError(
            "PDF appears to be scanned or contains no extractable text layer"
        )
    char_count = len(cleaned.cleaned_text)
    if max_extracted_chars is not None and char_count > max_extracted_chars:
        raise TextLimitExceededError(
            f"Document '{extraction.file_name}' extracted text ({char_count} chars) "
            f"exceeds the {max_extracted_chars}-character limit"
        )
    return extraction, cleaned


def extract_clean_and_chunk(
    file_path: Path | str | ValidatedFile,
    token_counter: TokenCounter | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    tika_endpoint: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    *,
    max_pages: int | None = DEFAULT_MAX_DOCUMENT_PAGES,
    max_extracted_chars: int | None = DEFAULT_MAX_EXTRACTED_CHARS,
) -> tuple[ExtractionResult, CleanedDocument, ChunkedDocument]:
    """Execute complete extraction, text cleaning, and chunking on a local file.

    Args:
        file_path: Path to target file (.txt, .pdf, .docx, .md).
        token_counter: TokenCounter instance (defaults to TiktokenTokenCounter).
        chunk_size: Target maximum tokens per chunk (default 512).
        chunk_overlap: Overlap tokens between adjacent chunks (default 64).
        tika_endpoint: Optional override for Apache Tika endpoint.
        timeout: HTTP timeout in seconds.
        max_file_size_bytes: Maximum allowed file size limit.
        max_pages: Optional page count cap (None disables limit).
        max_extracted_chars: Optional cleaned text character cap (None disables limit).

    Returns:
        tuple[ExtractionResult, CleanedDocument, ChunkedDocument]:
            - ExtractionResult: Raw output from Tika.
            - CleanedDocument: Cleaned text and metadata.
            - ChunkedDocument: Ordered chunks with verified offsets and token counts.
    """
    from src.ingestion.chunking.chunker import chunk_document

    extraction, cleaned = extract_and_clean(
        file_path=file_path,
        tika_endpoint=tika_endpoint,
        timeout=timeout,
        max_file_size_bytes=max_file_size_bytes,
        max_pages=max_pages,
        max_extracted_chars=max_extracted_chars,
    )
    chunked = chunk_document(
        cleaned_doc=cleaned,
        token_counter=token_counter,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return extraction, cleaned, chunked


def extract_clean_chunk_and_embed(
    file_path: Path | str | ValidatedFile,
    embedder: Embedder | None = None,
    token_counter: TokenCounter | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    batch_size: int = DEFAULT_INGESTION_BATCH_SIZE,
    tika_endpoint: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    *,
    max_pages: int | None = DEFAULT_MAX_DOCUMENT_PAGES,
    max_extracted_chars: int | None = DEFAULT_MAX_EXTRACTED_CHARS,
) -> tuple[ExtractionResult, CleanedDocument, ChunkedDocument, EmbeddedDocument]:
    """Execute complete extraction, cleaning, chunking, and embedding on a local file.

    Args:
        file_path: Path to target file (.txt, .pdf, .docx, .md).
        embedder: Optional Embedder instance (defaults to GeminiEmbedder).
        token_counter: TokenCounter instance (defaults to TiktokenTokenCounter).
        chunk_size: Target maximum tokens per chunk (default 512).
        chunk_overlap: Overlap tokens between adjacent chunks (default 64).
        batch_size: Inference batch size for document embedding (default 8).
        tika_endpoint: Optional override for Apache Tika endpoint.
        timeout: HTTP timeout in seconds.
        max_file_size_bytes: Maximum allowed file size limit.
        max_pages: Optional page count cap (None disables limit).
        max_extracted_chars: Optional cleaned text character cap (None disables limit).

    Returns:
        tuple[ExtractionResult, CleanedDocument, ChunkedDocument, EmbeddedDocument]:
            All intermediate and final pipeline stage artifacts.
    """
    extraction, cleaned, chunked = extract_clean_and_chunk(
        file_path=file_path,
        token_counter=token_counter,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        tika_endpoint=tika_endpoint,
        timeout=timeout,
        max_file_size_bytes=max_file_size_bytes,
        max_pages=max_pages,
        max_extracted_chars=max_extracted_chars,
    )

    model = embedder if embedder is not None else get_default_embedder()
    embedded_doc = embed_chunked_document(
        chunked, cleaned, embedder=model, batch_size=batch_size
    )
    return extraction, cleaned, chunked, embedded_doc


def embed_chunked_document(
    chunked: ChunkedDocument,
    cleaned: CleanedDocument,
    *,
    embedder: Embedder,
    batch_size: int,
) -> EmbeddedDocument:
    """Embed the ordered chunks and attach the pipeline's model metadata."""
    embedded_chunks = embedder.embed_chunks(chunked.chunks, batch_size=batch_size)
    return EmbeddedDocument(
        document_name=chunked.document_name,
        total_chunks=len(embedded_chunks),
        total_tokens=chunked.total_tokens,
        chunks=embedded_chunks,
        model_name=embedder.model_name,
        model_revision=embedder.revision or "",
        dimension=embedder.dimension,
        normalized=True,
        chunking_version=chunked.chunking_version,
        cleaning_version=cleaned.cleaning_version,
        chunking_config=dict(chunked.config),
    )


@board_kb_operation
def ingest_file_to_storage(
    file_path: Path | str | ValidatedFile,
    board_id: str | uuid.UUID,
    uploaded_by: str | uuid.UUID,
    storage: DocumentStorage | None = None,
    document_id: str | uuid.UUID | None = None,
    reclaim: bool = False,
    embedder: Embedder | None = None,
    token_counter: TokenCounter | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    batch_size: int = DEFAULT_INGESTION_BATCH_SIZE,
    tika_endpoint: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    source_metadata: OriginalDocument | None = None,
    *,
    max_pages: int | None = DEFAULT_MAX_DOCUMENT_PAGES,
    max_extracted_chars: int | None = DEFAULT_MAX_EXTRACTED_CHARS,
    processing_generation: str | uuid.UUID | None = None,
    storage_key: str | None = None,
) -> tuple[str, EmbeddedDocument]:
    """Execute complete ingestion pipeline and persist to PostgreSQL/pgvector.

    Follows strict 4-phase transaction lifecycle:
      Phase 1: Claim document in short transaction (returns processing_token)
      Phase 2: Extraction, cleaning, chunking, and embedding (OUTSIDE transaction)
      Phase 3: Verify token and atomically persist chunks + mark READY
      Phase 4: On error, mark document FAILED in isolated transaction if token owned.

    Args:
        file_path: Path to target file (.txt, .pdf, .docx).
        board_id: UUID of owning Board.
        uploaded_by: UUID of uploading User.
        storage: DocumentStorage instance (defaults to default DocumentStorage()).
        document_id: Optional UUID of existing/target document for reprocess.
        reclaim: Allow reclaiming ownership of a PROCESSING document.
        embedder: Optional Embedder instance.
        token_counter: Optional TokenCounter instance.
        chunk_size: Target content tokens per chunk.
        chunk_overlap: Overlap tokens between adjacent chunks.
        batch_size: Inference batch size.
        tika_endpoint: Optional override for Tika server endpoint.
        timeout: HTTP timeout in seconds.
        max_file_size_bytes: Maximum allowed file size limit.

    Returns:
        tuple[str, EmbeddedDocument]: (persisted_document_id, embedded_doc)
    """
    validated = (
        file_path
        if isinstance(file_path, ValidatedFile)
        else ValidatedFile(
            *validate_file(file_path, max_size_bytes=max_file_size_bytes)
        )
    )
    if validated.size_bytes > max_file_size_bytes:
        raise FileTooLargeError("Validated file exceeds the ingestion size limit")
    path = validated.path
    with path.open("rb") as source:
        sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    file_validation = FileValidationResult(
        file_name=path.name,
        file_size_bytes=validated.size_bytes,
        sha256=sha256,
        mime_type=validated.mime_type,
    )
    resolved_storage_key = storage_key or f"local://{path.resolve().as_posix()}"
    if source_metadata is not None:
        expected_gen = (
            str(uuid.UUID(str(source_metadata.processing_generation)))
            if source_metadata.processing_generation is not None
            else None
        )
        provided_gen = (
            str(uuid.UUID(str(processing_generation)))
            if processing_generation is not None
            else None
        )
        if (
            str(board_id) != source_metadata.board_id
            or str(document_id) != source_metadata.id
            or str(uploaded_by) != source_metadata.uploaded_by
            or provided_gen != expected_gen
            or (path.name, validated.mime_type, validated.size_bytes, sha256)
            != (
                source_metadata.file_name,
                source_metadata.mime_type,
                source_metadata.file_size,
                source_metadata.checksum,
            )
        ):
            raise StorageValidationError(
                "Original source identity changed before claim"
            )
        resolved_storage_key = source_metadata.storage_key

    if storage is None:
        storage = DocumentStorage()

    # Phase 1: Claim/create document under short transaction
    claim_kwargs: dict[str, object] = {
        "board_id": board_id,
        "uploaded_by": uploaded_by,
        "file_name": file_validation.file_name,
        "storage_key": resolved_storage_key,
        "mime_type": file_validation.mime_type,
        "file_size": file_validation.file_size_bytes,
        "checksum": file_validation.sha256,
        "document_id": document_id,
        "reclaim": reclaim,
    }
    if processing_generation is not None:
        claim_kwargs["processing_generation"] = processing_generation
    doc_id, token = storage.claim_or_create_document(**claim_kwargs)

    # Phase 2: Heavy computation completely OUTSIDE database transaction
    try:
        _, _, _, embedded_doc = extract_clean_chunk_and_embed(
            file_path=replace(validated, sha256=sha256),
            embedder=embedder,
            token_counter=token_counter,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            batch_size=batch_size,
            tika_endpoint=tika_endpoint,
            timeout=timeout,
            max_file_size_bytes=max_file_size_bytes,
            max_pages=max_pages,
            max_extracted_chars=max_extracted_chars,
        )
    except Exception as exc:
        _record_ingestion_failure(
            storage,
            doc_id,
            token,
            stage="extraction_or_embedding",
            error=exc,
            expected_generation=processing_generation,
        )
        raise

    # Phase 3: Atomically persist chunks and transition to READY
    try:
        save_kwargs: dict[str, object] = {
            "document_id": doc_id,
            "processing_token": token,
            "embedded_doc": embedded_doc,
            "file_validation": file_validation,
            "storage_key": resolved_storage_key,
        }
        if processing_generation is not None:
            save_kwargs["expected_generation"] = processing_generation
        storage.save_embedded_document(**save_kwargs)
    except Exception as exc:
        _record_ingestion_failure(
            storage,
            doc_id,
            token,
            stage="storage_persist",
            error=exc,
            expected_generation=processing_generation,
        )
        raise

    return doc_id, embedded_doc
