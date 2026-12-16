"""Happy path uses original UTF-8 text, genuine tokenizer and bounded fake vectors."""

import hashlib
import json
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from src.documents.models import EmbeddedChunk, FileValidationResult
from src.ingestion.exceptions import FileValidationError
from src.ingestion.pipeline import extract_and_clean, extract_clean_chunk_and_embed
from src.persistence.document_storage import DocumentStorage


class Embedder:
    model_name = "gemini-embedding-001"
    revision = "gemini-embedding-001:retrieval-v1"
    dimension = 1024

    def embed_chunks(self, chunks, batch_size=None):
        return [EmbeddedChunk(chunk, [1.0] + [0.0] * 1023) for chunk in chunks]


@pytest.mark.parametrize("suffix", [".txt", ".md"])
def test_utf8_text_is_extracted_locally_and_has_no_invented_pages(
    tmp_path, monkeypatch, suffix
):
    text = "# Đồ án Nexora 🧪\n\nTiêu đề\fPhần nội dung <|endoftext|>."
    path = tmp_path / f"nguồn{suffix}"
    path.write_bytes(text.encode("utf-8"))

    def forbidden(*args, **kwargs):
        pytest.fail("UTF-8 text must not contact Apache Tika")

    monkeypatch.setattr("src.ingestion.extraction.tika_client.httpx.Client", forbidden)
    extraction, cleaned = extract_and_clean(path)
    assert extraction.raw_text == text
    assert extraction.file_name == path.name
    assert extraction.mime_type == (
        "text/markdown" if suffix == ".md" else "text/plain"
    )
    assert extraction.page_count is None
    assert cleaned.page_spans is None


@pytest.mark.parametrize("suffix", [".txt", ".md"])
def test_invalid_utf8_fails_before_any_network_request(tmp_path, monkeypatch, suffix):
    path = tmp_path / f"bad{suffix}"
    path.write_bytes(b"not valid UTF-8 \xff")

    def forbidden(*args, **kwargs):
        pytest.fail("Invalid UTF-8 must not contact Tika")

    monkeypatch.setattr("src.ingestion.extraction.tika_client.httpx.Client", forbidden)
    with pytest.raises(FileValidationError, match="UTF-8"):
        extract_and_clean(path)


def test_tokenizer_metadata_survives_embedding_and_storage_boundary():
    path = Path(__file__).resolve().parents[2] / "fixtures" / "tiktoken-smoke.md"
    _, cleaned, chunked, embedded = extract_clean_chunk_and_embed(
        path, embedder=Embedder()
    )
    assert embedded.chunking_version == "2.0.0"
    assert embedded.chunking_config == chunked.config
    for item in embedded.chunks:
        chunk = item.chunk
        assert (
            chunk.content == cleaned.cleaned_text[chunk.start_offset : chunk.end_offset]
        )
        assert chunk.metadata["tokenizer_name"] == "cl100k_base"
        assert chunk.page_number is None

    connection = MagicMock()
    cursor = connection.cursor.return_value.__enter__.return_value
    doc_id, token = uuid4(), uuid4()
    cursor.fetchone.return_value = (
        str(doc_id),
        "PROCESSING",
        str(token),
        {"kept": True},
    )
    storage = DocumentStorage(connection_factory=lambda: connection)
    storage.save_embedded_document(
        document_id=doc_id,
        processing_token=token,
        embedded_doc=embedded,
        file_validation=FileValidationResult(
            path.name,
            path.stat().st_size,
            hashlib.sha256(path.read_bytes()).hexdigest(),
            "text/markdown",
        ),
        storage_key="original://kb/demo.md",
    )
    update = cursor.execute.call_args_list[-1].args[1]
    metadata = json.loads(update["metadata"])
    assert metadata["kept"] is True
    assert metadata["tokenizer_name"] == "cl100k_base"
    assert metadata["tokenizer_revision"] == chunked.config["tokenizer_revision"]
    assert metadata["chunk_size"] == 512
    assert metadata["chunk_overlap"] == 64
