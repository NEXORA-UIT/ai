"""Real cl100k_base contracts: token budgets must not corrupt source text."""

import importlib
from importlib.metadata import version

import pytest

from src.documents.models import CleanedDocument, PageSpan
from src.ingestion.chunking import tokenizer as module
from src.ingestion.chunking.chunker import chunk_document


def counter():
    assert hasattr(module, "TiktokenTokenCounter"), (
        "tiktoken adapter is not implemented"
    )
    return module.TiktokenTokenCounter()


def test_token_ids_are_cl100k_without_added_special_tokens():
    tokenizer = counter()
    assert tokenizer.encode_ids("hello world") == [15339, 1917]
    assert tokenizer.encode_ids("hello world", add_special_tokens=True) == [15339, 1917]
    assert tokenizer.count_tokens("") == 0
    literal = "Ví dụ <|endoftext|> 🧪 vẫn là nội dung thường."
    ids = tokenizer.encode_ids(literal)
    encoding = importlib.import_module("tiktoken").get_encoding("cl100k_base")
    assert encoding.decode(ids) == literal
    assert tokenizer.count_tokens(literal) == len(ids)
    assert len(tokenizer.encode_ids("hello " * 10000)) > 8192


@pytest.mark.parametrize(
    "text",
    [
        ("Nexora quản lý dự án: cập nhật tiến độ và phân công thành viên 🧪🚀.\n" * 80),
        "TiếngViệt🧪" * 350,
        "e\u0301😊<|endoftext|>" * 200,
    ],
)
def test_default_chunker_preserves_unicode_source_and_token_budget(text):
    tokenizer = counter()
    result = chunk_document(CleanedDocument(text, "đồ-án.txt", "text/plain"))
    assert result.total_chunks > 1
    assert result.config == {
        "chunk_size": 512,
        "chunk_overlap": 64,
        "tokenizer_name": "cl100k_base",
        "tokenizer_revision": version("tiktoken"),
        "chunking_version": "2.0.0",
    }
    cursor = 0
    for chunk in result.chunks:
        assert chunk.content == text[chunk.start_offset : chunk.end_offset]
        assert "\ufffd" not in chunk.content
        assert chunk.token_count == tokenizer.count_tokens(chunk.content) <= 512
        assert chunk.page_number is None
        assert chunk.metadata["file_name"] == "đồ-án.txt"
        assert chunk.metadata["tokenizer_name"] == "cl100k_base"
        assert chunk.metadata["tokenizer_revision"] == version("tiktoken")
        # Delimiters may sit between chunks, but source words must not be dropped.
        if chunk.start_offset > cursor:
            assert text[cursor : chunk.start_offset].isspace()
        assert chunk.end_offset > cursor
        cursor = chunk.end_offset
    assert not text[cursor:].strip()


def test_overlap_reaches_64_tokens_when_word_boundaries_allow_it():
    tokenizer = counter()
    text = " ".join(["hello"] * 1400)
    result = chunk_document(CleanedDocument(text, "overlap.txt", "text/plain"))
    assert result.total_chunks > 1
    for previous, current in zip(result.chunks, result.chunks[1:], strict=False):
        overlap = text[current.start_offset : previous.end_offset]
        assert tokenizer.count_tokens(overlap) == 64
        assert current.end_offset > previous.end_offset


def test_known_page_and_source_metadata_survive_tiktoken_chunking():
    counter()
    text = "Nội dung trang thứ hai 🧪."
    document = CleanedDocument(
        text,
        "nguồn.pdf",
        "application/pdf",
        metadata={"source_tag": "demo"},
        page_spans=[PageSpan(2, 0, len(text))],
    )
    chunk = chunk_document(document).chunks[0]
    assert chunk.page_number == 2
    assert chunk.start_offset == 0
    assert chunk.end_offset == len(text)
    assert chunk.metadata["source_tag"] == "demo"
    assert chunk.metadata["mime_type"] == "application/pdf"
