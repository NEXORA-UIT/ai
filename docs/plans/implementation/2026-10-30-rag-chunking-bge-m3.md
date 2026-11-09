# RAG Recursive Chunking with BGE-M3 Tokenizer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement deterministic recursive text chunking for `CleanedDocument` measured by the BGE-M3 tokenizer (target 512 tokens, 64 tokens overlap), with exact half-open character offsets `[start_offset, end_offset)`, non-fabricated page mapping, and a CLI preview tool, without downloading model weights or writing to database.

**Architecture:**
A pure-Python chunking engine operates strictly on `CleanedDocument` without calling Tika, reading raw files, or touching the database. Length is measured via BGE-M3 tokenizer (`BAAI/bge-m3`) with a clean `TokenCounter` abstraction. Documents are recursively split along natural boundaries (`\n\n`, `\n`, sentence, word) to target 512 tokens with 64-token overlap. Each chunk records 0-indexed sequence, exact character slice `[start_offset, end_offset)` in `cleaned_text`, source metadata, and page number derived strictly from `page_spans` (or `None` when unavailable).

**Tech Stack:**
- Python 3.12, `dataclasses(frozen=True)`
- Hugging Face `tokenizers` / `transformers` (tokenizer only: `tokenizer.json`, `sentencepiece.bpe.model`; zero PyTorch / model weights)
- `pytest` for unit & regression tests, `ruff` for lint & format

**Spec:** User specification for Phase 2 RAG Chunking (2026-10-30).

## Global Constraints
- Operate strictly in repository `ai` on branch `feat/rag-ingestion-local` (or dedicated chunking branch).
- Do NOT download BGE-M3 model weights (`model.safetensors` ~2.2GB); only tokenizer files are permitted.
- Do NOT modify `Backend` or `Frontend`.
- Do NOT run database migrations or write vectors to PostgreSQL/pgvector.
- Chunker consumes only `CleanedDocument` and produces `ChunkedDocument` with `list[Chunk]`.
- Offsets must follow the half-open interval `[start_offset, end_offset)` where `cleaned_text[start:end]` matches chunk content.
- `page_number` must be derived strictly from `cleaned_doc.page_spans`; if `page_spans is None`, `page_number` MUST be `None` (never guessed or fabricated).
- Overlap is intentional context preservation, not duplicate data; actual overlap may be less than 64 tokens to snap to clean boundaries.
- No content lost other than agreed whitespace trimming at chunk boundaries.
- All existing 50 tests in the repo must remain GREEN.

## Review Focus
1. **Empty / Tiny Document:** Document with fewer tokens than `chunk_size` produces exactly 1 chunk with `chunk_index=0`, `start_offset=0`, `end_offset=len(cleaned_text)`.
2. **Oversized Paragraphs:** Single unbroken paragraphs exceeding 512 tokens are split recursively by sentence (`. `) and whitespace (` `) without infinite loops or dropping words.
3. **Exact Offset Slicing:** Slicing `cleaned_text[chunk.start_offset:chunk.end_offset]` must match `chunk.content` exactly across all chunks.
4. **Unpaginated Documents (DOCX/TXT):** When `page_spans is None`, every generated chunk has `page_number is None`.
5. **Multi-page PDF Boundary Crossing:** When a chunk starts on Page 1 and ends on Page 2, `page_number` is accurately assigned to the starting page (1), without crashing or inventing fractional pages.

---

### Task 1: Chunk Data Schemas

**Files:**
- Modify: `src/ingestion/schemas.py`
- Test: `tests/ingestion/test_chunk_schemas.py`

**Interfaces:**
- Consumes: `CleanedDocument`, `PageSpan` from `src/ingestion/schemas.py`
- Produces: `Chunk`, `ChunkedDocument` in `src/ingestion/schemas.py`

- [ ] **Step 1: Write failing schema tests in `tests/ingestion/test_chunk_schemas.py`**

```python
from src.ingestion.schemas import Chunk, ChunkedDocument


def test_chunk_attributes_and_post_init_validation():
    chunk = Chunk(
        chunk_index=0,
        content="Nội dung kiểm thử.",
        token_count=5,
        start_offset=0,
        end_offset=18,
        page_number=1,
        metadata={"file_name": "test.pdf"},
    )
    assert chunk.chunk_index == 0
    assert chunk.char_count == 18
    assert chunk.page_number == 1


def test_chunk_rejects_negative_index_or_inverted_offsets():
    import pytest

    with pytest.raises(ValueError, match="chunk_index must be >= 0"):
        Chunk(
            chunk_index=-1,
            content="abc",
            token_count=1,
            start_offset=0,
            end_offset=3,
        )

    with pytest.raises(ValueError, match="end_offset"):
        Chunk(
            chunk_index=0,
            content="abc",
            token_count=1,
            start_offset=10,
            end_offset=5,
        )
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/ingestion/test_chunk_schemas.py -v`
Expected: FAIL with `ImportError: cannot import name 'Chunk'`

- [ ] **Step 3: Implement `Chunk` and `ChunkedDocument` in `src/ingestion/schemas.py`**

Add immutable dataclasses:
- `Chunk(chunk_index, content, token_count, start_offset, end_offset, page_number, metadata)` with `char_count` auto-computed in `__post_init__`.
- `ChunkedDocument(document_name, total_chunks, total_tokens, chunks, chunking_version, config)`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/ingestion/test_chunk_schemas.py -v`
Expected: PASS

- [ ] **Step 5: Run ruff check and format**

Run: `uv run ruff check src/ingestion/schemas.py tests/ingestion/test_chunk_schemas.py; uv run ruff format --check src/ingestion/schemas.py tests/ingestion/test_chunk_schemas.py`
Expected: PASS with 0 errors

---

### Task 2: Tokenizer Wrapper & Token Counting Abstraction

**Files:**
- Modify: `pyproject.toml` (add `tokenizers>=0.19,<1` or `transformers>=4.40,<5`)
- Create: `src/ingestion/tokenizer.py`
- Test: `tests/ingestion/test_tokenizer.py`

**Interfaces:**
- Consumes: Hugging Face `AutoTokenizer` or `tokenizers.Tokenizer` for `BAAI/bge-m3`
- Produces: `TokenCounter` (Protocol), `BgeM3Tokenizer`, `WhitespaceTokenCounter`

- [ ] **Step 1: Write failing tokenizer tests in `tests/ingestion/test_tokenizer.py`**

```python
from src.ingestion.tokenizer import TokenCounter, WhitespaceTokenCounter


def test_whitespace_token_counter():
    counter: TokenCounter = WhitespaceTokenCounter()
    text = "Hệ thống quản lý Nexora"
    assert counter.count_tokens(text) == 4
    assert counter.name == "whitespace"


def test_bge_m3_tokenizer_interface():
    # Test that BgeM3Tokenizer complies with TokenCounter protocol
    from src.ingestion.tokenizer import BgeM3Tokenizer

    # Does not load weights, only tokenizer metadata
    tokenizer = BgeM3Tokenizer.get_instance(mock_mode=True)
    assert tokenizer.count_tokens("Xin chào thế giới") > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/ingestion/test_tokenizer.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.ingestion.tokenizer'`

- [ ] **Step 3: Add dependency and implement `src/ingestion/tokenizer.py`**

1. Add `tokenizers>=0.19,<1` or `transformers>=4.40,<5` to `pyproject.toml` and run `uv sync`.
2. Implement:
   - Protocol `TokenCounter` with methods `count_tokens(text: str) -> int` and property `name: str`.
   - `WhitespaceTokenCounter` for deterministic offline testing with 0 network latency.
   - `BgeM3Tokenizer`: loads `BAAI/bge-m3` tokenizer files (cached in `~/.cache/huggingface/hub`). Handles offline fallback cleanly.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/ingestion/test_tokenizer.py -v`
Expected: PASS

- [ ] **Step 5: Run ruff check and format**

Run: `uv run ruff check src/ingestion/tokenizer.py tests/ingestion/test_tokenizer.py; uv run ruff format --check src/ingestion/tokenizer.py tests/ingestion/test_tokenizer.py`
Expected: PASS with 0 errors

---

### Task 3: Recursive Chunker Engine

**Files:**
- Create: `src/ingestion/chunker.py`
- Test: `tests/ingestion/test_chunker.py`

**Interfaces:**
- Consumes: `CleanedDocument`, `Chunk`, `ChunkedDocument` from `src/ingestion/schemas.py`, `TokenCounter` from `src/ingestion/tokenizer.py`
- Produces: `chunk_document(cleaned_doc, token_counter, chunk_size, chunk_overlap, chunking_version) -> ChunkedDocument`

- [ ] **Step 1: Write failing chunker tests in `tests/ingestion/test_chunker.py`**

```python
from src.ingestion.chunker import chunk_document
from src.ingestion.schemas import CleanedDocument, PageSpan
from src.ingestion.tokenizer import WhitespaceTokenCounter


def test_short_document_produces_single_chunk():
    doc = CleanedDocument(
        cleaned_text="Đoạn văn ngắn gọn.",
        file_name="test.txt",
        mime_type="text/plain",
    )
    counter = WhitespaceTokenCounter()
    result = chunk_document(
        doc, token_counter=counter, chunk_size=512, chunk_overlap=64
    )

    assert result.total_chunks == 1
    assert result.chunks[0].chunk_index == 0
    assert result.chunks[0].content == "Đoạn văn ngắn gọn."
    assert result.chunks[0].start_offset == 0
    assert result.chunks[0].end_offset == len("Đoạn văn ngắn gọn.")
    assert result.chunks[0].page_number is None


def test_multipage_pdf_resolves_page_numbers():
    text = "Trang 1 noi dung dau.\n\nTrang 2 noi dung sau."
    p1_end = len("Trang 1 noi dung dau.")
    p2_start = text.index("Trang 2")
    spans = [
        PageSpan(page_number=1, start_offset=0, end_offset=p1_end),
        PageSpan(page_number=2, start_offset=p2_start, end_offset=len(text)),
    ]
    doc = CleanedDocument(
        cleaned_text=text,
        file_name="multi.pdf",
        mime_type="application/pdf",
        page_spans=spans,
    )
    counter = WhitespaceTokenCounter()
    # Force splitting into 2 chunks with small chunk_size
    result = chunk_document(doc, token_counter=counter, chunk_size=5, chunk_overlap=1)

    assert result.total_chunks == 2
    assert result.chunks[0].page_number == 1
    assert result.chunks[1].page_number == 2


def test_offset_slicing_matches_content_exactly():
    text = (
        "Mục 1: Tổng quan dự án.\n\n"
        "Mục 2: Kiến trúc microservices.\n\n"
        "Mục 3: Ingestion pipeline và RAG retrieval."
    )
    doc = CleanedDocument(
        cleaned_text=text, file_name="doc.txt", mime_type="text/plain"
    )
    counter = WhitespaceTokenCounter()
    result = chunk_document(doc, token_counter=counter, chunk_size=6, chunk_overlap=2)

    for chunk in result.chunks:
        sliced = text[chunk.start_offset : chunk.end_offset]
        assert sliced == chunk.content
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/ingestion/test_chunker.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.ingestion.chunker'`

- [ ] **Step 3: Implement `chunk_document` in `src/ingestion/chunker.py`**

Algorithm:
1. Split text recursively using separator hierarchy `["\n\n", "\n", ". ", " "]`.
2. Group consecutive splits up to `chunk_size` tokens.
3. Compute overlap by carrying over up to `chunk_overlap` tokens from the tail of chunk $N$ into the head of chunk $N+1$, snapping to split boundaries.
4. Track exact `[start_offset, end_offset)` in `cleaned_text`.
5. Resolve `page_number`:
   - If `cleaned_doc.page_spans` is `None`: set `chunk.page_number = None`.
   - If `page_spans` exists: find span where `span.start_offset <= chunk.start_offset < span.end_offset`.
6. Return `ChunkedDocument`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/ingestion/test_chunker.py -v`
Expected: PASS

- [ ] **Step 5: Run ruff check and format**

Run: `uv run ruff check src/ingestion/chunker.py tests/ingestion/test_chunker.py; uv run ruff format --check src/ingestion/chunker.py tests/ingestion/test_chunker.py`
Expected: PASS with 0 errors

---

### Task 4: Pipeline Coordinator & Preview CLI Extension

**Files:**
- Modify: `src/ingestion/pipeline.py`
- Modify: `src/ingestion/preview.py`
- Test: `tests/ingestion/test_pipeline.py`

**Interfaces:**
- Consumes: `extract_and_clean` from `pipeline.py`, `chunk_document` from `chunker.py`, `BgeM3Tokenizer` from `tokenizer.py`
- Produces: `extract_clean_and_chunk(file_path, chunk_size, chunk_overlap, ...) -> tuple[ExtractionResult, CleanedDocument, ChunkedDocument]`
- CLI flags: `--chunk`, `--chunk-size` (default 512), `--chunk-overlap` (default 64) in `preview.py`

- [ ] **Step 1: Write failing pipeline test in `tests/ingestion/test_pipeline.py`**

```python
def test_extract_clean_and_chunk_pipeline(tmp_path):
    from src.ingestion.pipeline import extract_clean_and_chunk
    from tests.ingestion.fixtures import create_sample_txt

    txt_path = tmp_path / "sample.txt"
    create_sample_txt(txt_path)

    extraction, cleaned, chunked = extract_clean_and_chunk(
        file_path=txt_path,
        chunk_size=512,
        chunk_overlap=64,
        use_mock_tokenizer=True,
    )
    assert chunked.total_chunks >= 1
    assert chunked.chunks[0].chunk_index == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/ingestion/test_pipeline.py::test_extract_clean_and_chunk_pipeline -v`
Expected: FAIL with `cannot import name 'extract_clean_and_chunk'`

- [ ] **Step 3: Implement pipeline addition and preview CLI enhancement**

1. In `src/ingestion/pipeline.py`: add `extract_clean_and_chunk()`.
2. In `src/ingestion/preview.py`:
   - Add CLI arguments: `--chunk`, `--chunk-size` (default 512), `--chunk-overlap` (default 64).
   - If `--chunk` is specified: run chunking and print formatted chunk report:
     - Document summary: Total chunks, total tokens, avg tokens/chunk.
     - Per chunk: `Chunk #i [Tokens: X | Chars: Y | Offsets: S->E | Page: P]`, followed by text snippet.
     - If `--json`: include `"chunks"` array in JSON output.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/ingestion/test_pipeline.py -v`
Expected: PASS

- [ ] **Step 5: Run ruff check and format**

Run: `uv run ruff check src/ingestion/pipeline.py src/ingestion/preview.py; uv run ruff format --check src/ingestion/pipeline.py src/ingestion/preview.py`
Expected: PASS with 0 errors

---

### Task 5: Live Verification with Real BGE-M3 Tokenizer & Regression Suite

**Files:**
- Test: `tests/ingestion/test_chunker_integration.py`
- Test: All suites in `tests/`

- [ ] **Step 1: Write integration test with real BGE-M3 tokenizer**

Verify on real Vietnamese document with Vietnamese diacritics and English technical terms:
- Tokenizer loads from cache / HuggingFace (`BAAI/bge-m3`).
- Token count accurately reflects BGE-M3 subword tokens (not char or word count).
- Vietnamese accents preserved in all chunks without mangling.

- [ ] **Step 2: Run all unit and integration tests**

Run: `uv run pytest -v`
Expected: All tests PASS (50 existing + new chunking tests, 0 failures).

- [ ] **Step 3: Test Preview CLI on real TXT, DOCX, and PDF fixtures**

Run:
```powershell
uv run python -m src.ingestion.preview --file "C:\Users\ADMIN\AppData\Local\Temp\nexora_tika_preview\test_sample.txt" --chunk
uv run python -m src.ingestion.preview --file "C:\Users\ADMIN\AppData\Local\Temp\nexora_tika_preview\test_sample.docx" --chunk
uv run python -m src.ingestion.preview --file "C:\Users\ADMIN\AppData\Local\Temp\nexora_tika_preview\test_sample.pdf" --chunk
```
Expected: Verify chunk breakdown, token count, exact offsets, and page numbers.

- [ ] **Step 4: Run full ruff lint and format check**

Run: `uv run ruff check .; uv run ruff format --check .`
Expected: PASS with 0 errors.

---

### Task 6: Documentation Update

**Files:**
- Create or Modify: `docs/ingestion-chunking-guide.md`

- [ ] **Step 1: Document chunking architecture, configuration, and preview usage**
- Document:
  - Recursive splitting strategy and separator priorities.
  - BGE-M3 tokenization conventions.
  - Chunk size (512) and overlap (64) rationale.
  - CLI usage with `--chunk`, `--chunk-size`, `--chunk-overlap`.
  - Boundary behavior and known limitations (e.g., table flattening).
