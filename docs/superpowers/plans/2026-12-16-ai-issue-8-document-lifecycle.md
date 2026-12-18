# AI Issue #8 — Document Lifecycle, Knowledge Base API & Citation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Hoàn thiện vòng đời tài liệu trên `NEXORA-UIT/ai` (`POST /v1/documents` đồng bộ hỗ trợ `document_id`/`processing_generation`/`storage_key`/dọn file tạm, `GET /v1/documents`, `GET /v1/documents/{id}/chunks`, `DELETE /v1/documents/{id}`), siết giới hạn `15 MB / 50 trang / 100.000 ký tự`, giữ `deleted_at IS NULL` mọi đường đọc, và chuẩn hóa `snippet` + `file_name` cho `Citation` của `/v1/answer` và `/v1/agent/chat`.

**Architecture:** Mở rộng theo cấu trúc phân tầng sẵn có của `ai/`: `src/api/` quản lý HTTP DTO, bearer auth, mapping mã lỗi và xóa file upload tạm; `src/ingestion/` siết guardrails dung lượng/trang/ký tự và truyền `processing_generation` + `storage_key`; `src/persistence/` thực hiện conditional write khớp `(id, processing_token, processing_generation, deleted_at IS NULL)` dưới transaction ngắn + chế độ lock `lifecycle` không bị `KB_REINDEX_REQUIRED` chặn xóa/retry; `src/documents/citations.py` + `answering` + `agent` cung cấp `snippet` chuẩn hóa <= 280 ký tự.

**Tech Stack:** Python 3.12, FastAPI, Pydantic v2, `psycopg[binary]` (`pgvector` / Prisma schema `KnowledgeDocument` + `DocumentChunk`), Apache Tika 3.3, `tiktoken`, `pytest`, `ruff`.

**Spec tham chiếu:** [2026-12-16-ai-issue-8-document-lifecycle-design.md](../specs/2026-12-16-ai-issue-8-document-lifecycle-design.md)  
**Nhánh làm việc:** `feat/ws2-document-lifecycle` (từ `staging` `441f401`)

---

### Task 1: Đồng bộ Schema Test (`bootstrap_dev_db.sql`), Domain Errors & Guardrails (`15 MB / 50 trang / 100k ký tự`)

**Files:**
- Modify: `scripts/db/bootstrap_dev_db.sql`
- Modify: `src/persistence/errors.py`
- Modify: `src/ingestion/exceptions.py`
- Modify: `src/ingestion/extraction/file_validator.py`
- Modify: `src/ingestion/config.py`
- Modify: `src/ingestion/pipeline.py`
- Modify: `tests/persistence/test_bootstrap.py`
- Modify: `tests/ingestion/extraction/test_file_validator.py`
- Modify: `tests/ingestion/workflow/test_pipeline.py`

- [ ] **Step 1: Viết các failing tests cho limit 15 MB, 50 trang, 100.000 ký tự và `DocumentDeletedError`**
  - Trong `tests/ingestion/extraction/test_file_validator.py`: test `DEFAULT_MAX_FILE_SIZE_BYTES == 15 * 1024 * 1024`; file 15 MB + 1 byte raise `FileTooLargeError`; `.md`/`.txt` UTF-8 tiếng Việt hợp lệ pass.
  - Trong `tests/ingestion/workflow/test_pipeline.py`:
    - Mock `TikaClient` trả `page_count=51` -> `extract_and_clean` raise `PageLimitExceededError` (là subclass của `FileValidationError`).
    - Mock `TikaClient` hoặc đọc `.txt`/`.md` có `100_001` ký tự -> `extract_and_clean` raise `TextLimitExceededError` (là subclass của `FileValidationError`).
    - Khi lỗi xảy ra trong `ingest_file_to_storage` (lỗi > 50 trang hoặc > 100k chars), verify `storage.mark_document_failed(...)` được gọi.
  - Trong `tests/persistence/test_bootstrap.py`: assert `bootstrap_dev_db.sql` chứa `processing_generation UUID`, `chunk_count INTEGER`, `deleted_at TIMESTAMPTZ`.

- [ ] **Step 2: Chạy pytest targeted xác nhận RED**
  ```powershell
  uv run --locked pytest tests/ingestion/extraction/test_file_validator.py tests/ingestion/workflow/test_pipeline.py tests/persistence/test_bootstrap.py -q --tb=short
  ```

- [ ] **Step 3: Implement schema fixture, exceptions và guardrails**
  - `scripts/db/bootstrap_dev_db.sql`: thêm `processing_generation UUID NULL`, `chunk_count INTEGER NOT NULL DEFAULT 0`, `deleted_at TIMESTAMPTZ(3) NULL` vào `CREATE TABLE IF NOT EXISTS documents`.
  - `src/persistence/errors.py`: thêm `class DocumentDeletedError(StorageError): pass`.
  - `src/ingestion/exceptions.py`: thêm `PageLimitExceededError(FileValidationError)` và `TextLimitExceededError(FileValidationError)`.
  - `src/ingestion/extraction/file_validator.py`: đổi `DEFAULT_MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024`.
  - `src/ingestion/config.py`: khai báo `DEFAULT_MAX_DOCUMENT_PAGES = 50`, `DEFAULT_MAX_EXTRACTED_CHARS = 100_000`, `REINDEX_MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024`.
  - `src/ingestion/pipeline.py` & `src/ingestion/reindex.py`: trong `extract_and_clean(..., max_pages: int | None = DEFAULT_MAX_DOCUMENT_PAGES, max_extracted_chars: int | None = DEFAULT_MAX_EXTRACTED_CHARS)`, kiểm tra giới hạn khi giá trị khác `None`; CLI `reindex_board` truyền `max_pages=None, max_extracted_chars=None, max_file_size_bytes=REINDEX_MAX_FILE_SIZE_BYTES` để không khóa dữ liệu lịch sử cũ.

- [ ] **Step 4: Chạy pytest xác nhận GREEN & commit**
  ```powershell
  uv run --locked ruff check scripts/ src/persistence/errors.py src/ingestion/ tests/
  uv run --locked pytest tests/ingestion/extraction/test_file_validator.py tests/ingestion/workflow/test_pipeline.py tests/persistence/test_bootstrap.py -q --tb=short
  ```
  Commit: `feat(ingestion): align 15MB/50-page/100k-char guardrails and Prisma columns`

---

### Task 2: Chế độ `board_kb_session(..., mode="lifecycle")` & Kiểm chứng `deleted_at IS NULL`

**Files:**
- Modify: `src/persistence/board_index.py`
- Modify: `tests/persistence/test_board_index.py`
- Modify: `tests/retrieval/test_metadata_filtering.py`

- [ ] **Step 1: Viết failing tests cho `mode="lifecycle"`**
  - Trong `tests/persistence/test_board_index.py`:
    - Board có document BGE cũ (`incompatible=True`, `pending=False`): `board_kb_session(board_id, mode="read")` vẫn raise `BoardIndexRebuildRequiredError` (`KB_REINDEX_REQUIRED`), nhưng `board_kb_session(board_id, mode="lifecycle")` **pass bình thường** để cho phép `DELETE` hoặc `Retry` tài liệu.
    - Board đang reindex dở (`pending=True` hoặc không lấy được lock): `board_kb_session(board_id, mode="lifecycle")` vẫn raise `BoardIndexBusyError` (`KB_REINDEXING`).
  - Trong `tests/retrieval/test_metadata_filtering.py`: verify `chunk_reader.py` SQL chứa `d.deleted_at IS NULL` cho cả dense lẫn sparse/lexical paths.

- [ ] **Step 2: Chạy pytest targeted xác nhận RED**
  ```powershell
  uv run --locked pytest tests/persistence/test_board_index.py tests/retrieval/test_metadata_filtering.py -q --tb=short
  ```

- [ ] **Step 3: Cập nhật `board_kb_session` trong `src/persistence/board_index.py`**
  - Mở rộng chữ ký `mode: Literal["read", "reindex", "lifecycle"] = "read"`.
  - Validation `if mode not in {"read", "reindex", "lifecycle"}`.
  - Lease upgrade: chỉ `reindex` đòi exclusive lock (`shared = "_shared" if mode in {"read", "lifecycle"} else ""`).
  - Sau khi acquire lock:
    - Nếu `mode in {"read", "lifecycle"}`: chạy `_READINESS_SQL`, check `if pending: raise BoardIndexBusyError()`.
    - Chỉ `if mode == "read" and incompatible: raise BoardIndexRebuildRequiredError()`.

- [ ] **Step 4: Chạy lại tests & commit**
  ```powershell
  uv run --locked ruff check src/persistence/board_index.py tests/persistence/test_board_index.py
  uv run --locked pytest tests/persistence/test_board_index.py tests/retrieval/test_metadata_filtering.py -q --tb=short
  ```
  Commit: `feat(persistence): support lifecycle lock mode for document retry and delete`

---

### Task 3: Mở rộng `DocumentStorage` cho Vòng đời Đầy đủ (`processing_generation`, `list`, `chunks`, `soft_delete`)

**Files:**
- Modify: `src/persistence/document_storage.py`
- Modify: `src/ingestion/pipeline.py`
- Modify: `tests/persistence/test_storage_unit.py`
- Modify: `tests/persistence/test_storage_integration.py`

- [ ] **Step 1: Viết failing unit tests trong `tests/persistence/test_storage_unit.py`**
  - Test `claim_or_create_document(..., processing_generation=gen_uuid)`:
    - Ghi `processing_generation` vào SQL `INSERT`/`UPDATE`.
    - Nếu row hiện tại có `deleted_at IS NOT NULL` -> raise `DocumentDeletedError`.
    - Nếu `reclaim=False`, đang `PROCESSING`, và `processing_generation` trùng với giá trị DB (hoặc không truyền) -> raise `DocumentProcessingConflictError`.
    - Nếu `reclaim=True` **HOẶC** `processing_generation` khác giá trị hiện tại trong DB -> cập nhật `processing_generation = gen_uuid` và cấp `processing_token` mới.
    - Catch `psycopg.errors.ForeignKeyViolation` trong `claim_or_create_document` -> raise `StorageValidationError("Referenced board or user does not exist")` (tránh trả `503`).
  - Test `save_embedded_document(..., expected_generation=gen_uuid)` & `mark_document_failed(..., expected_generation=gen_uuid)`:
    - Nếu `documents.processing_generation` trong DB đã đổi sang UUID khác -> raise `ProcessingOwnershipLostError` (hoặc return `False` ở `mark_document_failed`) và **không** xóa/ghi `document_chunks`.
    - Nếu `documents.deleted_at IS NOT NULL` -> raise `ProcessingOwnershipLostError` / return `False`.
  - Test `list_documents_by_board(board_id, status=None)`: lọc `deleted_at IS NULL`, trích `metadata.get("error_message")` ra DTO.
  - Test `list_document_chunks(document_id, board_id, limit=..., offset=...)`: trả `(DocumentRecord, total_chunks, chunks)` hoặc `None` nếu sai board / đã xóa / không tồn tại.
  - Test `soft_delete_document(document_id, board_id)`: xóa sạch `document_chunks`, cập nhật `deleted_at = CURRENT_TIMESTAMP`, `processing_token = NULL`, `chunk_count = 0`; trả `chunks_deleted` hoặc `None` nếu missing/wrong board/đã xóa.

- [ ] **Step 2: Chạy pytest targeted xác nhận RED**
  ```powershell
  uv run --locked pytest tests/persistence/test_storage_unit.py -q --tb=short
  ```

- [ ] **Step 3: Implement trong `src/persistence/document_storage.py` & truyền qua `src/ingestion/pipeline.py`**
  - Cập nhật `DocumentRecord` (+ `processing_generation: str | None = None`, `chunk_count: int = 0`, `deleted_at: datetime | None = None`) và dataclass nhẹ `ChunkPreviewRecord`.
  - Cập nhật `claim_or_create_document`, `save_embedded_document`, `mark_document_failed` kiểm tra đầy đủ `deleted_at IS NULL`, `processing_token`, `processing_generation`.
  - Trong `ingest_file_to_storage` (`src/ingestion/pipeline.py`): nhận `storage_key: str | None = None`, `processing_generation: str | uuid.UUID | None = None`; ưu tiên dùng `storage_key` từ Backend nếu có thay vì `local://...`, truyền `processing_generation` vào claim/save/mark_failed.
  - Thêm `list_documents_by_board`, `list_document_chunks`, `soft_delete_document` vào `DocumentStorage`.

- [ ] **Step 4: Chạy tests unit & integration (mock DB) + commit**
  ```powershell
  uv run --locked ruff check src/persistence/document_storage.py src/ingestion/pipeline.py tests/persistence/
  uv run --locked pytest tests/persistence/test_storage_unit.py tests/persistence/test_storage_integration.py -q --tb=short
  ```
  Commit: `feat(persistence): add lifecycle CRUD and generation guard to DocumentStorage`

---

### Task 4: FastAPI Endpoints `/v1/documents` (`POST`, `GET`, `GET /{id}/chunks`, `DELETE /{id}`) & Xóa File Tạm

**Files:**
- Modify: `src/api/config.py`
- Modify: `src/api/schemas.py`
- Modify: `src/api/documents.py`
- Modify: `tests/api/test_documents.py`

- [ ] **Step 1: Viết failing API tests trong `tests/api/test_documents.py`**
  - `POST /v1/documents`:
    - Không truyền `document_id` / `storage_key` (standalone): giữ file ở `AI_UPLOAD_DIRECTORY`, trả 5 field (`document_id`, `status="READY"`, `chunk_count`, `total_tokens`, `processing_generation=None`).
    - Truyền `document_id`, `processing_generation`, `storage_key="boards/b1/doc.pdf"`: trả `201` đủ 5 field, giữ `storage_key` ở DB, và **xóa file tạm `staged` trong `finally`** kể cả khi ingestion lỗi!
    - Guardrails HTTP codes: `>15 MB` -> `413`; PDF/DOCX `>50` trang -> `422`; TXT/MD `>100k` chars -> `422`; `DocumentDeletedError` -> `404`; `BoardMismatchError` -> `404`; `ProcessingOwnershipLostError` -> `409`.
  - `GET /v1/documents?board_id=...`:
    - Bearer auth `401` khi thiếu token; `422` khi thiếu/sai UUID `board_id`; `200` trả `documents` kèm `error_message` cho file `FAILED` và **không** chứa `storage_key`/`processing_token`; vẫn chạy kể cả khi Board có tài liệu BGE cũ.
  - `GET /v1/documents/{document_id}/chunks?board_id=...&limit=2&offset=1`:
    - `200` trả đúng lát cắt `chunks` + `total_chunks`; `404` khi document thuộc Board khác hoặc đã xóa.
  - `DELETE /v1/documents/{document_id}?board_id=...`:
    - `200` `{ document_id, deleted: True, chunks_deleted }`; `404` khi missing/wrong board/đã xóa; `503 KB_REINDEXING` khi đang reindex toàn Board, nhưng **thành công** khi Board có document BGE cũ.

- [ ] **Step 2: Chạy pytest targeted xác nhận RED**
  ```powershell
  uv run --locked pytest tests/api/test_documents.py -q --tb=short
  ```

- [ ] **Step 3: Implement Schemas & Routes trong `src/api/schemas.py` và `src/api/documents.py`**
  - `src/api/schemas.py`:
    - Cập nhật `DocumentUploadResponse` (+ `processing_generation: UUID | None = None`).
    - Thêm `DocumentSummaryResponse`, `DocumentListResponse`, `DocumentChunkPreviewResponse`, `DocumentChunksResponse`, `DocumentDeleteResponse`.
  - `src/api/documents.py`:
    - `_upload_document` nhận thêm optional form fields (`document_id`, `processing_generation`, `storage_key`, `reclaim`); khi `storage_key` được cung cấp thì luôn dọn `staged` trong `finally: staged.unlink(missing_ok=True)`.
    - Map chính xác `PageLimitExceededError` / `TextLimitExceededError` -> `422`, `DocumentDeletedError` / `BoardMismatchError` -> `404`, `ProcessingOwnershipLostError` -> `409`.
    - Gắn `board_kb_session(board_id, mode="lifecycle")` trên `POST` (hoặc khi có `document_id`/`reclaim`) và `DELETE`.
    - Triển khai `list_documents`, `get_document_chunks`, `delete_document` dùng `Depends(require_service_key)`.

- [ ] **Step 4: Chạy lại API tests & commit**
  ```powershell
  uv run --locked ruff check src/api/ tests/api/test_documents.py
  uv run --locked pytest tests/api/test_documents.py tests/api/test_security.py tests/api/test_board_maintenance.py -q --tb=short
  ```
  Commit: `feat(api): add document lifecycle endpoints, generation concurrency, and temp cleanup`

---

### Task 5: Hợp đồng `Citation` + `snippet` + `file_name` cho `/v1/answer` và `/v1/agent/chat`

**Files:**
- Create: `src/documents/citations.py`
- Modify: `src/answering/schemas.py`
- Modify: `src/answering/answer.py`
- Modify: `src/agent/tools.py`
- Modify: `src/agent/retriever.py`
- Modify: `src/agent/runner.py`
- Modify: `src/api/schemas.py`
- Modify: `src/api/answers.py`
- Modify: `src/api/agent.py`
- Modify: `tests/answering/test_answer.py`
- Modify: `tests/agent/test_runner.py`
- Modify: `tests/api/test_answer.py`
- Modify: `tests/api/test_agent.py`

- [ ] **Step 1: Viết failing tests cho `snippet` (~280 chars) & `file_name`**
  - Test `build_citation_snippet`: text ngắn giữ nguyên (sau gộp khoảng trắng), text dài `> 280` ký tự tiếng Việt cắt <= 280 ký tự kết thúc bằng `"..."`.
  - Trong `tests/answering/test_answer.py` & `tests/api/test_answer.py`: `POST /v1/answer` trả mỗi item trong `citations` có `snippet` đúng với nội dung chunk nguồn.
  - Trong `tests/agent/test_runner.py` & `tests/api/test_agent.py`: `AgentCitation` có `file_name` & `snippet` (khi `EvidenceChunk` có `file_name`), và các test cũ dựng `EvidenceChunk` không truyền `file_name` vẫn chạy xanh (`file_name=None`, `snippet` từ `chunk.content`).

- [ ] **Step 2: Chạy pytest targeted xác nhận RED**
  ```powershell
  uv run --locked pytest tests/answering/test_answer.py tests/agent/test_runner.py tests/api/test_answer.py tests/api/test_agent.py -q --tb=short
  ```

- [ ] **Step 3: Implement `build_citation_snippet` và nối qua `answering`, `agent`, `api`**
  - Tạo `src/documents/citations.py` chứa `DEFAULT_CITATION_SNIPPET_MAX_CHARS = 280` và `build_citation_snippet(content: str, max_chars: int = DEFAULT_CITATION_SNIPPET_MAX_CHARS) -> str`.
  - `src/answering/schemas.py` (`Citation`) & `src/api/schemas.py` (`CitationResponse`): thêm `snippet: str = ""` (hoặc bắt buộc `str`), điền ở `src/answering/answer.py` (`_citation_for`) và `src/api/answers.py`.
  - `src/agent/tools.py` (`EvidenceChunk`): thêm `file_name: str | None = None`.
  - `src/agent/retriever.py`: gán `file_name=c.file_name`.
  - `src/agent/runner.py` (`Citation` & `_RequestEvidence.add_documents`): thêm `file_name: str | None = None` và `snippet: str | None = None`; điền `file_name=chunk.file_name`, `snippet=build_citation_snippet(chunk.content)`.
  - `src/api/schemas.py` (`AgentCitation`) & `src/api/agent.py`: forward `file_name` & `snippet`.

- [ ] **Step 4: Chạy toàn bộ test answering/agent/api & commit**
  ```powershell
  uv run --locked ruff check src/documents/citations.py src/answering/ src/agent/ src/api/
  uv run --locked pytest tests/answering/ tests/agent/ tests/api/test_answer.py tests/api/test_agent.py tests/providers/llm/test_service_integration.py -q --tb=short
  ```
  Commit: `feat(citations): add normalized snippet and file_name to RAG and Agent citations`

---

### Task 6: Kiểm thử Prisma DB Thật, Quality Gate Toàn Nhánh & Tài liệu Bàn giao `be#10` / `FE#13`

**Files:**
- Create: `tests/persistence/test_document_lifecycle_prisma.py`
- Create: `docs/handovers/2026-12-16-ai-issue-8-backend.md`
- Create: `docs/evidence/2026-12-16-ai-issue-8/results.md`

- [ ] **Step 1: Viết PostgreSQL 17 + Prisma Schema Integration Test (`@pytest.mark.database`)**
  - Trong `tests/persistence/test_document_lifecycle_prisma.py` (skip nếu `PRISMA_TEST_DATABASE_URL` không bật, tạo isolated User/Workspace/Board + cleanup trong `finally`):
    1. Upload `.md` UTF-8 tiếng Việt qua `/v1/documents` với `document_id`, `processing_generation`, `storage_key` do test tạo trước ở `PENDING` -> verify `201 READY`, `chunk_count > 0`, `storage_key` giữ nguyên.
    2. `GET /v1/documents` thấy đúng doc; `GET /v1/documents/{id}/chunks` phân trang trả đủ chunks.
    3. Gọi `search_documents` và `answer_question` (fake Gemini client) -> có citation kèm `snippet` tiếng Việt chuẩn.
    4. Upload 1 doc giả lập `RETRY` với `processing_generation` mới -> verify `processing_generation` cũ không ghi đè được generation mới.
    5. `DELETE /v1/documents/{id}` -> trả `200`, `chunks_deleted > 0`; `GET /v1/documents` rỗng; `GET /v1/documents/{id}/chunks` trả `404`; `search_documents` & `answer_question` trả rỗng / `refused=True`.

- [ ] **Step 2: Chạy Quality Gate đầy đủ trên `feat/ws2-document-lifecycle`**
  ```powershell
  uv lock --check
  uv run --locked ruff check .
  $pyFiles = git diff --diff-filter=d --name-only origin/staging..HEAD -- '*.py'
  uv run --locked ruff format --check $pyFiles
  git diff --check
  uv run --locked pytest -q --tb=short
  uvx pip-audit --path .venv/Lib/site-packages
  ```
  *(Nếu môi trường có PG17 + Tika local, chạy thêm `tests/persistence/test_document_lifecycle_prisma.py` và `test_integration_tika.py`, ghi rõ kết quả thực trong `results.md`).*

- [ ] **Step 3: Viết tài liệu bàn giao `be#10` + `FE#13` & Evidence rồi commit**
  - `docs/handovers/2026-12-16-ai-issue-8-backend.md`: chốt exact multipart fields (`file`, `board_id`, `uploaded_by`, `document_id`, `processing_generation`, `storage_key`, `reclaim`), error HTTP codes (`404`/`409`/`413`/`415`/`422`/`503`), DTO cho `GET /v1/documents`, `/chunks`, `DELETE`, và `citation.snippet`.
  - Commit: `test(ai): verify Prisma document lifecycle and add be#10 handover evidence`
