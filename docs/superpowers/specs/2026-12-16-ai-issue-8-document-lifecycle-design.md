# Spec Thiết kế — AI Issue #8: Vòng đời Tài liệu, API Knowledge Base & Citation

**Ngày lập:** 2026-12-16  
**Issue liên quan:** `NEXORA-UIT/ai#8` (liên kết `NEXORA-UIT/be#10`, `NEXORA-UIT/Nexora-FE#13`)  
**Nhánh triển khai:** `feat/ws2-document-lifecycle` (từ `staging` `441f401`)  
**Phạm vi:** Mở rộng API và tầng persistence/ingestion/citation trên `NEXORA-UIT/ai` để hoàn thiện vòng đời tài liệu (upload, retry theo `processing_generation`, list, preview chunks, soft-delete + hard purge chunks), siết giới hạn 15 MB / 50 trang / 100.000 ký tự, dọn file tạm sau ingest, và chuẩn hóa trường `snippet` + `file_name` trong `Citation`.

---

## 1. Bối cảnh & Tương thích Schema Prisma (`BE PR #14`)

Schema chuẩn trên `NEXORA-UIT/be` (`staging`, migration `20261212103000_ws0_foundation`) định nghĩa bảng `documents` và `document_chunks` như sau:
- **`documents` (`KnowledgeDocument`):**
  - `id` (`UUID` PK), `board_id` (`UUID` FK `Board`), `uploaded_by` (`UUID` FK `User`), `file_name` (`varchar(255)`), `storage_key` (`varchar(512)`), `mime_type` (`varchar(128)`), `file_size` (`bigint`), `checksum` (`varchar(64)`), `status` (`"DocumentStatus"`: `PENDING | PROCESSING | READY | FAILED`), `processing_token` (`UUID?`), **`processing_generation` (`UUID?`)**, `chunk_count` (`int4`), `deleted_at` (`timestamptz(3)?`), `metadata` (`jsonb`), `created_at` (`timestamptz(3)`), `updated_at` (`timestamptz(3)`).
  - **Lưu ý:** Bảng `documents` **không có cột `error_message` riêng**; thông tin lỗi ingestion được lưu ở `metadata` (`error_stage`, `error_type`, `error_message`, `failed_at`) và được AI Service trích ra trả về field `error_message` trong DTO `GET /v1/documents`.
- **`document_chunks` (`DocumentChunk`):**
  - `id`, `document_id` (FK `documents` `ON DELETE CASCADE`), `chunk_index`, `content`, `page_number`, `start_offset`, `end_offset`, `embedding vector(1024)`, `metadata`, `created_at`.
- **`scripts/db/bootstrap_dev_db.sql`:** Phải cập nhật bổ sung `processing_generation UUID NULL`, `chunk_count INTEGER NOT NULL DEFAULT 0`, `deleted_at TIMESTAMPTZ(3) NULL` để DB test/dev standalone khớp 100% schema Prisma.

---

## 2. Kiến trúc Tiếp cận (Phương án A — Modular Extension)

Giữ ranh giới sạch giữa các tầng trong `ai/`:
1. **HTTP Boundary (`src/api/documents.py`, `src/api/schemas.py`, `src/api/answers.py`, `src/api/agent.py`):** Xác thực bearer key (`AI_SERVICE_API_KEY`), kiểm tra Board lock hợp lệ, map lỗi domain sang HTTP status (`200`/`201`/`404`/`409`/`413`/`415`/`422`/`502`/`503`), ẩn internal fields (`storage_key`, `processing_token`).
2. **Ingestion & Guardrails (`src/ingestion/`):** Áp giới hạn 15 MB / 50 trang / 100.000 ký tự, đọc `.txt`/`.md` UTF-8 trực tiếp, PDF/DOCX qua Apache Tika (`no_ocr`), luôn xóa file tạm staged sau upload/retry.
3. **Persistence (`src/persistence/document_storage.py`, `src/persistence/board_index.py`, `src/persistence/chunk_reader.py`):** Sở hữu toàn bộ SQL giao dịch ngắn khớp `"DocumentStatus"`, kiểm tra `deleted_at IS NULL` và bộ đôi `(processing_token, processing_generation)` trước mọi mutation trạng thái.
4. **Answering & Agent (`src/answering/`, `src/agent/`):** Bổ sung `snippet` (tối đa 280 ký tự) và `file_name` cho citations của cả `/v1/answer` và `/v1/agent/chat`.

---

## 3. Hợp đồng API & Hành vi Nghiệp vụ

### 3.1. `POST /v1/documents` (Upload & Retry Đồng bộ)
- **Auth:** `Authorization: Bearer <AI_SERVICE_API_KEY>` (`require_service_key`).
- **Multipart Form Fields:**
  - `file` *(bắt buộc)*: Binary file (`.pdf`, `.docx`, `.txt`, `.md`, `<= 15 MB`).
  - `board_id` *(UUID, bắt buộc)*.
  - `uploaded_by` *(UUID, bắt buộc)*.
  - `document_id` *(UUID, optional)*: Truyền bởi Backend (`be#10`) khi Backend đã tạo sẵn bản ghi `KnowledgeDocument` (`PENDING`) hoặc khi Retry (`FAILED`).
  - `processing_generation` *(UUID, optional)*: Truyền bởi Backend cho mỗi lần upload/retry mới.
  - `storage_key` *(str `<= 512`, optional)*: Khóa lưu trữ R2/FS do Backend giữ file gốc; nếu truyền, AI bảo toàn `storage_key` này khi ghi DB (không ghi đè bằng path file tạm `local://...`).
  - `reclaim` *(bool, optional, default `false`)*: Cho phép thu hồi quyền xử lý nếu lượt trước bị treo ở `PROCESSING`.
- **Phân nhánh Claim & Ghi DB:**
  - **Standalone mode** (`document_id is None`): AI tự tạo `document_id = uuid4()`.
  - **Backend-owned mode** (`document_id is not None`):
    - Khi claim (`claim_or_create_document` dưới transaction ngắn + `FOR UPDATE`):
      - Nếu dòng đã tồn tại với `deleted_at IS NOT NULL` -> raise `DocumentDeletedError` -> HTTP `404` (`Document not found or has been deleted`).
      - Nếu `board_id` không khớp -> `BoardMismatchError` -> HTTP `409` / `404` (không tiết lộ metadata Board khác; trả `404 Document not found`).
      - Nếu đang `PROCESSING` với **cùng `processing_generation`** (hoặc cả DB và request cùng không có `processing_generation`) và `reclaim=False` -> `DocumentProcessingConflictError` -> HTTP `409`.
      - Backend đặt `processing_generation` hiện hành trên bảng `documents` trước khi gọi AI (cả lúc tạo `PENDING` lẫn lúc retry). Nếu DB đã có `processing_generation` (`existing_generation is not None`) mà request gửi lên lệch (`G1 != G2`) hoặc bỏ trống (`None`) -> từ chối ngay (`ProcessingOwnershipLostError` -> HTTP `409`), không cho ghi đè bất kể `status`/`reclaim`. Luồng standalone chưa từng có `processing_generation` trên DB (`existing_generation is None`) vẫn hoạt động bình thường.
      - Lỗi `ForeignKeyViolation` (`board_id` hoặc `uploaded_by` không tồn tại trong DB) -> map sang `422` (`Referenced board or user not found`), không trả `503`.
      - Cập nhật `status = 'PROCESSING'::"DocumentStatus"`, `processing_token = new_token`, `processing_generation = supplied_generation (hoặc giữ/sinh mới nếu cần)`, `file_name`, `storage_key` (giữ `storage_key` truyền vào nếu có), `mime_type`, `file_size`, `checksum`, `updated_at = CURRENT_TIMESTAMP`.
  - **Conditional Persist (`save_embedded_document` & `mark_document_failed`):**
    - Trước khi thay `document_chunks` và chuyển sang `READY` (hoặc `FAILED`), khóa dòng `FOR UPDATE` và kiểm tra:
      1. `deleted_at IS NULL`
      2. `status == 'PROCESSING'`
      3. `processing_token == token`
      4. Nếu claim có `processing_generation` thì `documents.processing_generation == processing_generation`
    - Nếu bất kỳ điều kiện nào không khớp -> raise `ProcessingOwnershipLostError` (HTTP `409`), tuyệt đối **không** ghi đè retry mới hơn hoặc làm sống lại tài liệu đã xóa.
- **Dọn file tạm:**
  - Mỗi lượt upload/retry có `document_id` hoặc `storage_key` được stage vào thư mục tạm độc lập ngay dưới `AI_UPLOAD_DIRECTORY` (`<doc_id>-<attempt_id>`) trước khi vào PostgreSQL để tránh xung đột `FileExistsError`/`FileNotFoundError` giữa các lượt đồng thời.
  - Khi caller truyền `storage_key` (Backend `be#10` giữ binary gốc trên R2/FS), `upload_document` phải luôn xóa file và thư mục attempt tạm `staged` bằng `rmdir()` nguyên tử (không dùng `shutil.rmtree` để tránh race xóa nhầm lượt upload mới) trong khối `finally` bất kể thành công hay lỗi.
  - Khi không truyền `storage_key` (chế độ Swagger standalone), giữ file ở `AI_UPLOAD_DIRECTORY` (ứng với `local://...`) để CLI `reindex_board` vẫn đọc được file gốc nếu cần.
- **Guardrails Kích thước & Nội dung:**
  - `DEFAULT_MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024` (15 MB) -> vượt mức trả `413 Content Too Large`.
  - Định dạng ngoài `.pdf`, `.docx`, `.txt`, `.md` hoặc sai magic bytes / NUL bytes -> `415 Unsupported Media Type`.
  - PDF/DOCX có `page_count > 50` (từ Tika metadata) -> `PageLimitExceededError` (kế thừa `FileValidationError`) -> `422 Unprocessable Content`.
  - Text sau làm sạch (`cleaned_text`) vượt `100_000` ký tự (`DEFAULT_MAX_EXTRACTED_CHARS = 100_000`) -> `TextLimitExceededError` (kế thừa `FileValidationError`) -> `422 Unprocessable Content`.
  - Khi bất kỳ lỗi extraction/cleaning/embedding nào xảy ra sau bước claim, `pipeline.py` gọi `mark_document_failed(...)` ghi an toàn `status = 'FAILED'` và `metadata.error_message` (nếu row còn thuộc quyền sở hữu của `(token, processing_generation)` và chưa xóa).
  - CLI `reindex_board` truyền `max_pages=None, max_extracted_chars=None` (và `max_file_size_bytes=REINDEX_MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024`) để không chặn tái lập chỉ mục các tài liệu lịch sử đã nằm sẵn trong DB.
- **Response (`201 Created`):**
  `{ document_id, status: "READY", chunk_count, total_tokens, processing_generation }`.

### 3.2. `GET /v1/documents`
- **Query Params:** `board_id` *(UUID, bắt buộc)*, `status` *(DocumentStatus?, optional)*.
- **Board Lock Guard:** Không chạy `KB_REINDEX_REQUIRED` check; chỉ đọc DB các dòng `WHERE board_id = %(board_id)s AND deleted_at IS NULL` (kết hợp lọc `status` nếu có), sắp xếp `ORDER BY created_at DESC, id ASC`.
- **Response (`200 OK`):**
  ```json
  {
    "board_id": "uuid",
    "documents": [
      {
        "document_id": "uuid",
        "board_id": "uuid",
        "uploaded_by": "uuid",
        "file_name": "srs.pdf",
        "mime_type": "application/pdf",
        "file_size": 104857,
        "status": "READY",
        "processing_generation": "uuid-or-null",
        "chunk_count": 12,
        "error_message": null,
        "created_at": "2026-12-16T...",
        "updated_at": "2026-12-16T..."
      }
    ]
  }
  ```
  - Tuyệt đối không trả `storage_key` hoặc `processing_token`.

### 3.3. `GET /v1/documents/{document_id}/chunks`
- **Query Params:** `board_id` *(UUID, bắt buộc)*, `limit` *(int `1..200`, mặc định `50`)*, `offset` *(int `>= 0`, mặc định `0`)*.
- **Behavior:**
  - Tìm document theo `WHERE id = %(doc_id)s AND board_id = %(board_id)s AND deleted_at IS NULL`. Không thấy -> HTTP `404 Document not found`.
  - Đọc `COUNT(*)` tổng số chunk và lấy lát cắt `ORDER BY chunk_index ASC LIMIT %(limit)s OFFSET %(offset)s`.
  - Nếu document đang `PENDING`/`PROCESSING`/`FAILED` và chưa có chunk -> trả `200 OK` với `chunks: []`, `total_chunks: 0`.
  - **Response (`200 OK`):** `{ document_id, board_id, file_name, status, total_chunks, limit, offset, chunks: [{ chunk_id, chunk_index, content, page_number, start_offset, end_offset }] }`.

### 3.4. `DELETE /v1/documents/{document_id}`
- **Query Params:** `board_id` *(UUID, bắt buộc)*.
- **Board Lock Guard:** Chạy dưới `board_kb_session(board_id, mode="lifecycle")` — chỉ chặn `503 KB_REINDEXING` khi đang reindex toàn Board (`pending` marker hoặc exclusive lock), **không** chặn bởi `KB_REINDEX_REQUIRED` để cho phép xóa tài liệu BGE cũ.
- **Transaction ngắn (`soft_delete_document`):**
  - `SELECT id, board_id, deleted_at FROM documents WHERE id = %(doc_id)s FOR UPDATE`.
  - Nếu không tồn tại, lệch `board_id`, hoặc `deleted_at IS NOT NULL` -> HTTP `404 Document not found`.
  - `DELETE FROM document_chunks WHERE document_id = %(doc_id)s` (đếm số dòng đã xóa `chunks_deleted`).
  - `UPDATE documents SET deleted_at = CURRENT_TIMESTAMP, processing_token = NULL, chunk_count = 0, updated_at = CURRENT_TIMESTAMP WHERE id = %(doc_id)s`.
- **Response (`200 OK`):** `{ document_id, deleted: true, chunks_deleted }`.

### 3.5. Khóa Lọc `deleted_at IS NULL` & Lifecycle Lock trên `board_index.py`
- Mở rộng `board_kb_session(board_id, mode: Literal["read", "reindex", "lifecycle"] = "read")`:
  - `mode="lifecycle"`: lấy `pg_try_advisory_lock_shared`, chỉ kiểm tra tồn tại marker `index_migration` đang `pending` (nếu có -> `503 KB_REINDEXING`), **bỏ qua** kiểm tra `incompatible` (`KB_REINDEX_REQUIRED`).
  - `POST /v1/documents` (khi `document_id` được truyền hoặc retry) & `DELETE /v1/documents/{id}` dùng `mode="lifecycle"`.
  - `POST /v1/search`, `POST /v1/answer`, `POST /v1/agent/chat` tiếp tục giữ `mode="read"` chặt chẽ (`503 KB_REINDEXING` / `KB_REINDEX_REQUIRED`).
- Xác nhận bằng query/test mọi đường retrieval (`chunk_reader.py`, `dense.py`, `sparse.py`, `search_documents.py`) đều có `AND d.deleted_at IS NULL`.

---

## 4. Hợp đồng `Citation` + `snippet` + `file_name`

- Thêm helper `build_citation_snippet(content: str, max_chars: int = 280) -> str`:
  - Gộp khoảng trắng (`" ".join(content.split())`).
  - Nếu độ dài `<= max_chars` -> giữ nguyên; nếu dài hơn -> cắt tại `max_chars - 3` (ưu tiên lùi về ranh giới từ gần nhất nếu không quá ngắn), nối `"..."`. Bảo toàn đầy đủ ký tự Unicode tiếng Việt.
- **RAG `/v1/answer`:**
  - `src/answering/schemas.py` (`Citation`) & `src/api/schemas.py` (`CitationResponse`): bổ sung `snippet: str`.
  - `src/answering/answer.py` (`_citation_for`): tạo `snippet` trực tiếp từ `source.content` (không tin tưởng text model trả về).
- **Agent `/v1/agent/chat`:**
  - `src/agent/tools.py` (`EvidenceChunk`): thêm `file_name: str | None = None` (mặc định `None` để giữ tương thích toàn bộ caller/unit test cũ).
  - `src/agent/retriever.py` (`HybridSearchRetriever`): truyền `file_name=c.file_name` từ `SearchChunk`.
  - `src/agent/runner.py` (`VerifiedCitation`) & `src/api/schemas.py` (`AgentCitation`): thêm `file_name: str | None = None` và `snippet: str | None = None`. Khi runner xác thực `[S1]`, điền `file_name=chunk.file_name` và `snippet=build_citation_snippet(chunk.content)`.

---

## 5. Rủi ro & Kế hoạch Kiểm thử

1. **Unit & API tests (`tests/conftest.py` fake lock + mock DB):**
   - `POST /v1/documents`: standalone vs Backend-owned (`document_id`, `processing_generation`, giữ `storage_key`), reclaim=True/False, conflict `processing_generation` cũ không ghi đè được retry mới, xóa document giữa lúc ingest không hồi sinh record, xóa file tạm trong mọi tình huống (kể cả lỗi Tika/Gemini).
   - Guardrails: file `> 15 MB` -> `413`; PDF/DOCX `> 50` trang -> `422` + `FAILED`; TXT/MD `> 100.000` ký tự -> `422` + `FAILED`; tiếng Việt UTF-8 ở `.txt`/`.md`.
   - `GET /v1/documents`, `GET /v1/documents/{id}/chunks` (phân trang `limit`/`offset`, 404 khi sai `board_id` hoặc đã xóa), `DELETE /v1/documents/{id}` (hard-delete chunks + soft-delete document + chạy được dù Board có BGE cũ + `503` khi đang reindex).
   - `Citation.snippet` (`<= 280` chars, Unicode) cho `/v1/answer`, và `file_name` + `snippet` cho `/v1/agent/chat`.
2. **PostgreSQL 17 + Prisma Schema Tests (`@pytest.mark.database` với `PRISMA_TEST_DATABASE_URL`):**
   - Test thật qua schema Prisma (`KnowledgeDocument`, `DocumentChunk`, `Board`/`User` FK): upload -> list -> preview chunks -> answer (`snippet`) -> soft delete -> verify chunks = 0, list rỗng, search/answer trả rỗng (`refused=True`), upload lại / retry `processing_generation`.
3. **Quality Gate bắt buộc:**
   - `uv lock --check`
   - `uv run --locked ruff check .`
   - `uv run --locked ruff format --check <các file Python thay đổi>`
   - `uv run --locked pytest -q --tb=short` (và chạy riêng suite Prisma DB thật + Tika nếu sẵn sàng)
   - `uvx pip-audit --path .venv/Lib/site-packages`
