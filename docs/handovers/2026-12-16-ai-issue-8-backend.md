# Handover `ai#8` → Backend (`be#10`) & Frontend (`FE#13`)

**Issue:** `NEXORA-UIT/ai#8` — Hoàn thiện vòng đời tài liệu, API Knowledge Base và citation
**Branch (repo `ai`):** `feat/ws2-document-lifecycle` (branched from `staging`)
**Auth:** Tất cả endpoint `/v1/*` đều yêu cầu header `Authorization: Bearer <AI_SERVICE_API_KEY>`.

---

## 1. Contract các endpoint Document Lifecycle (`/v1/documents`)

### 1.1 `POST /v1/documents` (`201 Created`)
Hỗ trợ đồng thời chế độ **Backend-owned** (có `document_id`, `processing_generation`, `storage_key`, `reclaim`) và **Swagger standalone** (bỏ trống `document_id`).

- **Multipart form fields:**
  - `file` (required): PDF, DOCX, TXT, MD.
  - `board_id` (required, UUID): Board sở hữu tài liệu.
  - `uploaded_by` (required, UUID): User upload tài liệu.
  - `document_id` (optional, UUID): UUID do Backend tạo trước trong bảng `documents`.
  - `processing_generation` (optional, UUID): Token thế hệ xử lý do Backend đặt trên dòng `documents` trước khi gọi AI. Khi retry, Backend phải cập nhật `processing_generation` mới vào DB trước rồi mới gửi `POST /v1/documents`; AI kiểm tra dưới `FOR UPDATE` và từ chối `409` nếu DB đã có `processing_generation` mà request gửi lên lệch hoặc bỏ trống `processing_generation` (ngăn request cũ/thiếu generation ghi đè retry mới).
  - `storage_key` (optional, str <= 512): Key object gốc trên R2/FS do Backend giữ. **Quan trọng:** Mỗi lượt Backend-owned/retry dùng thư mục staging độc lập ngay dưới root (`<doc_id>-<attempt_id>`) để không đụng `FileExistsError` hay `FileNotFoundError` giữa các lượt đồng thời, và khi caller truyền `storage_key` (non-empty) AI sẽ tự xóa file và thư mục attempt đó bằng `rmdir()` trong `finally`; khi bỏ trống (Swagger standalone), AI giữ file staged local.
  - `reclaim` (optional, bool = `false`): Cho phép reclaim thủ công một row đang `PROCESSING` khớp cùng `processing_generation`.
- **Guardrails mặc định trên API upload:**
  - Dung lượng file tối đa: `15 MB` (`15 * 1024 * 1024` bytes) → vượt giới hạn trả `413`.
  - Số trang tối đa (PDF/DOCX): `50` trang → vượt giới hạn trả `422`.
  - Độ dài text sau extract/clean tối đa: `100,000` ký tự → vượt giới hạn trả `422`.
  - *(Lưu ý: CLI `reindex_board` cho phép tới `25 MB` và bỏ giới hạn trang/ký tự để reindex được tài liệu cũ).*
- **Response `DocumentUploadResponse` (`201`):**
  ```json
  {
    "document_id": "uuid",
    "status": "READY",
    "chunk_count": 12,
    "total_tokens": 1840,
    "processing_generation": "uuid | null"
  }
  ```
- **Error mapping chính:**
  - `401`: Sai/thiếu service key (`503` nếu server chưa cấu hình `AI_SERVICE_API_KEY`).
  - `404`: `document_id` đã bị soft-delete (`deleted_at IS NOT NULL`) hoặc thuộc board khác (`BoardMismatchError`).
  - `409`: Tài liệu đang `PROCESSING` với cùng `processing_generation` và `reclaim=false`, `processing_generation` gửi lên lệch với DB hiện hành (request cũ đến muộn), hoặc bị supersede trước khi persist (`ProcessingOwnershipLostError`).
  - `413`: Vượt `15 MB`.
  - `415`: Định dạng không hỗ trợ.
  - `422`: File rỗng / lỗi validation / vượt `50` trang / vượt `100,000` ký tự / vi phạm FK (`board_id` hoặc `uploaded_by` không tồn tại).
  - `502`: Lỗi Apache Tika extraction.
  - `503`: PostgreSQL lỗi kết nối hoặc Board đang chạy maintenance `KB_REINDEXING` *(lưu ý: `KB_REINDEX_REQUIRED` vẫn cho phép upload/delete qua `mode="lifecycle"`)*.

### 1.2 `GET /v1/documents` (`200 OK`)
Liệt kê danh sách tài liệu còn hiệu lực (`deleted_at IS NULL`) trong một Board.

- **Query params:**
  - `board_id` (required, UUID)
  - `status` (optional): `PENDING` | `PROCESSING` | `READY` | `FAILED`
- **Response `DocumentListResponse`:**
  ```json
  {
    "board_id": "uuid",
    "documents": [
      {
        "document_id": "uuid",
        "board_id": "uuid",
        "uploaded_by": "uuid",
        "file_name": "spec.pdf",
        "mime_type": "application/pdf",
        "file_size": 20480,
        "status": "READY",
        "processing_generation": "uuid | null",
        "chunk_count": 12,
        "error_message": "string | null",
        "created_at": "2026-12-16T05:00:00Z",
        "updated_at": "2026-12-16T05:05:00Z"
      }
    ]
  }
  ```
  - Đã ẩn các field nội bộ như `storage_key` và `processing_token`.

### 1.3 `GET /v1/documents/{document_id}/chunks` (`200 OK`)
Xem trước danh sách chunks đã index của tài liệu thuộc Board (bỏ qua nếu khác Board hoặc đã soft-delete → `404`).

- **Path param:** `document_id` (UUID)
- **Query params:**
  - `board_id` (required, UUID)
  - `limit` (optional, `1 <= limit <= 200`, default `50`)
  - `offset` (optional, `offset >= 0`, default `0`)
- **Response `DocumentChunksResponse`:**
  ```json
  {
    "document_id": "uuid",
    "board_id": "uuid",
    "file_name": "spec.pdf",
    "status": "READY",
    "total_chunks": 12,
    "limit": 50,
    "offset": 0,
    "chunks": [
      {
        "chunk_id": "uuid",
        "chunk_index": 0,
        "content": "...",
        "page_number": 1,
        "start_offset": 0,
        "end_offset": 420
      }
    ]
  }
  ```

### 1.4 `DELETE /v1/documents/{document_id}` (`200 OK`)
Hard-delete toàn bộ vector/text trong `document_chunks` và soft-delete dòng trong `documents` (`deleted_at = CURRENT_TIMESTAMP`), chặn nếu Board đang `KB_REINDEXING` (`503`).

- **Path param:** `document_id` (UUID)
- **Query param:** `board_id` (required, UUID)
- **Response `DocumentDeleteResponse`:**
  ```json
  {
    "document_id": "uuid",
    "deleted": true,
    "chunks_deleted": 12
  }
  ```
  - Trả `404` nếu không tồn tại, thuộc board khác, hoặc đã soft-delete trước đó.

---

## 2. Citation Enhancements (`/v1/answer` & `/v1/agent/chat`)

### 2.1 `POST /v1/answer` → `CitationResponse`
Bổ sung field `snippet`:
```json
{
  "chunk_id": "uuid",
  "document_id": "uuid",
  "file_name": "guide.pdf",
  "page_number": 3,
  "start_offset": 120,
  "end_offset": 560,
  "snippet": "Đoạn trích đã gộp whitespace, dài tối đa 280 ký tự..."
}
```

### 2.2 `POST /v1/agent/chat` → `AgentCitation`
Bổ sung `file_name` và `snippet`:
```json
{
  "label": "[S1]",
  "document_id": "uuid",
  "chunk_id": "uuid",
  "page_number": 4,
  "file_name": "vacation_policy.pdf",
  "snippet": "Employees get 15 days of annual leave."
}
```

---

## 3. Lưu ý tích hợp cho Backend (`be#10`) & Frontend (`FE#13`)

1. **Backend (`be#10`):**
   - Dùng `POST /v1/documents` kèm `document_id`, `processing_generation`, `storage_key` khi proxy upload hoặc retry để AI tự dọn file tạm local và chống race-condition ghi đè.
   - Khi user xóa tài liệu trên Backend, gọi `DELETE /v1/documents/{document_id}?board_id=...` trước khi hoặc song song với dọn object R2/FS (nếu R2 xóa sau vẫn an toàn vì search/list/chunks đã lọc `deleted_at IS NULL` và purged chunks).
   - Bảo đảm Prisma DB đã chạy migration chứa `processing_generation`, `chunk_count`, `deleted_at` trên bảng `documents` trước khi bật AI service.
2. **Frontend (`FE#13`):**
   - KB Drawer có thể dùng `GET /v1/documents` (qua Backend proxy) để hiển thị status (`PROCESSING`/`READY`/`FAILED`), `chunk_count`, `error_message` và preview modal via `GET /v1/documents/{id}/chunks`.
   - Nút Delete hiển thị confirm và gọi DELETE qua Backend.
   - Card citation trong Q&A và AI Assistant Chat render thêm `file_name` + `page_number` + `snippet`.
