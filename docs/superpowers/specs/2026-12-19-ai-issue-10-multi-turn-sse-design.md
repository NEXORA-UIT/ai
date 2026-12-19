# Thiết kế kỹ thuật `NEXORA-UIT/ai#10` — Hội thoại nhiều lượt, SSE Streaming và công cụ ngữ cảnh Board

- **Ngày:** 2026-12-19
- **Nhánh:** `feat/ws4-ai-chat-stream` (tách từ `staging` tại `60808bf`)
- **Issue liên quan:** `NEXORA-UIT/ai#10`, đồng bộ contract với `NEXORA-UIT/be#12` và `NEXORA-UIT/Nexora-FE#15`
- **Trạng thái:** Bản nháp chờ người dùng duyệt trước khi viết implementation plan

---

## 1. Mục tiêu và ranh giới

- Cho phép người dùng hỏi tiếp nhiều lượt dựa trên `history` do Backend gửi kèm tới cả `POST /v1/agent/chat` và `POST /v1/agent/chat/stream`.
- Bổ sung ngữ cảnh `user_role`, `domain_category` (đa lĩnh vực, không khóa cứng phần mềm) cùng `github_enabled` (đã có từ `ai#9`).
- Bổ sung 2 công cụ đọc ngữ cảnh Board mới: `get_board_quick_notes` và `get_board_members_workload`.
- Cung cấp SSE streaming nội bộ `POST /v1/agent/chat/stream` sử dụng Gemini `generate_content_stream` để giảm TTFT, kiểm soát lỗi giữa stream, hủy request khi client/Backend ngắt kết nối, và giữ nguyên mô hình **AI stateless** (Backend sở hữu DB và phát `event: persisted` sau khi lưu).
- Giữ nguyên Gemini-only (mặc định `gemini-3.5-flash-lite` sau PR `#16`), không fallback provider cũ, và giữ luồng chat lõi hoạt động bình thường khi Board không gắn GitHub connector.

---

## 2. Schema Request / Response và ràng buộc `history`

### 2.1. `AgentHistoryMessage`
```json
{
  "role": "user",
  "content": "Nội dung tin nhắn trước đó"
}
```
- `role`: bắt buộc `Literal["user", "assistant"]` (chặn `system`/`tool` hoặc giá trị khác → `HTTP 422`).
- `content`: chuỗi không rỗng sau `strip()`, tối đa `4,000` ký tự/tin nhắn.
- `history`: `list[AgentHistoryMessage] = Field(default_factory=list)`
  - Tối đa `20` tin nhắn.
  - Tổng độ dài `sum(len(m.content) for m in history)` ≤ `16,000` ký tự.
  - Vi phạm giới hạn/schema → `HTTP 422`.
- **Cô lập phạm vi & chống injection:** `history` chỉ được nạp như tin nhắn hội thoại trước câu hỏi hiện tại (`user`/`assistant`), **không** được ghi đè `system_instruction`, `board_id`, `allowlist`, `user_role`, hay mở rộng công cụ.
- **Trích dẫn giữa các lượt:** Nhãn `[S#]`, `[C#]`, `[G#]` trong lượt trả lời mới luôn được kiểm tra **chỉ** dựa trên bằng chứng truy xuất trong lượt hiện tại. Hướng dẫn hệ thống nhắc model phải gọi tool lấy lại nguồn mới cho mọi phát biểu trích dẫn thay vì tái sử dụng nhãn cũ từ `history`.

### 2.2. Các trường ngữ cảnh mới trên `AgentChatRequest`
Dùng chung cho cả `POST /v1/agent/chat` và `POST /v1/agent/chat/stream`:
- `question: str` (giữ nguyên)
- `board_id: UUID` (giữ nguyên)
- `top_k: int = 5` (giữ nguyên)
- `github_enabled: bool | None = None` (giữ nguyên từ `ai#9`)
- `history: list[AgentHistoryMessage] = Field(default_factory=list)`
- `user_role: Literal["OWNER", "PM", "MEMBER"] | None = None`
- `domain_category: str | None = Field(default=None, max_length=100)` (trim rỗng → `None`, lọc control characters `\x00-\x1f\x7f`)

**Quyền theo `user_role`:**
- Cả `OWNER`, `PM`, và `MEMBER` trong Board đều được **đọc** `search_board_documents`, `get_board_summary`, `search_board_cards`, `get_board_quick_notes`, `get_board_members_workload` (và 3 tool GitHub khi connector active).
- `user_role` được tiêm vào system instruction để Agent điều chỉnh hướng dẫn phù hợp (với `MEMBER`: ghi rõ chỉ đọc, không gợi ý tự thực thi thao tác ghi/duyệt HITL ở `ai#11`).
- `domain_category` (ví dụ `SOFTWARE`, `MARKETING`, `BUSINESS`) được tiêm vào system instruction như ngữ cảnh lĩnh vực dự án, không giới hạn từ vựng vào ngành phần mềm.

---

## 3. Công cụ ngữ cảnh Board mới (`quick_notes` & `members_workload`)

### 3.1. Xác thực và biến môi trường
- Chiều **Backend → AI**: `Authorization: Bearer <AI_SERVICE_API_KEY>` (giữ nguyên).
- Chiều **AI → Backend**: `X-Internal-Service-Key: <INTERNAL_SERVICE_KEY>`, `base_url = BACKEND_INTERNAL_URL`, `follow_redirects=False`, timeout `BACKEND_INTERNAL_TIMEOUT_SECONDS` (mặc định `10.0s`, kiểm tra `math.isfinite` và `> 0`).
- **Điểm cần đồng bộ trên `NEXORA-UIT/be#12`:** Issue `be#12` hiện ghi `AI_SERVICE_API_KEY` và prefix `/internal/boards/:id/...`. Contract chuẩn AI đang dùng là `X-Internal-Service-Key` / `INTERNAL_SERVICE_KEY` và prefix `/api/v1/internal/boards/{board_id}/...` (khớp `HttpBoardDataProvider` và `HttpGitHubDataProvider` của `ai#9`).

### 3.2. Protocol tách riêng để giữ tương thích ngược
Tạo `src/agent/board_context_provider.py` (protocol `BoardContextProvider`) và adapter `src/agent/http_board_context_provider.py` (`HttpBoardContextProvider`) để không phá vỡ các fake/test đang implement `BoardDataProvider` cũ. (Trong `service.py`, tự động resolve khi `BACKEND_INTERNAL_URL` + `INTERNAL_SERVICE_KEY` được cấu hình.)

### 3.3. Endpoint & Tool schemas
1. **`get_board_quick_notes`**
   - Backend endpoint: `GET /api/v1/internal/boards/{board_id}/quick-notes?limit=20&query=...`
   - Tool args: `query` (optional string, max `max_query_chars`), `limit` (optional int `1..50`, mặc định `20`), `additionalProperties: false`.
   - Response DTO:
     ```json
     {
       "board_id": "uuid",
       "items": [
         {
           "id": "note-id",
           "title": "Optional title",
           "content": "Note body",
           "updated_at": "2026-12-19T03:00:00Z",
           "author_name": "Optional display name"
         }
       ],
       "total_count": 1,
       "truncated": false
     }
     ```
   - An toàn: kiểm tra `check_board_scope(data.get("board_id"), board_id)`, bọc untrusted-data framing, gọi `redact_secrets` trên title/content, cắt nội dung từng note và tổng hợp tuân thủ `max_context_chars` trong `runner.py`.

2. **`get_board_members_workload`**
   - Backend endpoint: `GET /api/v1/internal/boards/{board_id}/members-workload`
   - Tool args: `{}` (`additionalProperties: false`).
   - Response DTO:
     ```json
     {
       "board_id": "uuid",
       "members": [
         {
           "user_id": "uuid",
           "display_name": "Nguyen Van A",
           "username": "nva",
           "role": "MEMBER",
           "specialty": "Marketing Lead",
           "skills": ["SEO", "Content Strategy"],
           "active_cards": 3,
           "overdue_cards": 1,
           "max_active_cards": 5
         }
       ]
     }
     ```
   - An toàn: kiểm tra `check_board_scope`, **không** nhận/đưa email, mật khẩu, token hoặc PII nhạy cảm vào prompt model; bọc untrusted-data framing cho trường văn bản tự do (`display_name`, `specialty`, `skills`).

3. **Trích dẫn:** Cả `get_board_quick_notes` và `get_board_members_workload` hoạt động giống `get_board_summary` — tổng hợp bằng ngôn ngữ tự nhiên, **không** phát sinh nhãn ngoặc vuông mới (giữ nguyên bộ nhãn `[S#]`, `[C#]`, `[G#]`).
4. **Xử lý lỗi:** `EvidenceScopeError` luôn được đẩy lên `runner.py` (`evidence_scope_error`) hoặc `HTTP 502` ở API layer (không rơi vào `422`). Các lỗi provider tạm thời (`timeout`, `unavailable`, `404`, `429`) trả payload lỗi JSON an toàn cho tool để Agent xử lý mượt mà không sập cả phiên chat.

---

## 4. Giao thức SSE Streaming (`POST /v1/agent/chat/stream`)

- **Auth:** `Authorization: Bearer <AI_SERVICE_API_KEY>` (giống `/v1/agent/chat`).
- **Headers:** `Content-Type: text/event-stream; charset=utf-8`, `Cache-Control: no-cache`, `X-Accel-Buffering: no`.
- **Lỗi trước khi mở stream:** lỗi auth (`401`/`503`), lỗi validation `history`/`board_id`/`domain_category` (`422`), lỗi `BoardIndexError` (`503`) hoặc `DatabaseConnectionError` (`503`) trả HTTP JSON như `/v1/agent/chat`.
- **Chuỗi sự kiện SSE (`event: <name>\ndata: <json>\n\n`):**
  1. `start`: `{"request_id": "...", "board_id": "..."}`
  2. `tool`: `{"tool": "<tool_name>", "status": "started" | "completed" | "error"}` (không lộ arguments thô hay raw tool output)
  3. `delta`: `{"text": "..."}` (chỉ chunk text không phải thought của lượt trả lời cuối từ Gemini `generate_content_stream`)
  4. `done`:
     ```json
     {
       "request_id": "...",
       "board_id": "...",
       "question": "...",
       "status": "answered",
       "reason_code": "answered",
       "answer": "...",
       "citations": [],
       "referenced_cards": [],
       "github_references": [],
       "is_persisted": false
     }
     ```
     *(`is_persisted: false` nhấn mạnh AI không lưu DB; Backend sẽ phát tiếp `event: persisted` chứa `messageId`/`proposalIds` thật cho FE sau khi ghi PostgreSQL.)*
  5. `error`: `{"request_id": "...", "status": "...", "reason_code": "...", "detail": "..."}` (phát khi lỗi upstream, timeout, hoặc `invalid_citation` sau lượt stream; đóng stream ngay, không bao giờ phát `done` giả).

### 4.1. True streaming + kiểm tra citation cuối lượt
- Lượt trả lời cuối dùng `generate_content_stream` để phát `delta` ngay lập tức (giảm TTFT).
- Khi Gemini trả stream:
  - Bỏ qua các part `thought=True`.
  - Nếu một lượt trả stream chứa `function_call`, giữ lại toàn bộ `provider_items` để tiếp tục vòng lặp tool; nếu model đã phát `delta` text trước `function_call` trong cùng lượt, `answer` chính thức trong `event: done` vẫn chỉ lấy từ `reply.text` của lượt trả lời cuối.
  - Khi kết thúc lượt trả lời cuối, chạy bộ kiểm tra nhãn `[S#]`/`[C#]`/`[G#]` như `runner.py`. Nếu phát hiện nhãn không hợp lệ → không phát `done`, phát `event: error` với `reason_code: "invalid_citation"` và `detail` an toàn (không lộ secret/traceback) để Backend/FE hủy draft và không lưu DB.
- **Lớp an toàn context budget:** Mọi tool text (`quick_notes`, `members_workload`, `github_*`) dùng chung `self._context_chars` / `limits.max_context_chars` (giống bản vá `a0fbb7c`).

### 4.2. Cầu nối Async / Thread và hủy request (Cancellation)
- `RequestLlmSession` hiện chạy `asyncio.run(...)` bên ngoài event loop và `board_kb_session` dùng `ContextVar` lease theo PostgreSQL advisory lock.
- Vì vậy endpoint async `POST /v1/agent/chat/stream` sẽ:
  1. Tạo `cancel_event = threading.Event()` và `asyncio.Queue` gắn với event loop hiện tại.
  2. Chạy `stream_chat_with_agent(...)` trong một worker thread riêng (`asyncio.to_thread` / `anyio`), trong đó `board_kb_session(board_id)` được mở và đóng trọn vẹn trong chính thread đó.
  3. Mỗi sự kiện `start`/`tool`/`delta`/`done`/`error` được đẩy qua `loop.call_soon_threadsafe(queue.put_nowait, ...)`.
  4. Async generator chờ song song event tiếp theo và kiểm tra `await http_request.is_disconnected()`. Khi client/Backend ngắt hoặc nhận `asyncio.CancelledError`/`GeneratorExit`, lập tức gọi `cancel_event.set()`.
  5. Trong `GeminiLlmProvider.generate_stream(...)`, một task/check theo `cancel_event` hủy stream và chạy `finally: await client.aio.aclose(); client.close()`.

---

## 5. Runtime bounds, `thinking_level` và prompt

- Áp profile mở rộng:
  - `Limits(max_model_calls=8, max_tool_calls=6, max_seconds=60.0, max_chunks=top_k, max_context_chars=24_000)`
  - `LlmBudget(max_seconds=45.0)`
  - `thinking_level="low"`
  cho:
  - Toàn bộ `POST /v1/agent/chat/stream`
  - Mọi request `POST /v1/agent/chat` có `history` không rỗng, có `board_context_provider`, hoặc có GitHub tools active.
- Giữ nguyên `/v1/answer` (`30.0s`, `thinking_level="medium"`) và các request `/v1/agent/chat` tối giản cũ (không history, không context tools, không GitHub).
- Bổ sung vào `_INSTRUCTIONS` trong `runner.py`:
  - `"Call at most one tool per turn."` (giảm lỗi `multiple_tool_calls` nếu override sang model như `gemini-4-hydrogen`).
  - Quy tắc sử dụng `history` (không tái sử dụng citation label từ lượt trước; chỉ tin vào tool output hiện tại).
  - Hướng dẫn `user_role` (khi `MEMBER`, chỉ đọc và không đề xuất tự sửa dữ liệu Board) và `domain_category`.

---

## 6. Chiến lược kiểm thử

1. **Unit tests:**
   - Schema validation cho `AgentHistoryMessage`, giới hạn `20` msg / `4,000` chars / `16,000` chars, chặn `system`/`tool` role, sanitize `domain_category`, enum `user_role`.
   - `HttpBoardContextProvider` qua `httpx.MockTransport`: header `X-Internal-Service-Key`, `follow_redirects=False`, timeout validation, `check_board_scope`, error mapping (`401/403/404/429/timeout/5xx`), không rò rỉ PII/secret.
   - `board_context_tools.py`: schema validation, `limit` `1..50`, redaction, untrusted framing, truncation.
   - `GeminiLlmProvider.generate_stream`: fake async stream chunks, lọc `thought=True`, phân biệt text vs `function_call`, cancellation & đóng client trong `finally`.
2. **Runner / Service tests:**
   - Multi-turn `history` giữ cô lập 2 user/Board đồng thời, không cho `history` ghi đè system instruction/scope.
   - Stream có thứ tự `start` → `tool` → `delta` → `done` (`is_persisted=false`).
   - Lỗi giữa stream / `invalid_citation` → phát `event: error`, không phát `done`.
   - Disconnect / `cancel_event` dừng stream và không treo thread.
   - Runtime profile (`8/6/60s`, `24_000`, `45.0s`, `low`) áp đúng điều kiện.
3. **API contract tests (`TestClient`):**
   - `POST /v1/agent/chat` với `history`, `user_role`, `domain_category`.
   - `POST /v1/agent/chat/stream`: headers SSE, parsing đầy đủ 5 event types, `401`/`422`/`502`/`503` trước stream, và `is_persisted: false`.
4. **Live Gemini smoke (sau khi implement):**
   - Test thật với `gemini-3.5-flash-lite` (default hiện hành) qua `generate_content_stream` cho multi-turn + tool call + streaming TTFT.
   - Ghi rõ phần tích hợp live với Express `be#12` chưa chạy nếu phía BE chưa hoàn thành.
