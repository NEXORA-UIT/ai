# Bàn giao Contract Backend — `NEXORA-UIT/ai#10` ↔ `NEXORA-UIT/be#12`

- **Nhánh AI:** `feat/ws4-ai-chat-stream` (base: `staging` tại `60808bf`)
- **Ngày:** 2026-12-19
- **Liên quan:** `NEXORA-UIT/ai#10`, `NEXORA-UIT/be#12`, `NEXORA-UIT/Nexora-FE#15`

---

## 1. Xác thực & Biến môi trường

| Chiều gọi | Header | Biến môi trường | Ghi chú |
| --- | --- | --- | --- |
| Backend → AI (`/v1/agent/chat`, `/v1/agent/chat/stream`) | `Authorization: Bearer <token>` | `AI_SERVICE_API_KEY` | Giữ nguyên |
| AI → Backend (`/api/v1/internal/boards/{board_id}/...`) | `X-Internal-Service-Key: <token>` | `INTERNAL_SERVICE_KEY` + `BACKEND_INTERNAL_URL` | `be#12` hiện ghi `AI_SERVICE_API_KEY` và thiếu `/api/v1` — cần đồng bộ theo chuẩn `HttpBoardDataProvider` và `ai#9` |

- `follow_redirects=False`, timeout `BACKEND_INTERNAL_TIMEOUT_SECONDS` (mặc định `10.0s`, kiểm tra hữu hạn & `> 0`).

---

## 2. Internal APIs mới AI gọi sang Backend

### 2.1. `GET /api/v1/internal/boards/{board_id}/quick-notes`
- Query: `limit` (`1..50`, default `20`), `query` (optional).
- Response `200`:
  ```json
  {
    "board_id": "uuid",
    "items": [
      {
        "id": "note-id",
        "title": "Optional title",
        "content": "Note body",
        "updated_at": "2026-12-19T04:00:00Z",
        "author_name": "Lan"
      }
    ],
    "total_count": 1,
    "truncated": false
  }
  ```
- Bắt buộc trả `board_id` khớp request để AI kiểm tra `check_board_scope` (`EvidenceScopeError` → `HTTP 502` / dừng lượt).

### 2.2. `GET /api/v1/internal/boards/{board_id}/members-workload`
- Response `200`:
  ```json
  {
    "board_id": "uuid",
    "members": [
      {
        "user_id": "uuid",
        "display_name": "An",
        "username": "an_mkt",
        "role": "MEMBER",
        "specialty": "Marketing Lead",
        "skills": ["SEO", "Content Strategy"],
        "active_cards": 2,
        "overdue_cards": 0,
        "max_active_cards": 5
      }
    ]
  }
  ```
- **Lưu ý bảo mật:** Backend không nên trả `email`/PII/token; AI client cũng chủ động loại bỏ các trường ngoài DTO này.

### 2.3. Ánh xạ mã lỗi HTTP
- `401`/`403` → `unauthorized`
- `404` → `not_found`
- `429` → `rate_limit`
- Timeout → `timeout`
- `5xx` / redirect / invalid JSON → `unavailable`

---

## 3. Request mới tới AI (`/v1/agent/chat` và `/v1/agent/chat/stream`)

```json
{
  "question": "Ai phù hợp nhận task viết nội dung marketing?",
  "board_id": "uuid",
  "top_k": 5,
  "github_enabled": null,
  "history": [
    { "role": "user", "content": "Dự án thuộc lĩnh vực gì?" },
    { "role": "assistant", "content": "Chiến dịch marketing cuối năm." }
  ],
  "user_role": "MEMBER",
  "domain_category": "MARKETING"
}
```
- `history`: tối đa `20` tin nhắn, chỉ `user`/`assistant`, mỗi message ≤ `4,000` chars, tổng ≤ `16,000` chars (`422` nếu vi phạm).
- `user_role`: `"OWNER" | "PM" | "MEMBER" | null`.
- `domain_category`: optional, tối đa `100` chars, không chứa control characters.

---

## 4. Contract SSE của `POST /v1/agent/chat/stream`

- **Headers:** `Content-Type: text/event-stream`, `Cache-Control: no-cache`, `X-Accel-Buffering: no`.
- **Lỗi pre-flight (trước khi mở stream):** `401`/`422`/`502`/`503` trả HTTP JSON như `/v1/agent/chat`.
- **Thứ tự sự kiện SSE:**
  1. `event: start` → `{"request_id": "...", "board_id": "..."}`
  2. `event: tool` → `{"tool": "...", "status": "started" | "completed" | "error"}`
  3. `event: delta` → `{"text": "..."}`
  4. `event: done` → payload đầy đủ tương đương `AgentChatResponse` + `"is_persisted": false`
  5. `event: error` → `{"request_id": "...", "status": "...", "reason_code": "...", "detail": "..."}` (đóng stream ngay, **không** phát `done`; Backend tuyệt đối không lưu draft giả).
- **Persistence:** AI service stateless; Backend sau khi nhận `event: done` lưu PostgreSQL rồi tự phát tiếp `event: persisted` (`messageId`, `proposalIds`) xuống Frontend.
- **Cancellation:** Khi Frontend ngắt SSE, Backend abort request tới AI (`AbortController`); AI lập tức set `cancel_event` để hủy stream Gemini và đóng client.
