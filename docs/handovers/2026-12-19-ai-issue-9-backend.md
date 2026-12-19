# Handover `ai#9` → Backend (`NEXORA-UIT/be#11`)

**Issue:** `NEXORA-UIT/ai#9` — Thêm công cụ đọc GitHub theo repository đã nối với Board  
**Nhánh (`ai`):** `feat/ws3-ai-github-tools` (tách từ `staging` `51b3790`)  
**Header xác thực chiều AI → Backend:** **`X-Internal-Service-Key: <INTERNAL_SERVICE_KEY>`** *(đính chính: không dùng `AI_SERVICE_API_KEY` như ghi chú cũ trong `be#11`; `AI_SERVICE_API_KEY` chỉ dùng chiều Backend → AI).*

---

## 1. Bốn endpoint Backend Internal cần cung cấp (`be#11`)

Tất cả endpoint đều trả JSON và **bắt buộc có `board_id`** (AI xác thực bằng `check_board_scope`, lệch Board sẽ ngắt ngay bằng `EvidenceScopeError`):

1. **`GET /api/v1/internal/boards/{board_id}/github/repos`**
   ```json
   {
     "board_id": "uuid",
     "repos": [
       {
         "repository": "owner/repo",
         "default_branch": "staging",
         "webhook_status": "ACTIVE | LOCAL_SKIPPED | REVOKED",
         "is_active": true,
         "last_synced_at": "2026-12-19T00:00:00Z"
       }
     ]
   }
   ```
   - Chế độ localhost (`webhook_status: "LOCAL_SKIPPED"`) vẫn hoạt động bình thường miễn `is_active: true`.

2. **`GET /api/v1/internal/boards/{board_id}/github/tree?repo={owner/repo}&path={optional}`**
   ```json
   {
     "board_id": "uuid",
     "repository": "owner/repo",
     "branch": "staging",
     "path": "src",
     "truncated": false,
     "entries": [{ "path": "src/app.ts", "type": "file" }]
   }
   ```

3. **`GET /api/v1/internal/boards/{board_id}/github/file?repo={owner/repo}&path={path}&start_line={opt}&end_line={opt}`**
   ```json
   {
     "board_id": "uuid",
     "repository": "owner/repo",
     "branch": "staging",
     "path": "src/app.ts",
     "start_line": 1,
     "end_line": 120,
     "truncated": false,
     "content": "...",
     "url": "https://github.com/owner/repo/blob/staging/src/app.ts"
   }
   ```

4. **`GET /api/v1/internal/boards/{board_id}/github/activity?repo={optional}&limit={1..50}`**
   - Mặc định `limit=20` (`1 <= limit <= 50`). Backend có thể sync tối đa `30 commits + 30 PRs` và cắt trả về theo `limit`.
   ```json
   {
     "board_id": "uuid",
     "repository": "owner/repo | null",
     "items": [
       {
         "repository": "owner/repo",
         "kind": "commit | pull_request",
         "identifier": "abc1234",
         "title": "...",
         "author": "dev",
         "branch": "staging",
         "state": null,
         "url": "https://github.com/...",
         "timestamp": "2026-12-19T00:00:00Z"
       }
     ]
   }
   ```

## 2. Quy ước mã lỗi HTTP Backend trả cho AI

| HTTP Status | Ý nghĩa | Xử lý phía AI (`ai#9`) |
| --- | --- | --- |
| `401` / `403` | Token bị thu hồi hoặc sai `INTERNAL_SERVICE_KEY` | Ở `tree/file/activity`: trả `{"error":"revoked",...}` an toàn cho model; ở discovery khi `github_enabled=true`: API trả `HTTP 502` (`"GitHub integration authentication failed"`); khi `github_enabled=null`: log warning và tắt GitHub tools. |
| `404` | Repo / file / Board không tồn tại | Trả `{"error":"not_found",...}`. |
| `413` | File quá lớn | Trả `{"error":"file_too_large",...}`. |
| `429` | Rate limit GitHub API | Trả `{"error":"rate_limit",...}`. |
| `5xx` / timeout | Dịch vụ lỗi tạm thời | Trả `{"error":"unavailable" | "timeout",...}`. |

## 3. Thay đổi API `POST /v1/agent/chat` (Backend → AI)

- **Request thêm trường optional:** `"github_enabled": true | false | null` (mặc định `null` = tự dò qua `GET .../github/repos`).
- **Response thêm trường:**
  ```json
  "github_references": [
    {
      "label": "[G1]",
      "repository": "owner/repo",
      "kind": "file",
      "identifier": null,
      "path": "src/app.ts",
      "url": "https://github.com/...",
      "title": "src/app.ts"
    }
  ]
  ```
- Khi Board có GitHub active, AI tự áp `Limits(8, 6, 60s, max_context_chars=24000)`, `LlmBudget(45s)`, `thinking_level="low"` — khuyến nghị Backend đặt timeout gọi `/v1/agent/chat` >= **`70s`**.
