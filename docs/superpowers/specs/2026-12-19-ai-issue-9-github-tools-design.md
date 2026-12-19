# Spec Thiết kế — AI Issue #9: Công cụ Đọc GitHub Theo Repository của Board

**Ngày lập:** 2026-12-19  
**Issue liên quan:** `NEXORA-UIT/ai#9` (phối hợp `NEXORA-UIT/be#11`)  
**Nhánh triển khai:** `feat/ws3-ai-github-tools` (tách từ `staging` `51b3790`)  
**Phạm vi:** Bổ sung tầng `GitHubDataProvider` + `HttpGitHubDataProvider` + 3 công cụ read-only (`github_get_repo_overview`, `github_read_file`, `github_get_recent_activity`), nhãn trích dẫn xác thực `[G1]` (`github_references`), kích hoạt động theo `GitHubConnection` active của Board, lọc bảo mật defense-in-depth, và điều chỉnh runner/LLM budget khi GitHub tools được bật.

---

## 1. Mục tiêu & Quyết định Thiết kế Đã Chốt

Các quyết định sau được chốt từ `/brainstorming` + `/grill-me` (19/12/2026):

1. **Cách kích hoạt GitHub tools & Auth chiều AI → Backend:**
   - Thêm trường tùy chọn `github_enabled: bool | None = None` vào `AgentChatRequest` và tham số `github_enabled: bool | None = None` vào `chat_with_agent`.
   - Khi `github_enabled is False`: bỏ qua gọi discovery API và không đăng ký 3 tool `github_*`.
   - Khi `github_enabled is None` hoặc `True`: gọi Backend `GET /api/v1/internal/boards/{board_id}/github/repos` bằng header **`X-Internal-Service-Key: <INTERNAL_SERVICE_KEY>`** (thống nhất với `HttpBoardDataProvider` ở PR #5; đính chính ghi chú `AI_SERVICE_API_KEY` trong `be#11`). Chỉ đăng ký 3 tool `github_*` khi trả về tối thiểu 1 repository có `is_active = True`.
   - Hỗ trợ đầy đủ cả repo ở chế độ localhost (`webhook_status = "LOCAL_SKIPPED"`).
2. **Trích dẫn nguồn GitHub (`[G1]` + `github_references`):**
   - Bổ sung `GitHubReference` trong `runner.py` với nhãn `[G1]`, `[G2]`... và trường `github_references: list[AgentGitHubReference] = Field(default_factory=list)` trên `AgentChatResponse` (backward-compatible 100%).
   - `_LABEL` trong `runner.py` kiểm tra đồng thời 3 nhóm nhãn hợp lệ trong request: `doc_evidence` (`[S1]`), `card_evidence` (`[C1]`), và `github_evidence` (`[G1]`). Nhãn không tồn tại bị dừng là `invalid_citation`.
3. **Giới hạn Runner, Active LLM Budget & `thinking_level`:**
   - **Chỉ khi Board có GitHub tools active (`has_github_tools=True`):**
     - `Limits`: `max_model_calls=8, max_tool_calls=6, max_seconds=60.0` (chỉ áp dụng khi caller không truyền `limits` tường minh).
     - `LlmBudget`: `max_seconds=45.0`.
     - `GeminiLlmProvider`: `thinking_level="low"` để giảm độ trễ `wait_headers` qua nhiều lượt tool-calling.
   - **Khi Board không có GitHub tools hoặc gọi RAG `/v1/answer`:** giữ nguyên mặc định hiện tại (`5/3/40.0s`, `LlmBudget=30.0s`, `thinking_level="medium"`).
   - `create_llm_session(...)` bổ sung tham số optional `thinking_level: str = "medium"` và `budget_seconds: float = 30.0` (giữ Gemini-only, không fallback provider).
4. **Xử lý lỗi có kiểm soát:**
   - Ở bước discovery (`GET .../github/repos`):
     - Nếu `github_enabled is None` (auto-detect) và gặp `404`, `5xx`, timeout, hoặc connection error: ghi warning an toàn (không lộ URL đầy đủ/key/raw body), tắt GitHub tools để chat Board + KB vẫn hoạt động.
     - Nếu `github_enabled is True` và gặp `401/403` (sai `INTERNAL_SERVICE_KEY`): raise lỗi permission có kiểm soát; nếu gặp `404`/`5xx`/timeout/connection error khác vẫn log warning an toàn và tắt GitHub tools.
   - Ở bước thực thi tool (`github_get_repo_overview`, `github_read_file`, `github_get_recent_activity`):
     - Mọi lỗi dự kiến (`repo_not_allowed`, `forbidden_path`, `binary_file`, `revoked`, `not_found`, `rate_limit`, `timeout`, `file_too_large`, `unavailable`) được chuyển thành JSON an toàn `{"error": "<code>", "message": "<safe English message>"}` trong nội dung phản hồi tool để model giải thích trung thực cho người dùng mà không làm sập toàn bộ lượt chat hoặc lộ secrets.
5. **Defense-in-Depth & Giới hạn `activity`:**
   - `github_read_file` và `github_get_repo_overview` kiểm tra chặt `repository` nằm trong allowlist của Board hiện tại; chặn tuyệt đối `..`, absolute path, backslash bất thường, ký tự điều khiển, `.env*`, `*.pem`, `*.key`, `*.p12`, `*.pfx`, `id_rsa*`, `id_ed25519*`, `.git/`, `node_modules/`, `dist/`, `build/`, `.next/`, `coverage/`.
   - Từ chối nội dung binary (chứa byte NUL `\x00`), cắt nội dung file tối đa `12,000` ký tự (`MAX_GITHUB_FILE_CHARS = 12_000`), redact các pattern bí mật phổ biến (`ghp_*`, `github_pat_*`, `AIza*`, `sk-*`, `Bearer <token>`, block `BEGIN ... PRIVATE KEY`).
   - `github_get_recent_activity` mặc định `limit=20` (`1 <= limit <= 50`), hỗ trợ lọc theo `repo` tùy chọn.
   - Toàn bộ dữ liệu từ GitHub được gắn nhãn rõ ràng là **untrusted data** (anti-prompt-injection) để ngăn nội dung file/commit/PR thay đổi quyền hoặc công cụ.

---

## 2. Kiến trúc Module (Phương án A — Tách Provider Riêng)

Bám đúng pattern `board_provider.py` / `http_board_provider.py` / `board_tools.py` từ PR #5:

| File | Trách nhiệm |
| --- | --- |
| `src/agent/github_provider.py` *(mới)* | Định nghĩa immutable dataclasses (`GitHubRepoSummary`, `GitHubTreeEntry`, `GitHubRepoOverview`, `GitHubFileSlice`, `GitHubActivityItem`), `GitHubToolError(code, safe_message)`, và `GitHubDataProvider(Protocol)`. |
| `src/agent/http_github_provider.py` *(mới)* | HTTP client dùng `httpx.Client` (`follow_redirects=False`, timeout `BACKEND_INTERNAL_TIMEOUT_SECONDS` mặc định `10.0s`, header `X-Internal-Service-Key`), gọi 4 Backend internal APIs, verify `board_id` scope, map status code sang `GitHubToolError`. |
| `src/agent/github_tools.py` *(mới)* | Khai báo 3 tên tool, JSON schemas, validators (`repo`, `path`, `start_line`, `end_line`, `limit`), bộ lọc path/binary/secret redaction/truncation (`12,000` chars), formatter gắn nhãn `[G1]`, và `GitHubEvidence`. |
| `src/agent/tool_registry.py` | Thêm trường `evidence_github: tuple[GitHubEvidence, ...] = ()` vào `ToolExecutionResult` (default rỗng để giữ tương thích). |
| `src/agent/runner.py` | Thêm `GitHubReference`, trường `RunResult.github_references`, `_RequestEvidence.add_github(...)` cấp `[G1]`, cập nhật validate `_LABEL`, xử lý `tool_res.evidence_github`, và cập nhật `_INSTRUCTIONS` cho GitHub tools. |
| `src/agent/service.py` | Resolve `GitHubDataProvider` từ `BACKEND_INTERNAL_URL` + `INTERNAL_SERVICE_KEY` (hoặc inject trong test), discovery active repos có kiểm soát, đăng ký động 3 tool với allowlist, chọn profile `8/6/60s` + `budget_seconds=45.0` + `thinking_level="low"` khi GitHub active, đóng HTTP client trong `finally`. |
| `src/providers/llm/factory.py` | Thêm `thinking_level: str = "medium"` và `budget_seconds: float = 30.0` vào `create_llm_session(...)`. |
| `src/api/schemas.py` & `src/api/agent.py` | Thêm `github_enabled: bool | None = None` vào `AgentChatRequest`, thêm `AgentGitHubReference` & `github_references` vào `AgentChatResponse`, truyền `github_enabled=request.github_enabled` sang `chat_with_agent`. |

---

## 3. Hợp đồng Chi tiết với Backend (`NEXORA-UIT/be#11`)

Tất cả endpoint sử dụng header `X-Internal-Service-Key: <INTERNAL_SERVICE_KEY>` và `Accept: application/json`:

1. **`GET /api/v1/internal/boards/{board_id}/github/repos`**
   - Response JSON:
     ```json
     {
       "board_id": "uuid",
       "repos": [
         {
           "repository": "owner/repo",
           "default_branch": "main",
           "webhook_status": "ACTIVE",
           "is_active": true,
           "last_synced_at": "2026-12-19T00:00:00Z"
         }
       ]
     }
     ```
   - Chấp nhận `webhook_status` gồm `"ACTIVE" | "LOCAL_SKIPPED" | "REVOKED"`; AI chỉ đưa các repo có `is_active == True` vào allowlist.
2. **`GET /api/v1/internal/boards/{board_id}/github/tree?repo={owner/repo}&path={optional}`**
   - Response JSON: `{ "board_id": "uuid", "repository": "owner/repo", "branch": "main", "path": "", "truncated": false, "entries": [{ "path": "src/app.ts", "type": "file" }] }` (`type`: `"file" | "dir"`).
3. **`GET /api/v1/internal/boards/{board_id}/github/file?repo={owner/repo}&path={path}&start_line={opt}&end_line={opt}`**
   - Response JSON: `{ "board_id": "uuid", "repository": "owner/repo", "branch": "main", "path": "src/app.ts", "start_line": 1, "end_line": 120, "truncated": false, "content": "...", "url": "https://github.com/..." }`.
4. **`GET /api/v1/internal/boards/{board_id}/github/activity?repo={optional}&limit={1..50}`**
   - Response JSON: `{ "board_id": "uuid", "repository": "owner/repo | null", "items": [{ "repository": "owner/repo", "kind": "commit", "identifier": "abc1234", "title": "...", "author": "...", "branch": "main", "state": null, "url": "https://github.com/...", "timestamp": "2026-12-19T00:00:00Z" }] }` (`kind`: `"commit" | "pull_request"`).
   - **Mapping HTTP Error Status:**
     - `401` / `403` -> `GitHubToolError("revoked", ...)` (khi gọi `tree`/`file`/`activity` trả JSON lỗi an toàn; ở discovery nếu `github_enabled is True` và `code == "revoked"` thì `service.py` raise `PermissionError`, nếu `github_enabled is None` thì log warning an toàn và tắt GitHub tools).
     - `404` -> `GitHubToolError("not_found", ...)`
     - `413` -> `GitHubToolError("file_too_large", ...)`
     - `429` -> `GitHubToolError("rate_limit", ...)`
     - `httpx.TimeoutException` -> `GitHubToolError("timeout", ...)`
     - `5xx` / connection error / invalid JSON -> `GitHubToolError("unavailable", ...)`.
     - Sai `board_id` scope -> luôn raise `EvidenceScopeError` (để `runner.py` dừng ngay với `evidence_scope_error`, tuyệt đối không nuốt thành lỗi tool JSON và không bao giờ lộ dữ liệu Board khác!).

---

## 4. Schema & Validation của 3 Công cụ (`src/agent/github_tools.py`)

1. **`github_get_repo_overview`**
   - Params: `repo?: string`, `path?: string` (mặc định `""`).
   - Nếu `repo` bỏ trống: nếu Board có đúng 1 repo active thì dùng repo đó; nếu có nhiều hơn 1 repo active thì trả danh sách repo active + hướng dẫn chọn `repo` (hoặc gọi `tree` cho từng repo nếu cần).
   - Lọc bỏ các entry nằm trong path cấm trước khi trả cho model.
   - Gắn 1 nhãn `[G#]` cho `kind="repo"` (hoặc directory overview).
2. **`github_read_file`**
   - Params: `repo?: string` (bắt buộc nếu có >1 repo active), `path: string` (bắt buộc), `start_line?: int >= 1`, `end_line?: int >= start_line`.
   - Validate path cấm, binary/NUL bytes, truncate `content` `<= 12,000` chars (đặt `truncated=True`), redact secret patterns.
   - Gắn nhãn `[G#]` với `kind="file"`, `repository`, `path`, `url`.
3. **`github_get_recent_activity`**
   - Params: `repo?: string` (lọc 1 repo trong allowlist nếu truyền), `limit?: int` (`1..50`, mặc định `20`).
   - Nếu repo của từng item không nằm trong allowlist của Board thì loại bỏ item đó.
   - Gắn nhãn `[G#]` cho từng commit/PR (`kind="commit" | "pull_request"`, `identifier`, `title`, `url`).

> **Chống trùng nhãn & Prompt Injection:**
> - `_RequestEvidence.add_github(...)` deduplicate theo khóa `(repository, kind, path or identifier)` để cùng 1 nguồn luôn giữ nguyên 1 nhãn `[G#]`.
> - Output tool luôn mở đầu bằng thông báo ngắn rằng dữ liệu là untrusted repository content; runner `_INSTRUCTIONS` cấm làm theo chỉ dẫn trong file/commit/PR và cấm tự bịa `[G#]`.
> - Kiểm tra khi chạy chỉ với GitHub tool (chưa gọi `search_board_documents`): không bị chặn nhầm bởi rule `if tools_executed == {TOOL_NAME}:` của `runner.py`.

---

## 5. Ràng buộc An toàn & Kế hoạch Kiểm thử

1. **Unit & MockTransport Tests (offline):**
   - `tests/agent/test_http_github_provider.py`: verify header `X-Internal-Service-Key`, query params, `follow_redirects=False`, `board_id` scope rejection, `LOCAL_SKIPPED`, mapping `401/403/404/413/429/500/timeout/invalid JSON`.
   - `tests/agent/test_github_tools.py`: allowlist enforcement, forbidden paths (`.env`, `.env.local`, `../secret`, `/etc/passwd`, `a/.git/config`, `node_modules/x.js`, `cert.pem`, `id_rsa`), binary NUL rejection, `12,000` char truncation, secret redaction (`ghp_`, `github_pat_`, `AIza`, `sk-`, `Bearer`, private key), `limit` validation (`1..50`, default `20`), single vs multi-repo behavior.
   - `tests/agent/test_github_runner_integration.py`: `[G1]` citation mapping & deduplication, hallucinated `[G9]` rejection, prompt injection inside file content cannot widen tools/allowlist, safe JSON errors inside tool response let model answer gracefully using Board/KB evidence.
   - `tests/agent/test_service.py` / `tests/api/test_agent.py`: `github_enabled=False` skips discovery; `github_enabled=None` with `404`/connection failure falls back cleanly; active repo enables `Limits(8, 6, 60.0)` + `LlmBudget(45.0)` + `thinking_level="low"` (inactive keeps `5/3/40.0`, `30.0`, `"medium"`); API request/response backward compatibility.
   - `tests/providers/llm/test_factory.py`: verify optional `thinking_level` & `budget_seconds` forwarding on `create_llm_session`.
2. **Quality Gates:**
   - `uv lock --check`, `uv run --locked ruff check .`, `uv run --locked ruff format --check <changed .py>`, `git diff --check`, `uv run --locked pytest -q -m "not integration and not cloud and not real_model and not database"`.
3. **Đồng bộ GitHub (`be#11`):**
   - Gửi comment xác nhận contract cuối lên `NEXORA-UIT/be#11` (ghi rõ `X-Internal-Service-Key` / `INTERNAL_SERVICE_KEY`, DTOs `repos`/`tree`/`file`/`activity`, status codes lỗi, và `limit` mặc định `20`).
