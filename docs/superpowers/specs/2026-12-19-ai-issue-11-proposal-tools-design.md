# Thiết kế kỹ thuật `NEXORA-UIT/ai#11` — Sinh bảy loại đề xuất HITL và phân công theo chuyên môn

- **Ngày:** 2026-12-19
- **Nhánh:** `feat/ws4-ai-proposal-tools` (tách từ `staging` tại `a0b69f2`)
- **Issue liên quan:** `NEXORA-UIT/ai#11`, đồng bộ contract với `NEXORA-UIT/be#12` và `NEXORA-UIT/Nexora-FE#16`
- **Căn cứ schema:** `NEXORA-UIT/be` nhánh `staging` (`prisma/schema.prisma`: `AiActionType`, `AiProposal`, `CardPriority`, `BoardMembership`, `User`, `CardDependency`, `Task`)
- **Trạng thái:** Bản nháp chờ người dùng duyệt trước khi viết implementation plan

---

## 1. Mục tiêu và ranh giới

- Cho phép `OWNER` và `PM` yêu cầu AI đề xuất 7 loại thao tác HITL trên Board (không tự ghi database):
  1. `CREATE_CARD`
  2. `CREATE_CARDS_BATCH`
  3. `BREAKDOWN_CARD_TASKS`
  4. `RESCHEDULE_CARD`
  5. `REASSIGN_CARD`
  6. `MOVE_CARD`
  7. `LINK_DEPENDENCIES`
- **Role gating nghiêm ngặt:** Chỉ đăng ký công cụ `propose_board_action` khi `user_role in {"OWNER", "PM"}`. Với `MEMBER` hoặc `user_role=None`, công cụ tuyệt đối không được đăng ký (và bị từ chối với `invalid_tool` nếu có prompt injection).
- **AI stateless:** AI trả về mảng `proposed_actions[]` trên `AgentChatResponse` và SSE `event: done` (`is_persisted: false`). Không sinh UUID giả của database — Backend (`be#12`) chịu trách nhiệm lưu `AiProposal`, cấp `id` thật, kiểm tra transaction, OCC, TTL, idempotency và audit log.
- **Đa lĩnh vực:** Phân công xét theo chuyên môn/kỹ năng thực tế (`SOFTWARE`, `MARKETING`, `BUSINESS`, `BA`, `DESIGN`, ...), không khóa cứng vào phần mềm.

---

## 2. Kiến trúc công cụ & bảo vệ tất định

### 2.1. Một công cụ hợp nhất: `propose_board_action`
- Tham số đầu vào:
  - `actionType`: `Literal["CREATE_CARD", "CREATE_CARDS_BATCH", "BREAKDOWN_CARD_TASKS", "RESCHEDULE_CARD", "REASSIGN_CARD", "MOVE_CARD", "LINK_DEPENDENCIES"]`
  - `summary`: `str` (không rỗng sau `strip()`, tối đa `240` ký tự)
  - `payload`: `dict` (validate chặt theo từng `actionType` bằng helper trong `src/agent/proposal_tools.py`)
- Mỗi lượt chat cho phép tối đa **`5` proposal** (`MAX_PROPOSALS_PER_TURN = 5`), mỗi proposal được gán `clientProposalId` ổn định theo lượt (`prop-1`, `prop-2`, ...).

### 2.2. Cache ngữ cảnh theo request & lấy dữ liệu an toàn
Trong `build_default_tool_registry` (phạm vi 1 request, tuyệt đối không dùng biến global):
- Lưu cache tạm: `board_summary` (chứa `lists` để kiểm tra `listId`/`targetListId`), `cards_by_id` / `cards_list` (chứa card đã truy xuất để check trùng lặp & dựng `targetSnapshotsJson`), và `members` (từ `get_members_workload` để kiểm tra chuyên môn/tải).
- Khi model gọi `propose_board_action`:
  - Nếu cache chưa có dữ liệu cần thiết (`lists`, `cards`, `members`) và provider tương ứng đã cấu hình, handler tự động gọi lazy để lấy dữ liệu thật (tôn trọng `check_board_scope` — sai `board_id` vẫn ném `EvidenceScopeError` để dừng lượt).
  - Nếu provider không khả dụng khi kiểm tra cứng, trả payload lỗi JSON an toàn cho tool thay vì tự duyệt bừa.

---

## 3. JSON Schema 7 `AiActionType` (camelCase khớp Prisma / BE / FE)

Mọi `priority` thuộc `{"LOW", "MEDIUM", "HIGH", "URGENT"}` (khớp `enum CardPriority`). Mọi ngày `startDate`/`dueDate` phải là chuỗi ISO-8601 hợp lệ; nếu có cả hai thì `dueDate >= startDate`. Chuỗi văn bản tự do đi qua `redact_secrets`.

| `actionType` | `payloadJson` (camelCase) | Ghi chú validation & OCC |
| --- | --- | --- |
| `CREATE_CARD` | `{ title, description?, listId?, priority?, startDate?, dueDate?, requiredSpecialty?, requiredSkills?, suggestedAssigneeIds, assignmentWarning?, rationale? }` | Kiểm tra `listId` thuộc Board; chặn trùng lặp (`duplicate_card`); check chuyên môn & `maxActiveCards`. |
| `CREATE_CARDS_BATCH` | `{ items: [{ clientKey, ...CREATE_CARD fields }], skippedDuplicates?: [{ title, matchedCardId, matchedCardTitle }] }` | `items` `1..20`; tự gán `clientKey` ổn định (`item-1`, ...) nếu thiếu để FE chọn duyệt một phần (`selectedItemKeys`); loại item trùng card có sẵn hoặc trùng nhau trong batch. Nếu tất cả đều trùng → từ chối tạo proposal và trả `all_duplicates`. |
| `BREAKDOWN_CARD_TASKS` | `{ cardId, items: [{ clientKey, title, position? }], rationale? }` | `items` `1..20`; `clientKey` ổn định (`task-1`, ...) cho partial approval; `cardId` phải thuộc Board; dựng `targetSnapshotsJson` cho `cardId`. |
| `RESCHEDULE_CARD` | `{ cardId, startDate?, dueDate?, rationale? }` | Phải có ít nhất `startDate` hoặc `dueDate`; nếu có cả hai thì `dueDate >= startDate`; `cardId` thuộc Board; dựng `targetSnapshotsJson`. |
| `REASSIGN_CARD` | `{ cardId, suggestedAssigneeIds, requiredSpecialty?, requiredSkills?, assignmentWarning?, rationale? }` | Check chuyên môn & `maxActiveCards` trên từng assignee; rỗng hợp lệ (gỡ giao / Unassigned kèm lý do); dựng `targetSnapshotsJson`. |
| `MOVE_CARD` | `{ cardId, targetListId, position?, rationale? }` | Cả `cardId` và `targetListId` phải thuộc Board hiện tại; dựng `targetSnapshotsJson`. |
| `LINK_DEPENDENCIES` | `{ cardId, dependsOnCardIds, rationale? }` | `dependsOnCardIds` `1..20`, khử trùng, **chặn self-loop** (`cardId in dependsOnCardIds`); tất cả card ID phải thuộc Board; dựng `targetSnapshotsJson` cho cả `cardId` lẫn mọi `dependsOnCardIds` (Multi-Card OCC). |

### 3.1. `targetSnapshotsJson` (Multi-Card OCC)
Mảng snapshot chỉ dựng từ dữ liệu thật do Backend trả về (không tin giá trị từ LLM):
```json
[
  {
    "cardId": "uuid",
    "cardKey": "NX-12",
    "listId": "uuid",
    "title": "Finalize landing copy",
    "priority": "HIGH",
    "dueDate": "2026-12-28T00:00:00Z",
    "updatedAt": "2026-12-19T05:00:00Z"
  }
]
```
*(Bổ sung các trường tùy chọn `card_key`, `list_id`, `updated_at` vào `CardSummary` và `HttpBoardDataProvider` với default `None` để tương thích ngược.)*

---

## 4. Quy tắc phân công theo chuyên môn & chống quá tải

Bổ sung các trường tùy chọn tương thích ngược trên `MemberWorkloadItem` (`src/agent/board_context_provider.py` và `src/agent/http_board_context_provider.py`):
- `headline: str | None = None`
- `user_skills: tuple[str, ...] = ()`

Quy tắc kiểm tra cứng trong Python (`validate_and_enrich_assignees`):
1. **Nguồn hồ sơ ưu tiên:** Dùng `BoardMembership` (`specialty`, `skills`). Chỉ khi **cả hai** rỗng mới fallback sang `User` (`headline`, `user_skills`).
2. **Kiểm tra thành viên thuộc Board:** Nếu `userId` không nằm trong `members` của Board hiện tại → loại bỏ, ghi `assignmentWarning` (`"Requested assignee is not a member of this Board; left unassigned."`).
3. **Kiểm tra trần tải (`maxActiveCards`):** Mặc định `5` nếu Backend không gửi. Nếu `active_cards >= max_active_cards` → loại bỏ, ghi `assignmentWarning` rõ tải hiện tại (vd. `"An is at max active card capacity (5/5); left unassigned."`).
4. **Kiểm tra phù hợp chuyên môn (đa lĩnh vực):** Khi item có `requiredSpecialty` hoặc `requiredSkills`, chuẩn hóa không phân biệt hoa/thường và so khớp substring/token trên `(effective_specialty, effective_skills)`. Nếu không khớp → loại bỏ, ghi `assignmentWarning` rõ lý do thiếu chuyên môn.
5. **Không tự gán bừa:** Không bao giờ giữ assignee không khớp hoặc quá tải; để `suggestedAssigneeIds: []` kèm `assignmentWarning` để PM/Owner quyết định.

---

## 5. Quy tắc chống tạo trùng card (Duplicate Detection)

Hàm `find_duplicate_card(title, existing_cards)` chuẩn hóa văn bản:
- `casefold()`, bỏ dấu câu/ký tự đặc biệt, gộp khoảng trắng thừa.
- Trùng nếu:
  - Chuỗi chuẩn hóa giống hệt nhau, **hoặc**
  - Độ tương đồng token Jaccard ≥ 0.85 (chỉ áp dụng khi tập token không rỗng).
- Áp dụng cho:
  - `CREATE_CARD`: nếu trùng card hiện có → **từ chối tạo proposal** và trả lỗi JSON an toàn `{"error": "duplicate_card", "matchedCardId": ..., "matchedCardTitle": ...}` để thỏa tiêu chí nghiệm thu *"Lặp yêu cầu tạo từ cùng nội dung không đề xuất tạo lại công việc đã tồn tại"*.
  - `CREATE_CARDS_BATCH`: lọc bỏ các item trùng card hiện có hoặc trùng nhau trong cùng batch, đưa vào `skippedDuplicates[]`. Nếu tất cả item đều bị lọc → trả lỗi JSON `all_duplicates` (không tạo proposal rỗng).

---

## 6. Runtime bounds & định dạng output REST / SSE

### 6.1. `AgentProposedAction` trên REST & SSE
```json
{
  "clientProposalId": "prop-1",
  "actionType": "CREATE_CARD",
  "summary": "Create card for Q4 launch landing copy",
  "payloadJson": { ... },
  "targetSnapshotsJson": []
}
```
- Bổ sung `proposed_actions: list[AgentProposedAction] = Field(default_factory=list)` vào `AgentChatResponse` và `serialize_run_result_payload` (SSE `event: done` vẫn giữ `"is_persisted": false`).
- `proposal_tools` không tạo nhãn trích dẫn ngoặc vuông mới (giữ nguyên `[S#]`, `[C#]`, `[G#]`).

### 6.2. Runtime profile khi bật proposal tools
Chỉ áp khi `user_role in {"OWNER", "PM"}` (và có provider để thực hiện proposal):
- `Limits(max_model_calls=10, max_tool_calls=8, max_seconds=60.0, max_chunks=top_k, max_context_chars=24_000)`
- `LlmBudget(max_seconds=50.0)`
- `thinking_level="low"` (đã kiểm chứng nhanh & ổn định trên `gemini-3.5-flash-lite`)

---

## 7. Chiến lược kiểm thử

1. **Unit tests (`tests/agent/test_proposal_tools.py`):**
   - Valid/invalid payload cho cả **7 `AiActionType`** (bao gồm `priority`, date order, self-loop dependency, empty/oversized batch, `clientKey` ổn định cho partial approval).
   - Duplicate check (exact match, punctuation/case normalization, Jaccard ≥ 0.85, batch dedup, `all_duplicates`).
   - Assignee validation (`BoardMembership` → `User` fallback, thiếu chuyên môn đa lĩnh vực như BA vs Dev / Marketing vs Backend, quá tải `active_cards >= max_active_cards`, assignee ngoài Board → `suggestedAssigneeIds=[]` + `assignmentWarning`).
   - `listId`/`targetListId` ngoài Board và `targetSnapshotsJson` Multi-Card OCC.
   - Ví dụ payload chuẩn dùng được cho Zod validator phía Backend.
2. **Integration/Service/API tests (`tests/agent/test_proposal_integration.py`, `tests/api/test_agent_proposals.py`):**
   - `MEMBER` và `user_role=None` không thấy `propose_board_action`; prompt injection không gọi được tool ngoài quyền.
   - `OWNER`/`PM` nhận `proposed_actions` đầy đủ trên cả `POST /v1/agent/chat` và SSE `POST /v1/agent/chat/stream` (`is_persisted: false`).
   - Lặp yêu cầu tạo cùng nội dung không tạo proposal trùng.
   - Giới hạn tối đa `5` proposals/lượt và bounds `10/8/60s` + `budget_seconds=50.0` + `thinking_level="low"`.
   - `EvidenceScopeError` khi provider trả sai `board_id` vẫn dừng lượt đúng cách.
3. **Live Gemini smoke:**
   - Test thật trên `gemini-3.5-flash-lite` cho kịch bản đa lĩnh vực (`MARKETING`/`BUSINESS`) với `CREATE_CARDS_BATCH` (1 người đúng chuyên môn còn tải, 1 người quá tải → Unassigned + `assignmentWarning`, 1 card trùng bị lọc) và `LINK_DEPENDENCIES`.
   - Ghi rõ phần tích hợp live với Express `be#12` chưa chạy nếu BE chưa triển khai.
