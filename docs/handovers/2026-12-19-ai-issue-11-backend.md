# Bàn giao Contract Backend — `NEXORA-UIT/ai#11` ↔ `NEXORA-UIT/be#12`

- **Nhánh AI:** `feat/ws4-ai-proposal-tools` (base: `staging` tại `a0b69f2`)
- **Ngày:** 2026-12-19
- **Liên quan:** `NEXORA-UIT/ai#11`, `NEXORA-UIT/be#12`, `NEXORA-UIT/Nexora-FE#16`
- **Căn cứ Prisma schema (`be` `staging`):** `AiActionType`, `AiProposal`, `CardPriority`, `BoardMembership`, `User`, `CardDependency`, `Task`

---

## 1. Cập nhật nhỏ cho Internal APIs hiện có (hỗ trợ OCC & Fallback chuyên môn)

1. **`GET /api/v1/internal/boards/{board_id}/cards/search`** — bổ sung 3 trường tùy chọn trên mỗi card (default `null` nếu thiếu) để AI dựng `targetSnapshotsJson`:
   - `card_key?: string` (vd. `"NX-12"`)
   - `list_id?: string` (UUID cột hiện tại)
   - `updated_at?: string` (ISO-8601)
2. **`GET /api/v1/internal/boards/{board_id}/members-workload`** — bổ sung 2 trường tùy chọn trên mỗi member để hỗ trợ fallback `BoardMembership (specialty/skills)` → `User (headline/skills)`:
   - `headline?: string` (từ `User.headline`)
   - `user_skills?: string[]` (từ `User.skills`)
   - *(Vẫn giữ nguyên không gửi `email`/PII.)*

---

## 2. Cấu trúc `proposed_actions[]` trả về từ AI

Có mặt trên cả `POST /v1/agent/chat` (`AgentChatResponse.proposed_actions`, mặc định `[]`) và SSE `event: done` (`is_persisted: false`, không sinh DB `id` giả):

```json
{
  "clientProposalId": "prop-1",
  "actionType": "CREATE_CARD",
  "summary": "Create card for Q4 launch landing copy",
  "payloadJson": { ... },
  "targetSnapshotsJson": [ ... ]
}
```
- Tối đa `5` proposals/lượt.
- Chỉ cấp tool `propose_board_action` khi `user_role` là `"OWNER"` hoặc `"PM"`.

---

## 3. JSON Schema 7 `AiActionType` (camelCase cho Zod Backend & FE)

- `priority`: `"LOW" | "MEDIUM" | "HIGH" | "URGENT"`.
- Ngày `startDate`/`dueDate`: ISO-8601; nếu có cả hai thì `dueDate >= startDate`.
- `CREATE_CARDS_BATCH` & `BREAKDOWN_CARD_TASKS`: tối đa `20` items, mỗi item có `clientKey` ổn định để FE gửi `selectedItemKeys` khi partial approval.

1. **`CREATE_CARD`**
   ```json
   {
     "title": "Write email launch sequence",
     "description": "Draft 3 launch emails",
     "listId": "list-todo",
     "priority": "HIGH",
     "startDate": "2026-12-20",
     "dueDate": "2026-12-29",
     "requiredSpecialty": "Marketing",
     "requiredSkills": ["SEO"],
     "suggestedAssigneeIds": ["u-mkt"],
     "assignmentWarning": null,
     "rationale": "Matches Marketing Lead with 2/5 active cards."
   }
   ```
2. **`CREATE_CARDS_BATCH`**
   ```json
   {
     "items": [
       {
         "clientKey": "item-1",
         "title": "Conduct stakeholder requirements audit",
         "listId": "list-todo",
         "priority": "URGENT",
         "requiredSpecialty": "Business Analyst",
         "requiredSkills": ["SRS"],
         "suggestedAssigneeIds": [],
         "assignmentWarning": "Binh is at max active card capacity (5/5); left unassigned."
       }
     ],
     "skippedDuplicates": [
       {
         "title": "Finalize Q4 landing page copy",
         "matchedCardId": "card-1",
         "matchedCardTitle": "Finalize Q4 landing page copy"
       }
     ]
   }
   ```
3. **`BREAKDOWN_CARD_TASKS`**
   ```json
   {
     "cardId": "card-1",
     "items": [
       { "clientKey": "task-1", "title": "Draft hero copy" },
       { "clientKey": "task-2", "title": "Proofread CTA", "position": 2 }
     ],
     "rationale": "Break down into clear reviewable subtasks."
   }
   ```
4. **`RESCHEDULE_CARD`**
   ```json
   {
     "cardId": "card-1",
     "startDate": "2026-12-21T00:00:00Z",
     "dueDate": "2026-12-30T00:00:00Z",
     "rationale": "Extend deadline after review."
   }
   ```
5. **`REASSIGN_CARD`**
   ```json
   {
     "cardId": "card-2",
     "suggestedAssigneeIds": ["u-ba"],
     "requiredSpecialty": "BA",
     "assignmentWarning": null,
     "rationale": "Reassign to BA specialist."
   }
   ```
6. **`MOVE_CARD`**
   ```json
   {
     "cardId": "card-1",
     "targetListId": "list-done",
     "position": 1,
     "rationale": "Ready to move to Done."
   }
   ```
7. **`LINK_DEPENDENCIES`**
   ```json
   {
     "cardId": "card-1",
     "dependsOnCardIds": ["card-2"],
     "rationale": "Copy finalization depends on SRS review."
   }
   ```

---

## 4. `targetSnapshotsJson` (Multi-Card OCC)

Chỉ dựng từ dữ liệu thật Backend trả về cho các card hiện có bị tác động (`cardId` và mọi `dependsOnCardIds`):

```json
[
  {
    "cardId": "card-1",
    "cardKey": "NX-1",
    "listId": "list-todo",
    "title": "Finalize Q4 landing page copy",
    "priority": "HIGH",
    "dueDate": "2026-12-28T00:00:00Z",
    "updatedAt": "2026-12-19T04:00:00Z"
  }
]
```
Backend kiểm lại OCC, RBAC (`OWNER`/`PM`), TTL, `Idempotency-Key`, `CardDependency` trước khi `DONE`, lưu `decisionResultJson` và bắn `ws` `AI_PROPOSAL_UPDATED`.
