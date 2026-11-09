# Multi-Tool Read Operations for Nexora AI Agent Implementation Plan (Refined Final)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Transform the Nexora AI Agent from a document-only RAG system into a multi-tool Project Management Copilot. Phase 1 (Today) implements `get_board_summary` and `search_board_cards` via a Prisma-aligned `PostgresBoardDataProvider` with isolated test fixtures. Phase 2 (Tomorrow) provides the specification for the Express Backend teammate and connects `HttpBoardDataProvider`.

**Architecture:** Introduce `BoardDataProvider` protocol returning typed `BoardSummary` and `CardSearchResult(cards, total_count, has_more)`. The runner and Groq adapter are upgraded to dispatch multiple tools (`tools: Sequence[dict]`), track executed tools so non-document tools can produce answered results, and validate heterogeneous citations (`[S1]` for documents, `[C1]` for cards) without forcing fake chunk conversions.

**Tech Stack:** Python 3.12, FastAPI, Groq Responses API (`openai/gpt-oss-20b`), PostgreSQL (Neon with psycopg3), Pydantic v2, Pytest.

**Spec:** [docs/plans/implementation/2026-11-09-multi-tool-agent-read-operations.md](file:///d:/Document/TÀI%20LIỆU%20ĐỒ%20ÁN%201/Nexora/ai/docs/plans/implementation/2026-11-09-multi-tool-agent-read-operations.md)

## Global Constraints

- Never allow LLM arguments to supply or override `board_id`; all tool executions strictly inject `context.board_id`.
- Read-only operations only: Zero mutation statements on business data.
- Strict Prisma schema compliance: Tables `"Board"`, `"List"`, `"Card"`, `"User"`.
  - `Card` has NO `isCompleted` column; completion is derived strictly from `List.statusGroup = 'DONE'`.
  - Overdue definition: `"Card"."dueDate" < NOW() AND "List"."statusGroup" != 'DONE' AND "Card"."deletedAt" IS NULL AND "Card"."archivedAt" IS NULL AND "List"."archivedAt" IS NULL`.
- Isolated Test Fixtures: Seed scripts and integration tests must use a distinct test Board UUID (`aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa`) and cleanup after themselves, never modifying or conflicting with existing RAG data.
- Backward compatibility: All existing 538 tests must remain 100% green.
- Strict quality gates: Every task must pass `uv run ruff check` and `uv run ruff format --check`.

## Review Focus

1. **Non-document Evidence**: The runner accepts pure board/card facts (summary or card list) as sufficient evidence to answer, without forcing a document retrieval.
2. **Empty Search Semantics**: An empty card search result is an answered negative result ("Không có thẻ phù hợp"), distinct from `insufficient_evidence` (document knowledge gap) and `provider_error`.
3. **Card vs Document Reference Separation**: Cards are referenced via `[C1]`, `[C2]` and returned in `referenced_cards` (`card_id`, `title`); document citations remain in `citations` (`[S1]`, `[S2]`).
4. **Board Scope Enforcement on Card Inspection**: Queries must verify `List.boardId = context.board_id` so an agent in Board A cannot inspect Card IDs belonging to Board B.
5. **Multi-Tool Adapter Contract**: Groq adapter and Model protocol accept `tools: Sequence[dict]` and correctly serialize them to `https://api.groq.com/openai/v1/responses`.

---

## Phased Roadmap

```mermaid
flowchart TD
    subgraph Phase1["Phase 1 (Hôm nay): Board Overview & Card Search (Postgres Provider)"]
        T1["Task 1: Data Models & BoardDataProvider Protocol"]
        T2["Task 2: Groq Adapter & Model Protocol Multi-Tool Support"]
        T3["Task 3: PostgresBoardDataProvider & Isolated Seed Fixture"]
        T4["Task 4: Tool Registry & Phase 1 Tools (Summary + Card Search)"]
        T5["Task 5: Multi-Tool Runner Upgrade (Card References, Empty Results)"]
        T6["Task 6: API Wiring & DTO Updates (/v1/agent/chat)"]
        T7["Task 7: Phase 1 Verification & Live Testing"]
    end

    subgraph Phase2["Phase 2 (Ngày mai): Express Backend API & Deep Tools"]
        P2_B["Backend Teammate Implements /internal/boards/:id/..."]
        P2_T8["Task 8: HttpBoardDataProvider (Swap from Postgres)"]
        P2_T9["Task 9: Card Details & Deadlines Tools"]
        P2_T10["Task 10: End-to-End Regression & Acceptance"]
    end

    Phase1 --> P2_B
    P2_B --> Phase2
```

---

## Backend Responsibilities (Dành cho Bạn phụ trách Express Backend)

Tài liệu này cung cấp chi tiết để bạn gửi cho bạn phụ trách Express Backend triển khai vào ngày mai:

### 1. Xác thực & Phân quyền (Authentication & RBAC)
- **Tái sử dụng `requireBoardAccess`**: Áp dụng service hiện có tại `src/shared/authorization/access.service.ts` để kiểm tra quyền:
  - Cho phép `WorkspaceRole == OWNER` truy cập mà không bắt buộc có `BoardMembership`.
  - Kiểm tra `WorkspaceMembership.endedAt == null` và quyền thành viên hợp lệ trên Board.
- **Xác thực Internal API**: Các route `/internal/...` yêu cầu header `Authorization: Bearer <AI_SERVICE_API_KEY>` và chỉ mở cho mạng nội bộ.

### 2. Quy tắc lọc dữ liệu (Data Hygiene)
- **Lọc lưu trữ (Archive)**: Tự động loại bỏ các bản ghi đã lưu trữ: `archivedAt != null` trên cả `Board`, `List`, và `Card`.
- **Lọc hoàn thành khi tính quá hạn**: Task quá hạn (`overdue`) phải thỏa mãn đồng thời:
  - `dueDate < new Date()`
  - `list.statusGroup != 'DONE'`
  - `deletedAt == null`
- **Giới hạn số lượng & cờ phân trang**: Các endpoint danh sách card mặc định `limit = 20` (tối đa 50) và trả về cờ `has_more: boolean` cùng `total_count: number` để AI không ngộ nhận danh sách giới hạn là toàn bộ Board.
- **Bảo mật**: Tuyệt đối không trả về `passwordHash`, `tokenHash` trong object User/Assignee.

### 3. Đặc tả 4 Endpoint Nội bộ Backend cần cung cấp

#### a. `GET /internal/boards/:boardId/summary`
- **Mục đích**: Trả về thống kê tổng hợp của Board.
- **Response mẫu (JSON)**:
  ```json
  {
    "board_id": "11111111-1111-1111-1111-111111111111",
    "title": "Sprint 3 - Core Features",
    "total_cards": 25,
    "overdue_cards": 3,
    "status_counts": {
      "TODO": 8,
      "IN_PROGRESS": 12,
      "DONE": 5
    },
    "lists": [
      { "id": "list-1", "name": "Backlog", "status_group": "TODO", "card_count": 8 },
      { "id": "list-2", "name": "Developing", "status_group": "IN_PROGRESS", "card_count": 12 },
      { "id": "list-3", "name": "Finished", "status_group": "DONE", "card_count": 5 }
    ]
  }
  ```

#### b. `GET /internal/boards/:boardId/cards`
- **Query params**:
  - `query` (string, optional): Tìm kiếm trong `title` hoặc `description`.
  - `status_group` (enum: `TODO` | `IN_PROGRESS` | `DONE`, optional).
  - `priority` (enum: `LOW` | `MEDIUM` | `HIGH` | `URGENT`, optional).
  - `is_overdue` (boolean, optional).
  - `limit` (int, default 20, max 50).
- **Response mẫu (JSON)**:
  ```json
  {
    "total_count": 2,
    "has_more": false,
    "cards": [
      {
        "id": "card-1",
        "title": "Fix lỗi authentication",
        "priority": "HIGH",
        "status_group": "IN_PROGRESS",
        "list_name": "Developing",
        "due_date": "2026-11-12T10:00:00Z",
        "is_overdue": false
      }
    ]
  }
  ```

#### c. `GET /internal/boards/:boardId/cards/:cardId`
- **Mục đích**: Lấy chi tiết 1 card.
- **Ràng buộc bảo mật bắt buộc**: Endpoint PHẢI kiểm tra `card.list.boardId == :boardId`. Nếu card không thuộc `boardId`, trả về HTTP 404/403 để ngăn chặn việc đoán ID xem trộm card của Board khác.

#### d. `GET /internal/boards/:boardId/deadlines`
- **Query params**: `days` (int, default 7).
- **Mục đích**: Lọc các card chưa hoàn thành (`statusGroup != 'DONE'`) có `dueDate` trong vòng N ngày tới, sắp xếp `dueDate ASC`.

#### e. Client Proxy Route (`POST /api/v1/boards/:boardId/ai/chat`)
- Express mở endpoint cho Frontend gọi vào, xác thực user, gắn `board_id` và forward sang FastAPI `POST /v1/agent/chat`.
- Frontend nhận kết quả chứa `citations` (tài liệu) và `referenced_cards` (cards) để render badge mở modal tương ứng.

---

## Implementation Tasks (Phía AI Service)

### Phase 1: Board Overview & Card Search (Hôm nay - Postgres Provider)

#### Task 1: Data Models & BoardDataProvider Protocol
**Files:**
- Create: `src/agent/models.py`
- Create: `src/agent/board_provider.py`
- Test: `tests/agent/test_board_provider.py`

- [ ] **Step 1: Write failing unit test for Board models and Provider interface**
  - Define test verifying dataclass structures: `BoardSummary`, `CardSummary`, `CardSearchResult(cards, total_count, has_more)`.
  - Define a `FakeBoardDataProvider` conforming to `BoardDataProvider` protocol.
  - Assert that calling `get_board_summary` and `search_board_cards` returns typed dataclasses with pagination.
- [ ] **Step 2: Run test to confirm failure**
  - Run: `uv run pytest tests/agent/test_board_provider.py`
- [ ] **Step 3: Implement models and protocol**
  - In `src/agent/models.py`: define dataclasses for Board summary, Card summary, and `CardSearchResult`.
  - In `src/agent/board_provider.py`: define `BoardDataProvider(Protocol)` with:
    - `get_board_summary(board_id: str) -> BoardSummary`
    - `search_board_cards(board_id: str, *, query: str | None = None, status_group: str | None = None, priority: str | None = None, is_overdue: bool | None = None, limit: int = 20) -> CardSearchResult`
- [ ] **Step 4: Run test to confirm passing**
  - Run: `uv run pytest tests/agent/test_board_provider.py`
- [ ] **Step 5: Verify linting**
  - Run: `uv run ruff check src/agent tests/agent`

---

#### Task 2: Multi-Tool Support in Groq Adapter & Model Protocol
**Files:**
- Modify: `src/agent/groq_model.py`
- Modify: `src/agent/runner.py` (Model protocol signature)
- Test: `tests/agent/test_groq_model.py`

- [ ] **Step 1: Write failing test in `test_groq_model.py` for multiple tools serialization**
  - Verify `GroqResponsesModel.complete` accepts `tools: Sequence[dict[str, object]]`.
  - Verify that when multiple tools are passed, all are forwarded in the JSON body: `tools: [{**t, "type": "function", "strict": False} for t in tools]`.
- [ ] **Step 2: Run test to confirm failure**
  - Run: `uv run pytest tests/agent/test_groq_model.py -k multi_tool`
- [ ] **Step 3: Update `GroqResponsesModel` and `Model` protocol in `runner.py`**
  - Update `Model.complete` protocol: `def complete(self, messages: tuple[Message, ...], *, tools: tuple[dict[str, object], ...]) -> ModelReply`.
  - Update `GroqResponsesModel.complete` signature and implementation to handle `tools: Sequence[dict[str, object]]`.
- [ ] **Step 4: Run test to confirm passing and regression**
  - Run: `uv run pytest tests/agent/test_groq_model.py`
- [ ] **Step 5: Verify linting**
  - Run: `uv run ruff check src/agent tests/agent`

---

#### Task 3: PostgresBoardDataProvider & Isolated Seed Fixture
**Files:**
- Create: `scripts/db/seed_board_tables.py`
- Create: `src/agent/postgres_board_provider.py`
- Test: `tests/agent/test_postgres_board_provider.py`

- [ ] **Step 1: Write database seed script for isolated Neon DB test data**
  - Create tables if not exists matching Prisma: `"Board"`, `"List"`, `"Card"`, `"User"`.
  - Seed sample data for dedicated test Board UUID `aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa` (1 board, 3 lists: `TODO`, `IN_PROGRESS`, `DONE`, 5 cards with different priorities and due dates).
  - Include 1 overdue card (`dueDate` in the past, `statusGroup != 'DONE'`), 1 done card with past `dueDate` (must NOT be counted as overdue), and 1 archived card (must be excluded).
- [ ] **Step 2: Write failing unit/integration tests for PostgresBoardDataProvider**
  - Test SQL aggregation for `get_board_summary`: counts by `TODO`, `IN_PROGRESS`, `DONE`, overdue count.
  - Test `search_board_cards`: keyword matching in title/description, filtering by `priority`, `status_group`, `is_overdue`, returning `CardSearchResult(total_count, has_more)`.
  - Test board isolation: Card belonging to Board B is NEVER returned when searching Board A.
  - Test archive filtering: Cards where `Card.archivedAt IS NOT NULL` or `List.archivedAt IS NOT NULL` are excluded.
- [ ] **Step 3: Implement PostgresBoardDataProvider**
  - Use `psycopg3` parameterized queries.
  - Use exact Prisma PascalCase quoted tables (`"Board"`, `"List"`, `"Card"`) and column names (`"boardId"`, `"listId"`, `"statusGroup"`, `"archivedAt"`, `"deletedAt"`, `"dueDate"`).
- [ ] **Step 4: Run test to confirm passing**
  - Run: `uv run pytest tests/agent/test_postgres_board_provider.py`
- [ ] **Step 5: Verify linting**
  - Run: `uv run ruff check src/agent tests/agent`

---

#### Task 4: Tool Registry & Phase 1 Tools (Summary + Card Search)
**Files:**
- Create: `src/agent/board_tools.py`
- Create: `src/agent/tool_registry.py`
- Test: `tests/agent/test_tool_registry.py`

- [ ] **Step 1: Write failing tests for Tool Schemas and Registry dispatching**
  - Verify JSON schema for `get_board_summary`: requires no arguments.
  - Verify JSON schema for `search_board_cards`: optional arguments `query`, `status_group` (enum), `priority` (enum), `is_overdue` (bool), `limit` (int).
  - Verify registry outputs tool declarations list for Groq Responses API.
  - Verify registry correctly validates and routes tool call execution by `call.name`.
- [ ] **Step 2: Run test to confirm failure**
  - Run: `uv run pytest tests/agent/test_tool_registry.py`
- [ ] **Step 3: Implement Tool Registry and tool definitions**
  - Implement `ToolRegistry` supporting multiple tools.
  - Implement `get_board_summary` handler and `search_board_cards` handler in `src/agent/board_tools.py`.
  - Enforce `context.board_id` injection on every handler execution.
- [ ] **Step 4: Run test to confirm passing**
  - Run: `uv run pytest tests/agent/test_tool_registry.py`
- [ ] **Step 5: Verify linting**
  - Run: `uv run ruff check src/agent tests/agent`

---

#### Task 5: Multi-Tool Bounded Runner Upgrade
**Files:**
- Modify: `src/agent/runner.py`
- Test: `tests/agent/test_multi_tool_runner.py`

- [ ] **Step 1: Write failing tests for expanded runner semantics**
  - Test that a successful `get_board_summary` tool call allows answering WITHOUT document citations.
  - Test that an empty `search_board_cards` returns an answered negative response ("Không tìm thấy thẻ nào phù hợp") rather than `insufficient_evidence`.
  - Test card reference tagging: when LLM refers to cards, card references are parsed and mapped to `referenced_cards` (`[C1]`, `[C2]`).
  - Test multi-turn tool budget: `max_tool_calls = 3`, `max_model_calls = 5`, `max_seconds = 60.0`.
  - Test tool deduping: prevent repeated calls with same `(tool_name, normalized_args)`.
- [ ] **Step 2: Run test to confirm failure**
  - Run: `uv run pytest tests/agent/test_multi_tool_runner.py`
- [ ] **Step 3: Upgrade Runner implementation**
  - Support `ToolRegistry` in `run()`.
  - Track `tools_executed: set[str]`. If board/card tools executed, permit answer without document citations.
  - Record heterogeneous evidence: `evidence_documents` (`[S1]`) and `evidence_cards` (`[C1]`).
  - Validate references: any `[Sn]` must map to genuine document chunks; any `[Cn]` must map to genuine cards returned.
- [ ] **Step 4: Run test to confirm passing**
  - Run: `uv run pytest tests/agent/test_multi_tool_runner.py`
  - Run regression: `uv run pytest tests/agent/test_runner.py tests/agent/test_retriever.py`
- [ ] **Step 5: Verify linting**
  - Run: `uv run ruff check src/agent tests/agent`

---

#### Task 6: API Wiring & DTO Updates (/v1/agent/chat)
**Files:**
- Modify: `src/agent/service.py`
- Modify: `src/api/schemas.py`
- Modify: `src/api/agent.py`
- Test: `tests/api/test_agent.py`

- [ ] **Step 1: Write failing tests for updated API response schema**
  - Verify `AgentChatResponse` contains both `citations: list[AgentCitation]` and `referenced_cards: list[AgentCardReference]`.
  - Test API endpoint handling board summary question.
  - Test API endpoint handling card search question.
- [ ] **Step 2: Run test to confirm failure**
  - Run: `uv run pytest tests/api/test_agent.py`
- [ ] **Step 3: Update schemas and router**
  - In `src/api/schemas.py`: add `AgentCardReference(label: str, card_id: str, title: str)`.
  - In `src/agent/service.py`: initialize default registry containing `search_board_documents`, `get_board_summary`, and `search_board_cards`.
  - In `src/api/agent.py`: map `result.referenced_cards` into response.
- [ ] **Step 4: Run test to confirm passing**
  - Run: `uv run pytest tests/api/test_agent.py`
- [ ] **Step 5: Verify linting**
  - Run: `uv run ruff check src/agent tests/agent`

---

#### Task 7: Phase 1 Verification & Live Testing
**Files:**
- Test: `tests/agent/test_phase1_live_flow.py`

- [ ] **Step 1: Run complete offline test suite**
  - Run: `uv run pytest -m "not integration and not database and not real_model"`
  - Verify 100% pass rate.
- [ ] **Step 2: Run linter and formatting checks**
  - Run: `uv run ruff check src tests scripts`
  - Run: `uv run ruff format --check src tests scripts`
- [ ] **Step 3: Seed Neon DB test board and test live FastAPI server**
  - Run `scripts/db/seed_board_tables.py` to seed isolated test board `aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa`.
  - Start server via `scripts/run_server.py`.
  - Execute test query for Board summary and Card search on Swagger UI / PowerShell.
- [ ] **Step 4: Review changes and summary report**

---

### Phase 2: Express Backend Integration & Deep Tools (Ngày mai)

#### Task 8: HttpBoardDataProvider
**Files:**
- Create: `src/agent/http_board_provider.py`
- Test: `tests/agent/test_http_board_provider.py`

- [ ] Implement `HttpBoardDataProvider` connecting to Express Backend via `EXPRESS_BASE_URL` and `AI_SERVICE_API_KEY`.
- [ ] Verify error handling (401, 404, 403, 500, network timeouts).
- [ ] Swap `PostgresBoardDataProvider` to `HttpBoardDataProvider` in `src/agent/service.py`.

---

#### Task 9: Deep Inspection Tools (`get_card_details` & `get_upcoming_deadlines`)
**Files:**
- Create: `src/agent/card_detail_tools.py`
- Test: `tests/agent/test_phase2_tools.py`

- [ ] Implement `get_card_details` tool with strict Board scope check (`card.board_id == context.board_id`).
- [ ] Implement `get_upcoming_deadlines` tool (N days from now, filtering uncompleted cards).
- [ ] Register both tools in `ToolRegistry`.

---

#### Task 10: Full End-to-End Regression & Documentation
**Files:**
- Test: `tests/agent/test_full_scenarios.py`
- Modify: `docs/tool-calling-v1.md`

- [ ] Multi-tool synergistic test: question requiring cross-referencing document requirements with Kanban cards.
- [ ] Verify 100% test pass rate across the repository.
- [ ] Complete integration guide documentation for the team.
