# Multi-turn, SSE Streaming, and Board Context Tools (`NEXORA-UIT/ai#10`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add multi-turn `history`, `user_role`/`domain_category` context, `get_board_quick_notes` + `get_board_members_workload` tools, and cancellable true-streaming SSE endpoint `POST /v1/agent/chat/stream` to `NEXORA-UIT/ai`.

**Architecture:** Extend `AgentChatRequest` backward-compatibly with bounded `history`, `user_role`, and `domain_category`. Keep `BoardDataProvider` intact by adding a separate `BoardContextProvider` / `HttpBoardContextProvider` (using `X-Internal-Service-Key` / `INTERNAL_SERVICE_KEY`). Add `generate_stream` to `GeminiLlmProvider` + `complete_stream` to `RequestLlmSession` and run `stream_chat_with_agent` inside a worker thread bridged to FastAPI's async SSE generator via `asyncio.Queue` and `threading.Event` so `board_kb_session` and `asyncio.run(...)` stay cleanly scoped.

**Tech Stack:** Python 3.12, FastAPI, Pydantic v2, `google-genai` 2.34.0 (`generate_content_stream`), `httpx`, `pytest`, `ruff`, `uv`.

**Spec:** `docs/superpowers/specs/2026-12-19-ai-issue-10-multi-turn-sse-design.md`

## Global Constraints

- Gemini-only (default `gemini-3.5-flash-lite` via `GEMINI_CHAT_MODEL`); no fallback to Groq/DeepSeek.
- AI → Backend uses `X-Internal-Service-Key: <INTERNAL_SERVICE_KEY>`, `BACKEND_INTERNAL_URL`, `follow_redirects=False`, timeout `BACKEND_INTERNAL_TIMEOUT_SECONDS` (default `10.0`, finite and `> 0`).
- Backend → AI uses `Authorization: Bearer <AI_SERVICE_API_KEY>`.
- `history`: `role` ∈ `{"user", "assistant"}` only, max `20` messages, max `4,000` chars/message, max `16,000` total chars; violations return `HTTP 422`.
- `domain_category`: optional, max `100` chars, control chars rejected/trimmed; `user_role`: `Literal["OWNER", "PM", "MEMBER"] | None = None`.
- Active profile (`Limits(8, 6, 60.0s, max_context_chars=24_000)`, `LlmBudget(45.0)`, `thinking_level="low"`) for `/v1/agent/chat/stream` and `/v1/agent/chat` when `history` / context tools / GitHub tools are active; `/v1/answer` stays `30.0s` / `medium`.
- SSE events: `start`, `tool`, `delta`, `done` (`is_persisted: false`), `error` (safe `detail`, no fake `done`).
- Product code, API messages, and error strings in English; specs/plans/handovers/PR comments in Vietnamese.

## Review Focus

- **Empty/whitespace or `system`-role `history` entry:** Rejected with `HTTP 422` before opening SSE stream or calling LLM.
- **Prior `[S1]`/`[C1]`/`[G1]` label echoed from `history` without re-retrieval:** Caught by current-turn citation validator (`invalid_citation` / SSE `event: error`, never `event: done`).
- **Stream containing `function_call` after partial text chunk or mid-stream `APIError`:** Tool call still executes cleanly; mid-stream failure emits `event: error` and closes `client.aio` in `finally` without emitting `done`.
- **Client disconnects during slow Gemini stream:** `cancel_event.set()` cancels the Gemini stream task and exits the worker thread cleanly with `board_kb_session` released.
- **Backend `/quick-notes` or `/members-workload` returning wrong `board_id` or PII/secrets:** Wrong `board_id` raises `EvidenceScopeError` (mapped to `HTTP 502` or runner `evidence_scope_error`); `email`/secret fields are excluded or redacted before reaching the model.

---

### Task 1: Request Schemas & `BoardContextProvider` HTTP Client

**Files:**
- Modify: `src/api/schemas.py`
- Create: `src/agent/board_context_provider.py`
- Create: `src/agent/http_board_context_provider.py`
- Test: `tests/agent/test_http_board_context_provider.py`
- Test: `tests/api/test_agent_schemas.py`

**Interfaces:**
- Produces:
  - `AgentHistoryMessage` (`role: Literal["user", "assistant"]`, `content: str`)
  - Updated `AgentChatRequest` with `history: list[AgentHistoryMessage] = []`, `user_role: Literal["OWNER", "PM", "MEMBER"] | None = None`, `domain_category: str | None = None`
  - `QuickNoteItem`, `QuickNotesResult`, `MemberWorkloadItem`, `MembersWorkloadResult`, `BoardContextToolError`, `BoardContextProvider`
  - `HttpBoardContextProvider(base_url, service_key, timeout_seconds=None, transport=None)` with `get_quick_notes(board_id, *, query=None, limit=20)` and `get_members_workload(board_id)`

- [ ] **Step 1: Write failing schema and provider tests** in `tests/api/test_agent_schemas.py` and `tests/agent/test_http_board_context_provider.py` covering `history` limits (`20` msg / `4,000` chars / `16,000` total / forbidden `system` role), `user_role` enum, `domain_category` sanitization & control-char rejection, `X-Internal-Service-Key` auth, `follow_redirects=False`, finite positive timeout fallback, `check_board_scope` (`EvidenceScopeError`), PII omission (`email` never parsed into `MemberWorkloadItem`), and error mapping (`401/403/404/429/timeout/5xx/redirect/bad-json`).
- [ ] **Step 2: Run tests to verify failure** — `uv run --locked pytest tests/api/test_agent_schemas.py tests/agent/test_http_board_context_provider.py -v` (expected: `FAIL` / missing modules & fields).
- [ ] **Step 3: Implement schemas, protocol, and HTTP adapter** in `src/api/schemas.py`, `src/agent/board_context_provider.py`, `src/agent/http_board_context_provider.py`.
- [ ] **Step 4: Run tests and ruff** — verify all pass and formatted.
- [ ] **Step 5: Commit** — `feat(agent,api): add multi-turn request schemas and BoardContextProvider HTTP client`.

---

### Task 2: Board Context Tool Schemas, Filters, and Formatters

**Files:**
- Create: `src/agent/board_context_tools.py`
- Test: `tests/agent/test_board_context_tools.py`

**Interfaces:**
- Consumes: `src/agent/board_context_provider.py`, `redact_secrets` from `src/agent/github_tools.py`
- Produces:
  - `QUICK_NOTES_TOOL_NAME = "get_board_quick_notes"`
  - `MEMBERS_WORKLOAD_TOOL_NAME = "get_board_members_workload"`
  - `quick_notes_tool_schema(max_query_chars)`, `members_workload_tool_schema()`
  - `validate_quick_notes_args(arguments, *, max_query_chars)`, `validate_members_workload_args(arguments)`
  - `format_quick_notes_result(result)`, `format_members_workload_result(result)`, `format_context_tool_error(error)`

- [ ] **Step 1: Write failing tests** in `tests/agent/test_board_context_tools.py` for arg validation (`limit` `1..50`, default `20`, reject `bool`/`extra` keys), untrusted-data framing, `redact_secrets` on note title/content, per-note truncation, member formatting without PII/emails, and JSON error payloads.
- [ ] **Step 2: Run test to verify failure** — `uv run --locked pytest tests/agent/test_board_context_tools.py -v`.
- [ ] **Step 3: Implement `src/agent/board_context_tools.py`** reusing `redact_secrets` and strict JSON arg validation.
- [ ] **Step 4: Run tests and ruff** — verify pass.
- [ ] **Step 5: Commit** — `feat(agent): add quick-notes and members-workload read-only tools`.

---

### Task 3: Streaming Support in Gemini Provider & LLM Session

**Files:**
- Modify: `src/providers/llm/contracts.py` (optional `generate_stream` notes / keep `AsyncLlmProvider` compatible)
- Modify: `src/providers/gemini/client.py` (add `generate_stream(request, *, timeout_seconds, on_delta=None)`)
- Modify: `src/providers/llm/session.py` (add `complete_stream(request, *, on_delta=None, cancel_event=None)`)
- Modify: `src/providers/llm/adapters.py` (add `SessionModel.complete_stream(...)`)
- Test: `tests/providers/gemini/test_client_stream.py`

**Interfaces:**
- Consumes: `_history`, `types.GenerateContentConfig`, `GeminiAttemptDiagnostics`
- Produces:
  - `GeminiLlmProvider.generate_stream(request, *, timeout_seconds, on_delta=None) -> ModelReply`
  - `RequestLlmSession.complete_stream(request, *, on_delta=None, cancel_event=None) -> ModelReply`
  - `SessionModel.complete_stream(messages, *, tools=None, tool=None, on_delta=None, cancel_event=None) -> ModelReply`

- [ ] **Step 1: Write failing streaming tests** in `tests/providers/gemini/test_client_stream.py` covering multi-chunk text delta order, filtering `thought=True` parts, mixed/tool-call chunks returning `ToolCall` + `provider_items`, `MAX_TOKENS` raising `ModelIncompleteError`, mid-stream `APIError` raising `LlmHttpError` with `client.aio.aclose()` called, and `cancel_event` aborting in-flight stream cleanly.
- [ ] **Step 2: Run test to verify failure** — `uv run --locked pytest tests/providers/gemini/test_client_stream.py -v`.
- [ ] **Step 3: Implement `generate_stream`, `complete_stream`, and `SessionModel.complete_stream`** reusing `_history` and shared config builder; cancel loop checks `cancel_event.is_set()` while awaiting chunks (plus concurrent watcher task waking immediately if blocked waiting for next chunk).
- [ ] **Step 4: Run tests and ruff** — `tests/providers/` must all pass.
- [ ] **Step 5: Commit** — `feat(llm): add cancellable streaming support for Gemini agent turns`.

---

### Task 4: Multi-Turn History, Context Instructions, Tool Wiring & Streaming Runner

**Files:**
- Modify: `src/agent/runner.py`
- Modify: `src/agent/service.py`
- Test: `tests/agent/test_multi_turn_stream.py`

**Interfaces:**
- Consumes: Tasks 1–3
- Produces:
  - `run(..., history=(), user_role=None, domain_category=None, on_event=None, cancel_event=None) -> RunResult`
  - `chat_with_agent(..., history=(), user_role=None, domain_category=None, board_context_provider=None) -> RunResult`
  - `stream_chat_with_agent(..., on_event, cancel_event=None) -> RunResult`

- [ ] **Step 1: Write failing tests** in `tests/agent/test_multi_turn_stream.py` covering:
  - `history` injected between system instruction and current user question (cannot override system/scope).
  - Two concurrent `board_id`s stay isolated.
  - Prior `[S1]` echoed from `history` without current-turn retrieval fails with `invalid_citation` (and emits `event: error`, never `event: done`).
  - `user_role="MEMBER"` and `domain_category="MARKETING"` appear in system instruction; `"Call at most one tool per turn."` present.
  - Ordered `on_event` emissions: `start` → `tool(started/completed)` → `delta` → `done`.
  - Context tool output respects shared `max_context_chars` budget; `EvidenceScopeError` aborts turn with `evidence_scope_error`.
  - `cancel_event` stops runner cleanly with safe status (`cancelled`).
  - Runtime profile applies `8/6/60.0s`, `24_000`, `45.0s`, `low` for stream or multi-turn/context/GitHub requests.
- [ ] **Step 2: Run test to verify failure** — `uv run --locked pytest tests/agent/test_multi_turn_stream.py -v`.
- [ ] **Step 3: Implement minimal extensions** in `src/agent/runner.py` and `src/agent/service.py` (keep all existing callers backward-compatible; emit `tool` events without raw args/outputs; use `complete_stream` only when `on_event` is supplied and model supports it).
- [ ] **Step 4: Run `tests/agent/` and ruff** — verify all pass.
- [ ] **Step 5: Commit** — `feat(agent): support multi-turn history, context tools, and streaming runner`.

---

### Task 5: SSE Endpoint `POST /v1/agent/chat/stream` & `/v1/agent/chat` Wiring

**Files:**
- Modify: `src/api/config.py` (add `AGENT_CHAT_STREAM_ROUTE_PATH = "/agent/chat/stream"`)
- Modify: `src/api/agent.py`
- Test: `tests/api/test_agent_stream.py`

**Interfaces:**
- Consumes: Task 1 (`AgentChatRequest`), Task 4 (`chat_with_agent`, `stream_chat_with_agent`)
- Produces: `POST /v1/agent/chat/stream` (`text/event-stream`) and updated `POST /v1/agent/chat` forwarding `history`, `user_role`, `domain_category`.

- [ ] **Step 1: Write failing API tests** in `tests/api/test_agent_stream.py` covering:
  - `POST /v1/agent/chat` forwards `history`, `user_role`, `domain_category`.
  - `POST /v1/agent/chat/stream` headers (`text/event-stream`, `Cache-Control: no-cache`, `X-Accel-Buffering: no`), full SSE frame order (`start`, `tool`, `delta`, `done` with `is_persisted: false`), `401`/`422`/`502`/`503` pre-stream HTTP errors.
  - Mid-stream error / `invalid_citation` emits `event: error` without `event: done`.
  - Disconnect triggers `cancel_event.set()`.
- [ ] **Step 2: Run test to verify failure** — `uv run --locked pytest tests/api/test_agent_stream.py -v`.
- [ ] **Step 3: Implement `POST /v1/agent/chat/stream`** using worker thread + `asyncio.Queue` + `threading.Event` cancel signal (running `board_kb_session` inside the worker thread so advisory lock lease stays thread-local). Update `POST /v1/agent/chat` to forward new fields.
- [ ] **Step 4: Run full offline suite and ruff** — `uv lock --check`, `uv run --locked ruff check .`, `uv run --locked ruff format --check <changed .py files>`, `uv run --locked pytest -q -m "not integration and not cloud and not real_model and not database"`.
- [ ] **Step 5: Commit** — `feat(api): add SSE /v1/agent/chat/stream endpoint and multi-turn forwarding`.

---

### Task 6: Live Gemini SSE Smoke, Backend Handover & Contract Sync

**Files:**
- Create: `docs/handovers/2026-12-19-ai-issue-10-backend.md`
- Create: `docs/evidence/2026-12-19-ai-issue-10/results.md`

- [ ] **Step 1: Run live Gemini SSE smoke** with default `gemini-3.5-flash-lite` (synthetic `BoardContextProvider` + `history` follow-up + tool call + streaming TTFT measurement).
- [ ] **Step 2: Write handover & evidence docs** covering exact `ai#10` / `be#12` / `Nexora-FE#15` contract, offline gates, and live smoke results (noting `be#12` live integration pending).
- [ ] **Step 3: Sync contract comment on `NEXORA-UIT/be#12`** (`X-Internal-Service-Key`, `/api/v1/internal/boards/{board_id}/quick-notes` & `members-workload`, SSE event names & `is_persisted: false`).
- [ ] **Step 4: Commit** — `docs: add ai#10 Backend handover and verification evidence`.
