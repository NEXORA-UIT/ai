# HITL 7-Action Proposal Tools (`NEXORA-UIT/ai#11`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add role-gated `propose_board_action` tool supporting all 7 `AiActionType` values with deterministic specialty/capacity validation, duplicate-card blocking, Multi-Card OCC `targetSnapshotsJson`, and `proposed_actions` on REST and SSE responses.

**Architecture:** Extend `CardSummary` and `MemberWorkloadItem` backward-compatibly with optional snapshot/fallback fields (`card_key`, `list_id`, `updated_at`, `headline`, `user_skills`). Put all 7-action schemas, camelCase validators, duplicate detection, specialty/workload checks, and snapshot builders in `src/agent/proposal_tools.py`. Wire per-request lazy caching + strict `OWNER`/`PM` gating in `src/agent/service.py`, accumulate up to 5 proposals in `src/agent/runner.py`, and serialize `proposed_actions` in `src/api/schemas.py` and `src/api/agent.py`.

**Tech Stack:** Python 3.12, FastAPI, Pydantic v2, `google-genai` 2.34.0 (`gemini-3.5-flash-lite`), `pytest`, `ruff`, `uv`.

**Spec:** `docs/superpowers/specs/2026-12-19-ai-issue-11-proposal-tools-design.md`

## Global Constraints

- Only register `propose_board_action` when `user_role in {"OWNER", "PM"}`; `MEMBER` and `None` never see or execute it.
- Exact 7 `AiActionType` values from BE `prisma/schema.prisma`: `CREATE_CARD`, `CREATE_CARDS_BATCH`, `BREAKDOWN_CARD_TASKS`, `RESCHEDULE_CARD`, `REASSIGN_CARD`, `MOVE_CARD`, `LINK_DEPENDENCIES`.
- Exact `CardPriority` values: `LOW`, `MEDIUM`, `HIGH`, `URGENT`.
- camelCase JSON payloads for Backend Zod / FE compatibility (`actionType`, `summary`, `payloadJson`, `targetSnapshotsJson`, `suggestedAssigneeIds`, `assignmentWarning`, `clientProposalId`, `clientKey`, `skippedDuplicates`).
- Max `5` proposals per turn; batch `items` `1..20`; `dependsOnCardIds` `1..20` with no self-loop.
- Default `maxActiveCards = 5` when omitted by Backend; `BoardMembership (specialty/skills)` takes priority over `User (headline/user_skills)`.
- Duplicate detection: normalized exact match or token Jaccard ≥ `0.85`. `CREATE_CARD` rejects duplicates (`duplicate_card`); `CREATE_CARDS_BATCH` filters duplicates into `skippedDuplicates` (rejects with `all_duplicates` when empty).
- AI remains stateless (`is_persisted: false` in SSE `done`, no fake DB `id`).
- Active proposal profile: `Limits(10, 8, 60.0s, max_context_chars=24_000)`, `LlmBudget(50.0)`, `thinking_level="low"`.
- Fail-closed lazy fetch: if required `lists`, `cards`, or `members` cannot be fetched due to provider failure, return safe tool error JSON `{"error": "context_unavailable", "message": "..."}` rather than proposing blindly. Proposals with empty `suggestedAssigneeIds` are allowed to remain unassigned without fetching `members`.
- Product code, messages, and errors in English; specs/plans/handovers/PR comments in Vietnamese.
- **Status:** Final plan locked via `/grill-me` (2026-12-19) — paused before implementation until user instructs to start.

## Review Focus

- **`user_role=None` or `"MEMBER"` attempting prompt-injected proposal:** Tool is absent from `get_schemas`; runner stops with `invalid_tool` if hallucinated.
- **Multi-domain member with empty `BoardMembership.specialty`/`skills` but populated `User.headline`/`user_skills`:** Fallback profile matches correctly (e.g., Marketing/BA/Business), while overloaded (`active_cards >= max_active_cards`) is always forced unassigned with `assignmentWarning`.
- **Repeated `CREATE_CARD` with punctuation/case variation or partial-duplicate `CREATE_CARDS_BATCH`:** Duplicate rejected (`duplicate_card`) or filtered into `skippedDuplicates`; duplicate items inside the same batch are also deduplicated.
- **`LINK_DEPENDENCIES` self-loop, foreign `cardId`/`listId`, or inverted `startDate > dueDate`:** Rejected with safe structured tool error JSON (`invalid_proposal` / `list_not_in_board` / `card_not_in_board`), never emitting an invalid proposal.
- **Cross-board response during lazy cache fetch inside `propose_board_action`:** `EvidenceScopeError` propagates out of the tool handler to `runner.py` (`evidence_scope_error`) and is never swallowed into JSON.

---

### Task 1: Backward-Compatible Model & HTTP Provider Fields

**Files:**
- Modify: `src/agent/models.py`
- Modify: `src/agent/http_board_provider.py`
- Modify: `src/agent/board_context_provider.py`
- Modify: `src/agent/http_board_context_provider.py`
- Test: `tests/agent/test_http_board_context_provider.py`
- Test: `tests/agent/test_http_board_provider.py` (check existing file)

**Interfaces:**
- Produces:
  - `CardSummary` optional fields: `card_key: str | None = None`, `list_id: str | None = None`, `updated_at: str | None = None`
  - `MemberWorkloadItem` optional fields: `headline: str | None = None`, `user_skills: tuple[str, ...] = ()`

- [ ] **Step 1: Write failing tests** verifying `HttpBoardDataProvider.search_board_cards` parses `card_key`, `list_id`, `updated_at` and `HttpBoardContextProvider.get_members_workload` parses `headline` and `user_skills` while omitting `email` and staying compatible when fields are absent.
- [ ] **Step 2: Run tests to verify failure** — `uv run --locked pytest tests/agent/test_http_board_context_provider.py tests/agent/test_http_board_provider.py -v`.
- [ ] **Step 3: Add optional fields and parsing** in `models.py`, `http_board_provider.py`, `board_context_provider.py`, `http_board_context_provider.py`.
- [ ] **Step 4: Run tests and ruff** — verify pass.
- [ ] **Step 5: Commit** — `feat(agent): add OCC card fields and user fallback profile fields`.

---

### Task 2: `src/agent/proposal_tools.py` — 7 Schemas, Specialty/Load, Duplicate & OCC Engine

**Files:**
- Create: `src/agent/proposal_tools.py`
- Test: `tests/agent/test_proposal_tools.py`

**Interfaces:**
- Consumes: `CardSummary`, `BoardListSummary` (`models.py`), `MemberWorkloadItem` (`board_context_provider.py`), `redact_secrets` (`github_tools.py`)
- Produces:
  - `PROPOSAL_TOOL_NAME = "propose_board_action"`
  - `MAX_PROPOSALS_PER_TURN = 5`, `MAX_BATCH_ITEMS = 20`, `DEFAULT_MAX_ACTIVE_CARDS = 5`
  - `VALID_ACTION_TYPES: tuple[str, ...]`
  - `ProposedAction` frozen dataclass (`client_proposal_id`, `action_type`, `summary`, `payload_json`, `target_snapshots_json`)
  - `ProposalValidationError(ValueError)` with `code` and `safe_message`
  - `proposal_tool_schema() -> dict[str, object]`
  - `normalize_title_tokens(title: str) -> tuple[str, frozenset[str]]`
  - `find_duplicate_card(title: str, existing_cards: Sequence[CardSummary]) -> CardSummary | None`
  - `validate_and_enrich_assignees(...) -> tuple[list[str], str | None]`
  - `build_target_snapshot(card: CardSummary) -> dict[str, object]`
  - `build_proposed_action(arguments: str, *, proposal_index: int, board_lists, existing_cards, members) -> ProposedAction`
  - `format_proposed_action_ack(action: ProposedAction) -> str`
  - `format_proposal_error(error: ProposalValidationError, **extra) -> str`

- [ ] **Step 1: Write comprehensive failing tests** in `tests/agent/test_proposal_tools.py` covering valid/invalid cases for all 7 `AiActionType` values, `priority`, ISO date parsing & `dueDate >= startDate`, `clientKey` stability, `LINK_DEPENDENCIES` self-loop & dedup, `listId`/`cardId` Board validation, `BoardMembership` → `User` fallback across non-software domains (Marketing/BA/Business), overload forcing `suggestedAssigneeIds=[]` + `assignmentWarning`, duplicate exact/Jaccard ≥ `0.85` detection, batch dedup + `all_duplicates`, foreign assignee drop, secret redaction, and `targetSnapshotsJson` Multi-Card OCC structure.
- [ ] **Step 2: Run test to verify failure** — `uv run --locked pytest tests/agent/test_proposal_tools.py -v`.
- [ ] **Step 3: Implement `src/agent/proposal_tools.py`**.
- [ ] **Step 4: Run tests and ruff** — verify pass.
- [ ] **Step 5: Commit** — `feat(agent): add 7-action HITL proposal schemas, specialty, and duplicate checks`.

---

### Task 3: Runner Accumulation, Role Gating, Lazy Cache & Extended Profile

**Files:**
- Modify: `src/agent/tool_registry.py`
- Modify: `src/agent/runner.py`
- Modify: `src/agent/service.py`
- Test: `tests/agent/test_proposal_integration.py`

**Interfaces:**
- Consumes: Task 2 (`src/agent/proposal_tools.py`)
- Produces:
  - `ToolExecutionResult.proposed_actions: tuple[ProposedAction, ...] = ()`
  - `RunResult.proposed_actions: tuple[ProposedAction, ...] = ()`
  - Role-gated `propose_board_action` inside `build_default_tool_registry(..., user_role=...)` with per-request lazy cache for `board_summary`, `cards`, and `members`
  - `serialize_run_result_payload(...)` including `proposed_actions` in camelCase
  - Extended profile `Limits(10, 8, 60.0s, max_context_chars=24_000)`, `LlmBudget(50.0)`, `thinking_level="low"` when proposal tool is enabled

- [ ] **Step 1: Write failing integration tests** in `tests/agent/test_proposal_integration.py` covering:
  - `MEMBER` and `user_role=None` never receive `propose_board_action`; hallucinated call stops with `invalid_tool`.
  - `OWNER`/`PM` receive `propose_board_action`, lazy cache triggers provider lookup cleanly even if LLM skipped earlier search, provider failures during required lazy fetch fail closed with `context_unavailable` (while unassigned proposals without `suggestedAssigneeIds` still succeed without `members`), and `EvidenceScopeError` aborts turn (`evidence_scope_error`).
  - Max `5` proposals per turn enforced (`proposal_limit_reached`).
  - Repeated creation of same title in same turn or against existing Board card is blocked.
  - Runtime profile applies `(10, 8, 60.0)`, `max_context_chars=24_000`, `budget_seconds=50.0`, `thinking_level="low"` for `OWNER`/`PM`.
- [ ] **Step 2: Run test to verify failure** — `uv run --locked pytest tests/agent/test_proposal_integration.py -v`.
- [ ] **Step 3: Implement wiring** in `tool_registry.py`, `runner.py`, and `service.py` (including concise HITL rules inside `_build_instructions` for `OWNER`/`PM`).
- [ ] **Step 4: Run `tests/agent/` and ruff** — verify all pass.
- [ ] **Step 5: Commit** — `feat(agent): gate and wire HITL proposal tool with per-request cache`.

---

### Task 4: API Response Schema & SSE Serialization

**Files:**
- Modify: `src/api/schemas.py`
- Modify: `src/api/agent.py`
- Test: `tests/api/test_agent_proposals.py`

**Interfaces:**
- Consumes: Task 3 (`RunResult.proposed_actions`, `serialize_run_result_payload`)
- Produces:
  - `AgentProposedAction` Pydantic model (`clientProposalId`, `actionType`, `summary`, `payloadJson`, `targetSnapshotsJson`)
  - `AgentChatResponse.proposed_actions: list[AgentProposedAction] = Field(default_factory=list)`
  - SSE `event: done` payload containing `proposed_actions` and `is_persisted: false`

- [ ] **Step 1: Write failing API tests** in `tests/api/test_agent_proposals.py` verifying `proposed_actions` serialization on both `POST /v1/agent/chat` and `POST /v1/agent/chat/stream` (`is_persisted: false`), backward-compatible `[]` default when no proposals emitted.
- [ ] **Step 2: Run test to verify failure** — `uv run --locked pytest tests/api/test_agent_proposals.py -v`.
- [ ] **Step 3: Implement schema & serialization** in `src/api/schemas.py` and `src/api/agent.py`.
- [ ] **Step 4: Run full offline verification** — `uv lock --check`, `uv run --locked ruff check .`, `uv run --locked ruff format --check <changed .py files>`, `git diff --check`, `uv run --locked pytest -q -m "not integration and not cloud and not real_model and not database"`.
- [ ] **Step 5: Commit** — `feat(api): expose proposed_actions on agent chat and SSE responses`.

---

### Task 5: Live Gemini Smoke, Handover & `be#12` Contract Sync

**Files:**
- Create: `docs/handovers/2026-12-19-ai-issue-11-backend.md`
- Create: `docs/evidence/2026-12-19-ai-issue-11/results.md`

- [ ] **Step 1: Run live Gemini smoke** with default `gemini-3.5-flash-lite` (`thinking="LOW"`, `budget=50.0s`) covering multi-domain `CREATE_CARDS_BATCH` (matching member + overloaded member forced unassigned with `assignmentWarning` + duplicate card filtered) and `LINK_DEPENDENCIES`.
- [ ] **Step 2: Write handover & evidence docs** with exact Zod-compatible JSON examples for all 7 `AiActionType` values and `targetSnapshotsJson`.
- [ ] **Step 3: Sync contract comment on `NEXORA-UIT/be#12`** with all 7 schemas, `targetSnapshotsJson`, `card_key`/`list_id`/`updated_at` OCC fields, and `headline`/`user_skills` fallback fields.
- [ ] **Step 4: Commit** — `docs: add ai#11 Backend handover and verification evidence`.
