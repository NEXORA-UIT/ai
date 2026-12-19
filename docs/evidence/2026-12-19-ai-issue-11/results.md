# Verification Evidence — `NEXORA-UIT/ai#11`

- **Branch:** `feat/ws4-ai-proposal-tools` (base: `staging` at `a0b69f2`)
- **Date:** 2026-12-19

## 1. New Test Coverage Added for `ai#11`

- `tests/agent/test_http_board_provider.py` & `tests/agent/test_http_board_context_provider.py`: optional `card_key`, `list_id`, `updated_at` parsing for OCC snapshots and `headline`, `user_skills` fallback parsing without leaking PII.
- `tests/agent/test_proposal_tools.py` (`5` tests): valid/invalid payloads across all 7 `AiActionType` values, `priority`, ISO date order, secret redaction, `BoardMembership` → `User` fallback across non-software domains, overload (`5/5`) & mismatch & foreign assignee forcing unassigned + `assignmentWarning`, duplicate detection (`duplicate_card`, batch dedup, `all_duplicates`), `clientKey` stability, `LINK_DEPENDENCIES` self-loop rejection, and Multi-Card OCC `targetSnapshotsJson`.
- `tests/agent/test_proposal_integration.py` (`5` tests): `MEMBER`/`None` role gating against prompt injection, per-request lazy cache & same-turn duplicate blocking, fail-closed `context_unavailable` (allowing unassigned proposals without `members`), `EvidenceScopeError` propagation, max `5` proposals/turn, and extended profile (`10/8/60.0s`, `24_000`, `budget=50.0s`, `thinking_level="low"`).
- `tests/api/test_agent_proposals.py` (`2` tests): `proposed_actions` serialization on both `POST /v1/agent/chat` (defaulting to `[]`) and SSE `POST /v1/agent/chat/stream` (`is_persisted: false`).
- `tests/agent/test_board_context_tools.py` & `tests/agent/test_tool_registry.py`: `include_ids=True` formatting for `OWNER`/`PM` tool outputs (while keeping `MEMBER` outputs ID-free) and `headline`/`user_skills` fallback display.

## 2. Live Gemini Smoke Test (`gemini-3.5-flash-lite`, `thinking="LOW"`, `timeout_ms=50000`)

Executed `chat_with_agent(..., user_role="PM", domain_category="MARKETING")` with synthetic Board lists, existing cards, and member workloads (`An`: `Marketing Lead` `2/5`; `Binh`: empty `BoardMembership` with `User.headline="Senior Business Analyst"`, `user_skills=["SRS", "Requirements"]`, `5/5` active):

- **First run caught 2 real usability gaps** (missing `userId`/`cardId`/`listId` in tool outputs → Gemini passed `"@an_mkt"` and lacked `card-1`/`card-2`). Fixed in `d09493b` by passing `include_ids=True` only for `OWNER`/`PM` and displaying `headline`/`user_skills` fallback.
- **Re-run after `d09493b`:**
  - `batch_with_duplicate_and_overload` (`4.75s`, 5× `HTTP 200`): `status="answered"`, emitted `CREATE_CARDS_BATCH` with `listId: "list-todo"`, skipped duplicate `"Finalize Q4 landing page copy"`, recognized `Binh`'s fallback BA/SRS profile and enforced `"assignmentWarning": "Binh is at max active card capacity (5/5); left unassigned."` with `suggestedAssigneeIds: []`, user-facing answer kept free of internal IDs.
  - `link_dependencies` (`2.297s`, 3× `HTTP 200`): `status="answered"`, emitted `LINK_DEPENDENCIES` (`cardId: "card-1"`, `dependsOnCardIds: ["card-2"]`) with exact Multi-Card OCC `targetSnapshotsJson` for both `card-1` (`NX-1`) and `card-2` (`NX-2`), user-facing answer cited `[C1]`/`[C2]` cleanly.

## 3. Offline Quality Gates (Executed on `d09493b`)

- `uv lock --check` → Passed (`Resolved 48 packages in 1ms`)
- `uv run --locked ruff check .` → `All checks passed!`
- `git diff --check` → exit `0`
- `uv run --locked pytest -q -m "not integration and not cloud and not real_model and not database"` → **`965 passed, 1 skipped, 49 deselected, 1 warning`** (`54.89s`)

## 4. Live Scope Not Run Here

- Live integration with Express `NEXORA-UIT/be#12` (persistence of `AiProposal`, Zod re-validation, Multi-Card OCC execution, TTL, idempotency, `AI_PROPOSAL_UPDATED` WebSocket broadcast) is pending Backend implementation.
