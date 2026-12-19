# Verification Evidence — `NEXORA-UIT/ai#10`

- **Branch:** `feat/ws4-ai-chat-stream` (base: `staging` at `60808bf`)
- **Date:** 2026-12-19

## 1. Offline Quality Gates (Executed & Observed)

| Check | Command | Result |
| --- | --- | --- |
| Lockfile integrity | `uv lock --check` | Passed (`Resolved 48 packages in 1ms`) |
| Linter | `uv run --locked ruff check .` | Passed (`All checks passed!`) |
| Diff hygiene | `git diff --check` | Passed (exit `0`) |
| Offline test suite | `uv run --locked pytest -q -m "not integration and not cloud and not real_model and not database"` | `951 passed, 1 skipped, 49 deselected, 1 warning` (`34.75s`) |

## 2. New Test Coverage Added for `ai#10`

- `tests/api/test_agent_schemas.py` (`9` tests): `history` limits (`20` msg / `4,000` chars / `16,000` total / forbidden `system`/`tool` roles), `user_role` enum, `domain_category` trimming & control-char rejection, backward-compatible defaults.
- `tests/agent/test_http_board_context_provider.py` (`14` tests): `X-Internal-Service-Key` auth, `follow_redirects=False`, query params for `quick-notes`, PII (`email`) exclusion on `members-workload`, error mapping (`401/403/404/429/500/302/timeout/invalid-json`), `EvidenceScopeError`, and invalid `BACKEND_INTERNAL_TIMEOUT_SECONDS` fallback.
- `tests/agent/test_board_context_tools.py` (`3` tests): tool schema names, `limit` `1..50` validation, secret redaction, truncation, untrusted-data framing, and safe JSON errors.
- `tests/providers/gemini/test_client_stream.py` (`4` tests): ordered stream deltas, skipping `thought=True`, `function_call` chunks with `provider_items`, `MAX_TOKENS` & mid-stream `APIError` cleanup, and `cancel_event` cancellation with `client.aio.aclose()`.
- `tests/agent/test_multi_turn_stream.py` (`6` tests): `history` + `user_role="MEMBER"` + `domain_category="MARKETING"` + single-tool instruction, rejecting `system` role in `history` and echoed `[S1]` citation (`invalid_citation` → `event: error`), ordered SSE events (`is_persisted: false`), `EvidenceScopeError` & cancellation, extended runtime profile (`low`, `45.0s`), and legacy single-tool `tool` events + non-answered error statuses.
- `tests/api/test_agent_stream.py` (`4` tests): forwarding multi-turn fields on `/v1/agent/chat`, SSE headers & ordered event parsing on `/v1/agent/chat/stream`, pre-flight HTTP `502`/`503` JSON errors before opening stream, and mid-stream `error` + `422` validation.

## 3. Live Gemini SSE Smoke Tests (Synthetic `BoardContextProvider`, 2026-12-19)

Executed `stream_chat_with_agent(...)` against real Gemini (`gemini-3.5-flash-lite`, `GEMINI_DIAGNOSTICS=1`, `thinking="LOW"`, `timeout_ms=45000`) with multi-turn `history`, `user_role="MEMBER"`, `domain_category="MARKETING"`, synthetic `members-workload` / `quick-notes` (including fake `ghp_...` secret), and synthetic document chunk:

| Scenario | Calls | Total | First Delta (TTFT) | Tools / Events | Result |
| --- | --- | --- | --- | --- | --- |
| `workload_multi_turn` | 2× `HTTP 200` (`828ms` + `1281ms`) | `2.109s` | `1.562s` (`9` deltas) | `get_members_workload()` · `start` → `tool(started)` → `tool(completed)` → `done` (`is_persisted: false`) | `answered`, selected `An` (`Marketing Lead`, `2/5`) over `Binh` (`Business Analyst`, `4/5`, `1` overdue), `secret_leaked=false`. |
| `quick_notes_and_citation` | 3× `HTTP 200` (`1297ms` + `1312ms` + `1328ms`) | `3.953s` | `3.766s` (`4` deltas) | `get_quick_notes` + `search_board_documents` · `start` → 2× `tool(started/completed)` → `done` (`is_persisted: false`) | `answered`, `citations_count=1` (`[S1]`), confirmed `2026-12-30`, `secret_leaked=false`. |

## 4. Live Scope Not Run Here

- Live integration with Express `NEXORA-UIT/be#12` (`/api/v1/internal/boards/{board_id}/quick-notes`, `members-workload`, SSE proxy & `AbortController` persistence) is pending Backend implementation.
