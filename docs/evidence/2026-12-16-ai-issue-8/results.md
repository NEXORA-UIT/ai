# Verification Evidence — `NEXORA-UIT/ai#8`

- **Branch:** `feat/ws2-document-lifecycle` (base: `staging` at `441f401`)
- **Date:** 2026-12-18

## 1. PR #15 Review Fixes Verified

1. **`[P1]` Isolated per-attempt upload staging (`src/ingestion/upload.py`, `src/api/documents.py`):**
   - Requests with `document_id` or `storage_key` stage into `<upload_root>/<document_id>/<attempt_id>/<filename>`, preventing `FileExistsError` -> `HTTP 500` during concurrent uploads or retries before reaching DB locks.
   - `test_concurrent_retry_or_duplicate_uses_isolated_staging_and_maps_409` reproduced `500` before the fix and passes (`409` + clean cleanup) after the fix.
2. **`[P1]` Authoritative Backend `processing_generation` guard (`src/persistence/document_storage.py`):**
   - Under `SELECT ... FOR UPDATE`, if DB already holds `existing_generation` and an incoming request carries `processing_generation != existing_generation`, AI rejects it with `ProcessingOwnershipLostError` (`HTTP 409`) instead of overwriting newer `G2` with stale `G1` — regardless of `reclaim` or current status (`PENDING`, `PROCESSING`, `READY`, `FAILED`).
   - Verified in `tests/persistence/test_storage_unit.py` (`8` parametrized stale-`G1` after `G2` cases + duplicate `G2` conflict) and updated in `tests/persistence/test_document_lifecycle_prisma.py`.
3. **`[P2]` Consistent default model `gemini-3.5-flash-lite` (Option A):**
   - Synchronized `DEFAULT_GEMINI_CHAT_MODEL = "gemini-3.5-flash-lite"` in `src/providers/gemini/client.py`, `src/providers/gemini/diagnostics.py`, `compose.yaml`, and `.env.example`, keeping `GEMINI_CHAT_MODEL` configurable via env (`^gemini-[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`, no legacy fallback).

## 2. Offline & Config Quality Gates (Executed & Observed)

| Check | Command | Result |
| --- | --- | --- |
| Lockfile integrity | `uv lock --check` | Passed (`Resolved 48 packages in 1ms`) |
| Linter | `uv run --locked ruff check .` | Passed (`All checks passed!`) |
| Formatter check | `uv run --locked ruff format --check` (changed/added `.py` files) | Passed |
| Diff hygiene | `git diff --check` | Passed (exit `0`) |
| Compose validation | `docker compose config --quiet` | Passed (`COMPOSE_EXIT=0`) |
| Offline test suite | `uv run --locked pytest -q -m "not integration and not cloud and not real_model and not database"` | `841 passed, 1 skipped, 49 deselected` (`27.71s`) |
| Prisma test collection check | `uv run --locked pytest tests/persistence/test_document_lifecycle_prisma.py -q` | `2 skipped` (`PRISMA_TEST_DATABASE_URL` unset) |

## 3. Live Gemini Cloud Checks on Default `gemini-3.5-flash-lite` (2026-12-18)

- **`live_ai8_smoke.py` (`/v1/answer` & `/v1/agent/chat`):** Passed — both endpoints returned `HTTP 200` with verified normalized `snippet` and Agent `file_name`.
- **`tests/embedding/test_gemini_cloud.py` (`gemini-embedding-001`):** `1 passed` across all runs (`HTTP 200`).
- **`tests/providers/llm/test_cloud_smoke.py`:**
  - `test_live_rag_verified_synthetic_sources`: Passed in Runs 1–2 (`1.55s` with `GEMINI_DIAGNOSTICS=1`), failed in Run 3 due to transient Google preview `HTTP 503`.
  - `test_live_agent_card_tool_and_verified_reference`: Failed with `status=budget_exhausted; reason=tool_call_limit` (`max_tool_calls=3`) across the 3 pytest runs (`gemini-3.5-flash-lite` received `HTTP 200` from Google on all calls in `1.5s–3.0s` but issued a 4th tool query trying to check both cards and documents/broadened query); a standalone diagnostic run with the same prompt completed in 3 tool calls (`status=answered`, `[C1] Sentinel demo`). Follow-up prompt/runner tuning for smaller Flash-Lite models can be tracked separately without relaxing the `max_tool_calls=3` safety bound here.
  - Note: earlier run on 2026-12-16 with `GEMINI_CHAT_MODEL=gemini-3.5-flash-lite` had passed `3 passed` (`23.24s`).

## 4. Deselected / Skipped Scope

- `49` tests deselected by `-m "not integration and not cloud and not real_model and not database"`, including `@pytest.mark.database` live PostgreSQL tests (`PRISMA_TEST_DATABASE_URL` unset) and Apache Tika HTTP integration tests.
