# Verification Evidence — `NEXORA-UIT/ai#8`

- **Branch:** `feat/ws2-document-lifecycle` (base: `staging` at `441f401`)
- **Date:** 2026-12-18

## 1. PR #15 Review Fixes Verified (Rounds 1 & 2)

1. **`[P1]` Isolated per-attempt upload staging & atomic `rmdir()` cleanup (`src/ingestion/upload.py`, `src/api/documents.py`):**
   - Requests with `document_id` or `storage_key` stage into `<upload_root>/<document_id>/<attempt_id>/<filename>`, preventing `FileExistsError` -> `HTTP 500` during concurrent uploads or retries before reaching DB locks.
   - `_cleanup_staged_dir` uses atomic `parent.rmdir()` (never `shutil.rmtree()` or `iterdir()` TOCTOU check) so concurrent uploads under the same `<document_id>` cannot be deleted mid-flight.
   - Verified with `test_concurrent_retry_or_duplicate_uses_isolated_staging_and_maps_409` and `test_cleanup_staged_dir_never_deletes_concurrent_sibling_via_rmtree_race`.
2. **`[P1]/[P2]` Authoritative Backend `processing_generation` guard (`src/persistence/document_storage.py`):**
   - Under `SELECT ... FOR UPDATE`, when `existing_generation is not None`, incoming requests must supply `processing_generation == existing_generation`; both mismatched UUIDs (`G1` arriving after `G2`) and omitted `processing_generation=None` (even with `reclaim=True` or on `READY`/`FAILED`) are rejected with `ProcessingOwnershipLostError` (`HTTP 409`).
   - Standalone documents without a DB generation (`existing_generation is None`) preserve existing standalone behavior.
   - Verified in `tests/persistence/test_storage_unit.py` (`16` parametrized `G2`-first stale/omitted cases + duplicate `G2` conflict) and updated in `tests/persistence/test_document_lifecycle_prisma.py`.
3. **`[P2]` Restored `gemini-4-hydrogen` default per Spec `#7` + env configurability:**
   - Default model synchronized to `gemini-4-hydrogen` across `src/providers/gemini/client.py`, `src/providers/gemini/diagnostics.py`, `compose.yaml`, and `.env.example`, while fixing the `#7`/`PR #14` hardcode so `GEMINI_CHAT_MODEL` can be overridden via env (`^gemini-[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`, no legacy fallback).

## 2. Offline & Config Quality Gates (Executed & Observed)

| Check | Command | Result |
| --- | --- | --- |
| Lockfile integrity | `uv lock --check` | Passed (`Resolved 48 packages in 1ms`) |
| Linter | `uv run --locked ruff check .` | Passed (`All checks passed!`) |
| Formatter check | `uv run --locked ruff format --check` (42 changed/added `.py` files) | Passed (`42 files already formatted`) |
| Diff hygiene | `git diff --check` | Passed (exit `0`) |
| Compose validation | `docker compose config --quiet` | Passed (`COMPOSE_EXIT=0`) |
| Offline test suite | `uv run --locked pytest -q -m "not integration and not cloud and not real_model and not database"` | `850 passed, 1 skipped, 49 deselected` (`25.39s`) |
| Prisma test collection check | `uv run --locked pytest tests/persistence/test_document_lifecycle_prisma.py -q` | `2 skipped` (`PRISMA_TEST_DATABASE_URL` unset) |

## 3. Live Gemini Cloud Smoke Checks (Executed & Observed)

- **`tests/embedding/test_gemini_cloud.py` (`gemini-embedding-001`):** `1 passed` across all runs (`HTTP 200`).
- **Default `gemini-4-hydrogen` (`tests/providers/llm/test_cloud_smoke.py`, 2026-12-18):**
  - `test_live_rag_verified_synthetic_sources` failed with Google upstream `HTTP 503 Service Unavailable` (`5.11s`), and `test_live_agent_card_tool_and_verified_reference` failed with Google upstream `HTTP 504 Gateway Timeout` (`29.88s`), while diagnostics accurately logged `model="gemini-4-hydrogen"`.
- **Env override `GEMINI_CHAT_MODEL=gemini-3.5-flash-lite` (prior run on identical Python endpoints):**
  - `live_ai8_smoke.py` (`/v1/answer` & `/v1/agent/chat`): both returned `HTTP 200` with verified normalized `snippet` and Agent `file_name`.
  - Earlier `test_cloud_smoke.py` runs with `gemini-3.5-flash-lite` had `1 passed` (2026-12-16: `3 passed` total with embedding), and later runs hit `tool_call_limit` (`max_tool_calls=3`) on Agent card smoke plus one transient `503` — supporting keeping `gemini-4-hydrogen` as default for Spec `#7` while tracking any Flash-Lite Agent tuning in a dedicated follow-up.

## 4. Deselected / Skipped Scope

- `49` tests deselected by `-m "not integration and not cloud and not real_model and not database"`, including `@pytest.mark.database` live PostgreSQL tests (`PRISMA_TEST_DATABASE_URL` unset) and Apache Tika HTTP integration tests.
