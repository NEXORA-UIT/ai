# Verification Evidence — `NEXORA-UIT/ai#8`

- **Branch:** `feat/ws2-document-lifecycle` (base: `staging` at `441f401`)
- **Date:** 2026-12-18

## 1. PR #15 Review Fixes Verified (Rounds 1–3)

1. **`[P1]` Flat per-attempt upload staging & atomic `rmdir()` cleanup (`src/ingestion/upload.py`, `src/api/documents.py`):**
   - Requests with `document_id` or `storage_key` stage into `<upload_root>/<document_id>-<attempt_id>/<filename>` directly under `upload_root` (no shared `<document_id>` parent dir), preventing both `FileExistsError` and `FileNotFoundError` -> `HTTP 500` during concurrent uploads/cleanup.
   - `_cleanup_staged_dir` uses atomic `parent.rmdir()` (never `shutil.rmtree()` or `iterdir()` TOCTOU checks).
   - Verified with `test_concurrent_retry_or_duplicate_uses_isolated_staging_and_maps_409`, `test_cleanup_staged_dir_never_deletes_concurrent_sibling_via_rmtree_race`, and `test_concurrent_upload_does_not_fail_when_sibling_cleans_up_during_mkdir`.
2. **`[P1]/[P2]` Authoritative Backend `processing_generation` guard & CLI reindex preservation (`src/persistence/document_storage.py`, `src/persistence/reindex_storage.py`, `src/ingestion/reindex.py`, `src/ingestion/pipeline.py`):**
   - Under `SELECT ... FOR UPDATE`, when `existing_generation is not None`, incoming requests must supply `processing_generation == existing_generation`; both mismatched UUIDs and omitted `processing_generation=None` are rejected with `ProcessingOwnershipLostError` (`HTTP 409`).
   - `ReindexStorage.documents` reads `processing_generation::text` into `OriginalDocument`, `reindex_board` passes `processing_generation=document.processing_generation` to `ingest_file_to_storage`, and `pipeline.py` asserts `source_metadata` generation consistency — so CLI reindex completes cleanly for Backend-tracked documents without halting on `409` or leaving boards stuck in `KB_REINDEXING`.
   - Verified in `tests/persistence/test_storage_unit.py`, `tests/ingestion/test_reindex_board.py::test_reindex_storage_reads_and_forwards_processing_generation`, `tests/persistence/test_document_lifecycle_prisma.py`, and `tests/persistence/test_reindex_board_database.py`.
3. **`[P2]` Restored `gemini-4-hydrogen` default per Spec `#7` + env configurability:**
   - Default model synchronized to `gemini-4-hydrogen` across `src/providers/gemini/client.py`, `src/providers/gemini/diagnostics.py`, `compose.yaml`, and `.env.example`, while fixing the `#7`/`PR #14` hardcode so `GEMINI_CHAT_MODEL` can be overridden via env (`^gemini-[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`, no legacy fallback).

## 2. Offline & Config Quality Gates (Executed & Observed)

| Check | Command | Result |
| --- | --- | --- |
| Lockfile integrity | `uv lock --check` | Passed (`Resolved 48 packages in 1ms`) |
| Linter | `uv run --locked ruff check .` | Passed (`All checks passed!`) |
| Formatter check | `uv run --locked ruff format --check` (45 changed/added `.py` files) | Passed (`45 files already formatted`) |
| Diff hygiene | `git diff --check` | Passed (exit `0`) |
| Compose validation | `docker compose config --quiet` | Passed (`COMPOSE_EXIT=0`) |
| Offline test suite | `uv run --locked pytest -q -m "not integration and not cloud and not real_model and not database"` | `852 passed, 1 skipped, 49 deselected` (`29.43s`) |
| Prisma test collection check | `uv run --locked pytest tests/persistence/test_document_lifecycle_prisma.py tests/persistence/test_reindex_board_database.py -q` | `7 skipped` (`PRISMA_TEST_DATABASE_URL` unset) |

## 3. Live Gemini Cloud Smoke Checks (Executed & Observed)

- **`tests/embedding/test_gemini_cloud.py` (`gemini-embedding-001`):** `1 passed` across all runs (`HTTP 200`).
- **Default `gemini-4-hydrogen` (`tests/providers/llm/test_cloud_smoke.py`, 2026-12-18):**
  - `test_live_rag_verified_synthetic_sources` failed with Google upstream `HTTP 503 Service Unavailable` (`5.11s`), and `test_live_agent_card_tool_and_verified_reference` failed with Google upstream `HTTP 504 Gateway Timeout` (`29.88s`), while diagnostics accurately logged `model="gemini-4-hydrogen"`.
- **Env override `GEMINI_CHAT_MODEL=gemini-3.5-flash-lite` (prior run on identical `/v1/answer` & `/v1/agent/chat` code):**
  - `live_ai8_smoke.py` (`/v1/answer` & `/v1/agent/chat`): both returned `HTTP 200` with verified normalized `snippet` and Agent `file_name`.

## 4. Deselected / Skipped Scope

- `49` tests deselected by `-m "not integration and not cloud and not real_model and not database"`, including `@pytest.mark.database` live PostgreSQL tests (`PRISMA_TEST_DATABASE_URL` unset) and Apache Tika HTTP integration tests.
