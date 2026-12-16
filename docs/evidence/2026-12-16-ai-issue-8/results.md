# Verification Evidence — `NEXORA-UIT/ai#8`

- **Branch:** `feat/ws2-document-lifecycle` (base: `staging` at `441f401`)
- **Date:** 2026-12-16

## 1. Offline Quality Gates (Executed & Observed)

| Check | Command | Result |
| --- | --- | --- |
| Lockfile integrity | `uv lock --check` | Passed (`Resolved 48 packages in 1ms`) |
| Linter | `uv run --locked ruff check .` | Passed (`All checks passed!`) |
| Formatter check | `uv run --locked ruff format --check` (41 changed/added `.py` files) | Passed (`41 files already formatted`) |
| Diff hygiene | `git diff --check` | Passed (exit `0`) |
| Offline test suite | `uv run --locked pytest -q -m "not integration and not cloud and not real_model and not database"` | `831 passed, 1 skipped, 49 deselected` (`36.07s`) |
| Prisma test collection check | `uv run --locked pytest tests/persistence/test_document_lifecycle_prisma.py -q` | `2 skipped` (skipped cleanly because `PRISMA_TEST_DATABASE_URL` is unset in offline env) |
| Dependency vulnerability scan | `uvx pip-audit --path .venv/Lib/site-packages` | `No known vulnerabilities found` (exit `0`, prior to `.md` commit) |

## 2. Live Gemini Cloud Smoke Tests (Executed & Observed)

- **Configurable model validation (`GEMINI_CHAT_MODEL`):**
  - Removed hardcoded `"gemini-4-hydrogen"` lock from `factory.py`, `client.py`, and `diagnostics.py`; added regex validation `^gemini-[A-Za-z0-9][A-Za-z0-9._-]{0,127}$` (`LlmConfigurationError("invalid_provider_config")` on empty/non-Gemini/path-like values, no legacy fallback).
- **`GEMINI_CHAT_MODEL=gemini-3.5-flash-lite` (live E2E):**
  - `RUN_CLOUD_TESTS=1 GEMINI_CHAT_MODEL=gemini-3.5-flash-lite uv run --locked pytest -v tests/providers/llm/test_cloud_smoke.py tests/embedding/test_gemini_cloud.py`: **`3 passed`** (`23.24s`) — live RAG, live Agent tool-calling, and live `gemini-embedding-001` all passed.
  - `live_ai8_smoke.py` against `/v1/answer` & `/v1/agent/chat`: both returned **`HTTP 200`** in `15s` with verified normalized `snippet` and Agent `file_name`.
- **`gemini-3.8-flash` & `gemini-4-hydrogen` live probes:**
  - `gemini-3.8-flash` succeeded on standalone basic chat (`3.99s`), RAG JSON schema (`6.78s`), and Agent tool call (`5.41s`), while later calls experienced intermittent Google preview `503 UNAVAILABLE` / `504 DEADLINE_EXCEEDED` under high demand (`gemini-4-hydrogen` also returned `503`/`504` at test time).

## 3. Deselected / Skipped Scope

- `49` tests deselected by `-m "not integration and not cloud and not real_model and not database"`, including `@pytest.mark.database` live PostgreSQL tests (`PRISMA_TEST_DATABASE_URL` unset) and Apache Tika HTTP integration tests.
