# Verification Evidence — `NEXORA-UIT/ai#8`

- **Branch:** `feat/ws2-document-lifecycle` (base: `staging` at `441f401`)
- **Date:** 2026-12-16

## 1. Offline Quality Gates (Executed & Observed)

| Check | Command | Result |
| --- | --- | --- |
| Lockfile integrity | `uv lock --check` | Passed (`Resolved 48 packages in 1ms`) |
| Linter | `uv run --locked ruff check .` | Passed (`All checks passed!`) |
| Formatter check | `uv run --locked ruff format --check` (32 changed/added `.py` files) | Passed (`32 files already formatted`) |
| Diff hygiene | `git diff --check` | Passed (exit `0`) |
| Offline test suite | `uv run --locked pytest -q -m "not integration and not cloud and not real_model and not database"` | `819 passed, 1 skipped, 49 deselected` (`24.11s`) |
| Prisma test collection check | `uv run --locked pytest tests/persistence/test_document_lifecycle_prisma.py -q` | `2 skipped` (skipped cleanly because `PRISMA_TEST_DATABASE_URL` is unset in offline env) |
| Dependency vulnerability scan | `uvx pip-audit --path .venv/Lib/site-packages` | `No known vulnerabilities found` (exit `0`) |

## 2. Deselected / Skipped Scope (Not Run Live Here)

- `49` tests deselected by `-m "not integration and not cloud and not real_model and not database"`, including:
  - `@pytest.mark.database` live PostgreSQL tests (`tests/persistence/test_document_lifecycle_prisma.py` = `2 skipped` without `PRISMA_TEST_DATABASE_URL`, `tests/persistence/test_board_index_prisma.py`, etc.) — database storage SQL/constraints/lifecycle queries were exercised via mocked cursor/unit tests in `tests/persistence/test_storage_unit.py`, `tests/persistence/test_board_index.py`, `tests/retrieval/test_metadata_filtering.py`, and `tests/api/test_documents.py`.
  - Real Tika HTTP integration / Gemini cloud / real model suites require live services (`Tika`, `GEMINI_API_KEY`, PG17 with Prisma migrations applied).
