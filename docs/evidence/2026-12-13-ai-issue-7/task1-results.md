# AI #7 Task 1 verification — 2026-12-13

Branch: `feat/ws2-gemini-llm`, isolated worktree `C:/Users/ADMIN/.codex/worktrees/nexora-ai7/ai`.
Base: `4fe136d0b250474ed76d7f3fc1bc902abc3ad396` (`origin/staging`). User approved spec/plan v0.4 and Task 1 only. No push or PR authorized.

## Change

Added provider-neutral contracts, request-local lazy provider selection, forward-only Gemini → Groq → DeepSeek fallback for typed HTTP 429/5xx, and a cumulative active LLM time budget (default 30 seconds). A selected provider stays selected across model calls. Errors outside the fallback policy terminate the session. The synchronous facade cancels overdue async work, awaits cleanup and rejects late replies. No production service, existing runner, model settings or dependency files changed.

## Observed verification

| Check | Actual result | Exit |
| --- | --- | --- |
| `uv sync --frozen --group dev` | Installed locked baseline environment | 0 |
| Baseline `uv run ruff check .` | Passed | 0 |
| Baseline `uv run pytest` | 620 passed, 37 skipped | 0 |
| RED: `uv run pytest tests/providers/llm/test_budget.py tests/providers/llm/test_session.py -q` before implementation | Import failed: missing `src.providers.llm.contracts` | 4 |
| Initial implementation target suite | 41 passed, 1 failed: regression fixture used wrong existing tool name | 1 |
| Final `uv run pytest tests/providers/llm -q --tb=short` | 42 passed | 0 |
| Full `uv run pytest -q --tb=short` | 662 passed, 37 skipped | 0 |
| `uv run ruff check .` | Passed | 0 |
| `uv run ruff format --check src/providers/llm tests/providers/llm` | 7 files formatted | 0 |
| `uv lock --check` | Passed, no lock changes | 0 |
| `git diff --check` | Passed | 0 |
| `uvx pip-audit --path .venv/Lib/site-packages --format json --output docs/evidence/2026-12-13-ai-issue-7/raw/task1-audit.json` | 30 advisories in inherited `filelock==4.2.4` | 1 |

The initial fixture failure was corrected to use existing `TOOL_NAME` (`search_board_documents`). No existing runner behavior was changed. All 42 added test cases subsequently passed.

Full regression removed DATABASE_URL, TEST_DATABASE_URL, TEST_BOARD_DATABASE_URL and PRISMA_TEST_DATABASE_URL from the subprocess environment. RUN_REAL_MODEL, RUN_DEEPSEEK_REAL_MODEL, NEXORA_RUN_MODEL_SMOKE and RUN_CLOUD_TESTS were 0; HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE were 1. No shared database or paid model was used. The 37 baseline skips remain skips; they are not claimed as passes.

## Coverage and limits

Tests exercise ordering/omitted providers, sticky cursor and independent questions, lazy invalid-backup handling, typed terminal failures, exactly one fake attempt per selected provider per call, cumulative 12s + 8s = 20s charging, excluded tool gaps, late-result rejection, real asyncio cancellation with fake provider cleanup, concurrent independent sessions, safe exceptions and unchanged canonical history. A separate existing-runner regression still enforces its outer deadline.

Absent-key filtering is represented by omitted configured factories; environment selection belongs to Task 4. Lifecycle tests use fake providers: real SDK retry settings/client closure belong to Tasks 2/3. Canonical history is passed unchanged; adapter-native metadata filtering belongs to Tasks 2/3. No live Gemini/Groq/DeepSeek integration is claimed. Same-session concurrency rejection is implemented; its direct overlap test was an optional reviewer suggestion, deferred. Existing independent-session concurrency coverage passes.

## Review before commit

A fresh-context independent reviewer inspected Task 1 against approved spec/plan and independently ran `.venv/Scripts/python.exe -B -m pytest tests/providers/llm -q -p no:cacheprovider`: **42 passed**. Verdict: approved for local commit, no blocking findings. The reviewer identified only the optional overlap test and later-task integration limits described above.

## Dependency audit

The audit is not green. `filelock==4.2.4` already exists in base `uv.lock`; this Task changes no dependencies or lock entries. The sanitized JSON next to this report retains the 30 advisory IDs and suggested fixed versions from the tool. Dependency remediation is outside Task 1; it remains an inherited dependency risk, not a successful security gate. PR #13 was still open at Task 1 start, so its local-model dependency cleanup was deliberately not copied here.

Raw execution logs remain ignored under `raw/`. This report describes Task 1 only and does not mark all of issue #7 complete.
