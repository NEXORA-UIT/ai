# AI #7 Gemini-only adjustment — approved v0.5

Base: `4e472c6`. Branch: `feat/ws2-gemini-llm`. User explicitly approved updating spec/plan and removing fallback; tests/evidence and independent review before local commit remain required. No push or PR authorized.

## Scope

The session now accepts a single Gemini ProviderFactory or None, instead of an ordered factory list. ProviderName allows only Gemini. Cursor, sorting, fallback loop and retryable-status classification have been removed. Every HTTP failure, including429/5xx, terminates the session after one attempt and preserves its safe typed status. A failed session cannot send again; a fresh question can start a fresh session. Shared active LLM budget30s, lazy construction, cancellation/cleanup, late-reply rejection and unchanged canonical history remain in place.

No SDK adapter, dependency, environment, API or production service code changed in this adjustment. Default Agent/RAG service wiring is **still pending Task4**; the existing legacy Groq/DeepSeek classes remain for compatibility and are not used as fallback by the new session. User-facing controlled error mapping will be completed with that integration. This report does not claim production services already use Gemini.

Spec/plan are now approved v0.5; former Task3 (Groq/DeepSeek fallback adapters) is cancelled. Task1/2 evidence remains historical at its own commits. Main remaining work is Task4 integration and Task5 live smoke/handover.

## Executed checks

| Check | Actual result | Exit |
| --- | --- | --- |
| RED before implementation: `uv run pytest tests/providers/llm/test_session.py -q --tb=short` | 26 failed, 2 passed: old session requires an iterable factory sequence and still accepts non-Gemini factories | 1 |
| GREEN: `uv run pytest tests/providers/llm tests/providers/gemini -q --tb=short` | 70 passed | 0 |
| Full offline `uv run pytest -q --tb=short` | 690 passed, 37 skipped | 0 |
| `uv run ruff check .` | Passed | 0 |
| `uv run ruff format --check src/providers/llm src/providers/gemini tests/providers/llm tests/providers/gemini` | 10 files formatted | 0 |
| `uv lock --check` | Passed | 0 |
| `git diff --check` | Passed | 0 |
| `uvx pip-audit --path .venv/Lib/site-packages --format json --output docs/evidence/2026-12-13-ai-issue-7/raw/gemini-only-audit.json` | 30 unchanged inherited filelock advisories, no new advisories | 1 |

Targeted count is 28 session + 13 budget + 29 Gemini SDK tests. The previous count was71; policy-specific tests were replaced rather than merely added, producing a net decrease of one. No tests are skipped to hide a failure.

Tests cover terminal HTTP401/403/404/429/500/503/599 with one attempt, no retry after failure, fresh-question success/budget reset, rejected Groq/DeepSeek/list factories, missing Gemini configuration and provider reuse for successful logical calls. Budget12+8+3s accounting, excluded tool gap, no reset, late-result discard, owned cleanup, independent concurrent sessions, factory setup charging, safe errors and existing runner outer deadline remain covered. All29 unchanged Gemini SDK tests pass, including real loopback slow-HTTP cancellation; MockTransport/loopback tests do not prove live cloud success.

Full regression removed DATABASE_URL, TEST_DATABASE_URL, TEST_BOARD_DATABASE_URL and PRISMA_TEST_DATABASE_URL from the subprocess environment. RUN_REAL_MODEL, RUN_DEEPSEEK_REAL_MODEL, NEXORA_RUN_MODEL_SMOKE and RUN_CLOUD_TESTS were0; HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE were1. No shared DB or paid cloud request was used. The37 skips remain skips.

## Audit

Audit is not green. Existing `filelock==4.2.4` still reports30 advisories, exactly the same advisory set as Task2. No dependency files changed; no new advisories. See [comparison](gemini-only-audit-summary.json) and [baseline details](task1-dependency-audit.json). Unrelated dependency upgrades were outside this adjustment.

## Independent review

Fresh-context reviewer `review_ai7_gemini_only` approved Adjustment A with no blocking implementation findings and independently ran `.venv/Scripts/python.exe -B -m pytest tests/providers/llm tests/providers/gemini -q -p no:cacheprovider`: **70 passed in4.82s**, exit0. Its documentation clarification was applied: no SDK/session infrastructure retry; the existing runner allowance of one correction for a valid ModelReply containing invalid tool/arguments remains within the budget. Actual adapter protocol/HTTP/timeout failures remain terminal. Task4/5 judgments are deferred. Raw RED/GREEN/full/audit logs remain ignored locally under `raw/`; no credentials or SDK native payloads are published.
