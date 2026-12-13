# Approved Gemini diagnostic logging — implementation and evidence

Base `739e74f`, branch `feat/ws2-gemini-llm`. User approved logging only with modelHydrogen, MEDIUM, shared active30s budget unchanged, evidence/review before local commit and no push/PR.

## Delivered

`GEMINI_DIAGNOSTICS=1` enables one bounded INFO JSON summary per model attempt on `uvicorn.error.nexora.llm.gemini`; default0. The ignored developer `.env` was scoped to flag1 as requested; credentials were preserved and are not staged. `.env.example` documents default0 and Compose forwards it.

Summaries record random per-attempt ID, rag/agent kind, fixed model/thinking, attempt timeout, elapsed milliseconds, safe outcome/optional HTTP status, failure stage, last observed network phase and bounded timings. Phases cover serialization/client setup, TCP/TLS, send headers/body, wait response headers/read body, SDK generation, parse and cleanup. Timings overlap; do not sum the generation span with its network subspans.

Only fixed known event names are accepted. Trace info (which can include headers, URLs, exceptions and transport objects) is never inspected or stored. No prompts, answers, tools/results, keys, URLs, raw exception text or signatures enter these summaries. Existing request trace callbacks are preserved. Missing phases mean unavailable observations, not zero latency; SDK backends/custom factories that do not emit/preserve HTTPX hooks can provide only coarse timing.

A fresh collector belongs to each attempt. Async cancellation records partial network duration and cleanup. Logger failure cannot replace a reply or original exception. SDK options copied by a custom factory retain closure callbacks to the original collector. No model payload/tool schema/token cap, retry/fallback, deadline or public DTO behavior was changed.

## Observed checks

| Check | Actual result | Exit |
| --- | --- | --- |
| RED new logging tests before implementation | 9 failed: missing diagnostics constructor option | 1 |
| First implementation | 6 passed,3 failed: deep-copied bound hooks updated a cloned collector; disabled-hook fixture assertion also needed correction | 1 |
| Initial GREEN after closure callbacks | 38 passed (9 logging +29 existing SDK) | 0 |
| Expanded `uv run pytest tests/providers/gemini/test_diagnostics.py -q --tb=short` | 16 passed | 0 |
| Full offline with diagnostics enabled | 767 passed,39 skipped | 0 |
| Real Google RAG/Agent with production logs | 2 passed in21.27s | 0 |
| `uv run ruff check .` | Passed | 0 |
| Format check across all issue Python changes | 29 files formatted | 0 |
| `uv lock --check` | Passed | 0 |
| `docker compose --env-file .env.example config --quiet` | Passed; no containers started | 0 |
| `git diff --check` | Passed | 0 |
| `uvx pip-audit --path .venv/Lib/site-packages --format json --output docs/evidence/2026-12-13-ai-issue-7/raw/diagnostic-logging-audit.json` | 30 inherited filelock advisories, none new | 1 |

The16 cases cover success/privacy, typed401/429/503 without retry, cancellation with open wait phase/closed clients, explicit disable/default opt-out, independent IDs, environment opt-in, logger failure on success/error, protocol/incomplete/transport/timeout outcomes and real loopback drip-body cancellation. Mock transports synthesize network events for control tests; the separate loopback test proves actual HTTPX tracing on an unfinished response.

Full command: `uv run --locked pytest -q --tb=short`. Diagnostics flag1; cloud/real-model/legacy-smoke/warmup flags0; HF/transformers offline1. DB and other provider variables were explicitly blank so private dotenv setdefault could not reintroduce external services. The39 skips include2 opt-in cloud cases; no skipped test is claimed as a pass. Count increased by16 from751/39 to767/39.

## Actual live summaries

Command: `uv run --locked pytest -p capture_gemini_diagnostics tests/providers/llm/test_cloud_smoke.py -q --tb=short`. The ignored capture plugin attaches only a logging handler; it does not patch SDK transport or clients. RUN_CLOUD_TESTS=1, GEMINI_DIAGNOSTICS=1; only the current private Gemini key and synthetic evidence/card fixtures used.

- RAG passed with a verified source: total4.985s; provider summary4.969s, HTTP200, response-header wait4.313s.
- Agent passed with one card tool and verified card reference: total14.578s; model attempts12.094s and2.484s, both HTTP200. First header wait11.875s. Second attempt timeout17906ms reflects consumed shared budget, not a reset to30s.
- Both reported returned model `gemini-4-hydrogen`, MEDIUM unchanged. Three safe diagnostic summaries were captured; no raw SDK payload/header or answer was published. See [live metadata and summaries](diagnostic-logging-cloud.json).

This successful run does not erase historical timeouts or prove stable latency. The earlier uninstrumented control still had RAG26.688s and Agent timeout30.031s. [Investigation](timeout-diagnosis.md) keeps that uncertainty and earlier measurements. Logging is not a latency fix, and successful synthetic-source smoke is not live Backend/DB/Tika integration.

## Review and limits

Fresh-context reviewer `review_ai7_diagnostic_logging` approved source/tests/flag/docs for local commit with no blockers. It independently ran provider/session/service/import selection with cloud/DB disabled: **147 passed,2 skipped in26.64s**. Its optional suggestions for direct unknown-event/preexisting-trace callback unit cases were deferred; both protections were verified by source inspection. Final independent review of all17 staged source/test/config/evidence files also approved local commit with no blockers; no private.env/raw captures or sensitive payloads were staged.

Audit remains not green: same `filelock==4.2.4` advisories, no new dependencies/advisories. [Audit comparison](diagnostic-logging-audit-summary.json). No push, PR, deployment or external issue closure is authorized.
