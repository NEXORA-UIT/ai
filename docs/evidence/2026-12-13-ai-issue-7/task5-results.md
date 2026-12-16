# AI #7 Task5 verification — historical failed run

**Historical record at `52635e2`.** A later production-diagnostics run passed2/2; see [latest results](diagnostic-logging-results.md). Failures below remain unchanged as evidence of that earlier run.

Base: `9cc459e`. User authorized real Gemini testing with synthetic evidence. Task5 is **not complete**: both real-cloud happy-path tests failed. Code/tests/docs can be locally committed after review, but this report does not approve issue closure, deployment, push or PR.

## Actual Google results

| Scenario | Actual result | Evidence |
| --- | --- | --- |
| RAG, synthetic release-code document | FAIL: active LLM30s budget exhausted; total30.047s; AnswerProviderError propagated | One recorded GenerateContent invocation, no returned model metadata or verified answer |
| Agent, synthetic card tool→answer | FAIL: Google SDK ServerError with HTTP503; total1.719s | One recorded GenerateContent invocation; model_error, zero Board tool calls/card references |

Command: `uv run --locked pytest tests/providers/llm/test_cloud_smoke.py -q --tb=short` with RUN_CLOUD_TESTS=1 and the existing configured Gemini key injected into the child process. Result: **2 failed in32.64s, exit1**. Only the Gemini key was read from the prior private configuration; no .env file was copied and no DB/Backend/Tika/user documents were used.

Requested model stayed `gemini-4-hydrogen`, thinking MEDIUM, active budget30s. No fallback, hidden rerun, model substitution or budget increase was made. SDK attempts1/automatic continuation disabled remain the implementation contract; each smoke recorded one SDK invocation. A503 does not establish model access, quota cause or successful generation. RAG timeout does not establish why Google did not finish within budget.

See [sanitized cloud metadata](cloud-results.json) and [environment](environment.json). They contain status, SDK/model request names and latency only, not keys, headers, answers, thoughts or source payloads. Raw failed logs remain ignored locally. No returned model metadata was available; none is fabricated.

## Delivered checks/configuration

- Explicit opt-in guard: a key alone never enables live smoke. Five guard cases verify disabled/invalid flag, missing key and explicit key+flag behavior. Default cloud tests skip without opt-in.
- Real Google smoke uses synthetic source/card fixtures and actual service/session/runner/validators. It is designed to require verified content/source or a real card reference. It is not a fake PASS harness.
- Cold-process verification found a real circular import. [Separate fix evidence](task5-import-fix.md) records RED and five import-order/health GREEN cases, preserving public Agent exports without creating LLM clients.
- Compose forwards Gemini key/model and removes unnecessary default-service DeepSeek key forwarding. Private user environment files remain unchanged. README/testing/Swagger instructions and [owner handover](../../handovers/2026-12-13-ai-issue-7-gemini-only.md) now describe Gemini-only behavior and Backend/Frontend60s timeout work still owned by those repos.

## Verification commands

| Check | Actual result | Exit |
| --- | --- | --- |
| Initial cold import | 1 failed, import cycle reproduced | 1 |
| Guard + five cold import/health orders | 10 passed | 0 |
| Default cloud selection | 5 guard tests passed, 2 cloud tests skipped (opt-in absent) | 0 |
| Real Google smoke | 2 failed, as described above | 1 |
| Full offline `uv run --locked pytest -q --tb=short` | 751 passed, 39 skipped | 0 |
| `uv run ruff check .` | Passed after wrapping2 long smoke strings | 0 |
| Format check for all issue Python files | 27 files formatted | 0 |
| `uv lock --check` | Passed; dependency versions unchanged | 0 |
| `docker compose --env-file .env.example config --quiet` | Passed; no containers started | 0 |
| `git diff --check` | Passed | 0 |
| `uvx pip-audit --path .venv/Lib/site-packages --format json --output docs/evidence/2026-12-13-ai-issue-7/raw/task5-audit.json` | 30 unchanged inherited filelock advisories | 1 |

Full offline run removed DATABASE_URL, TEST_DATABASE_URL, TEST_BOARD_DATABASE_URL and PRISMA_TEST_DATABASE_URL. RUN_CLOUD_TESTS/RUN_REAL_MODEL/RUN_DEEPSEEK_REAL_MODEL/NEXORA_RUN_MODEL_SMOKE/AI_WARMUP_MODELS were0; HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE were1. The increase from741/37 to751/39 is10 added offline guards/import cases and2 new opt-in cloud skips. A skipped or failed cloud test is not a cloud pass.

Audit is not green: unchanged `filelock==4.2.4` still has30 advisories, no new advisories. [Audit comparison](task5-audit-summary.json) retains this limitation. Marker registration is the only pyproject change; no dependency upgrade was attempted.

## Review and remaining acceptance

Fresh-context reviewer `review_ai7_task5_final` reviewed the final branch source and Task5 candidate, independently ran the guarded/import/service selection (45 passed,2 cloud skipped), and approved the isolated cold-import fix scope for local commit. It requested clarification of missing-key vs invalid/revoked-key errors in handover; that wording was corrected without a runtime change. Final evidence/smoke/config/docs scope was also independently approved for local commit with no blocking findings; the reviewer explicitly withheld live acceptance, issue closure and deployment approval. The import-fix commit is `ae3f01e`. Commit split: cold-import fix with its test/evidence; then smoke guard/config/docs and honest failed-cloud evidence. Live acceptance is not approved.

Live happy-path acceptance must be rerun successfully with the same approved model/profile/budget when available. No automatic repeated paid calls were made after the observed failures. Current checkout does not include #6's Prisma/Gemini embedding/Tika implementation; no real shared DB/Backend ingestion integration is claimed. That separate dependency is not changed or copied here.
