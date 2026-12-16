# Local-key rerun after provider configuration cleanup

Base: `52635e2`. User configured GEMINI_API_KEY in the current worktree and requested removing Groq/DeepSeek settings before the next run. No push or PR authorized.

## Configuration

Removed6 legacy configuration/comment lines from `.env.example`: DEEPSEEK_API_KEY, GROQ_API_KEY, GROQ_MODEL and GROQ_TIMEOUT_SECONDS with their legacy comments. The private `.env` already had no GROQ_/GROK_/DEEPSEEK_ assignments, so it was left unchanged. The configured Gemini key was not printed, copied from another worktree, changed or committed. No legacy adapter/test implementation was deleted; these remain explicit compatibility injection, not runtime fallback.

## Actual live rerun with this worktree's key

`uv run --locked pytest tests/providers/llm/test_cloud_smoke.py -q --tb=short`, RUN_CLOUD_TESTS=1: **2 failed in61.58s, exit1**.

| Scenario | Actual result |
| --- | --- |
| RAG | Active LLM budget exhausted; total30.141s; AnswerProviderError; no verified answer |
| Agent | model_timeout; total30.016s; no Board tool execution or card references |

Both recorded one GenerateContent SDK invocation, cancelled at the existing budget. Model stayedHydrogen/MEDIUM, budget30s, no fallback/retry or automatic repeat of these failed requests. No returned model version was available.

A separate read-only GET to Google's model metadata endpoint returned HTTP200 in9.11s. The model identifier matched Hydrogen and advertised generateContent. This establishes metadata access with the configured key; it does not establish generation quota, successful answers, or the cause of the30s generation timeouts. No additional generation was sent for the diagnostic.

See [sanitized run/metadata](cloud-local-key-results.json). Previous failed smoke evidence remains unchanged in [initial run](cloud-results.json).

## Checks and scope

- Full offline `uv run --locked pytest -q --tb=short`: **751 passed,39 skipped**, exit0. New private `.env` is loaded by pytest, so DB/provider values were explicitly overridden with empty strings in the subprocess to prevent setdefault from reintroducing shared DB access. Cloud/model warmup/legacy smoke flags were0; HF/transformers offline flags1. No shared DB or paid provider was used by this offline run.
- `uv run ruff check .`, `uv lock --check`, `git diff --check`, and `docker compose --env-file .env.example config --quiet`: passed. No containers started or Python/dependency versions changed.
- `uvx pip-audit --path .venv/Lib/site-packages --format json --output docs/evidence/2026-12-13-ai-issue-7/raw/local-key-audit.json`: exit1, same30 inherited filelock advisories, no new findings. See [comparison](local-key-audit-summary.json). Audit is not green.

Independent reviewer `review_ai7_config_cleanup` approved all7 candidate files for local commit with no blockers; it verified scope/accuracy/privacy and did not rerun cloud/tests. Format check across27 issue Python files also passed, exit0. Task5 live happy-path acceptance remains BLOCKED; no issue closure or deployment readiness is claimed. No additional paid rerun was performed after these failures.
