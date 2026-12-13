# AI integration tests

Install the locked Python dependencies with `uv sync --locked`. Start Apache
Tika using the [Tika guide](ingestion/extraction.md) and create a disposable
PostgreSQL database named `nexora_ai_retrieval_test` with pgvector available.
Use a database account authorized to initialize the test schema.

Run from the AI repository root in a separate PowerShell session. Set
`TEST_DATABASE_URL` to the connection URL for that test database and
`TIKA_SERVER_ENDPOINT` to the running Tika server.

```powershell
$env:DATABASE_URL = $env:TEST_DATABASE_URL
uv run --locked python -m scripts.db.bootstrap --confirm-db-name nexora_ai_retrieval_test
if ($LASTEXITCODE -ne 0) { throw "Test database bootstrap failed" }
Invoke-RestMethod "$env:TIKA_SERVER_ENDPOINT/version"
uv run --locked pytest -q -m "integration or database"
```

Use only the disposable test database. Database tests insert and delete their
own fixture rows. The tokenizer tests use the pinned BGE-M3 tokenizer and can
download it if it is absent from the local cache.

To exercise BGE-M3 and the CPU reranker, set `RUN_REAL_MODEL=1` and run:

```powershell
$env:RUN_REAL_MODEL = "1"
uv run --locked pytest -q -m "integration or real_model or database" --ignore=tests/generation/test_provider.py
```

The separate live DeepSeek provider test uses a configured provider key.
See [README](../../README.md#run-the-development-checks) for the offline suite.

## Gemini LLM smoke

Default RAG/Agent use Gemini only. Configure `GEMINI_API_KEY` in the private `.env`
and keep `GEMINI_CHAT_MODEL=gemini-4-hydrogen`. A key alone never enables these
live tests. In a dedicated terminal, explicitly opt in:

```powershell
$env:RUN_CLOUD_TESTS = "1"
uv run --locked --env-file .env pytest tests/providers/llm/test_cloud_smoke.py -q --tb=short
$env:RUN_CLOUD_TESTS = "0"
```

The two tests call Google with synthetic document/card data and the real
source/reference validators. Backend/DB/Tika are fixtures, not live integrations.
They retain medium thinking, the 30-second active LLM budget and the default
Agent limits. They do not retry or switch models/providers on failure.

Optional `NEXORA_LLM_SMOKE_REPORT_DIR` stores sanitized status, SDK/model metadata,
attempt counts and latency; use an ignored local folder such as
`docs/evidence/2026-12-13-ai-issue-7/raw/cloud-smoke`. It does not store model
answers, native signatures, headers or keys. Timeout, quota, 503 and missing model
access must be reported as actual FAIL/BLOCKED; do not substitute mocks for PASS.

Run offline with `RUN_CLOUD_TESTS=0`. Cold-process import/health tests also check
that provider imports create no clients. The unchanged legacy DeepSeek/Groq
smoke tests have their own flags and are not default-service acceptance tests.

## Gemini diagnostic timing logs

Set `GEMINI_DIAGNOSTICS=1` server-side to enable one INFO JSON summary per model
attempt on `uvicorn.error.nexora.llm.gemini`. Default is0; Compose forwards the flag.
The current developer worktree can opt in through its ignored private `.env`.
Restart the service after changing its environment; loading the file is still
owned by the existing entrypoint, not the adapter.

Each summary has a random per-attempt ID, request kind, fixed model/thinking,
remaining attempt timeout, elapsed milliseconds, outcome, optional HTTP status,
failure stage, last observed network phase and bounded phase timings. It never
stores/logs prompts, answers, tools/results, headers, URLs, credentials, exception
text or native signatures. Logger failure does not replace completion/errors.

Phases cover serialization, client setup, TCP connect, TLS, request headers/body,
response-header wait/body read, SDK generation, parse and cleanup. Generation
contains network/SDK time: do not sum all overlapping phase durations. Missing
network phases mean unavailable observations (e.g. injected transport/trace),
not zero latency. Mock transports do not naturally emit TCP/TLS trace events.
Cancellation is logged as cancelled; use the existing public model_timeout or
caller context to distinguish deadline expiry from other cancellation.

The hooks do not change model, MEDIUM profile, 30s shared active budget, tool
policy, SDK attempts1, or no-fallback behavior. A custom client factory that
replaces the supplied event hooks cannot provide complete network timings.

Example local startup with the flag in `.env` (the key stays server-side):

```powershell
uv run --locked --env-file .env uvicorn src.main:app --host 127.0.0.1 --port 8000
```
