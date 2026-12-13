# AI #7 Task 4 — Gemini default services

Base: `f746255`, branch `feat/ws2-gemini-llm`. User authorized Task4 under approved spec/plan v0.5. Old Task3 remains cancelled. No push or PR authorized.

## Result and scope

Default RAG and Agent now use Gemini Hydrogen/MEDIUM through one request-local session and its active30s budget. The env factory uses only GEMINI_API_KEY/GEMINI_CHAT_MODEL; missing/whitespace key and alternate model are typed configuration errors. Legacy Groq/DeepSeek credentials never substitute for Gemini. Legacy public adapters and direct model/client injection remain available for compatibility tests, without runtime fallback.

SessionModel retains canonical Message/ModelReply and both tool/tools calling protocols. The Agent uses one session throughout the existing runner, with unchanged5 model calls/3 tool calls/1 correction/40s outer limits, registered tools, Board-provider precedence and reference validators. Documents/cards retain [S1]/[C1], native metadata remains internal and tool results are not read again after provider failure.

RAG creates its session lazily inside completion, after evidence scope/context checks. Empty evidence or chunks that do not fit the context budget still refuse without requiring a key or creating a client. Structured output is parsed to the existing answer/cited_chunk_ids contract and validated by the existing source validator. Malformed JSON/fields are provider errors; unknown cited IDs produce the existing refusal.

Public contracts retain existing statuses: configuration503, RAG provider502, Agent200 envelope with model_error/model_timeout/model_incomplete. API error copy is safe English (`AI is temporarily unavailable. Please try again.`); no new DTO, statuses or UI. Agent preserves its error reason and empty references while supplying that safe text. No-evidence is still distinct from provider failure. Prompts now permit readable Markdown and the user's language while preserving literal names/statuses, source labels and untrusted-context rules.

No dependency, embedding/schema, SDK adapter, tool/API allowlist or Backend/Frontend repo change was made. Compose/env/README/handover and live Google smoke remain Task5.

## Verification observed

| Check | Actual result | Exit |
| --- | --- | --- |
| RED new factory/bridges before implementation | 2 collection errors: missing factory/adapters modules | 2 |
| Factory/bridge initial GREEN | 16 passed | 0 |
| RED new service regressions against legacy defaults | 22 failed, 2 passed; guards detected legacy provider selection | 1 |
| Initial new integration GREEN | 40 passed | 0 |
| Existing API/agent/answering/provider compatibility before fixture updates | 3 failed, 383 passed, 12 skipped; obsolete provider-specific key/text/stub expectations | 1 |
| Compatibility after updating default API fixtures | 386 passed, 12 skipped | 0 |
| Final `uv run pytest tests/providers/llm/test_factory.py tests/providers/llm/test_adapters.py tests/providers/llm/test_service_integration.py -q --tb=short` | 51 passed | 0 |
| Full offline `uv run pytest -q --tb=short` | 741 passed, 37 skipped | 0 |
| `uv run ruff check .` | Passed | 0 |
| `uv run ruff format --check src/providers/llm src/providers/gemini tests/providers/llm tests/providers/gemini src/agent/service.py src/agent/runner.py src/answering/service.py src/api/agent.py src/api/answers.py tests/api/test_agent.py tests/api/test_answer.py tests/agent/test_service.py` | 23 files formatted | 0 |
| `uv lock --check` | Passed | 0 |
| `git diff --check` | Passed | 0 |
| `uvx pip-audit --path .venv/Lib/site-packages --format json --output docs/evidence/2026-12-13-ai-issue-7/raw/task4-audit.json` | 30 inherited filelock advisories; none new | 1 |

Final51 comprises8 factory +8 bridges +35 service/API integration cases. The compatibility GREEN log precedes11 additional integration variants (HTTP/timeout/incomplete/protocol/transport and oversized context); those variants are included in final51 and the full suite. Full count increased from690 to741; unchanged37 skips are not passes.

Full regression removed DATABASE_URL, TEST_DATABASE_URL, TEST_BOARD_DATABASE_URL and PRISMA_TEST_DATABASE_URL from the subprocess environment. RUN_REAL_MODEL, RUN_DEEPSEEK_REAL_MODEL, NEXORA_RUN_MODEL_SMOKE and RUN_CLOUD_TESTS were0; HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE were1. No shared DB or paid cloud request was used.

## Meaningful scenarios and limits

- Default Gemini selection/configuration; key/model values are captured using synthetic credentials. RAG no-evidence/no included chunks and foreign Board evidence avoid cloud calls.
- A three-call Agent path reads documents and cards once each, returns Vietnamese Markdown and both verified labels. Model attempts consume8s each with separate tool gaps; remaining budgets passed to the model are30/22/14, proving the same session spans the runner.
- Board summary tool remains available; concurrent different Board requests retain independent evidence/history. Foreign Board documents, unknown bracket references, UUID bracket labels and invented Markdown link labels still fail existing reference/scope validation.
- HTTP429/503, timeout, incomplete, protocol and transport failures are terminal without provider fallback or repeated tool execution; RAG/Agent API responses carry their existing error shapes and safe text. Captured logs/public response do not include synthetic model keys.
- These new service tests use fake async providers and retrieval/Board fixtures with real factory/session/runner/grounding/API code. Existing Gemini SDK tests still run in the full suite with MockTransport and real loopback HTTP. Neither fixture type establishes successful live Hydrogen generation or real Backend/DB integration.

## Independent review

Fresh-context reviewer `review_ai7_task4` approved the implementation with no blocking findings, subject to the gates/evidence above. It independently ran `.venv/Scripts/python.exe -B -m pytest tests/providers/llm/test_factory.py tests/providers/llm/test_adapters.py tests/providers/llm/test_service_integration.py tests/agent/test_service.py tests/api/test_agent.py tests/api/test_answer.py -q -p no:cacheprovider`: **79 passed**, exit0. It explicitly deferred Task5 live cloud/deployment readiness judgments.

## Audit

Audit is not green: unchanged `filelock==4.2.4` still reports30 advisories, exactly the previous advisory set. No dependency files changed. See [audit comparison](task4-audit-summary.json) and [baseline details](task1-dependency-audit.json). No unrelated dependency upgrades were attempted.

Raw logs are retained locally under ignored `raw/`. Task4 completion is offline service integration, not completion of all of issue #7; Task5 remains pending.
