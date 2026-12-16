# AI #7 Task 2 verification — 2026-12-13

Branch: `feat/ws2-gemini-llm`; Task 2 base: `f027e93`. User authorized Task 2 after approving spec/plan v0.4. No push or PR authorized.

## Delivered

`GeminiLlmProvider` implements the Task 1 async contract using locked `google-genai==2.34.0`. It pins `gemini-4-hydrogen`, defaults to thinking MEDIUM, sends JSON schema for RAG and supplied function declarations for Agent, and keeps output caps 2048/4096. SDK retries, automatic function execution and automatic continuation are explicitly disabled. Every attempt owns/closes both SDK transports; no client is created at import or adapter construction. The existing request session controls elapsed cancellation and rejects late responses.

The parser returns the existing ModelReply/ToolCall protocol, excludes thinking from public text, preserves native parts/signatures with Gemini ownership, and keeps foreign provider metadata out of requests. Parallel calls remain available for the existing runner to reject under its current policy. Invalid RAG JSON text is left to the existing answer validator, not reclassified for fallback. HTTP status remains typed; incomplete/protocol/timeout/transport failures do not trigger adapter retries.

Gemini can omit optional native function IDs. Runner correlation IDs are allocated internally without editing signed native parts; native response IDs remain omitted when originally absent. Supplied native IDs remain unchanged. `.env.example` now lists the key/chat model; default service wiring is explicitly deferred to Task 4.

## Actual results

| Check | Actual result | Exit |
| --- | --- | --- |
| RED before implementation: `uv run pytest tests/providers/gemini/test_client.py -q --tb=short` | Collection error: missing `src.providers.gemini.client` | 2 |
| Initial adapter run | 25 passed, 2 fixture assertions failed on expected SDK field spelling | 1 |
| Signed native parts regression before fix | 1 failed: generated runner ID incorrectly added to native functionCall | 1 |
| Alternate model rejection regression before fix | 1 failed, 3 passed: alternate model was initially accepted | 1 |
| Final `uv run pytest tests/providers/gemini tests/providers/llm -q --tb=short` | 71 passed: 29 Gemini + 42 session/budget | 0 |
| Full offline `uv run pytest -q --tb=short` | 691 passed, 37 skipped | 0 |
| `uv run ruff check .` | Passed | 0 |
| `uv run ruff format --check src/providers/llm src/providers/gemini tests/providers/llm tests/providers/gemini` | 10 files formatted | 0 |
| `uv lock --check` | Passed | 0 |
| `git diff --check` | Passed | 0 |
| `uvx pip-audit --path .venv/Lib/site-packages --format json --output docs/evidence/2026-12-13-ai-issue-7/raw/task2-audit.json` | Same 30 inherited advisories, no new advisories | 1 |

Baseline after Task 1 was 662 passed / 37 skipped. Full regression excluded shared DB URLs and set RUN_REAL_MODEL, RUN_DEEPSEEK_REAL_MODEL, NEXORA_RUN_MODEL_SMOKE and RUN_CLOUD_TESTS to 0; HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE to 1. Skips are not passes.

SDK 2.34 emits `thinking_level` and `parameters_json_schema` as proto field names in the serialized request. The two initial assertions were corrected after inspecting actual SDK serialization; no SDK rewrite or model substitution was needed. ProtoJSON accepts original proto field names as well as JSON names ([specification](https://protobuf.dev/programming-guides/json/)). See [sanitized SDK wire artifact](task2-sdk-wire.json); it contains synthetic bodies/options only, no headers or credentials.

## Deadline and cleanup evidence

The loopback HTTP test sends an unfinished JSON response slowly, with frequent bytes that avoid a simple read-idle timeout. A one-second active budget cancels the SDK request; the test asserts elapsed time below four seconds, no published late result, closed async/sync clients and observed server disconnect. It uses a real local TCP connection and SDK HTTP transport. Other tests use the real SDK with httpx.MockTransport to verify exact requests, HTTP attempt counts, JSON/tool mode separation, signatures/history replay, malformed/incomplete replies and safe exceptions. There are no paid cloud requests.

## Dependency review and security

The approved Google SDK addition locks 14 new packages; comparison of parsed lockfiles found zero version changes to existing packages. `uv 0.12.17` regenerated the lock format revision from 5 to 3; `uv lock --check` passed. Existing local embedding dependencies remain untouched on this staging base.

Audit is **not green**: inherited `filelock==4.2.4` still has 30 advisories. The advisory set exactly matches Task 1; see [audit comparison](task2-audit-summary.json) and existing baseline report. No new advisories were reported for added packages. No dependency remediation outside Task 2 was attempted.

## Independent review and remaining scope

Fresh-context reviewer `review_ai7_task2` found no blocking correctness, security or spec issue and approved Task 2 for local commit. It independently ran `.venv/Scripts/python.exe -B -m pytest tests/providers/gemini tests/providers/llm -q -p no:cacheprovider`: **71 passed**.

This proves offline adapter behavior, not successful cloud generation or model access. Live Hydrogen smoke remains Task 5. Groq/DeepSeek adapters remain Task 3; default RAG/Agent service wiring, environment filtering and public error integration remain Task 4. Task 2 does not complete all of issue #7.

Reference checks: [Hydrogen guide](https://docs.cloud.google.com/gemini/platform/models/guides/gemini-4-hydrogen), [Google GenAI SDK](https://googleapis.github.io/python-genai/), [GenerateContent API](https://aistudio.google.com/api-reference/generate-content). Native SDK and local HTTP tests provide the execution evidence above; raw logs remain ignored under `raw/`.
